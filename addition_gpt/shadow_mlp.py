"""MLP students that learn to replace a transformer's attention outputs."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Iterator

import torch
import torch.nn.functional as functional
from torch import nn
from transformer_lens import HookedTransformer


@dataclass(frozen=True)
class ShadowConfig:
    """Architecture shared by the per-layer attention students."""

    kind: str = "causal-prefix"
    hidden_dim: int = 256

    def __post_init__(self) -> None:
        if self.kind not in {"tokenwise", "causal-prefix"}:
            raise ValueError("shadow kind must be 'tokenwise' or 'causal-prefix'")
        if self.hidden_dim < 1:
            raise ValueError("shadow hidden_dim must be positive")

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)


class TokenwiseShadowMLP(nn.Module):
    """A deliberately context-free control that maps each position independently."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3:
            raise ValueError("shadow inputs must have shape [batch, position, d_model]")
        return self.network(inputs)


class CausalPrefixShadowMLP(nn.Module):
    """A fixed-context MLP that sees the flattened causal prefix at each position.

    Attention can read all earlier positions. A token-wise MLP cannot, so this
    student pads each prefix to ``n_ctx`` and adds an explicit output-position
    embedding before applying one shared MLP. It remains a plain feed-forward
    network, but has the same causal information boundary as attention.
    """

    def __init__(self, d_model: int, n_ctx: int, hidden_dim: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_ctx = n_ctx
        self.hidden_dim = hidden_dim
        self.position_embedding = nn.Embedding(n_ctx, d_model)
        self.input_layer = nn.Linear(n_ctx * d_model + d_model, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, d_model)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3 or inputs.shape[-1] != self.d_model:
            raise ValueError(
                f"shadow inputs must have shape [batch, position, {self.d_model}]"
            )
        _, sequence, _ = inputs.shape
        if sequence > self.n_ctx:
            raise ValueError(f"sequence length {sequence} exceeds shadow context {self.n_ctx}")
        prefix_weights = self.input_layer.weight[:, : self.n_ctx * self.d_model]
        prefix_weights = prefix_weights.reshape(self.hidden_dim, self.n_ctx, self.d_model)
        token_contributions = torch.einsum(
            "btd,htd->bth", inputs, prefix_weights[:, :sequence]
        )
        prefix_hidden = token_contributions.cumsum(dim=1)

        position_weights = self.input_layer.weight[:, self.n_ctx * self.d_model :]
        positions = torch.arange(sequence, device=inputs.device)
        position_hidden = functional.linear(
            self.position_embedding(positions), position_weights, self.input_layer.bias
        )
        hidden = functional.gelu(prefix_hidden + position_hidden.unsqueeze(0))
        return self.output_layer(hidden)


@dataclass
class ShadowRecord:
    prediction: torch.Tensor
    target: torch.Tensor


def build_shadow(
    config: ShadowConfig, d_model: int, n_ctx: int
) -> TokenwiseShadowMLP | CausalPrefixShadowMLP:
    if config.kind == "tokenwise":
        return TokenwiseShadowMLP(d_model, config.hidden_dim)
    return CausalPrefixShadowMLP(d_model, n_ctx, config.hidden_dim)


class ShadowedTransformer(nn.Module):
    """Wrap a TransformerLens model with one attention-output student per layer.

    The students observe ``ln1.hook_normalized`` and regress
    ``hook_attn_out``. Inputs and targets are detached by default, isolating the
    task learner from the distillation learner. Selected attention outputs can
    be replaced at inference to test whether local imitation is sufficient.
    """

    def __init__(
        self,
        transformer: HookedTransformer,
        shadow_config: ShadowConfig,
        *,
        detach_shadow_inputs: bool = True,
    ) -> None:
        super().__init__()
        self.transformer = transformer
        self.shadow_config = shadow_config
        self.detach_shadow_inputs = detach_shadow_inputs
        self.shadows = nn.ModuleList(
            build_shadow(shadow_config, transformer.cfg.d_model, transformer.cfg.n_ctx)
            for _ in range(transformer.cfg.n_layers)
        )
        self._replacement_layers: frozenset[int] = frozenset()
        self._shadow_inputs: dict[int, torch.Tensor] = {}
        self._shadow_records: dict[int, ShadowRecord] = {}

    @property
    def n_layers(self) -> int:
        return int(self.transformer.cfg.n_layers)

    def set_replacement_layers(self, layers: set[int] | frozenset[int]) -> None:
        invalid = set(layers) - set(range(self.n_layers))
        if invalid:
            raise ValueError(f"invalid replacement layers: {sorted(invalid)}")
        self._replacement_layers = frozenset(layers)

    @contextmanager
    def replacing(self, layers: set[int] | frozenset[int]) -> Iterator[None]:
        previous = self._replacement_layers
        self.set_replacement_layers(layers)
        try:
            yield
        finally:
            self._replacement_layers = previous

    def _capture_input(self, layer: int, value: torch.Tensor, _hook: object) -> torch.Tensor:
        self._shadow_inputs[layer] = value.detach() if self.detach_shadow_inputs else value
        return value

    def _observe_output(self, layer: int, value: torch.Tensor, _hook: object) -> torch.Tensor:
        if layer not in self._shadow_inputs:
            raise RuntimeError(f"attention output for layer {layer} arrived before its input")
        prediction = self.shadows[layer](self._shadow_inputs[layer])
        self._shadow_records[layer] = ShadowRecord(prediction, value.detach())
        return prediction if layer in self._replacement_layers else value

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        self._shadow_inputs = {}
        self._shadow_records = {}
        hooks = []
        for layer in range(self.n_layers):
            hooks.extend(
                [
                    (
                        f"blocks.{layer}.ln1.hook_normalized",
                        lambda value, hook, layer=layer: self._capture_input(
                            layer, value, hook
                        ),
                    ),
                    (
                        f"blocks.{layer}.hook_attn_out",
                        lambda value, hook, layer=layer: self._observe_output(
                            layer, value, hook
                        ),
                    ),
                ]
            )
        return self.transformer.run_with_hooks(tokens, fwd_hooks=hooks)

    def shadow_loss(self) -> torch.Tensor:
        if len(self._shadow_records) != self.n_layers:
            raise RuntimeError("run a forward pass before requesting shadow loss")
        return torch.stack(
            [
                functional.mse_loss(
                    self._shadow_records[layer].prediction,
                    self._shadow_records[layer].target,
                )
                for layer in range(self.n_layers)
            ]
        ).mean()

    @torch.no_grad()
    def shadow_metrics(
        self, position_mask: torch.Tensor | None = None
    ) -> list[dict[str, float]]:
        if len(self._shadow_records) != self.n_layers:
            raise RuntimeError("run a forward pass before requesting shadow metrics")
        metrics = []
        for layer in range(self.n_layers):
            record = self._shadow_records[layer]
            prediction = record.prediction
            target = record.target
            if position_mask is not None:
                if position_mask.shape != prediction.shape[:2]:
                    raise ValueError("position mask must have shape [batch, position]")
                prediction = prediction[position_mask]
                target = target[position_mask]
            mse = functional.mse_loss(prediction, target)
            target_power = target.square().mean()
            cosine = functional.cosine_similarity(
                prediction, target, dim=-1, eps=1e-8
            ).mean()
            metrics.append(
                {
                    "layer": layer,
                    "mse": float(mse),
                    "relative_mse": float(mse / target_power.clamp_min(1e-12)),
                    "cosine": float(cosine),
                }
            )
        return metrics
