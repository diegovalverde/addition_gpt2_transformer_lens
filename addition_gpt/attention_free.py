"""A GPT-2-style inference model whose attention blocks are removed."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from addition_gpt.model import ModelConfig, build_model
from addition_gpt.shadow_mlp import ShadowConfig, ShadowedTransformer


class AttentionFreeBlock(nn.Module):
    """Pre-norm transformer block with a shadow in place of attention."""

    def __init__(
        self,
        ln1: nn.Module,
        shadow: nn.Module,
        ln2: nn.Module,
        mlp: nn.Module,
    ) -> None:
        super().__init__()
        self.shadow_norm_eps = float(ln1.eps)
        self.shadow_norm_dtype = ln1.cfg.dtype
        self.shadow = shadow
        self.ln2 = ln2
        self.mlp = mlp

    def normalize_shadow_input(self, residual: torch.Tensor) -> torch.Tensor:
        """Reproduce ``ln1.hook_normalized`` before learned scale and bias."""
        value = residual
        if self.shadow_norm_dtype not in (torch.float32, torch.float64):
            value = value.to(torch.float32)
        value = value - value.mean(dim=-1, keepdim=True)
        scale = (value.square().mean(dim=-1, keepdim=True) + self.shadow_norm_eps).sqrt()
        return (value / scale).to(self.shadow_norm_dtype)

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        shadow_out = self.shadow(self.normalize_shadow_input(residual))
        residual_mid = residual + shadow_out
        return residual_mid + self.mlp(self.ln2(residual_mid))


class AttentionFreeTransformer(nn.Module):
    """Inference-only transformer retaining no attention modules or weights."""

    def __init__(self, shadowed: ShadowedTransformer) -> None:
        super().__init__()
        transformer = shadowed.transformer
        self._validate_supported_architecture(transformer.cfg)
        self.model_config = ModelConfig(
            **{
                field: int(getattr(transformer.cfg, field))
                for field in ModelConfig.__dataclass_fields__
            }
        )
        self.shadow_config = shadowed.shadow_config
        self.embed = transformer.embed
        self.pos_embed = transformer.pos_embed
        self.blocks = nn.ModuleList(
            AttentionFreeBlock(block.ln1, shadow, block.ln2, block.mlp)
            for block, shadow in zip(transformer.blocks, shadowed.shadows, strict=True)
        )
        self.ln_final = transformer.ln_final
        self.unembed = transformer.unembed

    @staticmethod
    def _validate_supported_architecture(config: Any) -> None:
        unsupported = []
        if config.positional_embedding_type != "standard":
            unsupported.append("non-standard positional embeddings")
        if config.attn_only:
            unsupported.append("attention-only blocks")
        if config.parallel_attn_mlp:
            unsupported.append("parallel attention/MLP blocks")
        if config.use_normalization_before_and_after:
            unsupported.append("sandwich normalization")
        if config.original_architecture is not None:
            unsupported.append(f"post-norm architecture {config.original_architecture}")
        if config.post_embedding_ln:
            unsupported.append("post-embedding normalization")
        if config.output_logits_soft_cap > 0:
            unsupported.append("logit soft-capping")
        if unsupported:
            raise ValueError(
                "attention-free inference currently supports the experiment's "
                f"standard pre-norm GPT-2 architecture, not: {', '.join(unsupported)}"
            )

    @property
    def n_layers(self) -> int:
        return len(self.blocks)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [batch, position]")
        if tokens.shape[1] > self.model_config.n_ctx:
            raise ValueError(
                f"sequence length {tokens.shape[1]} exceeds context {self.model_config.n_ctx}"
            )
        device = next(self.embed.parameters()).device
        tokens = tokens.to(device)
        residual = self.embed(tokens) + self.pos_embed(tokens)
        for block in self.blocks:
            residual = block(residual)
        return self.unembed(self.ln_final(residual))


def build_attention_free_from_payload(
    loaded: dict[str, Any], device: str
) -> AttentionFreeTransformer:
    """Build from either a training checkpoint or an exported inference checkpoint."""
    model_config = ModelConfig(**loaded["model_config"])
    shadow_config = ShadowConfig(**loaded["shadow_config"])
    transformer = build_model(model_config, device)
    shadowed = ShadowedTransformer(transformer, shadow_config)
    if "attention_free_state_dict" in loaded:
        model = AttentionFreeTransformer(shadowed)
        model.load_state_dict(loaded["attention_free_state_dict"])
        return model
    transformer.load_state_dict(loaded["transformer_state_dict"])
    shadowed.shadows.load_state_dict(loaded["shadow_state_dict"])
    return AttentionFreeTransformer(shadowed)


def load_attention_free(checkpoint: str | Path, device: str) -> AttentionFreeTransformer:
    loaded = torch.load(checkpoint, map_location=device, weights_only=False)
    if not isinstance(loaded, dict):
        raise ValueError("checkpoint is invalid")
    return build_attention_free_from_payload(loaded, device)


def export_attention_free(
    source_checkpoint: str | Path,
    output_checkpoint: str | Path,
    device: str = "cpu",
) -> Path:
    """Write a compact checkpoint containing no attention parameters."""
    source = Path(source_checkpoint)
    output = Path(output_checkpoint)
    loaded = torch.load(source, map_location=device, weights_only=False)
    if not isinstance(loaded, dict):
        raise ValueError("source checkpoint is invalid")
    model = build_attention_free_from_payload(loaded, device)
    state = model.state_dict()
    if any("attn" in name for name in state):
        raise RuntimeError("attention parameter unexpectedly entered the exported state")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "attention_free_state_dict": state,
            "model_config": model.model_config.to_dict(),
            "shadow_config": model.shadow_config.to_dict(),
            "source_checkpoint": str(source),
            "metadata": loaded.get("metadata", {}),
        },
        output,
    )
    return output
