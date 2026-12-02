import torch

from addition_gpt.data import AdditionBatchGenerator
from addition_gpt.model import ModelConfig, build_model
from addition_gpt.shadow_mlp import (
    CausalPrefixShadowMLP,
    ShadowConfig,
    ShadowedTransformer,
    TokenwiseShadowMLP,
)
from shadow_mlp_experiment import replacement_modes
from train import answer_loss


def tiny_shadowed_model(kind: str = "tokenwise") -> ShadowedTransformer:
    config = ModelConfig(
        n_layers=2,
        n_heads=2,
        d_model=16,
        d_head=8,
        d_mlp=32,
        n_ctx=12,
        seed=3,
    )
    return ShadowedTransformer(build_model(config, "cpu"), ShadowConfig(kind, 24))


def test_tokenwise_control_cannot_read_other_positions() -> None:
    torch.manual_seed(1)
    shadow = TokenwiseShadowMLP(d_model=4, hidden_dim=8)
    inputs = torch.randn(2, 5, 4)
    changed = inputs.clone()
    changed[:, 1] += 100
    original_outputs = shadow(inputs)
    changed_outputs = shadow(changed)
    assert torch.equal(original_outputs[:, 0], changed_outputs[:, 0])
    assert torch.equal(original_outputs[:, 2:], changed_outputs[:, 2:])


def test_causal_prefix_mlp_cannot_read_the_future() -> None:
    torch.manual_seed(1)
    shadow = CausalPrefixShadowMLP(d_model=4, n_ctx=6, hidden_dim=8)
    inputs = torch.randn(2, 5, 4)
    changed = inputs.clone()
    changed[:, 3:] += 100
    original_outputs = shadow(inputs)
    changed_outputs = shadow(changed)
    assert torch.equal(original_outputs[:, :3], changed_outputs[:, :3])
    assert not torch.equal(original_outputs[:, 3:], changed_outputs[:, 3:])


def test_shadow_distillation_gradients_do_not_reach_teacher() -> None:
    model = tiny_shadowed_model()
    tokens = AdditionBatchGenerator(width=1, seed=4).batch(4).tokens
    model(tokens)
    model.shadow_loss().backward()
    assert all(parameter.grad is None for parameter in model.transformer.parameters())
    assert any(parameter.grad is not None for parameter in model.shadows.parameters())


def test_teacher_task_gradients_do_not_reach_unused_shadows() -> None:
    model = tiny_shadowed_model()
    tokens = AdditionBatchGenerator(width=1, seed=4).batch(4).tokens
    loss = answer_loss(model(tokens), tokens)
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.transformer.parameters())
    assert all(parameter.grad is None for parameter in model.shadows.parameters())


def test_replacement_changes_logits_and_restores_teacher_mode() -> None:
    model = tiny_shadowed_model()
    tokens = AdditionBatchGenerator(width=1, seed=4).batch(4).tokens
    teacher_logits = model(tokens)
    with model.replacing(frozenset({0, 1})):
        replaced_logits = model(tokens)
    restored_logits = model(tokens)
    assert not torch.equal(teacher_logits, replaced_logits)
    assert torch.equal(teacher_logits, restored_logits)


def test_replacement_modes_cover_single_and_progressive_swaps() -> None:
    modes = dict(replacement_modes(3))
    assert modes["teacher"] == frozenset()
    assert modes["only_layer_2"] == frozenset({2})
    assert modes["first_2_layers"] == frozenset({0, 1})
    assert modes["first_3_layers"] == frozenset({0, 1, 2})
