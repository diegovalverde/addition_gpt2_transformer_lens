import torch
import torch.nn.functional as functional

from addition_gpt.attention_free import (
    AttentionFreeTransformer,
    export_attention_free,
    load_attention_free,
)
from addition_gpt.data import AdditionBatchGenerator
from addition_gpt.model import ModelConfig, build_model
from addition_gpt.shadow_mlp import (
    CausalPrefixShadowMLP,
    ShadowConfig,
    ShadowedTransformer,
    TokenwiseShadowMLP,
)
from shadow_mlp_experiment import evaluation_batch_kwargs, replacement_modes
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


def test_vectorized_causal_prefix_matches_literal_padded_mlp() -> None:
    torch.manual_seed(2)
    shadow = CausalPrefixShadowMLP(d_model=4, n_ctx=6, hidden_dim=8)
    inputs = torch.randn(2, 5, 4)
    expected = []
    for position in range(inputs.shape[1]):
        prefix = inputs[:, : position + 1].reshape(inputs.shape[0], -1)
        padded = functional.pad(prefix, (0, (shadow.n_ctx - position - 1) * shadow.d_model))
        positions = torch.full((inputs.shape[0],), position, dtype=torch.long)
        features = torch.cat((padded, shadow.position_embedding(positions)), dim=-1)
        hidden = functional.gelu(shadow.input_layer(features))
        expected.append(shadow.output_layer(hidden))
    expected_outputs = torch.stack(expected, dim=1)
    assert torch.allclose(shadow(inputs), expected_outputs, atol=1e-6, rtol=1e-5)


def test_shadow_distillation_gradients_do_not_reach_teacher() -> None:
    model = tiny_shadowed_model()
    tokens = AdditionBatchGenerator(width=1, seed=4).batch(4).tokens
    model(tokens)
    model.shadow_loss().backward()
    assert all(parameter.grad is None for parameter in model.transformer.parameters())
    assert any(parameter.grad is not None for parameter in model.shadows.parameters())


def test_observation_hooks_do_not_change_teacher_logits() -> None:
    model = tiny_shadowed_model()
    tokens = AdditionBatchGenerator(width=1, seed=4).batch(4).tokens
    raw_logits = model.transformer(tokens)
    observed_logits = model(tokens)
    assert torch.equal(raw_logits, observed_logits)


def test_parameter_matched_tokenwise_control_is_exact() -> None:
    tokenwise = TokenwiseShadowMLP(d_model=128, hidden_dim=4096)
    causal = CausalPrefixShadowMLP(d_model=128, n_ctx=30, hidden_dim=256)
    assert sum(parameter.numel() for parameter in tokenwise.parameters()) == sum(
        parameter.numel() for parameter in causal.parameters()
    )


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


def test_attention_free_logits_match_all_shadow_replacement() -> None:
    shadowed = tiny_shadowed_model("causal-prefix")
    tokens = AdditionBatchGenerator(width=1, seed=4).batch(4).tokens
    with shadowed.replacing(frozenset(range(shadowed.n_layers))):
        replacement_logits = shadowed(tokens)
    attention_free = AttentionFreeTransformer(shadowed)
    assert torch.equal(attention_free(tokens), replacement_logits)


def test_attention_free_state_has_no_attention_parameters() -> None:
    attention_free = AttentionFreeTransformer(tiny_shadowed_model("causal-prefix"))
    assert not any("attn" in name for name in attention_free.state_dict())
    assert not any("attn" in name for name, _ in attention_free.named_modules())


def test_exported_attention_free_checkpoint_round_trips(tmp_path) -> None:
    shadowed = tiny_shadowed_model("causal-prefix")
    tokens = AdditionBatchGenerator(width=1, seed=4).batch(4).tokens
    source = tmp_path / "experiment.pt"
    exported = tmp_path / "attention-free.pt"
    torch.save(
        {
            "transformer_state_dict": shadowed.transformer.state_dict(),
            "shadow_state_dict": shadowed.shadows.state_dict(),
            "model_config": {
                field: int(getattr(shadowed.transformer.cfg, field))
                for field in ModelConfig.__dataclass_fields__
            },
            "shadow_config": shadowed.shadow_config.to_dict(),
        },
        source,
    )
    expected = AttentionFreeTransformer(shadowed)(tokens)
    export_attention_free(source, exported)
    loaded = torch.load(exported, weights_only=False)
    assert not any("attn" in name for name in loaded["attention_free_state_dict"])
    assert torch.equal(load_attention_free(exported, "cpu")(tokens), expected)


def test_replacement_modes_cover_single_and_progressive_swaps() -> None:
    modes = dict(replacement_modes(3))
    assert modes["teacher"] == frozenset()
    assert modes["only_layer_2"] == frozenset({2})
    assert modes["first_2_layers"] == frozenset({0, 1})
    assert modes["first_3_layers"] == frozenset({0, 1, 2})


def test_evaluation_splits_map_to_generator_constraints() -> None:
    chain = evaluation_batch_kwargs("carry-chain", 100, 200)
    assert chain == {
        "require_carry": False,
        "require_units_carry_chain": True,
        "require_carry_dependency_chain": False,
        "min_operand": 100,
        "max_operand": 200,
    }
