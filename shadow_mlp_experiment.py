"""Train and ablate MLP students of every attention block."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional

from addition_gpt.data import AdditionBatchGenerator, answer_target_mask
from addition_gpt.model import ModelConfig, build_model
from addition_gpt.shadow_mlp import ShadowConfig, ShadowedTransformer
from evaluate import greedy_answers
from train import answer_loss, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("train", "evaluate"), default="train")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint to evaluate.")
    parser.add_argument("--resume-from", type=Path, help="Experiment checkpoint to resume.")
    parser.add_argument(
        "--teacher-checkpoint",
        type=Path,
        help="Optional ordinary addition checkpoint used to initialize the transformer.",
    )
    parser.add_argument(
        "--freeze-teacher",
        action="store_true",
        help="Distill a fixed --teacher-checkpoint instead of continuing task training.",
    )
    parser.add_argument("--width", type=int, default=3)
    parser.add_argument("--eval-width", type=int, help="Optional length-OOD evaluation width.")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument(
        "--schedule-steps",
        type=int,
        help="LR schedule duration; defaults to --steps and must stay fixed when resuming.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--shadow-learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--shadow-kind", choices=("tokenwise", "causal-prefix"), default="causal-prefix"
    )
    parser.add_argument("--shadow-hidden-dim", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--data-seed", type=int, default=11)
    parser.add_argument("--eval-seed", type=int, default=29)
    parser.add_argument("--eval-examples", type=int, default=1_000)
    parser.add_argument(
        "--eval-split",
        choices=("iid", "carry", "carry-chain", "carry-dependency-chain", "range"),
        default="iid",
    )
    parser.add_argument("--eval-min-operand", type=int, default=0)
    parser.add_argument("--eval-max-operand", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=1_000)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/shadow_mlp"))
    args = parser.parse_args()
    if args.phase == "evaluate" and args.checkpoint is None:
        parser.error("--phase evaluate requires --checkpoint")
    if (
        args.freeze_teacher
        and args.teacher_checkpoint is None
        and args.resume_from is None
        and args.phase == "train"
    ):
        parser.error("--freeze-teacher requires --teacher-checkpoint or --resume-from")
    if args.steps < 1 or args.batch_size < 1 or args.eval_examples < 1:
        parser.error("steps, batch size, and evaluation examples must be positive")
    if args.schedule_steps is not None and args.schedule_steps < 1:
        parser.error("--schedule-steps must be positive")
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    eval_width = args.eval_width or args.width
    if args.eval_min_operand < 0:
        parser.error("--eval-min-operand cannot be negative")
    if args.eval_max_operand is not None and args.eval_max_operand <= args.eval_min_operand:
        parser.error("--eval-max-operand must be greater than --eval-min-operand")
    if args.eval_split in {"carry-chain", "carry-dependency-chain"} and eval_width < 2:
        parser.error(f"--eval-split {args.eval_split} requires an evaluation width of at least 2")
    return args


def git_revision() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, check=False, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else None


def build_experiment(
    model_config: ModelConfig, shadow_config: ShadowConfig, device: str
) -> ShadowedTransformer:
    return ShadowedTransformer(build_model(model_config, device), shadow_config)


def model_config_from_experiment(model: ShadowedTransformer) -> dict[str, int]:
    """Return only the stable, JSON-safe fields used by this repository."""
    return {
        field: int(getattr(model.transformer.cfg, field))
        for field in ModelConfig.__dataclass_fields__
    }


def build_scheduler(
    optimizer: torch.optim.Optimizer, schedule_steps: int, minimum_lr: float
) -> torch.optim.lr_scheduler.LRScheduler:
    """Match the warm-up and cosine schedule used by the baseline trainer."""
    warmup_steps = min(500, schedule_steps)
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.1, total_iters=warmup_steps
            ),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, schedule_steps - warmup_steps),
                eta_min=minimum_lr,
            ),
        ],
        milestones=[warmup_steps],
    )


def replacement_modes(n_layers: int) -> list[tuple[str, frozenset[int]]]:
    """Return teacher, one-layer, and cumulative replacement interventions."""
    modes: list[tuple[str, frozenset[int]]] = [("teacher", frozenset())]
    modes.extend((f"only_layer_{layer}", frozenset({layer})) for layer in range(n_layers))
    modes.extend(
        (f"first_{count}_layers", frozenset(range(count)))
        for count in range(1, n_layers + 1)
    )
    return modes


def evaluation_batch_kwargs(
    split: str, min_operand: int, max_operand: int | None
) -> dict[str, bool | int | None]:
    """Translate an evaluation split into deterministic generator constraints."""
    return {
        "require_carry": split == "carry",
        "require_units_carry_chain": split == "carry-chain",
        "require_carry_dependency_chain": split == "carry-dependency-chain",
        "min_operand": min_operand,
        "max_operand": max_operand,
    }


@torch.no_grad()
def evaluate_mode(
    model: ShadowedTransformer,
    *,
    layers: frozenset[int],
    width: int,
    examples: int,
    batch_size: int,
    seed: int,
    split: str,
    min_operand: int,
    max_operand: int | None,
    device: str,
) -> dict[str, float]:
    generator = AdditionBatchGenerator(width, seed)
    loss_sum = 0.0
    target_count = 0
    digit_correct = 0
    exact_correct = 0
    greedy_correct = 0
    remaining = examples
    model.eval()
    with model.replacing(layers):
        while remaining:
            count = min(batch_size, remaining)
            tokens = generator.batch(
                count, **evaluation_batch_kwargs(split, min_operand, max_operand)
            ).tokens.to(device)
            logits = model(tokens)
            targets = tokens[:, 1:]
            mask = answer_target_mask(tokens)
            per_token_loss = functional.cross_entropy(
                logits[:, :-1].transpose(1, 2), targets, reduction="none"
            )
            loss_sum += float((per_token_loss * mask).sum())
            target_count += int(mask.sum())
            predictions = logits[:, :-1].argmax(dim=-1)
            correct = predictions.eq(targets)
            digit_correct += int((correct & mask).sum())
            exact_correct += int((correct | ~mask).all(dim=1).sum())
            generated = greedy_answers(model, tokens, width)
            expected = tokens[:, -generated.shape[1] :]
            greedy_correct += int(generated.eq(expected).all(dim=1).sum())
            remaining -= count
    return {
        "answer_loss": loss_sum / target_count,
        "teacher_forced_digit_accuracy": digit_correct / target_count,
        "teacher_forced_exact_accuracy": exact_correct / examples,
        "greedy_exact_accuracy": greedy_correct / examples,
    }


@torch.no_grad()
def evaluate_fidelity(
    model: ShadowedTransformer,
    *,
    width: int,
    examples: int,
    batch_size: int,
    seed: int,
    split: str,
    min_operand: int,
    max_operand: int | None,
    device: str,
) -> list[dict[str, float | int]]:
    generator = AdditionBatchGenerator(width, seed)
    totals = [
        {"mse": 0.0, "relative_mse": 0.0, "cosine": 0.0, "examples": 0}
        for _ in range(model.n_layers)
    ]
    remaining = examples
    model.eval()
    with model.replacing(frozenset()):
        while remaining:
            count = min(batch_size, remaining)
            tokens = generator.batch(
                count, **evaluation_batch_kwargs(split, min_operand, max_operand)
            ).tokens.to(device)
            model(tokens)
            answer_positions = torch.zeros(
                tokens.shape, dtype=torch.bool, device=tokens.device
            )
            answer_positions[:, :-1] = answer_target_mask(tokens)
            all_metrics = model.shadow_metrics()
            answer_metrics = model.shadow_metrics(answer_positions)
            for layer, metrics in enumerate(all_metrics):
                totals[layer]["mse"] += metrics["mse"] * count
                totals[layer]["relative_mse"] += metrics["relative_mse"] * count
                totals[layer]["cosine"] += metrics["cosine"] * count
                totals[layer].setdefault("answer_mse", 0.0)
                totals[layer].setdefault("answer_relative_mse", 0.0)
                totals[layer].setdefault("answer_cosine", 0.0)
                totals[layer]["answer_mse"] += answer_metrics[layer]["mse"] * count
                totals[layer]["answer_relative_mse"] += (
                    answer_metrics[layer]["relative_mse"] * count
                )
                totals[layer]["answer_cosine"] += answer_metrics[layer]["cosine"] * count
                totals[layer]["examples"] += count
            remaining -= count
    return [
        {
            "layer": layer,
            "mse": total["mse"] / total["examples"],
            "relative_mse": total["relative_mse"] / total["examples"],
            "cosine": total["cosine"] / total["examples"],
            "answer_mse": total["answer_mse"] / total["examples"],
            "answer_relative_mse": total["answer_relative_mse"] / total["examples"],
            "answer_cosine": total["answer_cosine"] / total["examples"],
        }
        for layer, total in enumerate(totals)
    ]


@torch.no_grad()
def evaluate_experiment(
    model: ShadowedTransformer,
    *,
    width: int,
    examples: int,
    batch_size: int,
    seed: int,
    split: str,
    min_operand: int,
    max_operand: int | None,
    device: str,
) -> dict[str, Any]:
    modes = {}
    for name, layers in replacement_modes(model.n_layers):
        metrics = evaluate_mode(
            model,
            layers=layers,
            width=width,
            examples=examples,
            batch_size=batch_size,
            seed=seed,
            split=split,
            min_operand=min_operand,
            max_operand=max_operand,
            device=device,
        )
        modes[name] = {"replacement_layers": sorted(layers), **metrics}
        print(
            f"mode={name:<15} loss={metrics['answer_loss']:.5f} "
            f"digit={metrics['teacher_forced_digit_accuracy']:.2%} "
            f"exact={metrics['teacher_forced_exact_accuracy']:.2%} "
            f"greedy={metrics['greedy_exact_accuracy']:.2%}"
        )
    return {
        "width": width,
        "examples": examples,
        "seed": seed,
        "split": split,
        "operand_range": [min_operand, max_operand or 10**width],
        "fidelity": evaluate_fidelity(
            model,
            width=width,
            examples=examples,
            batch_size=batch_size,
            seed=seed,
            split=split,
            min_operand=min_operand,
            max_operand=max_operand,
            device=device,
        ),
        "replacement_modes": modes,
    }


def checkpoint_payload(
    model: ShadowedTransformer,
    teacher_optimizer: torch.optim.Optimizer,
    shadow_optimizer: torch.optim.Optimizer,
    teacher_scheduler: torch.optim.lr_scheduler.LRScheduler,
    shadow_scheduler: torch.optim.lr_scheduler.LRScheduler,
    model_config: ModelConfig,
    shadow_config: ShadowConfig,
    args: argparse.Namespace,
    device: str,
    step: int,
    generator: AdditionBatchGenerator,
) -> dict[str, Any]:
    return {
        "transformer_state_dict": model.transformer.state_dict(),
        "shadow_state_dict": model.shadows.state_dict(),
        "teacher_optimizer_state_dict": teacher_optimizer.state_dict(),
        "shadow_optimizer_state_dict": shadow_optimizer.state_dict(),
        "teacher_scheduler_state_dict": teacher_scheduler.state_dict(),
        "shadow_scheduler_state_dict": shadow_scheduler.state_dict(),
        "generator_state": generator.generator.get_state(),
        "model_config": model_config.to_dict(),
        "shadow_config": shadow_config.to_dict(),
        "training": {
            "step": step,
            "width": args.width,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "shadow_learning_rate": args.shadow_learning_rate,
            "schedule_steps": args.schedule_steps or args.steps,
            "data_seed": args.data_seed,
            "freeze_teacher": args.freeze_teacher,
            "device": device,
        },
        "metadata": {
            "git_revision": git_revision(),
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
    }


def load_experiment(checkpoint: Path, device: str) -> tuple[ShadowedTransformer, dict[str, Any]]:
    loaded = torch.load(checkpoint, map_location=device, weights_only=False)
    if not isinstance(loaded, dict):
        raise ValueError("experiment checkpoint is invalid")
    model = build_experiment(
        ModelConfig(**loaded["model_config"]),
        ShadowConfig(**loaded["shadow_config"]),
        device,
    )
    model.transformer.load_state_dict(loaded["transformer_state_dict"])
    model.shadows.load_state_dict(loaded["shadow_state_dict"])
    return model, loaded


def train(args: argparse.Namespace, device: str) -> tuple[ShadowedTransformer, Path]:
    torch.manual_seed(args.seed)
    model_config = ModelConfig(seed=args.seed)
    shadow_config = ShadowConfig(args.shadow_kind, args.shadow_hidden_dim)
    model = build_experiment(model_config, shadow_config, device)
    generator = AdditionBatchGenerator(args.width, args.data_seed)
    if generator.sequence_length > model_config.n_ctx:
        raise ValueError(
            f"width {args.width} needs {generator.sequence_length} tokens, "
            f"but model context is {model_config.n_ctx}"
        )
    if args.teacher_checkpoint is not None:
        loaded_teacher = torch.load(
            args.teacher_checkpoint, map_location=device, weights_only=False
        )
        if ModelConfig(**loaded_teacher["model_config"]) != model_config:
            raise ValueError("teacher checkpoint model configuration does not match this run")
        model.transformer.load_state_dict(loaded_teacher["model_state_dict"])
    if args.freeze_teacher:
        model.transformer.requires_grad_(False)

    teacher_optimizer = torch.optim.AdamW(
        model.transformer.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    shadow_optimizer = torch.optim.AdamW(
        model.shadows.parameters(),
        lr=args.shadow_learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    schedule_steps = args.schedule_steps or args.steps
    teacher_scheduler = build_scheduler(
        teacher_optimizer, schedule_steps, args.learning_rate * 0.1
    )
    shadow_scheduler = build_scheduler(
        shadow_optimizer, schedule_steps, args.shadow_learning_rate * 0.1
    )
    completed_steps = 0
    if args.resume_from is not None:
        resumed_model, loaded = load_experiment(args.resume_from, device)
        if resumed_model.shadow_config != shadow_config:
            raise ValueError("resume checkpoint shadow configuration does not match")
        model.load_state_dict(resumed_model.state_dict())
        training = loaded["training"]
        if training["width"] != args.width or training["batch_size"] != args.batch_size:
            raise ValueError("resume checkpoint data configuration does not match")
        if training["schedule_steps"] != schedule_steps:
            raise ValueError("resume checkpoint schedule duration does not match")
        if bool(training["freeze_teacher"]) != args.freeze_teacher:
            raise ValueError("resume checkpoint teacher-freezing mode does not match")
        teacher_optimizer.load_state_dict(loaded["teacher_optimizer_state_dict"])
        shadow_optimizer.load_state_dict(loaded["shadow_optimizer_state_dict"])
        teacher_scheduler.load_state_dict(loaded["teacher_scheduler_state_dict"])
        shadow_scheduler.load_state_dict(loaded["shadow_scheduler_state_dict"])
        generator.generator.set_state(loaded["generator_state"])
        completed_steps = int(training["step"])
        if completed_steps >= args.steps:
            raise ValueError("--steps must exceed the resumed step")
        print(f"resumed from {args.resume_from} at step {completed_steps}")

    run_dir = args.output_dir / f"{shadow_config.kind}-seed-{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    model.train()
    for step in range(completed_steps + 1, args.steps + 1):
        tokens = generator.batch(args.batch_size).tokens.to(device)
        teacher_optimizer.zero_grad(set_to_none=True)
        shadow_optimizer.zero_grad(set_to_none=True)
        task_loss = answer_loss(model(tokens), tokens)
        shadow_loss = model.shadow_loss()
        (task_loss + shadow_loss).backward()
        torch.nn.utils.clip_grad_norm_(model.transformer.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(model.shadows.parameters(), 1.0)
        teacher_optimizer.step()
        shadow_optimizer.step()
        teacher_scheduler.step()
        shadow_scheduler.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            fidelity = model.shadow_metrics()
            relative = sum(item["relative_mse"] for item in fidelity) / len(fidelity)
            print(
                f"step={step:>6} task_loss={task_loss.item():.5f} "
                f"shadow_mse={shadow_loss.item():.5f} relative_mse={relative:.3f}"
            )
        if step % args.checkpoint_every == 0 and step != args.steps:
            path = run_dir / f"step-{step}.pt"
            torch.save(
                checkpoint_payload(
                    model,
                    teacher_optimizer,
                    shadow_optimizer,
                    teacher_scheduler,
                    shadow_scheduler,
                    model_config,
                    shadow_config,
                    args,
                    device,
                    step,
                    generator,
                ),
                path,
            )
            print(f"saved {path}")

    checkpoint = run_dir / "final.pt"
    torch.save(
        checkpoint_payload(
            model,
            teacher_optimizer,
            shadow_optimizer,
            teacher_scheduler,
            shadow_scheduler,
            model_config,
            shadow_config,
            args,
            device,
            args.steps,
            generator,
        ),
        checkpoint,
    )
    print(f"saved {checkpoint}")
    return model, checkpoint


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    if args.phase == "train":
        model, checkpoint = train(args, device)
    else:
        assert args.checkpoint is not None
        checkpoint = args.checkpoint
        model, _ = load_experiment(checkpoint, device)
    results = evaluate_experiment(
        model,
        width=args.eval_width or args.width,
        examples=args.eval_examples,
        batch_size=args.batch_size,
        seed=args.eval_seed,
        split=args.eval_split,
        min_operand=args.eval_min_operand,
        max_operand=args.eval_max_operand,
        device=device,
    )
    results.update(
        {
            "checkpoint": str(checkpoint),
            "model_config": model_config_from_experiment(model),
            "shadow_config": model.shadow_config.to_dict(),
            "transformer_parameters": sum(
                parameter.numel() for parameter in model.transformer.parameters()
            ),
            "shadow_parameters": sum(parameter.numel() for parameter in model.shadows.parameters()),
        }
    )
    evaluation_label = (
        f"{args.eval_split}-w{args.eval_width or args.width}-seed{args.eval_seed}"
    )
    if args.eval_min_operand or args.eval_max_operand is not None:
        upper = args.eval_max_operand or 10 ** (args.eval_width or args.width)
        evaluation_label += f"-range-{args.eval_min_operand}-{upper}"
    result_path = checkpoint.with_name(
        f"{checkpoint.stem}-evaluation-{evaluation_label}.json"
    )
    result_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"saved {result_path}")


if __name__ == "__main__":
    main()
