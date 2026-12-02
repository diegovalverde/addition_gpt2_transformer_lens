"""Run or export the genuinely attention-free addition model."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from addition_gpt.attention_free import export_attention_free, load_attention_free
from addition_gpt.data import decode_answer, encode_addition
from evaluate import greedy_answers
from train import resolve_device


def parse_problem(value: str) -> tuple[int, int]:
    try:
        left, right = value.split("+", maxsplit=1)
        return int(left), int(right)
    except ValueError as error:
        raise argparse.ArgumentTypeError("problems must look like 123+456") from error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--export", type=Path, help="Write an attention-free-only checkpoint.")
    parser.add_argument("--width", type=int, default=3)
    parser.add_argument(
        "--problem",
        action="append",
        type=parse_problem,
        help="Addition to run, for example --problem 123+456. May be repeated.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint = args.checkpoint
    if args.export is not None:
        checkpoint = export_attention_free(checkpoint, args.export, device)
        print(f"exported attention-free checkpoint to {checkpoint}")
    model = load_attention_free(checkpoint, device)
    model.eval()
    problems = args.problem or [(123, 456), (999, 1), (587, 768)]
    limit = 10**args.width
    if any(left < 0 or right < 0 or left >= limit or right >= limit for left, right in problems):
        raise ValueError(f"operands must be in [0, {limit}) for width {args.width}")
    tokens = torch.tensor(
        [encode_addition(left, right, args.width) for left, right in problems],
        device=device,
    )
    generated = greedy_answers(model, tokens, args.width)
    for (left, right), answer in zip(problems, generated):
        predicted = decode_answer(answer.cpu(), args.width)
        print(f"{left} + {right} = {predicted} (expected {left + right})")
    print(f"parameters={sum(parameter.numel() for parameter in model.parameters())}")


if __name__ == "__main__":
    main()
