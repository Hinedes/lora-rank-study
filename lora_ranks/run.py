"""The whole study. Run it again after any interruption: finished steps are skipped.

  python -m lora_ranks.run --runs runs
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from .data import prepare, read_json, write_atomic

MODEL = "meta-llama/Llama-3.2-1B"
REVISION = "5d853ed7d16ac794afa8f5c9c7f59f4e9c950954"
PLAN = [(rank, 3001) for rank in (1, 2, 3, 6, 11)] + [(rank, seed) for seed in (3002, 3003) for rank in (1, 3, 11)]


def call(module: str, *arguments: str) -> None:
    subprocess.run([sys.executable, "-m", f"lora_ranks.{module}", *arguments], check=True)


def table(base: dict[str, Any], scores: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every LoRA against the plain model, and against the largest rank trained with the same seed."""

    def share(part: float, whole: float) -> Optional[float]:
        return round(100 * part / whole, 1) if whole > 0 else None

    rows = []
    for item in sorted(scores, key=lambda item: (item["seed"], item["rank"])):
        largest = max((other for other in scores if other["seed"] == item["seed"]), key=lambda other: other["rank"])
        rows.append({
            "seed": item["seed"], "rank": item["rank"], "trainable_numbers": item["trainable_numbers"],
            "loss": item["loss"], "loss_gain": base["loss"] - item["loss"],
            "loss_gain_kept_pct": share(base["loss"] - item["loss"], base["loss"] - largest["loss"]),
            "solved": item["solved"], "problems": item["problems"],
            "solved_gain_kept_pct": share(item["solved"] - base["solved"], largest["solved"] - base["solved"]),
            "empty_answers": item["empty_answers"],
        })
    return rows


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args(argv)

    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("this needs an NVIDIA GPU with bfloat16 support")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # one GPU, also on a machine with several
    train_file = prepare(args.data)
    source = ["--model", args.model, "--revision", args.revision]
    places = [args.runs / f"rank{rank}_seed{seed}" for rank, seed in PLAN]

    base = args.runs / "plain_model"
    if not (base / "score.json").exists():
        print("== scoring the plain model", flush=True)
        call("score", *source, "--data", str(args.data), "--out", str(base))
    for (rank, seed), place in zip(PLAN, places):
        if not (place / "lora").exists():
            print(f"== training rank {rank}, seed {seed}", flush=True)
            place.mkdir(parents=True, exist_ok=True)
            call("train", *source, "--data", str(train_file), "--out", str(place / "lora"), "--rank", str(rank),
                 "--seed", str(seed))
        if not (place / "score.json").exists():
            print(f"== scoring rank {rank}, seed {seed}", flush=True)
            call("score", *source, "--data", str(args.data), "--out", str(place), "--lora", str(place / "lora"))

    rows = table(read_json(base / "score.json"), [read_json(place / "score.json") for place in places])
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_atomic(args.runs / "results.csv", text.getvalue().encode("utf-8"))
    print(text.getvalue())
    print("Wrote", args.runs / "results.csv")


if __name__ == "__main__":
    main()
