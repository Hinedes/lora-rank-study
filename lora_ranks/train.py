# Training setup adapted from tloen/alpaca-lora and AGI-Edgerunners/LLM-Adapters (Apache-2.0), by way of Super-Tuning
# (MIT). Rewritten for this study. See THIRD_PARTY_NOTICES.md.
"""Train one LoRA. Works in <out>.partial and renames it at the end, so a finished directory is always complete."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Optional, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402
import transformers  # noqa: E402
from datasets import load_dataset  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402

from .data import tokenize  # noqa: E402

LAYERS = ("gate_proj", "up_proj", "down_proj")
ALPHA_PER_RANK = 2
LEARNING_RATE = 1e-4
STEPS = 500
WARMUP = 100
VALIDATION_PROBLEMS = 120
SPLIT_SEED = 42


def lora_size(config: Any, rank: int) -> int:
    return 3 * config.num_hidden_layers * rank * (config.hidden_size + config.intermediate_size)


class HideFirstToken:
    """Pads a batch and removes each text's first token from the loss: nothing real comes before it."""

    def __init__(self, tokenizer: Any) -> None:
        self.pad = transformers.DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True)

    def __call__(self, features: Sequence[dict[str, Any]]) -> Any:
        batch = self.pad(features)
        first = batch["attention_mask"].argmax(dim=1)
        batch["labels"][torch.arange(len(first)), first] = -100
        return batch


def load_tokenizer(model: str, revision: str) -> Any:
    tokenizer = transformers.AutoTokenizer.from_pretrained(model, revision=revision or None)
    tokenizer.pad_token_id = 0
    tokenizer.padding_side = "left"
    return tokenizer


def train(model_name: str, revision: str, data: Path, out: Path, rank: int, seed: int, steps: int = STEPS,
          warmup: int = WARMUP, validation: int = VALIDATION_PROBLEMS, learning_rate: float = LEARNING_RATE) -> None:
    if out.exists():
        raise SystemExit(f"{out} already exists")
    work = out.with_name(out.name + ".partial")
    shutil.rmtree(work, ignore_errors=True)  # an interrupted training starts over, so it ends in the same place
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cuda = torch.cuda.is_available()
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision or None, torch_dtype=torch.bfloat16 if cuda else torch.float32,
        device_map={"": 0} if cuda else None, attn_implementation="sdpa")
    tokenizer = load_tokenizer(model_name, revision)
    config = LoraConfig(r=rank, lora_alpha=ALPHA_PER_RANK * rank, target_modules=list(LAYERS), lora_dropout=0.0,
                        bias="none", task_type="CAUSAL_LM")
    torch.manual_seed(seed)
    model = get_peft_model(model, config)
    weights = [p for p in model.parameters() if p.requires_grad]
    size = sum(p.numel() for p in weights)
    if size != lora_size(model.config, rank):
        raise RuntimeError(f"LoRA trains {size} numbers, expected {lora_size(model.config, rank)}")

    def encode(row: dict[str, Any]) -> dict[str, Any]:
        ids = tokenize(tokenizer, row)
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": list(ids)}

    split = load_dataset("json", data_files=str(data))["train"].train_test_split(
        test_size=validation, shuffle=True, seed=SPLIT_SEED)
    model.config.use_cache = False
    trainer = transformers.Trainer(
        model=model,
        train_dataset=split["train"].shuffle(seed=seed).map(encode),
        eval_dataset=split["test"].shuffle(seed=seed).map(encode),
        data_collator=HideFirstToken(tokenizer),
        optimizers=(torch.optim.AdamW(weights, lr=learning_rate, weight_decay=0.0), None),
        args=transformers.TrainingArguments(
            output_dir=str(work), max_steps=steps, warmup_steps=warmup, learning_rate=learning_rate, seed=seed,
            per_device_train_batch_size=16, per_device_eval_batch_size=16, bf16=cuda, logging_steps=10,
            eval_strategy="steps", eval_steps=50, save_strategy="steps", save_steps=50, save_total_limit=1,
            load_best_model_at_end=True, report_to="none"),
    )
    trainer.train()
    model.save_pretrained(work)
    for checkpoint in work.glob("checkpoint-*"):
        shutil.rmtree(checkpoint)
    (work / "run.json").write_text(json.dumps({
        "model": model_name, "revision": revision, "rank": rank, "seed": seed, "learning_rate": learning_rate,
        "steps": steps, "trainable_numbers": size, "layers": list(LAYERS),
        "best_step": int(trainer.state.best_model_checkpoint.rsplit("-", 1)[1]),
    }, indent=2) + "\n", encoding="utf-8")
    os.replace(work, out)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default="")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    train(args.model, args.revision, args.data, args.out, args.rank, args.seed)


if __name__ == "__main__":
    main()
