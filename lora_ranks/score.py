# Generation settings and answer parsing adapted from AGI-Edgerunners/LLM-Adapters (Apache-2.0), by way of Super-Tuning
# (MIT). See THIRD_PARTY_NOTICES.md.
"""Two scores on the same 264 problems: loss on the written solution, and problems the model solves by itself."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
import transformers
from peft import PeftModel

from .data import check_counts, encode_solutions, question_prompt, read_json, test_problems, write_atomic
from .train import load_tokenizer


def load_model(name: str, revision: str, lora: Optional[Path]) -> Any:
    cuda = torch.cuda.is_available()
    model = transformers.AutoModelForCausalLM.from_pretrained(
        name, revision=revision or None, torch_dtype=torch.bfloat16 if cuda else torch.float32,
        device_map={"": 0} if cuda else None)
    return (PeftModel.from_pretrained(model, str(lora)) if lora else model).eval()


@torch.no_grad()
def solution_loss(model: Any, encoded: Sequence[dict[str, Any]], batch_size: int = 8) -> list[tuple[float, int]]:
    """Per problem: summed loss over the solution's tokens, and how many there are."""

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    device = next(base.parameters()).device
    out = []
    for begin in range(0, len(encoded), batch_size):
        rows = encoded[begin:begin + batch_size]
        ids = torch.zeros((len(rows), max(len(row["input_ids"]) for row in rows)), dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for index, row in enumerate(rows):
            ids[index, :len(row["input_ids"])] = torch.tensor(row["input_ids"], device=device)
            mask[index, :len(row["input_ids"])] = 1
        hidden = base.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        for index, row in enumerate(rows):
            length, start = len(row["input_ids"]), row["start"]
            logits = base.lm_head(hidden[index, start - 1:length - 1]).float()
            loss = torch.nn.functional.cross_entropy(logits, ids[index, start:length], reduction="sum")
            out.append((float(loss), length - start))
    return out


def last_number(text: str) -> Optional[float]:
    found = re.findall(r"-?\d+\.?\d*", text.replace(",", ""))
    return float(found[-1]) if found else None


def is_solved(text: str, answer: Any) -> bool:
    number = last_number(text)
    return number is not None and abs(float(answer) - number) <= 0.001


def until_end(ids: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Cut at the first end token from ``start`` on. Only padding follows it, and token 0 would decode to "!"."""

    found = (ids[start:] == end).nonzero()
    return ids[:start + int(found[0])] if len(found) else ids


@torch.no_grad()
def solve(model: Any, tokenizer: Any, problems: Sequence[dict[str, Any]], path: Path, batch_size: int = 16,
          max_new_tokens: int = 256) -> list[dict[str, Any]]:
    """Beam search with 4 beams. Whole batches are appended to ``path``, so a restart goes on at the next batch."""

    done = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                done.append(json.loads(line))
            except json.JSONDecodeError:
                break  # the line being written when the machine stopped
    keep = len(done) if len(done) == len(problems) else len(done) // batch_size * batch_size
    done = done[:keep]
    write_atomic(path, "".join(json.dumps(row) + "\n" for row in done).encode("utf-8"))
    settings = transformers.GenerationConfig(num_beams=4, do_sample=False, pad_token_id=tokenizer.pad_token_id,
                                             eos_token_id=tokenizer.eos_token_id)
    device = next(model.parameters()).device
    for begin in range(keep, len(problems), batch_size):
        rows = problems[begin:begin + batch_size]
        inputs = tokenizer([question_prompt(row) for row in rows], return_tensors="pt", padding=True).to(device)
        output = model.generate(**inputs, generation_config=settings, max_new_tokens=max_new_tokens, use_cache=True)
        fresh = []
        for offset, (row, ids) in enumerate(zip(rows, output)):
            ids = until_end(ids, inputs["input_ids"].shape[1], tokenizer.eos_token_id)
            text = tokenizer.decode(ids, skip_special_tokens=True).split("### Response:", 1)[-1].strip()
            fresh.append({"index": begin + offset, "answer": row["answer"], "text": text,
                          "solved": is_solved(text, row["answer"])})
        with path.open("a", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(row) + "\n" for row in fresh))
        done += fresh
        print(f"  {len(done)}/{len(problems)} problems", flush=True)
    return done


def score(model_name: str, revision: str, data: Path, out: Path, lora: Optional[Path]) -> None:
    problems = test_problems(data)
    tokenizer = load_tokenizer(model_name, revision)
    encoded = encode_solutions(tokenizer, problems)
    check_counts(encoded)
    model = load_model(model_name, revision, lora)
    out.mkdir(parents=True, exist_ok=True)
    losses = solution_loss(model, encoded)
    answers = solve(model, tokenizer, problems, out / "answers.jsonl")
    result = {"loss": sum(loss for loss, _ in losses) / sum(count for _, count in losses),
              "solved": sum(row["solved"] for row in answers), "problems": len(answers),
              "empty_answers": sum(not row["text"] for row in answers), "loss_per_problem": losses}
    result.update(read_json(lora / "run.json") if lora else {"model": model_name, "revision": revision, "rank": 0})
    write_atomic(out / "score.json", (json.dumps(result, indent=2) + "\n").encode("utf-8"))


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default="")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lora", type=Path, default=None, help="leave out to score the plain model")
    args = parser.parse_args(argv)
    score(args.model, args.revision, args.data, args.out, args.lora)


if __name__ == "__main__":
    main()
