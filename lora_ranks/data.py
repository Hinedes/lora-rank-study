# The two prompt templates are adapted from tloen/alpaca-lora and AGI-Edgerunners/LLM-Adapters (Apache-2.0), by way of
# Super-Tuning (MIT). See THIRD_PARTY_NOTICES.md.
"""Downloads, the rebuilt Math17K training file, and the 264 GSM8K test problems."""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any, Sequence

COMMIT = "816657208af4db747803f87ba40a4c71383fed7a"
SOURCE = f"https://raw.githubusercontent.com/AGI-Edgerunners/LLM-Adapters/{COMMIT}/"
FILES = {
    "ft-training_set/math_14k.json": "ea339ad9d38d9f48931f12eb5963ea708a920d5310e7e62771c4d7db8c5f4a4c",
    "dataset/AQuA/test.json": "de677f5f0139340009eb01f17c0db781b4161912cd1f4efa77292f2fcf3478ee",
    "dataset/AddSub/test.json": "62a8662b1ad40879953c4df0e61883a749d03aa3fc5e71f1cdb842b816e139ff",
    "dataset/MultiArith/test.json": "a40f426807c8a563802c2a5b66bda3bcd1eba9c099038fd1199f0dd57de5fd28",
    "dataset/SVAMP/test.json": "ffed015784f738f317c5603177861d044c4fc94e09211d78b25e96d46c656e2c",
    "dataset/SingleEq/test.json": "712b15edb851c97aab42a5de106d94008f94d917366c92537ed5400a8aacb207",
    "dataset/gsm8k/test.json": "2cc616a1e0b23ea1df29370476365cde71c4e0aa823fb06cc194c5a8a9381abe",
}
TRAIN_SHA = "794bf94cac78a5083c07bc30deec6c39538a2af05b4dee80d4e03a760395ced4"
TRAIN_FILE = "math_17k.json"
CUTOFF_LEN = 256
TEST_PROBLEMS = 264
SOLUTION_TOKENS = 23_235  # counted on the 264 solutions with the Llama 3 tokenizer
ALL_TOKENS = 47_033


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(content)
    os.replace(partial, path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(directory: Path) -> Path:
    """Download what is missing, check every file, build Math17K. Returns the training file."""

    for name, expected in FILES.items():
        path = directory / name
        if not path.exists():
            print("downloading", name, flush=True)
            with urllib.request.urlopen(SOURCE + name, timeout=120) as response:
                write_atomic(path, response.read())
        if sha256(path) != expected:
            raise RuntimeError(f"{path} is not the expected file; delete it and run again")
    train = directory / TRAIN_FILE
    if not train.exists():
        order = read_json(Path(__file__).with_name("math17k_order.json"))
        sets = {name: read_json(directory / "dataset" / name / "test.json") for name in {name for name, _ in order}}
        rows = read_json(directory / "ft-training_set/math_14k.json") + [sets[name][index] for name, index in order]
        write_atomic(train, (json.dumps(rows, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    if sha256(train) != TRAIN_SHA:
        raise RuntimeError(f"{train} is not the expected Math17K; delete it and run again")
    return train


def test_problems(directory: Path) -> list[dict[str, Any]]:
    """GSM8K test problems that do not occur in the training file."""

    def plain(text: str) -> str:
        return re.sub(r"\s+", " ", str(text)).strip().lower()

    seen = {plain(row["instruction"]) for row in read_json(directory / TRAIN_FILE)}
    rows = [row for row in read_json(directory / "dataset/gsm8k/test.json") if plain(row["instruction"]) not in seen]
    if len(rows) != TEST_PROBLEMS:
        raise RuntimeError(f"found {len(rows)} unseen GSM8K problems, expected {TEST_PROBLEMS}")
    return rows


def training_prompt(row: dict[str, Any]) -> str:
    """Training text. The spaces at line ends are part of the original template; they change the tokens."""

    if row["input"]:
        return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

                ### Instruction:
                {row["instruction"]}
                
                ### Input:
                {row["input"]}
                
                ### Response:
                {row["output"]}"""
    return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.  

                ### Instruction:
                {row["instruction"]}
                
                ### Response:
                {row["output"]}"""


def question_prompt(row: dict[str, Any]) -> str:
    """What the model sees when it has to solve a problem by itself."""

    if row["input"]:
        return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

                ### Instruction:
                {row["instruction"]}

                ### Input:
                {row["input"]}

                ### Response:
                """
    return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

                ### Instruction:
                {row["instruction"]}

                ### Response:
                """


def tokenize(tokenizer: Any, row: dict[str, Any]) -> list[int]:
    ids = list(tokenizer(training_prompt(row), truncation=True, max_length=CUTOFF_LEN)["input_ids"])
    if ids[-1] != tokenizer.eos_token_id and len(ids) < CUTOFF_LEN:
        ids.append(int(tokenizer.eos_token_id))
    return ids


def encode_solutions(tokenizer: Any, rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Token ids plus the index where the solution starts.

    That is one token before the length of the prompt alone: the prompt ends in spaces, and with a solution behind
    them those spaces merge into the solution's first token.
    """

    encoded = []
    for row in rows:
        ids = tokenize(tokenizer, row)
        start = len(tokenizer(training_prompt({**row, "output": ""}))["input_ids"]) - 1
        if not 1 <= start < len(ids):
            raise ValueError("a problem has no solution tokens inside the cutoff")
        encoded.append({"input_ids": ids, "start": start})
    return encoded


def check_counts(encoded: Sequence[dict[str, Any]]) -> None:
    found = (sum(len(row["input_ids"]) - row["start"] for row in encoded), sum(len(row["input_ids"]) for row in encoded))
    if found != (SOLUTION_TOKENS, ALL_TOKENS):
        raise RuntimeError(f"{found} solution/all tokens, expected {(SOLUTION_TOKENS, ALL_TOKENS)}: wrong tokenizer?")
