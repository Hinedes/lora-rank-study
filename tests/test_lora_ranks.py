"""CPU tests: no download, no GPU. A tiny random model goes through the real train and score code."""

import json
from pathlib import Path

import pytest
import torch
from peft import PeftModel
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from lora_ranks import data, run, score, train


def problems(count, offset=0):
    return [{"instruction": f"Tom has {i} apples and buys {i + 1} more. How many apples?", "input": "",
             "output": f"\nA: {i} + {i + 1} = {2 * i + 1}. The answer is {2 * i + 1}.", "answer": str(2 * i + 1)}
            for i in range(offset, offset + count)]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = tmp_path_factory.mktemp("model")
    core = Tokenizer(models.BPE())
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    core.decoder = decoders.ByteLevel()
    core.train_from_iterator([data.training_prompt(row) for row in problems(40)],
                             trainers.BpeTrainer(vocab_size=400, special_tokens=["<pad>", "<bos>", "<eos>"],
                                                 initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    core.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 1)])
    PreTrainedTokenizerFast(tokenizer_object=core, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>",
                            model_input_names=["input_ids", "attention_mask"]).save_pretrained(path)
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=len(core.get_vocab()), hidden_size=32, intermediate_size=64,
                                 num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                 max_position_embeddings=512, bos_token_id=1, eos_token_id=2,
                                 pad_token_id=0)).save_pretrained(path)
    return str(path)


def test_plan_is_the_five_ranks_and_two_repeats():
    assert [rank for rank, seed in run.PLAN if seed == 3001] == [1, 2, 3, 6, 11]
    assert [rank for rank, seed in run.PLAN if seed == 3002] == [1, 3, 11]
    assert [rank for rank, seed in run.PLAN if seed == 3003] == [1, 3, 11]
    assert train.LEARNING_RATE == 1e-4 and train.STEPS == 500
    llama = LlamaConfig(num_hidden_layers=16, hidden_size=2048, intermediate_size=8192)
    assert train.lora_size(llama, 1) == 491_520


def test_order_file_points_into_the_benchmarks():
    order = json.loads(Path(data.__file__).with_name("math17k_order.json").read_text())
    assert len(order) == 3251
    assert {name for name, _ in order} == {"AQuA", "AddSub", "MultiArith", "SVAMP", "SingleEq", "gsm8k"}
    assert max(index for name, index in order if name == "gsm8k") < 1055  # the test problems come after these


def test_a_changed_download_is_refused(tmp_path):
    name = next(iter(data.FILES))
    data.write_atomic(tmp_path / name, b"[]")
    with pytest.raises(RuntimeError, match="not the expected file"):
        data.prepare(tmp_path)


def test_wrong_token_counts_are_refused():
    with pytest.raises(RuntimeError, match="wrong tokenizer"):
        data.check_counts([{"input_ids": [1, 2, 3], "start": 1}])


def test_first_real_token_is_hidden_from_the_loss(tiny):
    batch = train.HideFirstToken(train.load_tokenizer(tiny, ""))(
        [{"input_ids": [1, 5, 6], "attention_mask": [1] * 3, "labels": [1, 5, 6]},
         {"input_ids": list(range(1, 9)), "attention_mask": [1] * 8, "labels": list(range(1, 9))}])
    assert batch["labels"][0].tolist() == [-100] * 6 + [5, 6]
    assert batch["labels"][1].tolist() == [-100, 2, 3, 4, 5, 6, 7, 8]


@pytest.mark.parametrize("text, answer, solved", [("The answer is $1,480.", "1480.0", True), ("7 then 8", "7", False),
                                                  ("", "3", False), ("it is -2.5", "-2.5", True)])
def test_last_number_is_the_answer(text, answer, solved):
    assert score.is_solved(text, answer) is solved


def test_padding_is_not_part_of_the_answer(tmp_path):
    """As in Llama 3.2, token 0 is an ordinary "!" that also fills up finished answers."""

    core = Tokenizer(models.BPE())
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    core.decoder = decoders.ByteLevel()
    core.train_from_iterator([], trainers.BpeTrainer(initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=core, eos_token="<eos>", padding_side="left",
                                        model_input_names=["input_ids", "attention_mask"])
    tokenizer.pad_token_id = 0
    assert tokenizer.decode([0, 0]) == "!!"
    end, written = tokenizer.eos_token_id, tokenizer("It is 7!")["input_ids"]
    answers = [[end] + [0] * len(written), written + [end], [*written, written[0]]]  # blank, finished, cut off

    class Model:
        def parameters(self):
            return iter([torch.zeros(1)])

        def generate(self, input_ids, **options):
            return torch.cat([input_ids, torch.tensor(answers)], dim=1)

    rows = [{**row, "answer": "7"} for row in problems(3, offset=9)]
    done = score.solve(Model(), tokenizer, rows, tmp_path / "answers.jsonl")
    assert [row["text"] for row in done] == ["", "It is 7!", "It is 7!I"]
    assert [row["solved"] for row in done] == [False, True, True]


def test_table_uses_the_largest_rank_of_the_same_seed():
    def item(rank, seed, loss, solved):
        return {"rank": rank, "seed": seed, "loss": loss, "solved": solved, "problems": 264, "empty_answers": 0,
                "trainable_numbers": rank}

    rows = run.table({"loss": 1.0, "solved": 10}, [item(11, 1, 0.5, 50), item(1, 1, 0.6, 20), item(11, 2, 0.1, 99)])
    assert rows[0]["loss_gain_kept_pct"] == 80.0 and rows[0]["solved_gain_kept_pct"] == 25.0


def test_train_score_and_restart(tiny, tmp_path):
    train_file = tmp_path / "train.json"
    train_file.write_text(json.dumps(problems(40)))
    out = tmp_path / "lora"
    (tmp_path / "lora.partial").mkdir()  # left behind by an interrupted run
    train.train(tiny, "", train_file, out, rank=2, seed=1, steps=60, warmup=5, validation=8, learning_rate=1e-2)
    assert not (tmp_path / "lora.partial").exists() and not list(out.glob("checkpoint-*"))
    info = json.loads((out / "run.json").read_text())
    assert info["trainable_numbers"] == 3 * 2 * 2 * (32 + 64)
    with pytest.raises(SystemExit):
        train.train(tiny, "", train_file, out, rank=2, seed=1)

    tokenizer, rows = train.load_tokenizer(tiny, ""), problems(5, offset=50)
    encoded = data.encode_solutions(tokenizer, rows)
    plain, adapted = score.load_model(tiny, "", None), score.load_model(tiny, "", out)
    assert isinstance(adapted, PeftModel)
    losses = score.solution_loss(adapted, encoded)
    assert sum(loss for loss, _ in losses) < sum(loss for loss, _ in score.solution_loss(plain, encoded))
    single = [score.solution_loss(adapted, [row])[0][0] for row in encoded]
    assert single == pytest.approx([loss for loss, _ in losses], abs=1e-3)  # padding does not change a score

    path = tmp_path / "answers.jsonl"
    full = score.solve(adapted, tokenizer, rows, path, batch_size=2, max_new_tokens=6)
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[:3]) + lines[3][:10])  # stopped in the middle of a line
    assert score.solve(adapted, tokenizer, rows, path, batch_size=2, max_new_tokens=6) == full
    assert path.read_text() == "".join(lines)


def test_run_skips_finished_steps(tmp_path, monkeypatch):
    calls = []

    def fake(module, *arguments):
        options = dict(zip(arguments[::2], arguments[1::2]))
        calls.append(module)
        if len(calls) == 6:
            raise KeyboardInterrupt
        out = Path(options["--out"])
        out.mkdir(parents=True, exist_ok=True)
        if module == "score":
            rank, seed = (int(part) for part in out.name[4:].split("_seed")) if "_seed" in out.name else (0, 0)
            (out / "score.json").write_text(json.dumps({
                "rank": rank, "seed": seed, "loss": 1 / (1 + rank), "solved": rank, "problems": 264,
                "empty_answers": 0, "trainable_numbers": rank}))

    monkeypatch.setattr(run, "call", fake)
    monkeypatch.setattr(run, "prepare", lambda directory: directory / data.TRAIN_FILE)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    arguments = ["--runs", str(tmp_path / "runs")]
    with pytest.raises(KeyboardInterrupt):
        run.main(arguments)
    run.main(arguments)
    assert calls.count("train") == 11 + (1 if calls[5] == "train" else 0)
    assert calls.count("score") == 12 + (1 if calls[5] == "score" else 0)
    assert len((tmp_path / "runs/results.csv").read_text().splitlines()) == 12
    before = len(calls)
    run.main(arguments)
    assert len(calls) == before
