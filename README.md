# How small can a LoRA be?

IN312 Introduction to AI, Yuan Ze University. Amantur Saliev (1133556), Khuong Nguyen (1133531), Quang Le (1133551).

We train LoRA adapters of five sizes on math word problems and score each one twice on the same 264 problems:

- **Loss:** how well the model predicts a correct solution that we show it.
- **Solved problems:** how many it gets right when it writes the solution itself.

The question is whether a small LoRA that looks good on loss also solves the problems.

## Results

| Rank | Seeds | Loss | Solved, each seed | Solved, average | Loss gain kept | Solved gain kept |
| --- | --- | --- | --- | --- | --- | --- |
| Plain model | - | 0.8821 | 8 | 8 | - | - |
| 1 | 3 | 0.4525 | 39, 37, 26 | 34 | 91% | 69% |
| 2 | 1 | 0.4393 | 37 | 37 | 94% | 83% |
| 3 | 3 | 0.4311 | 49, 47, 43 | 46.3 | 95% | 101% |
| 6 | 1 | 0.4181 | 49 | 49 | 98% | 117% |
| 11 | 3 | 0.4082 | 43, 49, 46 | 46 | 100% | 100% |

Solved is out of 264 problems. "Gain kept" is the improvement over the plain model as a share of the rank 11 improvement
with the same seed, averaged over seeds. Every run is in [`results/results.csv`](results/results.csv); the plain model's
row is worked out from the gains in that file.

- **Rank 1 looks better on loss than on solved problems.** It keeps 91% of the loss gain but 69% of the solved gain. It
  solves fewer problems than rank 11 with all three seeds, by 4, 12 and 20.
- **Rank 3 shows no such gap.** It keeps 95% of the loss gain and solves about as many problems as rank 11.
- **This is suggestive, not proven.** The size of the rank 1 gap changes a lot from seed to seed. Ranks 2 and 6 have one
  seed each, and rank 6 solving more than rank 11 is within the noise.

The rank 11 model with seed 3001 left 7 of the 264 problems blank. They count as unsolved.

## Setup

One NVIDIA GPU with bfloat16 support, and Python 3.10 to 3.12.
The results above were made on an NVIDIA GeForce RTX 5070 Ti with Python 3.10.12 and torch 2.7.0+cu128.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Downloads

- **Model:** accept the licence at https://huggingface.co/meta-llama/Llama-3.2-1B, then sign in with
  `huggingface-cli login`. The model downloads on the first run.
- **Data:** nothing to do by hand. The first run downloads it from
  [LLM-Adapters](https://github.com/AGI-Edgerunners/LLM-Adapters) at a fixed commit and checks every file.

## Run

```bash
python -m lora_ranks.run --runs runs
```

The table is written to `runs/results.csv` when everything has finished. If it stops, run the same command again.
Finished steps are skipped, and an interrupted training starts over.

Single steps, for rank 1 and seed 3001 (after the data has been downloaded once):

```bash
python -m lora_ranks.train --model meta-llama/Llama-3.2-1B --revision 5d853ed7d16ac794afa8f5c9c7f59f4e9c950954 \
  --data data/math_17k.json --out runs/rank1_seed3001/lora --rank 1 --seed 3001
python -m lora_ranks.score --model meta-llama/Llama-3.2-1B --revision 5d853ed7d16ac794afa8f5c9c7f59f4e9c950954 \
  --data data --out runs/rank1_seed3001 --lora runs/rank1_seed3001/lora
```

Tests, no GPU or download needed: `python -m pytest`

## How the code is organized

| File | What it does |
| --- | --- |
| `lora_ranks/run.py` | Runs the whole study in order and writes the results table |
| `lora_ranks/data.py` | Downloads and checks the data, rebuilds Math17K, picks the 264 test problems, holds the prompts |
| `lora_ranks/train.py` | Trains one LoRA |
| `lora_ranks/score.py` | Scores one model twice: loss and solved problems |
| `lora_ranks/math17k_order.json` | The order of the extra records in Math17K |
| `results/results.csv` | Our results, one row per trained LoRA |
| `tests/test_lora_ranks.py` | Tests with a tiny random model |

## What is compared

| | |
| --- | --- |
| Model | Llama-3.2-1B, frozen |
| LoRA | MLP layers only (gate, up, down), scaling alpha = 2 x rank, no dropout |
| Ranks | 1, 2, 3, 6, 11 with seed 3001; 1, 3, 11 again with seeds 3002 and 3003 |
| Trainable numbers | 491,520 x rank |
| Training data | Math17K: 17,172 problems, 120 of them kept for validation |
| Training | 500 steps, batch 16, AdamW, learning rate 1e-4, 100 warm-up steps, at most 256 tokens |
| Kept checkpoint | lowest validation loss, checked every 50 steps |
| Test problems | the 264 GSM8K test problems that are not in Math17K |
| Solving | beam search with 4 beams, at most 256 new tokens, last number counts as the answer |

`results.csv` also gives each LoRA's gain over the plain model as a share of the rank 11 gain with the same seed.

## Limits

One model, one training set, one learning rate for every rank, and at most three seeds. The two scores use slightly
different prompts: loss uses the training prompt, solving uses the usual evaluation prompt.

## Licence

MIT, see `LICENSE`. Reused code and data: `THIRD_PARTY_NOTICES.md`.
