# How small can a LoRA be?

IN312 Introduction to AI, Yuan Ze University. Amantur Saliev (1133556), Khuong Nguyen (1133531), Quang Le (1133551).

We train LoRA adapters of five sizes on math word problems and score each one twice on the same 264 problems:

- **Loss:** how well the model predicts a correct solution that we show it.
- **Solved problems:** how many it gets right when it writes the solution itself.

The question is whether a small LoRA that looks good on loss also solves the problems.

## Results

**Not run yet.** `runs/results.csv` is written when the study finishes.

## Setup

One NVIDIA GPU with bfloat16 support, and Python 3.10 to 3.12.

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

If it stops, run the same command again. Finished steps are skipped, and an interrupted training starts over.

Single steps, for rank 1 and seed 3001 (after the data has been downloaded once):

```bash
python -m lora_ranks.train --model meta-llama/Llama-3.2-1B --revision 5d853ed7d16ac794afa8f5c9c7f59f4e9c950954 \
  --data data/math_17k.json --out runs/rank1_seed3001/lora --rank 1 --seed 3001
python -m lora_ranks.score --model meta-llama/Llama-3.2-1B --revision 5d853ed7d16ac794afa8f5c9c7f59f4e9c950954 \
  --data data --out runs/rank1_seed3001 --lora runs/rank1_seed3001/lora
```

Tests, no GPU or download needed: `python -m pytest`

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
