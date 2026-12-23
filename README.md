# Allice MoE v1

A 392M-parameter mixture-of-experts language model that I wrote in plain PyTorch and trained from random weights on one RTX 4070 (12 GB) at home, in May 2026.

It is a learning project, not a useful model: it writes fluent-looking English that drifts off topic within a sentence or two. This repo is the code exactly as it ran, plus the real numbers from the training logs, including the parts that went wrong.

![Pre-training loss excerpts](logs/pretrain_loss.svg)

## The four numbers people ask for

| Question | Answer |
|---|---|
| **Tokens trained** | **2.05 billion**: 500,000 optimizer steps × 8 sequences × 512 tokens. The tokenized dataset was 14.33B tokens, so the model saw about 14% of it, once. (Earlier write-ups said "trained on 14.3B tokens". That was the dataset size, not what it trained on.) |
| **Did it converge past gibberish?** | Yes. Loss went from 10.6 (random guessing is ln 32000 = 10.37) to about 3.5 by step 65k, then **stayed around 3.4 to 3.6 until the end** (medians of the logged steps below). Output is real English with structure, but not coherent. |
| **Compute and wall time** | One RTX 4070 12 GB, fp16 autocast with a gradient scaler, AdamW, no ZeRO/FSDP (single GPU). 2026-05-05 06:20 to 2026-05-09 17:01 UTC = **106.7 hours** (~4.4 days), including one stop and resume. About 1.32 optimizer steps/s ≈ **5,400 tokens/s**. Rough compute: 6 × 113M active non-embedding params × 2.05B tokens ≈ **1.4 × 10¹⁸ FLOPs**. |
| **Starting point** | **Random weights.** Not a fine-tune and not merged from anything. Only the tokenizer is borrowed (Mistral-7B-v0.1's 32k vocab). |
| **Eval and serving** | **No held-out eval was run**, so there is no perplexity or benchmark score: the losses below are training losses on single steps. It is served with plain PyTorch (`train/generate.py`, `train/interactive.py`), never converted to GGUF/Ollama. Measured speed: **12 to 14 tokens/s** on the RTX 4070 in fp16, 1.5 GiB VRAM (`tools/bench_generate.py`). That is slow for its size; see "What I'd fix". |

## Architecture

Decoder-only transformer, 12 layers, every feed-forward layer is a mixture of experts.

| | |
|---|---|
| Parameters | **392,719,104** total, **137,915,136** active per token |
| Hidden size / layers / heads | 768 / 12 / 12 (head dim 64) |
| Experts | 8 per layer, top-2 routing, SwiGLU experts (hidden 1,536) |
| Attention | Full causal attention with RoPE (θ = 10,000), no KV cache |
| Norm | RMSNorm (pre-norm) |
| Vocab / context | 32,000 (Mistral tokenizer) / 512 tokens |
| Embeddings | Input embedding and output head share weights |
| Auxiliary loss | Load-balancing loss × 0.01, summed over layers |

`python tools/check_params.py model` rebuilds the model from `model/` and prints exactly 392,719,104, the same number the training run printed. That is how I know this code matches what was trained: the files were recovered from the chat log I built them in.

## Data

| Source | Tokens | Share |
|---|---|---|
| [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (sample) | 11,345,283,763 | 79.1% |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (sample) | 2,781,021,720 | 19.4% |
| My Obsidian research vault (443,098 notes, many of them saved Wikipedia articles) | 207,716,045 | 1.4% |
| **Total tokenized** | **14,334,021,528** | |

Cleaned with `pipeline/clean_*.py`, tokenized to uint16 `.bin` files with `pipeline/tokenize_data.py`, and read with memory-mapped numpy during training. Sequences were drawn uniformly at random, so the 2.05B trained tokens came roughly in the shares above. I also downloaded The Pile, SmolLM-Corpus, OpenWebMath, The Stack and more (about 900 GB raw), but they never made it into the tokenized set. The data itself is not in this repo.

## Training setup

| | |
|---|---|
| Optimizer | AdamW, β = (0.9, 0.95), weight decay 0.1, gradient clip 1.0 |
| Learning rate | 3e-4 peak, linear warm-up for 2,000 steps, cosine decay to 0 at step 500,000 |
| Batch | 1 sequence × 8 gradient-accumulation steps × 512 tokens = **4,096 tokens per optimizer step** |
| Precision | fp32 weights, fp16 autocast, `GradScaler` |
| Memory | about 10.3 GiB used at batch 1 (batch 2 ran out of memory on 12 GB) |
| Checkpoints | every 10,000 steps |
| Script | `train/train.py` |

The run was stopped around step 226,000 and resumed from the step-220,000 checkpoint, so about 6,000 steps (25M tokens) were trained twice.

### Logged loss

Only the console lines I pasted while chatting survive (122 steps, in `logs/pretrain_loss_excerpts.csv`). Each value is the loss of one 4,096-token step, which is noisy, so here are medians per group:

| Steps | Logged steps | Median loss | Range |
|---|---|---|---|
| 10 to 20 | 2 | 10.64 | 10.60 to 10.68 |
| 65,700 | 1 | 3.48 | |
| 220,010 to 226,000 | 9 | 3.83 | 2.70 to 6.37 |
| 319,930 to 320,000 | 8 | 3.43 | 2.84 to 3.88 |
| 335,460 to 335,860 | 41 | 3.50 | 2.10 to 5.34 |
| 422,140 to 422,720 | 59 | 3.51 | 2.15 to 4.74 |
| 499,990 to 500,000 | 2 | 3.60 | 3.30 to 3.91 |

The full per-step history went to a Weights & Biases run that is private, so it is not linked here.

## Sample output

Real outputs of the step-500,000 checkpoint, copied from the console log and trimmed (temperature 0.7). Prompts in bold.

> **The history of AI** research and the emerging technologies that support it can be found at the AIR website.
> AIR is the only non-profit organization to have an open source platform for business intelligence, meaning the company has a host of existing tools and platforms that will help you get started on your own search for a good test case of artificial intelligence.

> **Once upon a time**, in the early days of the world, the present day is a safe place. This safety and security can be achieved only through education.
> The first thing we must understand about this time is that it was not really an emergency.

> **How to build a computer**?
> How to create an external hard disk
> - Open the file in your local computer's folder on your network.
> - Click on "Build" and then select "Start".

With greedy decoding (no sampling) it repeats the first sentence forever: *"The history of artificial intelligence is a fascinating one."* over and over.

## The instruction fine-tune (didn't work)

I then fine-tuned the base model for 10,000 steps on 49,992 notes from that Obsidian vault formatted as `### Human / ### Assistant` pairs (`train/finetune.py`). AdamW ran out of memory, so it used SGD with momentum 0.9 at lr 1e-5.

The logged loss fell from 7.7 to a median of 1.11 around step 6,200, and W&B reported 0.81 at the end. **Those numbers are misleading:** short examples were padded with token 0 and the padding was not masked out of the loss, so most of that "learning" is the model predicting padding. Afterwards it answered with a sentence and then a stream of mixed-language junk tokens. The base model is the better one.

## What I'd fix next time

1. **Bigger batches.** 4,096 tokens per step is roughly 100 times smaller than normal for a model this size. Loss stopped improving after about 65k steps, and the noisy tiny batches are the most likely reason.
2. **Train on more tokens.** 2.05B tokens is about 5 per total parameter (15 per active parameter). The common rule of thumb is around 20 per parameter.
3. **A real load-balancing loss.** Mine is `8 × Σ(mean router probability)²`. The Switch Transformer version multiplies the *fraction of tokens actually sent* to each expert by its mean probability. Mine only evens out the probabilities, not the routing.
4. **Faster expert code.** Experts run one at a time in a Python loop with boolean masks, and generation re-runs the whole sequence for every new token (no KV cache). That is why it only manages 12 to 14 tokens/s.
5. **Keep a held-out set** and log validation loss and perplexity, so there is a number to compare runs with.
6. **Mask padding** in fine-tuning (`ignore_index`) and fine-tune with AdamW, or 8-bit Adam to fit in 12 GB.
7. **Back up the checkpoints.** The trained weights were saved to a NAS dataset that no longer exists, and no other copy has turned up, so they are not published here.

## Version 2 (ready, not trained yet)

`v2/` is the same 392M model with the fixes above, set up to train on Kaggle's free GPUs (2x T4, ~30 h a week):

- Switch-Transformer load-balancing loss (real routing fractions) plus a router z-loss for fp16 stability
- experts get their tokens through one sort instead of a mask per expert; fused attention; a KV cache for generation
- 131,072 tokens per optimizer step (v1: 4,096), 1,024-token context (v1: 512), gradient checkpointing to fit 16 GB
- a held-out set: validation loss and perplexity every 250 steps in `metrics.csv`, next to train loss, learning rate and tokens/s
- streams FineWeb-Edu from Hugging Face (no 900 GB download first), saves and resumes across 12-hour Kaggle sessions, and exports the weights as an ~785 MB fp16 file

`python v2/test_model.py` checks it: parameter count = v1, the new expert routing gives the same output as the old loop, the balance loss is 1.0 for even routing and 4.0 for collapsed routing, and cached generation gives exactly the same tokens as recomputing. A short run on the RTX 4070 trained, evaluated, saved and resumed correctly. How to run it: open `v2/kaggle.ipynb` on Kaggle (instructions inside).

## The other "Allice": a 7B fine-tune, not trained from scratch

Separately, I have a 7B "Allice" chat model. That one is **Mistral-7B-Instruct-v0.3 with a LoRA fine-tune** (QLoRA, 4-bit base), not something I trained from zero:

| | |
|---|---|
| Training data | 338 of my own conversations, 3 epochs, 215,500 tokens |
| LoRA | rank 16 on all attention and MLP projections: 41,943,040 trainable params (0.58% of 7.29B) |
| Settings | lr 2e-4, batch 2 × 4 gradient accumulation, 129 steps |
| Time | 8.2 minutes on the same RTX 4070 |
| Result | final step loss 0.37 (average over the run 0.81), 88.9% next-token accuracy **on its own training data**. No held-out eval. |
| Serving | Merged into the base model, converted to GGUF and run in Ollama at Q4_K_M (4.4 GB), about 90 tokens/s on the 4070 |

Its weights and training data are not published because the conversations are personal.

## Repo layout

```
v2/         model.py  train.py  generate.py  test_model.py  kaggle.ipynb   # version 2
model/      config.py  attention.py  moe.py  transformer.py  model.py   # the architecture
train/      train.py  finetune.py  generate.py  interactive.py  chat.py # as they ran
pipeline/   clean_obsidian.py  clean_parquet.py  clean_code.py  train_tokenizer.py  tokenize_data.py
tools/      check_params.py  bench_generate.py
logs/       pretrain_loss_excerpts.csv  finetune_loss_excerpts.csv  pretrain_loss.svg
```

The scripts still have the absolute paths from my machine (`/mnt/training-data/...`); change them to run elsewhere. `train_tokenizer.py` was my own tokenizer attempt, which ran out of memory; the run used the Mistral tokenizer instead (`hf download mistralai/Mistral-7B-v0.1 --include "tokenizer*"`).

Requirements: Python 3.10+, PyTorch 2.x with CUDA, `transformers`, `numpy`, `wandb`, and `pyarrow` for the cleaning scripts.

## License

MIT. See [LICENSE](LICENSE).
