"""Train Allice MoE v2. Made for Kaggle's free 2x T4 (16 GB each, fp16, 12 h sessions, ~30 h/week) but runs on any CUDA box.

  torchrun --nproc_per_node=2 v2/train.py --out /kaggle/working/run            # first session
  torchrun --nproc_per_node=2 v2/train.py --out /kaggle/working/run --resume /kaggle/input/<prev-output>/run/last.pt

Data: FineWeb-Edu (sample-10BT), streamed from Hugging Face, so nothing has to be downloaded first. Every rank reads
its own share of the stream; the number of documents already used is saved in the checkpoint, so a resumed session
continues with new text. The first 1,000 documents are never trained on: they are the held-out set for val loss.
Logged every step to metrics.csv (step, tokens, train loss, aux loss, lr, tokens/s) and every --eval-every steps
val loss + perplexity: the receipts v1 never had.
"""
import argparse, csv, math, os, time

import torch
import torch.distributed as dist

from model import AlliceMoE, Config

p = argparse.ArgumentParser()
p.add_argument("--out", default="run")
p.add_argument("--resume", default="")
p.add_argument("--seq", type=int, default=1024)
p.add_argument("--micro", type=int, default=4, help="sequences per GPU per forward pass")
p.add_argument("--tokens-per-step", type=int, default=131072, help="v1 used 4,096; 32x more is still small")
p.add_argument("--lr", type=float, default=6e-4)
p.add_argument("--warmup", type=int, default=500)
p.add_argument("--total-tokens", type=float, default=3e9, help="sets the length of the cosine schedule")
p.add_argument("--hours", type=float, default=11.3, help="stop cleanly before Kaggle's 12 h limit")
p.add_argument("--eval-every", type=int, default=250)
p.add_argument("--save-every", type=int, default=500)
p.add_argument("--synthetic", action="store_true", help="random tokens, for testing without internet")
p.add_argument("--max-steps", type=int, default=0)
a = p.parse_args()

ddp = "RANK" in os.environ
if ddp:
    dist.init_process_group("nccl")
rank, world = (dist.get_rank(), dist.get_world_size()) if ddp else (0, 1)
dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
torch.cuda.set_device(dev)
torch.manual_seed(1234 + rank)
main = rank == 0
os.makedirs(a.out, exist_ok=True)
accum = max(1, a.tokens_per_step // (a.micro * a.seq * world))
total_steps = int(a.total_tokens // (accum * a.micro * a.seq * world))


def log(*m):
    if main:
        print(time.strftime("%H:%M:%S"), *m, flush=True)


# ------------------------------------------------------------------ data
HELD_OUT = 1000
# the 14 files of FineWeb-Edu's 10B-token sample, named directly: asking for the config by name makes the
# library list the whole (huge) repository first, which hung for 10+ minutes in testing
FILES = [f"hf://datasets/HuggingFaceFW/fineweb-edu/sample/10BT/{i:03d}_00000.parquet" for i in range(14)]


def fineweb():
    from datasets import load_dataset
    return load_dataset("parquet", data_files=FILES, split="train", streaming=True)


def stream(skip_docs):
    """Yield (input, target) chunks of a.seq tokens for this rank, starting after skip_docs documents."""
    if a.synthetic:
        g = torch.Generator().manual_seed(rank + skip_docs)
        while True:
            t = torch.randint(0, 32000, (a.seq + 1,), generator=g)
            yield t[:-1], t[1:], 1
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1")  # same 32k tokenizer as v1
    ds = fineweb()
    ds = ds.skip(HELD_OUT + skip_docs)
    buf, n = [], 0
    for i, doc in enumerate(ds):
        if i % world != rank:
            continue
        buf += tok(doc["text"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        n += 1
        while len(buf) > a.seq:
            t = torch.tensor(buf[: a.seq + 1])
            buf = buf[a.seq:]
            yield t[:-1], t[1:], n
            n = 0


def held_out(n_seq=64):
    if a.synthetic:
        g = torch.Generator().manual_seed(999)
        return [torch.randint(0, 32000, (a.seq + 1,), generator=g) for _ in range(n_seq)]
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1")
    out, buf = [], []
    for doc in fineweb().take(HELD_OUT):
        buf += tok(doc["text"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        while len(buf) > a.seq and len(out) < n_seq:
            out.append(torch.tensor(buf[: a.seq + 1]))
            buf = buf[a.seq:]
        if len(out) >= n_seq:
            break
    return out


# ------------------------------------------------------------------ model + state
model = AlliceMoE(Config(max_seq_len=a.seq)).to(dev)
model.grad_ckpt = True
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
scaler = torch.cuda.amp.GradScaler()
step, tokens, docs = 0, 0, 0
if a.resume:
    ck = torch.load(a.resume, map_location=dev)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
    step, tokens, docs = ck["step"], ck["tokens"], ck["docs"]
    log(f"resumed at step {step}, {tokens / 1e9:.3f}B tokens, {docs:,} documents used")
log(f"{model.num_parameters():,} parameters | {world} GPU(s) | micro {a.micro} x {a.seq} | accum {accum} | "
    f"{accum * a.micro * a.seq * world:,} tokens/step | schedule {total_steps:,} steps")
net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index]) if ddp else model


def lr_at(s):
    if s < a.warmup:
        return a.lr * (s + 1) / a.warmup
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - a.warmup) / max(1, total_steps - a.warmup)))))


def save(path):
    if main:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step,
                    "tokens": tokens, "docs": docs, "config": model.c.__dict__}, path + ".tmp")
        os.replace(path + ".tmp", path)


@torch.no_grad()
def evaluate(seqs):
    model.eval()
    tot = 0.0
    for i in range(0, len(seqs), a.micro):
        b = torch.stack(seqs[i:i + a.micro]).to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            _, ce, _ = model(b[:, :-1], b[:, 1:])
        tot += ce.item() * len(b)
    model.train()
    return tot / len(seqs)


val = held_out() if main else None
data = stream(docs)
f = open(os.path.join(a.out, "metrics.csv"), "a", newline="")
w = csv.writer(f)
if main and f.tell() == 0:
    w.writerow(["step", "tokens", "train_loss", "aux_loss", "val_loss", "val_ppl", "lr", "tokens_per_s", "time"])
t0, start = time.time(), time.time()
while (not a.max_steps or step < a.max_steps) and step < total_steps:
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    ce_sum = aux_sum = 0.0
    for m in range(accum):
        xs, ys = [], []
        for _ in range(a.micro):
            x, y, nd = next(data)
            xs.append(x); ys.append(y); docs += nd * world
        x, y = torch.stack(xs).to(dev, non_blocking=True), torch.stack(ys).to(dev, non_blocking=True)
        ctx = net.no_sync() if ddp and m < accum - 1 else torch.enable_grad()
        with ctx, torch.autocast("cuda", dtype=torch.float16):
            _, ce, loss = net(x, y)
            scaler.scale(loss / accum).backward()
        ce_sum += ce.item() / accum
        aux_sum += (loss - ce).item() / accum
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    step += 1
    tokens += accum * a.micro * a.seq * world
    dt, t0 = time.time() - t0, time.time()
    vl = ppl = ""
    if step % a.eval_every == 0 and main:
        vl = evaluate(val); ppl = math.exp(min(vl, 20))
    if main:
        w.writerow([step, tokens, round(ce_sum, 4), round(aux_sum, 4), round(vl, 4) if vl != "" else "",
                    round(ppl, 2) if ppl != "" else "", f"{lr_at(step - 1):.2e}", round(accum * a.micro * a.seq * world / dt), int(time.time())])
        f.flush()
        if step % 10 == 0 or vl != "":
            log(f"step {step} | {tokens / 1e9:.3f}B tok | loss {ce_sum:.3f}" + (f" | val {vl:.3f} (ppl {ppl:.1f})" if vl != "" else "")
                + f" | {accum * a.micro * a.seq * world / dt:,.0f} tok/s")
    if step % a.save_every == 0:
        save(os.path.join(a.out, "last.pt"))
    if (time.time() - start) / 3600 > a.hours:
        log("time limit reached, saving and stopping cleanly")
        break
save(os.path.join(a.out, "last.pt"))
log(f"saved {a.out}/last.pt at step {step}")
if main:  # weights only, fp16 (~785 MB): small enough to publish; last.pt (4.7 GB) is for resuming
    torch.save({"model": {k: v.half() for k, v in model.state_dict().items()}, "config": model.c.__dict__, "step": step,
                "tokens": tokens}, os.path.join(a.out, "weights-fp16.pt"))
if ddp:
    dist.destroy_process_group()
