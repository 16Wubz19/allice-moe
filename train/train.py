import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import sys
import math
from pathlib import Path
from config import ModelConfig
from model import MoELanguageModel
import wandb

TOKENIZED_DIR = "/mnt/training-data/tokenized"
CHECKPOINT_DIR = "/mnt/training-data/checkpoints"
BATCH_SIZE = 1
GRAD_ACCUM = 8
MAX_SEQ_LEN = 512
LEARNING_RATE = 3e-4
MAX_STEPS = 500000
WARMUP_STEPS = 2000
SAVE_EVERY = 10000
LOG_EVERY = 10

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


class TextDataset(Dataset):
    def __init__(self, tokenized_dir, max_seq_len):
        self.max_seq_len = max_seq_len
        self.files = list(Path(tokenized_dir).glob("*.bin"))
        print(f"Found {len(self.files)} tokenized files")
        self.mmaps = []
        self.lengths = []
        total = 0
        for f in self.files:
            print(f"Mapping {f.name}...")
            mm = np.memmap(f, dtype=np.uint16, mode='r')
            self.mmaps.append(mm)
            chunks = (len(mm) - 1) // max_seq_len
            self.lengths.append(chunks)
            total += chunks
        self.total_chunks = total
        print(f"Total chunks: {self.total_chunks:,}")

    def __len__(self):
        return self.total_chunks

    def __getitem__(self, idx):
        for i, length in enumerate(self.lengths):
            if idx < length:
                start = idx * self.max_seq_len
                chunk = self.mmaps[i][start:start + self.max_seq_len + 1].astype(np.int64)
                x = torch.tensor(chunk[:-1], dtype=torch.long)
                y = torch.tensor(chunk[1:], dtype=torch.long)
                return x, y
            idx -= length
        raise IndexError


def get_lr(step):
    if step < WARMUP_STEPS:
        return LEARNING_RATE * step / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / (MAX_STEPS - WARMUP_STEPS)
    return LEARNING_RATE * 0.5 * (1 + math.cos(math.pi * progress))


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    config = ModelConfig()
    dataset = TextDataset(TOKENIZED_DIR, MAX_SEQ_LEN)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

    model = MoELanguageModel(config).to(device)
    print(f"Parameters: {model.num_parameters():,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = GradScaler()

    # Resume from checkpoint if specified
    step = 0
    batch_count = 0
    if len(sys.argv) > 2 and sys.argv[1] == "--resume":
        print(f"Loading checkpoint {sys.argv[2]}...")
        ckpt = torch.load(sys.argv[2], map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        step = ckpt["step"]
        batch_count = step * GRAD_ACCUM
        print(f"Resumed from step {step}")

    wandb.init(project="allice-moe", resume="allow", config={
        "params": model.num_parameters(),
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "lr": LEARNING_RATE,
        "max_steps": MAX_STEPS,
    })

    optimizer.zero_grad()

    for epoch in range(999):
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)

            with autocast():
                logits, loss = model(x, y)
                loss = loss / GRAD_ACCUM

            scaler.scale(loss).backward()
            batch_count += 1

            if batch_count % GRAD_ACCUM == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                lr = get_lr(step)
                for pg in optimizer.param_groups:
                    pg['lr'] = lr

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                step += 1

                if step % LOG_EVERY == 0:
                    print(f"Step {step} | Loss: {loss.item() * GRAD_ACCUM:.4f} | LR: {lr:.2e}")
                    wandb.log({"loss": loss.item() * GRAD_ACCUM, "lr": lr, "step": step})

                if step % SAVE_EVERY == 0:
                    torch.save({
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                    }, f"{CHECKPOINT_DIR}/step_{step}.pt")
                    print(f"Saved checkpoint at step {step}")

                if step >= MAX_STEPS:
                    print("Training complete!")
                    wandb.finish()
                    return


if __name__ == "__main__":
    train()
