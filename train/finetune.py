import torch
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
import json
import os
import math
from pathlib import Path
from transformers import AutoTokenizer
from config import ModelConfig
from model import MoELanguageModel
import wandb

CHECKPOINT = "/mnt/training-data/checkpoints/step_500000.pt"
CHECKPOINT_DIR = "/mnt/training-data/checkpoints-ft"
TOKENIZER_DIR = "/mnt/training-data/tokenizer"
BATCH_SIZE = 1
GRAD_ACCUM = 8
MAX_SEQ_LEN = 512
LEARNING_RATE = 1e-5
MAX_STEPS = 10000
SAVE_EVERY = 2000
LOG_EVERY = 10

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

class InstructDataset(Dataset):
    def __init__(self, tokenizer, max_seq_len, max_examples=50000):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.examples = []

        # Use cleaned obsidian data formatted as instruct
        source = "/mnt/training-data/cleaned/obsidian.jsonl"
        print(f"Loading from {source}...")
        
        with open(source) as f:
            for i, line in enumerate(f):
                if i >= max_examples:
                    break
                try:
                    text = json.loads(line)["text"]
                    prompt = text[:200]
                    response = text[200:600]
                    if len(prompt) > 20 and len(response) > 20:
                        formatted = f"### Human: Continue this text:\n{prompt}\n### Assistant: {response}\n"
                        tokens = tokenizer.encode(formatted)[:max_seq_len + 1]
                        if len(tokens) > 20:
                            self.examples.append(tokens)
                except:
                    continue

        print(f"Loaded {len(self.examples):,} examples")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        tokens = self.examples[idx]
        if len(tokens) < self.max_seq_len + 1:
            tokens = tokens + [0] * (self.max_seq_len + 1 - len(tokens))
        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)
        return x, y


def finetune():
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    config = ModelConfig()
    model = MoELanguageModel(config).to(device)

    print("Loading pretrained checkpoint...")
    ckpt = torch.load(CHECKPOINT, map_location=device)
    model.load_state_dict(ckpt["model"])
    print("Loaded!")

    dataset = InstructDataset(tokenizer, MAX_SEQ_LEN)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = GradScaler()

    wandb.init(project="allice-moe-ft")

    step = 0
    batch_count = 0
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
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                step += 1

                if step % LOG_EVERY == 0:
                    print(f"Step {step} | Loss: {loss.item() * GRAD_ACCUM:.4f}")
                    wandb.log({"loss": loss.item() * GRAD_ACCUM, "step": step})

                if step % SAVE_EVERY == 0:
                    torch.save({
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                    }, f"{CHECKPOINT_DIR}/ft_step_{step}.pt")
                    print(f"Saved checkpoint at step {step}")

                if step >= MAX_STEPS:
                    print("Fine-tuning complete!")
                    wandb.finish()
                    return

if __name__ == "__main__":
    finetune()
