import torch
from transformers import AutoTokenizer
from model import MoELanguageModel
from config import ModelConfig
import sys

TOKENIZER_DIR = "/mnt/training-data/tokenizer"
CHECKPOINT = "/mnt/training-data/checkpoints-ft/ft_step_10000.pt"

device = torch.device("cuda")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
config = ModelConfig()
model = MoELanguageModel(config).to(device)

ckpt = torch.load(CHECKPOINT, map_location=device)
model.load_state_dict(ckpt["model"])
model.eval()

prompt = sys.argv[1] if len(sys.argv) > 1 else "What is artificial intelligence?"

formatted = f"### Human: {prompt}\n### Assistant:"
inputs = tokenizer.encode(formatted, return_tensors="pt").to(device)

with torch.no_grad():
    for _ in range(300):
        logits, _ = model(inputs)
        logits = logits[:, -1, :] / 0.7
        for token_id in set(inputs[0].tolist()):
            logits[0][token_id] /= 1.3
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > 0.9
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = float('-inf')
        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, 1)
        inputs = torch.cat([inputs, next_token], dim=1)
        if next_token.item() == tokenizer.eos_token_id:
            break

output = tokenizer.decode(inputs[0].tolist(), skip_special_tokens=True)
print(output)
