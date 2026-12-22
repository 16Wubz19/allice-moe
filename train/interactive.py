import torch
from transformers import AutoTokenizer
from model import MoELanguageModel
from config import ModelConfig

TOKENIZER_DIR = "/mnt/training-data/tokenizer"
CHECKPOINT = "/mnt/training-data/checkpoints/step_500000.pt"

device = torch.device("cuda")
print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
config = ModelConfig()
model = MoELanguageModel(config).to(device)
ckpt = torch.load(CHECKPOINT, map_location=device)
model.load_state_dict(ckpt["model"])
model.eval()
print("Model ready! Type your message. Ctrl+C to quit.\n")

def generate(prompt, max_tokens=300, temperature=0.7, top_p=0.9):
    inputs = tokenizer.encode(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        for _ in range(max_tokens):
            logits, _ = model(inputs)
            logits = logits[:, -1, :] / temperature
            for token_id in set(inputs[0].tolist()):
                logits[0][token_id] /= 1.3
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            logits[indices_to_remove] = float('-inf')
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            inputs = torch.cat([inputs, next_token], dim=1)
            if next_token.item() == tokenizer.eos_token_id:
                break
    return tokenizer.decode(inputs[0].tolist(), skip_special_tokens=True)

while True:
    try:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        response = generate(user_input)
        print(f"\nModel: {response}\n")
    except KeyboardInterrupt:
        print("\nBye!")
        break
