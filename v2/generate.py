"""Sample from a v2 checkpoint:  python v2/generate.py run/weights-fp16.pt "The history of"  [--temp 0.8] [--tokens 200]"""
import argparse, time
import torch
from transformers import AutoTokenizer
from model import AlliceMoE, Config

p = argparse.ArgumentParser()
p.add_argument("ckpt"); p.add_argument("prompt")
p.add_argument("--temp", type=float, default=0.8); p.add_argument("--tokens", type=int, default=200)
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(a.ckpt, map_location="cpu")
m = AlliceMoE(Config(**ck["config"]))
m.load_state_dict({k: v.float() for k, v in ck["model"].items()})
m = m.to(dev).eval()
if dev == "cuda":
    m = m.half()
tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1")
ids = torch.tensor([tok(a.prompt)["input_ids"]], device=dev)
t = time.time()
out = m.generate(ids, max_new=a.tokens, temperature=a.temp)
dt = time.time() - t
print(tok.decode(out[0], skip_special_tokens=True))
print(f"\n[{out.shape[1] - ids.shape[1]} tokens in {dt:.1f}s = {(out.shape[1] - ids.shape[1]) / dt:.1f} tokens/s, step {ck.get('step')}, {ck.get('tokens', 0) / 1e9:.2f}B tokens trained]")
