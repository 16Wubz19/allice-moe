"""Generation speed of the Allice MoE v1 architecture, measured the way generate.py serves it:
plain PyTorch, fp16, no KV cache (every new token re-runs the whole sequence), batch 1.
Speed does not depend on the weight values, so random weights give the same timing as the trained ones.
Usage: python tools/bench_generate.py [path/to/model]"""
import sys, time, torch
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "model")
from config import ModelConfig
from model import MoELanguageModel

torch.manual_seed(0)
dev = "cuda"
m = MoELanguageModel(ModelConfig()).to(dev).half().eval()
print(torch.cuda.get_device_name(0), "| torch", torch.__version__)
for prompt_len, new in ((16, 128), (16, 256)):
    x = torch.randint(0, 32000, (1, prompt_len), device=dev)
    with torch.no_grad():
        for _ in range(3):
            m(x)  # warm-up
        torch.cuda.synchronize(); t = time.time()
        for _ in range(new):
            logits, _ = m(x[:, -512:])
            x = torch.cat([x, logits[:, -1:].argmax(-1)], 1)
        torch.cuda.synchronize(); dt = time.time() - t
    print(f"{new} new tokens: {new / dt:.1f} tokens/s, peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
