"""Checks for v2 (run: python v2/test_model.py). CPU is fine; uses the GPU if there is one."""
import torch
from model import AlliceMoE, Config, MoE

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
c = Config()
m = AlliceMoE(c)
n = m.num_parameters()
assert n == 392_719_104, n
print(f"1. parameters {n:,} = same as v1")

# 2. sorted dispatch gives the same answer as the slow per-expert mask loop
moe = MoE(Config(hidden_size=64, expert_hidden_size=128)).double()
x = torch.randn(2, 7, 64, dtype=torch.float64)
out, lb, z = moe(x)
xf = x.reshape(-1, 64); probs = moe.router(xf).softmax(-1); w, i = probs.topk(2, -1); w = w / w.sum(-1, keepdim=True)
ref = torch.zeros_like(xf)
for e, ex in enumerate(moe.experts):
    for slot in range(2):
        sel = i[:, slot] == e
        ref[sel] += w[sel, slot, None] * ex(xf[sel])
assert torch.allclose(out.reshape(-1, 64), ref, atol=1e-10)
print("2. expert dispatch matches the reference loop")

# 3. load-balancing loss: 1.0 when routing is perfectly even, higher when it collapses
moe.router.weight.data.zero_()
_, lb_even, _ = moe(x)
moe.router.weight.data[0] = 1.0  # every token strongly prefers expert 0
_, lb_skew, _ = moe(torch.ones(2, 7, 64, dtype=torch.float64))
print(f"3. balance loss even {lb_even.item():.2f}, collapsed {lb_skew.item():.2f}")
assert abs(lb_even.item() - 1.0) < 0.3 and lb_skew.item() > 3

# 4. KV-cached greedy generation = recomputing everything each token
m = m.to(dev).eval()
small = AlliceMoE(Config(num_layers=2, hidden_size=128, num_heads=4, expert_hidden_size=256, vocab_size=500, max_seq_len=64)).to(dev).eval()
prompt = torch.randint(0, 500, (1, 5), device=dev)
fast = small.generate(prompt, max_new=20, temperature=0, repetition_penalty=1.0)
slow = prompt
for _ in range(20):
    logits, _, _ = small(slow)
    slow = torch.cat([slow, logits[:, -1].argmax(-1, keepdim=True)], 1)
assert torch.equal(fast, slow), (fast, slow)
print("4. KV cache gives the same tokens as full recompute")
