import sys, time, torch
sys.path.insert(0, sys.argv[1])
from config import ModelConfig
from model import MoELanguageModel
c = ModelConfig()
m = MoELanguageModel(c)
n = m.num_parameters()
print("PARAMS", f"{n:,}", "MATCH" if n == 392_719_104 else "DIFFERENT")
e = sum(p.numel() for k, p in m.named_parameters() if ".experts." in k)
per = e // c.num_experts
print("expert params", f"{e:,}", "| active per token", f"{n - e + per * c.num_experts_per_token:,}")
x = torch.randint(0, c.vocab_size, (1, 64))
l, loss = m(x, x)
print("forward ok", tuple(l.shape), round(loss.item(), 3), "torch", torch.__version__)
