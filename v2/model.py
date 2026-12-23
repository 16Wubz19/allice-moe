"""Allice MoE v2: same size and shape as v1 (392,719,104 parameters, 8 experts, top-2), with v1's mistakes fixed.

Changes from v1 (see the README "What I'd fix"):
- Switch-Transformer load-balancing loss: fraction of tokens actually SENT to each expert x its mean router probability
  (v1 squared the mean probability, which never looked at the real routing), plus a small router z-loss for fp16.
- Experts get their tokens with one sort + contiguous slices instead of boolean masks per expert.
- Attention uses PyTorch's fused scaled_dot_product_attention and keeps a KV cache for generation, so a new token
  costs one step instead of re-running the whole text.
- Optional gradient checkpointing per block (fits bigger batches in 16 GB).
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class Config:
    vocab_size: int = 32000
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    num_experts: int = 8
    num_experts_per_token: int = 2
    expert_hidden_size: int = 1536
    lb_loss_weight: float = 0.01
    z_loss_weight: float = 0.001


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt().to(x.dtype) * self.weight


def rope_tables(head_dim, max_len, theta, device=None):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.outer(torch.arange(max_len, device=device).float(), freqs)
    t = torch.cat([t, t], dim=-1)
    return t.cos(), t.sin()


def apply_rope(x, cos, sin):  # x: (B, H, T, D)
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.h, self.d = c.num_heads, c.hidden_size // c.num_heads
        self.qkv = nn.Linear(c.hidden_size, 3 * c.hidden_size, bias=False)
        self.o = nn.Linear(c.hidden_size, c.hidden_size, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.d).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:  # generation: append to what we already computed
            if cache.get("k") is not None:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        causal = cache is None or T > 1
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal and k.shape[2] == T)
        if causal and k.shape[2] != T:  # chunked prefill on top of a cache (not used by generate())
            raise NotImplementedError
        return self.o(y.transpose(1, 2).reshape(B, T, C))


class Expert(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.gate = nn.Linear(c.hidden_size, c.expert_hidden_size, bias=False)
        self.up = nn.Linear(c.hidden_size, c.expert_hidden_size, bias=False)
        self.down = nn.Linear(c.expert_hidden_size, c.hidden_size, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoE(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.E, self.k = c.num_experts, c.num_experts_per_token
        self.router = nn.Linear(c.hidden_size, self.E, bias=False)
        self.experts = nn.ModuleList(Expert(c) for _ in range(self.E))

    def forward(self, x):
        B, T, C = x.shape
        xf = x.reshape(-1, C)
        logits = self.router(xf)
        if logits.dtype in (torch.float16, torch.bfloat16):  # route in fp32 for stability
            logits = logits.float()
        probs = logits.softmax(-1)
        topw, topi = probs.topk(self.k, dim=-1)
        topw = (topw / topw.sum(-1, keepdim=True)).to(x.dtype)
        # every (token, slot) pair, sorted by expert, so each expert works on one contiguous slice
        flat_e = topi.reshape(-1)
        order = flat_e.argsort()
        tok = order // self.k
        counts = torch.bincount(flat_e, minlength=self.E).tolist()
        out = torch.zeros_like(xf)
        start = 0
        for e, n in enumerate(counts):
            if n:
                idx = order[start:start + n]
                y = self.experts[e](xf[tok[start:start + n]]) * topw.reshape(-1)[idx].unsqueeze(-1)
                out.index_add_(0, tok[start:start + n], y)
            start += n
        # Switch loss: E * sum_i (fraction of routed slots that went to i) * (mean probability of i)
        frac = torch.bincount(flat_e, minlength=self.E).float() / flat_e.numel()
        lb = self.E * (frac * probs.mean(0)).sum()
        z = torch.logsumexp(logits, -1).pow(2).mean()
        return out.view(B, T, C), lb, z


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.n1, self.attn, self.n2, self.moe = RMSNorm(c.hidden_size), Attention(c), RMSNorm(c.hidden_size), MoE(c)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.n1(x), cos, sin, cache)
        m, lb, z = self.moe(self.n2(x))
        return x + m, lb, z


class AlliceMoE(nn.Module):
    def __init__(self, c: Config = Config()):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab_size, c.hidden_size)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.num_layers))
        self.norm = RMSNorm(c.hidden_size)
        self.head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
        self.head.weight = self.embed.weight  # tied, like v1
        cos, sin = rope_tables(c.hidden_size // c.num_heads, c.max_seq_len, c.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.grad_ckpt = False
        self.apply(self._init)
        for n, p in self.named_parameters():  # GPT-2 style: shrink the residual output layers
            if n.endswith(("o.weight", "down.weight")):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * c.num_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, caches=None, pos=0):
        T = idx.shape[1]
        cos, sin = self.cos[pos:pos + T].to(self.embed.weight.dtype), self.sin[pos:pos + T].to(self.embed.weight.dtype)
        x = self.embed(idx)
        lb = z = 0.0
        for i, b in enumerate(self.blocks):
            if self.grad_ckpt and self.training:
                x, l, zz = checkpoint(b, x, cos, sin, use_reentrant=False)
            else:
                x, l, zz = b(x, cos, sin, caches[i] if caches is not None else None)
            lb, z = lb + l, z + zz
        logits = self.head(self.norm(x))
        if targets is None:
            return logits, None, None
        ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        aux = self.c.lb_loss_weight * lb / len(self.blocks) + self.c.z_loss_weight * z / len(self.blocks)
        return logits, ce, ce + aux

    @torch.no_grad()
    def generate(self, idx, max_new=200, temperature=0.8, top_p=0.95, repetition_penalty=1.1):
        """KV-cached sampling; temperature 0 = greedy."""
        caches = [dict() for _ in self.blocks]
        logits, _, _ = self(idx, caches=caches, pos=0)
        out = idx
        for _ in range(max_new):
            l = logits[:, -1, :].float()
            if repetition_penalty != 1.0:
                prev = l.gather(1, out)
                l.scatter_(1, out, torch.where(prev > 0, prev / repetition_penalty, prev * repetition_penalty))
            if temperature <= 0:
                nxt = l.argmax(-1, keepdim=True)
            else:
                p = (l / temperature).softmax(-1)
                sp, si = p.sort(-1, descending=True)
                keep = sp.cumsum(-1) - sp < top_p
                sp = sp * keep
                nxt = si.gather(1, torch.multinomial(sp / sp.sum(-1, keepdim=True), 1))
            out = torch.cat([out, nxt], 1)
            if out.shape[1] >= self.c.max_seq_len:
                break
            logits, _, _ = self(nxt, caches=caches, pos=out.shape[1] - 1)
        return out
