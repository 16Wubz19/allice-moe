import torch
import torch.nn as nn
from attention import Attention
from moe import MoE


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_size)
        self.attn = Attention(config)
        self.ffn_norm = RMSNorm(config.hidden_size)
        self.moe = MoE(config)

    def forward(self, x, mask=None):
        # Attention with residual
        x = x + self.attn(self.attn_norm(x), mask)
        # MoE FFN with residual
        moe_out, lb_loss = self.moe(self.ffn_norm(x))
        x = x + moe_out
        return x, lb_loss
