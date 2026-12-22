import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.expert_hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.expert_hidden_size, bias=False)
        self.down_proj = nn.Linear(config.expert_hidden_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.num_experts_per_token = config.num_experts_per_token
        self.experts = nn.ModuleList([Expert(config) for _ in range(config.num_experts)])
        self.router = nn.Linear(config.hidden_size, config.num_experts, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        x_flat = x.view(-1, C)

        # Router scores
        router_logits = self.router(x_flat)
        router_probs = F.softmax(router_logits, dim=-1)

        # Top-k experts per token
        top_k_probs, top_k_indices = torch.topk(router_probs, self.num_experts_per_token, dim=-1)
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)

        # Compute expert outputs
        output = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = (top_k_indices == i).any(dim=-1)
            if not mask.any():
                continue
            expert_input = x_flat[mask]
            expert_output = expert(expert_input)
            # Weight by router probability
            expert_weight = top_k_probs[mask][top_k_indices[mask] == i].unsqueeze(-1)
            output[mask] += expert_weight * expert_output

        # Load balancing loss
        load = router_probs.mean(dim=0)
        lb_loss = self.num_experts * (load * router_probs.mean(dim=0)).sum()

        return output.view(B, T, C), lb_loss
