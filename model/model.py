import torch
import torch.nn as nn
from config import ModelConfig
from transformer import TransformerBlock, RMSNorm


class MoELanguageModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.norm = RMSNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Weight tying
        self.lm_head.weight = self.embed.weight

        # Init weights
        self.apply(self._init_weights)
        self.gradient_checkpointing = False

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, targets=None):
        B, T = input_ids.shape
        x = self.embed(input_ids)

        total_lb_loss = 0.0
        for layer in self.layers:
            x, lb_loss = layer(x)
            total_lb_loss += lb_loss

        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
                ignore_index=-1
            )
            # Add load balancing loss
            loss = loss + 0.01 * total_lb_loss

        return logits, loss

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    config = ModelConfig()
    model = MoELanguageModel(config)
    print(f"Parameters: {model.num_parameters():,}")
    
    # Test forward pass
    x = torch.randint(0, config.vocab_size, (2, 128))
    logits, loss = model(x, x)
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
