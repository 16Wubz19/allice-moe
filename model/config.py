class ModelConfig:
    vocab_size = 32000
    hidden_size = 768
    num_layers = 12
    num_heads = 12
    max_seq_len = 512
    rope_theta = 10000.0
    dropout = 0.0
    
    num_experts = 8
    num_experts_per_token = 2
    expert_hidden_size = 1536
    
    @property
    def head_dim(self):
        return self.hidden_size // self.num_heads
