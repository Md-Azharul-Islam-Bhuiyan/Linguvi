"""Custom Causal Language Model Architecture Definition for vLLM & PyTorch."""

from typing import Optional, List, Tuple
import torch
import torch.nn as nn


class CustomDecoderLayer(nn.Module):
    """Custom Transformer Decoder Layer with Multi-LoRA adaptation points."""

    def __init__(self, hidden_size: int = 4096, num_heads: int = 32):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_size * 4, hidden_size, bias=False),
        )
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.hidden_size**0.5)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        hidden_states = residual + self.o_proj(out)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.mlp(hidden_states)
        return hidden_states


class MyCustomForCausalLM(nn.Module):
    """Custom Causal LM compatible with vLLM PagedAttention and Punica/SGMV Multi-LoRA."""

    def __init__(self, vocab_size: int = 32000, hidden_size: int = 4096, num_layers: int = 32):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([CustomDecoderLayer(hidden_size=hidden_size) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        kv_caches: Optional[List[torch.Tensor]] = None,
        attn_metadata: Optional[object] = None,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)
        return logits
