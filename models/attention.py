from torch import nn
from torch.nn import functional as F

from translator.models.config import TransformerConfig

class MultiHeadAttention(nn.Module):
    """
    Multiple heads of causal self-attention, computed together.

    All heads share one Linear that produces q, k and v at once, and the heads are
    run as an extra batch dimension: (B, num_heads, T, head_size). The attention
    itself is F.scaled_dot_product_attention, which picks a fused kernel (flash
    attention under bf16/fp16 autocast on a supported GPU) and never stores the
    (T, T) score matrix in GPU memory. It computes the same thing as:

        w = softmax(mask(q @ k^T / sqrt(head_size))) -> dropout -> w @ v
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        assert config.d_model % config.num_heads == 0, (
            "d_model must divide evenly into heads"
        )
        self.num_heads = config.num_heads
        self.head_size = config.head_size

        # q, k and v for every head in one matmul: d_model -> 3 * d_model
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.proj = nn.Linear(config.d_model, config.d_model)
        self.attn_dropout = (
            config.dropout
        )  # a probability: SDPA applies it to the weights
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        B, T, C = x.shape

        # (B, T, 3C) -> three (B, T, C) tensors
        q, k, v = self.qkv(x).split(C, dim=-1)

        # Split C into heads and move heads next to the batch dimension:
        # (B, T, C) -> (B, T, num_heads, head_size) -> (B, num_heads, T, head_size)
        q = q.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_size).transpose(1, 2)

        # Causal attention for all heads at once. is_causal=True replaces the tril mask.
        # Dropout on the attention weights only while training.
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )  # (B, num_heads, T, head_size)

        # Join the heads back together: -> (B, T, num_heads, head_size) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        return self.resid_dropout(self.proj(out))

