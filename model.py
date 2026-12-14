"""
Basic implementation of the decoder only transformer model presented in
the paper "Attention is all you need"
"""

import torch
from torch import nn
from torch.nn import functional as F

from dataclasses import dataclass, asdict


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 256
    d_model: int = 384
    num_heads: int = 6  # labelled h in paper
    num_layers: int = 6
    dropout: int = 0.2
    bias: bool = True

    @property
    def head_size(self) -> int:
        return self.d_model // self.num_heads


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

    def __init__(self, config: GPTConfig):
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


class FeedForward(nn.Module):
    """
    Simple linear layer followed by a nonlinearity
    """

    def __init__(self, config: GPTConfig):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(config.d_model, 4 * config.d_model),
            nn.ReLU(),
            nn.Linear(4 * config.d_model, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.sa = MultiHeadAttention(config)
        self.ffwd = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.d_model)
        self.ln2 = nn.LayerNorm(config.d_model)

    def forward(self, x):
        # Residual paths with layer normalization on the input to the main path
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))

        return x


class GeneralPurposeTransformer(nn.Module):
    """
    Assemble the decoder from the paper
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # Each token directly reads off the logits for the next token from a table
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding_table = nn.Embedding(config.block_size, config.d_model)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.num_layers)])
        self.ln_f = nn.LayerNorm(config.d_model)

        self.lm_head = nn.Linear(config.d_model, config.vocab_size)
        # Tie the output layer weights to the tok emb table weights to reduce necessary parameters
        # if it's good enough for openAI...
        self.lm_head.weight = self.token_embedding_table.weight

        # These weight initializations are needed due to the above tensor sharing for
        # lm_head and token embedding weights
        nn.init.normal_(self.token_embedding_table.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding_table.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lm_head.bias)

    def forward(self, idx, targets=None, label_smoothing=0.0):
        # idx and targets are both (B, T)
        B, T = idx.shape

        assert T <= self.config.block_size, (
            f"sequence length {T} > block_size {self.config.block_size}"
        )

        tok = self.token_embedding_table(idx)  # Has shape (B. T, n_embed)
        pos = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )  # (T, n_embed)

        x = self.blocks(tok + pos)  # (B, T, C)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Flatten the first 2 dimensions (B*T, C), so that it works with cross_entropy
            loss = F.cross_entropy(
                logits.view(B * T, -1),
                targets.view(B * T),
                ignore_index=-100,
                label_smoothing=label_smoothing,
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        top_k=None,
        eos_tok=None,
        greedy=False,
    ):
        """
        Generate a series of tokens until the eos_tok is produced, or max_new_tokens limit is hit
        """

        if eos_tok is not None:
            assert idx.size(0) == 1, (
                "stopping at eos_id currently supports one sequence (B=1)"
            )

        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.config.block_size :])
            logits = logits[:, -1, :] / temperature
            if greedy:
                idx_next = logits.argmax(dim=-1, keepdim=True)  # (B, 1)
            else:
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                idx_next = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

            # Break when we have reached the end of the stream
            if eos_tok is not None and idx_next.item() == eos_tok:
                break

            idx = torch.cat((idx, idx_next), dim=1)
        return idx

    def save(self, path, **extra):
        torch.save(
            {"config": asdict(self.config), "model": self.state_dict(), **extra}, path
        )

    @classmethod
    def load(cls, path, map_location=None):
        ckpt = torch.load(path, map_location=map_location)
        model = cls(GPTConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["model"])
        if map_location is not None:
            model.to(map_location)
        return model, ckpt
