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


class Head(nn.Module):
    """
    One head of self attention
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        head_size = config.head_size
        self.key = nn.Linear(config.d_model, head_size, bias=False)
        self.query = nn.Linear(config.d_model, head_size, bias=False)
        self.value = nn.Linear(config.d_model, head_size, bias=False)
        self.register_buffer(
            "tril", torch.tril(torch.ones(config.block_size, config.block_size))
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        """
        Computes a weighted aggregation of the values
        """
        B, T, C = x.shape

        k, q, v = self.key(x), self.query(x), self.value(x)  # Each (B, T, head_size)

        # Compute self attention scores
        w = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B, T, T)

        # Set the future value entries to -inf to disable them
        w = w.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # (B, T, T)

        # Apply softmax across the row to normalize the weights and map them onto [0,1]
        # Do this instead of manual normalization to avoid negative weighs and large dynamic range
        w = F.softmax(w, dim=-1)  # (B, T, T)

        # Randomly stop some token attending to others to avoid overfitting
        w = self.dropout(w)

        return w @ v


class MultiHeadAttention(nn.Module):
    """
    Multiple self-attention heads in parallel
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head(config) for _ in range(config.num_heads)]
        )
        self.proj = nn.Linear(config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))

        return out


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

    def forward(self, idx, targets=None):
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
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T), ignore_index=-100)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, eos_tok=None, greedy=False):
        """
        Generate a series of tokens until the eos_tok is produced, or max_new_tokens limit is hit
        """

        if eos_tok is not None:
            assert idx.size(0) == 1, "stopping at eos_id currently supports one sequence (B=1)"

        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.config.block_size :])
            logits = logits[:, -1, :] / temperature
            if greedy:
                idx_next = logits.argmax(dim=-1, keepdim=True) # (B, 1)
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
