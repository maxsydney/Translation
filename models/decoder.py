import torch
from torch import nn
from torch.nn import functional as F

from translator.models.config import TransformerConfig
from translator.models.layers import Block


class DecoderTransformer(nn.Module):
    """
    Assemble the decoder from the paper
    """

    def __init__(self, config: TransformerConfig):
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

        if targets is None:
            # Inference: only the last position's logits are needed to pick the next token,
            # so skip projecting the other T-1 positions onto the vocabulary. lm_head is the
            # largest matmul per position (C x vocab_size), and this also avoids allocating
            # a (B, T, vocab_size) tensor only to throw most of it away. Indexing with [-1]
            # rather than -1 keeps the time dimension, so callers still get (B, 1, vocab_size)
            # and can use logits[:, -1, :] unchanged.
            logits = self.lm_head(x[:, [-1], :])  # (B, 1, vocab_size)
            return logits, None

        # Training: every position predicts its next token, so all T logits are needed
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # Flatten the first 2 dimensions (B*T, C), so that it works with cross_entropy
        loss = F.cross_entropy(
            logits.view(B * T, -1),
            targets.view(B * T),
            ignore_index=-100,
            label_smoothing=label_smoothing,
        )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, eos_tok, n_beams=1, alpha=0.6):
        """
        Generate a series of tokens until the eos_tok is produced, or max_new_tokens limit is hit
        """

        def normalize_score(score: float, seq_len: float, alpha: float) -> float:
            """
            Normalize the score of a single beam based on a heuristic function of
            its length. I am not using the coverage score from the reference because the attention matrix is
            not available when using Torch's scaled_dot_product_attention. 
            Ref: Google's Machine Translation System: Bridging the Gap between Human and Machine Translation
            """
            norm_factor = ((5 + seq_len + 1) / 6) ** alpha  # eq. 14
            return score / norm_factor

        assert idx.size(0) == 1, (
            "stopping at eos_id currently supports one sequence (B=1)"
        )

        seqs = idx
        running_scores = torch.zeros(1, device=idx.device)
        finished = []
        best_finished = float("-inf")  # best normalised score among finished hypotheses

        for n in range(max_new_tokens):
            # Crop to the last block_size tokens, because that's the size of the positional embeddings
            logits, _ = self(seqs[:, -self.config.block_size :])
            logits = logits[:, -1, :]  # Cast to (k, V)

            p_next = F.log_softmax(logits, dim=1)
            candidate_scores = running_scores[:, None] + p_next

            # Flatten and take the top 2k candidates
            top_scores, flat_idx = torch.topk(candidate_scores.flatten(), k=2 * n_beams)

            # Find the parent candidate, and the token to append to it, for each of the top scorers
            V = p_next.size(-1)
            parent_candidate = (
                flat_idx // V
            )  # V is vocab size, so int div tells us which parent this score corresponds to
            next_tok = flat_idx % V  # And the remaineder is the tok idx

            # Now, sort the 2K candidates into finished and live
            live = []
            for i in range(2 * n_beams):
                if next_tok[i] == eos_tok:
                    # This candidate has finished. Add it to finished array
                    score = normalize_score(top_scores[i], n, alpha)
                    finished.append((seqs[parent_candidate[i]], score.item()))
                    best_finished = max(best_finished, score)
                else:
                    # This candidate is still going. Remember the index
                    live.append(i)

                if len(live) >= n_beams:
                    break

            # Build the new beam from live survivors
            seqs = torch.cat(
                (seqs[parent_candidate[live]], next_tok[live][:, None]), dim=1
            )  # [k, T+1]
            running_scores = top_scores[live]

            # Stop once no live hypothesis is likely to beat the best finished one.
            # live was filled in topk order, so running_scores[0] is the best live hypothesis.
            # A raw log-prob can only fall as a hypothesis grows, so with alpha=0 this test is
            # exact. With alpha>0 a longer hypothesis's normalised score can still rise, so
            # normalising at the current length (n+1 tokens) is a heuristic, the same one
            # Hugging Face uses by default. The exact bound divides by lp(max_new_tokens).
            best_live = normalize_score(running_scores[0].item(), n, alpha)
            if best_live < best_finished:
                break

        # Sort the finished sequences and return the best
        if finished:
            best_seq, best_score = max(finished, key=lambda f: f[1])
            completed = True
        else:
            best_seq = seqs[0]
            best_score = running_scores[0] / (((5 + max_new_tokens) / 6) ** alpha)
            completed = False

        return best_seq[None, :], best_score, completed

    def save(self, path, **extra):
        torch.save(
            {"config": self.config.to_dict(), "model": self.state_dict(), **extra}, path
        )
