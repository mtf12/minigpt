# Decoder-only GPT with learned positions, pre-norm blocks and tied input/output embeddings.
import math

import torch
from torch import nn
from torch.nn import functional as F

import gpt_config as config
import transformer_block


# Pick CUDA (Colab) first, then Apple MPS, then CPU. Used by run_gpt and the training.
def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Tokens that would complete an n-gram that already appeared in `sequence` (so the next token cannot repeat it).
def banned_ngram_tokens(sequence, n):
    if len(sequence) < n:
        return []
    prefix = sequence[len(sequence) - (n - 1):]
    return list({sequence[i + n - 1] for i in range(len(sequence) - n + 1) if sequence[i:i + n - 1] == prefix})


# Build a GPT model with configurable dimensions for small CPU tests.
class GPTModel(nn.Module):
    # Create embeddings, transformer blocks, final norm and the tied output layer.
    def __init__(self, vocab_size=config.VOCAB_SIZE, pad_id=config.PAD_ID, eos_id=config.EOS_ID,
                 n_layer=config.N_LAYER, n_head=config.N_HEAD, d_model=config.D_MODEL,
                 context_length=config.CONTEXT_LENGTH, dropout=config.DROPOUT):
        super().__init__()
        # The shape of this model, saved inside every checkpoint so it can be rebuilt without gpt_config.py.
        self.model_config = {"vocab_size": vocab_size, "pad_id": pad_id, "eos_id": eos_id, "n_layer": n_layer,
                             "n_head": n_head, "d_model": d_model, "context_length": context_length, "dropout": dropout}
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.eos_id = eos_id
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(context_length, d_model)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([transformer_block.TransformerBlock(n_head, d_model, dropout) for _ in range(n_layer)])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

        residual_std = 0.02 / math.sqrt(2 * n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp[2].weight, mean=0.0, std=residual_std)

    # Initialize linear and embedding weights with the GPT normal distribution.
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            if module is not self.lm_head:
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    # Return next-token logits and optional cross-entropy for already-shifted targets.
    def forward(self, ids, targets=None):
        _, seq_len = ids.shape
        positions = torch.arange(seq_len, device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.final_norm(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1), ignore_index=self.pad_id)
        return logits, loss

    # Count all parameters once and return the total and non-embedding counts.
    def count_parameters(self):
        total = sum(parameter.numel() for parameter in self.parameters())
        embeddings = self.token_embedding.weight.numel() + self.position_embedding.weight.numel()
        return total, total - embeddings

    # Sample next tokens with temperature, top-k and top-p, discouraging repeats, stopping when EOS is generated.
    def generate(self, ids, max_new_tokens=config.MAX_NEW_TOKENS, temperature=config.TEMPERATURE, top_k=config.TOP_K,
                 top_p=config.TOP_P, repetition_penalty=config.REPETITION_PENALTY,
                 repetition_window=config.REPETITION_WINDOW, no_repeat_ngram_size=config.NO_REPEAT_NGRAM_SIZE):
        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits, _ = self(ids[:, -self.context_length:])
                logits = logits[:, -1, :].float()

                if repetition_penalty != 1.0:
                    recent = ids[:, -repetition_window:]
                    scores = torch.gather(logits, 1, recent)
                    scores = torch.where(scores < 0, scores * repetition_penalty, scores / repetition_penalty)
                    logits.scatter_(1, recent, scores)

                if no_repeat_ngram_size > 1:
                    for row in range(ids.size(0)):
                        banned = banned_ngram_tokens(ids[row].tolist(), no_repeat_ngram_size)
                        if banned:
                            logits[row, banned] = float("-inf")

                logits = logits / temperature

                if top_k is not None:
                    values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < values[:, -1:]] = float("-inf")

                if top_p is not None and top_p < 1.0:
                    sorted_logits, sorted_index = torch.sort(logits, descending=True)
                    sorted_probabilities = F.softmax(sorted_logits, dim=-1)
                    # drop a token when the tokens before it already hold top_p of the probability (the best token is always kept)
                    drop = sorted_probabilities.cumsum(dim=-1) - sorted_probabilities > top_p
                    sorted_logits[drop] = float("-inf")
                    logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_index, sorted_logits)

                probabilities = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probabilities, num_samples=1)
                ids = torch.cat((ids, next_id), dim=1)
                if torch.any(next_id == self.eos_id):
                    break
        return ids