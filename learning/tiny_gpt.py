"""P1 已完成的微型 GPT，供 P2 训练练习复用。

结构与 learning/exercises/15_gpt_model.py 一致，并增加可选 dropout。
drop_rate=0 时行为与第 15 份练习相同。
"""

from __future__ import annotations

import math

import torch
from torch import nn


class MultiHeadCausalAttention(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        context_length: int,
        num_heads: int,
        drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        assert emb_dim % num_heads == 0
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads
        self.W_query = nn.Linear(emb_dim, emb_dim, bias=False)
        self.W_key = nn.Linear(emb_dim, emb_dim, bias=False)
        self.W_value = nn.Linear(emb_dim, emb_dim, bias=False)
        self.out_proj = nn.Linear(emb_dim, emb_dim)
        self.dropout = nn.Dropout(drop_rate)
        mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq, _ = x.shape
        Q = self.W_query(x).view(b, seq, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_key(x).view(b, seq, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_value(x).view(b, seq, self.num_heads, self.head_dim).transpose(1, 2)
        attn_scores = Q @ K.transpose(-2, -1) / math.sqrt(self.head_dim)
        attn_scores = attn_scores.masked_fill(self.mask[:seq, :seq], float("-inf"))
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        context = attn_weights @ V
        context = context.transpose(1, 2).contiguous().view(b, seq, self.emb_dim)
        return self.out_proj(context)


class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm + self.shift


class GELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


class FeedForward(nn.Module):
    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        context_length: int,
        num_heads: int,
        drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.att = MultiHeadCausalAttention(
            emb_dim=emb_dim,
            context_length=context_length,
            num_heads=num_heads,
            drop_rate=drop_rate,
        )
        self.ff = FeedForward(emb_dim=emb_dim)
        self.norm1 = LayerNorm(emb_dim=emb_dim)
        self.norm2 = LayerNorm(emb_dim=emb_dim)
        self.dropout = nn.Dropout(drop_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        x = self.dropout(self.att(x))
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.dropout(self.ff(x))
        return x + shortcut


class GPTModel(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        drop_rate = float(cfg.get("drop_rate", 0.0))
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(drop_rate)
        self.trf_blocks = nn.Sequential(
            *[
                TransformerBlock(
                    emb_dim=cfg["emb_dim"],
                    context_length=cfg["context_length"],
                    num_heads=cfg["n_heads"],
                    drop_rate=drop_rate,
                )
                for _ in range(cfg["n_layers"])
            ]
        )
        self.final_norm = LayerNorm(emb_dim=cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        _, seq = token_ids.shape
        positions = torch.arange(seq, device=token_ids.device)
        x = self.tok_emb(token_ids) + self.pos_emb(positions)
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        return self.out_head(x)


def generate_greedy(
    model: GPTModel,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
) -> torch.Tensor:
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, next_id], dim=1)
    return idx


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
