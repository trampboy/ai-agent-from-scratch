"""P1.3 练习：单头自注意力 + 因果遮罩。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/10_causal_attention.py

步骤：Q/K/V 线性映射 → 缩放点积分数 → 因果 mask → softmax → 加权 V。
最后用「改未来 token 是否影响过去位置」验证 mask 是否生效。

阅读（卡关时按顺序看）：
- 主读：本机《从零构建大模型》中文版 epub 第 3 章（先单头因果）
  - 3.3–3.4 自注意力与可训练权重（Q/K/V、缩放点积）
  - 3.5 因果注意力（尤其 3.5.1 应用因果注意力掩码、3.5.3 实现一个紧凑的因果注意力类）
  配套代码：https://github.com/rasbt/LLMs-from-scratch/tree/main/ch03
- 补充：《动手学深度学习》10.3、10.6
  https://zh.d2l.ai/chapter_attention-mechanisms/attention-scoring-functions.html
  https://zh.d2l.ai/chapter_attention-mechanisms/self-attention-and-positional-encoding.html
- API：torch.triu / masked_fill / softmax
  https://docs.pytorch.org/docs/stable/generated/torch.triu.html
  https://docs.pytorch.org/docs/stable/generated/torch.Tensor.masked_fill.html
"""

import math

import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    def __init__(self, emb_dim: int, context_length: int) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        # 三个无训练投影：同一输入 x 映射成 Q / K / V（无偏置，单头时输出维 = emb_dim）
        self.W_query = nn.Linear(emb_dim, emb_dim, bias=False)
        self.W_key = nn.Linear(emb_dim, emb_dim, bias=False)
        self.W_value = nn.Linear(emb_dim, emb_dim, bias=False)
        # 上三角 True（不含对角线）=「未来位置」；register_buffer 随模型设备移动，但不算参数
        mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, emb_dim)
        Q = self.W_query(x)
        K = self.W_key(x)
        V = self.W_value(x)

        # 缩放点积：除以 √d，避免维度变大后分数过大、softmax 过尖
        attn_scores = Q @ K.transpose(-2, -1) / math.sqrt(self.emb_dim)

        # 未来位置填 -inf，softmax 后权重为 0；seq 可能短于 context_length，只切 [:seq, :seq]
        _, seq, _ = x.shape
        attn_scores = attn_scores.masked_fill(self.mask[:seq, :seq], float("-inf"))
        attn_weights = torch.softmax(attn_scores, dim=-1)
        # 用注意力权重对 V 加权求和，输出形状与 x 相同
        return attn_weights @ V


def main() -> None:
    torch.manual_seed(0)
    batch_size = 1
    seq_len = 4
    emb_dim = 8
    context_length = 4

    x = torch.randn(batch_size, seq_len, emb_dim)
    attn = CausalSelfAttention(emb_dim, context_length)

    y = attn(x)
    print("y.shape：", tuple(y.shape))

    # 只改最后一个时间步：若因果 mask 生效，过去位置输出应几乎不变
    x2 = x.clone()
    x2[:, -1, :] = torch.randn_like(x2[:, -1, :])
    y2 = attn(x2)
    ok = torch.allclose(y[:, :-1], y2[:, :-1], atol=1e-5)
    print("因果遮罩有效：", ok)


if __name__ == "__main__":
    main()
