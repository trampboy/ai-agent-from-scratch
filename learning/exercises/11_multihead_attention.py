"""P1.3 练习：把单头扩展成多头注意力（含因果遮罩）。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/11_multihead_attention.py

思路：总维度 emb_dim 分给 num_heads 个头，每头维度 head_dim = emb_dim // num_heads；
各头算完再拼回 emb_dim，最后过一层输出投影。

阅读（卡关时按顺序看）：
- 主读：本机《从零构建大模型》中文版 epub → **3.6** 多头注意力
  - 3.6.1 堆叠多个单头注意力层（直观）
  - 3.6.2 使用权重拆分实现多头注意力（本练习对应这条）
  先完成并巩固 10_causal_attention.py（3.4–3.5）
  配套代码：https://github.com/rasbt/LLMs-from-scratch/tree/main/ch03
  精简版：ch03/01_main-chapter-code/multihead-attention.ipynb
- 补充：《动手学深度学习》10.5 多头注意力
  https://zh.d2l.ai/chapter_attention-mechanisms/multi-head-attention.html
- 形状提示：view / transpose 在
  (batch, seq, emb) ↔ (batch, heads, seq, head_dim) 之间转换
  https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html
"""

import math

import torch
from torch import nn


class MultiHeadCausalAttention(nn.Module):
    def __init__(self, emb_dim: int, context_length: int, num_heads: int) -> None:
        super().__init__()
        # 总维度必须能均分到各个头，否则最后无法拼回 emb_dim
        assert emb_dim % num_heads == 0
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads

        # 一次投影到 emb_dim，再在 forward 里拆成 num_heads 个头（对应教材 3.6.2）
        # Q/K/V 无偏置，与 10_causal_attention 一致
        self.W_query = nn.Linear(emb_dim, emb_dim, bias=False)
        self.W_key = nn.Linear(emb_dim, emb_dim, bias=False)
        self.W_value = nn.Linear(emb_dim, emb_dim, bias=False)
        # 各头拼回后做输出投影，混合不同头的信息
        self.out_proj = nn.Linear(emb_dim, emb_dim)
        # 上三角 True（不含对角线）=「未来位置」；register_buffer 随模型设备移动，但不算参数
        mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (b, seq, emb_dim)
        b, seq, _ = x.shape

        # 线性映射后形状仍是 (b, seq, emb_dim)
        # view 拆成 (b, seq, num_heads, head_dim)
        # transpose(1, 2) 换成 (b, num_heads, seq, head_dim)，让每个头单独对整段序列做注意力
        Q = self.W_query(x).view(b, seq, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_key(x).view(b, seq, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_value(x).view(b, seq, self.num_heads, self.head_dim).transpose(1, 2)

        # 每个头内部做缩放点积；拆头后 d = head_dim，所以除以 √head_dim
        # scores: (b, num_heads, seq, seq)
        attn_scores = Q @ K.transpose(-2, -1) / math.sqrt(self.head_dim)
        # seq 可能短于 context_length，只切 [:seq, :seq]；未来位置填 -inf，softmax 后权重为 0
        attn_scores = attn_scores.masked_fill(self.mask[:seq, :seq], float("-inf"))
        attn_weights = torch.softmax(attn_scores, dim=-1)
        # 每个头用自己的权重对 V 加权： (b, num_heads, seq, head_dim)
        context = attn_weights @ V

        # transpose 回到 (b, seq, num_heads, head_dim)
        # transpose 后内存可能不连续，contiguous() 后再 view 才能安全拼回 (b, seq, emb_dim)
        context = context.transpose(1, 2).contiguous().view(b, seq, self.emb_dim)
        return self.out_proj(context)


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 5, 12)
    model = MultiHeadCausalAttention(emb_dim=12, context_length=8, num_heads=3)

    y = model(x)
    print("输入 shape：", tuple(x.shape))
    print("输出 shape：", tuple(y.shape))
    assert y.shape == x.shape

    # 只改最后一个时间步：若因果 mask 生效，过去位置输出应几乎不变
    x2 = x.clone()
    x2[:, -1, :] = torch.randn_like(x2[:, -1, :])
    y2 = model(x2)
    ok = torch.allclose(y[:, :-1], y2[:, :-1], atol=1e-5)
    print("因果遮罩有效：", ok)


if __name__ == "__main__":
    main()
