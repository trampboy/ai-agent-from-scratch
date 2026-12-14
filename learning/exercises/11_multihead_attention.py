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
        assert emb_dim % num_heads == 0
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads

        # TODO 1：定义 W_query / W_key / W_value / out_proj。
        # 前三个：nn.Linear(emb_dim, emb_dim, bias=False)
        # out_proj：nn.Linear(emb_dim, emb_dim)
        # 注册与 10_causal_attention 相同的上三角 bool mask。
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (b, seq, emb_dim)
        b, seq, _ = x.shape

        # TODO 2：计算 Q、K、V，再 reshape/transpose 成
        #   (b, num_heads, seq, head_dim)
        # 提示：view(b, seq, num_heads, head_dim).transpose(1, 2)

        # TODO 3：每个头做缩放点积；mask 后 softmax；乘 V。
        # scores 形状：(b, num_heads, seq, seq)

        # TODO 4：把多头结果 transpose + contiguous + view 回 (b, seq, emb_dim)，
        # 再经过 out_proj 返回。
        raise NotImplementedError("请实现 MultiHeadCausalAttention.forward")


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 5, 12)
    model = MultiHeadCausalAttention(emb_dim=12, context_length=8, num_heads=3)

    try:
        y = model(x)
    except (NotImplementedError, AttributeError) as exc:
        print("待实现：", exc)
        return

    print("输入 shape：", tuple(x.shape))
    print("输出 shape：", tuple(y.shape))
    assert y.shape == x.shape

    # TODO 5：与单头练习类似，改最后一个位置，检查前面位置输出几乎不变。
    print("TODO 5：请做因果性检查，并打印是否通过。")


if __name__ == "__main__":
    main()
