"""P1.4 练习：GELU 与位置前馈网络。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/13_feedforward_gelu.py

目标：注意力负责让 token 之间交换信息；前馈网络在每个位置上单独做非线性变换。
结构：Linear(emb → 4*emb) → GELU → Linear(4*emb → emb)，输出形状与输入相同。

阅读（卡关时按顺序看）：
- 主读：本机《从零构建大模型》中文版 epub → **4.3** 实现带有 GELU 激活函数的前馈网络
  配套代码：https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04
- 补充：《动手学深度学习》4.1 多层感知机（隐藏层 + 激活）
  https://zh.d2l.ai/chapter_multilayer-perceptrons/mlp.html
- API：nn.Linear / nn.Sequential
  https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html
"""

import math

import torch
from torch import nn


class GELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 教材中的 tanh 近似：0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        # 对每个元素独立计算，形状保持不变
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


class FeedForward(nn.Module):
    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        # Sequential 按顺序串层：上一层输出自动成为下一层输入
        # 第一层把最后一维从 emb_dim 扩到 4*emb_dim，给非线性变换更宽的空间
        # 第二层再压回 emb_dim，才能和输入做残差相加、继续堆叠
        self.layer = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # nn.Linear 只作用在最后一维；每个位置各自变换，位置之间不交换信息
        return self.layer(x)


def main() -> None:
    torch.manual_seed(0)
    emb_dim = 8
    x = torch.randn(2, 5, emb_dim)

    gelu = GELU()
    ff = FeedForward(emb_dim)
    y_gelu = gelu(x)
    y = ff(x)

    print("GELU 输出 shape：", tuple(y_gelu.shape))
    print("FeedForward 输出 shape：", tuple(y.shape))
    assert y_gelu.shape == x.shape
    assert y.shape == x.shape

    # 与 PyTorch 内置 GELU(approximate='tanh') 对照
    ref = nn.GELU(approximate="tanh")(x)
    print("与 nn.GELU(approximate='tanh') 一致：", torch.allclose(y_gelu, ref, atol=1e-5))

    # 前馈网络不会混合不同位置：每个 token 只改自己的特征
    print("前馈网络是否混合不同位置的信息：不会，只改自己位置的特征")


if __name__ == "__main__":
    main()
