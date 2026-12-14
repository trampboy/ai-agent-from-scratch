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
        # TODO 1：定义 W_query / W_key / W_value，均为 nn.Linear(emb_dim, emb_dim, bias=False)
        # 以及注册因果遮罩 buffer：
        #   mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        #   self.register_buffer("mask", mask)
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, emb_dim)
        # TODO 2：计算 Q、K、V。
        # TODO 3：attn_scores = Q @ K.transpose(-2, -1) / sqrt(emb_dim)
        # TODO 4：用 self.mask 把上三角（未来位置）填成 -inf，再 softmax 得到权重。
        #         注意 seq 可能短于 context_length，只取 mask[:seq, :seq]。
        # TODO 5：返回 attn_weights @ V，形状与 x 相同。
        raise NotImplementedError("请实现 CausalSelfAttention.forward")


def main() -> None:
    torch.manual_seed(0)
    batch_size = 1
    seq_len = 4
    emb_dim = 8
    context_length = 4

    x = torch.randn(batch_size, seq_len, emb_dim)
    attn = CausalSelfAttention(emb_dim, context_length)

    # TODO 6：前向得到 y，打印 y.shape，应为 (1, 4, 8)。
    try:
        y = attn(x)
    except NotImplementedError as exc:
        print(exc)
        return

    print("y.shape：", tuple(y.shape))

    # TODO 7：验证因果性。
    # 复制 x 得到 x2，只修改最后一个时间步 x2[:, -1, :]；
    # 比较 y 与 y2 在位置 0..seq_len-2 是否几乎相同（未来不泄漏到过去）。
    # 提示：torch.allclose(y[:, :-1], y2[:, :-1], atol=1e-5)
    print("TODO 7：请完成因果遮罩有效性检查。")


if __name__ == "__main__":
    main()
