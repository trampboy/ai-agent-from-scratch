"""P1.4 练习：快捷连接与 Transformer 块。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/14_transformer_block.py

目标：把多头因果注意力、前馈网络、LayerNorm 和残差连接组装成一个块。
本练习采用教材中的 Pre-LN：先 LayerNorm，再子层，再把结果加回输入。
本练习先不加 dropout，便于核对形状和数值。

阅读（卡关时按顺序看）：
- 主读：本机《从零构建大模型》中文版 epub
  - **4.4** 添加快捷连接
  - **4.5** 在 Transformer 块中连接注意力和线性层
  配套代码：https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04
- 先完成 11_multihead_attention.py、12_layer_norm.py、13_feedforward_gelu.py
- 下面已给出这三份练习的参考实现，便于本文件独立运行；请对照你自己的代码
"""

import math

import torch
from torch import nn


class MultiHeadCausalAttention(nn.Module):
    """来自 11_multihead_attention.py 的已完成实现，本练习直接复用。"""

    def __init__(self, emb_dim: int, context_length: int, num_heads: int) -> None:
        super().__init__()
        assert emb_dim % num_heads == 0
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads
        self.W_query = nn.Linear(emb_dim, emb_dim, bias=False)
        self.W_key = nn.Linear(emb_dim, emb_dim, bias=False)
        self.W_value = nn.Linear(emb_dim, emb_dim, bias=False)
        self.out_proj = nn.Linear(emb_dim, emb_dim)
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
        context = attn_weights @ V
        context = context.transpose(1, 2).contiguous().view(b, seq, self.emb_dim)
        return self.out_proj(context)


class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        # scale 初值为 1、shift 初值为 0：刚开始几乎不改变归一化结果
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        # unbiased=False：总体方差，分母是 n，与 nn.LayerNorm 一致
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        # 减均值后以 0 为中心，再除以标准差；eps 防止方差为 0 时除零
        norm = (x - mean) / torch.sqrt(var + self.eps)
        # 每个特征维度各自缩放、平移；初值下这一步几乎是恒等变换
        return self.scale * norm + self.shift


class GELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 教材中的 tanh 近似；对每个元素独立计算，形状保持不变
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


class FeedForward(nn.Module):
    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        # 先扩到 4*emb_dim 再压回 emb_dim，才能和输入做残差相加
        self.layer = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class TransformerBlock(nn.Module):
    def __init__(self, emb_dim: int, context_length: int, num_heads: int) -> None:
        super().__init__()
        # 注意力负责 token 之间交换信息；前馈在每个位置上单独做非线性变换
        # norm1 / norm2 公式相同，但各自有独立的 scale / shift，不能共用一个实例
        self.att = MultiHeadCausalAttention(emb_dim=emb_dim, context_length=context_length, num_heads=num_heads)
        self.ff = FeedForward(emb_dim=emb_dim)
        self.norm1 = LayerNorm(emb_dim=emb_dim)
        self.norm2 = LayerNorm(emb_dim=emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, emb_dim)
        # Pre-LN：先 LayerNorm，再子层，再把结果加回进入该子层时的表示
        # shortcut 必须是归一化之前的 x；注意力和前馈之后形状仍是 (batch, seq, emb_dim)
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = x + shortcut

        # 第二次 shortcut 保存的是注意力子层之后的 x，不是块的原始输入
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        return x + shortcut
        


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 5, 12)
    try:
        block = TransformerBlock(emb_dim=12, context_length=8, num_heads=3)
        y = block(x)
    except (NotImplementedError, AttributeError) as exc:
        print("待实现：", exc)
        return

    print("输入 shape：", tuple(x.shape))
    print("输出 shape：", tuple(y.shape))
    assert y.shape == x.shape

    # 只改最后一个位置：若因果性仍成立，前面位置的块输出应几乎不变
    # LayerNorm / 前馈 / 残差都是逐位置计算；真正跨位置传信息的是注意力
    x2 = x.clone()
    x2[:, -1, :] = torch.randn_like(x2[:, -1, :])
    y2 = block(x2)
    ok = torch.allclose(y[:, :-1], y2[:, :-1], atol=1e-5)
    print("因果遮罩有效：", ok)


if __name__ == "__main__":
    main()
