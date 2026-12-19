"""P1.4 练习：手写 LayerNorm。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/12_layer_norm.py

目标：对每个 token 的最后一维特征做归一化，再乘可学习 scale、加可学习 shift。
实现后应与 nn.LayerNorm 在相同输入上几乎一致。

阅读（卡关时按顺序看）：
- 主读：本机《从零构建大模型》中文版 epub → **4.2** 使用层归一化归一化激活函数
  先看 **4.1** 编码 LLM 架构，知道 LayerNorm 在 GPT 里的位置
  配套代码：https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04
- API：nn.LayerNorm / Tensor.mean / Tensor.var
  https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
  https://docs.pytorch.org/docs/stable/generated/torch.mean.html
  https://docs.pytorch.org/docs/stable/generated/torch.var.html
- 形状提示：mean / var 用 dim=-1、keepdim=True，才能和 (batch, seq, emb) 广播
  方差用总体方差：unbiased=False（或 correction=0）
"""

import torch
from torch import nn


class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        # scale 初值为 1、shift 初值为 0：刚开始几乎不改变归一化结果
        # nn.Parameter 把它们登记为可学习参数，训练时才会被更新
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., emb_dim)，本练习里常见形状是 (batch, seq, emb_dim)
        # 沿最后一维统计：每个 token 只用自己的特征算 mean / var
        # keepdim=True 让结果变成 (..., 1)，才能和 x 广播相减、相除
        mean = x.mean(dim=-1, keepdim=True)
        # unbiased=False：总体方差，分母是 n，与 nn.LayerNorm 一致
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        # 减均值后以 0 为中心，再除以标准差；eps 防止方差为 0 时除零
        norm = (x - mean) / torch.sqrt(var + self.eps)
        # 每个特征维度各自缩放、平移；初值下这一步几乎是恒等变换
        return self.scale * norm + self.shift


def main() -> None:
    torch.manual_seed(0)
    emb_dim = 8
    x = torch.randn(2, 5, emb_dim)

    custom = LayerNorm(emb_dim)
    y = custom(x)

    reference = nn.LayerNorm(emb_dim)

    print("输入 shape：", tuple(x.shape))
    print("输出 shape：", tuple(y.shape))
    assert y.shape == x.shape

    # 刚初始化时 scale=1、shift=0，应接近 nn.LayerNorm
    ok = torch.allclose(y, reference(x), atol=1e-5)
    print("与 nn.LayerNorm 一致：", ok)

    # 刚初始化时 y 几乎等于归一化结果。均值应接近 0；
    # 加上 eps 后，方差会略小于 1。默认打印可能四舍五入成 1.0000。
    token = y[0, 0]
    print("token:", token)
    print("均值:", token.mean().item())
    print("方差:", token.var(unbiased=False).item())


if __name__ == "__main__":
    main()
