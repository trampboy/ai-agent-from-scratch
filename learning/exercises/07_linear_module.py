"""P1.2 练习：手写带偏置的线性层，并对照 nn.Linear。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/07_linear_module.py

目标：理解 nn.Module、参数注册，以及 forward 中的 x @ W.T + b。

阅读（卡关时按顺序看）：
- 主读：《动手学深度学习》5.1 层和块、5.2 参数管理
  https://zh.d2l.ai/chapter_deep-learning-computation/model-construction.html
  https://zh.d2l.ai/chapter_deep-learning-computation/parameters.html
- 回顾：3.1–3.3 线性回归（y = Xw + b）
  https://zh.d2l.ai/chapter_linear-networks/linear-regression.html
- API：nn.Module / nn.Linear / nn.Parameter
  https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html
  https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html
"""

import torch
from torch import nn


class TinyLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        # super().__init__() 必须先调用，才能正确注册到 nn.Module
        super().__init__()
        # nn.Parameter 把普通 Tensor 登记为「可学习参数」，会出现在 named_parameters() 里
        # weight 存成 (out, in)，和 nn.Linear 一致；前向时用 .T 变成 (in, out) 再做 x @ W.T
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 习惯写 model(x)，不要直接调 forward；__call__ 内部会走到这里
        return x @ self.weight.T + self.bias


def main() -> None:
    torch.manual_seed(0)  # 固定随机种子，方便复现对照
    x = torch.randn(4, 2)  # 4 个样本，每个 2 维特征

    model = TinyLinear(2, 3)
    y = model(x)  # 等价于经 __call__ 调用 forward；期望形状 (4, 3)

    print("TinyLinear 输出 shape：", tuple(y.shape))
    print("参数：")
    for name, param in model.named_parameters():
        print(f"  {name}: {tuple(param.shape)}")

    # 官方层对照：先拷成相同参数，再比同一 x 下的输出
    ref = nn.Linear(2, 3)
    with torch.no_grad():  # 拷贝参数时不需要记录梯度
        ref.weight.copy_(model.weight)  # copy_：原地把右边的值写入左边
        ref.bias.copy_(model.bias)

    y_ref = ref(x)
    # allclose：允许微小浮点误差；True 说明公式与 nn.Linear 一致
    print("与 nn.Linear 输出一致：", torch.allclose(y, y_ref))


if __name__ == "__main__":
    main()
