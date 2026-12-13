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
        super().__init__()
        # TODO 1：创建可学习参数 weight 与 bias。
        # weight 形状 (out_features, in_features)，bias 形状 (out_features,)。
        # 用 nn.Parameter(...) 包装，初始化可用 torch.randn / torch.zeros。
        # 为便于对照，建议：
        #   self.weight = nn.Parameter(torch.randn(out_features, in_features))
        #   self.bias = nn.Parameter(torch.zeros(out_features))
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO 2：返回 x @ weight.T + bias。
        raise NotImplementedError("请实现 TinyLinear.forward")


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 2)

    # TODO 3：实例化 TinyLinear(2, 3)，对 x 做前向，打印输出形状。
    model = TinyLinear(2, 3)
    # y = ...
    y = None

    if y is None:
        print("请完成 TinyLinear 的参数与 forward，并对 x 计算 y。")
        print("当前 named_parameters：", list(model.named_parameters()))
        return

    print("TinyLinear 输出 shape：", tuple(y.shape))
    print("参数：")
    for name, param in model.named_parameters():
        print(f"  {name}: {tuple(param.shape)}")

    # TODO 4：用 nn.Linear(2, 3) 做对照。
    # 把官方层的 weight/bias 复制成与 TinyLinear 相同后，比较输出是否接近。
    # 提示：
    #   ref = nn.Linear(2, 3)
    #   with torch.no_grad():
    #       ref.weight.copy_(model.weight)
    #       ref.bias.copy_(model.bias)
    print("TODO 4：请对照 nn.Linear，确认输出一致。")


if __name__ == "__main__":
    main()
