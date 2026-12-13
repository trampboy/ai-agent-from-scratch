"""P1.2 练习：用小型两类数据练 logits 与交叉熵。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/08_binary_classification.py

数据是二维平面上的两类点。模型输出 2 维 logits（未做 softmax）。
使用 nn.CrossEntropyLoss，它内部会做 log-softmax，不要再手动 softmax。

阅读（卡关时按顺序看）：
- 主读：《动手学深度学习》3.4 softmax 回归、3.5–3.7 实现与简洁实现
  https://zh.d2l.ai/chapter_linear-networks/softmax-regression.html
  https://zh.d2l.ai/chapter_linear-networks/softmax-regression-concise.html
- 补充：4.1 多层感知机（本练习里的 ReLU 隐藏层）
  https://zh.d2l.ai/chapter_multilayer-perceptrons/mlp.html
- API：务必读 CrossEntropyLoss 输入要求（logits + 类别索引）
  https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
"""

import torch
from torch import nn


def make_toy_data() -> tuple[torch.Tensor, torch.Tensor]:
    # 类别 0 集中在左下，类别 1 集中在右上。
    class0 = torch.tensor(
        [
            [0.0, 0.1],
            [0.2, 0.0],
            [0.1, 0.2],
            [-0.1, 0.0],
        ],
        dtype=torch.float32,
    )
    class1 = torch.tensor(
        [
            [1.0, 1.1],
            [1.2, 0.9],
            [0.9, 1.0],
            [1.1, 1.2],
        ],
        dtype=torch.float32,
    )
    x = torch.cat([class0, class1], dim=0)
    y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    return x, y


def main() -> None:
    torch.manual_seed(0)
    x, y = make_toy_data()
    print("x.shape：", tuple(x.shape), "y.shape：", tuple(y.shape))

    # TODO 1：定义模型。可用 nn.Sequential(
    #   nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 2)
    # )，最后一维是两类的 logits。
    model = None
    if model is None:
        print("请先定义分类模型。")
        return

    # TODO 2：定义 loss_fn = nn.CrossEntropyLoss() 与 SGD 优化器。
    loss_fn = None
    optimizer = None
    if loss_fn is None or optimizer is None:
        print("请定义 CrossEntropyLoss 与优化器。")
        return

    num_steps = 200
    for step in range(1, num_steps + 1):
        # TODO 3：标准训练步：zero_grad → 前向 → loss → backward → step。
        # logits = model(x)
        # loss = loss_fn(logits, y)
        pass

        if step % 50 == 0 or step == 1:
            # TODO 4：在 no_grad 下用 argmax 得到预测类别，打印 loss 与准确率。
            print(f"step={step}: 请打印 loss 与 accuracy")

    # TODO 5：训练结束后，打印每个样本的预测类别，并与 y 对照。
    print("TODO 5：请打印预测结果。")


if __name__ == "__main__":
    main()
