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
    # dim=0：沿样本维拼接 → (8, 2)；标签前 4 个为 0，后 4 个为 1
    x = torch.cat([class0, class1], dim=0)
    y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    return x, y


def main() -> None:
    torch.manual_seed(0)
    x, y = make_toy_data()
    print("x.shape：", tuple(x.shape), "y.shape：", tuple(y.shape))

    # Sequential：按顺序串层；最后一维 2 是两类 logits，不要再加 softmax
    model = nn.Sequential(
        nn.Linear(2, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )
    # CrossEntropyLoss 吃 logits + 类别索引；SGD 负责按梯度更新 model.parameters()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    num_steps = 200
    for step in range(1, num_steps + 1):
        # 标准训练步：清梯度 → 前向 → 损失 → 反传 → 更新参数
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()

        if step % 50 == 0 or step == 1:
            # 评估不算梯度；argmax(dim=1) 取每行最大 logit 的类别下标
            with torch.no_grad():
                pred = logits.argmax(dim=1)
                accuracy = (pred == y).float().mean()
            print(
                f"step={step}: loss={loss.item():.4f}, "
                f"accuracy={accuracy.item():.3f}"
            )

    # 训练结束后再前向一次，打印预测与标签对照
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    print("y：", y.tolist())
    print("pred：", pred.tolist())


if __name__ == "__main__":
    main()
