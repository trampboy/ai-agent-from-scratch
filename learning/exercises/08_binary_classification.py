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
        # ----- 标准训练步（每步更新一次参数）-----
        # 1) 清梯度：上一步的 .grad 还在，必须先清零，否则会累加
        optimizer.zero_grad()
        # 2) 前向：x (8,2) → logits (8,2)，每行是两类的原始分数
        logits = model(x)
        # 3) 损失：logits 与标签 y 比较，得到标量；越大说明错得越狠
        loss = loss_fn(logits, y)
        # 4) 反传：从 loss 往回算，给每个参数填上 .grad（该往哪边改）
        loss.backward()
        # 5) 更新：SGD 执行 参数 -= lr * grad，真正改 weight/bias
        optimizer.step()

        if step % 50 == 0 or step == 1:
            # 只观察效果，不更新参数，所以包在 no_grad 里
            with torch.no_grad():
                # argmax(dim=1)：每行取分数最大的列下标 → 预测类别 (8,)
                pred = logits.argmax(dim=1)
                # 与真实标签逐个比较，True→1.0，再取平均 = 准确率
                accuracy = (pred == y).float().mean()
            # .item() 把单元素 Tensor 转成 Python 数字，方便打印
            print(
                f"step={step}: loss={loss.item():.4f}, "
                f"accuracy={accuracy.item():.3f}, "
                f"pred={pred}, "
                f"y={y}"
            )

    # 训练结束后再前向一次，避免复用循环里最后一次的 pred
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=1)
    print("logits：", logits.tolist())
    print("y：", y.tolist())
    print("pred：", pred.tolist())

if __name__ == "__main__":
    main()
