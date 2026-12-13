"""P0 练习：同时使用多个样本训练，并检查未参与训练的输入。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/03_batch_training.py

目标：让 w 接近 4，并检查 x=5 时是否预测接近 20。

阅读（卡关时按顺序看）：
- 主读：《动手学深度学习》3.1–3.3（向量化样本、损失对一批数据取平均）
  https://zh.d2l.ai/chapter_linear-networks/linear-regression.html
  https://zh.d2l.ai/chapter_linear-networks/linear-regression-scratch.html
- Tensor 操作不清时回看 2.1
  https://zh.d2l.ai/chapter_preliminaries/ndarray.html
- API：Tensor.mean / torch.no_grad
  https://docs.pytorch.org/docs/stable/generated/torch.Tensor.mean.html
  https://docs.pytorch.org/docs/stable/generated/torch.no_grad.html
- 对照：单样本自动求导 [02_autograd.py](02_autograd.py)
"""

import torch


def main() -> None:
    # 四个样本放在一个一维 Tensor 中，每一对对应一个输入与目标。
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    target = torch.tensor([4.0, 8.0, 12.0, 16.0], dtype=torch.float64)

    w = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.SGD([w], lr=0.01)
    num_steps = 50

    print("训练输入：", x.tolist())
    print("训练目标：", target.tolist())

    for step in range(1, num_steps + 1):
        optimizer.zero_grad()

        prediction = x * w
        # mean() 把四个误差的平方取平均，得到一个标量，供 backward() 使用。
        loss = ((prediction - target) ** 2).mean()
        loss.backward()
        optimizer.step()

        if step % 10 == 0:
            new_prediction = x * w
            new_loss = ((new_prediction - target) ** 2).mean()
            print(f"更新后的 w={w.item():.6f}")
            print(f"更新后的平均损失={new_loss:.6f}")

    # 未参与训练的输入，只用于检查，不进行梯度计算或参数更新。
    with torch.no_grad():
        unseen_x = torch.tensor(5.0, dtype=torch.float64)
        unseen_prediction = unseen_x * w
    print(f"当前 w={w.item():.6f}")
    print(f"未参与训练的输入 x=5，预测={unseen_prediction.item():.6f}，目标=20")


if __name__ == "__main__":
    main()
