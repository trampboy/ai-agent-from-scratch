"""P0 练习：用 PyTorch 自动求导重做一次参数更新。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/02_autograd.py

与 01_gradient_descent.py 对照：观察 zero_grad、backward、step 各步前后的变化。
"""

import torch


def main() -> None:
    x = 3.0
    target_value = 12.0
    learning_rate = 0.01
    num_steps = 10

    # Tensor 是 PyTorch 的数值容器；本例只存一个数。
    # requires_grad=True 表示需要计算损失对 w 的梯度。
    # 使用 float64，便于与上一份 Python 浮点练习对照。
    w = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.SGD([w], lr=learning_rate)

    for step in range(1, num_steps + 1):
        optimizer.zero_grad()

        prediction = x * w
        loss = (prediction - target_value) ** 2
        print(f"第 {step} 步，backward 前：w={w.item():.6f}，损失={loss.item():.6f}")

        loss.backward()

        gradient = None if w.grad is None else w.grad.item()
        print(f"backward 后：w={w.item():.6f}，w.grad={gradient}")

        optimizer.step()

        # 这里只查看更新后的结果，无需记录供反向传播使用的计算过程。
        with torch.no_grad():
            new_prediction = x * w
            new_loss = (new_prediction - target_value) ** 2
        print(
            f"step 后：w={w.item():.6f}，"
            f"预测={new_prediction.item():.6f}，损失={new_loss.item():.6f}"
        )


if __name__ == "__main__":
    main()
