"""P0 练习：用纯 Python 完成 10 次梯度下降更新。

运行方式（在项目根目录执行）：
    python3 learning/exercises/01_gradient_descent.py

观察 w 逐渐接近 4、损失逐渐接近 0。

阅读（卡关时按顺序看）：
- 主读：《动手学深度学习》3.1–3.2 线性回归与从零实现（手写梯度更新）
  https://zh.d2l.ai/chapter_linear-networks/linear-regression.html
  https://zh.d2l.ai/chapter_linear-networks/linear-regression-scratch.html
- 概念：导数与梯度方向见 2.4
  https://zh.d2l.ai/chapter_preliminaries/calculus.html
- 题目说明：[00-gradient.md](00-gradient.md)
"""


def main() -> None:
    x = 3
    target_value = 12
    w = 2.0
    learning_rate = 0.01
    num_steps = 10

    initial_prediction = x * w
    initial_loss = (initial_prediction - target_value) ** 2
    print(f"初始：w={w:.4f}，预测={initial_prediction:.4f}，损失={initial_loss:.4f}")

    for step in range(1, num_steps + 1):
        prediction = x * w
        loss = (prediction - target_value) ** 2
        gradient = 2 * (prediction - target_value) * x
        w = w - learning_rate * gradient

        prediction = x * w
        loss = (prediction - target_value) ** 2
        print(f'更新后 {step} 的 w:', w)
        print(f'更新后 {step} 的 prediction:', prediction)
        print(f'更新后{step} 的 loss:', loss)


if __name__ == "__main__":
    main()
