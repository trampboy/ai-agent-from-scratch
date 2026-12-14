"""P1.2 练习：弄清 Tensor 形状与矩阵乘法。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/06_tensor_matmul.py

目标：能手算并解释 (batch, in_features) @ (in_features, out_features)
得到 (batch, out_features)；区分 *（逐元素）与 @ / matmul（矩阵乘）。

阅读（卡关时按顺序看）：
- 主读：《动手学深度学习》2.1 数据操作、2.3 线性代数（矩阵乘法、广播）
  https://zh.d2l.ai/chapter_preliminaries/ndarray.html
  https://zh.d2l.ai/chapter_preliminaries/linear-algebra.html
- 查阅：本机《从零构建大模型》中文版 epub **附录 A**（PyTorch / Tensor 形状）
- API：torch.matmul https://docs.pytorch.org/docs/stable/generated/torch.matmul.html
"""

import torch


def main() -> None:
    torch.manual_seed(0)

    # 三个样本，每个样本 2 维特征。
    x = torch.tensor(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ],
        dtype=torch.float64,
    )
    # 线性层权重：把 2 维映射到 3 维。
    w = torch.tensor(
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ],
        dtype=torch.float64,
    )
    bias = torch.tensor([0.01, 0.02, 0.03], dtype=torch.float64)

    print("x.shape：", tuple(x.shape))
    print("w.shape：", tuple(w.shape))
    print("bias.shape：", tuple(bias.shape))

    # TODO 1：打印并确认 x @ w 的形状应为 (3, 3)。
    # 提示：用 @ 或 torch.matmul。
    y = None

    if y is None:
        print("请先完成矩阵乘法 y = x @ w。")
        return

    print("y = x @ w，shape：", tuple(y.shape))
    print("y：\n", y)

    # TODO 2：加上 bias，得到 logits；利用广播，形状仍为 (3, 3)。
    logits = None

    if logits is None:
        print("请完成 logits = y + bias。")
        return

    print("logits.shape：", tuple(logits.shape))
    print("logits：\n", logits)

    # TODO 3：对比逐元素乘法。尝试 x * w 会发生什么？
    # 用 try/except 捕获错误并打印错误类型与简短信息；
    # 再构造一个与 x 同形状的矩阵做 x * x，打印结果形状。
    print("TODO 3：请演示 x * w 失败，以及 x * x 成功。")


if __name__ == "__main__":
    main()
