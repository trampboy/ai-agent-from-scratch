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

    # 三个样本，每个样本 2 维特征 → 形状 (batch=3, in_features=2)
    x = torch.tensor(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ],
        dtype=torch.float64,
    )
    # 线性层权重：把 2 维映射到 3 维 → 形状 (in_features=2, out_features=3)
    w = torch.tensor(
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ],
        dtype=torch.float64,
    )
    # 每个输出维一个偏置；形状 (3,)，下面加到 (3, 3) 时会按行广播
    bias = torch.tensor([0.01, 0.02, 0.03], dtype=torch.float64)

    print("x.shape：", tuple(x.shape))  # (3, 2)
    print("w.shape：", tuple(w.shape))  # (2, 3)
    print("bias.shape：", tuple(bias.shape))  # (3,)

    # @ 是矩阵乘：结果 y[i,j] = 左边第 i 行 · 右边第 j 列（对应相乘再相加）
    # 形状规则：(3, 2) @ (2, 3) → (3, 3)，中间维必须相等
    y = x @ w  # [[0.9, 1.2, 1.5], [1.9, 2.6, 3.3], [2.9, 4.0, 5.1]]

    print("y = x @ w，shape：", tuple(y.shape))  # (3, 3)
    print("y：\n", y)

    # 广播：bias (3,) 自动加到 y 的每一行，等价于线性层 x @ w + b
    logits = y + bias  # [[0.91, 1.22, 1.53], ...]

    print("logits.shape：", tuple(logits.shape))
    print("logits：\n", logits)

    # * 是逐元素乘，要求各维相等或有一边为 1；x (3,2) 与 w (2,3) 对不上会报错
    try:
        print(x * w)
    except Exception as err:
        # type(err).__name__ 是异常类名；err 本身是简短说明
        print(type(err).__name__, ":", err)

    # 同形状才能逐元素乘：每位各自平方
    print("x * x：\n", x * x)
    print("x * x 的形状：", tuple((x * x).shape))  # (3, 2)


if __name__ == "__main__":
    main()
