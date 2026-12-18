"""P1.2→P1 衔接：把 token ID 变成可学习向量（embedding）。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/09_token_embedding.py

对应《从零构建大模型》第 2 章 embedding：查表，不是矩阵乘输入 ID。
再叠加位置 embedding，得到送入 Transformer 的输入。

阅读（卡关时按顺序看）：
- 主读：本机《从零构建大模型》中文版 epub
  - 2.1 了解词嵌入
  - 2.7 创建分词嵌入
  - 2.8 编码词位置
  配套代码：https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02
  可选 bonus：ch02/03_bonus_embedding-vs-matmul
- 补充：《动手学深度学习》10.6 位置编码部分
  https://zh.d2l.ai/chapter_attention-mechanisms/self-attention-and-positional-encoding.html
- API：nn.Embedding https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html
"""

import torch
from torch import nn


def main() -> None:
    torch.manual_seed(0)

    # 一批 2 条样本，每条长度 4；词表大小 10，向量维度 8。
    batch_token_ids = torch.tensor(
        [
            [1, 3, 5, 7],
            [2, 2, 4, 9],
        ],
        dtype=torch.long,
    )
    vocab_size = 10
    context_length = 4
    emb_dim = 8

    print("token_ids.shape：", tuple(batch_token_ids.shape))

    # Embedding：按 token ID 查表，不是把 ID 当数值做矩阵乘
    # weight 形状 (vocab_size, emb_dim) = (10, 8)；查表后 (batch, seq, emb_dim) = (2, 4, 8)
    token_embedding = nn.Embedding(vocab_size, emb_dim)
    print("token_embedding.weight.shape：", tuple(token_embedding.weight.shape))
    print("token_embedding.weight：\n", token_embedding.weight)

    token_emb = token_embedding(batch_token_ids)
    print("token_emb：", token_emb)
    print("token_emb.shape：", tuple(token_emb.shape))

    # 位置 embedding：每个绝对位置 0..L-1 也有可学习向量，与 token_emb 同维后相加
    # positions (4,) → pos_emb (4, 8)；广播后 token_emb + pos_emb → (2, 4, 8)
    pos_embedding = nn.Embedding(context_length, emb_dim)
    print("pos_embedding.weight.shape：", tuple(pos_embedding.weight.shape))
    print("pos_embedding.weight：\n", pos_embedding.weight)

    positions = torch.arange(context_length)
    print("positions：", positions)

    pos_emb = pos_embedding(positions)
    print("pos_emb：", pos_emb)

    # 同一位置：词义向量 + 位置向量 = Transformer 输入
    x = token_emb + pos_emb
    print("x：", x)
    print("x.shape：", tuple(x.shape))
    print("x[0, 0, :4]：", x[0, 0, :4].detach())

    # Embedding 查找 ≈ one-hot × Linear(vocab→emb) 的权重行；
    # 词表大时 one-hot 稀疏又大，查表只取一行，更省内存和算力。
    print(
        "理解：one-hot * Linear(vocab→emb) 等价于 Embedding 按 ID 查表；"
        "训练时用 Embedding 避免构造巨大 one-hot。"
    )


if __name__ == "__main__":
    main()
