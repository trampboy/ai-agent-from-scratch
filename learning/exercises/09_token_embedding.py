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

    # TODO 1：创建 token embedding：nn.Embedding(vocab_size, emb_dim)
    # 并对 batch_token_ids 做前向，得到 token_emb。
    # 期望形状：(batch, context_length, emb_dim) = (2, 4, 8)
    token_embedding = nn.Embedding(vocab_size, emb_dim)
    print("token_embedding.weight.shape：", tuple(token_embedding.weight.shape))  # (10, 8)
    print("token_embedding.weight：\n", token_embedding.weight)  # 真正的查表内容

    token_emb = token_embedding(batch_token_ids)
    print("token_emb: ", token_emb)

    if token_emb is None:
        print("请完成 token embedding 查表。")
        return

    print("token_emb.shape：", tuple(token_emb.shape))

    # TODO 2：创建位置 embedding：nn.Embedding(context_length, emb_dim)
    # 位置索引为 0..context_length-1，形状最终也要能与 token_emb 相加。
    # 提示：
    #   positions = torch.arange(context_length)
    #   pos_emb = pos_embedding(positions)  # (4, 8)
    #   利用广播：token_emb + pos_emb → (2, 4, 8)
    pos_embedding = nn.Embedding(context_length, emb_dim)
    print("pos_embedding.weight.shape: ", pos_embedding.weight.shape)
    print("pos_embedding.weight: \n", pos_embedding.weight)
    
    positions = torch.arange(context_length)
    print("positions: ", positions)
    
    pos_emb = pos_embedding(positions)
    print("pos_emb: ", pos_emb)

    x = token_emb + pos_emb
    print("x: ", x)

    if x is None:
        print("请完成位置 embedding，并与 token_emb 相加得到 x。")
        return

    print("x.shape：", tuple(x.shape))
    print("x[0, 0, :4]：", x[0, 0, :4].detach())

    # TODO 3：解释题（打印你的理解即可）：
    # Embedding 查找与 Linear(vocab_size → emb_dim) 在 one-hot 输入时有何关系？
    # 为什么训练语言模型时通常用 Embedding 而不是每次构造 one-hot？
    print("TODO 3：请用几句话写下你的理解。")
    print("等价性: one-hot*Linear(vocab->emb) 的权重，等价于 Embedding 按 ID 查表")
    print("为何用 Embedding: 词表大时，one-hot 有希又大，查表只取一行，省内存和算力")


if __name__ == "__main__":
    main()
