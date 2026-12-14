"""P1.1 练习：用滑动窗口切出固定长度样本，再组成小批量。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/05_sliding_windows.py

承接 04_text_tokens.py：每个样本的输入与目标仍错开一个位置，
但长度固定为 context_length，便于后续按批次送入模型。

阅读（卡关时按顺序看）：
- 主读：本机《从零构建大模型》中文版 epub → **2.6 使用滑动窗口进行数据采样**
  （context_length / stride、输入与目标错位、组成 batch）
  配套代码：https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02
  精简版：ch02/01_main-chapter-code/dataloader.ipynb
- 补充：《动手学深度学习》8.2、8.3
  https://zh.d2l.ai/chapter_recurrent-neural-networks/text-preprocessing.html
  https://zh.d2l.ai/chapter_recurrent-neural-networks/language-models-and-dataset.html
- API：torch.tensor 形状 https://docs.pytorch.org/docs/stable/tensors.html
"""

import torch


def encode_text(text: str) -> tuple[list[int], dict[int, str]]:
    # set(text) 去重；sorted 固定词表顺序，保证同一文本多次编码结果一致。
    chars = sorted(set(text))
    # 字符 ↔ ID 双向映射，后面打印时用 id_to_char 还原成可读字符。
    char_to_id = {ch: i for i, ch in enumerate(chars)}
    id_to_char = {i: ch for i, ch in enumerate(chars)}
    token_ids = [char_to_id[ch] for ch in text]
    return token_ids, id_to_char


def main() -> None:
    text = "hello world demo"
    token_ids, id_to_char = encode_text(text)
    context_length = 4  # 每个窗口固定看这么多个 token
    stride = 2          # 窗口起点每次前进多少；越小窗口重叠越多
    batch_size = 2      # 一次送进模型的样本数

    print("原文：", repr(text))
    print("token 数：", len(token_ids))
    print("context_length：", context_length, "stride：", stride)

    # 收集所有窗口：外层 list 的每一项是一个样本，内层是该样本的 token id。
    # 类型注解 list[list[int]] 只是提示结构，运行时不会强制检查。
    input_chunks: list[list[int]] = []
    target_chunks: list[list[int]] = []

    # 滑动窗口：start 为窗口起点；条件保证 target 末位仍在序列内。
    # 切片 a[i:j] 含左不含右，得到长度 j-i 的新 list。
    start = 0
    while start + context_length < len(token_ids):
        # append 原地追加，返回值是 None，不要写成 x = x.append(...)
        input_chunks.append(token_ids[start : start + context_length])
        # 目标相对输入整体右移 1：每位要预测的是「下一个」token
        target_chunks.append(token_ids[start + 1 : start + context_length + 1])
        start = start + stride

    print("窗口数：", len(input_chunks))
    for i, (inp, tgt) in enumerate(zip(input_chunks, target_chunks)):
        # zip 按位置配对；enumerate 顺便给出窗口编号 i
        inp_text = "".join(id_to_char[t] for t in inp)
        tgt_text = "".join(id_to_char[t] for t in tgt)
        print(f"窗口 {i}: 输入={inp} {inp_text!r} → 目标={tgt} {tgt_text!r}")

    # list[list[int]] → 二维 LongTensor，形状 (窗口数, context_length)。
    # dtype=torch.long 即 int64，Embedding / 分类标签常用这个整数类型。
    inputs = torch.tensor(input_chunks, dtype=torch.long)
    targets = torch.tensor(target_chunks, dtype=torch.long)

    # .shape 是 torch.Size；tuple(...) 转成普通元组，打印更干净，如 (6, 4)
    print("全部 inputs.shape：", tuple(inputs.shape))
    print("全部 targets.shape：", tuple(targets.shape))

    # 张量切片：取第 0 维的前 batch_size 行，形状变为 (batch_size, context_length)
    batch_inputs = inputs[:batch_size]
    batch_targets = targets[:batch_size]

    print("batch_inputs.shape：", tuple(batch_inputs.shape))
    print("batch_targets.shape：", tuple(batch_targets.shape))
    print("一个 batch 的输入：\n", batch_inputs)
    print("一个 batch 的目标：\n", batch_targets)


if __name__ == "__main__":
    main()
