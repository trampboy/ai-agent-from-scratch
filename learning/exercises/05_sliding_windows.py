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
    chars = sorted(set(text))
    char_to_id = {ch: i for i, ch in enumerate(chars)}
    id_to_char = {i: ch for i, ch in enumerate(chars)}
    token_ids = [char_to_id[ch] for ch in text]
    return token_ids, id_to_char


def main() -> None:
    text = "hello world demo"
    token_ids, id_to_char = encode_text(text)
    context_length = 4
    stride = 2
    batch_size = 2

    print("原文：", repr(text))
    print("token 数：", len(token_ids))
    print("context_length：", context_length, "stride：", stride)

    # TODO 1：用滑动窗口收集所有样本。
    # 起点 start 从 0 开始，每次加 stride；
    # 当 start + context_length < len(token_ids) 时，可以切出一对：
    #   input_chunk  = token_ids[start : start + context_length]
    #   target_chunk = token_ids[start + 1 : start + context_length + 1]
    # 把每一对分别 append 到 input_chunks / target_chunks。
    input_chunks: list[list[int]] = []
    target_chunks: list[list[int]] = []

    if not input_chunks:
        print("请先补全滑动窗口，再继续。")
        print("提示：需要 start + context_length 之后至少还有 1 个 token 作为目标末位。")
        return

    print("窗口数：", len(input_chunks))
    for i, (inp, tgt) in enumerate(zip(input_chunks, target_chunks)):
        inp_text = "".join(id_to_char[t] for t in inp)
        tgt_text = "".join(id_to_char[t] for t in tgt)
        print(f"窗口 {i}: 输入={inp} {inp_text!r} → 目标={tgt} {tgt_text!r}")

    # TODO 2：把 list 转成形状为 (窗口数, context_length) 的 LongTensor。
    # 提示：torch.tensor(input_chunks, dtype=torch.long)
    inputs = None
    targets = None

    if inputs is None or targets is None:
        print("请把窗口列表转成 Tensor。")
        return

    print("全部 inputs.shape：", tuple(inputs.shape))
    print("全部 targets.shape：", tuple(targets.shape))

    # TODO 3：取出前 batch_size 个窗口，作为本练习的一个小批量。
    # 期望形状均为 (batch_size, context_length)。
    batch_inputs = None
    batch_targets = None

    if batch_inputs is None or batch_targets is None:
        print("请取出一个小批量。")
        return

    print("batch_inputs.shape：", tuple(batch_inputs.shape))
    print("batch_targets.shape：", tuple(batch_targets.shape))
    print("一个 batch 的输入：\n", batch_inputs)
    print("一个 batch 的目标：\n", batch_targets)


if __name__ == "__main__":
    main()
