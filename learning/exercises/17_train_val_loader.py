"""P2.1 练习：先划分训练/验证文本，再切窗口并组成 DataLoader。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/17_train_val_loader.py

目标：按源文档先切出训练文本和验证文本，再分别做滑动窗口。
不要先切完全部窗口再随机划分，否则相邻重叠窗口可能同时进入两边。

阅读（卡关时按顺序看）：
- 先完成 16_char_tokenizer.py、复习 05_sliding_windows.py
- 主读：本机《从零构建大模型》中文版 epub → **5.1.3** 计算训练集和验证集的损失
  数据窗口仍对照 **2.6**
  配套代码：https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05
- 补充：《动手学深度学习》4.4 模型选择、欠拟合和过拟合
  https://zh.d2l.ai/chapter_multilayer-perceptrons/underfit-overfit.html
- API：Dataset / DataLoader
  https://docs.pytorch.org/docs/stable/data.html
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

LEARNING_DIR = Path(__file__).resolve().parents[1]
if str(LEARNING_DIR) not in sys.path:
    sys.path.insert(0, str(LEARNING_DIR))

from p2_common import CharTokenizer, load_pretrain_text


def split_text(text: str, train_ratio: float = 0.9) -> tuple[str, str]:
    # 按字符下标切开，保持原文顺序；int() 把比例乘法的浮点结果变成切片下标
    train_index = int(len(text) * train_ratio)
    return text[:train_index], text[train_index:]


def make_windows(
    token_ids: list[int],
    context_length: int,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # 与 05 相同：输入窗口长度 context_length，目标右移 1
    input_chunks: list[list[int]] = []
    target_chunks: list[list[int]] = []
    start = 0
    while start + context_length < len(token_ids):
        input_chunks.append(token_ids[start: start + context_length])
        target_chunks.append(token_ids[start + 1: start + context_length+1])
        start = start + stride
    inputs = torch.tensor(input_chunks, dtype=torch.long)
    targets = torch.tensor(target_chunks, dtype=torch.long)
    return inputs, targets


class TokenWindowDataset(Dataset):
    def __init__(self, inputs: torch.Tensor, targets: torch.Tensor) -> None:
        self.inputs = inputs
        self.targets = targets

    def __len__(self) -> int:
        # 外层长度就是窗口数
        return len(self.inputs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[index], self.targets[index]


def make_dataloader(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    # Dataset 按编号取单条样本；DataLoader 负责组 batch，以及是否打乱
    dataset = TokenWindowDataset(inputs=inputs, targets=targets)
    return DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle)


def main() -> None:
    text = load_pretrain_text()
    tokenizer = CharTokenizer(text=text)
    context_length = 32
    stride = 16
    batch_size = 4

    try:
        train_text, val_text = split_text(text, train_ratio=0.9)
        train_ids = tokenizer.encode(train_text)
        val_ids = tokenizer.encode(val_text)
        train_x, train_y = make_windows(train_ids, context_length, stride)
        val_x, val_y = make_windows(val_ids, context_length, stride)
        train_loader = make_dataloader(train_x, train_y, batch_size, shuffle=True)
        val_loader = make_dataloader(val_x, val_y, batch_size, shuffle=False)
        batch_inputs, batch_targets = next(iter(train_loader))
    except (NotImplementedError, AttributeError) as exc:
        print("待实现：", exc)
        return

    print("原文长度：", len(text))
    print("训练文本长度：", len(train_text), "验证文本长度：", len(val_text))
    assert train_text + val_text == text
    assert len(val_text) > 0
    print("训练窗口：", tuple(train_x.shape), "验证窗口：", tuple(val_x.shape))
    assert train_x.shape[1] == context_length
    assert torch.equal(train_x[:, 1:], train_y[:, :-1])
    print("一个训练 batch：", tuple(batch_inputs.shape), tuple(batch_targets.shape))
    assert batch_inputs.shape == (batch_size, context_length)

    # 验证集窗口应来自后段文本，而不是训练前缀再切一次。
    val_prefix = tokenizer.decode(val_x[0].tolist())
    print("第一条验证窗口原文：", repr(val_prefix[:40]))
    assert val_prefix in val_text

    print("验证 batch 数：", len(val_loader))

    # 先切窗再划分时，相邻重叠窗口可能分别进入训练集和验证集
    print("如果先切窗再划分，则训练集和验证集就可能存在共享字符，验证集就不再是没见过的文本了")


if __name__ == "__main__":
    main()
