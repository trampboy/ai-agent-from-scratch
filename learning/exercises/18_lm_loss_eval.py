"""P2.2 练习：语言模型交叉熵，以及训练/验证损失。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/18_lm_loss_eval.py

目标：把 logits 与右移后的目标做成标量 loss。
评估时使用 model.eval() 和 no_grad；不要在模型内部对 logits 再做 softmax。

阅读（卡关时按顺序看）：
- 先完成 16、17；复习 08 的 CrossEntropyLoss
- 主读：本机《从零构建大模型》中文版 epub
  - **5.1.1** 使用 GPT 来生成文本
  - **5.1.2** 计算文本生成损失
  - **5.1.3** 计算训练集和验证集的损失
  配套代码：https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05
- 补充：《动手学深度学习》4.4
  https://zh.d2l.ai/chapter_multilayer-perceptrons/underfit-overfit.html
- API：CrossEntropyLoss
  https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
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
from tiny_gpt import GPTModel, generate_greedy


def split_text(text: str, train_ratio: float = 0.9) -> tuple[str, str]:
    cut = int(len(text) * train_ratio)
    return text[:cut], text[cut:]


def make_windows(
    token_ids: list[int],
    context_length: int,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs: list[list[int]] = []
    targets: list[list[int]] = []
    start = 0
    while start + context_length < len(token_ids):
        inputs.append(token_ids[start : start + context_length])
        targets.append(token_ids[start + 1 : start + context_length + 1])
        start += stride
    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
    )


class TokenWindowDataset(Dataset):
    def __init__(self, inputs: torch.Tensor, targets: torch.Tensor) -> None:
        self.inputs = inputs
        self.targets = targets

    def __len__(self) -> int:
        return self.inputs.size(0)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[index], self.targets[index]


def calc_loss_batch(
    model: GPTModel,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    # TODO 1：前向得到 logits，形状 (batch, seq, vocab)。
    # CrossEntropyLoss 需要 (N, vocab) 和 (N,)，可用 flatten(0, 1) 与 flatten()。
    # 传入 logits，不要额外 softmax。
    raise NotImplementedError("请实现 calc_loss_batch")


def calc_loss_loader(
    model: GPTModel,
    loader: DataLoader,
    max_batches: int | None = None,
) -> float:
    # TODO 2：在 eval + no_grad 下，对若干 batch 的 loss 取平均。
    # 结束后把模型切回原来的 train/eval 状态。
    raise NotImplementedError("请实现 calc_loss_loader")


def main() -> None:
    torch.manual_seed(0)
    text = load_pretrain_text()
    tokenizer = CharTokenizer(text=text)
    context_length = 32
    train_text, val_text = split_text(text)
    train_x, train_y = make_windows(tokenizer.encode(train_text), context_length, 16)
    val_x, val_y = make_windows(tokenizer.encode(val_text), context_length, 16)
    train_loader = DataLoader(TokenWindowDataset(train_x, train_y), batch_size=4, shuffle=False)
    val_loader = DataLoader(TokenWindowDataset(val_x, val_y), batch_size=4, shuffle=False)

    cfg = {
        "vocab_size": tokenizer.vocab_size,
        "context_length": context_length,
        "emb_dim": 64,
        "n_heads": 4,
        "n_layers": 2,
        "drop_rate": 0.0,
    }
    model = GPTModel(cfg)
    prompt = "The tiny GPT"
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)

    try:
        model.train()
        inputs, targets = next(iter(train_loader))
        batch_loss = calc_loss_batch(model, inputs, targets)
        train_loss = calc_loss_loader(model, train_loader)
        val_loss = calc_loss_loader(model, val_loader)
        generated = generate_greedy(model, prompt_ids, max_new_tokens=20, context_size=context_length)
    except (NotImplementedError, AttributeError) as exc:
        print("待实现：", exc)
        return

    print("词表大小：", tokenizer.vocab_size)
    print("一个 batch loss：", float(batch_loss))
    print("训练 loss：", train_loss)
    print("验证 loss：", val_loss)
    print("随机权重生成：", tokenizer.decode(generated[0].tolist()))
    assert batch_loss.ndim == 0
    assert train_loss > 0 and val_loss > 0
    # 随机初始化时，loss 通常接近 log(vocab_size)
    print("log(vocab_size)：", float(torch.log(torch.tensor(float(tokenizer.vocab_size)))))

    # TODO 3：说明为什么评估要用 eval + no_grad，以及训练 loss 和验证 loss 各看什么。
    print("TODO 3：请解释评估模式与两种 loss。")


if __name__ == "__main__":
    main()
