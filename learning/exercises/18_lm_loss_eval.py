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
from torch import nn

LEARNING_DIR = Path(__file__).resolve().parents[1]
if str(LEARNING_DIR) not in sys.path:
    sys.path.insert(0, str(LEARNING_DIR))

from p2_common import CharTokenizer, load_pretrain_text
from tiny_gpt import GPTModel, generate_greedy


def split_text(text: str, train_ratio: float = 0.9) -> tuple[str, str]:
    # 按字符下标切开，保持原文顺序；先划分再切窗，避免两边共享重叠窗口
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
        # 输入窗口长度 context_length；目标是同一段内容整体右移 1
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
        # DataLoader 会把多条 (inputs, targets) 叠成一个 batch
        return self.inputs[index], self.targets[index]


def calc_loss_batch(
    model: GPTModel,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    # 前向得到 logits，形状 (batch, seq, vocab)；每个位置都在词表上打分
    logits = model(inputs)
    # CrossEntropyLoss 吃 logits + 类别索引；内部会做 log-softmax，不要再手动 softmax
    loss_fn = nn.CrossEntropyLoss()
    # flatten(0, 1) 把 batch 和 seq 捏成 N 个位置：(N, vocab)；targets 变成 (N,)
    # targets[i] 仍是该位置右移后的下一个 token ID
    return loss_fn(logits.flatten(0, 1), targets.flatten())


def calc_loss_loader(
    model: GPTModel,
    loader: DataLoader,
    max_batches: int | None = None,
) -> float:
    loss = 0
    batch_count = 0
    # 先记下进来时的 train/eval；切到 eval 之后再读，拿到的会一直是 False
    was_training = model.training
    model.eval()
    # 评估只前向、不反传，不必保存计算图
    with torch.no_grad():
        for batch_index, (inputs, targets) in enumerate(loader):
            # max_batches 为 None 时算完全部 batch；enumerate 从 0 开始，到上限就停
            if max_batches is not None and batch_index >= max_batches:
                break
            batch_count = batch_count + 1
            # 转成 Python float，避免把带计算图的张量一路加下去
            loss = float(loss + calc_loss_batch(model, inputs, targets))
    if was_training:
        model.train()
    else:
        model.eval()
    # 对实际算过的 batch loss 取平均
    return loss / batch_count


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
    # .item() 把 0 维标量张量转成 Python 数字，方便打印
    print("一个 batch loss：", float(batch_loss.item()))
    print("训练 loss：", train_loss)
    print("验证 loss：", val_loss)
    print("随机权重生成：", tokenizer.decode(generated[0].tolist()))
    assert batch_loss.ndim == 0
    assert train_loss > 0 and val_loss > 0
    # 随机初始化时，loss 通常接近 log(vocab_size)
    print("log(vocab_size)：", float(torch.log(torch.tensor(float(tokenizer.vocab_size)))))

    # eval：评估模式，关闭 dropout 这类训练期随机性
    # no_grad：只向前，不建计算图
    # 训练 loss 看模型在训练材料上猜下一个 token 有多准
    # 验证 loss 看模型在没参与训练的材料上猜得怎样
    print("eval 是评估模式，不会随机丢弃一部分激活")
    print("no_grad 只向前，不建计算图")
    print("训练 loss 是看训练的时候猜的下一个 token 有多准")
    print("验证 loss 是看模型在没参与训练材料的时候猜的有多准")


if __name__ == "__main__":
    main()
