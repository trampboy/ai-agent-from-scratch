"""P2.2 练习：随机权重上的最小预训练循环。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/19_pretrain_loop.py

目标：先跑几十步，确认训练 loss 能下降，并比较固定提示词的训练前后输出。
本练习只求跑通，不追求生成质量。验证 loss 用来观察是否只记住了训练文本。

阅读（卡关时按顺序看）：
- 先完成 16–18；复习 03、08 的训练步：zero_grad → forward → loss → backward → step
- 主读：本机《从零构建大模型》中文版 epub → **5.2** 训练大语言模型
  配套代码：https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05
- 补充：《动手学深度学习》4.4；优化器可先用 Adam
  https://zh.d2l.ai/chapter_multilayer-perceptrons/underfit-overfit.html
  https://zh.d2l.ai/chapter_optimization/adam.html
- API：AdamW
  https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

LEARNING_DIR = Path(__file__).resolve().parents[1]
if str(LEARNING_DIR) not in sys.path:
    sys.path.insert(0, str(LEARNING_DIR))

from p2_common import CharTokenizer, load_pretrain_text
from tiny_gpt import GPTModel, count_parameters, generate_greedy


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


def calc_loss_batch(model: GPTModel, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = model(inputs)
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())


def calc_loss_loader(model: GPTModel, loader: DataLoader) -> float:
    was_training = model.training
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for inputs, targets in loader:
            total += float(calc_loss_batch(model, inputs, targets))
            count += 1
    if was_training:
        model.train()
    else:
        model.eval()
    return total / max(count, 1)


def train_steps(
    model: GPTModel,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    num_steps: int,
) -> list[float]:
    # TODO 1：循环取 batch，执行标准训练步，返回每步的训练 loss（Python float）。
    # DataLoader 若提前结束，可重新 iter(train_loader)。
    # 每步：model.train() → zero_grad → loss → backward → step。
    raise NotImplementedError("请实现 train_steps")


def main() -> None:
    torch.manual_seed(0)
    device = torch.device("cpu")
    text = load_pretrain_text()
    tokenizer = CharTokenizer(text=text)
    context_length = 32
    train_text, val_text = split_text(text)
    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)
    train_x, train_y = make_windows(train_ids, context_length, 16)
    val_x, val_y = make_windows(val_ids, context_length, 16)
    train_loader = DataLoader(TokenWindowDataset(train_x, train_y), batch_size=8, shuffle=True)
    val_loader = DataLoader(TokenWindowDataset(val_x, val_y), batch_size=8, shuffle=False)

    cfg = {
        "vocab_size": tokenizer.vocab_size,
        "context_length": context_length,
        "emb_dim": 64,
        "n_heads": 4,
        "n_layers": 2,
        "drop_rate": 0.0,
    }
    model = GPTModel(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    prompt = "The tiny GPT"
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)

    try:
        model.eval()
        before = generate_greedy(model, prompt_ids, max_new_tokens=24, context_size=context_length)
        start = time.perf_counter()
        step_losses = train_steps(model, train_loader, optimizer, num_steps=40)
        elapsed = time.perf_counter() - start
        train_loss = calc_loss_loader(model, train_loader)
        val_loss = calc_loss_loader(model, val_loader)
        model.eval()
        after = generate_greedy(model, prompt_ids, max_new_tokens=24, context_size=context_length)
    except (NotImplementedError, AttributeError) as exc:
        print("待实现：", exc)
        return

    print("设备：", device)
    print("参数量：", count_parameters(model))
    print("训练 token 数：", len(train_ids), "验证 token 数：", len(val_ids))
    print("训练窗口：", len(train_x), "验证窗口：", len(val_x))
    print("步数：", len(step_losses), "耗时秒：", round(elapsed, 3))
    print("第一步训练 loss：", step_losses[0])
    print("最后一步训练 loss：", step_losses[-1])
    print("结束后训练 loss：", train_loss)
    print("结束后验证 loss：", val_loss)
    print("训练前生成：", tokenizer.decode(before[0].tolist()))
    print("训练后生成：", tokenizer.decode(after[0].tolist()))
    print("配置：", cfg)
    assert len(step_losses) == 40
    assert step_losses[-1] < step_losses[0]

    # TODO 2：把设备、配置、token 数、耗时、训练/验证 loss 记到
    # learning/experiments/p2_pretrain.md
    # TODO 3：比较训练前后同一提示词的输出，并解释验证 loss 为什么不能省。
    print("TODO 2/3：请记录实验，并解释训练前后输出与验证 loss。")


if __name__ == "__main__":
    main()
