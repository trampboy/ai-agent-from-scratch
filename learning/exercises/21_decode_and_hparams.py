"""P2.3 练习：温度采样，以及一次只改一个超参数。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/21_decode_and_hparams.py

目标：在贪心之外，实现温度缩放；可选再做 top-k。
然后固定其他设置，只改学习率或 context_length，比较短跑结果。
先完成 19、20。学习率调度和教材附录 D 放到本练习验收之后。

阅读（卡关时按顺序看）：
- 主读：本机《从零构建大模型》中文版 epub → **5.3** 控制随机性的解码策略
  - **5.3.1** 温度缩放
  - **5.3.2** Top-k 采样
  - **5.3.3** 修改文本生成函数
  配套代码：https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05
- 补充：《动手学深度学习》4.4
  https://zh.d2l.ai/chapter_multilayer-perceptrons/underfit-overfit.html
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
from tiny_gpt import GPTModel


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
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for inputs, targets in loader:
            total += float(calc_loss_batch(model, inputs, targets))
            count += 1
    return total / max(count, 1)


def train_steps(
    model: GPTModel,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    num_steps: int,
) -> float:
    model.train()
    iterator = iter(train_loader)
    last_loss = 0.0
    for _ in range(num_steps):
        try:
            inputs, targets = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            inputs, targets = next(iterator)
        optimizer.zero_grad()
        loss = calc_loss_batch(model, inputs, targets)
        loss.backward()
        optimizer.step()
        last_loss = float(loss)
    return last_loss


def generate_with_temperature(
    model: GPTModel,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> torch.Tensor:
    # TODO 1：按温度缩放最后一个位置的 logits，再 softmax + multinomial 采样。
    # temperature 必须 > 0；越小分布越尖，越大越随机。
    # TODO 2（可选）：若给出 top_k，只在分数最高的 k 个 token 里采样。
    raise NotImplementedError("请实现 generate_with_temperature")


def run_short_train(lr: float, context_length: int, seed: int = 0) -> dict:
    # TODO 3：用给定 lr 和 context_length 训练 20 步，返回
    # {"lr", "context_length", "train_loss", "val_loss"}。
    # 一次只改一个量；对照实验时另一个量保持与基线相同。
    raise NotImplementedError("请实现 run_short_train")


def main() -> None:
    torch.manual_seed(0)
    text = load_pretrain_text()
    tokenizer = CharTokenizer(text=text)
    cfg = {
        "vocab_size": tokenizer.vocab_size,
        "context_length": 32,
        "emb_dim": 64,
        "n_heads": 4,
        "n_layers": 2,
        "drop_rate": 0.0,
    }
    model = GPTModel(cfg)
    prompt_ids = torch.tensor([tokenizer.encode("The tiny GPT")], dtype=torch.long)

    try:
        sampled = generate_with_temperature(
            model,
            prompt_ids,
            max_new_tokens=16,
            context_size=cfg["context_length"],
            temperature=1.0,
        )
        baseline = run_short_train(lr=3e-4, context_length=32)
        changed = run_short_train(lr=1e-3, context_length=32)
    except (NotImplementedError, AttributeError) as exc:
        print("待实现：", exc)
        return

    print("温度采样：", tokenizer.decode(sampled[0].tolist()))
    print("基线：", baseline)
    print("只改学习率：", changed)
    assert sampled.shape[1] == prompt_ids.shape[1] + 16

    # TODO 4：把两次短跑的配置和 loss 记到 learning/experiments/p2_pretrain.md，
    # 并解释你观察到的差异。不要同时改学习率和上下文长度。
    print("TODO 4：请记录对照实验并解释结果。")


if __name__ == "__main__":
    main()
