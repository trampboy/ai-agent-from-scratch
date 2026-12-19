"""P2.3 练习：保存和恢复 checkpoint，并继续训练。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/20_checkpoint.py

目标：checkpoint 至少包含模型参数、优化器状态和已训练步数。
恢复后 loss 与生成应能对上，再继续训练时步数要接着往前走。
只保存模型权重不够，因为 Adam 的动量等状态也会影响后续更新。

阅读（卡关时按顺序看）：
- 先完成 19_pretrain_loop.py
- 主读：本机《从零构建大模型》中文版 epub → **5.4** 使用 PyTorch 加载和保存模型权重
  **5.5** 从 OpenAI 加载预训练权重：本阶段只了解，不作为作业
  配套代码：https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05
- 补充：《动手学深度学习》5.5 读写文件
  https://zh.d2l.ai/chapter_deep-learning-computation/read-write.html
- API：torch.save / load_state_dict / optimizer.state_dict
  https://docs.pytorch.org/docs/stable/generated/torch.save.html
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

LEARNING_DIR = Path(__file__).resolve().parents[1]
if str(LEARNING_DIR) not in sys.path:
    sys.path.insert(0, str(LEARNING_DIR))

from p2_common import CHECKPOINT_DIR, CharTokenizer, load_pretrain_text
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


def calc_loss_batch(model: GPTModel, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = model(inputs)
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())


def train_steps(
    model: GPTModel,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    num_steps: int,
) -> None:
    model.train()
    iterator = iter(train_loader)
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


def save_checkpoint(
    path: Path,
    model: GPTModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: dict,
    vocab_chars: list[str],
) -> None:
    # TODO 1：保存字典，至少包含：
    # model.state_dict()、optimizer.state_dict()、step、cfg、vocab_chars。
    # 目录不存在时先创建。
    raise NotImplementedError("请实现 save_checkpoint")


def load_checkpoint(
    path: Path,
    model: GPTModel,
    optimizer: torch.optim.Optimizer,
) -> dict:
    # TODO 2：torch.load 后恢复 model 与 optimizer，返回完整 checkpoint 字典。
    raise NotImplementedError("请实现 load_checkpoint")


def main() -> None:
    torch.manual_seed(0)
    text = load_pretrain_text()
    tokenizer = CharTokenizer(text=text)
    context_length = 32
    train_text, _ = split_text(text)
    train_x, train_y = make_windows(tokenizer.encode(train_text), context_length, 16)
    train_loader = DataLoader(TokenWindowDataset(train_x, train_y), batch_size=8, shuffle=True)

    cfg = {
        "vocab_size": tokenizer.vocab_size,
        "context_length": context_length,
        "emb_dim": 64,
        "n_heads": 4,
        "n_layers": 2,
        "drop_rate": 0.0,
    }
    model = GPTModel(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    prompt_ids = torch.tensor([tokenizer.encode("The tiny GPT")], dtype=torch.long)
    ckpt_path = CHECKPOINT_DIR / "p2_tiny_gpt.pt"

    try:
        train_steps(model, train_loader, optimizer, num_steps=20)
        model.eval()
        before_save = generate_greedy(model, prompt_ids, 16, context_length)
        save_checkpoint(ckpt_path, model, optimizer, step=20, cfg=cfg, vocab_chars=tokenizer.chars)

        restored = GPTModel(cfg)
        restored_optim = torch.optim.AdamW(restored.parameters(), lr=3e-4)
        payload = load_checkpoint(ckpt_path, restored, restored_optim)
        restored.eval()
        after_load = generate_greedy(restored, prompt_ids, 16, context_length)
        train_steps(restored, train_loader, restored_optim, num_steps=5)
    except (NotImplementedError, AttributeError) as exc:
        print("待实现：", exc)
        return

    print("checkpoint：", ckpt_path)
    print("保存时 step：", payload["step"])
    print("恢复后生成是否一致：", torch.equal(before_save, after_load))
    assert payload["step"] == 20
    assert payload["vocab_chars"] == tokenizer.chars
    assert torch.equal(before_save, after_load)
    assert restored_optim.state_dict()["state"], "优化器状态应已加载"
    print("继续训练 5 步后，请把 checkpoint 里的 step 更新为 25 并重新保存。")

    # TODO 3：把 step 改成 25 再保存一次；再加载并打印 step。
    # TODO 4：解释为什么必须保存优化器状态，以及词表映射为什么要一起记下。
    print("TODO 3/4：请更新 step，并解释 checkpoint 里为什么要有优化器和词表。")


if __name__ == "__main__":
    main()
