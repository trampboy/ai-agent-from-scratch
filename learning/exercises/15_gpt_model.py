"""P1.4 练习：组装微型 GPT，做一次前向计算和贪心生成。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/15_gpt_model.py

目标：token/位置 embedding → 若干 Transformer 块 → 最终 LayerNorm → 输出头得到 logits。
再用 argmax 把下一个 token 接回输入，观察随机权重模型会生成什么。
本练习使用很小的配置，只为在本机跑通结构，不追求生成质量。

阅读（卡关时按顺序看）：
- 主读：本机《从零构建大模型》中文版 epub
  - **4.1** 编码 LLM 架构
  - **4.6** 编码 GPT 模型
  - **4.7** 生成文本
  配套代码：https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04
- 先完成 12–14；下面给出注意力实现，其余层请填入你在前几份练习中的代码
- 输出是 logits，形状 (batch, seq, vocab_size)；不要在模型内部做 softmax
"""

import math

import torch
from torch import nn


GPT_CONFIG = {
    "vocab_size": 32,
    "context_length": 8,
    "emb_dim": 16,
    "n_heads": 4,
    "n_layers": 2,
}


class MultiHeadCausalAttention(nn.Module):
    """来自 11_multihead_attention.py 的已完成实现，本练习直接复用。"""

    def __init__(self, emb_dim: int, context_length: int, num_heads: int) -> None:
        super().__init__()
        assert emb_dim % num_heads == 0
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads
        self.W_query = nn.Linear(emb_dim, emb_dim, bias=False)
        self.W_key = nn.Linear(emb_dim, emb_dim, bias=False)
        self.W_value = nn.Linear(emb_dim, emb_dim, bias=False)
        self.out_proj = nn.Linear(emb_dim, emb_dim)
        mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq, _ = x.shape
        Q = self.W_query(x).view(b, seq, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_key(x).view(b, seq, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_value(x).view(b, seq, self.num_heads, self.head_dim).transpose(1, 2)
        attn_scores = Q @ K.transpose(-2, -1) / math.sqrt(self.head_dim)
        attn_scores = attn_scores.masked_fill(self.mask[:seq, :seq], float("-inf"))
        attn_weights = torch.softmax(attn_scores, dim=-1)
        context = attn_weights @ V
        context = context.transpose(1, 2).contiguous().view(b, seq, self.emb_dim)
        return self.out_proj(context)


class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        # scale 初值为 1、shift 初值为 0：刚开始几乎不改变归一化结果
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        # unbiased=False：总体方差，分母是 n，与 nn.LayerNorm 一致
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        # 减均值后以 0 为中心，再除以标准差；eps 防止方差为 0 时除零
        norm = (x - mean) / torch.sqrt(var + self.eps)
        # 每个特征维度各自缩放、平移；初值下这一步几乎是恒等变换
        return self.scale * norm + self.shift


class GELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 教材中的 tanh 近似；对每个元素独立计算，形状保持不变
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


class FeedForward(nn.Module):
    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        # 先扩到 4*emb_dim 再压回 emb_dim，才能和输入做残差相加
        self.layer = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class TransformerBlock(nn.Module):
    def __init__(self, emb_dim: int, context_length: int, num_heads: int) -> None:
        super().__init__()
        # Pre-LN 块：注意力、前馈、两份独立 LayerNorm
        self.att = MultiHeadCausalAttention(emb_dim=emb_dim, context_length=context_length, num_heads=num_heads)
        self.ff = FeedForward(emb_dim=emb_dim)
        self.norm1 = LayerNorm(emb_dim=emb_dim)
        self.norm2 = LayerNorm(emb_dim=emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = x + shortcut

        # 第二次 shortcut 保存的是注意力子层之后的 x，不是块的原始输入
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        return x + shortcut


class GPTModel(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        # token / 位置 embedding 查表后相加，再进入若干 Transformer 块
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        # 每次循环都新建一块，避免多层共用同一组权重
        blocks = [
            TransformerBlock(emb_dim=cfg["emb_dim"], context_length=cfg["context_length"], num_heads=cfg["n_heads"]) for _ in range(cfg["n_layers"])
        ]
        self.trf_blocks = nn.Sequential(*blocks)
        self.final_norm = LayerNorm(emb_dim=cfg["emb_dim"])
        # 输出头把 emb_dim 映到 vocab_size；返回 logits，不要在模型里做 softmax
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: (batch, seq)，dtype 为 long
        # tok_emb: (batch, seq, emb_dim)；pos_emb: (seq, emb_dim)，广播后相加
        batch, seq = token_ids.shape
        positions = torch.arange(seq)
        x = self.tok_emb(token_ids) + self.pos_emb(positions)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        return self.out_head(x)


def generate_greedy(
    model: GPTModel,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
) -> torch.Tensor:
    # idx: (batch, seq)
    # 贪心生成：每一步只根据当前上下文预测下一个 token，再接回序列
    for _ in range(max_new_tokens):
        # 位置 embedding 和因果 mask 最长只有 context_size；超长时只把最后一段送进模型
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        # 最后一个位置已经看过当前整段上下文，它的 logits 用来选下一个 token
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, next_id], dim=1)

    return idx


def count_parameters(model: nn.Module) -> int:
    # parameters() 只含可学习参数；注意力 mask 是 buffer，不计入
    num = 0
    for p in model.parameters():
        num = num + p.numel()
    return num


def main() -> None:
    torch.manual_seed(0)
    token_ids = torch.tensor(
        [
            [1, 4, 7, 2],
            [3, 3, 5, 8],
        ],
        dtype=torch.long,
    )

    try:
        model = GPTModel(GPT_CONFIG)
        model.eval()
        logits = model(token_ids)
        n_params = count_parameters(model)
        generated = generate_greedy(
            model,
            token_ids[:1],
            max_new_tokens=4,
            context_size=GPT_CONFIG["context_length"],
        )
    except (NotImplementedError, AttributeError) as exc:
        print("待实现：", exc)
        return

    print("token_ids shape：", tuple(token_ids.shape))
    print("logits shape：", tuple(logits.shape))
    assert logits.shape == (2, 4, GPT_CONFIG["vocab_size"])
    print("参数量：", n_params)
    print("生成结果：", generated.tolist())
    assert generated.shape[1] == token_ids.shape[1] + 4

    # 输入是整数 token ID，形状 (batch, seq)；只改最后一个 ID，前面位置的 logits 应几乎不变
    x2 = token_ids.clone()
    x2[:, -1] = torch.tensor([0, 1], dtype=torch.long)
    y2 = model(x2)
    ok = torch.allclose(logits[:, :-1], y2[:, :-1], atol=1e-5)
    print("因果遮罩有效：", ok)

    # 参数量手算（当前配置 vocab=32, context=8, emb=16, n_layers=2）：
    # tok_emb: 32 * 16=512
    # pos_emb: 8 * 16=128
    # 一个 Transformer: 768+272+2,128+64=3,232
    #  注意力 Q/K/V: 16*16*3=768
    #  out_proj 默认有 bias: 16*16+16=272
    #  前馈: 16->64->16 (64*16+64) + (16*64+16)=2,128
    #  两个 LayerNorm: 2 * 16 * 2=64
    # Transformer 总计: 3,232*2=6,464
    # final_norm: 16*2=32
    # out_head: 32*16=512
    # 总计: 512+128+3,232*2+32+512=7,648
    print("参数来自于 tok_emb、pos_emb、Transformer、final_norm、out_head")
    print("现在生成的是随机权重下的下一个 token，还没有经过学习更新权重")


if __name__ == "__main__":
    main()
