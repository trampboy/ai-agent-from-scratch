"""P2.1 练习：确定字符级分词、词表和特殊 token。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/16_char_tokenizer.py

目标：为后续预训练固定一套 token ↔ ID 映射。
词表必须覆盖训练文本，以及后续问答 / 工具协议需要的字符。
未见字符编码为 <|unk|>；文档边界预留 <|endoftext|>。
P3–P4 沿用同一套映射，不要中途重建词表后直接加载旧权重。

阅读（卡关时按顺序看）：
- 先复习 04_text_tokens.py 的字符级编码
- 主读：本机《从零构建大模型》中文版 epub
  - **2.2** 对文本进行分词、**2.3** 将分词转换为分词 ID
  - 特殊 token 可对照 **2.4**（本练习只用 <|unk|> 与 <|endoftext|>）
  配套代码：https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02
- 训练文本：learning/data/p2_pretrain.txt（本仓库自写教学语料）
"""

from __future__ import annotations

import sys
from pathlib import Path

LEARNING_DIR = Path(__file__).resolve().parents[1]
if str(LEARNING_DIR) not in sys.path:
    sys.path.insert(0, str(LEARNING_DIR))

from p2_common import EOT_TOKEN, REQUIRED_CHARS, SPECIAL_TOKENS, UNK_TOKEN, load_pretrain_text


class CharTokenizer:
    def __init__(self, text: str) -> None:
        # TODO 1：建立词表。
        # 顺序建议：先放 SPECIAL_TOKENS，再放 sorted(set(text) | set(REQUIRED_CHARS))。
        # 用 enumerate 得到 char_to_id / id_to_char。
        # 记下 unk_id、eot_id。
        raise NotImplementedError("请实现 CharTokenizer.__init__")

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError("请实现 CharTokenizer.vocab_size")

    def encode(self, text: str) -> list[int]:
        # TODO 2：逐字符查表；词表中没有的字符写成 unk_id。
        raise NotImplementedError("请实现 CharTokenizer.encode")

    def decode(self, token_ids: list[int]) -> str:
        # TODO 3：把 ID 还原成字符串。特殊 token 可原样拼回，便于检查。
        raise NotImplementedError("请实现 CharTokenizer.decode")


def main() -> None:
    text = load_pretrain_text()
    try:
        tokenizer = CharTokenizer(text)
        encoded = tokenizer.encode(text)
        restored = tokenizer.decode(encoded)
        unk_ids = tokenizer.encode("🙂")
        protocol = '{"name": "calc", "args": {"expr": "12+7"}}\nuser assistant tool'
        protocol_ids = tokenizer.encode(protocol)
        protocol_back = tokenizer.decode(protocol_ids)
    except (NotImplementedError, AttributeError) as exc:
        print("待实现：", exc)
        return

    print("语料字符数：", len(text))
    print("词表大小：", tokenizer.vocab_size)
    print("前几个 token：", tokenizer.chars[:8])
    print("特殊 token ID：", UNK_TOKEN, tokenizer.unk_id, EOT_TOKEN, tokenizer.eot_id)
    print("编码后 token 数：", len(encoded))
    assert restored == text
    print("原文可还原：", True)

    assert unk_ids == [tokenizer.unk_id]
    print("未见字符会变成 unk：", True)

    missing = [ch for ch in REQUIRED_CHARS if ch not in tokenizer.char_to_id]
    print("必备字符缺失：", missing)
    assert missing == []
    assert tokenizer.unk_id not in protocol_ids
    assert protocol_back == protocol
    print("工具协议示例可编码：", True)

    # TODO 4：用几句话写下：为什么 P3–P4 必须沿用这套 token ID，而不能重建词表后直接加载旧权重。
    print("TODO 4：请解释词表映射为什么要冻结。")


if __name__ == "__main__":
    main()
