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
        # 特殊 token 是整词，放在词表最前；其余字符取语料与必备字符的并集后排序
        self.chars = list(SPECIAL_TOKENS) + sorted(set(text) | set(REQUIRED_CHARS))
        self.char_to_id = {}
        self.id_to_char = {}
        for i, ch in enumerate(self.chars):
            self.char_to_id[ch] = i
            self.id_to_char[i] = ch
        self.unk_id = self.char_to_id[UNK_TOKEN]
        self.eot_id = self.char_to_id[EOT_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.char_to_id)

    def encode(self, text: str) -> list[int]:
        # 先用 in 判断字符是否在词表中；[] 在键不存在时会直接 KeyError
        token_ids = []
        for ch in text:
            if ch in self.char_to_id:
                token_ids.append(self.char_to_id[ch])
            else:
                token_ids.append(self.unk_id)
        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        # 特殊 token 原样拼回，便于检查
        text = ""
        for token_id in token_ids:
            if token_id in self.id_to_char:
                text = text + self.id_to_char[token_id]
            else:
                text = text + str(token_id)
        return text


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

    # embedding 的每一行、输出头的每一列都按这套 ID 对齐；重建词表会让旧权重对错字符
    print("因为词和 ID 是一一对应的关系，如果换了词表，旧权重就没用了")


if __name__ == "__main__":
    main()
