"""P1 练习：把文本变成 token ID，并构造预测下一个 token 的样本。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/04_text_tokens.py

本练习使用字符级编码：一个字符对应一个 token。
目标：编码后能还原原文，并构造长度相同、错开一个位置的输入和目标。

阅读（卡关时按顺序看）：
- 主读：《从零构建大模型》第 1 章概览 + 第 2 章文本编码 / 下一 token 样本
  代码：https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02
- 补充：《动手学深度学习》8.2 文本预处理、8.3 语言模型（错位输入与目标）
  https://zh.d2l.ai/chapter_recurrent-neural-networks/text-preprocessing.html
  https://zh.d2l.ai/chapter_recurrent-neural-networks/language-models-and-dataset.html
- 说明：此处字符级是教学用；真实 LLM 多用 BPE 等子词，后续再换 tokenizer
"""


def main() -> None:
    text = "hello world"
    # 词表就是本练习允许使用的 token 集合，包括空格。
    chars = sorted(set(text))
    print("原文：", repr(text))
    print("词表：", chars)
    print("词表大小：", len(chars))

    char_to_id = {}
    id_to_char = {}
    for i, ch in enumerate(chars):
        char_to_id[ch] = i
        id_to_char[i] = ch

    token_ids = [char_to_id[ch] for ch in text]
    decoded_text = "".join(id_to_char[token_id] for token_id in token_ids)

    # 输入去掉最后一个 token，目标去掉第一个 token，使每位目标为下一个 token。
    input_ids = token_ids[:-1]
    target_ids = token_ids[1:]

    print("编码：", token_ids)
    print("还原：", repr(decoded_text))
    print("输入：", input_ids)
    print("目标：", target_ids)
    print("各位置的输入字符 → 目标字符：")
    for input_id, target_id in zip(input_ids, target_ids):
        print(f"{id_to_char[input_id]!r} → {id_to_char[target_id]!r}")


if __name__ == "__main__":
    main()
