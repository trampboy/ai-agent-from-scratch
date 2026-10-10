"""P1 练习：把文本变成 token ID，并构造预测下一个 token 的样本。

在项目根目录运行：
    learning/.venv/bin/python learning/exercises/04_text_tokens.py

本练习使用字符级编码：一个字符对应一个 token。
目标：编码后能还原原文，并构造长度相同、错开一个位置的输入和目标。
"""


def main() -> None:
    text = "hello world"
    # 词表就是本练习允许使用的 token 集合，包括空格。
    chars = sorted(set(text))
    print("原文：", repr(text))
    print("词表：", chars)
    print("词表大小：", len(chars))

    # TODO 1：为 chars 中的字符依次分配从 0 开始的整数 ID。
    # char_to_id 用字符查 ID；id_to_char 用 ID 查字符。
    # 提示：enumerate(chars) 可以同时提供序号和字符。
    char_to_id = {}
    id_to_char = {}

    if not char_to_id or not id_to_char:
        print("请先补全两个映射字典，再继续编码练习。")
        return

    # TODO 2：把 text 中每个字符按原文顺序转换成 ID，存入 token_ids。
    token_ids = []

    # TODO 3：使用 id_to_char 将 token_ids 转回字符串，存入 decoded_text。
    # 提示：可以用 ''.join(...) 将多个字符拼成字符串。
    decoded_text = ""

    # TODO 4：构造输入和目标，让每个输入位置的目标是原文中的下一个 token。
    # 输入去掉最后一个 token，目标去掉第一个 token。
    input_ids = []
    target_ids = []

    print("编码：", token_ids)
    print("还原：", repr(decoded_text))
    print("输入：", input_ids)
    print("目标：", target_ids)
    print("各位置的输入字符 → 目标字符：")
    for input_id, target_id in zip(input_ids, target_ids):
        print(f"{id_to_char[input_id]!r} → {id_to_char[target_id]!r}")


if __name__ == "__main__":
    main()
