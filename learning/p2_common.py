"""P2 共用路径、词表约定，以及 16 完成后可复用的参考分词实现。

16 请自己实现分词；17 及之后的练习导入这里的参考实现，避免卡在已完成的步骤上。
"""

from __future__ import annotations

import sys
from pathlib import Path

LEARNING_DIR = Path(__file__).resolve().parent
DATA_PATH = LEARNING_DIR / "data" / "p2_pretrain.txt"
CHECKPOINT_DIR = LEARNING_DIR / "checkpoints"

UNK_TOKEN = "<|unk|>"
EOT_TOKEN = "<|endoftext|>"
SPECIAL_TOKENS = (UNK_TOKEN, EOT_TOKEN)

# 后续问答和工具协议需要能编码的字符。词表会把它们与语料字符取并集。
REQUIRED_CHARS = (
    " \n\t"
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
    "，。？！：；、“”‘’（）【】《》、"
    "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心力理明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她手角期根论运农指几九区强放决西被干做必战先回则任取据处队南给色光门即保治北造百规热领七海口东导器压志世金增争济阶油思术极交受联什认六共权收证改清己美再采转更单风切打白教速花带安场身车例真务具万每目至达走积示议声报斗完类八离华名确才科张信马节话米整空元况今集温传土许步群广石记需段研界拉林律叫且究观越织装影算低持音众书布复容儿须际商非验连断深难近矿千周委素技备半办青省列习响约支般史感劳便团往酸历市克何除消构府称太准精值号率族维划选标写存候毛亲快效斯院查江型眼王按格养易置派层片始却专状育厂京识适属圆包火住调满县局照参红细引听该铁价严龙飞"
)


def ensure_learning_on_path() -> None:
    learning_dir = str(LEARNING_DIR)
    if learning_dir not in sys.path:
        sys.path.insert(0, learning_dir)


def load_pretrain_text(path: Path = DATA_PATH) -> str:
    return path.read_text(encoding="utf-8")


class CharTokenizer:
    """字符级分词参考实现：特殊 token 在前，其余字符按 Unicode 排序。"""

    def __init__(self, chars: list[str] | None = None, text: str | None = None) -> None:
        if chars is None:
            if text is None:
                raise ValueError("需要提供 chars 或 text 来建立词表")
            vocab_chars = sorted(set(text) | set(REQUIRED_CHARS))
            chars = list(SPECIAL_TOKENS) + vocab_chars
        self.chars = list(chars)
        self.char_to_id = {ch: i for i, ch in enumerate(self.chars)}
        self.id_to_char = {i: ch for i, ch in enumerate(self.chars)}
        self.unk_id = self.char_to_id[UNK_TOKEN]
        self.eot_id = self.char_to_id[EOT_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.char_to_id.get(ch, self.unk_id) for ch in text]

    def decode(self, token_ids: list[int]) -> str:
        pieces: list[str] = []
        for token_id in token_ids:
            token = self.id_to_char[int(token_id)]
            if token == UNK_TOKEN:
                pieces.append("<?>")
            elif token == EOT_TOKEN:
                pieces.append(EOT_TOKEN)
            else:
                pieces.append(token)
        return "".join(pieces)
