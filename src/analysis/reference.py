"""模型固定后才允许读取传统规则。"""

import json
from itertools import product
from pathlib import Path

import numpy as np

from ..dataset import SYMBOLS

REFERENCE = Path(__file__).resolve().parents[2] / "reference" / "traditional.json"


def load_reference(path=REFERENCE):
    rules = json.loads(path.read_text(encoding="utf-8"))
    element = {s: e for e, chars in rules["elements"].items() for s in chars}
    if set(element) != set(SYMBOLS):
        raise ValueError("传统规则未覆盖全部干支")
    matrices = {}
    for name, cycle in rules["directed_cycles"].items():
        successor = dict(zip(cycle, cycle[1:] + cycle[0]))
        matrices[name] = np.array(
            [[successor[element[s]] == element[t] for t in SYMBOLS] for s in SYMBOLS], dtype=int
        )
    for name, pairs in rules["symmetric"].items():
        matrix = np.zeros((22, 22), dtype=int)
        for a, b in pairs:
            i, j = SYMBOLS.index(a), SYMBOLS.index(b)
            matrix[i, j] = matrix[j, i] = 1
        matrices[name] = matrix

    # 十神保留日干与对方天干的相对关系，不能无条件扩展到所有位置。
    gods = []
    for i, j in product(range(10), repeat=2):
        if matrices["生"][i, j]:
            rel = "我生"
        elif matrices["克"][i, j]:
            rel = "我克"
        elif matrices["生"][j, i]:
            rel = "生我"
        elif matrices["克"][j, i]:
            rel = "克我"
        else:
            rel = "同我"
        gods.append([SYMBOLS[i], SYMBOLS[j], rules["ten_gods_same_opposite"][rel][(i + j) % 2]])
    return rules, matrices, gods
