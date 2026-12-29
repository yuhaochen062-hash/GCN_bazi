"""历法网格生成。模型只接收遮挡后的八个编号。"""

from datetime import datetime, timedelta
from itertools import combinations

import torch

from .calendar.pillars import Dizhi, Tiangan, calculate_bazi

SYMBOLS = Tiangan + Dizhi
MASK = len(SYMBOLS)
POSITIONS = ["年干", "年支", "月干", "月支", "日干", "日支", "时干", "时支"]
SPLITS = {"train": (2000, 2002), "val": (2003, 2003), "test": (2004, 2004)}


def encode_bazi(bazi):
    result = []
    for key in ("year", "month", "day", "hour"):
        g, z = bazi[key]
        result.extend((g, 10 + z))
    return result


def generate(first: int, last: int) -> torch.Tensor:
    dt, stop = datetime(first, 1, 1), datetime(last + 1, 1, 1)
    data = []
    while dt < stop:
        data.append(encode_bazi(calculate_bazi(dt)))
        dt += timedelta(hours=2)
    return torch.tensor(data, dtype=torch.long)


def overlaps(splits):
    unique = {name: set(map(tuple, x.tolist())) for name, x in splits.items()}
    return {f"{a}/{b}": len(unique[a] & unique[b]) for a, b in combinations(unique, 2)}


def mask_batch(rows, positions):
    """标签为局部类别编号。保留原输入，掩码 ID 永远是 22。"""
    col = positions[:, None]
    labels = rows.gather(1, col).squeeze(1) - 10 * (positions % 2)
    return rows.scatter(1, col, MASK), labels


def classes(position):
    return slice(10, 22) if position % 2 else slice(0, 10)
