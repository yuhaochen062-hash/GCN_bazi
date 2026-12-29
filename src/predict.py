"""在已有检查点上进行一次遮挡，无需重新训练。"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

from .calendar.pillars import calculate_bazi
from .calendar.solar_terms import local_time
from .dataset import MASK, POSITIONS, SYMBOLS, classes, encode_bazi, mask_batch
from .models.gcn import MaskedModel


@torch.no_grad()
def example(model, row, position, time):
    x, y = mask_batch(row[None, :], torch.tensor([position]))
    symbols = SYMBOLS[classes(position)]
    probs = model(x)[0, : len(symbols)].softmax(0)
    top = [(symbols[j], probs[j].item()) for j in probs.topk(3).indices.tolist()]
    return {
        "input": "".join(SYMBOLS[i] if i != MASK else "?" for i in x[0].tolist()),
        "position": POSITIONS[position],
        "time": time,
        "truth": symbols[y.item()],
        "predicted": top[0][0],
        "top3": top,
    }


def main():
    parser = argparse.ArgumentParser(description="用训练好的干支图遮挡一个字")
    parser.add_argument("run", type=Path)
    parser.add_argument("time", type=datetime.fromisoformat, help="公历时间，例如 2004-03-01T12:00")
    parser.add_argument("--mask", choices=POSITIONS, default="时干")
    args = parser.parse_args()
    torch.set_num_threads(1)
    meta = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    pos = POSITIONS.index(args.mask)
    if pos not in meta["positions"]:
        parser.error("此检查点没有训练该位置")
    dt = local_time(args.time)
    if dt.hour == 23:
        print(
            "提示：训练只使用偶数整点。23 点按次日日干起子时，八个字中没有晚子时标记。",
            file=sys.stderr,
        )
    model = MaskedModel("gcn", meta["training"]["dim"])
    model.load_state_dict(torch.load(args.run / "gcn.pt", map_location="cpu", weights_only=True))
    row = torch.tensor(encode_bazi(calculate_bazi(dt)))
    res = example(model.eval(), row, pos, dt.isoformat())
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
