"""按三柱聚合职业频数。只输出六个字和两组计数，不输出人物字段。"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from src.analysis.export import table
from src.dataset import POSITIONS, SYMBOLS
from src.occupation.cohort import load
from src.train import save_json


def export(records, folder):
    totals = defaultdict(Counter)
    for item in records:
        totals[item.tokens][item.sport] += 1
    rows = []
    shared = 0
    for key, counts in sorted(totals.items()):
        bucket = int(sha256(bytes(key)).hexdigest()[:8], 16) % 100
        group = "train" if bucket < 70 else "val" if bucket < 85 else "test"
        rows.append([*(SYMBOLS[i] for i in key), counts[0], counts[1], group])
        shared += int(len(counts) == 2)
    summary = {
        "people": len(records),
        "charts": len(rows),
        "repeated": sum(sum(c.values()) > 1 for c in totals.values()),
        "mixed": shared,
        "people_in_mixed": sum(sum(c.values()) for c in totals.values() if len(c) == 2),
    }
    folder.mkdir(exist_ok=True, parents=True)
    table(
        folder / "chart_counts.csv",
        [*POSITIONS[:6], "演员或歌手", "足球或棒球运动员", "group_split"],
        rows,
    )
    save_json(folder / "counts.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/wikidata"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data, _ = load(args.data)
    print(export(data, args.out))
