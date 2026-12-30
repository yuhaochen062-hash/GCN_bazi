"""离线重训仅三柱的多职业分类器，不需要人物记录。"""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import torch

from src.dataset import SYMBOLS
from src.occupation.expand import GROUPS
from src.occupation.models import fit
from src.occupation.multi import LABELS, score
from src.train import save_json, source_digest


def read_counts(path):
    seen, rows = set(), []
    with path.open(encoding="utf-8-sig", newline="") as f:
        data = csv.reader(f)
        if next(data) != ["年干", "年支", "月干", "月支", "日干", "日支", *GROUPS, "split"]:
            raise ValueError("需要完整的多职业计数表")
        for row in data:
            ids = tuple(SYMBOLS.index(s) for s in row[:6])
            if (
                len(row) != 7 + len(GROUPS)
                or ids in seen
                or any((t >= 10) != (i % 2) for i, t in enumerate(ids))
            ):
                raise ValueError("三柱重复或格式错误")
            seen.add(ids)
            bucket = int(sha256(bytes(ids)).hexdigest()[:8], 16) % 100
            part = int(bucket >= 70) + int(bucket >= 85)
            if row[-1] != LABELS[part]:
                raise ValueError("仅支持按三柱分组的主实验")
            for label, n in enumerate(row[6:-1]):
                if int(n) < 0:
                    raise ValueError("计数为负")
                rows.extend([(ids, label, part)] * int(n))
    tokens, labels, groups = zip(*sorted(rows))
    parts = [torch.where(torch.tensor(groups) == j)[0] for j in range(3)]
    return torch.tensor(tokens), torch.tensor(labels), parts


def run(path):
    torch.set_num_threads(1)
    x, y, parts = read_counts(path)
    te = parts[-1]
    metrics = {}
    for seed in range(42, 47):
        out, _, _ = fit("learned", x, y, parts, torch.zeros(len(y), len(GROUPS)), seed, 6)
        metrics[str(seed)] = score(out[te], y[te])[0]
        print(seed, metrics[str(seed)]["accuracy"])
    now = datetime.now(timezone.utc)
    folder = Path("runs") / f"{now:%Y%m%dT%H%M%S%fZ}_multi_offline"
    folder.mkdir(parents=True)
    save_json(folder / "metrics.json", metrics)
    save_json(
        folder / "config.json",
        {
            "source_sha256": source_digest(),
            "counts_sha256": sha256(path.read_bytes()).hexdigest(),
            "epochs": 6,
            "seeds": list(range(42, 47)),
            "labels": list(GROUPS),
            "splits": list(map(len, parts)),
            "device": "cpu",
        },
    )
    print(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("counts", type=Path)
    run(parser.parse_args().counts)
