"""公历细化、统一偏移对照和新出生年代留出。所有实验只导出群体指标。"""

import argparse
import shlex
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from math import cos, pi, sin
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from ..train import save_json, source_digest
from .cohort import load, split
from .models import features, fit
from .run import paired_delta, score

SEEDS = [42, 43, 44, 45, 46]
EPOCHS = 6


def extended_features(records, calendar):
    # 预先固定的公历特征。没有使用任何训练标签、干支编号或阶段性成绩。
    extra = []
    for r in records:
        day = r.day
        phase = 2 * pi * (day.timetuple().tm_yday - 1) / 365.2425
        extra.append(
            [float(day.day == j) for j in range(2, 32)]
            + [op(k * phase) for k in range(5, 13) for op in (sin, cos)]
        )
    return torch.cat((calendar, torch.tensor(extra)), dim=1)


def average_shift(base, augmented, tr):
    # 只保留训练行上的平均 logit 修正。测试时不再按不同三柱给出不同修正。
    return base + (augmented[tr] - base[tr]).mean()


def experiment(rows, protocol):
    parts = [torch.tensor(p) for p in split(rows, protocol)]
    tr, _, te = parts
    _, cal, tokens, y = features(rows)
    fine = extended_features(rows, cal)
    seeds = {}
    losses = {}
    for seed in SEEDS:
        seed_scores = {}
        for name, dates in [("standard", cal), ("fine", fine)]:
            base, _, _ = fit("calendar", dates, y, parts, torch.zeros_like(y), seed, EPOCHS)
            aug, _, _ = fit("learned", tokens, y, parts, base, seed, EPOCHS)
            shifted = average_shift(base, aug, tr)
            for suffix, pred in [("", base), ("_shift", shifted), ("_graph", aug)]:
                key = name + suffix
                item, values = score(pred[te], y[te])
                seed_scores[key] = item
                losses.setdefault(key, []).append(values)
        seeds[str(seed)] = seed_scores
        print(protocol, seed, {k: round(v["nll"], 6) for k, v in seed_scores.items()}, flush=True)
    scores = {
        k: {m: float(np.mean([s[k][m] for s in seeds.values()])) for m in ("accuracy", "nll")}
        for k in losses
    }
    contrasts = {}
    for a, b in [
        ("standard_graph", "standard"),
        ("fine_graph", "fine"),
        ("fine_graph", "fine_shift"),
        ("fine", "standard"),
        ("standard_graph", "standard_shift"),
    ]:
        d = np.asarray(losses[a], dtype=float) - np.asarray(losses[b], dtype=float)
        test = paired_delta(d.mean(0), tokens[te].numpy())
        test["seed_deltas"] = d.mean(1).tolist()
        test["win_count"] = int((d.mean(1) < 0).sum())
        contrasts[a + "_vs_" + b] = test
    return {
        "splits": [
            {
                "size": len(i),
                "sport": int(y[i].sum()),
                "charts": len(np.unique(tokens[i].numpy(), axis=0)),
            }
            for i in parts
        ],
        "removed_for_overlap": len(y) - sum(map(len, parts)),
        "scores": scores,
        "contrasts": contrasts,
        "per_seed": seeds,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/wikidata"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument(
        "--protocol",
        nargs="+",
        choices=["group", "time", "external", "forward"],
        default=["time", "forward", "group", "external"],
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    start = monotonic()
    time = datetime.now(timezone.utc)
    folder = args.out / f"{time:%Y%m%dT%H%M%S%fZ}_increment"
    folder.mkdir(parents=True, exist_ok=False)
    print(folder, flush=True)
    config = {
        "time": time.isoformat(),
        "source_sha256": source_digest(),
        "seeds": SEEDS,
        "epochs": EPOCHS,
        "device": "cpu",
        "threads": 1,
        "command": shlex.join(["python", "-m", "src.occupation.increment", *sys.argv[1:]]),
        "versions": {p: version(p) for p in ("torch", "numpy", "lunar-python")},
    }
    save_json(folder / "config.json", config)
    cache = {}
    for protocol in args.protocol:
        last_year = 2004 if protocol == "forward" else 1999
        if last_year not in cache:
            cache[last_year], audit = load(args.data, last_year=last_year)
            save_json(folder / f"audit_to_{last_year}.json", audit)
        result = experiment(cache[last_year], protocol)
        save_json(folder / f"{protocol}.json", result)
        print(protocol, result["contrasts"]["fine_graph_vs_fine"], flush=True)
    config.update(complete=True, seconds=round(monotonic() - start, 2))
    save_json(folder / "config.json", config)


if __name__ == "__main__":
    main()
