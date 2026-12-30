"""只用三柱。可直接用匿名汇总表重训，不需要联网或个人字段。"""

import argparse
import csv
import shlex
import sys
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from src.dataset import SYMBOLS
from src.occupation.cohort import load, split
from src.occupation.increment import EPOCHS, SEEDS
from src.occupation.models import features, fit
from src.occupation.run import paired_delta, score
from src.train import save_json, source_digest


def from_counts(path):
    rows = []
    keys = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        for row in reader:
            ids = tuple(SYMBOLS.index(x) for x in row[:6])
            if len(row) != 9 or ids in keys or any((i % 2) != (x >= 10) for i, x in enumerate(ids)):
                raise ValueError("三柱组合重复或格式错误")
            keys.add(ids)
            bucket = int(sha256(bytes(ids)).hexdigest()[:8], 16) % 100
            group = int(bucket >= 70) + int(bucket >= 85)
            if row[-1] != ("train", "val", "test")[group]:
                raise ValueError("分组不一致")
            for label, n in enumerate(row[6:8]):
                if int(n) < 0:
                    raise ValueError("计数不能为负")
                rows.extend([(ids, label, group)] * int(n))
    rows.sort()
    x, y, groups = zip(*rows)
    parts = [torch.where(torch.tensor(groups) == j)[0] for j in range(3)]
    return torch.tensor(x), torch.tensor(y, dtype=torch.float32), parts


def from_records(records):
    ordered = sorted(records, key=lambda r: (r.tokens, r.sport))
    parts = [torch.tensor(i) for i in split(ordered, "group")]
    bg, cal, x, y = features(ordered)
    # 只用公历出生年趋势和原始日期周期项。去掉国籍和性别字段。
    dates = torch.cat((cal[:, :3], cal[:, bg.shape[1] :]), dim=1)
    return x, y, parts, dates


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--counts", type=Path)
    mode.add_argument("--data", type=Path, default=Path("data/wikidata"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args()
    torch.set_num_threads(1)
    now = datetime.now(timezone.utc)
    out = args.out / f"{now:%Y%m%dT%H%M%S%fZ}_chart_only"
    out.mkdir(parents=True)
    if args.counts:
        x, y, parts = from_counts(args.counts)
        dates = None
    else:
        records, audit = load(args.data)
        save_json(out / "audit.json", audit)
        x, y, parts, dates = from_records(records)
    tr, _, te = parts
    inputs = {"graph": ("learned", x)}
    if dates is not None:
        inputs["date"] = ("calendar", dates)
    prior = y[tr].mean().logit().expand_as(y)
    stats, prior_loss = score(prior[te], y[te])
    result = {"prior": stats, "per_seed": {}}
    losses = {name: [] for name in inputs}
    for i in SEEDS:
        metrics = {}
        for name, (kind, data) in inputs.items():
            pred, _, _ = fit(kind, data, y, parts, torch.zeros_like(y), i, EPOCHS)
            metrics[name], example = score(pred[te], y[te])
            losses[name].append(example)
        result["per_seed"][i] = metrics
        print(i, metrics, flush=True)
    for key, key_loss in losses.items():
        result[key] = {
            metric: float(np.mean([r[key][metric] for r in result["per_seed"].values()]))
            for metric in stats
        }
        result[key]["vs_prior"] = paired_delta(
            np.mean(key_loss, axis=0, dtype=float) - prior_loss, x[te].numpy()
        )
    if dates is not None:
        delta = np.mean(losses["graph"], axis=0, dtype=float) - np.mean(
            losses["date"], axis=0, dtype=float
        )
        result["graph_vs_date"] = paired_delta(delta, x[te].numpy())
    result.update(
        command=shlex.join(["python", "-m", "scripts.chart_only", *sys.argv[1:]]),
        device="cpu",
        seeds=SEEDS,
        epochs=EPOCHS,
        source_sha256=source_digest(),
        splits=[len(p) for p in parts],
        n=len(y),
    )
    save_json(out / "summary.json", result)
    print(out, result["graph"])


if __name__ == "__main__":
    main()
