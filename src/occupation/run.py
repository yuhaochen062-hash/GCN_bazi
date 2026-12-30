"""python -m src.occupation.run --protocol group"""

import argparse
import shlex
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from ..train import code_version, save_json, source_digest
from .cohort import load, split
from .models import KINDS, features, fit, permute


def score(logits, labels):
    losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    if not torch.isfinite(losses).all():
        raise ValueError("测试损失非有限")
    acc = ((logits >= 0) == labels.bool()).double().mean().item()
    return {"nll": losses.double().mean().item(), "accuracy": acc}, losses.numpy()


def paired_delta(diff, groups, seed=1701):
    # 按命局成组重抽样，保留同组三柱的全部人物，按人数加权。
    _, idx = np.unique(groups, axis=0, return_inverse=True)
    total = np.bincount(idx, weights=diff)
    n = np.bincount(idx)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(20):
        choices = rng.integers(len(n), size=(50, len(n)))
        draws.extend(total[choices].sum(1) / n[choices].sum(1))
    return {"mean": float(np.mean(diff)), "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}


def support_by_position(tokens):
    x = F.one_hot(tokens, num_classes=22).float().flatten(1)
    counts = (x.T @ x).long().reshape(6, 22, 6, 22).transpose(1, 2)
    counts[torch.eye(6, dtype=torch.bool)] = 0
    return counts.numpy()


def run(args):
    torch.set_num_threads(1)
    started = monotonic()
    now = datetime.now(timezone.utc)
    folder = args.out / f"{now:%Y%m%dT%H%M%S%fZ}_occupation_{args.protocol}"
    folder.mkdir(parents=True, exist_ok=False)
    records, audit = load(args.data)
    tr, va, te = [torch.tensor(part) for part in split(records, args.protocol)]
    bg, calendar, tokens, y = features(records)
    cfg = {
        "task": "sports_vs_performing_arts",
        "protocol": args.protocol,
        "datetime_utc": now.isoformat(),
        "command": shlex.join(["python", "-m", "src.occupation.run", *sys.argv[1:]]),
        "git": code_version(),
        "source_sha256": source_digest(),
        "device": "CPU",
        "threads": 1,
        "versions": {p: version(p) for p in ("numpy", "torch", "lunar-python")},
        "seeds": args.seeds,
        "epochs": args.epochs,
        "batch_size": 1024,
        "metric": "binary NLL",
        "splits": [
            {
                "n": len(part),
                "sport": int(y[part].sum()),
                "charts": len(np.unique(tokens[part].numpy(), axis=0)),
            }
            for part in (tr, va, te)
        ],
        "excluded_overlap": len(y) - len(tr) - len(va) - len(te),
    }
    save_json(folder / "config.json", cfg)
    save_json(folder / "audit.json", audit)
    print(folder, cfg["splits"], flush=True)
    metrics = {}
    mats = []
    loss = {kind: [] for kind in KINDS}
    for seed in args.seeds:
        result = {}
        offset = torch.zeros_like(y)
        for kind in KINDS:
            x = {"background": bg, "calendar": calendar}.get(kind, tokens)
            label = permute(records, tr, y, seed) if kind == "shuffle" else y
            logits, mat, history = fit(kind, x, label, (tr, va, te), offset, seed, args.epochs)
            if kind == "calendar":
                offset = logits
            if mat is not None:
                mats.append(mat)
            s, individual = score(logits[te], y[te])
            result[kind] = {**s, "best_epoch": int(np.argmin(history)) + 1, "val_nll": history}
            loss[kind].append(individual)
        metrics[str(seed)] = result
        print(seed, {k: round(m["nll"], 5) for k, m in result.items()}, flush=True)
        save_json(folder / "metrics.json", metrics)
    mean_loss = {k: np.mean(np.array(v, dtype=float), axis=0) for k, v in loss.items()}
    summary = {}
    for k in KINDS:
        delta = paired_delta(mean_loss[k] - mean_loss["calendar"], tokens[te].numpy())
        summary[k] = {
            "nll": float(mean_loss[k].mean()),
            "accuracy": float(np.mean([v[k]["accuracy"] for v in metrics.values()])),
            "vs_calendar": delta,
        }
    save_json(folder / "summary.json", summary)
    counts = support_by_position(tokens[tr])
    np.savez_compressed(folder / "gates.npz", weights=np.stack(mats), counts=counts)
    from .report import export

    export(folder, cfg, audit, summary, np.stack(mats), counts)
    cfg.update(complete=True, seconds=round(monotonic() - started, 2))
    save_json(folder / "config.json", cfg)
    print(folder, summary["learned"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--protocol", choices=("group", "time", "external"), default="group")
    p.add_argument("--data", type=Path, default=Path("data/wikidata"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = p.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error("训练轮次必须为正且种子不可重复")
    run(args)


if __name__ == "__main__":
    main()
