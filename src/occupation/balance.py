"""职业向量的出生年代与性别再加权实验，仅训练折参与估计。"""

import argparse
import shlex
import sys
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from ..train import save_json, source_digest
from .cohort import split
from .embedding import OccupationEmbedding, train_prior
from .expand import GROUPS, ROOT, load_multi
from .models import features, permute, train_model
from .multi import score
from .report import export_graph
from .run import paired_delta, support_by_position


def balance_table(counts, *, exact=False, cap=5.0):
    """输入职业 × 人群层人数。各职业总权重固定，空单元不外推。"""
    n = np.asarray(counts, dtype=float)
    if n.ndim != 2 or not np.isfinite(n).all() or (n < 0).any() or (n.sum(1) == 0).any() or cap < 1:
        raise ValueError("人数表或权重上限无效")
    shares = n / n.sum(1, keepdims=True)
    if exact:
        # 共同支持层的调和均值使稀疏层获得较小目标质量。
        common = n.min(0) > 0
        if not common.any():
            raise ValueError("没有共同支持层")
        target = np.zeros(n.shape[1])
        target[common] = 1 / (1 / shares[:, common]).sum(0)
        target /= target.sum()
        return np.divide(target, shares, out=np.zeros_like(n), where=shares > 0)
    target = n.sum(0) / n.sum()
    ratios = np.divide(target, shares, out=np.zeros_like(n), where=shares > 0)
    # 对每一行求缩放常数，使截断后仍保留原职业人数。
    lo = np.zeros((len(n), 1))
    hi = cap / np.min(np.where(ratios > 0, ratios, np.inf), axis=1, keepdims=True)
    for _ in range(60):
        scale = (lo + hi) / 2
        mass = (shares * np.clip(scale * ratios, 1 / cap, cap)).sum(1, keepdims=True)
        lo = np.where(mass < 1, scale, lo)
        hi = np.where(mass < 1, hi, scale)
    return np.where(n > 0, np.clip(hi * ratios, 1 / cap, cap), 0)


def weights_for(labels, strata, train, classes, *, exact=False):
    """列编号、人数和训练权重只从训练行构造。"""
    y = labels[train].numpy()
    _, s = np.unique(strata[train.numpy()], return_inverse=True)
    n = np.zeros((classes, int(s.max()) + 1))
    np.add.at(n, (y, s), 1)
    table = balance_table(n, exact=exact)
    w = torch.zeros(len(labels))
    w[train] = torch.tensor(table[y, s], dtype=torch.float32)
    return w


def weight_shuffle(w, labels, train, seed):
    rng = torch.Generator().manual_seed(81_000 + seed)
    out = w.clone()
    for c in labels[train].unique():
        i = train[labels[train] == c]
        out[i] = w[i[torch.randperm(len(i), generator=rng)]]
    return out


def audit_weights(y, train, decade_sex, weights, classes):
    label = y[train].numpy()
    strata = decade_sex[train.numpy()]
    w = weights[train].double().numpy()
    n = np.zeros((classes, 18))
    np.add.at(n, (label, strata), w)
    total = n.sum(1)
    if not np.allclose(total, np.bincount(label)):
        raise ValueError("职业总权重发生变化")
    p = n / total[:, None]
    diff = abs(p[:, None, :] - p[None, :, :]).sum(2) / 2
    return {
        "mean_pair_tv": float(diff[np.triu_indices(classes, 1)].mean()),
        "ess": float(w.sum() ** 2 / (w @ w)),
        "max_weight": float(w.max()),
        "positive": int((w > 0).sum()),
        "weighted_counts": n.tolist(),
        "ess_by_class": (total**2 / np.bincount(label, weights=w * w)).tolist(),
    }


def run(args):
    torch.set_num_threads(1)
    now = datetime.now(timezone.utc)
    rows, audit = load_multi(args.data)
    k = len(GROUPS)
    parts = [torch.tensor(x) for x in split(rows, args.protocol, classes=k)]
    tr, _, te = parts
    bg, cal, tokens, labels = features(rows)
    y = labels.long()
    prior = train_prior(y, tr, k)
    dates = torch.cat([cal[:, :3], cal[:, bg.size(1) :]], dim=1)
    joint = np.array([3 * ((r.day.year - 1940) // 10) + r.gender for r in rows])
    year = np.array([3 * (r.day.year - 1940) + r.gender for r in rows])
    raw = torch.zeros_like(labels)
    raw[tr] = 1
    weights = {
        "raw": raw,
        "chart": weights_for(y, joint, tr, k),
        "year": weights_for(y, year, tr, k),
        "exact": weights_for(y, joint, tr, k, exact=True),
    }
    balance = {name: audit_weights(y, tr, joint, w, k) for name, w in weights.items()}
    folder = args.out / f"{now:%Y%m%dT%H%M%S%fZ}_balance_{args.protocol}"
    folder.mkdir(parents=True)
    cfg = {
        "task": "occupation_balance",
        "protocol": args.protocol,
        "classes": list(GROUPS),
        "seeds": list(range(42, 47)),
        "epochs": 6,
        "dim": 8,
        "batch": 1024,
        "threads": 1,
        "device": "cpu",
        "command": shlex.join(["python", "-m", "src.occupation.balance", *sys.argv[1:]]),
        "time": now.isoformat(),
        "source_sha256": source_digest(),
        "versions": {p: version(p) for p in ("torch", "numpy", "lunar-python")},
        "counts": [torch.bincount(y[p], minlength=k).tolist() for p in parts],
        "splits": [len(p) for p in parts],
    }
    save_json(folder / "config.json", cfg)
    save_json(folder / "audit.json", audit)
    save_json(folder / "balance.json", balance)
    print(
        folder,
        {
            key: (round(b["mean_pair_tv"], 4), round(b["ess"]), b["positive"])
            for key, b in balance.items()
        },
        flush=True,
    )
    metrics = {}
    embeddings, losses = defaultdict(list), defaultdict(list)
    gates = []
    for seed in cfg["seeds"]:
        result = {}
        shuffled = permute(rows, tr, y, seed)
        tasks = {
            **weights,
            "date": weights["chart"],
            "stratified": weights_for(shuffled, joint, tr, k),
            "placebo": weight_shuffle(weights["chart"], y, tr, seed),
        }
        for key, w in tasks.items():
            x = dates if key == "date" else tokens
            target = shuffled if key == "stratified" else y
            torch.manual_seed(seed)
            model = OccupationEmbedding(k, cfg["dim"], dates.size(1) if key == "date" else None)
            logits, history = train_model(
                model,
                x,
                target,
                parts,
                prior,
                seed,
                cfg["epochs"],
                weights=None if key == "raw" else w,
            )
            stats, loss = score(logits[te], y[te])
            result[key] = {**stats, "val_nll": history}
            losses[key].append(loss)
            embeddings[key].append(model.vectors().detach().numpy())
            if key == "chart":
                gates.append(model.encoder.gates().detach().numpy())
        metrics[str(seed)] = result
        save_json(folder / "metrics.json", metrics)
        print(seed, {key: round(v["nll"], 5) for key, v in result.items()}, flush=True)
    np.savez_compressed(
        folder / "embeddings.npz", **{key: np.stack(v) for key, v in embeddings.items()}
    )
    scores = {
        key: {
            m: float(np.mean([r[key][m] for r in metrics.values()]))
            for m in ("accuracy", "nll", "macro_f1", "balanced_accuracy")
        }
        for key in losses
    }
    contrasts = {}
    for key in losses:
        if key != "chart":
            diff = np.asarray(losses["chart"], float) - np.asarray(losses[key], float)
            contrasts[f"chart_minus_{key}"] = paired_delta(diff.mean(0), tokens[te].numpy())
    save_json(folder / "summary.json", {"scores": scores, "contrasts": contrasts})
    counts = support_by_position(tokens[tr])
    np.savez_compressed(folder / "gates.npz", weights=np.stack(gates), counts=counts)
    export_graph(folder, cfg, np.stack(gates), counts)
    save_json(folder / "config.json", {**cfg, "complete": True})
    print(folder, "done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT)
    p.add_argument("--protocol", choices=["group", "time1980", "external"], default="group")
    p.add_argument("--out", type=Path, default=Path("runs"))
    run(p.parse_args())
