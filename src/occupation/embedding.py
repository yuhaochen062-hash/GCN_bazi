"""在训练折拟合职业原型。向量用于所有候选类别的打分，不查询样本的真实标签。"""

import argparse
import shlex
import sys
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..train import save_json, source_digest
from .cohort import split
from .expand import GROUPS, ROOT, load_multi
from .models import Chart, features, fit, permute, train_model
from .multi import score
from .report import export_graph
from .run import paired_delta, support_by_position


class OccupationEmbedding(nn.Module):
    """图或公历特征投影到 d 维，与全部职业向量做点积。"""

    def __init__(self, n_jobs, dim=8, date_features=None):
        super().__init__()
        self.encoder = (
            Chart("learned", seed=0, outputs=dim)
            if date_features is None
            else nn.Sequential(nn.Linear(date_features, 32), nn.GELU(), nn.Linear(32, dim))
        )
        self.jobs = nn.Embedding(n_jobs, dim)
        nn.init.normal_(self.jobs.weight, std=0.05)

    def vectors(self):
        return F.normalize(self.jobs.weight, dim=-1)

    def forward(self, x):
        return self.encoder(x) @ self.vectors().T


def train_prior(y, train, k):
    counts = torch.bincount(y[train], minlength=k)
    if len(counts) != k or not counts.all():
        raise ValueError("训练集必须覆盖全部职业")
    return (counts / len(train)).log().expand(len(y), -1)


def prepare(args):
    if args.counts:
        from scripts.multi_counts import read_counts

        tokens, y, parts = read_counts(args.counts)
        audit = {"counts_sha256": sha256(args.counts.read_bytes()).hexdigest()}
        return tokens, y, parts, audit, None, None, None
    rows, audit = load_multi(args.data)
    parts = [torch.tensor(p) for p in split(rows, args.protocol, classes=len(GROUPS))]
    bg, cal, tokens, y = features(rows)
    date = torch.cat([cal[:, :3], cal[:, bg.shape[1] :]], 1)
    return tokens, y.long(), parts, audit, rows, cal, date


def run(args):
    torch.set_num_threads(1)
    tokens, y, parts, audit, rows, cal, date = prepare(args)
    tr, _, te = parts
    k = len(GROUPS)
    prior = train_prior(y, tr, k)
    now = datetime.now(timezone.utc)
    tag = "offline" if args.counts else args.protocol
    folder = args.out / f"{now:%Y%m%dT%H%M%S%fZ}_jobs_{tag}"
    folder.mkdir(exist_ok=False, parents=True)
    cfg = {
        "task": "occupation_embedding",
        "protocol": args.protocol,
        "classes": list(GROUPS),
        "dim": args.dim,
        "epochs": args.epochs,
        "seeds": args.seeds,
        "device": "cpu",
        "threads": 1,
        "batch": 1024,
        "time": now.isoformat(),
        "command": shlex.join(["python", "-m", "src.occupation.embedding", *sys.argv[1:]]),
        "source_sha256": source_digest(),
        "versions": {p: version(p) for p in ("numpy", "torch", "lunar-python")},
        "counts": [torch.bincount(y[p], minlength=k).tolist() for p in parts],
        "splits": [len(p) for p in parts],
    }
    print(folder, cfg["splits"], flush=True)
    if rows is not None:
        # 仅训练集年代构成，供训练后检查群体偏差。
        by_decade = np.zeros((k, 6), dtype=int)
        for i in tr.tolist():
            by_decade[rows[i].sport, (rows[i].day.year - 1940) // 10] += 1
        cfg["train_decades_from_1940"] = by_decade.tolist()
    save_json(folder / "config.json", cfg)
    save_json(folder / "audit.json", audit)
    metrics = {}
    embeddings, losses = defaultdict(list), defaultdict(list)
    gates = []
    for seed in args.seeds:
        result = {}

        def record(key, logits, history, result=result):
            stats, loss = score(logits[te], y[te])
            result[key] = {**stats, "val_nll": history}
            losses[key].append(loss)

        record("prior", prior, [])
        linear, _, history = fit(
            "learned", tokens, y, parts, torch.zeros_like(prior), seed, args.epochs
        )
        record("original", linear, history)
        linear_prior, _, history = fit("learned", tokens, y, parts, prior, seed, args.epochs)
        record("original_prior", linear_prior, history)
        tasks = [("chart", tokens, y, prior)]
        if rows is not None:
            base, _, history = fit(
                "calendar", cal, y, parts, torch.zeros_like(prior), seed, args.epochs
            )
            record("base", base, history)
            tasks.extend(
                [
                    ("date", date, y, prior),
                    ("stratified", tokens, permute(rows, tr, y, seed), prior),
                    ("residual", tokens, y, base),
                ]
            )
        for key, x, target, offset in tasks:
            torch.manual_seed(seed)
            model = OccupationEmbedding(k, args.dim, x.size(1) if key == "date" else None)
            if key == "chart":
                embeddings["init"].append(model.vectors().detach().numpy())
            logits, history = train_model(model, x, target, parts, offset, seed, args.epochs)
            record(key, logits, history)
            embeddings[key].append(model.vectors().detach().numpy())
            if key == "chart":
                gates.append(model.encoder.gates().detach().numpy())
        metrics[str(seed)] = result
        save_json(folder / "metrics.json", metrics)
        print(seed, {name: round(m["nll"], 5) for name, m in result.items()}, flush=True)
    np.savez_compressed(
        folder / "embeddings.npz", **{key: np.stack(v) for key, v in embeddings.items()}
    )
    summary = {
        key: {
            m: float(np.mean([result[key][m] for result in metrics.values()]))
            for m in ("accuracy", "nll", "macro_f1", "balanced_accuracy")
        }
        for key in losses
    }
    contrasts = {}
    for a, b in [
        ("chart", "original"),
        ("chart", "original_prior"),
        ("chart", "date"),
        ("chart", "stratified"),
        ("residual", "base"),
    ]:
        if a in losses and b in losses:
            delta = np.asarray(losses[a], float) - np.asarray(losses[b], float)
            contrasts[f"{a}_minus_{b}"] = paired_delta(delta.mean(0), tokens[te].numpy())
    save_json(folder / "summary.json", {"scores": summary, "contrasts": contrasts})
    counts = support_by_position(tokens[tr])
    np.savez_compressed(folder / "gates.npz", weights=np.stack(gates), counts=counts)
    export_graph(folder, cfg, np.stack(gates), counts)
    save_json(folder / "config.json", {**cfg, "complete": True})
    print(folder, "done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--data", type=Path, default=ROOT)
    mode.add_argument("--counts", type=Path)
    p.add_argument("--protocol", choices=("group", "time1980", "external"), default="group")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--dim", type=int, default=8)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = p.parse_args()
    if args.dim < 2 or args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error("至少两维，轮次为正，种子不可重复")
    if args.counts and args.protocol != "group":
        p.error("频数表只支持主划分")
    run(args)
