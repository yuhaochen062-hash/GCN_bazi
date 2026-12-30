"""职业增量检验。交叉拟合背景基线，冻结后学习职业向量和三柱修正。"""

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
from .embedding import OccupationEmbedding
from .expand import GROUPS, ROOT, load_multi
from .job_space import run as job_space
from .models import Chart, features, predict, train_model
from .multi import score
from .report import export_graph
from .run import paired_delta, support_by_position
from .wuxing import ALTERNATIVE, PRIMARY, compare


def inner_folds(tokens, train, k=5):
    """在局部训练索引上再次按整组三柱切分，不用标签。"""
    ids = torch.tensor(
        [
            int.from_bytes(sha256(b"inner" + bytes(t)).digest()[:8], "big") % k
            for t in tokens[train].tolist()
        ]
    )
    if len(ids.unique()) != k:
        raise ValueError("交叉拟合出现空折")
    return [(train[ids != j], train[ids == j]) for j in range(k)]


def baseline(x, y, fit, target, classes, seed, epochs=6):
    """固定训练轮次，不用折外标签选轮次或计算类别先验。"""
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    x = x[:, x[fit].abs().sum(0) > 0]
    net = nn.Sequential(nn.Linear(x.size(1), 32), nn.GELU(), nn.Linear(32, classes))
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.01)
    for _ in range(epochs):
        for i in fit[torch.randperm(len(fit), generator=rng)].split(1024):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x[i]), y[i])
            loss.backward()
            opt.step()
    net.eval()
    return predict(net, x, target)


def crossfit(x, y, folds, held, classes, seed):
    base = x.new_zeros(len(y), classes)
    for j, (fit, val) in enumerate(folds):
        pred = baseline(x, y, fit, torch.cat((val, held)), classes, seed + 1000 * j)
        base[val] = pred[: len(val)]
        base[held] += pred[len(val) :] / len(folds)
    if not torch.isfinite(base).all():
        raise ValueError("无效的折外分数")
    return base


def shuffle_charts(rows, tokens, train, seed):
    groups = defaultdict(list)
    for i in train.tolist():
        r = rows[i]
        groups[r.region, r.gender, r.day.year].append(i)
    out = tokens.clone()
    rng = torch.Generator().manual_seed(seed + 40000)
    for group in groups.values():
        idx = torch.tensor(group)
        out[idx] = tokens[idx[torch.randperm(len(idx), generator=rng)]]
    return out


def summarize(metrics, losses, groups):
    scores = {
        key: {
            m: float(np.mean([v[key][m] for v in metrics.values()]))
            for m in ("nll", "accuracy", "macro_f1", "balanced_accuracy")
        }
        for key in losses
    }
    tests = {}
    for key in losses:
        if key == "chart":
            continue
        d = np.asarray(losses["chart"], float) - np.asarray(losses[key], float)
        tests[key] = {**paired_delta(d.mean(0), groups), "per_seed": d.mean(1).tolist()}
    return {"scores": scores, "chart_minus": tests}


def run(protocol, data, out):
    torch.set_num_threads(1)
    now = datetime.now(timezone.utc)
    folder = out / f"{now:%Y%m%dT%H%M%S%fZ}_residual_{protocol}"
    rows, audit = load_multi(data)
    k = len(GROUPS)
    parts = [torch.tensor(p) for p in split(rows, protocol, classes=k)]
    tr, va, te = parts
    bg, cal, tokens, labels = features(rows)
    y = labels.long()
    dates = torch.cat((cal[:, :3], cal[:, bg.size(1) :]), 1)
    folds = inner_folds(tokens, tr)
    cfg = {
        "task": "occupation_crossfit",
        "protocol": protocol,
        "classes": list(GROUPS),
        "dim": 8,
        "epochs": 6,
        "baseline_epochs": 6,
        "seeds": list(range(42, 47)),
        "splits": list(map(len, parts)),
        "inner_holdout_sizes": [len(v) for _, v in folds],
        "counts": [torch.bincount(y[p], minlength=k).tolist() for p in parts],
        "device": "cpu",
        "threads": 1,
        "batch": 1024,
        "time": now.isoformat(),
        "command": shlex.join(["python", "-m", "src.occupation.residual", *sys.argv[1:]]),
        "source_sha256": source_digest(),
        "versions": {p: version(p) for p in ("numpy", "torch", "lunar-python")},
    }
    folder.mkdir(parents=True)
    save_json(folder / "config.json", cfg)
    save_json(folder / "audit.json", audit)
    print(folder, cfg["splits"], flush=True)
    metrics, gates = {}, []
    losses, vectors, probs = defaultdict(list), defaultdict(list), defaultdict(list)
    for seed in cfg["seeds"]:
        result = {}
        base = crossfit(cal, y, folds, torch.cat((va, te)), k, seed)
        shuffled = shuffle_charts(rows, tokens, tr, seed)
        changed = (tokens[tr] != shuffled[tr]).any(1).float().mean().item()

        def record(key, logits, history, result=result):
            stats, loss = score(logits[te], y[te])
            result[key] = {**stats, "val_nll": history}
            losses[key].append(loss)
            if key in ("base", "chart"):
                probs[key].append(logits[te].softmax(1).numpy())

        record("base", base, [])
        for key in ("chart", "shuffle", "date", "mlp", "traditional", "random"):
            torch.manual_seed(seed)
            x = {"shuffle": shuffled, "date": dates}.get(key, tokens)
            model = OccupationEmbedding(k, 8, x.size(1) if key == "date" else None)
            if key in ("mlp", "traditional", "random"):
                # 保持职业向量的初始值相同，替换编码器。
                torch.manual_seed(seed)
                model.encoder = Chart(key, seed, outputs=8)
            if key == "chart":
                vectors["init"].append(model.vectors().detach().numpy())
            logits, hist = train_model(model, x, y, parts, base, seed, cfg["epochs"])
            record(key, logits, hist)
            vectors[key].append(model.vectors().detach().numpy())
            if key == "chart":
                gates.append(model.encoder.gates().detach().numpy())
                # 保留每个职业的平均修正，检验个体差异是否有用。
                record("shift", base + (logits[tr] - base[tr]).mean(0), [])
            if key == "shuffle":
                result[key]["changed_fraction"] = changed
        metrics[str(seed)] = result
        save_json(folder / "metrics.json", metrics)
        print(seed, {key: round(item["nll"], 5) for key, item in result.items()}, flush=True)
    summary = summarize(metrics, losses, tokens[te].numpy())
    summary["wuxing"] = {
        name: compare(
            list(GROUPS),
            y[te].numpy(),
            tokens[te].numpy(),
            np.array(probs["base"]),
            np.array(probs["chart"]),
            mapping,
        )
        for name, mapping in (("primary", PRIMARY), ("alternative", ALTERNATIVE))
    }
    save_json(folder / "summary.json", summary)
    np.savez_compressed(folder / "embeddings.npz", **{k: np.stack(v) for k, v in vectors.items()})
    counts = support_by_position(tokens[tr])
    np.savez_compressed(folder / "gates.npz", weights=np.stack(gates), counts=counts)
    export_graph(folder, cfg, np.stack(gates), counts)
    save_json(folder / "config.json", {**cfg, "complete": True})
    job_space(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--protocol", choices=["group", "time1980", "external"], default="group")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run(args.protocol, args.data, args.out)
