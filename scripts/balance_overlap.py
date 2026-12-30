"""补充检验。仅纳入训练集四层各至少 20 人的职业，每个职业内各层权重相同。"""

import argparse
import shlex
import sys
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from src.occupation.balance import audit_weights
from src.occupation.cohort import split
from src.occupation.embedding import OccupationEmbedding, train_prior
from src.occupation.expand import GROUPS, ROOT, load_multi
from src.occupation.job_space import ensemble, ranks
from src.occupation.models import features, permute, train_model
from src.occupation.multi import score
from src.occupation.report import export_graph
from src.occupation.run import paired_delta, support_by_position
from src.train import save_json, source_digest


def overlap(y, strata, parts, minimum=20):
    tr = parts[0]
    n = np.zeros((int(y[tr].max()) + 1, 18), int)
    np.add.at(n, (y[tr].numpy(), strata[tr.numpy()]), 1)
    cols = [10, 11, 13, 14]
    valid = np.flatnonzero(n[:, cols].min(1) >= minimum)
    if len(valid) < 2:
        raise ValueError("没有足够的共同职业")
    mask = np.isin(y.numpy(), valid) & np.isin(strata, cols)
    sub = [i[torch.as_tensor(mask)[i]] for i in parts]
    labels = torch.full_like(y, -1)
    for j, c in enumerate(valid):
        labels[y == c] = j
    return valid, labels, sub


def equalize(labels, strata, tr):
    w = torch.zeros(len(labels))
    groups = torch.as_tensor(strata)
    for j in labels[tr].unique():
        idx = tr[labels[tr] == j]
        for cell in [10, 11, 13, 14]:
            ids = idx[groups[idx] == cell]
            if len(ids) == 0:
                raise ValueError("缺少共同层")
            w[ids] = len(idx) / (4 * len(ids))
    return w


def main(data, out):
    torch.set_num_threads(1)
    now = datetime.now(timezone.utc)
    rows, audit = load_multi(data)
    parts = [torch.tensor(p) for p in split(rows, "group", classes=len(GROUPS))]
    bg, cal, tokens, y = features(rows)
    date = torch.cat((cal[:, :3], cal[:, bg.shape[1] :]), 1)
    s = np.array([3 * ((r.day.year - 1940) // 10) + r.gender for r in rows])
    valid, y, parts = overlap(y.long(), s, parts)
    tr, _, te = parts
    names = [list(GROUPS)[j] for j in valid]
    k = len(valid)
    prior = train_prior(y, tr, k)
    w = equalize(y, s, tr)
    folder = out / f"{now:%Y%m%dT%H%M%S%fZ}_overlap"
    folder.mkdir(parents=True)
    cfg = {
        "classes": names,
        "splits": list(map(len, parts)),
        "task": "occupation_overlap",
        "protocol": "group",
        "device": "cpu",
        "threads": 1,
        "seeds": list(range(42, 47)),
        "epochs": 6,
        "dim": 8,
        "source_sha256": source_digest(),
        "command": shlex.join(["python", "-m", "scripts.balance_overlap", *sys.argv[1:]]),
        "time": now.isoformat(),
        "versions": {p: version(p) for p in ("lunar-python", "torch", "numpy")},
    }
    save_json(folder / "config.json", cfg)
    save_json(folder / "audit.json", audit)
    save_json(
        folder / "balance.json",
        {
            "raw": audit_weights(y, tr, s, torch.ones(len(y)), k),
            "chart": audit_weights(y, tr, s, w, k),
        },
    )
    metrics = {}
    vec, losses = defaultdict(list), defaultdict(list)
    gates = []
    for seed in cfg["seeds"]:
        results = {}
        for key in ("raw", "chart", "date", "stratified"):
            torch.manual_seed(seed)
            x = date if key == "date" else tokens
            target = permute(rows, tr, y, seed) if key == "stratified" else y
            model = OccupationEmbedding(k, 8, date.size(1) if key == "date" else None)
            logits, hist = train_model(
                model,
                x,
                target,
                parts,
                prior,
                seed,
                6,
                weights=None if key == "raw" else equalize(target, s, tr),
            )
            st, loss = score(logits[te], y[te])
            results[key] = {**st, "val_nll": hist}
            vec[key].append(model.vectors().detach().numpy())
            losses[key].append(loss)
            if key == "chart":
                gates.append(model.encoder.gates().detach().numpy())
        metrics[str(seed)] = results
        print(seed, flush=True)
    save_json(folder / "metrics.json", metrics)
    np.savez_compressed(folder / "embeddings.npz", **{key: np.stack(v) for key, v in vec.items()})
    counts = support_by_position(tokens[tr])
    np.savez_compressed(folder / "gates.npz", weights=np.stack(gates), counts=counts)
    export_graph(folder, cfg, np.stack(gates), counts)
    summary = {}
    for key, v in vec.items():
        _, sims = ensemble(v)
        rs = np.stack([ranks(sim) for sim in sims])
        summary[key] = {
            "seed_spearman": float(np.corrcoef(rs)[np.triu_indices(len(rs), 1)].mean()),
            "chart_minus_this_nll": paired_delta(
                (np.array(losses["chart"], float) - losses[key]).mean(0), tokens[te].numpy()
            ),
            **{
                m: float(np.mean([z[key][m] for z in metrics.values()]))
                for m in ("accuracy", "macro_f1", "nll")
            },
        }
    save_json(folder / "summary.json", summary)
    lines = [
        "# 共同覆盖子集",
        "",
        "职业仅根据训练集人数确定。四层等权后，每个职业中男性和女性各占一半，两年代也各占一半。",
        "",
        "|模型|跨种子排名相关|NLL|准确率|",
        "|---|---:|---:|---:|",
    ]
    for key, st in summary.items():
        lines.append(f"|{key}|{st['seed_spearman']:.3f}|{st['nll']:.5f}|{st['accuracy']:.2%}|")
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json(folder / "config.json", {**cfg, "complete": True})
    print(folder, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args()
    main(args.data, args.out)
