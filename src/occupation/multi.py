"""按细职业训练多分类器。职业五行仅在模型冻结后用于归并预测。"""

import argparse
import csv
import shlex
import sys
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..dataset import SYMBOLS
from ..train import save_json, source_digest
from .cohort import split
from .expand import GROUPS, ROOT, load_multi
from .models import KINDS, features, fit, permute
from .report import NAMES, export_graph
from .run import paired_delta, support_by_position
from .wuxing import ALTERNATIVE, PRIMARY, compare, same_element

LABELS = ("train", "val", "test")
NAMES_MULTI = {"prior": "训练集类别比例", "chart": "仅三柱", "date": "仅公历", **NAMES}


def score(logits, y):
    loss = F.cross_entropy(logits, y, reduction="none")
    if not loss.isfinite().all():
        raise ValueError("非有限损失")
    k = logits.size(1)
    cm = torch.bincount(y * k + logits.argmax(1), minlength=k * k).reshape(k, k).double()
    support = cm.sum(1)
    if not support.all():
        raise ValueError("测试集缺少类别")
    return {
        "nll": loss.double().mean().item(),
        "accuracy": (cm.trace() / len(y)).item(),
        "macro_f1": (2 * cm.diag() / (support + cm.sum(0))).mean().item(),
        "balanced_accuracy": (cm.diag() / support).mean().item(),
        "confusion": cm.long().tolist(),
    }, loss.numpy()


def counts_table(folder, parts, rows):
    table = defaultdict(lambda: [0] * len(GROUPS))
    for name, idx in zip(LABELS, parts):
        for i in idx.tolist():
            r = rows[i]
            table[(r.tokens, name)][r.sport] += 1
    with (folder / "chart_counts_multi.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["年干", "年支", "月干", "月支", "日干", "日支", *GROUPS, "split"])
        for (tokens, name), counts in sorted(table.items()):
            w.writerow([*(SYMBOLS[i] for i in tokens), *counts, name])


def report(folder, cfg, scores, tests):
    lines = [
        "# 多职业分类与职业五行对照",
        "",
        (
            f"划分 {cfg['protocol']}，{len(GROUPS)} 类。每人仅计一次，跨类别者排除，"
            f"训练、验证、测试各 {', '.join(str(s['n']) for s in cfg['splits'])} 人。"
        ),
        "主指标为测试 NLL，越低越好。宏 F1 对各职业等权。平衡准确率为各职业召回率的平均。",
        "",
        "|模型|NLL|准确率|宏 F1|平衡准确率|",
        "|---|---:|---:|---:|---:|",
    ]
    for k, s in scores.items():
        lines.append(
            f"|{NAMES_MULTI[k]}|{s['nll']:.5f}|{s['accuracy']:.2%}|"
            f"{s['macro_f1']:.3f}|{s['balanced_accuracy']:.2%}|"
        )
    lines += [
        "",
        "## 职业五行",
        "",
        (
            "仅对映射覆盖的职业重新归一化概率。负差表示加图后 NLL 降低。区间按三柱成组重抽样。"
            "随机对照保持每行的职业数，比较各职业等权的 NLL 变化，不固定各行人数。"
        ),
    ]
    for key, t in tests.items():
        lo, hi = t["person_delta"]["ci95"]
        lines += [
            "",
            (
                f"{key}，共 {t['people']} 人，按人平均的变化为 {t['person_delta']['mean']:+.6f}，"
                f"95% 区间 [{lo:+.6f}, {hi:+.6f}]。职业等权变化 {t['macro_job_delta']:+.6f}，"
                f"随机分组同样好或更好的比例（加一修正）{t['random_as_good_fraction_plus_one']:.2%}。"
            ),
        ]
    lines += ["", "属于探索性样本外比较。没有时柱，不能用于个人建议。"]
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    torch.set_num_threads(1)
    rows, audit = load_multi(args.data)
    k = len(GROUPS)
    parts = [torch.tensor(p) for p in split(rows, args.protocol, classes=k)]
    tr, _, te = parts
    bg, cal, tokens, label = features(rows)
    y = label.long()
    dates = torch.cat([cal[:, :3], cal[:, bg.shape[1] :]], 1)
    now = datetime.now(timezone.utc)
    folder = args.out / f"{now:%Y%m%dT%H%M%S%fZ}_multi_{args.protocol}"
    folder.mkdir(parents=True, exist_ok=False)
    cfg = {
        "task": "multi_occupation",
        "protocol": args.protocol,
        "utc": now.isoformat(),
        "command": shlex.join(["python", "-m", "src.occupation.multi", *sys.argv[1:]]),
        "device": "cpu",
        "threads": 1,
        "batch": 1024,
        "source_sha256": source_digest(),
        "versions": {p: version(p) for p in ("torch", "numpy", "lunar-python")},
        "epochs": args.epochs,
        "seeds": args.seeds,
        "classes": list(GROUPS),
        "excluded_for_overlap": len(rows) - sum(map(len, parts)),
        "splits": [
            {
                "n": len(p),
                "per_class": torch.bincount(y[p]).tolist(),
                "charts": len(np.unique(tokens[p].numpy(), axis=0)),
            }
            for p in parts
        ],
    }
    save_json(folder / "config.json", cfg)
    save_json(folder / "audit.json", audit)
    counts_table(folder, parts, rows)
    print(folder, cfg["splits"], flush=True)
    prior = (torch.bincount(y[tr]) / len(tr)).log().expand(len(rows), -1)
    losses = defaultdict(list)
    probs = defaultdict(list)
    metrics, mats = {}, []
    for seed in args.seeds:
        result = {}
        zero = torch.zeros_like(prior)
        offset = None
        for key in NAMES_MULTI:
            history = []
            if key == "prior":
                logits = prior
            else:
                x = {"date": dates, "calendar": cal, "background": bg}.get(key, tokens)
                kind = {"chart": "learned", "date": "calendar"}.get(key, key)
                target = permute(rows, tr, y, seed) if key == "shuffle" else y
                base = offset if key in KINDS[2:] else zero
                assert base is not None
                logits, mat, history = fit(kind, x, target, parts, base, seed, args.epochs)
                if key == "calendar":
                    offset = logits
                if key == "learned":
                    mats.append(mat)
            s, loss = score(logits[te], y[te])
            losses[key].append(loss)
            if key in ("learned", "calendar", "date", "chart"):
                probs[key].append(logits[te].double().softmax(1).numpy())
            result[key] = {**s, "val_nll": history}
        metrics[str(seed)] = result
        save_json(folder / "metrics.json", metrics)
        print(seed, {k: round(v["nll"], 5) for k, v in result.items()}, flush=True)
    means = {key: np.mean(values, axis=0, dtype=float) for key, values in losses.items()}
    scores = {}
    for key, values in means.items():
        scores[key] = {
            metric: float(np.mean([m[key][metric] for m in metrics.values()]))
            for metric in ("nll", "accuracy", "macro_f1", "balanced_accuracy")
        }
        scores[key]["vs_calendar"] = paired_delta(values - means["calendar"], tokens[te].numpy())
    save_json(folder / "summary.json", scores)
    counts = support_by_position(tokens[tr])
    mats = np.stack(mats)
    np.savez_compressed(folder / "gates.npz", weights=mats, counts=counts)
    export_graph(folder, cfg, mats, counts)
    tests = {
        key: compare(
            list(GROUPS),
            y[te].numpy(),
            tokens[te].numpy(),
            probs["calendar"],
            probs["learned"],
            mapping,
        )
        for key, mapping in [("primary", PRIMARY), ("alternative", ALTERNATIVE)]
    }
    unaided = {
        key: compare(
            list(GROUPS), y[te].numpy(), tokens[te].numpy(), probs["date"], probs["chart"], mapping
        )
        for key, mapping in [("primary", PRIMARY), ("alternative", ALTERNATIVE)]
    }
    save_json(folder / "wuxing_no_background.json", unaided)
    save_json(folder / "wuxing.json", tests)
    save_json(
        folder / "same_element.json",
        {
            key: same_element([rows[i] for i in te.tolist()], list(GROUPS), mapping)
            for key, mapping in [("primary", PRIMARY), ("alternative", ALTERNATIVE)]
        },
    )
    report(folder, cfg, scores, tests)
    save_json(folder / "config.json", {**cfg, "complete": True})
    print(folder, "done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--protocol", choices=("group", "time", "time1980", "external"), default="group")
    p.add_argument("--data", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = p.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error("训练轮次必须为正，种子不可重复")
    run(args)
