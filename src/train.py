"""python -m src.train [--task hour]"""

import argparse
import json
import platform
import random
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .dataset import SPLITS, generate, overlaps
from .statistical.baseline import Frequency
from .training.engine import evaluate, train


def code_version():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_digest():
    # 即使运行于解压目录或工作区有改动，也能精确区分 Python 源文件版本。
    root = Path(__file__).resolve().parent
    digest = sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def save_json(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def run(args):
    start = monotonic()
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    positions = [6] if args.task == "hour" else list(range(8))
    opts = {"epochs": args.epochs, "seed": args.seed, "dim": 32, "batch_size": 256}
    now = datetime.now(timezone.utc)
    folder = Path(args.out) / f"{now:%Y%m%dT%H%M%S%fZ}_{args.task}_s{args.seed}"
    folder.mkdir(parents=True, exist_ok=False)
    print(f"CPU | {args.task} | {folder}", flush=True)
    splits = {name: generate(*years) for name, years in SPLITS.items()}
    meta = {
        "command": shlex.join(["python", "-m", "src.train", *sys.argv[1:]]),
        "git": code_version(),
        "source_sha256": source_digest(),
        "started_utc": now.isoformat(),
        "device": "cpu",
        "threads": args.threads,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {n: version(n) for n in ("torch", "numpy", "lunar-python")},
        "training": opts,
        "task": args.task,
        "positions": positions,
        "calendar": "UTC+08:00, even hours, second-resolution terms, year at Lichun, month at Jie, "
        "day at 00:00, 23:00 hour stem uses next day, no solar correction",
        "splits": SPLITS,
        "overlap": overlaps(splits),
        "sizes": {k: len(v) for k, v in splits.items()},
        "sha256_uint8": {
            k: sha256(v.byte().numpy().tobytes()).hexdigest() for k, v in splits.items()
        },
    }
    save_json(folder / "config.json", meta)
    print("训练 / 验证 / 测试", *meta["sizes"].values(), "重复命局", meta["overlap"], flush=True)
    stats = Frequency(splits["train"])
    models, history = {}, {}
    for kind in ("mlp", "random", "gcn"):
        model, history[kind], seen = train(
            kind, splits["train"], splits["val"], positions=positions, **opts
        )
        if kind == "gcn":
            gcn_seen = seen
        models[kind] = model
        torch.save(model.state_dict(), folder / f"{kind}.pt")
    save_json(folder / "history.json", history)
    # 测试集首次评分在全部模型按验证集 NLL 选定后。
    results = {}
    for split in ("val", "test"):
        data = splits[split]
        results[split] = {
            "prior": evaluate(stats, data, False, positions),
            "conditional": evaluate(stats, data, True, positions),
            **{name: evaluate(model, data, positions=positions) for name, model in models.items()},
        }
    save_json(folder / "metrics.json", results)
    for name, score in results["test"].items():
        print(f"{name:12s}  test acc {score['acc']:.2%}   NLL {score['nll']:.4f}")
    # 在所有指标固定之后，再打开独立的传统参考表。
    from .analysis.export import export_run

    export_run(
        folder,
        meta,
        results,
        stats,
        models["gcn"],
        gcn_seen,
        splits["test"],
        compare=not args.blind,
    )
    meta.update(
        seconds=round(monotonic() - start, 3), complete=True, reference_enabled=not args.blind
    )
    save_json(folder / "config.json", meta)
    print(f"完成 | {meta['seconds']} s | {folder / 'report.md'}")
    return folder


def main():
    parser = argparse.ArgumentParser(description="CPU 干支遮挡重建")
    parser.add_argument("--task", choices=("all", "hour"), default="all", help="全部位置或时干专项")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", default="runs")
    parser.add_argument("--blind", action="store_true", help="完全跳过传统文件与对照")
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1 or not 0 <= args.seed < 2**32:
        parser.error("epochs、threads 须为正数，seed 须为无符号 32 位整数")
    run(args)


if __name__ == "__main__":
    main()
