"""把同种子初始化和训练三柱置乱的相似度作为配对对照。"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.occupation.job_space import enrichment, ensemble, ranks
from src.occupation.wuxing import ALTERNATIVE, PRIMARY
from src.train import save_json


def holm(rows):
    previous = 0.0
    for j, row in enumerate(sorted(rows, key=lambda x: x["p"])):
        previous = max(previous, min(1.0, (len(rows) - j) * row["p"]))
        row["holm_p"] = previous


def paired_checks(data, names):
    sims = {key: ensemble(data[key])[1] for key in ("chart", "init", "shuffle")}
    original = sims["chart"]
    changes = {}
    for key, controls in sims.items():
        diff = original if key == "chart" else original - controls
        # 先逐种子求差再做同一次职业标签置换，保留两组之间的依赖。
        tests = {
            label: enrichment(diff.mean(0), names, mapping)
            for label, mapping in (("primary", PRIMARY), ("alternative", ALTERNATIVE))
        }
        changes[key] = tests
    holm(list(changes["chart"].values()))
    holm([row for key in ("init", "shuffle") for row in changes[key].values()])
    similarities = {}
    for key in ("init", "shuffle"):
        corr = np.corrcoef([ranks(s) for s in np.concatenate((original, sims[key]))])
        n = len(original)
        cross = corr[:n, n:]
        similarities[key] = {
            "matched_seed": float(cross.diagonal().mean()),
            "different_seed": float(cross[~np.eye(n, dtype=bool)].mean()),
        }
    return {"enrichment": changes, "rank_correlations": similarities}


def run(folder):
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if not cfg.get("complete") or cfg["task"] != "occupation_crossfit":
        raise ValueError("需要已完成的职业交叉拟合结果")
    with np.load(folder / "embeddings.npz", allow_pickle=False) as data:
        result = paired_checks(data, cfg["classes"])
    save_json(folder / "paired_checks.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
