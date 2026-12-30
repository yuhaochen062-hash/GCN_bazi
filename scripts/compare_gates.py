"""对已经固定的职业模型做探索性传统关系检验。python -m scripts.compare_gates RUN_DIR"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.analysis.reference import load_reference


def ranks(a):
    """从小到大排名，同值取平均秩。"""
    _, ix, n = np.unique(a, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) * 0.5)[ix]


def ap(scores, truth):
    order = np.argsort(-scores, kind="stable")
    last = np.r_[scores[order][1:] != scores[order][:-1], True]
    labels = truth[..., order]
    total = labels.sum(-1)
    if np.any(total == 0):
        raise ValueError("无正例")
    tp = labels.cumsum(-1)[..., last]
    precision = tp / np.arange(1, len(order) + 1)[last]
    gain = np.diff(tp, axis=-1, prepend=0)
    return (gain * precision).sum(-1) / total


def compare(weights, counts, n_perm=1999):
    if len(weights) < 2:
        raise ValueError("至少需要两个种子")
    _, labels, _ = load_reference()
    eligible = (counts.sum((0, 1)) > 0) & ~np.eye(22, dtype=bool)
    if eligible.sum() != 462:
        raise ValueError("此检验只支持所有异字有向边均可见的实验")
    seed_ranks = np.stack([ranks(w[eligible]) for w in weights])
    pairs = np.corrcoef(seed_ranks)[np.triu_indices(len(weights), 1)]
    rng = np.random.default_rng(42)
    perms = np.stack([np.r_[rng.permutation(10), 10 + rng.permutation(12)] for _ in range(n_perm)])
    rules = {}
    for name, mat in labels.items():
        symmetric = np.array_equal(mat, mat.T)
        # 对称关系只在相应干或支的无序对内比较。生克使用所有异字有向对。
        mask = eligible.copy()
        if symmetric:
            mask = np.triu(mask, k=1)
            if name == "天干五合":
                mask[10:, :] = False
                mask[:, 10:] = False
            else:
                mask[:10, :] = False
                mask[:, :10] = False
        i, j = np.where(mask)
        w = (weights + weights.transpose(0, 2, 1)) / 2 if symmetric else weights
        # 不同训练的尺度可不同，按种子内排名再平均。
        scores = np.mean([ranks(m[mask]) for m in w], axis=0)
        actual = ap(scores, mat[mask])
        null = ap(scores, mat[perms[:, i], perms[:, j]])
        rules[name] = {
            "pairs": len(i),
            "positive": int(mat[mask].sum()),
            "ap": float(actual),
            "null_mean": float(null.mean()),
            "p": float((1 + (null >= actual).sum()) / (1 + n_perm)),
        }
    prev = 0.0
    for idx, row in enumerate(sorted(rules.values(), key=lambda r: r["p"])):
        prev = max(prev, min(1.0, (len(rules) - idx) * row["p"]))
        row["holm_p"] = prev
    return {"permutations": n_perm, "mean_seed_spearman": float(pairs.mean()), "rules": rules}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    with np.load(folder / "gates.npz") as z:
        result = compare(z["weights"], z["counts"])
    out = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    (folder / "recovery.json").write_text(out + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
