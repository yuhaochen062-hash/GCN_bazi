"""只读已训练的向量，先聚类，后比较职业五行。"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from ..analysis.export import matrix, table
from ..train import save_json
from .wuxing import ALTERNATIVE, PRIMARY


def ensemble(vectors):
    """按种子拼接并归一化，内积等于多次余弦相似度的均值。"""
    v = np.asarray(vectors, dtype=float)
    if v.ndim != 3 or len(v) < 2 or not np.isfinite(v).all():
        raise ValueError("需要至少两组有限向量")
    norm = np.linalg.norm(v, axis=2, keepdims=True)
    if (norm == 0).any():
        raise ValueError("零向量无法计算余弦")
    unit = v / norm
    return np.concatenate(unit, axis=1) / np.sqrt(len(unit)), unit @ unit.transpose(0, 2, 1)


def ranks(s):
    values = s[np.triu_indices(len(s), 1)]
    _, idx, n = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) / 2)[idx]


def silhouette(d, groups):
    values = np.zeros(len(d))
    for g in groups:
        if len(g) < 2:
            continue
        a = d[np.ix_(g, g)].sum(1) / (len(g) - 1)
        b = np.min([d[np.ix_(g, h)].mean(1) for h in groups if g != h], axis=0)
        values[g] = (b - a) / np.maximum(np.maximum(a, b), 1e-12)
    return float(values.mean())


def cluster(sim):
    """使用单位向量的欧氏距离，平均链接。单例的轮廓系数为零。"""
    d = np.sqrt(np.clip(2 - 2 * sim, 0, 4))
    np.fill_diagonal(d, 0)
    groups = [[i] for i in range(len(d))]
    cuts = {}
    while len(groups) > 2:
        _, i, j = min(
            (d[np.ix_(groups[i], groups[j])].mean(), i, j)
            for i, j in combinations(range(len(groups)), 2)
        )
        groups[i] = sorted(groups[i] + groups.pop(j))
        if len(groups) <= 8:
            cuts[len(groups)] = (silhouette(d, groups), groups.copy())
    winner = max(cuts, key=lambda k: (cuts[k][0], -k))
    return cuts[winner][1], {str(k): v[0] for k, v in cuts.items()}


def enrichment(sim, names, mapping, draws=9999):
    """同五行职业对平均相似度减去不同五行对平均相似度。固定组大小。"""
    jobs = [job for group in mapping.values() for job in group]
    idx = [names.index(job) for job in jobs]
    labels = np.repeat(np.arange(len(mapping)), [len(g) for g in mapping.values()])
    a, b = np.triu_indices(len(idx), 1)
    values = sim[np.ix_(idx, idx)][a, b]
    same = labels[a] == labels[b]
    within = values[same].mean()
    between = values[~same].mean()
    rng = np.random.default_rng(20261230)
    trials = rng.permuted(np.broadcast_to(labels, (draws, len(labels))), axis=1)
    masks = trials[:, a] == trials[:, b]
    delta = (masks * values).sum(1) / same.sum() - ((~masks) * values).sum(1) / (~same).sum()
    return {
        "within": float(within),
        "between": float(between),
        "delta": float(within - between),
        "pairs_same": int(same.sum()),
        "pairs_other": int((~same).sum()),
        "draws": draws,
        "p": float((1 + np.count_nonzero(delta >= within - between - 1e-12)) / (draws + 1)),
    }


def analyze(v, names):
    vec, sims = ensemble(v)
    avg = sims.mean(0)
    groups, scores = cluster(avg)
    seed_ranks = np.stack([ranks(s) for s in sims])
    rho = np.corrcoef(seed_ranks)[np.triu_indices(len(sims), 1)]
    if not np.isfinite(rho).all():
        raise ValueError("职业相似度恒定，无法比较排名")
    tests = {
        key: enrichment(avg, names, mapping)
        for key, mapping in [("primary", PRIMARY), ("alternative", ALTERNATIVE)]
    }
    result = {
        "seed_spearman": float(rho.mean()),
        "seed_range": [float(rho.min()), float(rho.max())],
        "silhouette": scores,
        "clusters": [[names[i] for i in g] for g in groups],
        "wuxing": tests,
    }
    return vec, sims, result


def run(folder):
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    names = cfg["classes"]
    if not cfg.get("complete") or len(cfg["seeds"]) < 2:
        raise ValueError("需要至少两个种子的完整结果")
    report = {}
    means = {}
    per_seed = {}
    with np.load(folder / "embeddings.npz", allow_pickle=False) as data:
        for kind in data.files:
            values = data[kind]
            if values.shape != (len(cfg["seeds"]), len(names), cfg["dim"]):
                raise ValueError("形状与配置不一致")
            vec, sims, report[kind] = analyze(values, names)
            means[kind] = sims.mean(0)
            per_seed[kind] = np.stack([ranks(s) for s in sims])
            matrix(folder / f"similarity_{kind}.csv", names, means[kind].tolist())
            if kind == "chart":
                chart_sims = sims
                for seed, block in zip(cfg["seeds"], values, strict=True):
                    table(
                        folder / f"vectors_{seed}.csv",
                        ["职业", *[f"d{j + 1}" for j in range(cfg["dim"])]],
                        ([n, *row] for n, row in zip(names, block, strict=True)),
                    )
                columns = [f"s{s}_d{j + 1}" for s in cfg["seeds"] for j in range(cfg["dim"])]
                table(
                    folder / "job_vectors.csv",
                    ["职业", *columns],
                    ([n, *row] for n, row in zip(names, vec, strict=True)),
                )
    avg = means["chart"]
    for kind, s in means.items():
        report[kind]["spearman_with_chart"] = float(np.corrcoef(ranks(avg), ranks(s))[0, 1])
        # 排除两次训练共享初始化和样本顺序对相似度的影响。
        n = len(cfg["seeds"])
        corr = np.corrcoef(per_seed["chart"], per_seed[kind])[:n, n:]
        report[kind]["independent_seed_spearman"] = float(corr[~np.eye(n, dtype=bool)].mean())
    sd = chart_sims.std(0, ddof=1)
    order = np.argsort(-avg + 3 * np.eye(len(names)), axis=1)
    neighbors = np.argsort(-chart_sims + 3 * np.eye(len(names)), axis=2)[:, :, :3]
    rows = []
    for i, job in enumerate(names):
        for rank, j in enumerate(order[i], 1):
            votes = int(np.any(neighbors[:, i] == j, axis=1).sum())
            rows.append([job, names[j], rank, avg[i, j], sd[i, j], votes])
    table(
        folder / "neighbors.csv",
        ["职业", "相邻职业", "排名", "平均余弦", "种子间标准差", "进入前三次数"],
        rows,
    )
    if "train_decades_from_1940" in cfg:
        counts = np.asarray(cfg["train_decades_from_1940"])
        # Hellinger 相似度（Bhattacharyya 系数），不输入干支。
        profile = np.sqrt(counts / counts.sum(1, keepdims=True))
        decade = profile @ profile.T
        matrix(folder / "similarity_decades.csv", names, decade.tolist())
        report["chart"]["spearman_with_decades"] = float(
            np.corrcoef(ranks(avg), ranks(decade))[0, 1]
        )
    save_json(folder / "job_space.json", report)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    main = report["chart"]
    lines = [
        "# 职业向量",
        "",
        f"共 {len(names)} 个职业，每个种子 {cfg['dim']} 维。向量仅反映分类任务中的相似性。",
        "",
        f"不同种子间，职业对相似度的平均 Spearman 相关为 {main['seed_spearman']:.3f}。",
        "",
        "## 按轮廓系数选择分组",
        "",
        *["- " + "、".join(g) for g in main["clusters"]],
        "",
        "## 三个最近邻",
        "",
        "|职业|第一|第二|第三|",
        "|---|---|---|---|",
    ]
    for i, job in enumerate(names):
        lines.append(
            f"|{job}|" + "|".join(f"{names[j]} ({avg[i, j]:.3f})" for j in order[i, :3]) + "|"
        )
    lines += ["", "## 测试集表现", "", "|模型|NLL|准确率|宏 F1|", "|---|---:|---:|---:|"]
    for k, v in summary["scores"].items():
        lines.append(f"|{k}|{v['nll']:.5f}|{v['accuracy']:.2%}|{v['macro_f1']:.3f}|")
    lines += ["", "## 同五行减跨五行的平均余弦差与单侧置换检验", ""]
    for k, t in main["wuxing"].items():
        lines.extend([f"{k} 差值 {t['delta']:+.4f}，未校正 p = {t['p']:.4f}。", ""])
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(folder, main)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
