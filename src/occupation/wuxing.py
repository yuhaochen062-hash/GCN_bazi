"""事先指定的民俗归类假设。只合并测试集预测概率，不影响训练和选模。"""

import numpy as np

from .run import paired_delta

# 研究者据多份公开职业表归并，非唯一标准。无明确对应的职业排除。
PRIMARY = {
    "金": ("法律", "工程与软件"),
    "木": ("写作", "教育与科研", "政治与外交"),
    "水": ("足球", "棒球", "篮球", "记者与电视主持"),
    "火": ("演员", "歌手"),
    "土": ("建筑师", "医疗与药学"),
}
ALTERNATIVE = {
    "金": ("工程与软件",),
    "木": ("写作", "教育与科研", "政治与外交", "医疗与药学"),
    "水": ("足球", "棒球", "篮球", "记者与电视主持", "歌手"),
    "火": ("演员",),
    "土": ("建筑师", "法律"),
}


def compare(names, labels, tokens, calendar, graph, mapping, draws=1999):
    # [种子, 样本, 职业]。先在映射覆盖的职业内归一，等权平均各职业的损失差。
    jobs = [job for group in mapping.values() for job in group if job in names]
    group_ids = np.array([i for i, g in enumerate(mapping.values()) for j in g if j in names])
    if len(set(group_ids)) < 5 or len(set(jobs)) != len(jobs):
        raise ValueError("映射必须覆盖五行，且职业不能重叠")
    cols = [names.index(j) for j in jobs]
    mask = np.isin(labels, cols)
    y = np.array([cols.index(i) for i in labels[mask]])
    freq = np.bincount(y, minlength=len(jobs))
    if not freq.all():
        raise ValueError("测试集缺少职业")
    probs = np.stack([calendar, graph]).astype(float)[:, :, mask, :][:, :, :, cols]
    probs /= probs.sum(-1, keepdims=True)
    # 按职业索引缓存组合。在每个真实职业内先对人、种子取平均。
    per_job = [probs[:, :, y == i] for i in range(len(jobs))]
    cache = {}

    def difference(i, ids):
        key = (i, tuple(ids))
        if key not in cache:
            nll = -np.log(per_job[i][..., ids].sum(-1).clip(min=1e-30))
            cache[key] = (nll[1] - nll[0]).mean()
        return cache[key]

    def macro(groups):
        return np.mean([difference(i, np.flatnonzero(groups == g)) for i, g in enumerate(groups)])

    pooled = probs @ np.eye(5)[group_ids]
    nll = -np.log(pooled[:, :, np.arange(len(y)), group_ids[y]].clip(min=1e-30))
    per_person = (nll[1] - nll[0]).mean(axis=0)
    observed = macro(group_ids)
    rng = np.random.default_rng(2701)
    null = np.array([macro(rng.permutation(group_ids)) for _ in range(draws)])
    return {
        "mapping": {k: [j for j in g if j in names] for k, g in mapping.items()},
        "people": len(y),
        "counts": dict(zip(mapping, np.bincount(group_ids[y]).tolist())),
        "calendar_nll": float(nll[0].mean()),
        "graph_nll": float(nll[1].mean()),
        "person_delta": paired_delta(per_person, tokens[mask]),
        "macro_job_delta": float(observed),
        "random_mean": float(null.mean()),
        "random_q025_q975": np.quantile(null, [0.025, 0.975]).tolist(),
        "random_as_good_fraction_plus_one": float((1 + (null <= observed).sum()) / (draws + 1)),
        "draws": draws,
    }


def same_element(rows, names, mapping):
    """描述性统计。年段、月份、地区和性别相同时，日干和职业同五行的比例。"""
    from collections import defaultdict

    from ..analysis.reference import load_reference
    from ..dataset import SYMBOLS

    rules, _, _ = load_reference()
    symbols = {c: e for e, chars in rules["elements"].items() for c in chars}
    jobs = {j: e for e, group in mapping.items() for j in group}
    elements = tuple(mapping)
    strata = defaultdict(lambda: np.zeros((5, 5), dtype=int))
    for r in rows:
        name = names[r.sport]
        if name not in jobs:
            continue
        stem = symbols[SYMBOLS[r.tokens[4]]]
        key = (r.day.year // 10, r.day.month, r.region, r.gender)
        strata[key][elements.index(stem), elements.index(jobs[name])] += 1
    mats = np.stack(list(strata.values()))
    total = mats.sum(axis=0)
    expected = sum(m.sum(0) @ m.sum(1) / m.sum() for m in mats)
    return {
        "order": elements,
        "day_stem_by_job": total.tolist(),
        "n": int(total.sum()),
        "observed": float(np.trace(total) / total.sum()),
        "stratified_expectation": float(expected / total.sum()),
    }
