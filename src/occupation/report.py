"""只写分组统计与关系矩阵。"""

from itertools import product

import numpy as np

from ..analysis.export import matrix, table, typed
from ..analysis.figures import heatmap
from ..analysis.reference import load_reference
from ..dataset import POSITIONS, SYMBOLS

NAMES = {
    "background": "年代、国籍与性别字段",
    "calendar": "背景＋公历周期",
    "mlp": "公历基线＋三柱 MLP",
    "traditional": "公历基线＋传统固定图",
    "random": "公历基线＋置换固定图",
    "learned": "公历基线＋学习图",
    "shuffle": "公历基线＋训练标签置乱的图",
}


def export_graph(folder, cfg, mats, counts):
    _, labels, _ = load_reference()
    support = counts.sum((0, 1))
    mean = mats.mean(0)
    std = mats.std(0, ddof=1) if len(mats) > 1 else None
    matrix(
        folder / "A_real.csv",
        SYMBOLS,
        [[v if n else "" for v, n in zip(row, nn)] for row, nn in zip(mean, support)],
    )
    matrix(folder / "support.csv", SYMBOLS, support.tolist())
    heatmap(folder / "heatmap.svg", np.where(support, mean, np.nan))

    def edges():
        for a, b in product(range(6), repeat=2):
            if a == b:
                continue
            for i, j in product(typed(a), typed(b)):
                n = counts[a, b, i, j]
                names = "|".join(k for k, v in labels.items() if v[i, j])
                yield (
                    cfg["task"],
                    SYMBOLS[i],
                    SYMBOLS[j],
                    POSITIONS[a],
                    POSITIONS[b],
                    n,
                    mean[i, j] if n else "",
                    std[i, j] if n and std is not None else "",
                    names,
                    "",
                    "",
                )

    table(
        folder / "edges.csv",
        [
            "task",
            "source",
            "target",
            "src_position",
            "dst_position",
            "support",
            "weight",
            "seed_sd",
            "traditional",
            "ablation_delta_nll",
            "uncertainty",
        ],
        edges(),
    )


def export(folder, cfg, audit, summary, mats, counts):
    export_graph(folder, cfg, mats, counts)
    lines = [
        "# 三柱是否改善职业分类？",
        "",
        (
            "数据来自 [Wikidata](https://www.wikidata.org/) 的公开结构化记录（CC0）。"
            "任务限定为足球或棒球运动员与演员或歌手两组。仅用于群体比较，不能推到一般人口。"
        ),
        "",
        f"筛选后 {audit['retained']:,} 个条目，{audit['charts']:,} 种三柱组合。"
        f"划分方式为 {cfg['protocol']}，训练、验证、测试人数依次为 "
        + "、".join(str(s["n"]) for s in cfg["splits"])
        + "。",
        "",
        "|模型|准确率|平均 NLL|相对公历基线的 NLL 变化|95% 区间|",
        "|---|---:|---:|---:|---:|",
    ]
    for k, row in summary.items():
        delta = row["vs_calendar"]
        lo, hi = delta["ci95"]
        lines.append(
            f"|{NAMES[k]}|{row['accuracy']:.2%}|{row['nll']:.5f}|{delta['mean']:+.5f}|[{lo:+.5f}, {hi:+.5f}]|"
        )
    lines += [
        "",
        (
            f"以负对数似然（NLL）为主，越低越好。先取 {len(mats)} 个种子的每例损失均值，再按三柱组合做 1,000 次配对重采样。"
            "区间不包含重训或跨数据库的不确定性，未作多重校正。只有增量模型的训练标签参与置乱，公历基线保持冻结。"
        ),
        "",
        "![六节点图的全局门控](heatmap.svg)",
        "",
        (
            "矩阵按消息源所在行、目标所在列排列，灰色表示未见。边表支持量按位置对计算，权重跨位置共享。"
            "跨种子样本标准差见 seed_sd。尚未测量单边消融与边级置信区间，对应列留空。"
            "训练所得门控不能直接解释为传统关系、人生预测或因果关系。"
        ),
    ]
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
