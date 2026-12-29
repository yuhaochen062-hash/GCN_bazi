"""冻结模型后导出训练支持量、关系和历法重建指标。"""

import csv
import json
from itertools import product
from math import isfinite

from ..dataset import POSITIONS, SYMBOLS, classes
from ..predict import example
from .figures import NAMES, demo_card, heatmap, recovery_grid, sensitivity
from .probe import probe_hour


def table(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def matrix(path, names, data):
    table(
        path,
        ["source/target", *names],
        ([name, *row] for name, row in zip(names, data, strict=True)),
    )


def typed(pos):
    sl = classes(pos)
    return range(sl.start, sl.stop)


def export_run(folder, meta, results, stats, model, seen, test_rows, compare=True):
    labels = {}
    if compare:
        from .reference import load_reference

        rules, labels, gods = load_reference()
        (folder / "rules.json").write_text(
            json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for name, mat in labels.items():
            matrix(folder / f"A_traditional_{name}.csv", SYMBOLS, mat)
        table(
            folder / "hyperedges.csv",
            ["relation", "a", "b", "c"],
            (
                [name, *triple]
                for name, triples in rules["hyperedges"].items()
                for triple in triples
            ),
        )
        table(folder / "ten_gods.csv", ["day_stem", "other_stem", "relation"], gods)
    table(
        folder / "frequency.csv",
        ["position", *SYMBOLS],
        ([name, *row] for name, row in zip(POSITIONS, stats.freq.tolist())),
    )
    matrix(folder / "mi_bits.csv", POSITIONS, stats.mi.tolist())
    vectors = model.embedding.symbol.weight.detach()[:22].tolist()
    table(
        folder / "nodes.csv",
        ["symbol", *range(len(vectors[0]))],
        ([name, *row] for name, row in zip(SYMBOLS, vectors)),
    )
    raw = model.relation().detach()
    support = seen.sum((0, 1))
    weights = raw.masked_fill(support == 0, float("nan"))
    matrix(
        folder / "A_calendar.csv",
        SYMBOLS,
        [[w if isfinite(w) else "" for w in row] for row in weights.tolist()],
    )
    matrix(folder / "support.csv", SYMBOLS, support.tolist())
    heatmap(folder / "heatmap.svg", weights.tolist())

    def edges():
        for a, b in product(range(8), repeat=2):
            if a == b:
                continue
            for i, j in product(typed(a), typed(b)):
                n, uses = int(stats.pairs[a, b, i, j]), int(seen[a, b, i, j])
                traditional = "|".join(k for k, mat in labels.items() if mat[i, j])
                yield (
                    meta["task"],
                    SYMBOLS[i],
                    SYMBOLS[j],
                    POSITIONS[a],
                    POSITIONS[b],
                    n,
                    uses,
                    float(raw[i, j]) if uses else "",
                    traditional,
                    "",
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
            "visible_uses",
            "weight",
            "traditional",
            "seed_sd",
            "ablation_delta_nll",
            "uncertainty",
        ],
        edges(),
    )
    test = results["test"]
    card = example(model, test_rows[0], 6, "2004-01-01 00:00")
    demo_card(folder / "question.svg", card, test, meta["task"], reveal=False)
    demo_card(folder / "demo.svg", card, test, meta["task"])
    (folder / "example.json").write_text(
        json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 只看其余七个字，能否补回被遮的一字？",
        "",
        "![测试集首个时刻与模型对比](demo.svg)",
        "",
        (
            f"任务为{'时干专项' if meta['task'] == 'hour' else '八位置轮流重建'}。"
            f"训练、验证、测试时刻数分别为 {', '.join(map(str, meta['sizes'].values()))}。"
            "测试指标按位置等权平均。"
        ),
        "",
        "重复命局数为 " + "，".join(f"{k} {v}" for k, v in meta["overlap"].items()) + "。",
        "",
        "|模型|准确率|平均负对数似然|",
        "|---|---:|---:|",
    ]
    for k, m in test.items():
        lines.append(f"|{NAMES[k]}|{m['acc']:.2%}|{m['nll']:.4f}|")
    lines += [
        "",
        "## 测试集各位置准确率",
        "",
        "|位置|" + "|".join(NAMES.values()) + "|",
        "|---|" + "---:|" * len(NAMES),
    ]
    for pos in test["gcn"]["by_position"]:
        cells = [f"{test[k]['by_position'][pos]['acc']:.2%}" for k in NAMES]
        lines.append("|" + pos + "|" + "|".join(cells) + "|")
    if meta["task"] == "hour":
        changes, groups = probe_hour(model, test_rows, meta["training"]["seed"])
        table(
            folder / "sensitivity.csv",
            ["position", "original_acc", "shuffled_acc", "acc_drop", "repeats"],
            changes,
        )
        table(
            folder / "hour_groups.csv",
            ["day_stem", "hour_branch", "truth", "prediction_mode", "correct", "n"],
            groups,
        )
        sensitivity(folder / "sensitivity.svg", changes)
        recovery_grid(folder / "hour_groups.svg", groups)
        lines += [
            "",
            "## 模型依赖了哪些位置？",
            "",
            "![逐列打乱](sensitivity.svg)",
            "",
            (
                "模型固定后，在测试集内分别打乱每个可见位置，保持答案不动。"
                "按同一种子重复生成三次不同排列。输入可能脱离合法历法组合，只作敏感性检查。"
            ),
            "",
            "|打乱位置|平均准确率|下降（百分点）|",
            "|---|---:|---:|",
        ]
        for name, _, acc, drop, _ in changes:
            lines.append(f"|{name}|{acc:.2%}|{100 * drop:.2f}|")
        lines += [
            "",
            "![合法样本分组](hour_groups.svg)",
            "",
            (
                "另按日干和时支分组，核对未打乱样本的逐行预测。详见 hour_groups.csv。"
                "这只检验已见组合在留出年份的表现，无法判定模型内部采用了哪条公式。"
            ),
        ]
    lines += [
        "",
        "## 关系矩阵",
        "",
        "![门控权重](heatmap.svg)",
        "",
        (
            f"实际可见过的全局有向字对共 {int((support > 0).sum())} / 484。"
            "矩阵按源行、目标列存储。门控用 sigmoid，不加稀疏惩罚。"
            "可见层按六个邻居取加权和后除以 6，第二层使用独立的位置读出通道。"
        ),
        "",
        (
            "edges.csv 按位置配对。support 是遮挡前训练行数，visible_uses 是截至选中轮次的可见次数。"
            "相同字对共享参数，位置行未观测时权重留空。零支持只说明训练网格未出现。"
            "单种子未测稳定性、消融或置信区间，相应列留空。"
        ),
        "",
    ]
    if compare:
        observed = support.numpy() > 0
        lines += [
            "### 训练结束后的传统对照",
            "",
            "对已观测的有向字对各计一次。下表只做描述，不据此选模型或判断因果。",
            "",
            "|规则|可见字对数|组内平均门控|其余可见对平均门控|",
            "|---|---:|---:|---:|",
        ]
        for name, mat in labels.items():
            inside, outside = raw[(mat == 1) & observed], raw[(mat == 0) & observed]
            means = [f"{float(x.mean()):.4f}" if len(x) else "缺失" for x in (inside, outside)]
            lines.append(f"|{name}|{len(inside)}|{means[0]}|{means[1]}|")
    else:
        lines += ["本轮未加载传统规则。"]
    lines += [
        "",
        "## 解释范围",
        "",
        (
            "训练年限较短，年柱类别覆盖有限。按时间外推时，"
            "在本实验的偶数整点上，时干可由日干和时支恢复，其他位置未必存在唯一答案。固定随机图也含可训练层。"
            "这里只验证历法编码的可恢复性，不能推断个人命运或现实事件。"
        ),
        "",
        "运行配置、依赖和指纹见 config.json。逐位置样本量和负对数似然见 metrics.json。",
    ]
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
