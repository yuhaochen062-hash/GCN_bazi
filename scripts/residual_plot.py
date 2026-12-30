"""展示三柱修正相对各对照的配对损失差。"""

import argparse
import json
from pathlib import Path

from src.analysis.figures import INK, JADE, MUTED, SEAL, Canvas

LABELS = {
    "base": "仅背景与公历",
    "shift": "按职业统一修正",
    "shuffle": "层内打乱三柱",
    "date": "再次用公历修正",
    "mlp": "三柱无图模型",
    "traditional": "传统固定图",
    "random": "置换固定图",
}


def draw(folder):
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if not cfg.get("complete") or cfg["task"] != "occupation_crossfit":
        raise ValueError("需要已完成的职业交叉拟合结果")
    results = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    space = json.loads((folder / "job_space.json").read_text(encoding="utf-8"))
    d = results["chart_minus"]
    width = max(abs(v) for row in d.values() for v in row["ci95"] + [row["mean"]])
    scale = 313 / max(width, 1e-10)
    name = {"group": "按三柱分组", "external": "国籍留出", "time1980": "出生年代留出"}[
        cfg["protocol"]
    ]
    s = Canvas(1540, 965)
    s.rect(60, 40, 9, 25, SEAL)
    s.text(87, 62, "GCN   /   职业预测     ·     五折交叉拟合", 23, JADE, bold=True)
    s.text(
        1480,
        62,
        f"{name}     /     测试 {cfg['splits'][2]:,} 人     /     {len(cfg['seeds'])} 个随机种子",
        22,
        MUTED,
        "end",
    )
    s.text(57, 135, "知道出生日期、性别和国籍后，加入三柱能否更准确地预测职业？", 41, bold=True)
    s.text(
        60,
        189,
        "图中显示三柱学习图减去各对照的测试损失。圆点是平均差值，横线是按相同三柱分组重抽样得到的 95% 区间。",
        23,
        MUTED,
    )
    s.text(60, 264, "对照方案", 23, bold=True)
    s.text(350, 264, "←  三柱学习图更好", 22, JADE, bold=True)
    s.text(965, 264, "对照更好  →", 22, SEAL, "end", True)
    s.text(650, 264, "0", 21, MUTED, "middle")
    s.text(1120, 264, "NLL 差值", 22, INK, "end", True)
    s.text(1468, 264, "95% 区间", 22, INK, "end", True)
    for i in range(0, len(d), 2):
        s.rect(42, 290 + i * 61, 1450, 59, "#edeade", 5)
    s.rect(649, 278, 2, 444, "#8c9992")
    for i, (key, label) in enumerate(LABELS.items()):
        y = 320 + i * 61
        lo, hi = d[key]["ci95"]
        diff = d[key]["mean"]
        color = JADE if hi < 0 else SEAL if lo > 0 else INK
        s.text(60, y + 8, label, 23, INK, bold=i == 0)
        s.rect(650 + lo * scale, y - 2, (hi - lo) * scale, 4, color)
        for value in (lo, hi):
            s.rect(648 + value * scale, y - 8, 4, 16, color)
        s.rect(641 + diff * scale, y - 9, 18, 18, color, 9)
        s.text(1120, y + 8, f"{diff:+.6f}", 23, color, "end", True)
        s.text(1468, y + 8, f"[{lo:+.6f},  {hi:+.6f}]", 22, color, "end")
    s.text(60, 778, "职业向量的排名稳定性", 27, bold=True)
    s.text(60, 825, "比较 171 对职业的相似度排名，越接近 1 越稳定。", 21, MUTED)
    for x, key, txt in [(871, "chart", "真实三柱"), (1260, "shuffle", "层内打乱三柱")]:
        s.text(x, 775, txt, 21, MUTED, "middle")
        s.text(x, 830, f"{space[key]['seed_spearman']:.3f}", 41, JADE, "middle", True)
    s.rect(60, 870, 1420, 1, "#bec4bb")
    s.text(
        60,
        919,
        "层内打乱只交换训练集中出生年份、性别和国籍相同的人的三柱。测试对象保持不变。区间跨过零时，差异方向仍不确定。",
        21,
        MUTED,
    )
    s.save(folder / "residual.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    draw(parser.parse_args().folder)
