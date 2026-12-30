"""将三种训练权重下的职业相似度画在同一标尺上。"""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.job_map import color
from src.analysis.figures import INK, JADE, MUTED, SEAL, Canvas
from src.occupation.job_space import ensemble


def draw(folder):
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if cfg["protocol"] != "group":
        raise ValueError("此图针对主划分")
    audit = json.loads((folder / "balance.json").read_text(encoding="utf-8"))
    mass = np.asarray(audit["exact"]["weighted_counts"])
    male = mass[:, 1::3].sum() / mass.sum()
    space = json.loads((folder / "job_space.json").read_text(encoding="utf-8"))
    names = cfg["classes"]
    groups = space["raw"]["clusters"]
    order = [names.index(j) for g in groups for j in g]
    assert len(names) == 19 and sorted(order) == list(range(19))
    s = Canvas(1600, 915)
    s.rect(60, 38, 9, 24, SEAL)
    s.text(86, 60, "GCN   /   职业向量     ·     年代与性别对照", 22, JADE, bold=True)
    s.text(
        1536,
        60,
        f"训练集 {cfg['splits'][0]:,} 人     /     {len(cfg['seeds'])} 个随机种子",
        21,
        MUTED,
        "end",
    )
    s.text(56, 127, "让各职业的出生年代和性别构成更接近，职业关系还稳定吗？", 43, bold=True)
    s.text(
        60,
        176,
        "每格显示两个职业向量的平均余弦相似度。下方数值越接近 1，说明换个随机种子重训后，171 对职业的相似度排名越一致。",
        22,
        MUTED,
    )
    pitch, top = 22, 280
    with np.load(folder / "embeddings.npz") as data:
        for x, key, title in [
            (204, "raw", "原始训练集"),
            (662, "chart", "限制单人权重在 0.2～5"),
            (1120, "exact", "仅用共同人群，严格匹配"),
        ]:
            vals = ensemble(data[key])[1].mean(0)
            s.text(x + 209, 231, title, 26, INK, "middle", True)
            for i, idx in enumerate(order):
                y = top + pitch * i
                s.text(x - 9, y + 16, f"{i + 1:02d}", 15, MUTED, "end")
                s.text(x + pitch * i + 10, top - 9, f"{i + 1:02d}", 15, MUTED, "middle")
                if key == "raw":
                    s.text(159, y + 17, names[idx], 17, INK, "end")
                for j, jdx in enumerate(order):
                    fill = color(vals[idx, jdx]) if i != j else "#bfc4bc"
                    s.rect(x + pitch * j, y, pitch - 1, pitch - 1, fill, 1)
            for b in np.cumsum([len(g) for g in groups])[:-1]:
                s.rect(x, top + b * pitch - 2, pitch * 19, 3, INK)
                s.rect(x + b * pitch - 2, top, 3, pitch * 19, INK)
            s.text(x + 209, 755, f"{space[key]['seed_spearman']:.3f}", 46, JADE, "middle", True)
    s.text(60, 750, "排名稳定性", 23, INK, bold=True)
    s.text(60, 814, "余弦相似度", 21, INK)
    s.text(225, 814, "−1", 19, MUTED, "end")
    for i in range(221):
        s.rect(237 + 1.55 * i, 797, 1.7, 18, color(i / 110 - 1))
    s.text(407, 790, "0", 16, MUTED, "middle")
    s.text(591, 814, "+1", 19, MUTED)
    s.text(
        1538, 814, "三图共用左侧编号。黑线沿用原始分组边界，灰格代表同一职业。", 21, MUTED, "end"
    )
    s.text(
        60,
        872,
        f"严格匹配后，男性占训练总权重的 {male:.1%}（主划分）。排名稳定性衡量重复训练的一致程度，不能用作预测准确率。",
        21,
        SEAL,
    )
    s.save(folder / "balance_map.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    draw(parser.parse_args().folder)
