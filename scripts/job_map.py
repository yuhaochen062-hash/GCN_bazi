"""从已验证的职业空间结果生成可缩放的对照图。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.analysis.figures import INK, JADE, MUTED, SEAL, Canvas


def color(r):
    base = np.array([247, 245, 235])
    end = np.array([12, 100, 91]) if r >= 0 else np.array([189, 70, 44])
    rgb = np.rint(base + (end - base) * min(1, abs(r))).astype(int)
    return "#" + "".join(f"{v:02x}" for v in rgb)


def draw(folder):
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    space = json.loads((folder / "job_space.json").read_text(encoding="utf-8"))
    names = cfg["classes"]
    groups = space["chart"]["clusters"]
    order = [names.index(j) for g in groups for j in g]
    s = Canvas(1600, 1000)
    s.rect(64, 47, 10, 24, SEAL)
    s.text(91, 69, "GCN   /   职业向量      ·      19 个职业组", 23, JADE, bold=True)
    s.text(
        1531,
        68,
        f"训练集 {cfg['splits'][0]:,} 人     /     {len(cfg['seeds'])} 次训练均值",
        22,
        MUTED,
        "end",
    )
    s.text(61, 139, "打乱同一人群内的职业标签，职业关系还在吗？", 49, bold=True)
    rho = space["stratified"]["spearman_with_chart"]
    s.text(
        65,
        193,
        f"按出生十年、国籍和性别分层，只在层内打乱训练标签。两图的 171 对职业相似度排名相关系数为 {rho:.3f}。",
        25,
        MUTED,
    )
    pitch = 30
    top = 320
    for x, key, title in [(302, "chart", "原始职业标签"), (941, "stratified", "分层打乱后")]:
        with (folder / f"similarity_{key}.csv").open(encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            assert next(reader)[1:] == names
            vals = np.array([row[1:] for row in reader], float)
        s.text(x + 284, 258, title, 29, INK, "middle", True)
        for i, idx in enumerate(order):
            y = top + pitch * i
            s.text(x - 12, y + 22, f"{i + 1:02d}", 17, MUTED, "end")
            s.text(x + pitch * i + 14, top - 12, f"{i + 1:02d}", 17, MUTED, "middle")
            if key == "chart":
                s.text(236, y + 22, names[idx], 20, INK, "end")
            for j, jdx in enumerate(order):
                s.rect(
                    x + pitch * j,
                    y,
                    pitch - 1,
                    pitch - 1,
                    color(vals[idx, jdx]) if i != j else "#bfc4bc",
                    2,
                )
        for b in np.cumsum([len(g) for g in groups])[:-1]:
            s.rect(x, top + b * pitch - 2, pitch * 19, 3, INK)
            s.rect(x + b * pitch - 2, top, 3, pitch * 19, INK)
    s.text(65, 952, "余弦相似度", 22, INK)
    s.text(247, 952, "−1", 20, MUTED, "end")
    for i in range(221):
        s.rect(260 + 1.55 * i, 935, 1.7, 18, color(i / 110 - 1))
    s.text(430, 926, "0", 17, MUTED, "middle")
    s.text(613, 952, "+1", 20, MUTED)
    s.text(
        1530, 952, "行列按同一编号排列。黑线为左图的聚类边界，灰格为职业自身。", 21, MUTED, "end"
    )
    s.save(folder / "job_map.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    draw(parser.parse_args().folder)
