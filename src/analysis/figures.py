"""可离线打开的静态 SVG，文字使用查看设备的中文字体。"""

from html import escape
from math import isfinite

from ..dataset import SYMBOLS

NAMES = {
    "prior": "位置频率",
    "conditional": "条件频率",
    "mlp": "无图 MLP",
    "random": "固定随机图",
    "gcn": "可学习图",
}
INK = "#1c3337"
JADE = "#157267"
SEAL = "#af432d"
MUTED = "#506568"
PAPER = "#f7f4ea"


class Canvas:
    def __init__(self, width, height):
        self.items = [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                f'viewBox="0 0 {width} {height}" '
                'font-family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif">'
            )
        ]
        self.rect(0, 0, width, height, PAPER)

    def rect(self, x, y, w, h, color, radius=0):
        self.items.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" rx="{radius}"/>'
        )

    def text(self, x, y, content, size, color=INK, anchor="start", bold=False):
        self.items.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">'
            f"{escape(str(content))}</text>"
        )

    def save(self, path):
        path.write_text("\n".join(self.items + ["</svg>"]), encoding="utf-8")


def heatmap(path, values):
    svg = Canvas(1240, 1100)
    svg.text(60, 68, "干支之间的消息权重", 38, bold=True)
    svg.text(60, 109, "行是消息源，列是接收方。移除同一位置的自环，保留跨位置的同字边。", 21, MUTED)
    for i, char in enumerate(SYMBOLS):
        svg.text(126 + i * 38, 167, char, 22, anchor="middle")
        svg.text(77, 205 + i * 38, char, 22, anchor="middle")
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            rgb = "#dbddd7"
            if isfinite(value):
                target = (21, 114, 103) if value > 0.5 else (175, 67, 45)
                scale = min(1, abs(value - 0.5) / 0.2)
                rgb = "#" + "".join(f"{round(255 + (c - 255) * scale):02x}" for c in target)
            svg.rect(108 + 38 * j, 178 + 38 * i, 36, 36, rgb, 3)
    svg.text(992, 210, "门控值", 25, bold=True)
    for i, (color, label) in enumerate(
        [(JADE, "≥ 0.70"), ("white", "0.50"), (SEAL, "≤ 0.30"), ("#dbddd7", "未观测")]
    ):
        svg.rect(992, 245 + 58 * i, 34, 34, color, 3)
        svg.text(1043, 270 + 58 * i, label, 22)
    svg.text(
        60,
        1066,
        "色阶以初始化值 0.50 为中心。精确值见 A_calendar.csv，权重不代表吉凶或因果。",
        21,
        MUTED,
    )
    svg.save(path)


def demo_card(path, example, scores, task, reveal=True):
    s = Canvas(1600, 900)
    s.rect(68, 55, 14, 32, SEAL)
    s.text(100, 81, "干支图实验    /    GCN BAZI", 26, JADE, bold=True)
    s.text(1530, 81, "2004 年留出测试    ·    UTC+08:00", 23, MUTED, "end")
    s.text(66, 185, "遮住一个字，模型能找回来吗？", 65, bold=True)
    s.rect(70, 225, 1460, 2, "#c6cec5")
    s.text(70, 291, example["time"] + "    ·    遮挡" + example["position"], 25, MUTED)
    for k, col in enumerate("年月日时"):
        x = 70 + 163 * k
        s.text(x + 71, 358, col + "柱", 27, JADE, "middle", True)
        for r in range(2):
            char = example["input"][2 * k + r]
            y = 380 + 139 * r
            s.rect(x, y, 142, 127, SEAL if char == "?" else "#e6e9df", 8)
            s.text(
                x + 71,
                y + 89,
                "？" if char == "?" else char,
                73,
                PAPER if char == "?" else INK,
                "middle",
                True,
            )
    if not reveal:
        s.text(70, 727, "请猜右上角的时干", 33, SEAL, bold=True)
        s.text(805, 353, "模型看得到什么？", 39, bold=True)
        s.text(805, 423, "七个可见的字，以及它们所在的位置。", 30, JADE)
        s.text(805, 521, "它要从十个天干中选一个", 32, bold=True)
        for j, char in enumerate(SYMBOLS[:10]):
            x, y = 805 + (j % 5) * 133, 565 + (j // 5) * 98
            s.rect(x, y, 112, 81, "#e6e9df", 6)
            s.text(x + 56, y + 55, char, 40, anchor="middle", bold=True)
        s.rect(70, 808, 1460, 2, "#c6cec5")
        s.text(70, 862, "公历时刻只供观众核对。模型没有看到时间、样本序号或传统关系表。", 25, MUTED)
        s.save(path)
        return
    s.text(
        70,
        718,
        "图模型预测  " + example["predicted"] + "      历法答案  " + example["truth"],
        34,
        SEAL,
        bold=True,
    )

    def percent(p):
        if p < 0.0005:
            return "<0.1%"
        return ">99.9%" if p > 0.9995 else f"{p:.1%}"

    s.text(
        70,
        767,
        "前三项    " + "     ".join(f"{c} {percent(p)}" for c, p in example["top3"]),
        24,
        MUTED,
    )
    s.text(805, 298, "时干重建准确率" if task == "hour" else "八个位置的平均准确率", 34, bold=True)
    for i, (key, label) in enumerate(NAMES.items()):
        y = 373 + i * 77
        color = JADE if key == "gcn" else "#658685"
        acc = scores[key]["acc"]
        s.text(806, y, label, 24, bold=key == "gcn")
        s.rect(992, y - 21, 402, 23, "#e0e4da", 3)
        s.rect(992, y - 21, 402 * acc, 23, color, 3)
        s.text(1528, y, f"{acc:.2%}", 25, color, "end", True)
    n = scores["gcn"]["by_position"][example["position"]]["n"]
    s.text(805, 759, f"测试样本 {n:,} 个时刻    /    每条横轴为 0 – 100%", 23, MUTED)
    s.rect(70, 808, 1460, 2, "#c6cec5")
    s.text(
        70,
        862,
        "只检验历法编码的可恢复程度。样本来自时间网格，未使用个人经历或命运标签。",
        25,
        MUTED,
    )
    s.save(path)


def sensitivity(path, changes):
    s = Canvas(1600, 900)
    s.rect(68, 55, 14, 32, SEAL)
    s.text(100, 81, "干支图实验    /    时干专项", 26, JADE, bold=True)
    s.text(1530, 81, "2004 年留出测试    ·    单列置换", 23, MUTED, "end")
    s.text(66, 185, "打乱哪一个字，模型最容易出错？", 63, bold=True)
    s.rect(70, 225, 1460, 2, "#c6cec5")
    s.text(
        70, 287, "每次打乱一个位置，其余六个字和答案不变。横条越短，打乱后的准确率越低。", 27, MUTED
    )
    base = changes[0][1]
    s.text(1530, 287, f"原始准确率  {base:.2%}", 26, JADE, "end", True)
    for i, (name, _, acc, drop, _) in enumerate(changes):
        y = 370 + 62 * i
        color = SEAL if drop > 0.1 else JADE
        s.text(72, y, name, 30, bold=True)
        s.rect(208, y - 25, 1130, 27, "#e0e4da", 4)
        s.rect(208, y - 25, 1130 * acc, 27, color, 4)
        s.text(1528, y, f"{acc:.2%}", 30, color, "end", True)
    s.rect(70, 808, 1460, 2, "#c6cec5")
    s.text(
        70,
        862,
        f"每个位置取 {changes[0][4]} 次打乱的均值。打乱可能产生无效组合，结果只反映模型对输入的敏感性。",
        25,
        MUTED,
    )
    s.save(path)


def recovery_grid(path, groups):
    s = Canvas(1600, 900)
    s.rect(68, 55, 14, 32, SEAL)
    s.text(100, 81, "干支图实验    /    时干专项", 26, JADE, bold=True)
    s.text(1530, 81, "2004 年留出测试    ·    未打乱样本", 23, MUTED, "end")
    s.text(66, 175, "按日干和时支排列，模型给出了什么答案？", 55, bold=True)
    s.rect(70, 206, 1460, 2, "#c6cec5")
    s.text(70, 270, "日干", 23, MUTED, bold=True)
    for i, name in enumerate(SYMBOLS[10:]):
        s.text(189 + i * 79, 270, name, 26, MUTED, "middle", True)
    for i, name in enumerate(SYMBOLS[:10]):
        y = 321 + i * 48 + (14 if i >= 5 else 0)
        s.text(96, y, name, 26, INK, "middle", True)
        for j in range(12):
            _, _, _, mode, correct, n = groups[12 * i + j]
            color = "#dbddd7" if not n else (JADE if correct == n else SEAL)
            s.rect(152 + j * 79, y - 31, 74, 43, color, 4)
            s.text(189 + j * 79, y, mode or "–", 26, PAPER if n else MUTED, "middle", True)
    total = sum(n > 0 for *_, n in groups)
    matched = sum(c == n and n > 0 for *_, c, n in groups)
    s.text(1160, 360, f"{matched} / {total}", 54, JADE, bold=True)
    s.text(1160, 412, "组内所有时刻均答对", 27, bold=True)
    s.text(1160, 505, "列为时支，格内为模型", 25, MUTED)
    s.text(1160, 544, "最常预测的时干。", 25, MUTED)
    for i, (label, color) in enumerate(
        [("全对", JADE), ("存在错误", SEAL), ("没有样本", "#dbddd7")]
    ):
        s.rect(1160, 596 + i * 52, 32, 32, color, 4)
        s.text(1211, 622 + i * 52, label, 24)
    s.rect(70, 810, 1460, 2, "#c6cec5")
    s.text(
        70,
        862,
        "比较上下两组对应的行。测试集来自每天 12 个偶数整点，未覆盖 23 点的晚子时。",
        25,
        MUTED,
    )
    s.save(path)
