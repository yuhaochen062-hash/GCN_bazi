"""公历转四柱。无时区时间按 UTC+8 解释，带时区时间先换算。"""

from datetime import datetime

if __package__:
    from .julian_day import gregorian_to_jdn
    from .solar_terms import get_solar_term, local_time
else:  # 兼容从仓库直接运行 src/calendar/test.py
    from julian_day import gregorian_to_jdn
    from solar_terms import get_solar_term, local_time

Tiangan = list("甲乙丙丁戊己庚辛壬癸")
Dizhi = list("子丑寅卯辰巳午未申酉戌亥")
JIE = [
    "立春",
    "惊蛰",
    "清明",
    "立夏",
    "芒种",
    "小暑",
    "立秋",
    "白露",
    "寒露",
    "立冬",
    "大雪",
    "小寒",
]


def generate_ganzhi_cycle(index):
    return index % 10, index % 12


def calculate_day_pillar(year, month, day):
    # 2024-01-01 甲子
    return generate_ganzhi_cycle(gregorian_to_jdn(year, month, day) - 2460311)


def calculate_hour_pillar(year, month, day, hour):
    if not 0 <= hour < 24:
        raise ValueError("hour must be in 0..23")
    stem, _ = calculate_day_pillar(year, month, day)
    # 23 点按次日日干起子时，日柱本身到零点才更换。
    branch = ((hour + 1) // 2) % 12
    return (2 * (stem + int(hour == 23)) + branch) % 10, branch


def calculate_year_pillar(birth_time: datetime) -> tuple[int, int]:
    dt = local_time(birth_time)
    year = dt.year - int(dt < get_solar_term(dt.year, "立春"))
    return generate_ganzhi_cycle(year - 1984)


def calculate_month_pillar(birth_time: datetime) -> tuple[int, int]:
    dt = local_time(birth_time)
    stem, _ = calculate_year_pillar(dt)
    # 1 月小寒之前仍是上年大雪所在的子月。
    index = 10
    for i in (11, *range(11)):
        if dt < get_solar_term(dt.year, JIE[i]):
            break
        index = i
    return (2 * stem + 2 + index) % 10, (index + 2) % 12


def calculate_bazi(birth_time: datetime) -> dict[str, tuple[int, int]]:
    dt = local_time(birth_time)
    return {
        "year": calculate_year_pillar(dt),
        "month": calculate_month_pillar(dt),
        "day": calculate_day_pillar(dt.year, dt.month, dt.day),
        "hour": calculate_hour_pillar(dt.year, dt.month, dt.day, dt.hour),
    }


def bazi_to_string(bazi: dict[str, tuple[int, int]]) -> dict[str, str]:
    return {name: Tiangan[g] + Dizhi[z] for name, (g, z) in bazi.items()}


if __name__ == "__main__":
    print(bazi_to_string(calculate_bazi(datetime(2024, 1, 1, 12))))
