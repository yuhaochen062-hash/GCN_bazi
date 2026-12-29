"""独立固定样例与库一致性回归分开保留。"""

from datetime import datetime, timedelta
from random import Random

import pytest
import torch

from src.calendar.julian_day import gregorian_to_jdn
from src.calendar.pillars import bazi_to_string, calculate_bazi
from src.calendar.solar_terms import get_previous_jie, get_solar_terms
from src.calendar.test import calculate_reference_bazi
from src.calendar.test import test_cases as boundaries
from src.dataset import SPLITS, encode_bazi, generate, overlaps


def pillars(text):
    return bazi_to_string(calculate_bazi(datetime.fromisoformat(text)))


def test_fixed_dates():
    # 香港天文台《2024 年年历》日干支及交节时刻（取整至分钟），链接见 README。
    assert gregorian_to_jdn(2000, 1, 1) == 2451545
    assert gregorian_to_jdn(1900, 3, 1) - gregorian_to_jdn(1900, 2, 28) == 1
    assert pillars("2024-01-01")["day"] == "甲子"
    assert pillars("2024-02-29")["day"] == "癸亥"
    assert pillars("2024-03-01")["day"] == "甲子"
    assert pillars("2024-02-04T16:26")["year"] == "癸卯"
    assert pillars("2024-02-04T16:28")["year"] == "甲辰"
    assert pillars("2024-03-05T10:22")["month"] == "丙寅"
    assert pillars("2024-03-05T10:24")["month"] == "丁卯"


@pytest.mark.parametrize(
    "stamp,day,hour",
    [
        ("01T00:59:59", "甲子", "甲子"),
        ("01T01:00:00", "甲子", "乙丑"),
        ("01T03:00:00", "甲子", "丙寅"),
        ("01T22:59:59", "甲子", "乙亥"),
        ("01T23:00:00", "甲子", "丙子"),
        ("02T00:00:00", "乙丑", "丙子"),
    ],
)
def test_midnight_and_hours(stamp, day, hour):
    item = pillars("2024-01-" + stamp)
    assert (item["day"], item["hour"]) == (day, hour)


def test_terms_and_offsets():
    terms = get_solar_terms(2024)
    assert len(terms) == 24 and all(t.year == 2024 for t in terms.values())
    assert terms["冬至"].day == 21
    assert terms["冬至"].month == 12
    # 秒数仅用于 lunar-python 版本回归。
    stamp = datetime.fromisoformat("2024-02-04T08:27:07+00:00")
    assert pillars(stamp.isoformat()) == pillars("2024-02-04T16:27:07")
    assert get_previous_jie(stamp).getName() == "立春"
    assert get_previous_jie(stamp - timedelta(seconds=1)).getName() == "小寒"
    assert pillars("2024-02-04T16:27:06")["month"] == "乙丑"
    assert pillars("2024-02-04T16:27:07")["month"] == "丙寅"
    assert pillars("2024-03-05T10:22:44")["month"] == "丙寅"
    assert pillars("2024-03-05T10:22:45")["month"] == "丁卯"


def test_library_regression():
    rng = Random(42)
    start = datetime(2000, 1, 1)
    n = (datetime(2026, 1, 1) - start).days * 86400
    samples = [start + timedelta(seconds=rng.randrange(n)) for _ in range(100)]
    for dt in boundaries + samples:
        assert bazi_to_string(calculate_bazi(dt)) == calculate_reference_bazi(dt), dt


def test_encoding_and_year_split():
    chart = calculate_bazi(datetime(2024, 1, 1, 12))
    assert encode_bazi(dict(reversed(chart.items()))) == [9, 13, 0, 10, 0, 10, 6, 16]
    splits = {k: generate(*years) for k, years in SPLITS.items()}
    assert list(map(len, splits.values())) == [13152, 4380, 4392]
    assert not any(overlaps(splits).values())
    rows = torch.cat(list(splits.values()))
    assert torch.all((rows[:, ::2] >= 0) & (rows[:, ::2] < 10))
    assert torch.all((rows[:, 1::2] >= 10) & (rows[:, 1::2] < 22))
