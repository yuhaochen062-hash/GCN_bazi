"""使用合成条目验证流程，不联网、不依赖实际人物缓存。"""

from datetime import date, timedelta
from itertools import combinations

import numpy as np
import pytest
import torch

from src.occupation.cohort import Record, chart, clean, load, split, uncertain
from src.occupation.download import COUNTRIES, normalized, query, save
from src.occupation.models import Chart, features, permute
from src.occupation.run import paired_delta, support_by_position


def row(**kwargs):
    base = {
        "person": "Q1",
        "country": "Q17",
        "job": "Q937857",
        "dob": "1980-06-15T00:00:00Z",
        "precision": "11",
        "calendar": "Q1985727",
        "gender": "",
    }
    return {**base, **kwargs}


def test_filter_and_date_precision():
    example = clean([row(), row(job="Q10871364")])
    assert isinstance(example, Record)
    assert len(example.tokens) == 6 and example.sport == 1 and example.gender == 0
    assert clean([row(precision="9")]) == "precision_or_calendar"
    assert clean([row(calendar="Q1985786")]) == "precision_or_calendar"
    assert clean([row(dob="1980-02-01")]) == "month_start"
    assert clean([row(), row(dob="1980-06-16")]) == "multiple_dates"
    assert clean([row(), row(job="Q33999")]) == "ambiguous_job"
    assert clean([row(), row(country="Q148")]) == "multiple_regions"
    assert all(clean([row(dob=t.isoformat())]) == "near_jie" for t in uncertain(1980) if t.day != 1)


def test_file_fingerprint_and_deduplication(tmp_path):
    for i, c in enumerate(COUNTRIES):
        data = [normalized(row(person=f"Q{i + 1}", job=job), c) for job in ["Q177220", "Q33999"]]
        save(tmp_path, c, data)
    records, summary = load(tmp_path)
    assert len(records) == summary["people"] == 4 and summary["rows"] == 8
    assert "Q148" in query("Q148")
    (tmp_path / "Q17.csv").write_text("changed")
    with pytest.raises(ValueError):
        load(tmp_path)


@pytest.mark.parametrize("protocol", ["group", "time", "external"])
def test_chart_isolation(protocol):
    rows = []
    for year in range(1940, 2000):
        for j in range(12):
            d = date(year, 5, 10) + timedelta(days=j)
            for y in (0, 1):
                rows.append(Record(d, "Q17", 0, chart(d), y))
                if j == 1:
                    rows.append(Record(d, "Q148", 0, chart(d), y))
    groups = split(rows, protocol)
    keys = [{rows[i].tokens for i in g} for g in groups]
    assert all(not a & b for a, b in combinations(keys, 2))
    if protocol == "external":
        assert all(rows[i].region == "Q148" for i in groups[2])
        assert all(rows[i].region != "Q148" for i in groups[0] + groups[1])
    if protocol == "time":
        assert all(rows[i].day.year >= 1990 for i in groups[2])


def test_graph_and_controls():
    torch.manual_seed(43)
    samples = [
        Record(date(1981, 7, k), "Q17", 1, chart(date(1981, 7, k)), k % 2) for k in range(1, 21)
    ]
    bg, calendar, tokens, y = features(samples)
    assert calendar.shape[1] > bg.shape[1] and tokens.shape == (20, 6)
    values = permute(samples, torch.arange(15), y, 42)
    assert torch.equal(values[15:], y[15:]) and values[:15].sum() == y[:15].sum()
    assert support_by_position(tokens).sum() == 20 * 30
    m = Chart("learned", 42)
    m(tokens).sum().backward()
    assert m.W.grad.shape == (22, 22) and m.W.grad.count_nonzero() > 0
    assert torch.isfinite(m.W.grad).all()
    assert Chart("random", 42).gates().sum() == Chart("traditional", 42).gates().sum()
    d = paired_delta(np.zeros(20), tokens.numpy())
    assert d["ci95"] == [0.0, 0.0]


def test_rank_and_precision_with_ties():
    from scripts.compare_gates import ap, ranks

    scores = np.array([3.0, 2.0, 2.0, 0.0])
    np.testing.assert_allclose(ranks(scores), [4, 2.5, 2.5, 1])
    assert ap(scores, np.array([1, 0, 1, 0])) == pytest.approx((1 + 2 / 3) / 2)
    assert ap(np.ones(4), np.array([0, 0, 0, 1])) == pytest.approx(0.25)


def test_counts_exclude_private_fields(tmp_path):
    import csv

    from scripts.occupation_counts import export

    d = date(1990, 6, 15)
    rows = [Record(d, "Q17", 2, chart(d), x) for x in [0, 1, 1]]
    stats = export(rows, tmp_path)
    assert stats["mixed"] == 1 and stats["people_in_mixed"] == 3
    with (tmp_path / "chart_counts.csv").open(encoding="utf-8-sig") as f:
        header, row = csv.reader(f)
    assert len(header) == 9 and row[6:8] == ["1", "2"] and d.isoformat() not in row


def test_offset_is_used_for_terms_not_day():
    from scripts.audit_ogdb import chart as local_chart
    from scripts.audit_ogdb import parse_stamp
    from src.calendar.pillars import calculate_day_pillar

    assert parse_stamp("1999-12-31") is None
    assert parse_stamp("1999-02-30 12:00") is None
    t = parse_stamp("1999-12-31 23:30")
    values = local_chart(t, t - timedelta(hours=1))
    assert values[2] == calculate_day_pillar(1999, 12, 31)
    assert values[3][1] == 0
