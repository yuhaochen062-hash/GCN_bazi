"""验证隔离、统一校正与离线三柱表的可复现性。"""

import csv
from datetime import date, timedelta
from itertools import combinations

import pytest
import torch

from scripts.chart_only import from_counts, from_records
from scripts.occupation_counts import export
from src.occupation.cohort import Record, chart, clean, split
from src.occupation.increment import average_shift, extended_features
from src.occupation.models import features


def sample():
    rows = []
    for year in [1941, 1970, 1993, 2001]:
        for i in range(60):
            d = date(year, 5, 1) + timedelta(days=i)
            for label in (1, 0, 1):
                rows.append(Record(d, "Q17", 1, chart(d), label))
    return rows


def test_forward_does_not_reuse_charts():
    records = sample()
    parts = split(records, "forward")
    groups = [{records[i].tokens for i in group} for group in parts]
    assert all(not a & b for a, b in combinations(groups, 2))
    assert all(records[i].day.year < 1990 for i in parts[0])
    assert all(1990 <= records[i].day.year < 2000 for i in parts[1])
    assert all(records[i].day.year >= 2000 for i in parts[2])
    data = {
        "dob": "2001-03-12",
        "country": "Q17",
        "calendar": "Q1985727",
        "precision": "11",
        "gender": "",
        "job": "Q33999",
    }
    assert clean([data]) == "year_range"
    assert isinstance(clean([data], last_year=2004), Record)


def test_shift_uses_only_train_and_preserves_order():
    tr = torch.tensor([0, 2])
    base = torch.tensor([-0.25, 1.0, 0.50, 4.00])
    aug = base + torch.tensor([1.0, 0.0, 2.0, 3.0])
    shifted = average_shift(base, aug, tr)
    aug[1] = -10000
    aug[3] = 4000
    torch.testing.assert_close(shifted, base + 1.5)
    torch.testing.assert_close(shifted, average_shift(base, aug, tr))
    assert torch.equal(shifted.argsort(), base.argsort())


def test_fine_features_ignore_labels_and_chart():
    a = sample()[0]
    b = a._replace(sport=1 - a.sport, tokens=(1, 11, 3, 13, 5, 15))
    _, cal, _, _ = features([a, b])
    fine = extended_features([a, b], cal)
    assert fine.shape[1] == cal.shape[1] + 46
    torch.testing.assert_close(fine[0], fine[1])


def test_counts_exactly_reconstruct_training_groups(tmp_path):
    recs = sample()
    export(recs, tmp_path)
    path = tmp_path / "chart_counts.csv"
    x, y, idx = from_counts(path)
    a, b, parts, dates = from_records(recs)
    assert torch.equal(x, a) and torch.equal(y, b)
    assert all(torch.equal(m, n) for m, n in zip(idx, parts))
    altered = [r._replace(region="Q148", gender=2) for r in recs]
    assert torch.equal(dates, from_records(altered)[-1])
    with path.open(encoding="utf-8-sig") as f:
        data = list(csv.reader(f))
    data[1][-1] = "invalid"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(data)
    with pytest.raises(ValueError):
        from_counts(path)
