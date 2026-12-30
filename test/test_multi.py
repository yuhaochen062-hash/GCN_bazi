from collections import Counter

import numpy as np
import pytest
import torch

from src.occupation.cohort import clean
from src.occupation.download import COUNTRIES
from src.occupation.expand import GROUPS, JOBS, plan
from src.occupation.models import fit
from src.occupation.multi import score
from src.occupation.wuxing import ALTERNATIVE, PRIMARY, compare


def test_query_coverage():
    assert len(JOBS) == sum(map(len, GROUPS.values()))
    for c in COUNTRIES:
        coverage = Counter(job for _, region, jobs in plan() if region == c for job in jobs)
        assert coverage == Counter(list(JOBS))


def test_single_class_per_person():
    row = {
        "dob": "1980-06-15",
        "precision": "11",
        "calendar": "Q1985727",
        "country": "Q17",
        "gender": "",
    }
    actor = dict(row, job="Q33999")
    assert clean([actor, dict(row, job="Q10800557")], job_map=JOBS).sport == JOBS["Q33999"]
    assert clean([actor, dict(row, job="Q177220")], job_map=JOBS) == "ambiguous_job"


def test_multiclass_heads():
    x = torch.tensor([[0, 10, 3, 15, 6, 16]] * 12)
    y = torch.arange(12) % 3
    parts = torch.arange(12).split([6, 3, 3])
    base = torch.zeros(12, 3)
    out, _, _ = fit("calendar", x.float(), y, parts, base, 42, 1)
    pred, g, _ = fit("learned", x, y, parts, out, 42, 1)
    assert pred.shape == (12, 3) and g.shape == (22, 22)
    stats, _ = score(base, y)
    assert stats["balanced_accuracy"] == pytest.approx(1 / 3)
    assert stats["macro_f1"] == pytest.approx(1 / 6)
    assert stats["nll"] == pytest.approx(np.log(3))


@pytest.mark.parametrize("mapping", [PRIMARY, ALTERNATIVE])
def test_five_group_pooling(mapping):
    jobs = [j for g in mapping.values() for j in g]
    assert set(jobs) == {j for g in PRIMARY.values() for j in g}
    assert set(jobs) <= set(GROUPS)
    k = len(jobs)
    y = np.arange(k + 1)
    p = np.ones((2, k + 1, k + 1)) / (k + 1)
    q = np.tile(np.eye(k + 1), (2, 1, 1))
    args = (jobs + ["无归属"], y, y)
    test = compare(*args, p, q, mapping, draws=50)
    assert test["people"] == k
    assert test["graph_nll"] == 0
    expected = -sum(len(g) * np.log(len(g) / k) for g in mapping.values()) / k
    assert test["calendar_nll"] == pytest.approx(expected)
    assert test["macro_job_delta"] == pytest.approx(-expected)
    assert compare(*args, p, p, mapping, draws=50)["random_as_good_fraction_plus_one"] == 1


def test_same_element_uses_day_stem_and_strata():
    from datetime import date

    from src.occupation.cohort import Record
    from src.occupation.wuxing import same_element

    # 甲对应木，丙对应火。同层两人均匹配，随机匹配期望为 1/2。
    records = [Record(date(1990, 5, 12), "Q17", 0, (9, 13, 1, 10, 2 * i, 10), i) for i in (0, 1)]
    result = same_element(records, ["写作", "演员"], PRIMARY)
    assert result["observed"] == 1
    assert result["stratified_expectation"] == 0.5


def test_counts_offline(tmp_path):
    from datetime import date

    from scripts.multi_counts import read_counts
    from src.occupation.cohort import Record, split
    from src.occupation.multi import counts_table

    rows = [
        Record(date(1975, 5, 20), "Q17", 0, (i % 10, 10 + i % 12, 2, 12, 0, 10), j)
        for i in range(60)
        for j in range(len(GROUPS))
    ]
    parts = [torch.tensor(p) for p in split(rows, "group", classes=len(GROUPS))]
    counts_table(tmp_path, parts, rows)
    path = tmp_path / "chart_counts_multi.csv"
    x, y, indices = read_counts(path)
    assert len(x) == len(rows) and torch.bincount(y).tolist() == [60] * len(GROUPS)
    assert list(map(len, indices)) == list(map(len, parts))
    path.write_text(
        path.read_text(encoding="utf-8-sig").replace("train", "test", 1), encoding="utf-8-sig"
    )
    with pytest.raises(ValueError):
        read_counts(path)
