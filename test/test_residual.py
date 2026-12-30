from datetime import date

import numpy as np
import pytest
import torch

from src.occupation.cohort import Record
from src.occupation.residual import crossfit, inner_folds, shuffle_charts, summarize


def test_grouped_crossfit_excludes_each_chart():
    tokens = torch.arange(48).repeat_interleave(2).reshape(-1, 1)
    train = torch.arange(96)
    folds = inner_folds(tokens, train)
    assert torch.equal(torch.cat([va for _, va in folds]).sort().values, train)
    for fit, val in folds:
        assert not torch.isin(tokens[fit], tokens[val]).any()
        assert len(fit) + len(val) == len(train)
    with pytest.raises(ValueError):
        inner_folds(torch.zeros_like(tokens), train)


def test_target_cannot_affect_own_offset():
    x = torch.randn(32, 4)
    y = torch.arange(32) % 2
    held = torch.arange(28, 32)
    a, b = torch.arange(14), torch.arange(14, 28)
    folds = [(a, b), (b, a)]
    z = crossfit(x, y, folds, held, 2, 43)
    assert not z.requires_grad
    y[held] = 1 - y[held]
    assert torch.equal(z, crossfit(x, y, folds, held, 2, 43))
    y[a] = 1 - y[a]
    assert torch.equal(z[a], crossfit(x, y, folds, held, 2, 43)[a])


def test_stratum_and_outer_split_preserved():
    rows = [
        Record(date(1970 + i // 16, 1, 1), str(i // 8 % 2), i // 4 % 2, (i,), 0) for i in range(36)
    ]
    tokens = torch.arange(len(rows))[:, None]
    result = shuffle_charts(rows, tokens, torch.arange(32), 43)
    assert torch.equal(tokens[32:], result[32:])
    assert not torch.equal(tokens, result)
    for i in range(0, 32, 4):
        assert torch.equal(result[i : i + 4].sort(dim=0).values, tokens[i : i + 4])


def test_delta_sign_and_pairing():
    losses = {"base": [[2, 3, 2], [4, 5, 4]], "chart": [[1, 2, 1], [3, 4, 3]]}
    scores = {"nll": 1, "accuracy": 0, "macro_f1": 0, "balanced_accuracy": 0}
    out = summarize({"42": {name: scores for name in losses}}, losses, np.array([[0], [0], [1]]))
    assert out["chart_minus"]["base"]["ci95"] == [-1, -1]


def test_matched_init_preserves_pairing():
    from scripts.residual_checks import holm, paired_checks
    from src.occupation.expand import GROUPS

    initial = np.random.default_rng(13).normal(size=(5, len(GROUPS), 8))
    out = paired_checks(dict.fromkeys(["init", "chart", "shuffle"], initial), list(GROUPS))
    assert out["rank_correlations"]["init"]["matched_seed"] == pytest.approx(1)
    assert out["enrichment"]["init"]["primary"]["delta"] == 0
    assert out["enrichment"]["shuffle"]["alternative"]["p"] == 1
    rows = [{"p": x} for x in (0.02, 0.01, 0.6)]
    holm(rows)
    assert [row["holm_p"] for row in rows] == pytest.approx([0.04, 0.03, 0.6])
