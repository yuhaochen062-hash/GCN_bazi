import numpy as np
import pytest
import torch

from src.occupation.balance import (
    audit_weights,
    balance_table,
    weight_shuffle,
    weights_for,
)
from src.occupation.models import train_model


def test_bounds_and_mass():
    n = np.array([[120, 1, 0], [0, 2, 20], [1, 50, 35]])
    w = balance_table(n)
    assert np.allclose((n * w).sum(1), n.sum(1))
    assert np.all((w[n > 0] >= 0.2) & (w[n > 0] <= 5))
    assert np.all(w[n == 0] == 0)
    assert np.allclose(balance_table(n, cap=1)[n > 0], 1)
    assert np.allclose(balance_table([[4, 3], [8, 6]]), 1)


def test_exact_uses_only_overlap():
    n = np.array([[12, 2, 0, 3], [5, 7, 33, 0]])
    mass = n * balance_table(n, exact=True)
    p = mass / n.sum(1, keepdims=True)
    assert np.allclose(p[0], p[1])
    assert np.allclose(p.sum(1), 1)
    assert np.all(p[:, 2:] == 0)
    with pytest.raises(ValueError):
        balance_table(np.eye(2), exact=True)


def test_training_only_and_placebo():
    y = torch.tensor([0, 0, 0, 1, 1, 1, 0, 1])
    strata = np.array([0, 0, 1, 0, 1, 1, 1, 0])
    tr = torch.arange(6)
    w = weights_for(y, strata, tr, 2)
    y[6:] = 0
    strata[6:] = 17
    assert torch.equal(w, weights_for(y, strata, tr, 2))
    assert w[6:].sum() == 0
    assert audit_weights(y, tr, strata, w, 2)["mean_pair_tv"] < 1e-6
    p = weight_shuffle(w, y, tr, 1)
    for c in (0, 1):
        assert torch.equal(w[y == c].sort().values, p[y == c].sort().values)


def test_uniform_weights_leave_optimizer_unchanged():
    torch.manual_seed(9)
    x = torch.randn(10, 4)
    y = torch.arange(10) % 2
    parts = torch.arange(10).split((6, 2, 2))

    def run(w):
        torch.manual_seed(41)
        return train_model(
            torch.nn.Linear(4, 2), x, y, parts, torch.zeros(10, 2), 42, 2, weights=w
        )[0]

    assert torch.allclose(run(None), run(torch.ones(10)))
    w = torch.ones(10)
    w[6:] = 100
    assert torch.allclose(run(None), run(w))
    w[0] = 100
    assert not torch.allclose(run(None), run(w))


def test_overlap_ignores_held_out_class_support():
    from scripts.balance_overlap import overlap

    y = torch.tensor([0] * 4 + [1] * 4 + [2] * 4 + [1, 2, 0])
    strata = np.array([10, 11, 13, 14] * 2 + [10, 11, 13, 13] + [10, 14, 0])
    valid, labels, parts = overlap(y, strata, torch.arange(15).split([12, 1, 2]), minimum=1)
    assert valid.tolist() == [0, 1]
    assert labels[13] == -1
    assert [len(p) for p in parts] == [8, 1, 0]


def test_four_cells_equal_mass():
    from scripts.balance_overlap import equalize

    y = torch.tensor([0] * 5 + [1] * 4 + [0])
    s = np.array([10, 10, 11, 13, 14, 10, 11, 13, 14, 14])
    w = equalize(y, s, torch.arange(9))
    assert w[-1] == 0
    for job, count in enumerate([5, 4]):
        for cell in [10, 11, 13, 14]:
            assert w[(y == job) & torch.tensor(s == cell)].sum() == count / 4
