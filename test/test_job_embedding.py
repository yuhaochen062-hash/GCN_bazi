import numpy as np
import pytest
import torch

from src.occupation.embedding import OccupationEmbedding, train_prior
from src.occupation.job_space import cluster, enrichment, ensemble, ranks
from src.occupation.models import train_model


def test_input_is_chart_only_and_all_jobs_are_scored():
    torch.manual_seed(7)
    x = torch.tensor([[0, 10, 3, 15, 6, 16], [2, 12, 3, 15, 6, 16]])
    model = OccupationEmbedding(19, dim=8)
    scores = model(x)
    assert model.jobs.weight.shape == (19, 8)
    assert scores.shape == (2, 19)
    assert torch.allclose(model.vectors().norm(dim=1), torch.ones(19))
    assert torch.allclose(scores, model.encoder(x) @ model.vectors().T)
    torch.nn.functional.cross_entropy(scores, torch.tensor([1, 2])).backward()
    assert (model.jobs.weight.grad.norm(dim=1) > 0).all()
    assert model.encoder.W.grad.abs().sum() > 0


def test_no_test_labels_used():
    x = torch.randn(10, 4, generator=torch.Generator().manual_seed(40))
    parts = torch.arange(10).split([5, 3, 2])
    y = torch.tensor([0, 0, 1, 1, 1, 0, 1, 0, 1, 0])
    prior = train_prior(y, parts[0], 2)
    assert torch.allclose(prior[0].exp(), torch.tensor([0.4, 0.6]))
    with pytest.raises(ValueError):
        train_prior(y, parts[0], 3)

    def train(target):
        torch.manual_seed(8)
        m = OccupationEmbedding(2, dim=3, date_features=4)
        pred, _ = train_model(m, x, target, parts, prior, 7, 2)
        return m.vectors().detach(), pred

    a = train(y)
    y[parts[2]] = 1 - y[parts[2]]
    b = train(y)
    assert all(torch.equal(u, v) for u, v in zip(a, b, strict=True))


def test_ensemble_geometry_and_clustering():
    v = np.array([[1, 0], [1, 0.01], [-1, 0], [-1, 0.01]], float)
    rotation = np.array([[0, 1], [-1, 0]])
    vec, s = ensemble([v, v @ rotation])
    assert vec.shape == (4, 4)
    assert np.allclose(vec @ vec.T, s.mean(0))
    assert np.allclose(s[0], s[1])
    groups, values = cluster(s.mean(0))
    assert groups == [[0, 1], [2, 3]]
    assert values["2"] > 0.98
    with pytest.raises(ValueError):
        ensemble([v, np.zeros_like(v)])
    assert np.allclose(ranks(np.eye(3)), [2, 2, 2])


def test_permutation_is_label_order_invariant():
    names = list("ABCDEFGH")
    mapping = {"a": names[:4], "b": names[4:]}
    sim = np.kron(np.eye(2), np.ones((4, 4)))
    result = enrichment(sim, names, mapping, draws=999)
    assert result["delta"] == 1 and result["pairs_same"] == 12
    assert result["pairs_other"] == 16 and 0 < result["p"] < 0.1
    assert result == enrichment(sim[::-1, ::-1], names[::-1], mapping, draws=999)
    assert enrichment(np.eye(8), names, mapping, draws=30)["p"] == 1
