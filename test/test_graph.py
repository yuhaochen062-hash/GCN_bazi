import pytest
import torch
from torch.nn.functional import cross_entropy

from src.dataset import MASK, mask_batch
from src.models.gcn import BaziEmbedding, MaskedModel, RelationMatrix, aggregate
from src.statistical.baseline import Frequency

SAMPLES = torch.tensor([[9, 13, 0, 10, 0, 10, 6, 16], [0, 14, 2, 12, 4, 20, 9, 21]])


def test_repeated_symbols_and_gradient():
    embedding = BaziEmbedding(64)(SAMPLES)
    assert embedding.shape == (2, 8, 64)
    assert not torch.equal(embedding[0, 2], embedding[0, 4])
    relation = RelationMatrix()
    graph = relation.adjacency(SAMPLES[:1])
    assert relation().shape == (22, 22)
    assert graph.count_nonzero() == 56
    assert graph[0, 2, 2] == 0 and graph[0, 2, 4] == 0.5
    assert graph.sum().item() == 28
    graph.sum().backward()
    assert relation.W.grad.count_nonzero() == 32
    assert relation.W.grad[9, 0] == 0.5
    assert relation.W.grad[1, 2] == 0


def test_direction_and_synchronous_messages():
    relation = RelationMatrix(learnable=False, seed=42)
    x, _ = mask_batch(SAMPLES, torch.tensor([6, 3]))
    edges = relation.adjacency(x)
    assert edges.count_nonzero() == 2 * 7 * 6
    assert edges[0, 0, 1] == relation()[9, 13]
    assert edges[0, 0, 1] != edges[0, 1, 0]
    h = torch.arange(48).reshape(2, 8, 3).float()
    expected = torch.zeros_like(h)
    for i in range(8):
        for j in range(8):
            expected[:, j] += h[:, i] * edges[:, i, j, None] / 6
    torch.testing.assert_close(aggregate(h, edges), expected)


@pytest.mark.parametrize("kind", ["mlp", "random", "gcn"])
def test_no_answer_leakage(kind):
    model = MaskedModel(kind).eval()
    for i in range(8):
        pos = torch.tensor([i, i])
        changed = SAMPLES.clone()
        changed[:, i] = (changed[:, i] - 10 * (i % 2) + 1) % (12 if i % 2 else 10) + 10 * (i % 2)
        x, y = mask_batch(SAMPLES, pos)
        other, labels = mask_batch(changed, pos)
        assert torch.equal(x, other) and torch.all(labels != y)
        if kind != "mlp":
            edges = model.relation.adjacency(x)
            assert torch.equal(edges, model.relation.adjacency(other))
            assert not edges[:, i, :].any() and not edges[:, :, i].any()
        assert torch.equal(model(x), model(other))
    with pytest.raises(ValueError):
        model(SAMPLES)
    with pytest.raises(ValueError):
        model(torch.full_like(SAMPLES, MASK))


def test_gradient_and_batch_independence():
    torch.manual_seed(42)
    model = MaskedModel("gcn")
    x, y = mask_batch(SAMPLES, torch.tensor([6, 7]))
    logits = model(x)
    probs = logits.softmax(1)
    assert logits.shape == (2, 12)
    assert torch.all(probs[0, 10:] == 0) and torch.all(probs[1, 10:] > 0)
    torch.testing.assert_close(probs.sum(1), torch.ones(2))
    loss = cross_entropy(logits, y)
    assert loss.isfinite()
    loss.backward()
    for param in (model.relation.W, model.embedding.symbol.weight, model.embedding.position.weight):
        assert param.grad.isfinite().all() and param.grad.count_nonzero() > 0
    batch_grad = model.relation.W.grad.clone()
    model.zero_grad()
    for i in range(2):
        single = model(x[i : i + 1])
        torch.testing.assert_close(single, logits[i : i + 1])
        (cross_entropy(single, y[i : i + 1]) / 2).backward()
    torch.testing.assert_close(batch_grad, model.relation.W.grad)


def test_frequencies_and_unobserved_context():
    stats = Frequency(SAMPLES)
    assert stats.freq.sum(dim=1).tolist() == [2] * 8
    assert stats.pairs[2, 4, 0, 0] == 1
    assert stats.pairs[2, 2].count_nonzero() == 0
    assert stats.mi[2, 4] == pytest.approx(1.0)
    assert stats.mi.diag().count_nonzero() == 0
    x, _ = mask_batch(SAMPLES, torch.tensor([0, 0]))
    x[:, stats.context[0]] = 21
    prior = stats.predict(x, 0, False)
    conditional = stats.predict(x, 0, True)
    torch.testing.assert_close(prior, conditional)
    torch.testing.assert_close(conditional.sum(1), torch.ones(2))
