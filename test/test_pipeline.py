import csv
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch

from src import train
from src.analysis.reference import REFERENCE, load_reference
from src.dataset import generate
from src.models.gcn import MaskedModel
from src.predict import example


def test_reference_keeps_direction_and_context():
    rules, matrices, gods = load_reference()
    assert all(mat.shape == (22, 22) for mat in matrices.values())
    assert matrices["生"][0, 2] == 1 and matrices["生"][2, 0] == 0
    assert matrices["克"][0, 4] == 1 and matrices["克"][4, 0] == 0
    assert matrices["天干五合"][0, 5] == 1
    assert matrices["地支六冲"][11, 17] == 1
    for name in rules["symmetric"]:
        assert np.array_equal(matrices[name], matrices[name].T)
    assert "申子辰" in rules["hyperedges"]["三合"] and "三合" not in matrices
    assert len(gods) == 100 and ["甲", "己", "正财"] in gods


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def test_full_pipeline_without_access_to_rules(tmp_path, monkeypatch):
    # 缩小网格并拦截规则表读取，仍完整运行三种模型、基线、选模和导出。
    samples = {a: generate(a, a)[:32] for a, _ in train.SPLITS.values()}
    monkeypatch.setattr(train, "generate", lambda a, b: samples[a])
    original = Path.open

    def guard(path, *args, **kwargs):
        assert path.resolve() != REFERENCE, "盲训期间读取传统规则"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    monkeypatch.setattr(
        "sys.argv", ["train", "--task", "hour", "--blind", "--epochs", "1", "--out", str(tmp_path)]
    )
    train.main()
    (folder,) = tmp_path.iterdir()
    assert not (folder / "rules.json").exists()
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    assert cfg["complete"] and cfg["device"] == "cpu" and not cfg["reference_enabled"]
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["test"]) == {"gcn", "random", "mlp", "prior", "conditional"}
    for name in ("question", "demo", "heatmap", "sensitivity", "hour_groups"):
        ElementTree.parse(folder / f"{name}.svg")
    assert len(read_csv(folder / "sensitivity.csv")) == 8
    assert len(read_csv(folder / "hour_groups.csv")) == 121
    weights = read_csv(folder / "A_calendar.csv")
    support = read_csv(folder / "support.csv")
    assert len(weights) == 23 and all(len(row) == 23 for row in weights)
    assert weights[0][1:] == [row[0] for row in weights[1:]]
    assert any(cell == "" for row in weights[1:] for cell in row[1:])
    for i in range(1, 23):
        for j in range(1, 23):
            assert (weights[i][j] == "") == (support[i][j] == "0")
    model = MaskedModel("gcn", cfg["training"]["dim"])
    model.load_state_dict(torch.load(folder / "gcn.pt", map_location="cpu", weights_only=True))
    saved = json.loads((folder / "example.json").read_text(encoding="utf-8"))
    restored = example(model.eval(), samples[2004][0], 6, saved["time"])
    assert json.loads(json.dumps(restored)) == saved
