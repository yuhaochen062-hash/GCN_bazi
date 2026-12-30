"""三柱模型让六个节点交互。独立的日期模型作为所有增量模型共享的起点。"""

from collections import defaultdict
from copy import deepcopy
from math import cos, isfinite, pi, sin

import torch
from torch import nn
from torch.nn import functional as F

from ..analysis.reference import load_reference
from .download import COUNTRIES

KINDS = ("background", "calendar", "mlp", "traditional", "random", "learned", "shuffle")


def features(records):
    background, dates = [], []
    for r in records:
        d = r.day
        trend = (d.year - 1970) / 30
        background.append(
            [trend, trend**2, trend**3]
            + [float(r.region == c) for c in COUNTRIES]
            + [float(r.gender == j) for j in range(3)]
        )
        phase = 2 * pi * (d.timetuple().tm_yday - 1) / 365.2425
        dates.append(
            [op(k * phase) for k in range(1, 5) for op in (sin, cos)]
            + [float(d.month == i) for i in range(1, 13)]
            + [float(d.weekday() == i) for i in range(7)]
            + [(d.day - 15) / 16]
        )
    bg = torch.tensor(background)
    return (
        bg,
        torch.cat([bg, torch.tensor(dates)], 1),
        torch.tensor([r.tokens for r in records]),
        torch.tensor([r.sport for r in records], dtype=torch.float32),
    )


def traditional_graph():
    _, mats, _ = load_reference()
    return torch.stack([torch.as_tensor(a) for a in mats.values()]).amax(0).float()


class Chart(nn.Module):
    def __init__(self, kind, seed, dim=8, outputs=1):
        super().__init__()
        self.kind = kind
        self.embed = nn.Embedding(22, dim)
        self.pos = nn.Embedding(6, dim)
        self.read = nn.Sequential(
            nn.Flatten(), nn.Linear(6 * dim, 16), nn.GELU(), nn.Linear(16, outputs)
        )
        if kind == "mlp":
            return
        self.message = nn.Linear(2 * dim, dim)
        self.register_buffer("off_diagonal", 1 - torch.eye(6))
        if kind in ("learned", "shuffle"):
            self.W = nn.Parameter(torch.zeros(22, 22))
        elif kind in ("traditional", "random"):
            matrix = traditional_graph()
            if kind == "random":
                rng = torch.Generator().manual_seed(seed)
                ids = torch.cat(
                    [torch.randperm(10, generator=rng), 10 + torch.randperm(12, generator=rng)]
                )
                matrix = matrix[ids][:, ids]
            self.register_buffer("fixed", matrix)
        else:
            raise ValueError(kind)

    def gates(self):
        return self.W.sigmoid() if hasattr(self, "W") else self.fixed

    def forward(self, tokens):
        h = self.embed(tokens) + self.pos.weight
        if self.kind != "mlp":
            a = self.gates()[tokens[:, :, None], tokens[:, None, :]] * self.off_diagonal
            m = torch.bmm(a.transpose(1, 2), h) / 5
            h = h + F.gelu(self.message(torch.cat([h, m], dim=2)))
        return self.read(h).squeeze(-1)


def permute(records, idx, y, seed):
    strata = defaultdict(list)
    for i in idx.tolist():
        r = records[i]
        strata[(r.region, r.gender, r.day.year // 10)].append(i)
    out = y.clone()
    rng = torch.Generator().manual_seed(seed)
    for group in strata.values():
        out[group] = y[group][torch.randperm(len(group), generator=rng)]
    return out


@torch.no_grad()
def predict(model, x, idx):
    return torch.cat([model(x[i]).reshape(len(i), -1).squeeze(-1) for i in idx.split(2048)])


def fit(kind, x, y, parts, base, seed, epochs):
    tr = parts[0]
    torch.manual_seed(seed)
    outputs = base.shape[1] if base.ndim == 2 else 1
    if kind in ("background", "calendar"):
        # 未在训练集出现的国籍等指示列不能携带随机初始化信息。
        x = x[:, x[tr].abs().sum(0) > 0]
        model = nn.Sequential(nn.Linear(x.shape[1], 32), nn.GELU(), nn.Linear(32, outputs))
    else:
        model = Chart(kind, seed, outputs=outputs)
    logits, history = train_model(model, x, y, parts, base, seed, epochs)
    gates = model.gates().detach().numpy() if kind == "learned" else None
    return logits, gates, history


def train_model(model, x, y, parts, base, seed, epochs, *, weights=None):
    """使用验证集选轮次。返回时 model 已恢复为最佳状态，供后续提取向量。"""
    tr, va, te = parts
    rng = torch.Generator().manual_seed(seed)
    criterion = F.cross_entropy if base.ndim == 2 else F.binary_cross_entropy_with_logits
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
    history = []
    best = float("inf")
    for _ in range(epochs):
        model.train()
        for i in tr[torch.randperm(len(tr), generator=rng)].split(1024):
            opt.zero_grad(set_to_none=True)
            scores = base[i] + model(x[i]).reshape_as(base[i])
            if weights is None:
                loss = criterion(scores, y[i])
            else:
                # 训练折权重全局均值为一，保持不同批次的相对权重。
                loss = (weights[i] * criterion(scores, y[i], reduction="none")).mean()
            if not loss.isfinite():
                raise ValueError("训练损失非有限")
            loss.backward()
            opt.step()
        model.eval()
        valid = criterion(base[va] + predict(model, x, va), y[va]).item()
        if not isfinite(valid):
            raise ValueError("验证损失非有限")
        history.append(valid)
        if valid < best:
            best = valid
            state = deepcopy(model.state_dict())
    model.load_state_dict(state)
    logits = base.clone()
    for part in (tr, va, te):
        logits[part] += predict(model, x, part)
    return logits, history
