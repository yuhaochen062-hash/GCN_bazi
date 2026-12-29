"""单图有 8 个位置；批量实现直接在 8×8 邻接矩阵上聚合。"""

import torch
from torch import nn
from torch.nn import functional as F

from ..dataset import MASK


class BaziEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.symbol = nn.Embedding(MASK + 1, dim)  # 10 干 + 12 支 + MASK
        self.position = nn.Embedding(8, dim)

    def forward(self, x):
        return self.symbol(x) + self.position.weight


class RelationMatrix(nn.Module):
    def __init__(self, learnable=True, seed=0):
        super().__init__()
        if learnable:
            self.W = nn.Parameter(torch.zeros(MASK, MASK))
        else:
            draw = torch.randn(MASK, MASK, generator=torch.Generator().manual_seed(seed))
            self.register_buffer("W", draw)
        self.register_buffer("diagonal", torch.eye(8, dtype=torch.bool))

    def forward(self):
        return self.W.sigmoid()

    def adjacency(self, masked):
        # 源在行，目标在列。掩码使用补零的独立行列，不能查询被遮挡的真值。
        relation = F.pad(self(), (0, 1, 0, 1))
        edges = relation[masked[:, :, None], masked[:, None, :]]
        return edges.masked_fill(self.diagonal, 0)


def aggregate(h, adjacency):
    # 6 个可见邻居，固定除数保留门控绝对强度。同步更新，不就地修改消息源。
    return torch.bmm(adjacency.transpose(1, 2), h) / 6


class MaskedModel(nn.Module):
    def __init__(self, kind, dim=32, seed=0):
        super().__init__()
        self.embedding = BaziEmbedding(dim)
        self.kind = kind
        if kind == "mlp":
            self.flat = nn.Sequential(nn.Flatten(), nn.Linear(8 * dim, 2 * dim), nn.GELU())
        elif kind in ("random", "gcn"):
            self.relation = RelationMatrix(learnable=kind == "gcn", seed=seed)
            self.project = nn.Sequential(nn.Linear(dim, dim), nn.GELU())
            self.update = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.LayerNorm(dim))
            # 第二跳是掩码专用通道，只接收可见节点的表示。
            self.to_mask = nn.Sequential(nn.Flatten(), nn.Linear(8 * dim, 2 * dim), nn.GELU())
        else:
            raise ValueError(kind)
        self.classifier = nn.Sequential(
            nn.Linear(2 * dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, 22)
        )

    def forward(self, masked):
        is_mask = masked == MASK
        if not (is_mask.sum(dim=1) == 1).all():
            raise ValueError("每行必须恰好遮挡一个位置")
        x = self.embedding(masked)
        if self.kind == "mlp":
            readout = self.flat(x)
        else:
            h = self.project(x)
            messages = aggregate(h, self.relation.adjacency(masked))
            updated = h + self.update(torch.cat([h, messages], dim=-1))
            visible = updated.masked_fill(is_mask.unsqueeze(-1), 0)
            readout = self.to_mask(visible)
        # 按柱位类型在 10、12 类中选一头。混合批次用 -inf 补齐到 12。
        logits = self.classifier(readout)
        stem = F.pad(logits[:, :10], (0, 2), value=-torch.inf)
        is_branch = is_mask[:, 1::2].any(dim=1, keepdim=True)
        return torch.where(is_branch, logits[:, 10:], stem)
