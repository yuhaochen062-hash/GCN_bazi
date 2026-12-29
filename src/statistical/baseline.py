"""所有频数和条件变量选择只使用未经遮挡的训练集。"""

import torch

from ..dataset import MASK, classes


def cooccurrences(rows):
    """[源位置, 目标位置, 源字, 目标字]。同位置自环不参与消息。"""
    # 掩码值为 22，额外列在统计前切掉。
    x = torch.nn.functional.one_hot(rows, MASK + 1)[..., :MASK].float().flatten(1)
    counts = (x.T @ x).long().reshape(8, MASK, 8, MASK).transpose(1, 2)
    counts[torch.eye(8, dtype=torch.bool)] = 0
    return counts


class Frequency:
    def __init__(self, train):
        self.freq = torch.stack([torch.bincount(col, minlength=MASK) for col in train.T])
        self.pairs = cooccurrences(train)
        joint = self.pairs.double() / len(train)
        marg = self.freq.double() / len(train)
        independent = marg[:, None, :, None] * marg[None, :, None, :]
        bits = torch.log2(joint.clamp_min(1e-30) / independent.clamp_min(1e-30))
        self.mi = (joint * bits).sum((-1, -2))
        self.context = self.mi.fill_diagonal_(-1).argmax(0).tolist()
        self.mi.fill_diagonal_(0)

    def predict(self, masked, pos, conditional):
        counts = self.freq[pos, classes(pos)].float()
        prior = (counts + 1) / (counts.sum() + len(counts))
        if not conditional:
            return prior.expand(len(masked), -1)
        src = self.context[pos]  # 取训练集互信息最大的一个可见位置
        pair = self.pairs[src, pos, masked[:, src], classes(pos)].float()
        return (pair + prior) / (pair.sum(1, keepdim=True) + 1)
