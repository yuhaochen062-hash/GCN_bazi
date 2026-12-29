"""CPU 训练与逐位置重建。禁止使用测试指标挑选轮次。"""

from copy import deepcopy

import torch
from torch.nn import functional as F

from ..dataset import POSITIONS, mask_batch
from ..models.gcn import MaskedModel
from ..statistical.baseline import Frequency, cooccurrences


@torch.no_grad()
def evaluate(predictor, rows, conditional=False, positions=range(8)):
    if isinstance(predictor, MaskedModel):
        predictor.eval()
    details = {}
    for i in positions:
        name = POSITIONS[i]
        x, y = mask_batch(rows, torch.full((len(rows),), i))
        if isinstance(predictor, Frequency):
            logp = predictor.predict(x, i, conditional).log()
        else:
            logits = torch.cat([predictor(chunk) for chunk in x.split(512)])
            logp = logits[:, : 12 if i % 2 else 10].log_softmax(1)
        nll = F.nll_loss(logp, y)
        if not nll.isfinite() or not torch.allclose(logp.exp().sum(1), torch.ones(len(rows))):
            raise ArithmeticError(f"无效的概率或损失: {name}")
        correct = (logp.argmax(1) == y).sum().item()
        details[name] = {"acc": correct / len(y), "nll": nll.item(), "n": len(y)}
    return {
        "by_position": details,
        **{
            key: sum(item[key] for item in details.values()) / len(details)
            for key in ("acc", "nll")
        },
    }


def train(kind, train_rows, val_rows, *, epochs, seed, dim, batch_size, positions=range(8)):
    torch.manual_seed(seed)
    model = MaskedModel(kind, dim, seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0)
    # 独立生成器使各模型看到相同的顺序和掩码。每个周期内每行恰好覆盖一遍。
    rng = torch.Generator().manual_seed(seed)
    best_loss, history = float("inf"), []
    seen = torch.zeros((8, 8, 22, 22), dtype=torch.long)
    period = len(positions)
    for epoch in range(epochs):
        if epoch % period == 0:
            order = torch.rand(len(train_rows), period, generator=rng).argsort(1)
            schedule = torch.tensor(list(positions))[order]
        x, y = mask_batch(train_rows, schedule[:, epoch % period])
        if kind == "gcn":
            seen += cooccurrences(x)
        model.train()
        total = 0.0
        for idx in torch.randperm(len(x), generator=rng).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[idx]), y[idx])
            if not loss.isfinite():
                raise ArithmeticError("训练损失非有限")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(idx)
        val = evaluate(model, val_rows, positions=positions)
        history.append(
            {
                "epoch": epoch + 1,
                "train_nll": total / len(x),
                "val_nll": val["nll"],
                "val_acc": val["acc"],
            }
        )
        print(
            f"{kind:6s} {epoch + 1:02d}/{epochs}  train NLL {total / len(x):.3f}  "
            f"val NLL {val['nll']:.3f}  val acc {val['acc']:.1%}",
            flush=True,
        )
        if val["nll"] < best_loss:
            best_loss = val["nll"]
            best = deepcopy(model.state_dict())
            best_seen = seen.clone()
            best_epoch = epoch + 1
    model.load_state_dict(best)
    model.eval()
    return model, {"best_epoch": best_epoch, "history": history}, best_seen
