"""在已选定的模型上检查时干重建。只作诊断，不参与训练或选模。"""

import torch

from ..dataset import POSITIONS, SYMBOLS, mask_batch


@torch.no_grad()
def probe_hour(model, rows, seed, repeats=3):
    model.eval()
    masked, truth = mask_batch(rows, torch.full((len(rows),), 6))
    rng = torch.Generator().manual_seed(seed)

    def predict(x):
        return torch.cat([model(chunk)[:, :10].argmax(1) for chunk in x.split(512)])

    predictions = predict(masked)
    base = (predictions == truth).double().mean().item()
    changes = []
    for i, name in enumerate(POSITIONS):
        if i == 6:
            continue
        scores = []
        for _ in range(repeats):
            changed = masked.clone()
            changed[:, i] = masked[torch.randperm(len(rows), generator=rng), i]
            scores.append((predict(changed) == truth).double().mean().item())
        acc = sum(scores) / repeats
        changes.append((name, base, acc, base - acc, repeats))

    # 有效时间网格上逐组检查，保留组内错误数，避免多数票掩盖错误。
    groups = []
    for day in range(10):
        for hour in range(10, 22):
            select = (masked[:, 4] == day) & (masked[:, 7] == hour)
            correct = (predictions[select] == truth[select]).sum().item()
            n = int(select.sum())
            answer = "".join(SYMBOLS[i] for i in truth[select].unique().tolist())
            mode = SYMBOLS[predictions[select].mode().values.item()] if n else ""
            groups.append((SYMBOLS[day], SYMBOLS[hour], answer, mode, correct, n))
    return changes, groups
