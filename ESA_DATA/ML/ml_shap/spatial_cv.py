"""Leakage-resistant 10 × 10 D03 grid block folds."""
import numpy as np
from sklearn.model_selection import GroupKFold


def splits(frame):
    row = frame.row.to_numpy(dtype=int)
    col = frame.col.to_numpy(dtype=int)
    block_r = (row - row.min()) // 10
    block_c = (col - col.min()) // 10
    groups = block_r.astype(str) + '_' + block_c.astype(str)
    folds = list(GroupKFold(n_splits=5).split(frame, groups=groups))
    counts = np.zeros(len(frame), dtype=int)
    for train, test in folds:
        assert not (set(groups[train]) & set(groups[test]))
        counts[test] += 1
    assert np.all(counts == 1)
    return folds, groups
