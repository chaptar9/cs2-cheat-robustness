import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit


def outer_folds(y, groups, n_splits, seed):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(sgkf.split(np.zeros(len(y)), y, groups))
    for tr, te in folds:                       # leakage check
        assert not set(groups[tr]) & set(groups[te]), "match leakage!"
    return folds


def inner_split(tr_idx, groups, seed, frac=0.2):
    """Train fold ko match-grouped (train, validation) mein todta hai."""
    gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    a, b = next(gss.split(tr_idx, groups=groups[tr_idx]))
    return tr_idx[a], tr_idx[b]