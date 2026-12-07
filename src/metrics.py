import numpy as np
from sklearn.metrics import (precision_recall_fscore_support, roc_auc_score,
                             average_precision_score, roc_curve, precision_recall_curve)


def best_f1_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p * r / (p + r + 1e-12)
    return float(t[np.nanargmax(f1[:-1])])


def fpr_at_recall(y, s, target=0.9):
    fpr, tpr, _ = roc_curve(y, s)
    i = min(np.searchsorted(tpr, target), len(fpr) - 1)
    return float(fpr[i])


def evaluate(y, s, thr):
    pred = s >= thr
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return dict(precision=p, recall=r, f1=f,
                roc_auc=roc_auc_score(y, s), pr_auc=average_precision_score(y, s),
                fpr_at_r90=fpr_at_recall(y, s))