import sys
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

a = pd.read_csv("results/tables/rq1_baselines_features_raw.csv")
b = pd.read_csv("results/tables/rq1_baselines_features_v2_raw.csv")
key = ["model", "seed", "fold"]
d = a.merge(b, on=key, suffixes=("_v1", "_v2"))
for m in ["xgb", "rf", "svm"]:
    for met in ["roc_auc", "pr_auc"]:
        x = d[d.model == m]
        diff = x[f"{met}_v2"] - x[f"{met}_v1"]
        print(f"{m:4s} {met:8s} mean diff {diff.mean():+.4f} | v2 better in {(diff > 0).sum()}/{len(diff)} folds"
              f" | t-test p={ttest_rel(x[f'{met}_v2'], x[f'{met}_v1']).pvalue:.3f}"
              f" | wilcoxon p={wilcoxon(diff).pvalue:.3f}")