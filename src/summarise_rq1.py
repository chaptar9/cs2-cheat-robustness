import glob
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

base = pd.read_csv("results/tables/rq1_baselines_features_v2_raw.csv")
seq = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/tables/rq1_seq_seed*_raw.csv"))])
allr = pd.concat([base, seq], ignore_index=True)

M = ["precision", "recall", "f1", "roc_auc", "pr_auc", "fpr_at_r90"]
tab = allr.groupby("model")[M].agg(lambda s: f"{s.mean():.3f}±{s.std():.3f}")
print(tab.to_string())
tab.to_csv("results/tables/rq1_summary.csv")
print("folds per model:", allr.groupby("model").size().to_dict())

key = ["seed", "fold"]
x = base[base.model == "xgb"].set_index(key)
c = seq[seq.model == "cnn"].set_index(key)
d = x.join(c, lsuffix="_xgb", rsuffix="_cnn", how="inner")
print("\nCNN vs XGBoost (paired, n =", len(d), ")")
for met in ["roc_auc", "pr_auc", "f1", "fpr_at_r90"]:
    diff = d[met + "_cnn"] - d[met + "_xgb"]
    better = (diff < 0).sum() if met == "fpr_at_r90" else (diff > 0).sum()
    print(f"{met:11s} mean diff (cnn - xgb) {diff.mean():+.4f} | cnn better in {better}/{len(diff)}"
          f" | wilcoxon p={wilcoxon(diff).pvalue:.4f}")