import yaml
import numpy as np, pandas as pd
from splits import outer_folds, inner_split
from metrics import best_f1_threshold, evaluate
from models import XGB

cfg = yaml.safe_load(open("configs/config.yaml"))
OUT = cfg["paths"]["processed"]
seed = cfg["seeds"][0]
meta = pd.read_parquet(f"{OUT}/meta.parquet")
y = meta["label"].to_numpy()
g = meta["file_id"].to_numpy()
F = pd.read_parquet(f"{OUT}/features_v2.parquet")

AIM_PAT = ("pitch_delta", "yaw_delta", "pitch_head", "yaw_head", "aim_", "head_dist",
           "snap_ratio", "speed_ratio", "ticks_since", "jerk", "zero_frac",
           "sign_changes", "post_speed")
aim_cols = [c for c in F.columns if any(p in c for p in AIM_PAT)]
rest = [c for c in F.columns if c not in aim_cols]
print("aim features:", len(aim_cols), "| non-aim features:", len(rest))
print("non-aim columns:", rest)

groups = {"all": list(F.columns), "aim_only": aim_cols, "non_aim_only": rest}
rows = []
folds = outer_folds(y, g, cfg["n_folds"], seed)
for k, (tr, te) in enumerate(folds):
    a, b = inner_split(tr, g, seed)
    for name, cs in groups.items():
        m = XGB(seed=seed).fit(F.iloc[a][cs], y[a], F.iloc[b][cs], y[b])
        thr = best_f1_threshold(y[b], m.score(F.iloc[b][cs]))
        res = evaluate(y[te], m.score(F.iloc[te][cs]), thr)
        rows.append(dict(group=name, fold=k, **res))
    print(f"[fold {k}] done", flush=True)

df = pd.DataFrame(rows)
df.to_csv("results/tables/rq3_feature_group_ablation_raw.csv", index=False)
M = ["f1", "roc_auc", "pr_auc", "fpr_at_r90"]
print(df.groupby("group")[M].agg(lambda s: f"{s.mean():.3f}±{s.std():.3f}"))