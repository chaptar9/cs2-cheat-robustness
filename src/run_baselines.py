import sys, time, yaml
import numpy as np, pandas as pd
from tqdm import tqdm
from splits import outer_folds, inner_split
from metrics import best_f1_threshold, evaluate
from models import MODELS

cfg = yaml.safe_load(open("configs/config.yaml"))
OUT = cfg["paths"]["processed"]
n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 1
feat = sys.argv[2] if len(sys.argv) > 2 else "features"

F = pd.read_parquet(f"{OUT}/{feat}.parquet")
meta = pd.read_parquet(f"{OUT}/meta.parquet")
y = meta["label"].to_numpy()
g = meta["file_id"].to_numpy()
print("features file:", feat, "| shape:", F.shape)

rows = []
for seed in cfg["seeds"][:n_seeds]:
    folds = outer_folds(y, g, cfg["n_folds"], seed)
    for k, (tr, te) in enumerate(tqdm(folds, desc=f"seed {seed}")):
        a, b = inner_split(tr, g, seed)
        for name, M in MODELS.items():
            t0 = time.time()
            m = M(seed=seed).fit(F.iloc[a], y[a], F.iloc[b], y[b])
            thr = best_f1_threshold(y[b], m.score(F.iloc[b]))
            res = evaluate(y[te], m.score(F.iloc[te]), thr)
            rows.append(dict(model=name, seed=seed, fold=k, thr=thr,
                             fit_s=time.time() - t0, **res))
        pd.DataFrame(rows).to_csv(f"results/tables/rq1_baselines_{feat}_raw.csv", index=False)

res = pd.DataFrame(rows)
M = ["precision", "recall", "f1", "roc_auc", "pr_auc", "fpr_at_r90"]
print(res.groupby("model")[M].agg(lambda s: f"{s.mean():.3f}±{s.std():.3f}"))
print("\nfit time (s):", res.groupby("model")["fit_s"].mean().round(1).to_dict())