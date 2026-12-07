import sys, time, yaml
import numpy as np, pandas as pd
from splits import outer_folds, inner_split
from metrics import best_f1_threshold, evaluate
from features import BEHAV_IDX
from seqmodels import SeqCNN, SeqAE, DEV

cfg = yaml.safe_load(open("configs/config.yaml"))
OUT = cfg["paths"]["processed"]
names = (sys.argv[1] if len(sys.argv) > 1 else "cnn,ae").split(",")
n_folds = int(sys.argv[2]) if len(sys.argv) > 2 else cfg["n_folds"]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else cfg["seeds"][0]
print("device:", DEV, "| models:", names, "| folds:", n_folds, "| seed:", seed)

meta = pd.read_parquet(f"{OUT}/meta.parquet")
y = meta["label"].to_numpy()
g = meta["file_id"].to_numpy()
Xm = np.load(f"{OUT}/sequences.npy", mmap_mode="r")
X = np.empty((len(Xm), Xm.shape[1], len(BEHAV_IDX)), np.float32)
for s in range(0, len(Xm), 5000):
    X[s:s + 5000] = Xm[s:s + 5000][:, :, BEHAV_IDX]

MODELS = {"cnn": SeqCNN, "ae": SeqAE}
rows = []
folds = outer_folds(y, g, cfg["n_folds"], seed)
for k, (tr, te) in enumerate(folds[:n_folds]):
    a, b = inner_split(tr, g, seed)
    for name in names:
        print(f"[fold {k}] {name}", flush=True)
        t0 = time.time()
        m = MODELS[name](seed=seed).fit(X[a], y[a], X[b], y[b])
        thr = best_f1_threshold(y[b], m.score(X[b]))
        res = evaluate(y[te], m.score(X[te]), thr)
        rows.append(dict(model=name, seed=seed, fold=k, thr=thr,
                         fit_s=time.time() - t0, **res))
        pd.DataFrame(rows).to_csv(f"results/tables/rq1_seq_seed{seed}_raw.csv", index=False)

res = pd.DataFrame(rows)
M = ["precision", "recall", "f1", "roc_auc", "pr_auc", "fpr_at_r90"]
if len(res) > len(names):
    print(res.groupby("model")[M].agg(lambda s: f"{s.mean():.3f}±{s.std():.3f}"))
else:
    print(res.set_index("model")[M].round(3))
print("fit time (s):", res.groupby("model")["fit_s"].mean().round(0).to_dict())