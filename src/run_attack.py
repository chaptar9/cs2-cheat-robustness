import os, sys, time, yaml
import numpy as np, pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from splits import outer_folds, inner_split
from metrics import best_f1_threshold
from features import BEHAV_IDX, make_features_v2
from models import XGB
from seqmodels import SeqCNN
from attack import aim_bounds, humanise

cfg = yaml.safe_load(open("configs/config.yaml"))
OUT = cfg["paths"]["processed"]
seed = int(sys.argv[1]) if len(sys.argv) > 1 else cfg["seeds"][0]
n_folds = int(sys.argv[2]) if len(sys.argv) > 2 else cfg["n_folds"]
ALPHAS = cfg["humanisation_levels"]
os.makedirs("results/models", exist_ok=True)
print("seed:", seed, "| folds:", n_folds, "| alphas:", ALPHAS)

meta = pd.read_parquet(f"{OUT}/meta.parquet")
y = meta["label"].to_numpy()
g = meta["file_id"].to_numpy()
F = pd.read_parquet(f"{OUT}/features_v2.parquet")
Xm = np.load(f"{OUT}/sequences.npy", mmap_mode="r")
Xb = np.empty((len(Xm), Xm.shape[1], len(BEHAV_IDX)), np.float32)
for s in range(0, len(Xm), 5000):
    Xb[s:s + 5000] = Xm[s:s + 5000][:, :, BEHAV_IDX]

rows = []
folds = outer_folds(y, g, cfg["n_folds"], seed)
for k, (tr, te) in enumerate(folds[:n_folds]):
    t0 = time.time()
    a, b = inner_split(tr, g, seed)

    xgb = XGB(seed=seed).fit(F.iloc[a], y[a], F.iloc[b], y[b])
    thr_x = best_f1_threshold(y[b], xgb.score(F.iloc[b]))
    xgb.m.save_model(f"results/models/xgb_seed{seed}_fold{k}.json")

    cnn = SeqCNN(seed=seed).fit(Xb[a], y[a], Xb[b], y[b])
    thr_c = best_f1_threshold(y[b], cnn.score(Xb[b]))
    torch.save({"state": cnn.net.state_dict(), "mu": cnn.mu.cpu(), "sd": cnn.sd.cpu(),
                "thr": thr_c}, f"results/models/cnn_seed{seed}_fold{k}.pt")

    nc_train = np.sort(a[y[a] == 0][:5000])
    bounds = aim_bounds(np.asarray(Xm[nc_train]))

    te_c = np.sort(te[y[te] == 1])
    te_n = np.sort(te[y[te] == 0])
    Sc = np.asarray(Xm[te_c])
    sn = {"xgb": xgb.score(F.iloc[te_n]), "cnn": cnn.score(Xb[te_n])}
    thr = {"xgb": thr_x, "cnn": thr_c}

    for alpha in ALPHAS:
        Sp = humanise(Sc, alpha, bounds, seed=seed)
        Fp = make_features_v2(Sp)[F.columns]
        sc = {"xgb": xgb.score(Fp), "cnn": cnn.score(Sp[:, :, BEHAV_IDX])}
        for name in ("xgb", "cnn"):
            lab = np.r_[np.ones(len(sc[name])), np.zeros(len(sn[name]))]
            scr = np.r_[sc[name], sn[name]]
            rows.append(dict(model=name, seed=seed, fold=k, alpha=alpha,
                             recall=float((sc[name] >= thr[name]).mean()),
                             fpr=float((sn[name] >= thr[name]).mean()),
                             roc_auc=float(roc_auc_score(lab, scr)),
                             mean_score_cheater=float(sc[name].mean())))
    pd.DataFrame(rows).to_csv(f"results/tables/rq2_degradation_seed{seed}_raw.csv", index=False)
    print(f"[fold {k}] done in {time.time() - t0:.0f}s", flush=True)

res = pd.DataFrame(rows)
print(res.groupby(["model", "alpha"])[["recall", "roc_auc", "fpr"]].agg(
    lambda s: f"{s.mean():.3f}±{s.std():.3f}" if len(s) > 1 else f"{s.mean():.3f}"))