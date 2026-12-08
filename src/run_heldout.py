import os, sys, yaml
import numpy as np, pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from splits import outer_folds, inner_split
from metrics import best_f1_threshold
from features import BEHAV_IDX, make_features_v2
from models import XGB
from seqmodels import SeqCNN, CNNNet, DEV
from attack import aim_bounds, humanise, AIM_IDX

cfg = yaml.safe_load(open("configs/config.yaml"))
OUT = cfg["paths"]["processed"]
seed = int(sys.argv[1]) if len(sys.argv) > 1 else cfg["seeds"][0]
n_folds = int(sys.argv[2]) if len(sys.argv) > 2 else cfg["n_folds"]
LAMS = [0.25, 0.5, 0.75, 1.0]
print("seed:", seed, "| folds:", n_folds)

meta = pd.read_parquet(f"{OUT}/meta.parquet")
y = meta["label"].to_numpy()
g = meta["file_id"].to_numpy()
F = pd.read_parquet(f"{OUT}/features_v2.parquet")
cols = F.columns
Xm = np.load(f"{OUT}/sequences.npy", mmap_mode="r")


def load_cnn(path):
    ck = torch.load(path, map_location=DEV)
    m = SeqCNN()
    m.net = CNNNet(len(BEHAV_IDX)).to(DEV)
    m.net.load_state_dict(ck["state"])
    m.net.eval()
    m.mu, m.sd = ck["mu"].to(DEV), ck["sd"].to(DEV)
    return m, float(ck["thr"])


def load_xgb(path):
    m = XGB(seed=seed)
    m.m = xgb.XGBClassifier()
    m.m.load_model(path)
    return m


def xfn(m):
    return lambda S: m.score(make_features_v2(S)[cols])


def cfn(m):
    return lambda S: m.score(S[:, :, BEHAV_IDX])


rows = []
folds = outer_folds(y, g, cfg["n_folds"], seed)
for k, (tr, te) in enumerate(folds[:n_folds]):
    paths = {"xgb_baseline": f"results/models/xgb_seed{seed}_fold{k}.json",
             "xgb_hardened": f"results/models/xgb_hard_seed{seed}_fold{k}.json",
             "cnn_baseline": f"results/models/cnn_seed{seed}_fold{k}.pt",
             "cnn_hardened": f"results/models/cnn_hard_seed{seed}_fold{k}.pt"}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        print(f"[fold {k}] missing models, skipping:", missing)
        continue
    a, b = inner_split(tr, g, seed)
    nc = a[y[a] == 0]
    bounds = aim_bounds(np.asarray(Xm[np.sort(nc[:5000])]))
    rng = np.random.default_rng(seed + k)
    pool = np.asarray(Xm[np.sort(rng.choice(nc, 5000, replace=False))])[:, :, AIM_IDX]
    Sc = np.asarray(Xm[np.sort(te[y[te] == 1])])
    Sn = np.asarray(Xm[np.sort(te[y[te] == 0])])

    conds = {"original": Sc, "humanise_0.75": humanise(Sc, 0.75, bounds, seed)}
    for lam in LAMS:
        S = Sc.copy()
        j = rng.integers(0, len(pool), len(Sc))
        A = (1 - lam) * Sc[:, :, AIM_IDX] + lam * pool[j]
        S[:, :, AIM_IDX] = np.clip(A, bounds["lo"], bounds["hi"]).astype(np.float32)
        conds[f"mimic_{lam}"] = S

    dets = []
    for ver in ("baseline", "hardened"):
        mx = load_xgb(paths[f"xgb_{ver}"])
        dets.append((ver, "xgb", xfn(mx), best_f1_threshold(y[b], mx.score(F.iloc[b]))))
        mc, thr_c = load_cnn(paths[f"cnn_{ver}"])
        dets.append((ver, "cnn", cfn(mc), thr_c))

    for ver, det, fn, thr in dets:
        sn = fn(Sn)
        for cond, S in conds.items():
            sc = fn(S)
            lab = np.r_[np.ones(len(sc)), np.zeros(len(sn))]
            rows.append(dict(version=ver, detector=det, condition=cond, seed=seed, fold=k,
                             recall=float((sc >= thr).mean()), fpr=float((sn >= thr).mean()),
                             roc_auc=float(roc_auc_score(lab, np.r_[sc, sn]))))
    print(f"[fold {k}] done", flush=True)
    pd.DataFrame(rows).to_csv(f"results/tables/rq2_heldout_seed{seed}_raw.csv", index=False)

res = pd.DataFrame(rows)
print(res.groupby(["detector", "version", "condition"])[["recall", "roc_auc", "fpr"]].agg(
    lambda s: f"{s.mean():.3f}±{s.std():.3f}" if len(s) > 1 else f"{s.mean():.3f}"))