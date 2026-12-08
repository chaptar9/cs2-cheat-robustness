import os, sys, time, yaml
import numpy as np, pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from splits import outer_folds, inner_split
from metrics import best_f1_threshold
from features import BEHAV_IDX, make_features_v2
from models import XGB
from seqmodels import SeqCNN, CNNNet, DEV
from attack import aim_bounds, search_attack

cfg = yaml.safe_load(open("configs/config.yaml"))
OUT = cfg["paths"]["processed"]
seed = int(sys.argv[1]) if len(sys.argv) > 1 else cfg["seeds"][0]
n_folds = int(sys.argv[2]) if len(sys.argv) > 2 else cfg["n_folds"]
n_trials = int(sys.argv[3]) if len(sys.argv) > 3 else 40
print("seed:", seed, "| folds:", n_folds, "| trials per window:", n_trials)

meta = pd.read_parquet(f"{OUT}/meta.parquet")
y = meta["label"].to_numpy()
g = meta["file_id"].to_numpy()
F = pd.read_parquet(f"{OUT}/features_v2.parquet")
Xm = np.load(f"{OUT}/sequences.npy", mmap_mode="r")


def load_cnn(path):
    ck = torch.load(path, map_location=DEV)
    m = SeqCNN()
    m.net = CNNNet(len(BEHAV_IDX)).to(DEV)
    m.net.load_state_dict(ck["state"])
    m.net.eval()
    m.mu, m.sd = ck["mu"].to(DEV), ck["sd"].to(DEV)
    return m, float(ck["thr"])


rows = []
folds = outer_folds(y, g, cfg["n_folds"], seed)
for k, (tr, te) in enumerate(folds[:n_folds]):
    path = f"results/models/cnn_seed{seed}_fold{k}.pt"
    if not os.path.exists(path):
        print(f"[fold {k}] saved CNN not found, skipping:", path)
        continue
    t0 = time.time()
    a, b = inner_split(tr, g, seed)
    xgb = XGB(seed=seed).fit(F.iloc[a], y[a], F.iloc[b], y[b])
    thr = {"xgb": best_f1_threshold(y[b], xgb.score(F.iloc[b]))}
    cnn, thr["cnn"] = load_cnn(path)

    cols = F.columns
    fn = {"xgb": lambda S: xgb.score(make_features_v2(S)[cols]),
          "cnn": lambda S: cnn.score(S[:, :, BEHAV_IDX])}

    bounds = aim_bounds(np.asarray(Xm[np.sort(a[y[a] == 0][:5000])]))
    te_c = np.sort(te[y[te] == 1])
    te_n = np.sort(te[y[te] == 0])
    Sc = np.asarray(Xm[te_c])
    Sn = np.asarray(Xm[te_n])
    sn = {d: fn[d](Sn) for d in fn}
    del Sn

    adv = {"none": Sc}
    for target in ("xgb", "cnn"):
        adv[target], _ = search_attack(fn[target], Sc, bounds, n_trials, seed)
        print(f"[fold {k}] search attack on {target} done ({time.time() - t0:.0f}s)", flush=True)

    for attack_target, S_adv in adv.items():
        for det in ("xgb", "cnn"):
            sc = fn[det](S_adv)
            lab = np.r_[np.ones(len(sc)), np.zeros(len(sn[det]))]
            rows.append(dict(detector=det, attack_target=attack_target, seed=seed, fold=k,
                             recall=float((sc >= thr[det]).mean()),
                             fpr=float((sn[det] >= thr[det]).mean()),
                             roc_auc=float(roc_auc_score(lab, np.r_[sc, sn[det]]))))
    pd.DataFrame(rows).to_csv(f"results/tables/rq2_search_seed{seed}_raw.csv", index=False)

res = pd.DataFrame(rows)
print(res.groupby(["detector", "attack_target"])[["recall", "roc_auc", "fpr"]].agg(
    lambda s: f"{s.mean():.3f}±{s.std():.3f}" if len(s) > 1 else f"{s.mean():.3f}"))