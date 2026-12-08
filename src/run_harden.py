import os, sys, time, yaml
import numpy as np, pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from splits import outer_folds, inner_split
from metrics import best_f1_threshold
from features import BEHAV_IDX, make_features_v2
from models import XGB
from seqmodels import SeqCNN, CNNNet, DEV
from attack import aim_bounds, humanise, search_attack

cfg = yaml.safe_load(open("configs/config.yaml"))
OUT = cfg["paths"]["processed"]
seed = int(sys.argv[1]) if len(sys.argv) > 1 else cfg["seeds"][0]
n_folds = int(sys.argv[2]) if len(sys.argv) > 2 else cfg["n_folds"]
n_rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 2
n_trials = int(sys.argv[4]) if len(sys.argv) > 4 else 40
print("seed:", seed, "| folds:", n_folds, "| rounds:", n_rounds, "| trials:", n_trials)

meta = pd.read_parquet(f"{OUT}/meta.parquet")
y = meta["label"].to_numpy()
g = meta["file_id"].to_numpy()
F = pd.read_parquet(f"{OUT}/features_v2.parquet")
cols = F.columns
Xm = np.load(f"{OUT}/sequences.npy", mmap_mode="r")
Xb = np.empty((len(Xm), Xm.shape[1], len(BEHAV_IDX)), np.float32)
for s in range(0, len(Xm), 5000):
    Xb[s:s + 5000] = Xm[s:s + 5000][:, :, BEHAV_IDX]


def load_cnn(path):
    ck = torch.load(path, map_location=DEV)
    m = SeqCNN()
    m.net = CNNNet(len(BEHAV_IDX)).to(DEV)
    m.net.load_state_dict(ck["state"])
    m.net.eval()
    m.mu, m.sd = ck["mu"].to(DEV), ck["sd"].to(DEV)
    return m


def score_fn(det, model):
    if det == "xgb":
        return lambda S: model.score(make_features_v2(S)[cols])
    return lambda S: model.score(S[:, :, BEHAV_IDX])


def thr_of(det, model):
    s = model.score(F.iloc[b]) if det == "xgb" else model.score(Xb[b])
    return best_f1_threshold(y[b], s)


def train(det, adv_list):
    if det == "xgb":
        if adv_list:
            Fa = pd.concat([make_features_v2(S) for S in adv_list], ignore_index=True)[cols]
            Xtr = pd.concat([F.iloc[a], Fa], ignore_index=True)
            ytr = np.r_[y[a], np.ones(len(Fa), dtype=y.dtype)]
        else:
            Xtr, ytr = F.iloc[a], y[a]
        return XGB(seed=seed).fit(Xtr, ytr, F.iloc[b], y[b])
    if adv_list:
        Xa = np.concatenate([S[:, :, BEHAV_IDX] for S in adv_list])
        Xtr = np.concatenate([Xb[a], Xa])
        ytr = np.r_[y[a], np.ones(len(Xa), dtype=y.dtype)]
    else:
        Xtr, ytr = Xb[a], y[a]
    return SeqCNN(seed=seed).fit(Xtr, ytr, Xb[b], y[b])


def evaluate(stage, det, model, thr):
    fn = score_fn(det, model)
    sn = fn(Sn)
    adv, _ = search_attack(fn, Sc, bounds, n_trials, seed)
    conds = (("original", Sc), ("humanise_0.75", humanise(Sc, 0.75, bounds, seed)),
             ("search_adaptive", adv))
    for cond, S in conds:
        sc = fn(S)
        lab = np.r_[np.ones(len(sc)), np.zeros(len(sn))]
        rows.append(dict(stage=stage, detector=det, condition=cond, seed=seed, fold=k,
                         recall=float((sc >= thr).mean()), fpr=float((sn >= thr).mean()),
                         roc_auc=float(roc_auc_score(lab, np.r_[sc, sn]))))
    print(f"[fold {k}] {det} {stage} evaluated ({time.time() - t0:.0f}s)", flush=True)


rows = []
folds = outer_folds(y, g, cfg["n_folds"], seed)
for k, (tr, te) in enumerate(folds[:n_folds]):
    cnn_path = f"results/models/cnn_seed{seed}_fold{k}.pt"
    if not os.path.exists(cnn_path):
        print(f"[fold {k}] baseline CNN not found, skipping:", cnn_path)
        continue
    t0 = time.time()
    a, b = inner_split(tr, g, seed)
    bounds = aim_bounds(np.asarray(Xm[np.sort(a[y[a] == 0][:5000])]))
    Sc_tr = np.asarray(Xm[np.sort(a[y[a] == 1])])
    Sc = np.asarray(Xm[np.sort(te[y[te] == 1])])
    Sn = np.asarray(Xm[np.sort(te[y[te] == 0])])

    for det in ("xgb", "cnn"):
        model = train(det, []) if det == "xgb" else load_cnn(cnn_path)
        thr = thr_of(det, model)
        evaluate("round0", det, model, thr)
        adv_list = []
        for r in range(1, n_rounds + 1):
            adv, _ = search_attack(score_fn(det, model), Sc_tr, bounds, n_trials, seed * 100 + r)
            adv_list.append(adv)
            model = train(det, adv_list)
            thr = thr_of(det, model)
            evaluate(f"round{r}", det, model, thr)
        if det == "xgb":
            model.m.save_model(f"results/models/xgb_hard_seed{seed}_fold{k}.json")
        else:
            torch.save({"state": model.net.state_dict(), "mu": model.mu.cpu(),
                        "sd": model.sd.cpu(), "thr": thr},
                       f"results/models/cnn_hard_seed{seed}_fold{k}.pt")
        del adv_list
    pd.DataFrame(rows).to_csv(f"results/tables/rq2_hardening_seed{seed}_raw.csv", index=False)

res = pd.DataFrame(rows)
print(res.groupby(["detector", "stage", "condition"])[["recall", "roc_auc", "fpr"]].agg(
    lambda s: f"{s.mean():.3f}±{s.std():.3f}" if len(s) > 1 else f"{s.mean():.3f}"))