import os, sys, yaml
import numpy as np, pandas as pd
import torch
import xgboost as xgb
from splits import outer_folds, inner_split
from metrics import best_f1_threshold
from features import BEHAV_IDX, make_features_v2
from models import XGB
from seqmodels import SeqCNN, CNNNet, DEV
from attack import aim_bounds, humanise, perturb, sample_params

cfg = yaml.safe_load(open("configs/config.yaml"))
OUT = cfg["paths"]["processed"]
seed = int(sys.argv[1]) if len(sys.argv) > 1 else cfg["seeds"][0]
n_folds = int(sys.argv[2]) if len(sys.argv) > 2 else cfg["n_folds"]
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


def random_perturb(S, bounds, rng, n_chunks=5):
    out = S.copy()
    idx = rng.permutation(len(S))
    for i, ch in enumerate(np.array_split(idx, n_chunks)):
        out[ch] = perturb(S[ch], sample_params(rng), bounds, seed=int(rng.integers(1 << 30)))
    return out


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
    bounds = aim_bounds(np.asarray(Xm[np.sort(a[y[a] == 0][:5000])]))
    Sn = np.asarray(Xm[np.sort(te[y[te] == 0])])
    rng = np.random.default_rng(seed + k)

    dets = {}
    for ver in ("baseline", "hardened"):
        mx = load_xgb(paths[f"xgb_{ver}"])
        dets[(ver, "xgb")] = (mx, best_f1_threshold(y[b], mx.score(F.iloc[b])))
        dets[(ver, "cnn")] = load_cnn(paths[f"cnn_{ver}"])

    conds = ["original", "humanise_0.25", "humanise_0.5", "humanise_0.75", "random_perturb"]
    for cond in conds:
        if cond == "original":
            S = Sn
        elif cond == "random_perturb":
            S = random_perturb(Sn, bounds, rng)
        else:
            S = humanise(Sn, float(cond.split("_")[1]), bounds, seed)
        Fp = make_features_v2(S)[cols]
        Xc = S[:, :, BEHAV_IDX]
        for (ver, det), (m, thr) in dets.items():
            sc = m.score(Fp) if det == "xgb" else m.score(Xc)
            rows.append(dict(version=ver, detector=det, condition=cond, seed=seed,
                             fold=k, fpr=float((sc >= thr).mean())))
        if cond != "original":
            del S
    print(f"[fold {k}] done", flush=True)
    pd.DataFrame(rows).to_csv(f"results/tables/rq2_fp_control_seed{seed}_raw.csv", index=False)

res = pd.DataFrame(rows)
print(res.groupby(["detector", "version", "condition"])["fpr"].agg(
    lambda s: f"{s.mean():.3f}±{s.std():.3f}" if len(s) > 1 else f"{s.mean():.3f}"))