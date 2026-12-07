import io
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from tqdm import tqdm

cfg = yaml.safe_load(open("configs/config.yaml"))
cols = cfg["columns"]["all"]
TAR = cfg["paths"]["tar"]
OUT = cfg["paths"]["processed"]
L, F = cfg["window"]["length"], len(cols)

idx = pd.read_csv(f"{OUT}/index.csv")
idx = idx[~idx["aug"]].copy()
idx["label"] = (idx["folder"] == "cheater").astype(np.int8)
idx = idx.sort_values("offset").reset_index(drop=True)   # tar mein sequential order
N = len(idx)
print("Original windows:", N, "| cheater:", int(idx["label"].sum()))

X = np.lib.format.open_memmap(f"{OUT}/sequences.npy", mode="w+",
                              dtype=np.float32, shape=(N, L, F))
with open(TAR, "rb") as f:
    for i, r in enumerate(tqdm(idx.itertuples(index=False), total=N)):
        f.seek(r.offset)
        t = pq.read_table(io.BytesIO(f.read(r.size)), columns=cols)
        a = t.to_pandas()[cols].to_numpy(dtype=np.float32)
        assert a.shape == (L, F), (r.name, a.shape)
        X[i] = a
X.flush()

meta = idx[["name", "folder", "label", "file_id", "player", "kill"]]
meta.to_parquet(f"{OUT}/meta.parquet", index=False)

# ---- sanity checks ----
print("\nNaN count:", int(np.isnan(X).sum()))
mn = np.full(F, np.inf); mx = np.full(F, -np.inf)
for s in range(0, N, 5000):
    c = X[s:s + 5000]
    mn = np.minimum(mn, c.min(axis=(0, 1))); mx = np.maximum(mx, c.max(axis=(0, 1)))
pd.DataFrame({"col": cols, "min": mn, "max": mx}).to_csv(f"{OUT}/col_ranges.csv", index=False)
print("Column min/max saved to col_ranges.csv")

k = cols.index("attacker_kill")
print("attacker_kill mean at tick 224:", float(X[:2000, 224, k].mean()),
      "| mean at tick 100:", float(X[:2000, 100, k].mean()))
print("Unique file_ids:", meta["file_id"].nunique())
print(meta["label"].value_counts())