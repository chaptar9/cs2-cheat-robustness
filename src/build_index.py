import tarfile, re
import pandas as pd

TAR = r"data\raw\context256\context_windows_256.tar"
OUT = r"data\processed\index.csv"
pat = re.compile(r"file_(\d+)-Player_(\d+)-kill_(\d+)")

rows, bad = [], []
with tarfile.open(TAR, "r:") as tf:          # non-streaming: headers par seek karta hai, tez
    for m in tf:
        if not m.isfile() or not m.name.endswith(".parquet"):
            continue
        parts = m.name.split("/")
        fname = parts[-1]
        mt = pat.search(fname)
        if not mt:
            bad.append(m.name)
            continue
        rows.append(dict(
            name=m.name,
            folder=parts[-2],
            aug="_aug" in fname,
            file_id=int(mt.group(1)),
            player=int(mt.group(2)),
            kill=int(mt.group(3)),
            offset=m.offset_data,
            size=m.size,
        ))

df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
print("Total parquet:", len(df), "| unparsed names:", len(bad))
if bad:
    print("Sample unparsed:", bad[:5])

print("\n== Count by folder x aug ==")
print(df.groupby(["folder", "aug"]).size())

print("\n== Sample names ==")
for (f, a), g in df.groupby(["folder", "aug"]):
    print(f, "aug=", a, "->", g["name"].iloc[0].split("/")[-1])

orig = df[~df["aug"]]
print("\n== Original windows: unique file_ids per folder ==")
ids = {f: set(g["file_id"]) for f, g in orig.groupby("folder")}
for f, s in ids.items():
    print(f, len(s))
if len(ids) >= 2:
    keys = list(ids)
    print("Overlap of file_ids between", keys[0], "and", keys[1], ":",
          len(ids[keys[0]] & ids[keys[1]]))