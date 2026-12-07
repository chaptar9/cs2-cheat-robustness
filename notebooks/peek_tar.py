import tarfile, io
import pandas as pd

path = r"data\raw\context256\context_windows_256.tar"
print("Reading:", path)

count = 0
with tarfile.open(path, "r|") as tf:
    for m in tf:
        if not m.isfile():
            continue
        count += 1
        if count <= 25:
            print(m.name, m.size)
        if m.name.endswith(".parquet") and count <= 25:
            df = pd.read_parquet(io.BytesIO(tf.extractfile(m).read()))
            print("\nFIRST PARQUET:", m.name)
            print("shape:", df.shape)
            print(df.dtypes)
            print(df.head(3).T)
            break
        if count > 200:
            print("No parquet found in first 200 entries")
            break