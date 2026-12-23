"""Rebuild the DeepLabCut table (.h5) from its _full.pickle, same layout as create_df_from_prediction."""
import sys, pickle, numpy as np, pandas as pd
from pathlib import Path
def build(pkl, meta):
    d = pickle.load(open(pkl, "rb")); m = pickle.load(open(meta, "rb"))["data"]
    names = d["metadata"]["all_joints_names"]; n = d["metadata"]["nframes"]; w = d["metadata"]["key_str_width"]
    a = np.empty((n, len(names), 3), dtype=np.float32)
    for i in range(n):
        f = d["frame" + str(i).zfill(w)]
        a[i, :, :2] = [c[0] for c in f["coordinates"][0]]; a[i, :, 2] = [c[0][0] for c in f["confidence"]]
    cols = pd.MultiIndex.from_product([[m["Scorer"]], names, ["x", "y", "likelihood"]], names=["scorer", "bodyparts", "coords"])
    return pd.DataFrame(a.reshape(n, -1), columns=cols, index=range(n))
def pair(folder):
    p = next(Path(folder).glob("*_full.pickle")); return p, Path(str(p).replace("_full.pickle", "_meta.pickle")), Path(str(p).replace("_full.pickle", ".h5"))
p, q, h = pair(sys.argv[1]); ref = pd.read_hdf(h); df = build(p, q)
print("video 0 check:", df.shape, ref.shape, "| columns equal", df.columns.equals(ref.columns), "| dtypes", set(map(str, ref.dtypes)), "| max diff", float(np.nanmax(np.abs(df.values - ref.values))), "| identical", df.equals(ref))
assert df.equals(ref)
p, q, h = pair(sys.argv[2]); assert not h.exists(), "h5 exists already"
df = build(p, q); df.to_hdf(h, key="df_with_missing", format="table", mode="w")
back = pd.read_hdf(h); print("video 1 written:", h.name, back.shape, "| scorer", back.columns[0][0], "| NaN", int(back.isna().sum().sum()))
