"""Pre-labels for a picked batch taken from the whole-video predictions of the model that picked it (labeling aid only).
Same layout as make_prelabels.py --new-standard-model; the model itself is on the lab machine.  usage: <batch folder> <h5>"""
import sys, pandas as pd
from pathlib import Path
f=Path(sys.argv[1]); d=pd.read_hdf(sys.argv[2])
assert not list(f.glob("CollectedData*")) and not (f/"machinelabels.h5").exists()
n=sorted(p.name for p in f.glob("img*.png")); k=[int(x[3:-4]) for x in n]; assert len(n)==20 and max(k)<len(d)
m=d.loc[k].astype(float); m.index=pd.MultiIndex.from_tuples([("labeled-data",f.name,x) for x in n])
m.to_hdf(f/"machinelabels.h5",key="df_with_missing",mode="w"); m.to_csv(f/"machinelabels.csv"); print(f.parts[-4],len(m),"pre-labeled, lowest confidence %.2f"%m.xs("likelihood",axis=1,level=-1).min().min())
