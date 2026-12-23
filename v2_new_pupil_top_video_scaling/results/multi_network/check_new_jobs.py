"""Read-only check of the added jobs on the lab machine (does not touch the DeepLabCut project, a training is running)."""
import glob,sys,pandas as pd
from pathlib import Path
H=Path.home()/"zhiheng_mouse/v2_new_pupil_top_video_scaling"; T=H.parent/"tools"
def names(d):
    t=pd.read_hdf(glob.glob(str(d/"CollectedData_*.h5"))[0]); n=[i[-1] if isinstance(i,tuple) else Path(str(i)).name for i in t.index]
    assert all((d/x).exists() for x in n),d; return n
for l in open(T/"new_jobs.txt"):
    u,st,sh,root,tag,pf=l.split(); v=u.split("_")[0]
    L=[f"{a}/{x}" for p in (T/pf).read_text().split() for a,k in [p.split(":")] for b in range(1,int(k)+1) for x in names(H/a/f"training-data/labels/batch{b:02d}")]
    own=[f"{u}/{x}" for b in range(1,int(st)+1) for x in names(H/u/f"training-data/labels/batch{b:02d}")]
    ref=(T/f"ref_shared{v}.txt").read_text().split(); val=names(H/u/"training-data/labels/val20"); te=names(H/u/"training-data/labels/test50")
    print(v,"train",len(L+own),"own",len(own),"same as ResNet-50:",sorted(L+own)==ref,"val",len(val),"test",len(te),"leak",len(set(x.split('/')[1] for x in own)&set(val+te)),"results dir",(H/u/"results").is_dir(),"prior empty" if not L else "")
