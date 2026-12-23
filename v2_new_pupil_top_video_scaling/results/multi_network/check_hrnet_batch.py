"""After a batch of approach 1 (HRNet-W32's own frames) is labeled: report only, changes nothing.
usage: check_hrnet_batch.py <video number> <batch number>
1 labels: all frames there, points per keypoint, order (left/right, top/bottom), inside the image, points identical to the pre-label
2 overlap: frames equal to, or within 5 frames of, a frame used for scoring (test50, val20, final check, whole-video sample)"""
import sys, glob, cv2, numpy as np, pandas as pd
from pathlib import Path
v,b=int(sys.argv[1]),int(sys.argv[2]); V=Path.home()/"Desktop/生物/v2_new_pupil_top_video_scaling"
U=next(V.glob(f"{v}_*")); D=U/f"training-data/labels_hrnet_w32/batch{b:02d}"; R=V/"results"
f=D/"CollectedData_Zhiheng.h5"
if not f.exists(): sys.exit(f"NOT SAVED YET: {f}")
num=lambda n:int(Path(n).name[3:-4]); name=lambda i:i[-1] if isinstance(i,tuple) else Path(str(i)).name
d=pd.read_hdf(f); d.index=[name(i) for i in d.index]; imgs=sorted(p.name for p in D.glob("img*.png")); bad=[]
print(f"{U.name} batch{b:02d}: {len(d)} rows, {len(imgs)} images, missing rows {sorted(set(imgs)-set(d.index))}")
P=d.droplevel(0,axis=1) if d.columns.nlevels==3 else d
g=lambda n,k:P.loc[n,k][["x","y"]].to_numpy(float)
H,W=cv2.imread(str(D/imgs[0])).shape[:2]; KP=list(dict.fromkeys(P.columns.get_level_values(0)))
m=D/"machinelabels.h5"; M=None
if m.exists(): M=pd.read_hdf(m); M.index=[name(i) for i in M.index]; M=M.droplevel(0,axis=1) if M.columns.nlevels==3 else M
same=tot=0
for n in d.index:
    for k in KP:
        x,y=g(n,k)
        if np.isnan(x): continue
        tot+=1
        if not(0<=x<W and 0<=y<H): bad.append(f"{n} {k} outside the image")
        if M is not None and n in M.index and abs(M.loc[n,k]["x"]-x)+abs(M.loc[n,k]["y"]-y)<1e-6: same+=1
    for a,c,i in [("pupil_left","pupil_right",0),("eye_nasal_corner","eye_temporal_corner",0),("pupil_top","pupil_bottom",1),("eyelid_top","eyelid_bottom",1)]:
        if g(n,a)[i]>=g(n,c)[i]: bad.append(f"{n} {a} not before {c}")
print("points labeled:",tot,"of",8*len(d),"| empty per keypoint:",{k:int(P[k]["x"].isna().sum()) for k in KP if P[k]["x"].isna().any()},f"| exactly as pre-labeled: {same}")
print("PROBLEMS:",bad or "none")
S={"test50":{num(p.name) for p in (U/"training-data/labels/test50").glob("img*.png")},"val20":{num(p.name) for p in (U/"training-data/labels/val20").glob("img*.png")}}
# every LABELED check set has a per_frame.csv; the unlabeled ones (selection_key.csv only) are never opened here
for p in sorted((R/f"blind_test/video{v:02d}").rglob("per_frame.csv"))+[R/f"wrong_share/video{v:02d}/per_frame.csv"]:
    if p.exists():
        k=str(p.parent.relative_to(R))
        t=pd.read_csv(p); c=next((c for c in ("frame","video_frame","frame_number") if c in t),None); print("  ",k,"column",c,"frames",t[c].nunique() if c else list(t)); S[k]=set(t[c]) if c else set()
for n in sorted(num(i) for i in imgs):
    for k,s in S.items():
        q=[int(a) for a in s if abs(a-n)<=5]
        if q: print("OVERLAP: picked frame",n,k,q,"(SAME FRAME)" if n in q else "")
