"""Where the range on the summary slide comes from: wrong frames in the whole video, plateau model and after one turn of
the loop, the four videos checked (backup of slide 18). Numbers from stats.json["whole_video"] (make_figures.py); the
weight of one wrong frame in the stable layer of video 10 from results/remaining_wrong/by_layers.csv, written to
stats.json["whole_video_range"]. Draws figures/backup_fig_whole_video_range.png. Run in the DEEPLABCUT environment.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
GRAY, ROSE, DARK = "#6E6E6E", "#C978A6", "#333333"          # the colours of slide 13
plt.rcParams.update({"font.family": "Arial", "font.size": 17, "axes.spines.top": False, "axes.spines.right": False})
st = json.load(open(os.path.join(HERE, "stats.json")))
W = st["whole_video"]["by_video"]
VID = [str(v) for v in st["whole_video"]["videos"]]
fig, ax = plt.subplots(figsize=(12.8, 4.6))
for j, (m, lab, c) in enumerate((("teacher", "plateau model", GRAY), ("round1_formal", "after one turn of the loop", ROSE))):
    xs = np.arange(len(VID)) + (j - 0.5) * 0.36
    ys = [W[v][m]["pct"] for v in VID]
    ax.bar(xs, ys, 0.33, color=c, label=lab)
    for x, v in zip(xs, VID):
        d = W[v][m]
        ax.plot([x, x], [d["lo"], d["hi"]], color="#A8A8A8", lw=1.4)
        ax.text(x + 0.015, d["pct"] + 0.12, "%.1f%%" % d["pct"], ha="center", fontsize=17, color=DARK, fontweight="bold" if j else "normal",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.9))
ax.set_xticks(range(len(VID))); ax.set_xticklabels(["video " + v for v in VID])
ax.set_ylim(0, 9.6); ax.set_ylabel("wrong frames in\nthe whole video, %")
ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=16, bbox_to_anchor=(1.0, 1.12))
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "backup_fig_whole_video_range.png"), dpi=180)

b = pd.read_csv(os.path.join(HERE, "..", "v2_new_pupil_top_video_scaling", "results", "remaining_wrong", "by_layers.csv"))
loop = {v: W[v]["round1_formal"] for v in VID}
hi, lo = max(VID, key=lambda v: loop[v]["pct"]), min(VID, key=lambda v: loop[v]["pct"])
r = b[(b.video == int(hi)) & (b.model == "round1_formal")].iloc[0]
part = [p.split() for p in r.counts.split(";") if p.split()[0] == "E"][0]                       # "E 1/73 x 93.88%"
wrong, checked = (int(x) for x in part[1].split("/")); share = float(part[3].rstrip("%"))
st["whole_video_range"] = {"lowest_video": lo, "lowest_pct": loop[lo]["pct"], "highest_video": hi, "highest_pct": loop[hi]["pct"],
                           "hi_min": min(x["hi"] for x in loop.values()), "hi_max": max(x["hi"] for x in loop.values()),
                           "stable_wrong": wrong, "stable_checked": checked, "stable_share_pct": share,
                           "stable_points": round(share * wrong / checked, 1)}
json.dump(st, open(os.path.join(HERE, "stats.json"), "w"), indent=1, ensure_ascii=False)
print(st["whole_video_range"])
