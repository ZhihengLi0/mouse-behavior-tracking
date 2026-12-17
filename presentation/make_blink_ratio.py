"""Open / not open with one threshold in percent of the eye width, the same number for every mouse (slide 16 and its backup).

Opening O = y(eyelid_bottom) - y(eyelid_top) of the model after one turn of the loop, on the frames judged by eye (values in
results/outputs_after_loop/judged_frames_in_training.csv; only frames with plausible eyelid points). Eye width = the video's
median corner-to-corner distance (same model, every frame). Not open = O < RATIO * eye width.

How the number was chosen (results/blink_eyelid_distance/README.md):
  step 1  2026-10-06: frames of videos 0-13 judged by eye, blind; every line tried, the best one is 0.347 -> 35 %
  step 2  2026-10-12: a second blind sample, videos 14-18, not used to choose the line; the same line is tested on it
The per-mouse pixel thresholds (155 and 153 px) stay as they are in results/. This adds stats.json["blink_ratio"] and
figures/backup_fig_open_threshold.png. Run in the DEEPLABCUT environment (reads the h5 predictions).
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RATIO, LAST_STEP1 = 0.35, 13
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
J = pd.read_csv(os.path.join(ROOT, "v2_new_pupil_top_video_scaling", "results", "outputs_after_loop", "judged_frames_in_training.csv"))
judged_all = len(J)
J = J[J.trusted_now].copy()
width = {}
for v in sorted(J.video.unique()):
    h = glob.glob(os.path.join(ROOT, "local_data", "self_training", "video%02d" % v, "round1_formal", "predictions", "*.h5"))
    assert len(h) == 1, (v, h)
    d = pd.read_hdf(h[0])
    d.columns = pd.MultiIndex.from_tuples([c[-2:] for c in d.columns])
    a, b = d["eye_nasal_corner"], d["eye_temporal_corner"]
    width[v] = float(np.median(np.hypot(a.x - b.x, a.y - b.y)))
J["share"] = 100 * J.O_now / J.video.map(width)
J["no"] = J.notopen.astype(bool)
J["ok"] = (J.share < 100 * RATIO) == J.no


def row(g):
    return {"frames": int(len(g)), "not_open": int(g.no.sum()), "right": int(g.ok.sum()), "accuracy_pct": round(100 * float(g.ok.mean()))}


one, two = J[J.video <= LAST_STEP1], J[J.video > LAST_STEP1]
out = {"ratio_pct": round(100 * RATIO), "judged_all": judged_all, **row(J), "step1": row(one), "step2": row(two),
       **{m: row(J[J.mouse == m]) for m in ("Pluto", "Terra", "mouse A")}}
p = os.path.join(HERE, "stats.json")
raw = open(p).read()
st = json.loads(raw)
st["blink_ratio"] = out
open(p, "w").write(json.dumps(st, indent=1, ensure_ascii=False) + ("\n" if raw.endswith("\n") else ""))
print(json.dumps(out))

plt.rcParams.update({"font.family": "Arial", "font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
BLUE, BROWN = "#4e79a7", "#a9672b"
fig, ax = plt.subplots(1, 2, figsize=(13, 4.7), sharex=True, constrained_layout=True)
bins = np.arange(0, 76, 2.5)
for k, (g, head) in enumerate(((one, "Step 1: choose the line\n%d frames, videos 0 to %d" % (len(one), LAST_STEP1)),
                              (two, "Step 2: test the same line on new frames\n%d frames, videos %d to 18" % (len(two), LAST_STEP1 + 1)))):
    ax[k].hist([g.share[g.no], g.share[~g.no]], bins=bins, stacked=True, color=[BROWN, BLUE], edgecolor="white", linewidth=1,
               label=["judged not open (%d)" % g.no.sum(), "judged open (%d)" % (~g.no).sum()])
    top = ax[k].get_ylim()[1] * 1.12
    ax[k].set_ylim(0, top)
    ax[k].axvline(100 * RATIO, color="#222222", ls="--", lw=2)
    ax[k].text(100 * RATIO - 1, top * 0.97, "%d%%" % (100 * RATIO), ha="right", va="top", fontsize=16, fontweight="bold")
    ax[k].set_title(head, fontsize=16)
    ax[k].set_xlabel("eye opening, % of the eye width")
    ax[k].legend(frameon=False, loc="upper right", fontsize=13, title="right on %d of %d = %.0f%%" % (g.ok.sum(), len(g), 100 * g.ok.mean()), title_fontsize=15)
    ax[k].set_xlim(0, 75)
ax[0].set_ylabel("frames judged by eye")
assert J.share.between(0, 75).all(), J.share.describe()
fig.savefig(os.path.join(HERE, "figures", "backup_fig_open_threshold.png"))
