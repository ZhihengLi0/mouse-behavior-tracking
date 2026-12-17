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
rng = np.random.default_rng(0)                                            # height inside a row is only there to keep the dots apart
fig, ax = plt.subplots(1, 2, figsize=(13, 4.7), sharex=True, sharey=True, constrained_layout=True)
for k, (g, head) in enumerate(((one, "Step 1: choose the line\n%d frames, videos 0 to %d" % (len(one), LAST_STEP1)),
                              (two, "Step 2: test the same line on new frames\n%d frames, videos %d to 18" % (len(two), LAST_STEP1 + 1)))):
    for y, sel, c in ((1, ~g.no, BLUE), (0, g.no, BROWN)):
        yy = y + rng.uniform(-0.27, 0.27, int(sel.sum()))
        wrong = ~g.ok[sel]
        ax[k].scatter(g.share[sel], yy, s=46, color=c, alpha=0.75, edgecolor="none")
        drawn = ax[k].collections[-1].get_offsets()                       # every judged frame really is one visible dot
        assert len(drawn) == sel.sum() and np.isfinite(drawn).all() and ((drawn[:, 0] > 0) & (drawn[:, 0] < 75)).all()
        print("panel %d, %s: %d dots drawn, %d different positions" % (k + 1, "open" if y else "not open", len(drawn), len(np.unique(drawn.round(6), axis=0))))
        ax[k].text(1, y + 0.33, "%d dots" % sel.sum(), ha="left", va="center", fontsize=15, color=c, fontweight="bold")
        ax[k].scatter(g.share[sel][wrong], yy[wrong.to_numpy()], s=46, facecolor="none", edgecolor="#111111", linewidth=1.5)
    ax[k].axvline(100 * RATIO, color="#222222", ls="--", lw=2)
    ax[k].text(100 * RATIO + 1, 1.62, "%d%%" % (100 * RATIO), ha="left", va="top", fontsize=17, fontweight="bold")
    ax[k].text(74, 0.5, "right on %d of %d = %.0f%%\nblack ring = wrong side" % (g.ok.sum(), len(g), 100 * g.ok.mean()), ha="right", va="center", fontsize=14)
    ax[k].set_title(head, fontsize=16)
    ax[k].set_xlabel("eye opening, % of the eye width")
    ax[k].set_xlim(0, 75); ax[k].set_ylim(-0.5, 1.65)
ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(["I judged:\nnot open", "I judged:\nopen"], fontsize=16)
for lab, c in zip(ax[0].get_yticklabels(), (BROWN, BLUE)):
    lab.set_color(c)
assert J.share.between(0, 75).all(), J.share.describe()
fig.savefig(os.path.join(HERE, "figures", "backup_fig_open_threshold.png"))
