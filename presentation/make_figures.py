#!/usr/bin/env python3
"""Figures and numbers of the talk.

    /Users/lizhiheng/miniforge3/envs/DEEPLABCUT/bin/python make_figures.py

Reads the result tables of ../v2_new_pupil_top_video_scaling/results and the page figures of ../report/assets,
writes figures/ (page figures copied unchanged, crops of page figures, and a few diagrams and charts drawn for the
talk where the page has no single figure) and stats.json.
Every number shown on a slide or said in the script is in stats.json; nothing is typed into the deck.
No model is run and no existing file is changed.
"""
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "v2_new_pupil_top_video_scaling", "results")
ASSETS = os.path.join(ROOT, "report", "assets")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

NAVY, DARK, GRAY, LIGHT = "#1F3864", "#333333", "#8A8A8A", "#C9CED6"
RED, ROSE, PURPLE, BROWN, BLUE = "#C0392B", "#C978A6", "#5B4A9E", "#A8672B", "#4E79A7"
MOUSE_COL = {"mouse A": "#8A8A8A", "Pluto": "#4E79A7", "Terra": "#C978A6"}
plt.rcParams.update({"font.family": "Arial", "font.size": 17, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555555", "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.08})


def R(*p):
    return os.path.join(RES, *p)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("wrote figures/" + name)


st = {}
_old = os.path.join(HERE, "stats.json")
for _k in ("blink_ratio", "whole_video_range"):      # written by make_blink_ratio.py and make_whole_video_range.py
    if os.path.exists(_old) and _k in json.load(open(_old)):
        st[_k] = json.load(open(_old))[_k]

# ───────────────────────────────────────────────────────────── data and labels per video
ew = pd.read_csv(R("error_tier", "eye_width.csv"))
pl = pd.read_csv(R("labels_to_plateau.csv"))
st["data"] = {
    "videos": int(len(ew)), "mice": int(ew.mouse.nunique()), "frames_total": int(ew.frames.sum()),
    "frames_per_long_video": int(ew.frames.max()), "frames_video0": int(ew.frames.min()),
    "videos_per_mouse": {m: int(n) for m, n in ew.mouse.value_counts().items()},
    "eye_width_px_min": float(ew.eye_width_px.min()), "eye_width_px_max": float(ew.eye_width_px.max()),
    "fps": 60, "minutes_long_video": round(float(ew.frames.max()) / 60 / 60, 1),
}
lab = pl.labels_at_plateau.astype(int)
st["labels"] = {
    "per_video": lab.tolist(), "sum": int(lab.sum()), "median": float(lab.median()), "max": int(lab.max()),
    "videos_le_40": int((lab <= 40).sum()), "videos_le_20": int((lab <= 20).sum()),
    "videos_0": int((lab == 0).sum()),
    "plateau_px_min": float(pl.plateau_median_px.min()), "plateau_px_max": float(pl.plateau_median_px.max()),
    "plateau_px_median": float(pl.plateau_median_px.median()),
    "pluto_first": {"video": 1, "labels": int(pl.labels_at_plateau[1]), "zero_px": float(pl.zero_label_px[1]),
                    "plateau_px": float(pl.plateau_median_px[1])},
    "terra_first": {"video": 11, "labels": int(pl.labels_at_plateau[11]), "zero_px": float(pl.zero_label_px[11]),
                    "plateau_px": float(pl.plateau_median_px[11])},
}

fig, ax = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1, 1]})
x = np.arange(len(pl))
cols = [MOUSE_COL[m] for m in pl.mouse]
ax[0].bar(x, lab, color=cols, width=0.72)
for i, v in enumerate(lab):
    ax[0].text(i, v + 2, str(v), ha="center", va="bottom", fontsize=13, color=DARK)
ax[0].set_xticks(x); ax[0].set_xticklabels([str(i) for i in x], fontsize=13)
ax[0].set_xlabel("video"); ax[0].set_ylabel("labeled frames to reach the plateau")
ax[0].set_ylim(0, 95); ax[0].set_yticks([0, 20, 40, 60, 80])
for m, c in MOUSE_COL.items():
    ax[0].bar([0], [0], color=c, label=m)
ax[0].legend(frameon=False, fontsize=14, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handlelength=1.0, columnspacing=1.0)
z = pl.zero_label_px.copy()
ax[1].scatter(x[z.notna()], z[z.notna()], s=70, facecolors="none", edgecolors=GRAY, linewidths=2, label="before its own labels")
ax[1].scatter(x, pl.plateau_median_px, s=70, color=NAVY, label="at the plateau")
for i in x[z.notna()]:
    ax[1].plot([i, i], [z[i], pl.plateau_median_px[i]], color=LIGHT, lw=1.5, zorder=0)
ax[1].set_yscale("log"); ax[1].set_yticks([3, 10, 30, 100, 200]); ax[1].set_yticklabels(["3", "10", "30", "100", "200"])
ax[1].set_xticks(x); ax[1].set_xticklabels([str(i) for i in x], fontsize=13)
ax[1].set_xlabel("video"); ax[1].set_ylabel("median error on 50 test frames, px")
ax[1].legend(frameon=False, fontsize=14, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=1.0)
fig.tight_layout(w_pad=2.5)
save(fig, "labels_to_plateau.png")

# transfer: the last model of the sequence on every video's test frames
cm = pd.read_csv(R("cross_video_matrix.csv"))
main = cm[cm.subset.isna()] if "subset" in cm else cm
last = main[main.total_labels == main.total_labels.max()]
last = last[last.shuffle == last.shuffle.max()]
order = {u: i for i, u in enumerate(pl.unit)}
last = last.assign(v=last.test_unit.map(order)).dropna(subset=["v"]).sort_values("v")
if len(last) == len(pl):
    st["transfer"] = {"last_model_shuffle": int(last.shuffle.iloc[0]), "last_model_labels": int(last.total_labels.iloc[0]),
                      "px_min": float(last.median_frame_rmse_px.min()), "px_max": float(last.median_frame_rmse_px.max()),
                      "px_median": float(last.median_frame_rmse_px.median()),
                      "videos_within_20pct_of_own_plateau": int((last.median_frame_rmse_px.values <= 1.2 * pl.plateau_median_px.values).sum())}
    _ex = 4                                         # worked example on the back-test slide: the first video that carries labels only up to its plateau
    _e0, _e1 = float(pl.plateau_median_px.values[_ex]), float(last.median_frame_rmse_px.values[_ex])
    st["transfer"].update({"example_video": _ex, "example_plateau_px": _e0, "example_last_px": _e1, "example_pct_above_plateau": int(round(100 * (_e1 / _e0 - 1)))})
else:
    print("transfer figure skipped: last model has %d rows" % len(last))

# ───────────────────────────────────────────────────────────── wrong frames, finders, repair
tier = pd.read_csv(R("error_tier", "tier.csv")).iloc[0]
te = pd.read_csv(R("error_tier", "truth_errors.csv"))
st["wrong"] = {"line": float(tier.line_eye_widths), "truth_frames": int(tier.truth_frames), "wrong_frames": int(tier.wrong_frames),
               "last_below_pct": round(float(tier.last_frame_below) * 100, 1), "first_above_pct": round(float(tier.first_frame_above) * 100, 1),
               "line_px_median": float(tier.line_px_median), "line_px_min": float(tier.line_px_min), "line_px_max": float(tier.line_px_max),
               "videos_with_wrong": int(len(str(tier.wrong_per_video).split()))}
assert int((te.error_rel > tier.line_eye_widths).sum()) == st["wrong"]["wrong_frames"]

fd = pd.read_csv(R("flag_and_repair", "all_videos", "finders.csv")).set_index("finder")
st["finders"] = {k: {"wrong_found": int(fd.wrong_flagged[k]), "wrong_total": int(fd.wrong_before[k]), "good_flagged": int(fd.good_flagged[k]),
                     "flagged_pct": round(float(fd.flagged_pct[k]), 1)} for k in ("fit", "pca", "either")}
st["finders"]["good_total"] = int(fd.truth_frames["fit"] - fd.wrong_before["fit"])
st["finders"]["frames"] = int(fd.frames["fit"])
assert st["finders"]["frames"] == st["data"]["frames_total"]
dg = pd.read_csv(R("finder_comparison", "disagreement_review", "result.csv")).set_index("group")
st["disagree"] = {k: {"judged": int(dg.judged[g]), "wrong": int(dg.wrong[g]), "fine": int(dg.fine[g]), "cannot_tell": int(dg.cannot_tell[g]),
                      "est_wrong_all_videos": int(round(dg.est_wrong_frames_all_videos[g], -2))}
                  for k, g in (("pca_only", "flagged by the PCA only"), ("fit_only", "flagged by fitting only"))}
fig, ax = plt.subplots(1, 3, figsize=(13.0, 4.3))
names, keys, cc = ["fitting", "PCA", "either"], ["fit", "pca", "either"], [BLUE, ROSE, NAVY]
for a, col, ttl, top in ((ax[0], "wrong_found", "wrong truth frames found\n(of %d)" % st["finders"]["fit"]["wrong_total"], 27),
                         (ax[1], "good_flagged", "right truth frames flagged\n(of %d)" % st["finders"]["good_total"], 48),
                         (ax[2], "flagged_pct", "share of all frames flagged\n(%)", 5.2)):
    vals = [st["finders"][k][col] for k in keys]
    a.bar(names, vals, color=cc, width=0.6)
    for i, v in enumerate(vals):
        a.text(i, v + top * 0.02, ("%.1f" % v) if col == "flagged_pct" else str(v), ha="center", fontsize=16, color=DARK)
    a.set_title(ttl, fontsize=16, color=DARK); a.set_ylim(0, top); a.tick_params(axis="x", labelsize=16)
fig.tight_layout(w_pad=2.0)
save(fig, "finders.png")

fr = pd.read_csv(R("flag_and_repair", "all_videos", "full_repair.csv")).set_index("run").loc["smallest"]
sp = pd.read_csv(R("flag_and_repair", "spotcheck_review", "spotcheck_review_result.csv"))
sp = sp[sp.video.astype(str) == "all"].iloc[0]
st["repair"] = {"wrong_before": int(fr.wrong_before), "repaired_to_good": int(fr.wrong_repaired_to_good), "still_flagged": int(fr.wrong_still_flagged),
                "called_closed": int(fr.wrong_closed), "wrong_after": int(fr.wrong_after), "good_made_worse": int(fr.good_made_worse),
                "good_pushed_over_line": int(fr.good_pushed_over_line), "whole_video_repaired_pct": round(float(fr.repaired_pct), 1),
                "whole_video_still_flagged_pct": round(float(fr.flagged_not_repaired_pct), 1),
                "eye_shown": int(sp.repaired_shown), "eye_right": int(sp.repaired_right), "eye_closer": int(sp.repaired_better_not_right),
                "eye_not_better": int(sp.repaired_no), "still_flagged_shown": int(sp.flagged_shown), "still_flagged_really_wrong": int(sp.flagged_really_wrong)}

# ───────────────────────────────────────────────────────────── the loop on all videos
fl = pd.read_csv(R("self_training", "final_loop_summary.csv"))
al = fl[fl.video.astype(str) == "all"].set_index("comparison")


def cmp_(name):
    r = al.loc[name]
    return {"frames": int(r.frames), "wrong_before": int(r.wrong_a), "wrong_after": int(r.wrong_b),
            "wrong_to_right": int(r.a_wrong_b_right), "right_to_wrong": int(r.a_right_b_wrong),
            "videos_better": int(r.videos_better), "videos_worse": int(r.videos_worse), "videos_same": int(r.videos_same),
            "sign_p": float(r.sign_p), "verdict": str(r.verdict)}


st["loop"] = {"turn1": cmp_("start -> turn 1"), "turn2": cmp_("turn 1 -> turn 2"), "turn3": cmp_("turn 2 -> turn 3"),
              "truth": [int(al.loc["start -> turn 1 (truth frames)"].wrong_a), int(al.loc["start -> turn 1 (truth frames)"].wrong_b),
                        int(al.loc["turn 1 -> turn 2 (truth frames)"].wrong_b), int(al.loc["turn 2 -> turn 3 (truth frames)"].wrong_b)],
              "seed_band": float(al.loc["start -> turn 1"].seed_band),
              # turn 2: the change in wrong check frames and the band a different random seed alone gives on those frames
              "seed_band_turn2": float(al.loc["turn 1 -> turn 2"].seed_band),
              "turn2_fewer_wrong": int(al.loc["turn 1 -> turn 2"].wrong_a - al.loc["turn 1 -> turn 2"].wrong_b)}
tf = al.loc[["start -> turn 1 (truth frames)", "turn 1 -> turn 2 (truth frames)", "turn 2 -> turn 3 (truth frames)"]]
st["loop"]["flagged_mean_pct"] = [round(float(tf.flagged_a.iloc[0]), 1)] + [round(float(v), 1) for v in tf.flagged_b]      # fitting + PCA, mean of the 19 videos
st["loop"]["truth_median_error_pct"] = [round(float(tf.median_a.iloc[0]), 2)] + [round(float(v), 2) for v in tf.median_b]
# per video: is the median error on the truth frames higher after turn 3 than after turn 1? Read with the project's own
# function (scripts/final_loop_summary.truth_table: one row per video and turn from each model's eval.csv), no new formula.
import sys

sys.path.insert(0, os.path.join(ROOT, "v2_new_pupil_top_video_scaling", "scripts"))
import final_loop_summary  # noqa: E402

tm = final_loop_summary.truth_table().pivot(index="video", columns="turn", values="median_pct")
st["loop"]["median_error_turn3_vs_turn1"] = {"videos": int(len(tm)), "higher": int((tm[3] > tm[1]).sum()), "lower": int((tm[3] < tm[1]).sum()),
                                             "same": int((tm[3] == tm[1]).sum())}
st["loop"]["turn3_videos_labeled"] = int(al.loc["turn 2 -> turn 3"].videos_better + al.loc["turn 2 -> turn 3"].videos_worse + al.loc["turn 2 -> turn 3"].videos_same)
cost = pd.read_csv(R("self_training", "final_loop_cost.csv"))
c1 = cost[(cost.turn == 1) & (cost.video != 0)]
st["loop"]["cost"] = {"model_frames_turn1_median": int(c1.frames_from_the_model.median()),
                      "model_frames_later_median": int(cost[(cost.turn > 1) & (cost.video != 0)].frames_from_the_model.median()),
                      "train_min_median": int(round(c1.train_minutes.median())), "predict_min_median": int(round(c1.predict_minutes.median())),
                      "hours_per_video_turn": round(float((c1.train_minutes + c1.predict_minutes).median()) / 60, 1)}
pv = fl[(fl.comparison == "start -> turn 1") & (fl.video.astype(str) != "all")].copy()
pv["v"] = pv.video.astype(int); pv = pv.sort_values("v")
assert int(pv.wrong_a.sum()) == st["loop"]["turn1"]["wrong_before"] and int(pv.wrong_b.sum()) == st["loop"]["turn1"]["wrong_after"]
st["loop"]["check_frames_per_video"] = [int(pv.frames.min()), int(pv.frames.max())]
# same numbers as the page figure fig_loop_final_check_turn1.png (wrong check frames per video, starting model and turn 1),
# drawn at slide size so that the bars and their numbers can be read from the back of the room
fig, ax = plt.subplots(figsize=(13.0, 4.9))
xv = np.arange(len(pv))
ax.bar(xv - 0.2, pv.wrong_a, 0.4, color="#6E6E6E", label="starting model (plateau)")
ax.bar(xv + 0.2, pv.wrong_b, 0.4, color=ROSE, label="after one turn")
for i, (a_, b_) in enumerate(zip(pv.wrong_a.astype(int), pv.wrong_b.astype(int))):
    ax.text(i - 0.2, a_ + 0.35, str(a_), ha="center", fontsize=14, color=DARK)
    ax.text(i + 0.2, b_ + 0.35, str(b_), ha="center", fontsize=14, color=DARK)
ax.set_xticks(xv); ax.set_xticklabels([str(v) for v in pv.v], fontsize=16)
ax.set_xlabel("video", fontsize=17); ax.set_ylabel("wrong check frames", fontsize=17)
ax.set_xlim(-0.6, len(pv) - 0.4); ax.set_ylim(0, float(pv.wrong_a.max()) + 3.5)
ax.grid(axis="y", color="#E4E4E4", lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=16, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.1))
save(fig, "check_turn1.png")

# which frames go into training: experiments on videos 1, 6, 8, 15 (34 blind frames each)
r2 = pd.read_csv(R("self_training", "round2_analysis", "summary.csv"))


def blind(model):
    d = r2[r2.model == model]
    assert sorted(d.video.unique()) == [1, 6, 8, 15], model
    return int(d.blind_wrong_34.sum()), int(d.blind_frames.sum())


st["training_sets"] = {"blind_frames": blind("teacher")[1], "start": blind("teacher")[0], "ordinary_only": blind("round1_every30")[0],
                       "repaired_only": blind("round1_repaired")[0], "both": blind("round1_both")[0],
                       "ordinary_only_turn2": blind("round2_every30")[0], "repaired_only_turn2": blind("round2_repaired")[0],
                       "both_turn2": blind("round2_both")[0]}
ts = st["training_sets"]
fig, ax = plt.subplots(figsize=(10.5, 4.5))
nm = ["plateau model\n(start)", "repaired frames\nonly", "frames not flagged\nonly", "both kinds"]
vv = [ts["start"], ts["repaired_only"], ts["ordinary_only"], ts["both"]]
ax.bar(nm, vv, color=["#6E6E6E", BROWN, BLUE, ROSE], width=0.6)
for i, v in enumerate(vv):
    ax.text(i, v + 1, str(v), ha="center", fontsize=18, color=DARK)
ax.set_ylabel("wrong frames of %d blind frames" % ts["blind_frames"]); ax.set_ylim(0, 56); ax.tick_params(axis="x", labelsize=15)
save(fig, "training_sets.png")

# ───────────────────────────────────────────────────────────── control without active learning, whole-video share
bl = pd.read_csv(R("remaining_wrong", "by_layers.csv"))
nv = pd.read_csv(R("self_training_noal", "noal_vs_al_summary.csv"))
VID = [9, 10, 15, 17]
# the talk concludes "we use one turn" (slide "Do more turns help?"), so every whole-video number it reports is the model after
# turn 1; the page figures on the slides still show all three turns
DIRECT, LOOPED = "round1_noal", "round1_formal"
MODELS = [("round0_noal", "20-label model", "#6E6E6E"), (DIRECT, "20 labels + one turn of the loop", BROWN),
          ("teacher", "plateau model (active learning)", "#222222"), (LOOPED, "plateau + one turn of the loop", ROSE)]
wv = {}
for v in VID:
    wv[str(v)] = {}
    for m, _, _ in MODELS:
        r = bl[(bl.video == v) & (bl.model == m)].iloc[0]
        e = nv[(nv.video == v) & (nv.model == m)]
        wv[str(v)][m] = {"pct": round(float(r.layers_corrected_pct), 2), "lo": round(float(r.layers_corrected_lo), 2),
                         "hi": round(float(r.layers_corrected_hi), 2), "frames": int(r.sample_frames + r.truth_frames_added),
                         "median_error_pct": float(e.truth_median_error_pct.iloc[0]) if len(e) else None}
direct = [wv[str(v)][DIRECT]["pct"] for v in VID]
plateau = [wv[str(v)]["teacher"]["pct"] for v in VID]
both = [wv[str(v)][LOOPED]["pct"] for v in VID]
dmed = [round(wv[str(v)][DIRECT]["median_error_pct"] - wv[str(v)]["teacher"]["median_error_pct"], 2) for v in VID]
dmed20 = [round(wv[str(v)]["round0_noal"]["median_error_pct"] - wv[str(v)]["teacher"]["median_error_pct"], 2) for v in VID]     # 20-label model against the plateau model
st["whole_video"] = {"videos": VID, "loop_turn": 1, "by_video": wv, "labeled_frames_per_video": [min(x["frames"] for x in wv[str(v)].values()) for v in VID],
                     "direct_min": min(direct), "direct_max": max(direct), "plateau_min": min(plateau), "plateau_max": max(plateau),
                     "plateau_loop_min": min(both), "plateau_loop_max": max(both),
                     "direct_hi_max": max(wv[str(v)][DIRECT]["hi"] for v in VID), "direct_hi_min": min(wv[str(v)][DIRECT]["hi"] for v in VID),
                     "median_error_gap_min": min(dmed), "median_error_gap_max": max(dmed),
                     "median_error_gap20_min": min(dmed20), "median_error_gap20_max": max(dmed20),
                     "direct_not_worse_than_plateau": int(sum(d <= p for d, p in zip(direct, plateau)))}
fig, ax = plt.subplots(figsize=(12.8, 4.7))
w = 0.2
for j, (m, lab_, c) in enumerate(MODELS):
    xs = np.arange(len(VID)) + (j - 1.5) * w
    ys = [wv[str(v)][m]["pct"] for v in VID]
    ax.bar(xs, ys, w * 0.92, color=c, label=lab_)
    for xi, v in zip(xs, VID):
        d = wv[str(v)][m]
        ax.plot([xi, xi], [d["lo"], d["hi"]], color="#9A9A9A", lw=1.2)
        ax.text(xi, d["pct"] + 0.12, "%.1f" % d["pct"], ha="center", fontsize=12, color=DARK,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
ax.set_xticks(np.arange(len(VID))); ax.set_xticklabels(["video %d" % v for v in VID])
ax.set_ylabel("wrong frames in the whole video, %"); ax.set_ylim(0, 9.6)
ax.legend(frameon=False, fontsize=14, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, columnspacing=1.2, handlelength=1.2)
save(fig, "whole_video.png")

# how the whole-video share is estimated: the five layers of one video (video 15), plateau model and plateau + loop
LAYERS = [("S4", "flagged 4 times of 4"), ("S23", "flagged 2 or 3 times"), ("S1", "flagged once"),
          ("D", "never flagged,\ntwo models disagree"), ("E", "never flagged, stable")]


def layer_counts(v, m):
    r = bl[(bl.video == v) & (bl.model == m)].iloc[0]
    out = {}
    for part in str(r.counts).split(";"):
        k, frac, _, share = part.split()
        out[k] = (int(frac.split("/")[0]), int(frac.split("/")[1]), float(share.rstrip("%")))
    return out


EXV = 15
la, lb = layer_counts(EXV, "teacher"), layer_counts(EXV, LOOPED)
st["layers_example"] = {"video": EXV, "layers": [{"key": k, "name": n.replace("\n", " "), "share_pct": la[k][2], "checked": la[k][1],
                                                  "wrong_plateau": la[k][0], "wrong_loop": lb[k][0]} for k, n in LAYERS],
                        "checked_total": int(sum(la[k][1] for k, _ in LAYERS)),
                        "flagged_layers_share_pct": round(sum(la[k][2] for k, _ in LAYERS[:3]), 1),
                        "plateau_pct": wv[str(EXV)]["teacher"]["pct"], "plateau_hi": wv[str(EXV)]["teacher"]["hi"],
                        "loop_pct": wv[str(EXV)][LOOPED]["pct"], "loop_hi": wv[str(EXV)][LOOPED]["hi"]}
stab = [layer_counts(v, LOOPED)["E"] for v in VID]
st["whole_video"]["stable_checked"] = int(sum(x[1] for x in stab)); st["whole_video"]["stable_wrong_plateau_loop"] = int(sum(x[0] for x in stab))
fig, ax = plt.subplots(1, 2, figsize=(12.8, 4.5), gridspec_kw={"width_ratios": [1, 1.25]}, sharey=True)
yy = np.arange(len(LAYERS))[::-1]
sh = [la[k][2] for k, _ in LAYERS]
ax[0].barh(yy, sh, color="#9DB6D3", height=0.6)
for y_, v in zip(yy, sh):
    ax[0].text(v + 1.5, y_, "%.1f %%" % v, va="center", fontsize=15, color=DARK)
ax[0].set_yticks(yy); ax[0].set_yticklabels([n for _, n in LAYERS], fontsize=15)
ax[0].set_xlim(0, 108); ax[0].set_xlabel("share of the video, %"); ax[0].set_title("how much of video %d is in the layer" % EXV, fontsize=16, color=DARK)
hb = 0.3
for j, (cnt, c, lab_) in enumerate(((la, "#6E6E6E", "plateau model"), (lb, ROSE, "after one turn of the loop"))):
    pc = [100.0 * cnt[k][0] / cnt[k][1] for k, _ in LAYERS]
    ax[1].barh(yy + (0.5 - j) * hb, pc, color=c, height=hb * 0.92, label=lab_)
    for y_, k, v in zip(yy, [k for k, _ in LAYERS], pc):
        ax[1].text(v + 1.5, y_ + (0.5 - j) * hb, "%d of %d" % (cnt[k][0], cnt[k][1]), va="center", fontsize=13, color=DARK)
ax[1].set_xlim(0, 108); ax[1].set_xlabel("wrong among the frames checked by hand, %")
ax[1].set_title("how many checked frames are wrong", fontsize=16, color=DARK)
ax[1].legend(frameon=False, fontsize=14, loc="lower right")
fig.tight_layout(w_pad=1.5)
save(fig, "wrong_share_layers.png")

# ───────────────────────────────────────────────────────────── how the hand-labeled frames were drawn (backup slides)
# the constants are read from the project's own scripts (text only, nothing is imported or run)
import ast  # noqa: E402
import re  # noqa: E402


def const(script, name):
    src = open(os.path.join(ROOT, "v2_new_pupil_top_video_scaling", "scripts", script)).read()
    return ast.literal_eval(re.search(r"^%s = (.+?)(?:\s+#.*)?$" % re.escape(name), src, re.M).group(1))


cq, t2q, wq = const("final_check_set.py", "QUOTA"), const("blind_turn2_set.py", "QUOTA"), const("wrong_share.py", "QUOTA")
e_full, full_frames, e_min = const("wrong_share.py", "E_FULL, FULL_FRAMES, E_MIN")
wq["E"] = e_full
assert full_frames == st["data"]["frames_per_long_video"] and sum(cq.values()) == st["loop"]["check_frames_per_video"][1]
fl2 = fl[(fl.comparison == "turn 1 -> turn 2") & (fl.video.astype(str).isin(["1", "6", "8", "15"]))]
fl3 = fl[(fl.comparison == "turn 2 -> turn 3") & (fl.video.astype(str) != "all")]
ws = bl[(bl.model == LOOPED) & bl.video.isin(VID)]
st["sampling"] = {
    "truth": {"test_frames": 50, "validation_frames": 20, "test_part_pct": 10, "validation_part_pct": 10, "guard_seconds": 2},      # README of the project, section "Split, model-free"
    "check": {"quota": cq, "per_video": int(sum(cq.values())), "videos": int(st["data"]["videos"] - 4), "min_distance_to_training_frames": 31,
              "window_around_truth_or_reserved": 30, "kept_out_of_training_each_side": 60, "reserved_centres_per_long_video": 60,
              "left_out_around_human_labels": int(const("wrong_share.py", "HUMAN_BAND"))},
    "four_videos": {"videos": [1, 6, 8, 15], "blind_per_video": 34, "turn2_quota": t2q, "turn2_quota_total": int(sum(t2q.values())),
                    "turn2_frames_min": int(fl2.frames.min()), "turn2_frames_max": int(fl2.frames.max()), "turn2_frames": int(fl2.frames.sum())},
    "turn3": {"videos_labeled": int(len(fl3)), "frames": int(fl3.frames.sum())},
    "whole_video": {"quota": wq, "quota_total": int(sum(wq.values())), "stages": 4, "apart_eye_width": float(const("wrong_share.py", "MOVE")),
                    "sampled_min": int(ws.sample_frames.min()), "sampled_max": int(ws.sample_frames.max()), "truth_added": int(ws.truth_frames_added.max()),
                    "labeled_min": int((ws.sample_frames + ws.truth_frames_added).min()), "labeled_max": int((ws.sample_frames + ws.truth_frames_added).max()),
                    "videos_labeled": VID, "videos_drawn_not_labeled": [16, 18], "interval_pct": 95}}

# ───────────────────────────────────────────────────────────── outputs: area, blinks
# the outputs are those of the model after one turn of the loop: the same scripts as the page, run with --model loop1
# (results/outputs_after_loop/; the plateau-model versions stay in results/blink_and_area/ and results/blink_eyelid_distance/)
ar = pd.read_csv(R("outputs_after_loop", "blink_and_area", "blink_area_area_methods_all_videos.csv"))
ar = ar[ar.video.astype(str) == "all"].set_index("rule")
st["area"] = {"frames": int(ar.n["four"]), "four_pct": round(float(ar.median_abs_err_pct["four"]), 1), "no_top_pct": round(float(ar.median_abs_err_pct["no_top"]), 1),
              "four_med5_pct": round(float(ar.median_abs_err_pct["four_med5"]), 1), "four_med31_pct": round(float(ar.median_abs_err_pct["four_med31"]), 1)}
bk = pd.read_csv(R("outputs_after_loop", "blink_eyelid_distance_px", "threshold_per_mouse.csv")).set_index("mouse")
bm = pd.read_csv(R("outputs_after_loop", "blink_eyelid_distance_px", "eyelid_distance_label_vs_model_summary.csv")).set_index("mouse")
st["blink"] = {m: {"threshold_px": float(bk.threshold_px[m]), "accuracy_pct": round(float(bk.accuracy_at_threshold_pct[m])), "judged_frames": int(bk.trusted_judged_frames[m]),
                   "model_vs_label_px": float(bm.median_absdiff_px[m])} for m in ("Pluto", "Terra")}

# ───────────────────────────────────────────────────────────── next steps: candidate pool, second network
cp = pd.read_csv(R("candidate_pool", "pool_summary.csv"))
cp = cp[cp.frames_set.str.startswith("primary")].set_index("tier")
st["candidate_pool"] = {"frames": int(cp.frames.iloc[0]), "wrong_plateau": int(cp.wrong_before.iloc[0]), "wrong_second_peak": int(cp.wrong_after["current (second peak)"]),
                        "wrong_image_based": int(cp.wrong_after["image-based (third peak + median)"]), "wrong_all": int(cp.wrong_after["all (shape as fallback)"]),
                        "videos_fewer_wrong": int(cp.videos_fewer_wrong["all (shape as fallback)"]), "videos_more_wrong": int(cp.videos_more_wrong["all (shape as fallback)"]),
                        "good_pushed_over_line": int(cp.good_pushed_over_line["all (shape as fallback)"])}
ad = pd.read_csv(R("arch_disagreement", "summary.csv"))
st["two_networks"] = [{"video": int(r.video), "labeled_frames": int(r.labeled_frames), "wrong_resnet50": int(r.wrong_resnet50), "wrong_hrnet_w32": int(r.wrong_hrnet_w32),
                       "wrong_both": int(r.wrong_both), "expected_if_independent": float(r.wrong_both_expected_if_independent)} for r in ad.itertuples()]

json.dump(st, open(os.path.join(HERE, "stats.json"), "w"), indent=1, ensure_ascii=False)
print("wrote stats.json")

# ───────────────────────────────────────────────────────────── pipeline diagram
fig, ax = plt.subplots(figsize=(13.8, 5.95))
ax.set_xlim(0, 13.8); ax.set_ylim(0, 5.95); ax.axis("off")


def box(x0, y0, w_, h_, text, fc="#EEF2F8", ec=NAVY, fs=15, bold=False):
    ax.add_patch(FancyBboxPatch((x0, y0), w_, h_, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.8))
    ax.text(x0 + w_ / 2, y0 + h_ / 2, text, ha="center", va="center", fontsize=fs, color=DARK, fontweight="bold" if bold else "normal")


def arrow(p, q, color=NAVY, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=22, lw=2.2, color=color, connectionstyle="arc3,rad=%s" % rad, linestyle=ls))


def band(x0, x1, y0, y1, fc, ec, head, sub=None):
    """One part of the pipeline: a light background with its name on top."""
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.0,rounding_size=0.18", fc=fc, ec=ec, lw=1.2, linestyle=(0, (1, 2)), zorder=0))
    ax.text(x0 + 0.18, y1 - 0.16, head, ha="left", va="top", fontsize=15.5, color=ec, fontweight="bold")
    if sub:
        ax.text(x0 + 0.18, y1 - 0.56, sub, ha="left", va="top", fontsize=13.5, color=ec, style="italic")


# Two parts, one after the other: active learning until the error stops improving (orange), then automatic repair
# (find, repair, retrain; blue). The arrow that closes the second part is dashed: a second turn was run and showed no effect.
Y, H, Wb = 2.3, 1.25, 1.95
xs = [0.22, 2.72, 6.2, 8.86, 11.23]
ws = [2.12, 2.12, 2.3, 2.01, 2.4]
TOP = 5.87
band(0.08, 4.97, Y - 0.3, TOP, "#FBF3E8", BROWN, "First: active learning")
band(6.03, 13.72, 0.72, TOP, "#F1F4FA", NAVY, "Then: automatic repair", "no new labels")
txt = ["1  A person labels\n20 frames\nof the new video", "2  Train,\npredict\nevery frame", "3  Find frames that\nmay need repair\n(fitting + PCA)",
       "4  Repair based\non the heat map\n→ shape check", "5  Retrain on:\nunflagged + repaired\n→ predict"]
for i, (x0, w_, t) in enumerate(zip(xs, ws, txt)):
    box(x0, Y, w_, H, t, fs=14, fc="#FFFFFF", ec=BROWN if i < 2 else NAVY)
arrow((xs[0] + ws[0] + 0.03, Y + H / 2), (xs[1] - 0.03, Y + H / 2), color=BROWN)
arrow((xs[1] + ws[1] + 0.05, Y + H / 2), (xs[2] - 0.05, Y + H / 2), color=DARK)
for a_, w_, b_ in zip(xs[2:-1], ws[2:-1], xs[3:]):
    arrow((a_ + w_ + 0.03, Y + H / 2), (b_ - 0.03, Y + H / 2))
ax.text((xs[1] + ws[1] + xs[2]) / 2, Y + H / 2 + 0.16, "when the\nerror stops\nimproving", ha="center", va="bottom", fontsize=11.5, color=DARK, style="italic", linespacing=0.95)
arrow((xs[1] + ws[1] / 2, Y + H + 0.05), (xs[0] + ws[0] / 2, Y + H + 0.05), color=BROWN, rad=0.5)
# The words "jump rule" are in their own colour, and the note in brackets above them (same colour) says what the rule does.
_xc, _y1, _y2 = (xs[0] + xs[1] + ws[1]) / 2, Y + H + 0.8, Y + H + 1.07
ax.text(_xc, _y1, "pick 20 more frames to label", ha="center", va="bottom", fontsize=13.5, color=BROWN, style="italic")
_parts = [("a ", BROWN, "normal"), ("jump rule", PURPLE, "bold"), (" and clustering", BROWN, "normal")]
_tx = [ax.text(0, _y2, t_.replace(" ", "\u00a0"), ha="left", va="bottom", fontsize=13.5, color=c_, style="italic", fontweight=w_) for t_, c_, w_ in _parts]
fig.canvas.draw()
_inv = ax.transData.inverted()
_wd = [(_inv.transform((t_.get_window_extent().x1, 0))[0] - _inv.transform((t_.get_window_extent().x0, 0))[0]) for t_ in _tx]
_x = _xc - sum(_wd) / 2
for t_, w_ in zip(_tx, _wd):
    t_.set_x(_x); _x += w_
_xj = _xc - sum(_wd) / 2 + _wd[0] + _wd[1] / 2                      # middle of the words "jump rule"
ax.text(_xj, _y2 + 0.3, "(flags suspicious frames)", ha="center", va="bottom", fontsize=12, color=PURPLE, style="italic")
arrow((xs[4] + ws[4] / 2, Y - 0.05), (xs[2] + ws[2] / 2, Y - 0.05), rad=-0.34, ls=(0, (5, 3)))
ax.text((xs[2] + xs[4] + ws[4]) / 2, 1.2, "one turn of the loop", ha="center", va="center", fontsize=15, color=NAVY, style="italic")
ax.text((xs[2] + xs[4] + ws[4]) / 2, 0.92, "dashed: we ran three turns; one was enough", ha="center", va="center", fontsize=13, color=GRAY, style="italic")
box(6.92, 0.08, 5.9, 0.5, "Human check: a labeled sample after each turn", fc="#FBF3E8", ec=BROWN, fs=14)
save(fig, "pipeline.png")

# loop schematic: what goes into training
fig, ax = plt.subplots(figsize=(12.6, 3.6))
ax.set_xlim(0, 12.6); ax.set_ylim(0, 3.6); ax.axis("off")
box(0.1, 1.2, 2.6, 1.3, "Predictions for\nall 71,748 frames\nof one video", fs=15)
box(3.7, 2.15, 4.0, 1.15, "not flagged:\ntake every 30th frame", fc="#EAF1F8", ec=BLUE, fs=15)
box(3.7, 0.35, 4.0, 1.15, "flagged and repaired,\nshape check passed", fc="#FBF3E8", ec=BROWN, fs=15)
box(8.9, 1.2, 3.5, 1.3, "Training set =\nhuman labels +\nabout %s model frames" % format(int(round(st["loop"]["cost"]["model_frames_turn1_median"], -2)), ","), fs=15)
arrow((2.75, 2.05), (3.65, 2.7), color=BLUE); arrow((2.75, 1.65), (3.65, 0.95), color=BROWN)
arrow((7.75, 2.7), (8.85, 2.05), color=BLUE); arrow((7.75, 0.95), (8.85, 1.65), color=BROWN)
ax.text(5.7, 1.82, "still flagged, or eye judged closed: left out", ha="center", fontsize=14, color=GRAY, style="italic")
save(fig, "loop_training_set.png")

# ───────────────────────────────────────────────────────────── crops of page figures
def crop(src, dst, box_=None, max_w=None):
    im = Image.open(os.path.join(ASSETS, src)).convert("RGB")
    if box_:
        W_, H_ = im.size
        im = im.crop(tuple(int(round(b * (W_ if i % 2 == 0 else H_))) for i, b in enumerate(box_)))
    if max_w and im.size[0] > max_w:
        im = im.resize((max_w, int(im.size[1] * max_w / im.size[0])), Image.LANCZOS)
    im.save(os.path.join(FIG, dst), quality=92)
    print("wrote figures/%s %s" % (dst, im.size))


crop("kp_all_keypoints.jpg", "keypoints.jpg", (0, 0.10, 1, 0.94))
crop("fig_noal_vs_al_median.png", "talk_noal_median.png", (74 / 2169, 0, 1, 1))      # without the vertical axis label: the slide writes it horizontally
crop("kp_all_keypoints.jpg", "keypoints_one.jpg", (0.0, 0.143, 0.332, 0.899))      # first panel (mouse A), the frame of the corner construction below
crop("fig_heatmap_examples.jpg", "repair_example.jpg", (0, 0.331 * 86 / 518, 1, 0.331), max_w=2400)      # the four panels without the page titles
crop("fig_error_sheet_above.jpg", "wrong_examples.jpg", (0.4, 0.417, 1, 0.603))
im = np.asarray(Image.open(os.path.join(FIG, "repair_example.jpg")).convert("L"))
cols = (im < 245).mean(axis=0) > 0.05                    # columns that hold a panel (the gaps between panels are white)
edges = np.flatnonzero(np.diff(np.r_[0, cols.astype(int), 0]))
runs = [(a_, b_) for a_, b_ in zip(edges[::2], edges[1::2]) if b_ - a_ > 100]
assert len(runs) == 4, runs
for k, (a_, b_) in enumerate(runs, 1):
    rows = np.flatnonzero((im[:, a_:b_] < 245).mean(axis=1) > 0.05)
    Image.open(os.path.join(FIG, "repair_example.jpg")).crop((int(a_), int(rows[0]), int(b_), int(rows[-1]) + 1)).save(os.path.join(FIG, "repair_panel_%d.jpg" % k), quality=95)
    print("wrote figures/repair_panel_%d.jpg" % k, (int(b_ - a_), int(rows[-1] + 1 - rows[0])))
crop("fig_repair_examples.jpg", "repair_examples_more.jpg")
crop("fig_error_sheet_above.jpg", "wrong_frames_sheet.jpg")

# how each point is defined: the pupil construction on one frame of Pluto, the corner construction on one frame of
# mouse A. Same frames, labels and traced lines as the page figures kp_construction_pupil.jpg and
# kp_construction_corners.jpg (keypoint_definitions/scripts/make_figures.py), redrawn at slide size with short notes.
import glob

import cv2
from matplotlib.patches import Ellipse
from scipy.interpolate import CubicSpline

KR, KC, KY = "#ff4d4d", "#35c9f0", "#ffd84d"
KSHORT = {"pupil_top": "PT", "pupil_bottom": "PB", "pupil_left": "PL", "pupil_right": "PR", "eyelid_top": "ET",
          "eyelid_bottom": "EB", "eye_nasal_corner": "NC", "eye_temporal_corner": "TC"}
KLAB = os.path.join(ROOT, "v2_new_pupil_top_video_scaling", "%s", "training-data", "labels", "%s")


def kp_load(d):
    df = pd.read_hdf(glob.glob(os.path.join(d, "CollectedData_*.h5"))[0])
    df.index = [i[-1] if isinstance(i, tuple) else os.path.basename(i) for i in df.index]
    df.columns = pd.MultiIndex.from_tuples([(c[-2], c[-1]) for c in df.columns])
    return df


def kp_bright(path):
    """Display version of a frame, as on the page: percentile stretch, gamma 0.6 and local contrast (CLAHE)."""
    img = cv2.imread(path, 0)
    lo, hi = np.percentile(img, (1, 99.5))
    g = (np.clip((img.astype(float) - lo) / (hi - lo), 0, 1) ** 0.6 * 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(g)


def kxy(row, bp):
    return np.array([row[(bp, "x")], row[(bp, "y")]], float)


def kbez(n_, m_, t_, s0=0.0, s1=1.0):
    s_ = np.linspace(s0, s1, 60)[:, None]
    return (((1 - s_) ** 2) * n_ + 2 * s_ * (1 - s_) * (2 * m_ - (n_ + t_) / 2) + s_ ** 2 * t_).T


def ksmooth(points, n_=200):
    pts = np.array(points, float)
    s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    return CubicSpline(s_, pts)(np.linspace(0, s_[-1], n_)).T


def knote(ax_, text, at, to, color, fs=14):
    ax_.annotate(text, at, to, color=color, fontsize=fs, weight="bold", ha="center", va="center", annotation_clip=False,
                 bbox=dict(fc="black", ec="none", alpha=0.7, pad=4), arrowprops=dict(arrowstyle="-", color=color, lw=1.4))


def kdot(ax_, p, color, name_, off, ms=11):
    ax_.plot(*p, "o", mfc=color, mec="white", ms=ms, mew=1.3)
    ax_.annotate(name_, p, xytext=off, textcoords="offset points", color=color, fontsize=14, weight="bold")


dP, nameP = KLAB % ("1_20251031_Pluto_spont_1", "batch01"), "img020855.png"
dC, nameC = KLAB % ("0_first5minvedio", "test50"), "img015001.png"
dC_alt = os.path.join(ROOT, "local_data", "backups", "newstd_labels_cornerV1_20260920_1818", "first5minvedio", "training-data", "labels", "test50")
Bp, Cc, Ca = kp_load(dP).loc[nameP], kp_load(dC).loc[nameC], kp_load(dC_alt).loc[nameC]
xs_ = np.array([Bp[(b, "x")] for b in KSHORT]); ys_ = np.array([Bp[(b, "y")] for b in KSHORT])
boxP = (np.nanmin(xs_) - 45, np.nanmax(xs_) + 45, np.nanmin(ys_) - 105, np.nanmax(ys_) + 40)
kn, kt, ket, keb = (kxy(Cc, b) for b in ("eye_nasal_corner", "eye_temporal_corner", "eyelid_top", "eyelid_bottom"))
boxC = (kn[0] - 70, kt[0] + 70, ket[1] - 95, keb[1] + 55)
asp = [(b[1] - b[0]) / (b[3] - b[2]) for b in (boxP, boxC)]
fig, ax = plt.subplots(1, 2, figsize=(5.0 * sum(asp) + 0.4, 5.6), gridspec_kw={"width_ratios": asp, "wspace": 0.04})
for a_, path, bx in ((ax[0], os.path.join(dP, nameP), boxP), (ax[1], os.path.join(dC, nameC), boxC)):
    a_.imshow(kp_bright(path), cmap="gray", vmin=0, vmax=255)
    a_.set_xlim(bx[0], bx[1]); a_.set_ylim(bx[3], bx[2]); a_.set_xticks([]); a_.set_yticks([])
    for sp in a_.spines.values():
        sp.set_visible(True)
# left: the pupil is an ellipse, the four points are the ends of its two axes
a_ = ax[0]
kpt, kpb, kpl, kpr = (kxy(Bp, b) for b in ("pupil_top", "pupil_bottom", "pupil_left", "pupil_right"))
a_.add_patch(Ellipse((kpl + kpr) / 2, np.linalg.norm(kpr - kpl), np.linalg.norm(kpb - kpt), angle=np.degrees(np.arctan2(*(kpr - kpl)[::-1])), fill=False, ec=KR, lw=2.2))
a_.plot(*np.c_[kpl, kpr], "--", color=KR, lw=1.8); a_.plot(*np.c_[kpt, kpb], "--", color=KR, lw=1.8)
nP, tP = kxy(Bp, "eye_nasal_corner"), kxy(Bp, "eye_temporal_corner")
for lid in ("eyelid_top", "eyelid_bottom"):       # guide through corner, lid midpoint, corner: solid in the middle, dashed towards the corners
    m_ = kxy(Bp, lid)
    a_.plot(*kbez(nP, m_, tP, 0.22, 0.78), "-", color=KC, lw=1.8)
    a_.plot(*kbez(nP, m_, tP, 0, 0.22), "--", color=KC, lw=1.8); a_.plot(*kbez(nP, m_, tP, 0.78, 1), "--", color=KC, lw=1.8)
for b, off in (("pupil_top", (10, -4)), ("pupil_bottom", (8, -16)), ("pupil_left", (-34, -6)), ("pupil_right", (9, -6))):
    kdot(a_, kxy(Bp, b), KR, KSHORT[b], off)
knote(a_, "pupil top = the top of the full ellipse,\nalso where the upper lid hides it", kpt, kpt + (0, -62), KR)
a_.set_title("Pupil: the ends of the two axes of an ellipse", fontsize=18, color=NAVY, weight="bold", pad=10)
# right: a corner is where the two eyelid margins cross. Lines traced by eye on this frame, as on the page figure.
a_ = ax[1]
UPPER = [(420, 350), (480, 339), (550, 332), tuple(ket), (700, 336), (765, 358), (812, 398)]
UPPER_L = [tuple(kn + (-14, 9)), tuple(kn), (385, 359), (420, 350)]
UPPER_R = [(812, 398), (840, 430), tuple(kt), tuple(kt + (5, 16))]
LOWER = [(410, 482), (440, 540), (480, 581), (540, 611), tuple(keb), (700, 620), (775, 603)]
LOWER_L = [tuple(kn + (-7, -22)), tuple(kn), (383, 428), (410, 482)]
LOWER_R = [(775, 603), (838, 572), (874, 524), (870, 484), tuple(kt)]
kan, kat = kxy(Ca, "eye_nasal_corner"), kxy(Ca, "eye_temporal_corner")      # the placement that is not used: inner border of the shadow / of the reflections
ALT_N = [(440, 351), (418, 372), tuple(kan), (418, 452), (441, 500), (468, 542), (504, 577), (550, 601), (600, 619)]
ALT_T = [(765, 358), (794, 400), tuple(kat), (801, 492), (786, 530), (768, 560), (742, 582), (700, 599), (650, 613)]
SHADOW = np.vstack([ksmooth(UPPER_L[1:]).T, ksmooth(ALT_N).T, ksmooth([(600, 621), tuple(keb)]).T, ksmooth(LOWER[:5]).T[::-1], ksmooth(LOWER_L[1:]).T[::-1]])
a_.add_patch(plt.Polygon(SHADOW, closed=True, fc=KY, ec="none", alpha=0.16, hatch="////"))
for solid in (UPPER, LOWER):
    a_.plot(*ksmooth(solid), "-", color=KR, lw=2.6)
for dashed in (UPPER_L, UPPER_R, LOWER_L, LOWER_R):
    a_.plot(*ksmooth(dashed), "--", color=KR, lw=2.4)
for alt in (ALT_N, ALT_T):
    a_.plot(*ksmooth(alt), ":", color=KY, lw=2.8)
for c_ in (kn, kt):
    a_.add_patch(plt.Circle(c_, 14, fill=False, ec=KR, lw=2.6))
a_.plot(*kan, "x", color=KY, ms=14, mew=3); a_.plot(*kat, "x", color=KY, ms=14, mew=3)
for b, off in (("eye_nasal_corner", (-34, -26)), ("eye_temporal_corner", (10, -24)), ("eyelid_top", (7, 8)), ("eyelid_bottom", (7, -20))):
    kdot(a_, kxy(Cc, b), KC, KSHORT[b], off)
knote(a_, "corner = where the two\nlid margins cross", kn, (kn[0] + 105, ket[1] - 50), KC)
knote(a_, "not used: inner border\nof the shadow", kan, kan + (128, 62), KY)
knote(a_, "shadow", (392, 440), (352, 560), KY)
a_.set_title("Corners: where the two eyelid margins cross", fontsize=18, color=NAVY, weight="bold", pad=10)
save(fig, "point_definitions.png")

# what the lab gets: per-frame traces of one video, drawn from the whole-video prediction that is on disk
# (same definitions as the page: four-point area = pi/4 * width * height; eye opening = y(eyelid bottom) - y(eyelid top))
# model after one turn of the loop on video 16 (raw network output of every frame), as in results/outputs_after_loop/
import glob as _glob
h5 = sorted(_glob.glob(os.path.join(ROOT, "local_data", "self_training", "video16", "round1_formal", "predictions", "*.h5")))
assert len(h5) == 1, h5
h5 = h5[0]
d = pd.read_hdf(h5); d.columns = d.columns.droplevel(0)
area = np.pi / 4 * (d["pupil_right"]["x"] - d["pupil_left"]["x"]).abs().to_numpy() * (d["pupil_bottom"]["y"] - d["pupil_top"]["y"]).abs().to_numpy()
opening = (d["eyelid_bottom"]["y"] - d["eyelid_top"]["y"]).to_numpy()
cx = ((d["pupil_left"]["x"] + d["pupil_right"]["x"]) / 2).to_numpy(); cx = cx - np.median(cx)
t = np.arange(len(d)) / 60.0
clipf = os.path.join(FIG, "demo_clip.json")
c0, c1 = (json.load(open(clipf))["start"] / 60.0, json.load(open(clipf))["end"] / 60.0) if os.path.exists(clipf) else (439.2, 447.2)
z0, z1 = c0 - 11, c1 + 11
thr = st["blink"]["Terra"]["threshold_px"]
st["traces"] = {"video": 16, "mouse": "Terra", "model": "after one turn of the loop", "frames": int(len(d)), "area_median_px2": int(round(float(np.median(area)))),
                "opening_median_px": round(float(np.median(opening)), 1), "below_threshold_pct": round(float((opening < thr).mean() * 100), 1),
                "zoom_seconds": [round(z0, 1), round(z1, 1)], "clip_seconds": [round(c0, 1), round(c1, 1)]}
json.dump(st, open(os.path.join(HERE, "stats.json"), "w"), indent=1, ensure_ascii=False)
fig, ax = plt.subplots(3, 2, figsize=(13.2, 5.9), gridspec_kw={"width_ratios": [1.55, 1]}, sharex="col")
rows = [(area / 1000.0, "pupil area\n(1000 px$^2$)", NAVY), (opening, "eye opening\n(px)", BROWN), (cx, "pupil centre x\n(px from median)", BLUE)]
for i, (y_, lab_, c) in enumerate(rows):
    lo_, hi_ = np.percentile(y_, [0.2, 99.8]); pad = 0.12 * (hi_ - lo_)
    for j, (a0, a1) in enumerate(((0, t[-1]), (z0, z1))):
        m = (t >= a0) & (t <= a1)
        ax[i, j].plot(t[m] / (60.0 if j == 0 else 1.0), y_[m], color=c, lw=0.5 if j == 0 else 1.2)
        ax[i, j].set_ylim(lo_ - pad, hi_ + pad); ax[i, j].tick_params(labelsize=14)
        if i == 1:
            ax[i, j].axhline(thr, color=DARK, ls="--", lw=1.2)
    ax[i, 0].set_ylabel(lab_, fontsize=15)
    ax[i, 0].axvspan(z0 / 60.0, z1 / 60.0, color="#F2D9A8", alpha=0.7, lw=0)
    ax[i, 1].axvspan(c0, c1, color="#F2D9A8", alpha=0.45, lw=0)
ax[1, 1].text(z1 - 0.3, thr + 6, "threshold", va="bottom", ha="right", fontsize=13, color=DARK)
ax[0, 1].text((c0 + c1) / 2, ax[0, 1].get_ylim()[1], "the 8 s of the clip", va="top", ha="center", fontsize=13, color="#8A6A1F")
ax[2, 0].set_xlabel("time in the video (min), all %s frames" % format(len(d), ","), fontsize=15)
ax[2, 1].set_xlabel("time (s): %d s of the left panels enlarged" % round(z1 - z0), fontsize=15)
fig.align_ylabels(ax[:, 0]); fig.tight_layout(h_pad=0.5, w_pad=1.5)
save(fig, "traces.png")

# the closed-eye rule of the repair (experiment 4a): tables written by the audit of 2026-11-08, nothing recomputed here
_cf = lambda f: pd.read_csv(R("flag_and_repair/closed_frames/" + f))
_ch, _ver = _cf("closed_line_chosen.csv").iloc[0], _cf("closed_review_verdicts.csv").verdict.value_counts()
st["closed_rule"] = {"judged": int(_ch.judged_frames), "fully_closed": int(_ver["fully closed"]), "half_open": int(_ver["half open, pupil can be labeled"]),
                     "open_wrong_eyelid": int(_ver["open, eyelid points wrong"]), "confidence_line": float(_ch.pupil_confidence_line),
                     "confidence_right_pct": int(round(_ch.accuracy_pct)), "closed_caught": int(_ch.closed_caught), "open_called_closed": int(_ch.open_called_closed),
                     "open_total": int(_ch.open_total), "opening_best_right_pct": int(round(_cf("line_candidates.csv").accuracy_pct.max()))}

# figures of the page, copied unchanged: page_* for the main slides, backup_* for the backup slides
PAGE_MAIN = ["all_view_main.jpg", "all_view_backtest.jpg", "fig_error_line.png", "fig_finders_share.png",
             "fig_loop_final_check_turn1.png", "fig_noal_vs_al_by_layers.png", "fig_noal_vs_al_median.png", "eyets_video16.jpg"]
PAGE_BACKUP = ["fig_model_selection.jpg", "all_view_fewer.jpg", "fig_kp_conf_error.jpg", "fig_acceptance_by_finder.png",
               "fig_remaining_wrong_line_curve.png", "fig_eye_area.jpg", "fig_blink_dist.jpg", "fig_spotcheck_review.png",
               "fig_finders_all_signals.png", "fig_finder_disagreement.png", "fig_pca_vs_labels.png", "fig_loop_exp4a.png"]
for prefix, names_ in (("page_", PAGE_MAIN), ("backup_", PAGE_BACKUP)):
    for src in names_:
        p = os.path.join(ASSETS, src)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(FIG, prefix + src))
        else:
            raise SystemExit("missing page figure: " + src)
# check by eye, talk version: the page figure fig_spotcheck_review.png drawn again from the same table with one legend entry in plain
# words ("right, but flagged by fitting" instead of a name of our own); bars, colours, titles and axes as in scripts/spotcheck_review_eval.py
_sv = pd.read_csv(R("flag_and_repair", "spotcheck_review", "spotcheck_review_result.csv"))
_a = _sv[_sv.video.astype(str) == "all"].iloc[0]
_pv = _sv[_sv.video.astype(str) != "all"].copy()
_pv["video"] = _pv.video.astype(int)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), constrained_layout=True)
_x = np.arange(len(_pv))
ax = axes[0]
_b0 = _pv.repaired_right
ax.bar(_x, _b0, color="#2f6db3", label="on the pupil where it belongs")
ax.bar(_x, _pv.repaired_better_not_right, bottom=_b0, color="#e0a458", label="closer, but still not right")
ax.bar(_x, _pv.repaired_no, bottom=_b0 + _pv.repaired_better_not_right, color="#d1495b", label="not better")
ax.bar(_x, _pv.repaired_cannot_tell, bottom=_b0 + _pv.repaired_better_not_right + _pv.repaired_no, color="#cfcfcf", label="cannot tell")
ax.set_title("Repaired frames, judged by eye: %d of %d right" % (_a.repaired_right, _a.repaired_shown), fontsize=12)
ax.set_ylabel("frames shown (one per episode, at most 10 per video)", fontsize=10)
ax = axes[1]
_b0 = _pv.flagged_really_wrong
ax.bar(_x, _b0, color="#2f6db3", label="a point is really wrong")
ax.bar(_x, _pv.flagged_false_alarm, bottom=_b0, color="#e0a458", label="right, but flagged by fitting")
ax.bar(_x, _pv.flagged_cannot_tell, bottom=_b0 + _pv.flagged_false_alarm, color="#cfcfcf", label="cannot tell")
ax.set_title("Still-flagged frames, judged by eye: %d of %d really wrong" % (_a.flagged_really_wrong, _a.flagged_shown), fontsize=12)
for ax in axes:
    ax.set_xticks(_x)
    ax.set_xticklabels([str(v) for v in _pv.video], fontsize=10)
    ax.set_xlabel("video", fontsize=10)
    ax.set_ylim(0, 13.5)
    ax.set_yticks(range(0, 11, 2))
    ax.tick_params(axis="y", labelsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.92")
    ax.set_axisbelow(True)
fig.savefig(os.path.join(FIG, "spotcheck_review_talk.png"), dpi=150)
plt.close(fig)
# end of the check-by-eye figure

# how the error is computed: a worked example for the backup slide of "Labels needed per new video". One real test frame of video 1
# with the model at its plateau (20 labels of video 1): the 8 distances, their root mean square (the frame), the median of 50 frames.
# Same numbers as training-data/eval/x020_step01_final/per_frame_errors.csv, which scale_step.py::evaluate wrote; nothing is recomputed
# with another formula.
import glob as _glob
import cv2 as _cv2
_U = os.path.join(ROOT, "v2_new_pupil_top_video_scaling", "1_20251031_Pluto_spont_1", "training-data")
_EV = os.path.join(_U, "eval", "x020_step01_final")
_per = pd.read_csv(os.path.join(_EV, "per_frame_errors.csv"), index_col=0)
_BP = ["pupil_top", "pupil_bottom", "pupil_left", "pupil_right", "eyelid_top", "eyelid_bottom", "eye_nasal_corner", "eye_temporal_corner"]
_NM = ["pupil top", "pupil bottom", "pupil left", "pupil right", "eyelid top", "eyelid bottom", "nasal corner", "temporal corner"]
_e = _per[[b + "_error_px" for b in _BP]]
_fr = np.sqrt((_e ** 2).mean(axis=1))                       # frame error, as in evaluate()
_med = float(_fr.median())
_ex = (_fr - _med).abs().idxmin()                           # the test frame nearest the median
assert abs(_med - st["labels"]["pluto_first"]["plateau_px"]) < 0.01, _med
_gt = pd.read_hdf(_glob.glob(os.path.join(_U, "labels", "test50", "CollectedData_*.h5"))[0])
_gt.index = [i[-1] if isinstance(i, tuple) else os.path.basename(i) for i in _gt.index]
_gt.columns = pd.MultiIndex.from_tuples([(c[-2], c[-1]) for c in _gt.columns])
_pr = pd.read_hdf(_glob.glob(os.path.join(_EV, "image_predictions_*.h5"))[0])
_pr.index = [i[-1] if isinstance(i, tuple) else os.path.basename(str(i)) for i in _pr.index]
_pr.columns = pd.MultiIndex.from_tuples([(c[-2], c[-1]) for c in _pr.columns])
_G = np.array([[_gt.loc[_ex, (b, "x")], _gt.loc[_ex, (b, "y")]] for b in _BP], float)
_P = np.array([[_pr.loc[_ex, (b, "x")], _pr.loc[_ex, (b, "y")]] for b in _BP], float)
_d = np.hypot(*(_P - _G).T)
assert np.allclose(_d, _e.loc[_ex].to_numpy(), atol=0.01)
_img = _cv2.imread(os.path.join(_U, "labels", "test50", _ex), 0)
_lo, _hi = np.percentile(_img, (1, 99.5))
_img = (np.clip((_img.astype(float) - _lo) / (_hi - _lo), 0, 1) ** 0.6 * 255).astype(np.uint8)
_all = np.vstack([_G, _P]); _c = (_all.min(0) + _all.max(0)) / 2; _w = max(np.ptp(_all[:, 0]) + 110, (np.ptp(_all[:, 1]) + 110) * 1.25)
_x0, _x1, _y0, _y1 = _c[0] - _w / 2, _c[0] + _w / 2, _c[1] - _w * 0.5, _c[1] + _w * 0.5
fig = plt.figure(figsize=(17.5, 5.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.0, 1.05], wspace=0.42)
ax = fig.add_subplot(gs[0])
ax.imshow(_img, cmap="gray", vmin=0, vmax=255)
for g_, p_ in zip(_G, _P):
    ax.plot([g_[0], p_[0]], [g_[1], p_[1]], color="#ffd84d", lw=2.2, zorder=3)
ax.plot(_G[:, 0], _G[:, 1], "o", mfc="none", mec="#35c9f0", ms=11, mew=2.2, zorder=4, label="human label")
ax.plot(_P[:, 0], _P[:, 1], "x", color="#ff4d4d", ms=10, mew=2.4, zorder=5, label="model")
ax.set_xlim(_x0, _x1); ax.set_ylim(_y1, _y0); ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
ax.legend(loc="upper left", fontsize=13, frameon=True, facecolor="black", edgecolor="none", labelcolor="white", framealpha=0.6, handletextpad=0.3)
ax.set_title("1. One point: distance between\nthe model and the human label", loc="left", fontsize=17, color=NAVY, weight="bold")
ax = fig.add_subplot(gs[1])
_yy = np.arange(8)[::-1]
ax.barh(_yy, _d, color=BLUE, height=0.62)
for y_, v_ in zip(_yy, _d):
    ax.text(v_ + 0.4, y_, "%.1f" % v_, va="center", fontsize=14, color=DARK, zorder=6, bbox=dict(fc="white", ec="none", pad=1.5))
ax.set_yticks(_yy); ax.set_yticklabels(_NM, fontsize=14)
_rms = float(_fr[_ex])
ax.axvline(_rms, color=RED, lw=2, ls="--")
ax.text(_rms + 0.5, 9.35, "root mean square\n= %.1f px" % _rms, color=RED, fontsize=14, weight="bold", va="top")
ax.set_xlim(0, max(_d.max(), _rms) * 1.75); ax.set_ylim(-0.6, 9.5); ax.set_xlabel("distance, px", fontsize=15); ax.tick_params(axis="x", labelsize=13)
ax.set_title("2. One frame: root mean square\nof its 8 distances", loc="left", fontsize=17, color=NAVY, weight="bold")
ax = fig.add_subplot(gs[2])
_s = _fr.sort_values(); _rk = np.arange(1, len(_s) + 1)
ax.plot(_rk, _s.to_numpy(), "o", color=LIGHT, mec=GRAY, ms=7, mew=0.8)
_k = int(np.where(_s.index == _ex)[0][0])
ax.plot(_rk[_k], _s.iloc[_k], "o", color=RED, ms=11, mec="white", mew=1.2, zorder=5)
ax.annotate("this frame", (_rk[_k], _s.iloc[_k]), xytext=(-12, 34), textcoords="offset points", color=RED, fontsize=14, weight="bold", ha="right",
            arrowprops=dict(arrowstyle="-", color=RED, lw=1.2))
ax.axhline(_med, color=RED, lw=2, ls="--")
ax.text(len(_s) + 0.5, _med * 0.86, "median = %.1f px" % _med, color=RED, fontsize=14, weight="bold", ha="right", va="top")
ax.set_yscale("log"); ax.set_yticks([5, 10, 20, 50, 100]); ax.set_yticklabels(["5", "10", "20", "50", "100"]); ax.minorticks_off()
ax.set_ylim(min(3, _s.min() * 0.8), max(60, _s.max() * 1.3))
ax.set_xlabel("the %d test frames of video 1, sorted" % len(_s), fontsize=15); ax.set_ylabel("frame error, px (log scale)", fontsize=15); ax.tick_params(labelsize=13)
ax.set_title("3. One video: median over\nits %d test frames" % len(_s), loc="left", fontsize=17, color=NAVY, weight="bold")
save(fig, "error_example.png")
st["error_example"] = {"video": 1, "frame": _ex, "points": 8, "frame_error_px": round(_rms, 2), "median_px": round(_med, 2), "test_frames": int(len(_s)),
                       "distances_px": [round(float(v), 1) for v in _d]}
# end of the error example

# slide "Do more turns help? (1)": the page figure fig_noal_vs_al_by_layers.png without the black confidence-interval lines
# (Kaiwen, 2026-12-21: on the main slide the lines are all about the same length and get in the way). Drawn by the page script's own
# bars() from the table it stored, with err=None; the page figure with the lines stays as it is and is shown on a backup slide.
import sys as _sys
_sys.path.insert(0, os.path.join(ROOT, "v2_new_pupil_top_video_scaling", "scripts"))
import noal_vs_al_figures as _NV
_X = pd.read_csv(os.path.join(str(_NV.OUT), "noal_vs_al_by_layers.csv"))
_keep_fig, _keep_rc = _NV.FIG, dict(plt.rcParams)
from pathlib import Path as _Path
_NV.FIG = _Path(FIG)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "savefig.dpi": "figure", "savefig.bbox": None})
_NV.bars(_X, "layers_corrected_pct", "estimated wrong frames\nin the whole video, %",
         "Estimated share of wrong frames in the whole video, weighted by layer (%d videos)" % _X.video.nunique(),
         "talk_noal_layers.png", fmt="{:.2f}", clip=6.0)
_NV.FIG = _keep_fig
plt.rcParams.update(_keep_rc)
# end of the figure without the interval lines

json.dump(st, open(os.path.join(HERE, "stats.json"), "w"), indent=1, ensure_ascii=False)
print("done")
