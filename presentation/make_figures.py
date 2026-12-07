#!/usr/bin/env python3
"""Figures and numbers of the talk.

    /Users/lizhiheng/miniforge3/envs/DEEPLABCUT/bin/python make_figures.py

Reads the result tables of ../v2_new_pupil_top_video_scaling/results and the page figures of ../report/assets,
writes figures/ (crops of page figures and a few charts redrawn with slide-size text) and stats.json.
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
    fig, ax = plt.subplots(figsize=(12.6, 4.5))
    ax.scatter(x, pl.plateau_median_px, s=90, facecolors="none", edgecolors=GRAY, linewidths=2, label="the model at this video's own plateau")
    ax.scatter(x, last.median_frame_rmse_px, s=70, color=NAVY, label="the last model, trained on the labels of all 19 videos")
    ax.set_xticks(x); ax.set_xticklabels([str(i) for i in x])
    ax.set_xlabel("video (test frames of this video)"); ax.set_ylabel("median error, px"); ax.set_ylim(0, 30)
    ax.legend(frameon=False, fontsize=15, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=1.5)
    save(fig, "one_model_all_videos.png")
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
fig, ax = plt.subplots(figsize=(12.6, 4.6))
bins = np.logspace(np.log10(0.003), np.log10(1.3), 46)
good, bad = te.error_rel[te.error_rel <= tier.line_eye_widths], te.error_rel[te.error_rel > tier.line_eye_widths]
ax.hist(good, bins=bins, color="#9DB6D3", label="%d frames below the line" % len(good))
ax.hist(bad, bins=bins, color=RED, label="%d frames above the line (wrong frames)" % len(bad))
ax.axvline(tier.line_eye_widths, color=DARK, ls="--", lw=2)
ax.text(tier.line_eye_widths * 1.08, ax.get_ylim()[1] * 0.55, "line: 14 %% of the eye width\n(about %d px)" % round(tier.line_px_median), fontsize=15, color=DARK)
ax.set_xscale("log"); ax.set_xticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
ax.set_xticklabels(["0.5 %", "1 %", "2 %", "5 %", "10 %", "20 %", "50 %", "100 %"])
ax.set_xlabel("error of a frame, in units of the eye width (log scale)"); ax.set_ylabel("truth frames")
ax.legend(frameon=False, fontsize=15, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=1.5)
save(fig, "error_line.png")

fd = pd.read_csv(R("flag_and_repair", "all_videos", "finders.csv")).set_index("finder")
st["finders"] = {k: {"wrong_found": int(fd.wrong_flagged[k]), "wrong_total": int(fd.wrong_before[k]), "good_flagged": int(fd.good_flagged[k]),
                     "flagged_pct": round(float(fd.flagged_pct[k]), 1)} for k in ("fit", "pca", "either")}
st["finders"]["good_total"] = int(fd.truth_frames["fit"] - fd.wrong_before["fit"])
st["finders"]["frames"] = int(fd.frames["fit"])
assert st["finders"]["frames"] == st["data"]["frames_total"]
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
            "videos_better": int(r.videos_better), "videos_worse": int(r.videos_worse), "videos_same": int(r.videos_same),
            "sign_p": float(r.sign_p), "verdict": str(r.verdict)}


st["loop"] = {"turn1": cmp_("start -> turn 1"), "turn2": cmp_("turn 1 -> turn 2"), "turn3": cmp_("turn 2 -> turn 3"),
              "truth": [int(al.loc["start -> turn 1 (truth frames)"].wrong_a), int(al.loc["start -> turn 1 (truth frames)"].wrong_b),
                        int(al.loc["turn 1 -> turn 2 (truth frames)"].wrong_b), int(al.loc["turn 2 -> turn 3 (truth frames)"].wrong_b)],
              "seed_band": float(al.loc["start -> turn 1"].seed_band)}
tf = al.loc[["start -> turn 1 (truth frames)", "turn 1 -> turn 2 (truth frames)", "turn 2 -> turn 3 (truth frames)"]]
st["loop"]["flagged_mean_pct"] = [round(float(tf.flagged_a.iloc[0]), 1)] + [round(float(v), 1) for v in tf.flagged_b]      # fitting + PCA, mean of the 19 videos
st["loop"]["truth_median_error_pct"] = [round(float(tf.median_a.iloc[0]), 2)] + [round(float(v), 2) for v in tf.median_b]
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
fig, ax = plt.subplots(figsize=(12.8, 4.6))
xx = np.arange(len(pv)); w = 0.38
ax.bar(xx - w / 2, pv.wrong_a, w, color="#6E6E6E", label="plateau model")
ax.bar(xx + w / 2, pv.wrong_b, w, color=ROSE, label="after one turn of the loop")
for i, (a_, b_) in enumerate(zip(pv.wrong_a, pv.wrong_b)):
    ax.text(i - w / 2, a_ + 0.3, str(int(a_)), ha="center", fontsize=12, color=DARK)
    ax.text(i + w / 2, b_ + 0.3, str(int(b_)), ha="center", fontsize=12, color=DARK)
ax.set_xticks(xx); ax.set_xticklabels(pv.v.astype(str))
ax.set_xlabel("video (%d to %d hand-labeled check frames each)" % tuple(st["loop"]["check_frames_per_video"])); ax.set_ylabel("wrong frames"); ax.set_ylim(0, 27)
ax.legend(frameon=False, fontsize=15, loc="upper right", ncol=2)
save(fig, "loop_turn1.png")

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
MODELS = [("round0_noal", "20-label model", "#6E6E6E"), ("round3_noal", "20 labels + loop (3 turns)", BROWN),
          ("teacher", "plateau model (active learning)", "#222222"), ("round3_formal", "plateau + loop (3 turns)", ROSE)]
wv = {}
for v in VID:
    wv[str(v)] = {}
    for m, _, _ in MODELS:
        r = bl[(bl.video == v) & (bl.model == m)].iloc[0]
        e = nv[(nv.video == v) & (nv.model == m)]
        wv[str(v)][m] = {"pct": round(float(r.layers_corrected_pct), 2), "lo": round(float(r.layers_corrected_lo), 2),
                         "hi": round(float(r.layers_corrected_hi), 2), "frames": int(r.sample_frames + r.truth_frames_added),
                         "median_error_pct": float(e.truth_median_error_pct.iloc[0]) if len(e) else None}
direct = [wv[str(v)]["round3_noal"]["pct"] for v in VID]
plateau = [wv[str(v)]["teacher"]["pct"] for v in VID]
both = [wv[str(v)]["round3_formal"]["pct"] for v in VID]
dmed = [round(wv[str(v)]["round3_noal"]["median_error_pct"] - wv[str(v)]["teacher"]["median_error_pct"], 2) for v in VID]
st["whole_video"] = {"videos": VID, "by_video": wv, "labeled_frames_per_video": [min(x["frames"] for x in wv[str(v)].values()) for v in VID],
                     "direct_min": min(direct), "direct_max": max(direct), "plateau_min": min(plateau), "plateau_max": max(plateau),
                     "plateau_loop_min": min(both), "plateau_loop_max": max(both),
                     "direct_hi_max": max(wv[str(v)]["round3_noal"]["hi"] for v in VID), "direct_hi_min": min(wv[str(v)]["round3_noal"]["hi"] for v in VID),
                     "median_error_gap_min": min(dmed), "median_error_gap_max": max(dmed),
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
la, lb = layer_counts(EXV, "teacher"), layer_counts(EXV, "round3_formal")
st["layers_example"] = {"video": EXV, "layers": [{"key": k, "name": n.replace("\n", " "), "share_pct": la[k][2], "checked": la[k][1],
                                                  "wrong_plateau": la[k][0], "wrong_loop": lb[k][0]} for k, n in LAYERS],
                        "checked_total": int(sum(la[k][1] for k, _ in LAYERS)),
                        "flagged_layers_share_pct": round(sum(la[k][2] for k, _ in LAYERS[:3]), 1),
                        "plateau_pct": wv[str(EXV)]["teacher"]["pct"], "plateau_hi": wv[str(EXV)]["teacher"]["hi"],
                        "loop_pct": wv[str(EXV)]["round3_formal"]["pct"], "loop_hi": wv[str(EXV)]["round3_formal"]["hi"]}
stab = [layer_counts(v, "round3_formal")["E"] for v in VID]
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
for j, (cnt, c, lab_) in enumerate(((la, "#6E6E6E", "plateau model"), (lb, ROSE, "plateau + loop"))):
    pc = [100.0 * cnt[k][0] / cnt[k][1] for k, _ in LAYERS]
    ax[1].barh(yy + (0.5 - j) * hb, pc, color=c, height=hb * 0.92, label=lab_)
    for y_, k, v in zip(yy, [k for k, _ in LAYERS], pc):
        ax[1].text(v + 1.5, y_ + (0.5 - j) * hb, "%d of %d" % (cnt[k][0], cnt[k][1]), va="center", fontsize=13, color=DARK)
ax[1].set_xlim(0, 108); ax[1].set_xlabel("wrong among the frames checked by hand, %")
ax[1].set_title("how many checked frames are wrong", fontsize=16, color=DARK)
ax[1].legend(frameon=False, fontsize=14, loc="lower right")
fig.tight_layout(w_pad=1.5)
save(fig, "wrong_share_layers.png")

# ───────────────────────────────────────────────────────────── outputs: area, blinks
ar = pd.read_csv(R("blink_and_area", "blink_area_area_methods_all_videos.csv"))
ar = ar[ar.video.astype(str) == "all"].set_index("rule")
st["area"] = {"frames": int(ar.n["four"]), "four_pct": round(float(ar.median_abs_err_pct["four"]), 1), "no_top_pct": round(float(ar.median_abs_err_pct["no_top"]), 1),
              "four_med5_pct": round(float(ar.median_abs_err_pct["four_med5"]), 1), "four_med31_pct": round(float(ar.median_abs_err_pct["four_med31"]), 1)}
bk = pd.read_csv(R("blink_eyelid_distance", "results", "every_mouse", "px", "threshold_per_mouse.csv")).set_index("mouse")
bm = pd.read_csv(R("blink_eyelid_distance", "results", "every_mouse", "px", "eyelid_distance_label_vs_model_summary.csv")).set_index("mouse")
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
fig, ax = plt.subplots(figsize=(13.0, 5.7))
ax.set_xlim(0, 13); ax.set_ylim(0, 5.7); ax.axis("off")


def box(x0, y0, w_, h_, text, fc="#EEF2F8", ec=NAVY, fs=15, bold=False):
    ax.add_patch(FancyBboxPatch((x0, y0), w_, h_, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.8))
    ax.text(x0 + w_ / 2, y0 + h_ / 2, text, ha="center", va="center", fontsize=fs, color=DARK, fontweight="bold" if bold else "normal")


def arrow(p, q, color=NAVY, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=22, lw=2.2, color=color, connectionstyle="arc3,rad=%s" % rad, linestyle=ls))


Y, H, Wb = 2.75, 1.25, 2.2
xs = [0.1, 2.75, 5.4, 8.05, 10.7]
txt = ["1  A person labels\n20 frames\nof the new video", "2  Train,\npredict\nevery frame", "3  Find frames\nnot to trust\n(fitting + PCA)",
       "4  Repair with\nthe heat map,\ncheck the shape", "5  Retrain on\nthe video's\nown frames"]
for x0, t in zip(xs, txt):
    box(x0, Y, Wb, H, t, fs=14)
for a_, b_ in zip(xs[:-1], xs[1:]):
    arrow((a_ + Wb + 0.03, Y + H / 2), (b_ - 0.03, Y + H / 2))
arrow((xs[4] + Wb / 2, Y - 0.05), (xs[1] + Wb / 2, Y - 0.05), rad=-0.32)
ax.text((xs[4] + xs[1] + Wb) / 2, 1.05, "one turn of the loop, no new labels", ha="center", fontsize=15, color=NAVY, style="italic")
box(3.3, 0.08, 6.6, 0.62, "Human check: a labeled sample after each turn", fc="#FBF3E8", ec=BROWN, fs=15)
arrow((xs[1] + Wb / 2, Y + H + 0.05), (xs[0] + Wb / 2, Y + H + 0.05), color=BROWN, rad=0.45)
ax.text(xs[0] + 0.05, Y + H + 0.85, "active learning: the computer picks 20 more frames\nto label, until the error stops improving",
        ha="left", va="bottom", fontsize=14, color=BROWN, style="italic")
ax.text((xs[2] + xs[4] + Wb) / 2, Y + H + 0.28, "automatic, frame by frame, no smoothing over time", ha="center", fontsize=14, color=GRAY)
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
crop("kp_all_keypoints.jpg", "keypoints_one.jpg", (0.668, 0.20, 1, 0.83))
crop("fig_heatmap_examples.jpg", "repair_example.jpg", (0, 0.331 * 86 / 518, 1, 0.331), max_w=2400)      # the four panels without the page titles
crop("fig_error_sheet_above.jpg", "wrong_examples.jpg", (0.4, 0.417, 1, 0.603))
crop("fig_repair_examples.jpg", "repair_examples_more.jpg")
crop("fig_error_sheet_above.jpg", "wrong_frames_sheet.jpg")

# what the lab gets: per-frame traces of one video, drawn from the whole-video prediction that is on disk
# (same definitions as the page: four-point area = pi/4 * width * height; eye opening = y(eyelid bottom) - y(eyelid top))
UNIT, SHUF = "16_20251010_Terra_spont_1", 1712
h5 = os.path.join(ROOT, "v2_new_pupil_top_video_scaling", UNIT, "training-data", "predictions_step02",
                  "%sDLC_Resnet50_EyePupilEllipseSep20shuffle%d_snapshot_120.h5" % (UNIT, SHUF))
d = pd.read_hdf(h5); d.columns = d.columns.droplevel(0)
area = np.pi / 4 * (d["pupil_right"]["x"] - d["pupil_left"]["x"]).abs().to_numpy() * (d["pupil_bottom"]["y"] - d["pupil_top"]["y"]).abs().to_numpy()
opening = (d["eyelid_bottom"]["y"] - d["eyelid_top"]["y"]).to_numpy()
cx = ((d["pupil_left"]["x"] + d["pupil_right"]["x"]) / 2).to_numpy(); cx = cx - np.median(cx)
t = np.arange(len(d)) / 60.0
clipf = os.path.join(FIG, "demo_clip.json")
c0, c1 = (json.load(open(clipf))["start"] / 60.0, json.load(open(clipf))["end"] / 60.0) if os.path.exists(clipf) else (439.2, 447.2)
z0, z1 = c0 - 11, c1 + 11
thr = st["blink"]["Terra"]["threshold_px"]
st["traces"] = {"video": 16, "mouse": "Terra", "frames": int(len(d)), "area_median_px2": int(round(float(np.median(area)))),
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

# backup figures, copied as they are on the page
for src in ["fig_model_selection.jpg", "all_view_fewer.jpg", "all_view_main.jpg", "fig_kp_conf_error.jpg",
            "fig_acceptance_by_finder.png", "fig_noal_vs_al_by_layers.png", "fig_remaining_wrong_line_curve.png",
            "fig_eye_area.jpg", "fig_blink_dist.jpg", "fig_spotcheck_review.png", "fig_finders_all_signals.png"]:
    p = os.path.join(ASSETS, src)
    if os.path.exists(p):
        shutil.copy(p, os.path.join(FIG, "backup_" + src))
    else:
        print("missing asset:", src)
json.dump(st, open(os.path.join(HERE, "stats.json"), "w"), indent=1, ensure_ascii=False)
print("done")
