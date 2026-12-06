"""Page 9.4, block 5e (2026-12-03): the repair loop started directly from the 20-label model, against active learning.

Nine stages per video, always in this order:
  original model (no label of the video)  ->  20-label model (= start of active learning = start of the direct loop)
  ->  direct loop turns 1, 2, 3  |  active-learning plateau model  ->  loop turns 1, 2, 3 after the plateau.
Only videos whose whole-video sample (scripts/wrong_share.py, 70 frames in 5 layers) is labeled and scored are drawn;
a video labeled later appears by running this script again. Nothing existing is changed: it reads eval.csv of every
model and results/wrong_share/videoNN/wrong_share.csv, and scores the original model with the same functions
(blind_test_set.errors, wrong_share.tally / core).

  python noal_vs_al_figures.py      -> results/self_training_noal/figures/noal_vs_al_{median,flagged_layers,whole_video}.png
                                       results/self_training_noal/noal_vs_al_summary.csv
"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import wrong_share as W

warnings.filterwarnings("ignore")
B = W.B
OUT = W.ST_C
RES = W.RES
FIG = OUT / "figures"
LOCAL = W.RES.parent.parent / "local_data" / "self_training_noal"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888",
                     "axes.labelcolor": "#222", "xtick.color": "#444", "ytick.color": "#444", "axes.titlesize": 11})
PINK = ["#cc79a7", "#5b4a9e", "#a8672a"]          # turn 1, 2, 3: the colours of block 5d
# key, label, colour, hatch, position inside the group of a video (a gap between the two arms)
STAGES = [("original_model", "original model (no label of the video)", "#d0d0d0", None, 0),
          ("round0_noal", "20-label model (start of active learning and of the direct loop)", "#6f6f6f", None, 1),
          ("round1_noal", "direct loop, turn 1", PINK[0], None, 2), ("round2_noal", "direct loop, turn 2", PINK[1], None, 3),
          ("round3_noal", "direct loop, turn 3", PINK[2], None, 4),
          ("teacher", "active-learning plateau model", "#222222", None, 5.6),
          ("round1_formal", "plateau + loop, turn 1", PINK[0], "///", 6.6), ("round2_formal", "plateau + loop, turn 2", PINK[1], "///", 7.6),
          ("round3_formal", "plateau + loop, turn 3", PINK[2], "///", 8.6)]
FLAGGED = "layers S4 to D (flagged at some stage, or models apart)"
STABLE = "layer E (never flagged, stable)"


def videos():
    vs = []
    for d in sorted(W.RES.glob("wrong_share/video*/wrong_share.csv")):
        v = int(d.parent.name[5:])
        if len(W.models_of(v)) == 8:
            vs.append(v)
    return vs


def eval_of(v, k):
    root = W.ST_A if k in ("teacher", "round1_formal", "round2_formal", "round3_formal") else W.ST_C
    f = root / f"video{v:02d}" / k / "eval.csv"
    return pd.read_csv(f).iloc[0] if f.exists() else None


def original_rows(v):
    """The original model through the scorer of wrong_share.score: same labels, same line, same layers and estimate."""
    h5 = sorted((LOCAL / f"video{v:02d}" / "original_model" / "predictions").glob("*.h5"))
    if not h5:
        return {}
    D = pd.read_csv(W.vdir(v) / "cells.csv.gz")
    L, key = W.read_labels(v)
    want = W.check_design(v, D, key)
    L["stratum"], L["weight"] = key.set_index("frame").layer.reindex(L.index).to_numpy(), np.nan
    Lp = L[L.labeled_points > 0]
    E, _ = B.errors(v, Lp, {"original_model": h5[-1]})
    wrong = {int(f): bool(e > W.LINE) for f, e in zip(E.frame, E.error)}
    judged = set(int(f) for f in Lp.index)
    lay = D.layer.to_numpy()
    rng = np.random.default_rng(W.SEED)
    return {nm: W.row_of(D, want, judged, wrong, dom, rng)
            for nm, dom in (("whole video", np.ones(len(D), bool)), (FLAGGED, lay != "E"), (STABLE, lay == "E"))}


def from_flagged(a, b, c):
    """The part of the whole-video estimate (row a) that comes from the flagged layers S4 to D (row b): the estimate with
    the stable layer E (row c) left out of the numerator, in the weights of the whole-video estimate itself (frames of a
    layer x judged share of its sample, wrong_share.core). A lower limit of the whole-video share; it equals the bar when
    no stable sample frame is wrong."""
    q = W.quota_of(int(a["frames"]))
    wf = 0.0
    for part in str(b["by_layer"]).split("; "):
        name, frac, _, N = part.split()
        j, N = int(frac.split("/")[1]), int(N)
        if N and name != "E":
            wf += N * j / min(q[name], N)
    we = c["frames"] * c["judged"] / c["sampled"] if c["sampled"] else float(c["frames"])
    low = b["wrong_share_pct"] * wf / (wf + we)
    pe = c["wrong_in_sample"] / c["judged"] if c["judged"] else 0.0
    assert abs(low + 100 * pe * we / (wf + we) - a["wrong_share_pct"]) < 0.003, (low, pe, a["wrong_share_pct"])
    return round(float(low), 3)


def table():
    rows = []
    for v in videos():
        S = pd.read_csv(W.vdir(v) / "wrong_share.csv")
        orig = original_rows(v)
        for k, lab, *_ in STAGES:
            ev = eval_of(v, k)
            if ev is None:
                continue
            if k == "original_model":
                if not orig:
                    continue
                part = orig
            else:
                part = {nm: S[(S.model == k) & (S.part == nm)].iloc[0] for nm in ("whole video", FLAGGED, STABLE)}
            a, b, c = part["whole video"], part[FLAGGED], part[STABLE]
            rows.append({"video": v, "model": k, "stage": lab, "truth_median_error_pct": ev.median_error_pct, "truth_wrong_frames_of_70": int(ev.wrong_frames),
                         "sample_judged": int(a["judged"]), "sample_cannot_judge": int(a["cannot_judge"]),
                         "flagged_layers_judged": int(b["judged"]), "flagged_layers_wrong": int(b["wrong_in_sample"]),
                         "flagged_layers_wrong_pct": b["wrong_share_pct"], "flagged_layers_lo": b["lo_pct"], "flagged_layers_hi": b["hi_pct"],
                         "stable_layer_judged": int(c["judged"]), "stable_layer_wrong": int(c["wrong_in_sample"]),
                         "whole_video_wrong_pct": a["wrong_share_pct"], "whole_video_lo": a["lo_pct"], "whole_video_hi": a["hi_pct"],
                         "whole_video_from_flagged_pct": from_flagged(a, b, c),
                         # wrong frames found among the flagged frames, as a share of ALL frames of the video (the stable
                         # frames are left out, so a lower limit of the whole-video share): flagged share x wrong share
                         "all_frames": int(a["frames"]), "flagged_frames": int(b["frames"]),
                         "found_in_flagged_pct_of_video": round(b["wrong_share_pct"] * b["frames"] / a["frames"], 3),
                         "found_in_flagged_lo": round(b["lo_pct"] * b["frames"] / a["frames"], 3),
                         "found_in_flagged_hi": round(b["hi_pct"] * b["frames"] / a["frames"], 3)})
    return pd.DataFrame(rows)


def bars(T, col, ylabel, title, name, fmt="{:.1f}", clip=None, err=None, note=None, mark=None):
    """mark: (column, legend text): a short black horizontal line on every bar at that column's value."""
    vs = sorted(T.video.unique())
    fig, ax = plt.subplots(figsize=(15.5, 4.8))
    step = 10.6
    for k, lab, c, hatch, pos in STAGES:
        g = T[T.model == k].set_index("video")
        xs = [i * step + pos for i, v in enumerate(vs) if v in g.index]
        ys = np.array([g.loc[v, col] for v in vs if v in g.index], float)
        if not len(xs):
            continue
        ax.bar(xs, np.minimum(ys, clip) if clip else ys, 0.86, color=c, hatch=hatch, edgecolor="white", linewidth=0.5, label=lab)
        if err:
            lo = np.array([g.loc[v, err[0]] for v in vs if v in g.index], float)
            hi = np.array([g.loc[v, err[1]] for v in vs if v in g.index], float)
            ax.vlines(xs, np.minimum(lo, clip) if clip else lo, np.minimum(hi, clip) if clip else hi, color="#444", linewidth=0.8)
        if mark:
            ms = np.array([g.loc[v, mark[0]] for v in vs if v in g.index], float)
            ax.hlines(np.minimum(ms, clip) if clip else ms, np.array(xs) - 0.43, np.array(xs) + 0.43, color="black", linewidth=1.6, zorder=3)
            for x, m, y in zip(xs, ms, ys):          # the line's value where it is not the top of the bar
                if y - m > 0.05 and (not clip or m < clip):
                    ax.text(x, m + 0.04, fmt.format(m), ha="center", va="bottom", fontsize=7, color="#222", zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85))
        for x, y in zip(xs, ys):
            if clip and y > clip:   # bar cut at the top of the axis: its real value above it, in red
                ax.text(x, clip * 1.012, fmt.format(y), ha="center", va="bottom", fontsize=7.5, color="#b00020", fontweight="bold")
            else:
                ax.text(x, y, fmt.format(y), ha="center", va="bottom", fontsize=7.5, color="#222",
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.75) if err else None)
    if clip:
        ax.set_ylim(0, clip * 1.1)
        inside = bool(err or (mark and note))      # a note line sits above the axes: the red legend goes inside
        ax.text(1.0, 0.985 if inside else 1.02, f"Red number = real value of a bar taller than the axis (the bar is cut at {clip:g} %)", transform=ax.transAxes,
                ha="right", va="top" if inside else "bottom", fontsize=8.3, color="#b00020", bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85) if inside else None)
    ax.set_xticks([i * step + 4.3 for i in range(len(vs))])
    ax.set_xticklabels([f"video {v}" for v in vs])
    ax.set_xlim(-1, (len(vs) - 1) * step + 9.6)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#e4e4e4", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", pad=34 if err else 6)
    hs, ls = ax.get_legend_handles_labels()
    if err:   # what the black line is, said in the figure itself
        ax.text(0, 1.012, note or "Black line on a bar = 95 % confidence interval of that bar. The bar is counted on a random sample (about 58 hand-labeled frames per video);\n"
                          "the line is the range that holds, with 95 % confidence, the share over ALL such frames of the video. It shows sampling uncertainty, not model quality.",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=8.3, color="#333")
        hs.append(plt.Line2D([0], [0], color="#444", linewidth=0.8)); ls.append("95 % confidence interval (Clopper-Pearson per layer or group, combined)")
    if mark:
        if note:
            ax.text(0, 1.012, note, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.3, color="#333")
            ax.set_title(title, loc="left", pad=34)
        hs.append(plt.Line2D([0], [0], color="black", linewidth=1.6)); ls.append(mark[1])
    ax.legend(hs, ls, frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


def by_groups(T):
    """Whole-video wrong share by groups (remaining_wrong_frames.py, estimate 3, rates of the video itself): flagged share x
    wrong share among the labeled flagged frames + not-flagged share x wrong share among the truth frames and the stable
    sample frames together. Read from results/remaining_wrong/per_video_method.csv, not recomputed."""
    f = RES / "remaining_wrong" / "per_video_method.csv"
    if not f.exists():
        return
    G = pd.read_csv(f)[["video", "model", "groups_local_pct", "groups_local_lo", "groups_local_hi", "local_counts", "groups_corrected_pct",
                        "label_noise_correction_pp", "groups_corrected_lo", "groups_corrected_hi", "groups_local_line_minus_s_pct", "groups_local_line_plus_s_pct"]]
    X = T[["video", "model"]].merge(G, on=["video", "model"], how="inner")
    X.to_csv(OUT / "noal_vs_al_by_groups.csv", index=False)
    bars(X, "groups_corrected_pct", "estimated wrong frames\nin the whole video, %",
         f"Estimated share of wrong frames in the whole video, by flagged / not flagged, {X.video.nunique()} videos labeled so far", "noal_vs_al_by_groups.png",
         fmt="{:.2f}", clip=6.0, err=("groups_corrected_lo", "groups_corrected_hi"),
         note="Bar = flagged share of the video x wrong share among the hand-labeled flagged frames + not-flagged share x wrong share among the hand-labeled\n"
              "not-flagged frames (70 truth frames and 12 stable sample frames), both corrected for label noise. Black line = 95 % confidence interval of the bar.")


def by_layers(T):
    """Whole-video wrong share by the layers the sample was drawn in (remaining_wrong_frames.py, estimate 6): layer share of
    the video x wrong share among the hand-labeled frames of the layer (random sample frames and the truth frames that fall
    in the layer), corrected for label noise. Read from results/remaining_wrong/by_layers.csv, not recomputed."""
    f = RES / "remaining_wrong" / "by_layers.csv"
    if not f.exists():
        return
    X = T[["video", "model"]].merge(pd.read_csv(f), on=["video", "model"], how="inner")
    X.to_csv(OUT / "noal_vs_al_by_layers.csv", index=False)
    bars(X, "layers_corrected_pct", "estimated wrong frames\nin the whole video, %",
         f"Estimated share of wrong frames in the whole video, weighted by layer, corrected for label noise, {X.video.nunique()} videos labeled so far",
         "noal_vs_al_by_layers.png", fmt="{:.2f}", clip=6.0, err=("layers_corrected_lo", "layers_corrected_hi"),
         note="Bar = sum over the 5 layers of the video (flagged at 4 stages, at 2 or 3, at 1, never flagged but models apart, never flagged and stable) of: share of the layer\n"
              "x wrong share among its hand-labeled frames (random sample frames + truth frames in the layer, about 150 per video), corrected for label noise. Black line = 95 % CI.")


def main():
    T = table()
    # the numbers drawn are the stored ones: eval.csv and wrong_share.csv are read, not recomputed (original model aside)
    for v in videos():
        S = pd.read_csv(W.vdir(v) / "wrong_share.csv")
        for k in W.models_of(v):
            a = T[(T.video == v) & (T.model == k)].iloc[0]
            assert a.whole_video_wrong_pct == S[(S.model == k) & (S.part == "whole video")].iloc[0].wrong_share_pct
    T.to_csv(OUT / "noal_vs_al_summary.csv", index=False)
    n = T.video.nunique()
    bars(T, "truth_median_error_pct", "median error on the 70 truth frames\n(% of the eye width)",
         f"Median error on the truth frames, {n} videos labeled so far", "noal_vs_al_median.png", fmt="{:.2f}")
    bars(T, "flagged_layers_wrong_pct", "wrong frames among the frames flagged\nat some stage (layers S4 to D), %",
         f"Wrong frames among the frames flagged at some stage, {n} videos labeled so far", "noal_vs_al_flagged_layers.png",
         fmt="{:.0f}", err=("flagged_layers_lo", "flagged_layers_hi"))
    bars(T, "found_in_flagged_pct_of_video", "wrong frames found among the flagged\nframes, % of ALL frames of the video",
         f"Wrong frames found among the flagged frames, as a share of the whole video, {n} videos labeled so far", "noal_vs_al_found_in_flagged.png",
         fmt="{:.2f}", err=("found_in_flagged_lo", "found_in_flagged_hi"),
         note="Bar = (flagged frames / all frames of the video) x (wrong share among the flagged frames, previous figure). Only the 58 sampled flagged frames are used;\n"
              "the never-flagged, stable frames are left out, so this is a lower limit of the whole-video share. Black line = 95 % confidence interval of the bar.")
    bars(T, "whole_video_wrong_pct", "estimated wrong frames\nin the whole video, %",
         f"Estimated share of wrong frames in the whole video, {n} videos labeled so far", "noal_vs_al_whole_video.png", fmt="{:.2f}", clip=5.0)
    # the two figures above in one: the whole-video bar with its lower limit (the part from the flagged frames) as a line
    bars(T, "whole_video_wrong_pct", "estimated wrong frames\nin the whole video, %",
         f"Estimated share of wrong frames in the whole video, with its lower limit, {n} videos labeled so far", "noal_vs_al_whole_video_with_limit.png",
         fmt="{:.2f}", clip=5.0, mark=("whole_video_from_flagged_pct", "lower limit: the wrong frames among the flagged frames only"),
         note="Bar = estimate over all frames (70 sampled frames per video). Black line = the part of the bar that comes from the frames flagged at some stage (58 sampled frames):\n"
              "a lower limit. The part of a bar above its line comes from the never-flagged, stable frames (12 sampled per video, so one frame stands for about 8 % of the video).")
    by_groups(T)
    by_layers(T)
    print(T[["video", "model", "truth_median_error_pct", "truth_wrong_frames_of_70", "flagged_layers_wrong", "flagged_layers_judged",
             "flagged_layers_wrong_pct", "stable_layer_wrong", "stable_layer_judged", "whole_video_wrong_pct", "whole_video_lo", "whole_video_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
