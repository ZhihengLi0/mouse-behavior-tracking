"""Figures of remaining_wrong_frames.py and remaining_wrong_estimators.py (2026-12-04). English labels only.
    python remaining_wrong_figures.py -> results/remaining_wrong/figures/*.png"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "results" / "remaining_wrong"
FIG = OUT / "figures"
M = [("teacher", "active-learning\nplateau", "#222222"), ("teacher + repair", "plateau\n+ repair", "#777777"), ("round1_formal", "loop\nturn 1", "#c977a4"),
     ("round1_formal + repair", "turn 1\n+ repair", "#e3b3cf"), ("round2_formal", "loop\nturn 2", "#5b4a9e"), ("round2_formal + repair", "turn 2\n+ repair", "#a79bd0"),
     ("round3_formal", "loop\nturn 3", "#a8672a")]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def dots(R, col, title, name, note):
    fig, ax = plt.subplots(figsize=(11, 4.8))
    rng = np.random.default_rng(1)
    for i, (k, lab, c) in enumerate(M):
        y = R[R.model == k][col].dropna().to_numpy()
        ax.scatter(i + rng.uniform(-0.16, 0.16, len(y)), y, s=26, color=c, edgecolor="white", linewidth=0.5, zorder=3)
        md = np.median(y)
        ax.hlines(md, i - 0.3, i + 0.3, color="#111", linewidth=1.6, zorder=4)
        ax.text(i + 0.33, md, f"{md:.2f}", va="center", fontsize=9, color="#111")
    ax.set_xticks(range(len(M))); ax.set_xticklabels([m[1] for m in M]); ax.tick_params(axis="x", length=0)
    ax.set_yscale("symlog", linthresh=1, linscale=1.2)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1, 2, 5, 10]); ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1", "2", "5", "10"])
    ax.set_ylim(0, 15)
    ax.set_ylabel("estimated wrong frames\nin the whole video, %")
    ax.grid(axis="y", color="#e4e4e4", linewidth=0.6); ax.set_axisbelow(True)
    ax.set_title(title, loc="left", pad=30)
    ax.text(0, 1.015, note, transform=ax.transAxes, fontsize=8.3, color="#333", va="bottom")
    FIG.mkdir(exist_ok=True); fig.savefig(FIG / name, dpi=170, bbox_inches="tight"); plt.close(fig); print("wrote", FIG / name)


def per_video(R):
    sel = [M[0], M[1], M[2], M[5]]
    vs = sorted(R.video.unique())
    fig, ax = plt.subplots(figsize=(15.5, 4.6))
    for j, (k, lab, c) in enumerate(sel):
        g = R[R.model == k].set_index("video").groups_local_pct.reindex(vs)
        ax.bar(np.arange(len(vs)) + (j - 1.5) * 0.2, g, 0.19, color=c, edgecolor="white", linewidth=0.4, label=lab.replace("\n", " "))
    ax.set_xticks(range(len(vs))); ax.set_xticklabels([f"video {v}" for v in vs], fontsize=8.5); ax.tick_params(axis="x", length=0)
    ax.set_ylabel("estimated wrong frames\nin the whole video, %")
    ax.grid(axis="y", color="#e4e4e4", linewidth=0.6); ax.set_axisbelow(True)
    ax.set_title("Estimated share of wrong frames in the whole video, every video (rates counted on the video's own labeled frames)", loc="left")
    ax.legend(frameon=False, ncol=4, loc="upper right", fontsize=9)
    fig.savefig(FIG / "per_video.png", dpi=170, bbox_inches="tight"); plt.close(fig); print("wrote per_video.png")


def estimators():
    T = pd.read_csv(OUT / "estimator_test.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, k, lab in zip(axs, ("teacher", "round1_formal"), ("active-learning plateau model", "model after loop turn 1")):
        g = T[T.model == k]
        z = g[g.estimator == "zero labels"].mean_error_whole_video_pp.iloc[0]
        ax.axhline(z, color="#888", linestyle="--", linewidth=1.2, label="no label of this video (rate of the other videos)")
        for e, c, nm in (("n labels", "#c0392b", "n labels of this video only"), ("n + prior 10", "#1f5fa8", "n labels + rate of the other videos (weight 10 frames)")):
            h = g[g.estimator == e].sort_values("labels_on_this_video")
            ax.plot(h.labels_on_this_video, h.mean_error_whole_video_pp, "o-", color=c, linewidth=2, markersize=6, label=nm)
        ax.set_xticks([3, 5, 10, 20]); ax.set_xlabel("flagged frames labeled by hand on this video (n)")
        ax.set_ylim(0, None); ax.set_title(lab, loc="left", fontsize=10.5)
        ax.grid(axis="y", color="#e4e4e4", linewidth=0.6); ax.set_axisbelow(True)
    axs[0].set_ylabel("mean error of the estimated wrong share,\npercentage points of the whole video")
    axs[1].legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(-0.1, -0.2), ncol=1)
    fig.suptitle("How few labels estimate the wrong share of a video: error against held-back labeled frames", x=0.07, ha="left", fontsize=11.5)
    fig.savefig(FIG / "estimator_test.png", dpi=170, bbox_inches="tight"); plt.close(fig); print("wrote estimator_test.png")


def curve():
    E = pd.read_csv(OUT / "per_frame.csv.gz")
    E = E[E.set == "truth"]
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for k, lab, c in (M[0], M[1], M[2], M[6]):
        x = np.sort(E[E.model == k].error.to_numpy())
        ax.plot(100 * x, 100 * (1 - np.arange(1, len(x) + 1) / len(x)), color=c, linewidth=1.8, label=lab.replace("\n", " "))
    for t in (10, 14, 20):
        ax.axvline(t, color="#b00020" if t == 14 else "#bbb", linewidth=1, linestyle="-" if t == 14 else ":")
    ax.set_yscale("log"); ax.set_xlim(0, 60); ax.set_ylim(0.05, 100)
    ax.set_yticks([0.1, 0.5, 1, 5, 10, 50, 100]); ax.set_yticklabels(["0.1", "0.5", "1", "5", "10", "50", "100"])
    ax.set_xlabel("frame error, % of the eye width (red line: 14 %, the wrong-frame line)")
    ax.set_ylabel("truth frames with a larger error, %")
    ax.set_title("1330 truth frames of 19 videos: share of frames above an error", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9); ax.grid(color="#eee", linewidth=0.6)
    fig.savefig(FIG / "error_curve.png", dpi=170, bbox_inches="tight"); plt.close(fig); print("wrote error_curve.png")


def noise_figs():
    N = OUT / "noise"
    Pp = pd.read_csv(N / "label_noise_pairs.csv"); Pp = Pp[Pp.model == "teacher"]
    sd = pd.read_csv(N / "label_noise.csv").set_index("model").loc["all four models"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].hist(100 * Pp.d, bins=np.arange(-6, 6.01, 0.5), color="#5b6f8a", edgecolor="white")
    axs[0].set_xlabel("change of the frame error between the two labelings, % of the eye width"); axs[0].set_ylabel("frames")
    axs[0].set_title(f"108 frames labeled twice (plateau model): SD of the change {100 * Pp.d.std():.1f} %", loc="left", fontsize=10)
    axs[1].scatter(100 * Pp.error_a, 100 * Pp.error_b, s=16, color="#5b6f8a", edgecolor="white", linewidth=0.4)
    axs[1].plot([0, 60], [0, 60], color="#999", linewidth=0.8)
    axs[1].axvline(14, color="#b00020", linewidth=0.9); axs[1].axhline(14, color="#b00020", linewidth=0.9)
    axs[1].set_xlim(0, 60); axs[1].set_ylim(0, 60)
    axs[1].set_xlabel("frame error with the first labeling, %"); axs[1].set_ylabel("with the second labeling, %")
    axs[1].set_title("red lines: 14 %; a frame in the upper-left or lower-right box changed side", loc="left", fontsize=10)
    fig.savefig(FIG / "label_noise.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    C = pd.read_csv(N / "curve.csv")
    s1 = 100 * float(sd.s_one_labeling)
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, grp, ttl in zip(axs, ("flagged", "not flagged"), ("flagged frames (fitting + PCA), all labeled frames of 19 videos", "frames not flagged, truth frames of 19 videos")):
        for k, lab, c in (M[0], M[2], M[4], M[6]):
            g = C[(C.model == k) & (C.group == grp)]
            ax.plot(100 * g.line, g.share_above_pct, color=c, linewidth=1.9, label=lab.replace("\n", " "))
        ax.axvline(14, color="#b00020", linewidth=1.1)
        ax.axvspan(14 - s1, 14 + s1, color="#b00020", alpha=0.12, linewidth=0)
        ax.axvspan(14 - 2 * s1, 14 + 2 * s1, color="#b00020", alpha=0.06, linewidth=0)
        ax.set_xlabel("position of the line, % of the eye width")
        ax.set_title(ttl, loc="left", fontsize=10); ax.grid(color="#eee", linewidth=0.6); ax.set_xlim(5, 30)
    axs[0].set_ylabel("flagged frames with an error\nabove the line, %"); axs[0].legend(frameon=False, fontsize=9)
    axs[1].set_ylabel("frames not flagged with an error\nabove the line, %")
    axs[1].set_ylim(0, 10)
    fig.suptitle("Share of frames above the line when the line is moved. The definition stays at 14 % (red); bands = +-1 and +-2 times the label noise", x=0.07, ha="left", fontsize=11)
    fig.savefig(FIG / "line_curve.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    A = pd.read_csv(N / "design_summary.csv")
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1, 1.5], "wspace": 0.55})
    names = ["present (58 flagged + 12 not flagged)", "plain random", "Neyman"]; short = ["present split\n(58 flagged + 12 not)", "plain random\n70 frames", "optimal split\n(Neyman)"]
    w = 0.36
    for j, (k, lab, c) in enumerate((("teacher", "plateau model", "#222"), ("round1_formal", "after loop turn 1", "#c977a4"))):
        y = [A[(A.model == k) & (A.allocation == n)].median_sim_sd_pp.iloc[0] for n in names]
        axs[0].bar(np.arange(3) + (j - 0.5) * w, y, w * 0.94, color=c, label=lab)
        for x, v in zip(np.arange(3) + (j - 0.5) * w, y):
            axs[0].text(x, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    axs[0].set_xticks(range(3)); axs[0].set_xticklabels(short, fontsize=9); axs[0].tick_params(axis="x", length=0)
    axs[0].set_ylabel("standard error of the whole-video wrong share\nwith 70 labeled frames, percentage points"); axs[0].legend(frameon=False, fontsize=9)
    axs[0].set_title("Precision of the estimate (median of 19 videos, simulation)", loc="left", fontsize=10)
    bins = [c for c in A.columns if c.startswith("n_")]
    g = A[A.model == "teacher"].set_index("allocation")
    cols = ["#dcdcdc", "#bdbdbd", "#8f8f8f", "#f0c27b", "#e08a3c", "#b5451b"]
    for i, n in enumerate(names):
        left = 0
        for b, c in zip(bins, cols):
            v = g.loc[n, b]
            axs[1].barh(i, v, left=left, color=c, edgecolor="white", linewidth=0.6, label=b[2:] if i == 0 else None)
            if v >= 3:
                axs[1].text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=8.5)
            left += v
    axs[1].set_yticks(range(3)); axs[1].set_yticklabels([x.replace("\n", " ") for x in short], fontsize=9); axs[1].invert_yaxis()
    axs[1].set_xlabel("frames labeled per video, by bin of the label-free signal z (plateau model)")
    axs[1].set_title("Where the 70 frames go (grey: not flagged, orange: flagged)", loc="left", fontsize=10)
    axs[1].legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.savefig(FIG / "design.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    print("wrote label_noise.png line_curve.png design.png")


if __name__ == "__main__":
    R = pd.read_csv(OUT / "per_video_method.csv")
    dots(R, "groups_local_pct", "Estimated share of wrong frames in the whole video, 19 videos (one dot = one video, bar = median)", "across_videos_local.png",
         "Estimate = sum over groups (flagged / repaired / still flagged / not flagged) of: share of the video in the group x wrong share among the hand-labeled frames\nof the group on this video. Not-flagged group counted on the 70 truth frames. Axis linear to 1 %, logarithmic above.")
    dots(R, "groups_pooled_pct", "Same estimate with the wrong rates of all 19 videos pooled (group shares of each video)", "across_videos_pooled.png",
         "Wrong rate of every group counted on the labeled frames of all videos together; only the group shares differ between videos.\nAxis linear to 1 %, logarithmic above.")
    per_video(R); estimators(); curve(); noise_figs()
