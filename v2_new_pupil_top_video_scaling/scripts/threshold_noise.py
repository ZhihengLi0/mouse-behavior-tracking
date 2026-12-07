"""Label noise and the wrong-frame line; a cheaper way to draw the frames to label (2026-12-04, local analysis).

The line stays at 0.14 (LINE). Reads results/remaining_wrong/{per_frame.csv.gz, group_shares.csv} and stored files only.
A  label noise: the same frames labeled twice (turn-2 check frames before and after the labeler's review); d = change of
   the frame error of one model between the two labelings; s = SD(d) / sqrt(2) = noise of one labeling (if independent).
B  curve: share of frames with error > t', t' from 0.05 to 0.30, per model and group.
C  at 0.14: (1) line moved by +-s (Barlow's cut shift) = range from label noise; (2) SIMEX (Cook & Stefanski 1994): noise
   of variance lam * s^2 added, lam = 0.5 ... 2, quadratic in lam extrapolated to lam = -1 = share without label noise;
   (3) soft count: a frame counts as P(error + noise > 0.14) = Phi((e - 0.14) / s) instead of 0 or 1.
D  the three carried into the whole-video estimate by groups (pooled rates, group shares of each video).
E  drawing design: frames split into bins of the label-free signal z = max(fit / its threshold, PCA / its threshold);
   Neyman allocation n_h ~ N_h sqrt(p_h (1 - p_h)) against the present split (58 flagged + 12 not flagged) and a plain
   random draw, by formula and by simulation. Nothing is drawn.
Writes results/remaining_wrong/noise/. Does not start DeepLabCut.
"""
import glob
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

RES = Path(__file__).resolve().parent.parent / "results"
IN, OUT = RES / "remaining_wrong", RES / "remaining_wrong" / "noise"
LINE = 0.14
MAIN = ["teacher", "teacher + repair", "round1_formal", "round1_formal + repair", "round2_formal", "round2_formal + repair", "round3_formal"]
BASE = "not flagged"
RNG = np.random.default_rng(20261204)
BINS = [0, 0.25, 0.5, 1.0, 1.5, 3.0, np.inf]
BINN = ["z < 0.25", "0.25 to 0.5", "0.5 to 1 (just below flagging)", "1 to 1.5 (just flagged)", "1.5 to 3", "z > 3"]


# ------------------------------------------------------------------------------------------------------------ A noise
def noise():
    d = []
    for f in sorted(glob.glob(str(RES / "blind_test" / "video*" / "turn2" / "per_frame_before_review.csv"))):
        a, b = pd.read_csv(f), pd.read_csv(f.replace("_before_review", ""))
        m = a.merge(b, on=["model", "frame"], suffixes=("_a", "_b"))
        m["video"] = int(Path(f).parts[-3][5:])
        d.append(m)
    M = pd.concat(d)
    M = M[M.model.isin(["teacher", "round1_formal", "round2_formal", "round3_formal"])].copy()
    M["d"] = M.error_b - M.error_a
    M["mean_e"] = (M.error_a + M.error_b) / 2
    M["crossed"] = (M.error_a > LINE) != (M.error_b > LINE)
    rows = []
    for k, g in list(M.groupby("model")) + [("all four models", M)]:
        rows.append({"model": k, "pairs": len(g), "frames": g[["video", "frame"]].drop_duplicates().shape[0], "changed": int((g.d.abs() > 1e-6).sum()),
                     "mean_d": g.d.mean(), "sd_d": g.d.std(), "s_one_labeling": g.d.std() / np.sqrt(2), "median_abs_d": g.d.abs().median(),
                     "p90_abs_d": g.d.abs().quantile(0.9), "crossed_line": int(g.crossed.sum()),
                     "sd_d_error_below_0.10": g[g.mean_e < 0.10].d.std(), "sd_d_error_0.10_to_0.20": g[(g.mean_e >= 0.10) & (g.mean_e < 0.20)].d.std(),
                     "sd_d_error_above_0.20": g[g.mean_e >= 0.20].d.std()})
    N = pd.DataFrame(rows).round(5)
    N.to_csv(OUT / "label_noise.csv", index=False)
    M[["video", "model", "frame", "error_a", "error_b", "d", "crossed"]].round(5).to_csv(OUT / "label_noise_pairs.csv", index=False)
    return float(N[N.model == "all four models"].s_one_labeling.iloc[0]), N, M


# ------------------------------------------------------------------------------------------------- B, C, D estimates
def counted(E):
    G = E[E.group != ""]
    return G[(G.group != BASE) | G.set.isin(("truth", "sample_E"))]


def simex(e, s, lams=(0.5, 1.0, 1.5, 2.0), reps=400):
    """Share above the line with the label noise removed: quadratic extrapolation to lam = -1."""
    if len(e) == 0:
        return np.nan
    y = [float((e > LINE).mean())]
    for lam in lams:
        y.append(float(np.mean([(e + RNG.normal(0, np.sqrt(lam) * s, len(e)) > LINE).mean() for _ in range(reps)])))
    c = np.polyfit([0.0, *lams], y, 2)
    return float(np.clip(np.polyval(c, -1.0), 0, 1))


def rates(G, s):
    rows = []
    for (k, g), x in G.groupby(["model", "group"]):
        e = x.error.to_numpy()
        rows.append({"model": k, "group": g, "frames": len(e), "hard": (e > LINE).mean(), "line_minus_s": (e > LINE - s).mean(), "line_plus_s": (e > LINE + s).mean(),
                     "simex": simex(e, s), "soft": norm.cdf((e - LINE) / s).mean(), "within_s_of_line": int((np.abs(e - LINE) <= s).sum()),
                     "below_line_0.10_0.14": int(((e > 0.10) & (e <= LINE)).sum()), "above_line_0.14_0.18": int(((e > LINE) & (e <= 0.18)).sum())})
    return pd.DataFrame(rows)


def whole(Rt, S):
    """Whole-video estimate by groups for every way of counting: group share of the video x pooled rate."""
    X = S.merge(Rt, on=["model", "group"], how="left")
    out = []
    for (v, k), g in X.groupby(["video", "model"]):
        r = {"video": v, "model": k}
        for c in ("hard", "line_minus_s", "line_plus_s", "simex", "soft"):
            r[c] = 100 * float((g.share * g[c].fillna(0)).sum())
        out.append(r)
    return pd.DataFrame(out)


def curve(G):
    ts = np.round(np.arange(0.05, 0.3001, 0.005), 3)
    rows = []
    for (k, g), x in G[G.model.isin(MAIN)].groupby(["model", "group"]):
        e = x.error.to_numpy()
        for t in ts:
            rows.append({"model": k, "group": g, "line": t, "share_above_pct": 100 * (e > t).mean(), "frames": len(e)})
    C = pd.DataFrame(rows)
    C.round(3).to_csv(OUT / "curve.csv", index=False)
    return C


# ------------------------------------------------------------------------------------------------------- E the design
def signal(v, k):
    """z of every frame of the video for a model: max(fit / threshold, pca / threshold); flagged = z >= 1."""
    d = RES / "self_training" / f"video{v:02d}"
    if k == "teacher":
        F = pd.read_csv(d / "repair_formal" / "frames_all.csv.gz", usecols=["fit_rel", "pca_rel", "flag_fit", "flag_pca"])
        fit, pca, ff, fp = F.fit_rel.to_numpy(float), F.pca_rel.to_numpy(float), F.flag_fit.to_numpy(bool), F.flag_pca.to_numpy(bool)
    else:
        F = pd.read_csv(d / k / "flags.csv.gz")
        fit, pca, ff, fp = F.fit_dev_eye.to_numpy(float), F.pca_score.to_numpy(float), F.fit_flag.to_numpy(bool), F.pca_flag.to_numpy(bool)
    tf = np.nanmin(fit[ff]) if ff.any() else np.inf
    tp = np.nanmin(pca[fp]) if fp.any() else np.inf
    z = np.fmax(np.nan_to_num(fit / tf, nan=0.0), np.nan_to_num(pca / tp, nan=0.0))
    return z, ff | fp


def design(E, n_total=70):
    rows, sims = [], []
    for k in ("teacher", "round1_formal"):
        Ek = E[E.model == k]
        per = []
        for v in sorted(Ek.video.unique()):
            z, fl = signal(v, k)
            b = np.digitize(z, BINS[1:-1])
            b = np.where(fl, np.maximum(b, 3), np.minimum(b, 2))           # a flagged frame is in a flagged bin (nan of one signal)
            x = Ek[Ek.video == v]
            xb = b[x.frame.to_numpy(int)]
            use = (xb >= 3) | np.isin(x.set.to_numpy(), ("truth", "sample_E"))                 # not-flagged bins: truth frames only, as in the estimate
            for h in range(6):
                i = (xb == h) & use
                per.append({"model": k, "video": v, "bin": h, "N": int((b == h).sum()), "labeled": int(i.sum()), "wrong": int((x.error.to_numpy()[i] > LINE).sum())})
        P = pd.DataFrame(per)
        pool = P.groupby("bin")[["labeled", "wrong"]].sum()
        p = ((pool.wrong + 0.5) / (pool.labeled + 1)).to_numpy()            # pooled rate of the bin, never exactly 0 or 1
        for v, g in P.groupby("video"):
            N = g.sort_values("bin").N.to_numpy(float)
            Wh, sd = N / N.sum(), np.sqrt(p * (1 - p))
            alloc = {"plain random": n_total * Wh,
                     "present (58 flagged + 12 not flagged)": np.r_[12 * N[:3] / max(N[:3].sum(), 1), 58 * N[3:] / max(N[3:].sum(), 1)],
                     "Neyman": n_total * Wh * sd / (Wh * sd).sum()}
            truth = float((Wh * p).sum())
            for name, n in alloc.items():
                n = np.maximum(np.minimum(n, N), 1e-9)
                se = np.sqrt(np.sum(np.where(N > 0, Wh ** 2 * p * (1 - p) / n, 0)))
                ni = np.maximum(np.round(n).astype(int), (N > 0).astype(int))   # at least one frame from every bin that exists
                ni = np.minimum(ni, N.astype(int))
                est = np.array([np.sum(Wh * np.where(ni > 0, RNG.binomial(ni, p) / np.maximum(ni, 1), 0)) for _ in range(2000)])
                rows.append({"model": k, "video": v, "allocation": name, "wrong_share_pct": 100 * truth, "se_formula_pp": 100 * se, "sim_mean_pct": 100 * est.mean(),
                             "sim_sd_pp": 100 * est.std(), "frames_drawn": int(ni.sum()), **{f"n_{BINN[h]}": float(n[h]) for h in range(6)}})
        pool["rate_pct"] = 100 * pool.wrong / pool.labeled
        pool["frames_all_videos"] = P.groupby("bin").N.sum()
        pool["share_of_frames_pct"] = 100 * pool.frames_all_videos / pool.frames_all_videos.sum()
        pool.insert(0, "signal_bin", BINN); pool.insert(0, "model", k)
        sims.append(pool.reset_index(drop=True))
    D = pd.DataFrame(rows)
    D.round(4).to_csv(OUT / "design_by_video.csv", index=False)
    Bn = pd.concat(sims); Bn.round(3).to_csv(OUT / "design_bins.csv", index=False)
    A = D.groupby(["model", "allocation"]).agg(videos=("video", "nunique"), median_se_formula_pp=("se_formula_pp", "median"), median_sim_sd_pp=("sim_sd_pp", "median"),
                                               median_bias_pp=("sim_mean_pct", lambda x: 0.0), **{f"n_{b}": (f"n_{b}", "median") for b in BINN}).reset_index()
    A["median_bias_pp"] = D.assign(b=D.sim_mean_pct - D.wrong_share_pct).groupby(["model", "allocation"]).b.median().to_numpy()
    A.round(3).to_csv(OUT / "design_summary.csv", index=False)
    return A, Bn


def check():
    """Known answer: errors with a known share above the line, noise added, SIMEX and soft count compared with the truth."""
    e0 = np.abs(RNG.normal(0.06, 0.07, 4000)) + RNG.exponential(0.02, 4000)
    s = 0.012
    e = e0 + RNG.normal(0, s, len(e0))
    return {"true_pct": 100 * (e0 > LINE).mean(), "observed_pct": 100 * (e > LINE).mean(), "simex_pct": 100 * simex(e, s), "soft_pct": 100 * norm.cdf((e - LINE) / s).mean()}


def main():
    OUT.mkdir(exist_ok=True)
    E = pd.read_csv(IN / "per_frame.csv.gz")
    S = pd.read_csv(IN / "group_shares.csv")
    s, N, M = noise()
    G = counted(E)
    assert abs(simex(np.array([0.1, 0.2, 0.3]), 1e-12) - 2 / 3) < 1e-9
    curve(G)
    tabs = []
    for f in (1.0, 1.5, 2.0):
        Rt = rates(G[G.model.isin(MAIN)], f * s)
        Rt.insert(0, "noise", f"{f:g} s"); Rt.insert(1, "s_eye_width", f * s)
        Wv = whole(Rt.drop(columns=["noise", "s_eye_width"]), S[S.model.isin(MAIN)])
        md = Wv.groupby("model")[["hard", "line_minus_s", "line_plus_s", "simex", "soft"]].median().reindex(MAIN).reset_index()
        md.insert(0, "noise", f"{f:g} s")
        tabs.append((Rt, md))
    pd.concat([t[0] for t in tabs]).round(5).to_csv(OUT / "group_rates_with_noise.csv", index=False)
    Wm = pd.concat([t[1] for t in tabs]).round(3)
    Wm.to_csv(OUT / "whole_video_median_with_noise.csv", index=False)
    A, Bn = design(E)
    ck = check()
    pd.DataFrame([ck]).round(3).to_csv(OUT / "known_answer_check.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(N.to_string(index=False)); print("s =", round(s, 5))
    print(tabs[0][0][["model", "group", "frames", "hard", "line_minus_s", "line_plus_s", "simex", "soft", "within_s_of_line", "below_line_0.10_0.14", "above_line_0.14_0.18"]].round(4).to_string(index=False))
    print(Wm.to_string(index=False)); print(Bn.round(2).to_string(index=False)); print(A.round(3).to_string(index=False)); print(ck)


if __name__ == "__main__":
    main()
