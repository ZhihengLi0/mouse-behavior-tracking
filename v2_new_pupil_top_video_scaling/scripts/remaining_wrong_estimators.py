"""Test: how few hand labels give the wrong share of a whole video, and how exactly (2026-12-04, exploratory).

Reads results/remaining_wrong/{per_frame.csv.gz, group_shares.csv} (remaining_wrong_frames.py). For a model, the wrong
share of video v is  flagged share x wrong rate among flagged frames  (+ not-flagged share x its rate, counted apart).
Only the wrong rate among the flagged frames needs labels. Three ways to get it for a video, compared on every video:
  zero labels   the rate of the other videos (leave this video out), no label of this video
  n labels      n of this video's labeled flagged frames, drawn at random
  n + prior     the same n frames, shrunk to the other videos' rate: (x + m p0) / (n + m), m = prior weight in frames
Reference of a split = the rate on the labeled flagged frames NOT drawn (at least 10 of them). Error = |estimate -
reference| x flagged share, in percentage points of the whole video; mean over 500 random splits and over the videos.
Also: the not-flagged frames outside the truth frames, as a check of the not-flagged rate that does not use the truth
frames. Writes results/remaining_wrong/estimator_test.csv, unflagged_check.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "results" / "remaining_wrong"
LINE, REPS, MIN_REF = 0.14, 500, 10
MODELS = ["teacher", "round1_formal", "round2_formal", "round3_formal"]


def main():
    E = pd.read_csv(OUT / "per_frame.csv.gz")
    S = pd.read_csv(OUT / "group_shares.csv")
    E["wrong"] = E.error > LINE
    U = E[(E.group == "not flagged")].assign(truth=lambda d: d.set == "truth")
    U = U.groupby(["model", "truth"]).agg(frames=("wrong", "size"), wrong=("wrong", "sum"), videos=("video", "nunique")).reset_index()
    U["wrong_pct"] = (100 * U.wrong / U.frames).round(2)
    U.to_csv(OUT / "unflagged_check.csv", index=False)
    rng = np.random.default_rng(20261204)
    rows = []
    for k in MODELS:
        F = E[(E.model == k) & (E.group == "flagged")]
        sh = S[(S.model == k) & (S.group == "flagged")].set_index("video").share
        for v, g in F.groupby("video"):
            oth = F[F.video != v]
            p0 = oth.wrong.mean()
            w = g.wrong.to_numpy(float)
            for n in (0, 3, 5, 10, 20):
                if len(w) - n < MIN_REF:
                    continue
                e = {"zero labels": [], "n labels": [], "n + prior 5": [], "n + prior 10": [], "n + prior 20": []}
                for _ in range(REPS if n else 1):
                    i = rng.permutation(len(w))
                    a, ref = w[i[:n]], w[i[n:]].mean()
                    if n == 0:
                        ref = w.mean()
                        e["zero labels"].append(abs(p0 - ref))
                        continue
                    e["n labels"].append(abs(a.mean() - ref))
                    for m in (5, 10, 20):
                        e[f"n + prior {m}"].append(abs((a.sum() + m * p0) / (n + m) - ref))
                for name, x in e.items():
                    if x:
                        rows.append({"model": k, "video": v, "labels_on_this_video": n, "estimator": name, "flagged_share_pct": 100 * sh[v],
                                     "labeled_flagged_frames": len(w), "error_of_rate_pct": 100 * np.mean(x), "error_whole_video_pp": 100 * np.mean(x) * sh[v]})
    R = pd.DataFrame(rows)
    R.round(4).to_csv(OUT / "estimator_test_by_video.csv", index=False)
    T = R.groupby(["model", "labels_on_this_video", "estimator"]).agg(videos=("video", "nunique"), mean_error_of_rate_pct=("error_of_rate_pct", "mean"),
                                                                    mean_error_whole_video_pp=("error_whole_video_pp", "mean"),
                                                                    median_error_whole_video_pp=("error_whole_video_pp", "median"),
                                                                    max_error_whole_video_pp=("error_whole_video_pp", "max")).reset_index()
    T.round(3).to_csv(OUT / "estimator_test.csv", index=False)
    pd.set_option("display.width", 220)
    print(U.to_string(index=False)); print(T.round(3).to_string(index=False))


# ============================================================================== comparison of the estimators (12-04)
"""Every way of estimating the wrong share of a whole video, on the same footing. Reads stored files only.
  truth frames       wrong truth frames / truth frames
  stratified sample  the whole-video sample of wrong_share.py (layers S4, S23, S1, D, E)
  lower limit        flagged share x wrong share among the labeled flagged frames; frames not flagged left out
  groups, own rates  flagged share x its wrong share + not-flagged share x its wrong share, rates of the video
  groups, pooled     the same with the rates of all videos together
  groups, corrected  groups with own rates + the label-noise correction
  by layers          the five layers of the whole-video sample, each counted on its sample frames and the truth frames in it,
                     + the label-noise correction (the one drawn on the page; videos with a whole-video sample only)
  three groups       check only: the frames not flagged split into "flagged by another model of the chain" and "flagged by none"
Per estimator: the largest change of the result when ONE labeled frame changes sides (leverage), the standard error
with the same assumed rates for all estimators (pooled, (x + 0.5) / (n + 1)), the width of the 95 % interval obtained,
the videos it covers. Checks: A the not-flagged group split in two; B the flagged group weighted by the drawing design;
C whether the videos share one rate (needed for the pooled estimate); D the size of the label-noise correction."""
RES = OUT.parent
CHAIN = ["teacher", "round1_formal", "round2_formal", "round3_formal"]
ARM_C = ["round0_noal", "round1_noal", "round2_noal", "round3_noal"]
UNFLAGGED_SETS = ("truth", "sample_E")
BASE = "not flagged"


def sm(x, n):
    return (x + 0.5) / (n + 1)


def by_layer(txt):
    """'S4 11/19 of 882; ...' -> layer, wrong, judged, frames"""
    rows = []
    for part in txt.split("; "):
        lay, frac, _, N = part.split()
        x, j = frac.split("/")
        rows.append({"layer": lay, "x": int(x), "j": int(j), "N": int(N)})
    return pd.DataFrame(rows)


def chain_flags(v):
    d = RES / "self_training" / f"video{v:02d}"
    F = {"teacher": pd.read_csv(d / "repair_formal" / "frames_all.csv.gz", usecols=["flag"]).flag.to_numpy(bool)}
    for k in CHAIN[1:]:
        f = d / k / "flags.csv.gz"
        if f.exists():
            x = pd.read_csv(f, usecols=["fit_flag", "pca_flag"])
            F[k] = (x.fit_flag | x.pca_flag).to_numpy(bool)
    return F


def designs(E, S):
    """Leverage, standard error and interval width per video and model, for every estimator."""
    R = pd.read_csv(OUT / "per_video_method.csv")
    C = pd.read_csv(OUT / "group_counts_by_video.csv")
    P = pd.read_csv(OUT / "group_rates_pooled.csv").set_index(["model", "group"])
    D = pd.read_csv(OUT / "label_noise_correction.csv").set_index(["model", "group"])
    s = float(pd.read_csv(OUT / "label_noise.csv").s_one_labeling.iloc[0])
    G = E[(E.group != "") & ((E.group != BASE) | E.set.isin(UNFLAGGED_SETS))]
    G = G.assign(d=(G.error > LINE).astype(float) - __import__("scipy.stats").stats.norm.cdf((G.error - LINE) / s))
    sd_delta = G.groupby(["model", "group"]).d.std() / np.sqrt(G.groupby(["model", "group"]).d.size())
    T = E[E.set == "truth"].groupby("model").agg(n=("wrong", "size"), x=("wrong", "sum"))
    WS = {}
    for f in sorted((RES / "wrong_share").glob("video*/wrong_share.csv")):
        A = pd.read_csv(f)
        for a in A[A.part == "whole video"].itertuples():
            WS[(int(a.video), a.model)] = (by_layer(a.by_layer), a.lo_pct, a.hi_pct)
    LP = pd.concat([x[0].assign(model=k[1]) for k, x in WS.items()]).groupby(["model", "layer"])[["x", "j"]].sum()
    rows = []
    for r in R[R.model.isin(CHAIN + ARM_C)].itertuples():
        v, k = r.video, r.model
        sh = S[(S.video == v) & (S.model == k)].set_index("group").share
        if not len(sh):
            continue
        c = C[(C.video == v) & (C.model == k)].set_index("group")
        g = list(sh.index)
        w = sh.to_numpy()
        n = np.array([c.n.get(x, 0) for x in g], float)
        npool = np.array([P.n.get((k, x), 0) for x in g], float)
        p = np.array([sm(P.x.get((k, x), 0), P.n.get((k, x), 0)) for x in g])
        fl = np.array([x != BASE for x in g])
        base = {"video": v, "model": k, "sample_video": (v, k) in WS}
        pt = sm(T.x[k], T.n[k])
        rows.append({**base, "estimator": "truth frames", "labeled_frames_used": r.truth_frames, "leverage_pp": 100 / r.truth_frames,
                     "se_pp": 100 * np.sqrt(pt * (1 - pt) / r.truth_frames), "interval_width_pp": r.truth_hi - r.truth_lo})
        ok = n > 0
        lev = 100 * np.where(ok, w / np.maximum(n, 1), 0)
        var = np.where(ok, w ** 2 * p * (1 - p) / np.maximum(n, 1), 0)
        rows.append({**base, "estimator": "groups, own rates", "labeled_frames_used": n.sum(), "leverage_pp": lev.max(), "se_pp": 100 * np.sqrt(var.sum()),
                     "interval_width_pp": r.groups_local_hi - r.groups_local_lo})
        sd = np.array([sd_delta.get((k, x), 0.0) for x in g])
        rows.append({**base, "estimator": "groups, corrected", "labeled_frames_used": n.sum(), "leverage_pp": lev.max(),
                     "se_pp": 100 * np.sqrt(var.sum() + (w ** 2 * np.nan_to_num(sd) ** 2).sum()), "interval_width_pp": r.groups_corrected_hi - r.groups_corrected_lo})
        rows.append({**base, "estimator": "lower limit (flagged frames only)", "labeled_frames_used": n[fl].sum(), "leverage_pp": lev[fl].max() if fl.any() else np.nan,
                     "se_pp": 100 * np.sqrt(var[fl].sum()), "interval_width_pp": np.nan})
        rows.append({**base, "estimator": "groups, pooled rates", "labeled_frames_used": 0, "leverage_pp": (100 * w / np.maximum(npool, 1)).max(),
                     "se_pp": 100 * np.sqrt((w ** 2 * p * (1 - p) / np.maximum(npool, 1)).sum()), "interval_width_pp": r.groups_pooled_hi - r.groups_pooled_lo})
        if (v, k) in WS:
            L, lo, hi = WS[(v, k)]
            Wh = (L.N / L.N.sum()).to_numpy()
            ph = np.array([sm(LP.x[(k, a)], LP.j[(k, a)]) for a in L.layer])
            ph[L.layer.to_numpy() == "E"] = p[~fl][0] if (~fl).any() else ph[L.layer.to_numpy() == "E"]        # the stable layer: the same assumed rate as the not-flagged group
            rows.append({**base, "estimator": "stratified sample", "labeled_frames_used": int(L.j.sum()), "leverage_pp": float((100 * Wh / L.j).max()),
                         "se_pp": 100 * float(np.sqrt((Wh ** 2 * ph * (1 - ph) / L.j).sum())), "interval_width_pp": hi - lo})
    if (OUT / "by_layers.csv").exists():
        for r in pd.read_csv(OUT / "by_layers.csv").itertuples():
            if r.model not in CHAIN + ARM_C:
                continue
            parts = [q.split() for q in r.counts.split("; ")]                       # 'S4 13/21 x 1.17%'
            lay = [q[0] for q in parts]
            n = np.array([int(q[1].split("/")[1]) for q in parts], float)
            Wh = np.array([float(q[3][:-1]) / 100 for q in parts])
            ph = np.array([sm(P.x.get((r.model, BASE), 0), P.n.get((r.model, BASE), 0)) if a == "E" else sm(LP.x[(r.model, a)], LP.j[(r.model, a)]) for a in lay])
            rows.append({"video": r.video, "model": r.model, "sample_video": True, "estimator": "by layers (sample + truth frames), corrected", "labeled_frames_used": n.sum(),
                         "leverage_pp": float((100 * Wh / n).max()), "se_pp": 100 * float(np.sqrt((Wh ** 2 * ph * (1 - ph) / n).sum())),
                         "interval_width_pp": r.layers_corrected_hi - r.layers_corrected_lo})
    X = pd.DataFrame(rows)
    X.round(4).to_csv(OUT / "algorithm_comparison_by_video.csv", index=False)
    return X


def three_groups(E, S):
    """Check A: frames not flagged by the model split into 'flagged by another model of the chain' and 'flagged by none'."""
    R = pd.read_csv(OUT / "per_video_method.csv").set_index(["video", "model"])
    per = []
    for v in sorted(E.video.unique()):
        F = chain_flags(v)
        anyf = np.any(list(F.values()), axis=0)
        for k, fk in F.items():
            x = E[(E.video == v) & (E.model == k) & (E.group != "")]
            fr = x.frame.to_numpy(int)
            assert ((x.group != BASE).to_numpy() == fk[fr]).all(), (v, k)
            grp = np.where(fk[fr], "flagged", np.where(anyf[fr], "flagged by another model only", "flagged by none"))
            use = (grp != "flagged by none") | x.set.isin(UNFLAGGED_SETS).to_numpy()
            for name, m in (("flagged", fk), ("flagged by another model only", anyf & ~fk), ("flagged by none", ~anyf)):
                i = (grp == name) & use
                per.append({"video": v, "model": k, "group": name, "share": m.mean(), "n": int(i.sum()), "x": int(x.wrong.to_numpy()[i].sum())})
    T = pd.DataFrame(per)
    pool = T.groupby(["model", "group"])[["n", "x"]].sum()
    T["rate"] = np.where(T.n > 0, T.x / T.n.clip(lower=1), [pool.x[(a, b)] / max(pool.n[(a, b)], 1) for a, b in zip(T.model, T.group)])
    T.round(6).to_csv(OUT / "three_groups_counts.csv", index=False)
    out = T.assign(part=T.share * T.rate).groupby(["video", "model"]).part.sum().mul(100).rename("three_groups_pct").reset_index()
    out["two_groups_pct"] = [R.groups_local_pct[(a, b)] for a, b in zip(out.video, out.model)]
    out["difference_pp"] = out.three_groups_pct - out.two_groups_pct
    out.round(4).to_csv(OUT / "three_groups_by_video.csv", index=False)
    pool["rate_pct"] = 100 * pool.x / pool.n
    pool["median_share_pct"] = 100 * T.groupby(["model", "group"]).share.median()
    return out, pool.reset_index()


def flagged_by_design(E, S):
    """Check B (videos with a whole-video sample): wrong share among the frames flagged by a model, (a) all labeled flagged
    frames, each counted once (as in the estimate), (b) the sample frames only, each layer weighted by its flagged frames."""
    rows = []
    for f in sorted((RES / "wrong_share").glob("video*/wrong_share.csv")):
        v = int(f.parent.name[5:])
        D = pd.read_csv(f.parent / "cells.csv.gz")
        lay = D.layer.to_numpy()
        for k in CHAIN + ARM_C:
            if f"flag_{k}" not in D:
                continue
            fk = D[f"flag_{k}"].to_numpy(bool)
            x = E[(E.video == v) & (E.model == k)]
            a = x[x.group == "flagged"]
            sp = x[x.set.isin(("sample", "sample_E")) & fk[x.frame.to_numpy(int)]]
            num = den = cov = 0.0
            for h in np.unique(lay[fk]):
                N = int(((lay == h) & fk).sum())
                i = lay[sp.frame.to_numpy(int)] == h
                if i.sum():
                    num, den, cov = num + N * sp.wrong.to_numpy()[i].mean(), den + N, cov + N
            share = fk.mean()
            rows.append({"video": v, "model": k, "flagged_share_pct": 100 * share, "all_labeled_flagged_frames": len(a), "rate_all_labeled_pct": 100 * a.wrong.mean(),
                         "sample_flagged_frames": len(sp), "rate_weighted_by_design_pct": 100 * num / den if den else np.nan, "flagged_frames_covered_pct": 100 * cov / max(fk.sum(), 1),
                         "whole_video_all_labeled_pp": 100 * share * a.wrong.mean(), "whole_video_by_design_pp": 100 * share * num / den if den else np.nan})
    B = pd.DataFrame(rows)
    B["difference_pp"] = B.whole_video_all_labeled_pp - B.whole_video_by_design_pp
    B.round(4).to_csv(OUT / "flagged_group_weighting_check.csv", index=False)
    return B


def same_rate(E):
    """Check C: do the videos share one wrong share among the flagged frames? Chi-square of wrong / right by video."""
    from scipy.stats import chi2_contingency
    rows = []
    for k in CHAIN + ARM_C:
        t = E[(E.model == k) & (E.group == "flagged")].groupby("video").wrong.agg(["sum", "size"])
        t = t[t["size"] >= 10]
        if len(t) < 2:
            continue
        chi, pv, dof, _ = chi2_contingency(np.c_[t["sum"], t["size"] - t["sum"]])
        r = 100 * t["sum"] / t["size"]
        rows.append({"model": k, "videos_with_10_or_more_flagged_labels": len(t), "lowest_video_rate_pct": r.min(), "median_video_rate_pct": r.median(),
                     "highest_video_rate_pct": r.max(), "chi_square": chi, "degrees_of_freedom": dof, "p_value": pv})
    H = pd.DataFrame(rows)
    H.to_csv(OUT / "same_rate_across_videos_check.csv", index=False, float_format="%.4g")
    return H


def compare():
    E = pd.read_csv(OUT / "per_frame.csv.gz", keep_default_na=False, na_values=[])
    E["wrong"] = E.error.astype(float) > LINE
    S = pd.read_csv(OUT / "group_shares.csv")
    R = pd.read_csv(OUT / "per_video_method.csv")
    X = designs(E, S)
    T3, pool3 = three_groups(E, S)
    B = flagged_by_design(E, S)
    H = same_rate(E)
    note = {"truth frames": "the last 20 % of the video stands for the whole video; the flags are not used",
            "stratified sample": "none beyond the random draw inside each layer; 12 frames stand for the stable layer (about 93 % of a video)",
            "lower limit (flagged frames only)": "not an estimate of the whole video: the frames not flagged are left out",
            "groups, own rates": "inside each group the labeled frames stand for the group (the not-flagged group: truth frames of the last 20 % and 12 stable frames)",
            "groups, pooled rates": "every video has the same wrong share inside a group (check C: rejected for the flagged group)",
            "groups, corrected": "as groups, own rates; and label noise is the same everywhere (s from the frames labeled twice)",
            "by layers (sample + truth frames), corrected": "inside a layer the truth frames (last 20 % of the video) have the wrong share of the whole layer; label noise is the same everywhere"}
    rows = []
    for name, g in X.groupby("estimator"):
        a, b = g[g.sample_video], g
        rows.append({"estimator": name, "videos_covered": b.video.nunique(), "video_x_model_cases": len(b),
                     "labeled_frames_used_per_video_median": b.labeled_frames_used.median(),
                     "one_frame_changes_result_by_pp_median": b.leverage_pp.median(), "one_frame_changes_result_by_pp_max": b.leverage_pp.max(),
                     "standard_error_pp_median": b.se_pp.median(), "interval_width_pp_median": b.interval_width_pp.median(),
                     "sample_videos_one_frame_pp_median": a.leverage_pp.median(), "sample_videos_standard_error_pp_median": a.se_pp.median(),
                     "sample_videos_interval_width_pp_median": a.interval_width_pp.median(), "rests_on": note[name]})
    A = pd.DataFrame(rows).sort_values("sample_videos_standard_error_pp_median")
    A.to_csv(OUT / "algorithm_comparison.csv", index=False, float_format="%.4g")
    Rm = R[R.model.isin(CHAIN + ARM_C) & R.groups_corrected_pct.notna()]
    chk = {"three groups minus two groups, pp: median": T3.difference_pp.median(), "three groups minus two groups, pp: largest absolute": T3.difference_pp.abs().max(),
           "flagged group, all labeled minus weighted by design, whole-video pp: median": B.difference_pp.median(),
           "flagged group, all labeled minus weighted by design, whole-video pp: largest absolute": B.difference_pp.abs().max(),
           "own rates minus pooled rates, pp: median absolute": (Rm.groups_local_pct - Rm.groups_pooled_pct).abs().median(),
           "own rates minus pooled rates, pp: largest absolute": (Rm.groups_local_pct - Rm.groups_pooled_pct).abs().max(),
           "groups (own rates, corrected) minus by layers (corrected), pp: median": float("nan"),
           "groups (own rates, corrected) minus by layers (corrected), pp: largest absolute": float("nan"),
           "label-noise correction, pp: median absolute": Rm.label_noise_correction_pp.abs().median(),
           "label-noise correction, pp: largest absolute": Rm.label_noise_correction_pp.abs().max(),
           "line moved by -s minus line moved by +s, pp: median": (Rm.groups_local_line_minus_s_pct - Rm.groups_local_line_plus_s_pct).median(),
           "line moved by -s minus line moved by +s, pp: largest": (Rm.groups_local_line_minus_s_pct - Rm.groups_local_line_plus_s_pct).max()}
    if (OUT / "by_layers.csv").exists():
        m = pd.read_csv(OUT / "by_layers.csv").merge(R[["video", "model", "groups_corrected_pct"]], on=["video", "model"])
        m = m[m.model.isin(CHAIN + ARM_C + ["original_model"])]
        d = m.groups_corrected_pct - m.layers_corrected_pct
        chk["groups (own rates, corrected) minus by layers (corrected), pp: median"] = d.median()
        chk["groups (own rates, corrected) minus by layers (corrected), pp: largest absolute"] = d.abs().max()
        m.assign(groups_minus_layers_pp=d)[["video", "model", "groups_corrected_pct", "layers_corrected_pct", "groups_minus_layers_pp"]].round(3).to_csv(OUT / "groups_against_layers.csv", index=False)
    pd.DataFrame({"check": list(chk), "value": list(chk.values())}).to_csv(OUT / "algorithm_checks.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 260, "display.max_columns", 30, "display.max_colwidth", 60)
    print(A.drop(columns="rests_on").round(3).to_string(index=False))
    print(pd.Series(chk).round(4).to_string())
    print(pool3.round(3).to_string(index=False))
    print(T3.groupby("model")[["two_groups_pct", "three_groups_pct", "difference_pp"]].median().round(3).to_string())
    print(B.round(3).to_string(index=False))
    print(H.round(4).to_string(index=False))


if __name__ == "__main__":
    import sys
    compare() if "--compare" in sys.argv else main()
