"""How many wrong frames are left in a video, by every method tried, from every hand label there is (2026-12-04).

A wrong frame is unchanged: RMS error over the labeled points of the frame / eye width > 0.14 (LINE).

Hand-labeled frames used, per video (every frame once):
  truth      70 truth frames (20 + 50, evenly spaced in the last 20 % of the video, chosen without a model)
  sample     the whole-video sample of wrong_share.py (videos scored there)
  final      the 34 check frames of the final loop;  turn2, turn3  the check frames of turns 2 and 3
  blind, supplement   the blind set of experiments 1 to 3 (videos 1, 6, 8, 15)

Four estimates of the wrong share of the whole video, per video and model:
  1 truth        wrong truth frames / truth frames (Wilson interval). Model-free frames, last 20 % of the video only.
  2 sample       the stratified estimate of wrong_share.py, read from wrong_share.csv, not recomputed.
  3 by groups    sum over groups g of  share of the video in g  x  wrong share among the labeled frames of g.
                 Groups of a model: flagged (fitting + PCA) and not flagged. Groups of "model + repair": still flagged
                 (not repaired), repaired, other flagged (passes the check, or closed), not flagged.
                 The not-flagged group is counted on the truth frames and on the stable layer (E) of the whole-video
                 sample, together (the other sets were drawn by the flags of some models); every other group is
                 counted on all labeled frames of the group.
                 local = rates of this video;  pooled = rates of all videos together, group shares of this video.
  4 lower limit  estimate 3 without the not-flagged group.
  5 by groups, corrected for label noise (the estimate drawn in the page figure). A hand label has an error of its
                 own, so a frame near the line can be counted on the wrong side. s = SD of the frame error from one
                 labeling, from the frames labeled twice (turn-2 check frames before and after the labeler's review).
                 Per model and group, all videos together:  hard = share of frames with error > 0.14,
                 soft = mean of P(error + noise > 0.14) = Phi((error - 0.14) / s). Adding one more dose of label noise
                 moves the count from hard to soft, so removing one dose moves it the other way by the same amount:
                 corrected = hard - (soft - hard) = 2 hard - soft (SIMEX, Cook & Stefanski 1994, linear step).
                 delta = hard - soft is taken from all videos together (one video has too few frames near the line) and
                 added to the group rate of the video, cut to 0 ... 1; then the groups are weighted as in estimate 3.
                 The sampling interval is moved by the same amount. Next to it: estimate 3 with the line at 0.14 - s and
                 0.14 + s (the range from label noise alone).
  6 by layers (videos with a whole-video sample only; by_layers.csv). The groups are the five layers the sample was drawn
                 in (flagged at all four stages, at two or three, at one, never flagged with two models apart, never
                 flagged and stable); every frame of the video is in exactly one, and inside a layer the sample frames
                 were drawn at random. The wrong share of a layer is counted on its sample frames and on the truth frames
                 that fall in it; layer weights as in wrong_share.py (frames x judged share). Same label-noise correction:
                 every counted frame carries the delta of estimate 5 for its model and its own group (flagged by the
                 model or not; all videos together), and the correction of a layer is the mean over its counted frames.
                 Without the truth frames and without the correction this is estimate 2, and the script checks that it
                 returns the stored numbers.
                 Why next to estimate 5: in estimate 5 the labeled flagged frames are each counted once, but they were
                 drawn with unequal chances (frames flagged at more stages were drawn more often), so the wrong share of
                 the flagged group is too high for a model that flags many frames that are in fact right.
Thresholds 0.10 and 0.20 next to 0.14, and the frames within 0.13 to 0.15 of the line, are reported as checks.

Reads stored predictions and labels only; writes only under results/remaining_wrong/. Does not start DeepLabCut.
    python remaining_wrong_frames.py            all 19 videos
    python remaining_wrong_frames.py --videos 9 10
    python remaining_wrong_frames.py --stored   the estimates again from the stored per_frame.csv.gz and group_shares.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blind_test_set as B  # noqa: E402
import blind_turn2_score as T2  # noqa: E402
import final_check_set as FC  # noqa: E402
import wrong_share as W  # noqa: E402
from second_peak_repair import BPS, RES, load  # noqa: E402
from self_training import LINE, start_h5, teacher_h5  # noqa: E402

OUT = RES / "remaining_wrong"
THR = (0.10, LINE, 0.20)
SEED = 20261204
BASE = "not flagged"
UNFLAGGED_SETS = ("truth", "sample_E")     # frames drawn without looking at this model: truth frames, and the stable layer of the whole-video sample
NOISE_MODELS = ("teacher", "round1_formal", "round2_formal", "round3_formal")   # the models scored on both labelings of the twice-labeled frames
BIASED = ("every30", "every100")           # experiment 1 trained on neighbours of the check frames: kept out of the ranking


def wilson(x, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = x / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


# ------------------------------------------------------------------------------------------------------------- labels
def labels_of(v):
    """All hand-labeled frames of a video, one row per frame, column `set` = where the frame comes from."""
    parts = []
    truth = load(v)[4]
    t = truth[[c for c in truth.columns if c.startswith("human_")]].copy()
    parts.append(("truth", t))

    def add(name, fn):
        try:
            L = fn()
            L = L[0] if isinstance(L, tuple) else L
            parts.append((name, L[[c for c in L.columns if c.startswith("human_")]].copy()))
        except (SystemExit, FileNotFoundError, KeyError, IndexError):
            pass

    if (W.vdir(v) / "wrong_share.csv").exists():                       # the whole-video sample; its stable layer E apart (sample_E)
        Ls, key = W.read_labels(v)
        stable = set(key[key.layer == "E"].frame.astype(int))
        add("sample", lambda: Ls[~Ls.index.isin(stable)])
        add("sample_E", lambda: Ls[Ls.index.isin(stable)])
    add("final", lambda: FC.read_labels(v, "final"))
    add("turn2", lambda: T2.read_labels(v, "blind", 2))
    add("turn3", lambda: T2.read_labels(v, "blind", 3))
    for sup, name in ((False, "blind"), (True, "supplement")):
        B.SUP = sup
        add(name, lambda: B.read_labels(v))
    B.SUP = False
    rows, seen = [], set()
    for name, L in parts:
        L = L[~L.index.isin(seen)].copy()
        L["set"] = name
        seen |= set(L.index)
        rows.append(L)
    L = pd.concat(rows)
    L.index = L.index.astype(int)
    L["labeled_points"] = sum(np.isfinite(L[f"human_{b}_x"]).astype(int) for b in BPS)
    L = L[L.labeled_points > 0]
    L["blind_name"], L["stratum"], L["weight"] = "", L["set"], np.nan
    return L


# ------------------------------------------------------------------------------------------------------------- models
def groups_plain(flag):
    return np.where(flag, "flagged", BASE)


def groups_repair(F):
    st, fl = F.status.to_numpy(), F.flag.to_numpy(bool)
    return np.where(st == "flagged_not_repaired", "still flagged", np.where(st == "repaired", "repaired", np.where(fl, "other flagged", BASE)))


def models_of(v):
    """{name: (coordinates file, per-frame group or None)}"""
    m = {}
    vd = f"video{v:02d}"

    def flags(p):
        if not Path(p).exists():
            return None
        F = pd.read_csv(p)
        return groups_plain((F.fit_flag | F.pca_flag).to_numpy(bool))

    def repair(name, d):
        if (d / "coords_after.csv.gz").exists() and (d / "frames_all.csv.gz").exists():
            m[name + " + repair"] = (d / "coords_after.csv.gz", groups_repair(pd.read_csv(d / "frames_all.csv.gz", usecols=["status", "flag"])))

    fa = W.ST_A / vd / "repair_formal" / "frames_all.csv.gz"
    m["teacher"] = (Path(teacher_h5(v)), groups_plain(pd.read_csv(fa, usecols=["flag"]).flag.to_numpy(bool)) if fa.exists() else None)
    repair("teacher", W.ST_A / vd / "repair_formal")
    for st, loc in ((W.ST_A, W.LOC_A), (W.ST_C, W.LOC_C)):
        for d in sorted((st / vd).glob("round*")) + sorted((st / vd).glob("original_model")):
            h = sorted((loc / vd / d.name / "predictions").glob("*.h5"))
            if d.name == "round0_noal":
                try:
                    h = [Path(start_h5(v, "noal"))]
                except (AssertionError, IndexError):
                    h = []
            if not h:
                continue
            m[d.name] = (h[-1], flags(d / "flags.csv.gz"))
            repair(d.name, d / "repair")
    return m


def truth_only_models(v, have):
    """Models whose whole-video prediction is no longer on disk: the stored truth-frame errors (estimate 1 only)."""
    out = {}
    for st in (W.ST_A, W.ST_C):
        for f in sorted((st / f"video{v:02d}").glob("*/truth_errors.csv")):
            if f.parent.name not in have:
                out[f.parent.name] = pd.read_csv(f)
    return out


# ---------------------------------------------------------------------------------------------------------- one video
def video(v):
    L = labels_of(v)
    M = models_of(v)
    E, Wm = B.errors(v, L, {k: x[0] for k, x in M.items()})
    E = E[np.isfinite(E.error)].copy()
    E["video"], E["set"] = v, E.stratum
    E["group"] = ""
    shares = []
    for k, (_, g) in M.items():
        if g is None:
            continue
        i = E.model == k
        E.loc[i, "group"] = g[E.loc[i, "frame"].to_numpy(int)]
        for name in np.unique(g):
            shares.append({"video": v, "model": k, "group": name, "share": float((g == name).mean()), "frames": int((g == name).sum())})
    extra = []
    for k, T in truth_only_models(v, set(M)).items():
        extra.append(pd.DataFrame({"video": v, "model": k, "frame": T.frame, "set": "truth", "group": "", "error": T.error}))
    E = pd.concat([E[["video", "model", "frame", "set", "group", "error"]]] + extra, ignore_index=True)
    print(f"video {v}: {len(L)} labeled frames ({', '.join(f'{a} {b}' for a, b in L['set'].value_counts().items())}); {E.model.nunique()} models", flush=True)
    return E, pd.DataFrame(shares)


# ----------------------------------------------------------------------------------------------------------- estimates
def counted(E):
    """The labeled frames counted for a group. The not-flagged group: the truth frames and the stable sample frames only."""
    G = E[E.group != ""]
    return G[(G.group != BASE) | G.set.isin(UNFLAGGED_SETS)]


def label_noise():
    """s = SD of the frame error (in eye widths) from one labeling: the turn-2 check frames were labeled, then reviewed by the
    same labeler; d = change of the frame error of a model between the two labelings; s = SD(d) / sqrt(2)."""
    d = []
    for f in sorted((RES / "blind_test").glob("video*/turn2/per_frame_before_review.csv")):
        m = pd.read_csv(f).merge(pd.read_csv(f.with_name("per_frame.csv")), on=["model", "frame"], suffixes=("_a", "_b"))
        m["video"] = int(f.parts[-3][5:])
        d.append(m[m.model.isin(NOISE_MODELS)])
    M = pd.concat(d)
    x = M.error_b - M.error_a
    return float(x.std() / np.sqrt(2)), {"frames_labeled_twice": int(M[["video", "frame"]].drop_duplicates().shape[0]), "pairs": len(M),
                                         "mean_change": float(x.mean()), "sd_change": float(x.std()), "s_one_labeling": float(x.std() / np.sqrt(2)),
                                         "crossed_the_line": int(((M.error_a > LINE) != (M.error_b > LINE)).sum())}


def corrections(E, s):
    """Per model and group, all videos together: hard count, count by probability, and delta = hard - soft (added to a rate)."""
    G = counted(E)
    G = G.assign(hard=(G.error > LINE).astype(float), soft=norm.cdf((G.error - LINE) / s), near=(G.error - LINE).abs() <= s)
    D = G.groupby(["model", "group"]).agg(frames=("hard", "size"), videos=("video", "nunique"), within_s_of_line=("near", "sum"),
                                          hard=("hard", "mean"), soft=("soft", "mean"))
    D["delta"] = D.hard - D.soft
    D["corrected"] = (D.hard + D.delta).clip(0, 1)
    return D


def counts(E, thr):
    """Per video, model, group: labeled frames counted for the group and wrong ones."""
    G = counted(E)
    return G.assign(wrong=G.error > thr).groupby(["video", "model", "group"]).agg(n=("wrong", "size"), x=("wrong", "sum")).reset_index()


def estimates(E, S, s):
    rng = np.random.default_rng(SEED)
    rows = []
    C = {t: counts(E, t) for t in THR}
    Cs = {tag: counts(E, t) for tag, t in (("line_minus_s", LINE - s), ("line_plus_s", LINE + s))}
    D = corrections(E, s)
    P = {t: c.groupby(["model", "group"])[["n", "x"]].sum() for t, c in C.items()}
    Ws = {}
    for f in sorted(W.OUT.glob("video*/wrong_share.csv")):
        A = pd.read_csv(f)
        A = A[A.part == "whole video"]
        Ws.update({(int(a.video), a.model): a for a in A.itertuples()})
    for (v, k), Ek in E.groupby(["video", "model"], sort=False):
        T = Ek[Ek.set == "truth"]
        r = {"video": v, "model": k, "labeled_frames": len(Ek), "truth_frames": len(T)}
        for t in THR:
            tag = "" if t == LINE else f"_thr{int(round(100 * t))}"
            x = int((T.error > t).sum())
            r[f"truth_wrong{tag}"], r[f"truth_pct{tag}"] = x, round(100 * x / len(T), 3) if len(T) else np.nan
        lo, hi = wilson(r["truth_wrong"], len(T))
        r["truth_lo"], r["truth_hi"] = round(100 * lo, 3), round(100 * hi, 3)
        r["truth_near_line"] = int(((T.error > 0.13) & (T.error <= 0.15)).sum())
        r["truth_pct_if_near_right"] = round(100 * int((T.error > 0.15).sum()) / len(T), 3) if len(T) else np.nan
        r["truth_pct_if_near_wrong"] = round(100 * int((T.error > 0.13).sum()) / len(T), 3) if len(T) else np.nan
        a = Ws.get((v, k))
        if a is not None:
            r["sample_pct"], r["sample_lo"], r["sample_hi"] = a.wrong_share_pct, a.lo_pct, a.hi_pct
        Sk = S[(S.video == v) & (S.model == k)]
        if len(Sk):
            sh = Sk.set_index("group").share
            r["flagged_pct"] = round(100 * float(sh.drop(BASE, errors="ignore").sum()), 3)
            for t in THR:
                tag = "" if t == LINE else f"_thr{int(round(100 * t))}"
                c = C[t][(C[t].video == v) & (C[t].model == k)].set_index("group")
                nl = np.array([c.n.get(g, 0) for g in sh.index], float)
                xl = np.array([c.x.get(g, 0) for g in sh.index], float)
                npo = np.array([P[t].n.get((k, g), 0) for g in sh.index], float)
                xpo = np.array([P[t].x.get((k, g), 0) for g in sh.index], float)
                w = sh.to_numpy()
                nb = np.array([g != BASE for g in sh.index])
                pl = np.divide(xl, nl, out=np.divide(xpo, npo, out=np.zeros_like(xpo), where=npo > 0), where=nl > 0)   # no local frame: the pooled rate
                pp = np.divide(xpo, npo, out=np.zeros_like(xpo), where=npo > 0)
                r[f"groups_local_pct{tag}"] = round(100 * float((w * pl).sum()), 3)
                r[f"groups_pooled_pct{tag}"] = round(100 * float((w * pp).sum()), 3)
                r[f"lower_local_pct{tag}"] = round(100 * float((w * pl)[nb].sum()), 3)
                r[f"lower_pooled_pct{tag}"] = round(100 * float((w * pp)[nb].sum()), 3)
                if t == LINE:
                    lo, hi, *_ = W.interval(w, xl, nl, rng)
                    r["groups_local_lo"], r["groups_local_hi"] = round(100 * lo, 3), round(100 * hi, 3)
                    lo, hi, *_ = W.interval(w, xpo, npo, rng)
                    r["groups_pooled_lo"], r["groups_pooled_hi"] = round(100 * lo, 3), round(100 * hi, 3)
                    r["local_counts"] = "; ".join(f"{g} {int(a)}/{int(b)} x {100 * q:.2f}%" for g, a, b, q in zip(sh.index, xl, nl, w))
                    dl = np.array([D.delta.get((k, g), 0.0) for g in sh.index], float)
                    shift = float((w * np.clip(pl + dl, 0, 1)).sum() - (w * pl).sum())
                    r["groups_corrected_pct"] = round(100 * (float((w * pl).sum()) + shift), 3)
                    r["label_noise_correction_pp"] = round(100 * shift, 4)
                    r["groups_corrected_lo"] = round(max(0.0, r["groups_local_lo"] + 100 * shift), 3)
                    r["groups_corrected_hi"] = round(min(100.0, r["groups_local_hi"] + 100 * shift), 3)
                    r["correction_by_group"] = "; ".join(f"{g} {100 * a:+.3f} pp of the group" for g, a in zip(sh.index, dl))
                    for tag, Ct in Cs.items():
                        ct = Ct[(Ct.video == v) & (Ct.model == k)].set_index("group")
                        xs = np.array([ct.x.get(g, 0) for g in sh.index], float)
                        ps = np.divide(xs, nl, out=pl.copy(), where=nl > 0)
                        r[f"groups_local_{tag}_pct"] = round(100 * float((w * ps).sum()), 3)
        rows.append(r)
    return pd.DataFrame(rows), C[LINE], P[LINE].reset_index(), D.reset_index()


def by_layers(E, s, Dg):
    """Estimate 6, for the videos with a scored whole-video sample. One row per video and model. Dg = corrections(E, s)."""
    rng = np.random.default_rng(SEED + 6)
    lays = list(W.LAYERS)
    per, meta = [], {}
    for f in sorted(W.OUT.glob("video*/wrong_share.csv")):
        v = int(f.parent.name[5:])
        if v not in set(E.video):
            continue
        lay = pd.read_csv(f.parent / "cells.csv.gz", usecols=["layer"]).layer.to_numpy()
        key = pd.read_csv(f.parent / "sample_key.csv", usecols=["frame", "layer"])
        st = pd.read_csv(f)
        meta[v] = (pd.Series(lay).value_counts().reindex(lays).fillna(0).to_numpy(float), key.groupby("layer").size().reindex(lays).fillna(0).to_numpy(float),
                   st[st.part == "whole video"].set_index("model").wrong_share_pct)
        x = E[(E.video == v) & E.set.isin(("sample", "sample_E", "truth"))]
        per.append(x.assign(layer=lay[x.frame.to_numpy(int)], in_sample=x.set != "truth"))
    if not per:
        return pd.DataFrame(), pd.DataFrame()
    X = pd.concat(per)
    X = X.assign(hard=(X.error > LINE).astype(float), soft=norm.cdf((X.error - LINE) / s), minus=(X.error > LINE - s).astype(float), plus=(X.error > LINE + s).astype(float))
    X["delta"] = [Dg.delta.get((k, g), 0.0) for k, g in zip(X.model, X.group)]        # the frame's own group under its model; no flags: 0
    D = X.groupby(["model", "layer"]).agg(frames=("hard", "size"), videos=("video", "nunique"), hard=("hard", "mean"), soft=("soft", "mean"), delta=("delta", "mean"))
    rows = []
    for (v, k), g in X.groupby(["video", "model"], sort=False):
        N, ns, stored = meta[v]
        gs = g[g.in_sample]
        j = gs.groupby("layer").size().reindex(lays).fillna(0).to_numpy(float)
        if j.sum() == 0:
            continue                                                    # a model without errors on the sample frames (no whole-video prediction)
        Wt = N * np.divide(j, ns, out=np.ones_like(j), where=ns > 0)     # as in wrong_share.core: frames x judged share of the layer
        Wh = Wt / Wt.sum()

        def est(sub, col):
            a = sub.groupby("layer")[col].agg(["sum", "size"]).reindex(lays).fillna(0)
            n, x = a["size"].to_numpy(float), a["sum"].to_numpy(float)
            has = n > 0
            return float(np.sum(Wh[has] * x[has] / n[has]) / Wh[has].sum()), x, n, has

        e0, *_ = est(gs, "hard")
        if k in stored.index:
            assert abs(100 * e0 - stored[k]) < 2e-3, (v, k, 100 * e0, stored[k])      # sample frames only = the stored estimate 2
        e1, x, n, has = est(g, "hard")
        dl = g.groupby("layer").delta.mean().reindex(lays).fillna(0).to_numpy(float)
        pc = np.clip(np.divide(x, n, out=np.zeros_like(x), where=has) + dl, 0, 1)
        e2 = float(np.sum(Wh[has] * pc[has]) / Wh[has].sum())
        lo, hi, *_ = W.interval(Wh, x, n, rng)
        r = {"video": v, "model": k, "sample_frames": int(j.sum()), "truth_frames_added": int(n.sum() - j.sum()), "layers_sample_only_pct": round(100 * e0, 3),
             "layers_pct": round(100 * e1, 3), "layers_corrected_pct": round(100 * e2, 3), "label_noise_correction_pp": round(100 * (e2 - e1), 4),
             "layers_corrected_lo": round(max(0.0, 100 * (lo + e2 - e1)), 3), "layers_corrected_hi": round(min(100.0, 100 * (hi + e2 - e1)), 3),
             "layers_line_minus_s_pct": round(100 * est(g, "minus")[0], 3), "layers_line_plus_s_pct": round(100 * est(g, "plus")[0], 3),
             "one_frame_changes_result_by_pp": round(float(np.max(100 * Wh[has] / n[has])), 3),
             "counts": "; ".join(f"{h} {int(a)}/{int(b)} x {100 * w:.2f}%" for h, a, b, w in zip(lays, x, n, Wh))}
        rows.append(r)
    return pd.DataFrame(rows), D.reset_index()


def best(R, col):
    rows = []
    ok = R[~R.model.str.contains("|".join(BIASED)) & R[col].notna()]
    for v, g in ok.groupby("video"):
        lo = g[col].min()
        w = g[g[col] <= lo + 1e-9]
        rows.append({"video": v, "estimate": col, "lowest_pct": lo, "models_at_lowest": "; ".join(w.model), "models_compared": len(g),
                     "teacher_pct": g.loc[g.model == "teacher", col].squeeze() if (g.model == "teacher").any() else np.nan})
    return pd.DataFrame(rows)


def across(R, cols):
    rows = []
    for k, g in R.groupby("model"):
        r = {"model": k, "videos": g.video.nunique(), "which_videos": " ".join(str(v) for v in sorted(g.video.unique()))}
        for c in cols:
            x = g[c].dropna()
            r[f"{c}_videos"], r[f"{c}_median"], r[f"{c}_min"], r[f"{c}_max"], r[f"{c}_mean"] = len(x), x.median(), x.min(), x.max(), x.mean()
        rows.append(r)
    return pd.DataFrame(rows).round(3)


def paired(R, cols, ref="teacher"):
    rows = []
    Rf = R[R.model == ref].set_index("video")
    for k, g in R[R.model != ref].groupby("model"):
        g = g.set_index("video")
        for c in cols:
            d = (g[c] - Rf[c].reindex(g.index)).dropna()
            if len(d):
                rows.append({"model": k, "against": ref, "estimate": c, "videos": len(d), "median_model": g[c].reindex(d.index).median(),
                             "median_ref": Rf[c].reindex(d.index).median(), "median_difference": d.median(), "lower_on": int((d < -1e-9).sum()),
                             "higher_on": int((d > 1e-9).sum()), "same_on": int((d.abs() <= 1e-9).sum())})
    return pd.DataFrame(rows).round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=int, nargs="*", default=list(range(19)))
    ap.add_argument("--stored", action="store_true", help="estimates from the stored per-frame errors; no prediction file is read")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.stored:
        E, S = pd.read_csv(OUT / "per_frame.csv.gz", keep_default_na=False, na_values=[]), pd.read_csv(OUT / "group_shares.csv")
        E["error"] = E.error.astype(float)
    else:
        Es, Ss = zip(*[video(v) for v in a.videos])
        E, S = pd.concat(Es, ignore_index=True), pd.concat(Ss, ignore_index=True)
        E.round(5).to_csv(OUT / "per_frame.csv.gz", index=False)
        S.round(6).to_csv(OUT / "group_shares.csv", index=False)
    s, N = label_noise()
    print(f"label noise: s = {s:.4f} eye widths from {N['frames_labeled_twice']} frames labeled twice ({N['pairs']} frame x model pairs)")
    assert corrections(E, 1e-9).delta.abs().max() < 1e-12          # no label noise: nothing is corrected
    R, C, P, D = estimates(E, S, s)
    ok = R.groups_corrected_pct.notna()
    assert ((R.groups_corrected_pct - R.groups_local_pct - R.label_noise_correction_pp)[ok].abs() < 2e-3).all()
    pd.DataFrame([N]).round(5).to_csv(OUT / "label_noise.csv", index=False)
    D.round(6).to_csv(OUT / "label_noise_correction.csv", index=False)
    BL, DL = by_layers(E, s, corrections(E, s))
    if len(BL):
        BL.to_csv(OUT / "by_layers.csv", index=False)
        DL.round(6).to_csv(OUT / "label_noise_correction_by_layer.csv", index=False)
    # checks against the stored numbers
    for (v, k), g in R.groupby(["video", "model"]):
        for st in (W.ST_A, W.ST_C):
            f = st / f"video{v:02d}" / k / "eval.csv"
            if f.exists():
                assert int(pd.read_csv(f).wrong_frames.iloc[0]) == int(g.truth_wrong.iloc[0]), (v, k)
    R.to_csv(OUT / "per_video_method.csv", index=False)
    C.to_csv(OUT / "group_counts_by_video.csv", index=False)
    P["wrong_pct"] = (100 * P.x / P.n).round(2)
    P.to_csv(OUT / "group_rates_pooled.csv", index=False)
    cols = ["truth_pct", "sample_pct", "groups_local_pct", "groups_pooled_pct", "lower_pooled_pct", "groups_corrected_pct", "flagged_pct"]
    pd.concat([best(R, c) for c in cols[:6]]).to_csv(OUT / "best_per_video.csv", index=False)
    across(R, cols).to_csv(OUT / "across_videos.csv", index=False)
    paired(R, cols).to_csv(OUT / "paired_against_teacher.csv", index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
