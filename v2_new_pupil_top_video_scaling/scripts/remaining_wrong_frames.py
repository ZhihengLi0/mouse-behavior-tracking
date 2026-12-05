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
Thresholds 0.10 and 0.20 next to 0.14, and the frames within 0.13 to 0.15 of the line, are reported as checks.

Reads stored predictions and labels only; writes only under results/remaining_wrong/. Does not start DeepLabCut.
    python remaining_wrong_frames.py            all 19 videos
    python remaining_wrong_frames.py --videos 9 10
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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
def counts(E, thr):
    """Per video, model, group: labeled frames counted for the group and wrong ones. The not-flagged group: truth frames only."""
    G = E[E.group != ""]
    G = G[(G.group != BASE) | G.set.isin(UNFLAGGED_SETS)]
    return G.assign(wrong=G.error > thr).groupby(["video", "model", "group"]).agg(n=("wrong", "size"), x=("wrong", "sum")).reset_index()


def estimates(E, S):
    rng = np.random.default_rng(SEED)
    rows = []
    C = {t: counts(E, t) for t in THR}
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
                    r["local_counts"] = "; ".join(f"{g} {int(a)}/{int(b)} x {100 * s:.2f}%" for g, a, b, s in zip(sh.index, xl, nl, w))
        rows.append(r)
    return pd.DataFrame(rows), C[LINE], P[LINE].reset_index()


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
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    Es, Ss = zip(*[video(v) for v in a.videos])
    E, S = pd.concat(Es, ignore_index=True), pd.concat(Ss, ignore_index=True)
    E.round(5).to_csv(OUT / "per_frame.csv.gz", index=False)
    S.round(6).to_csv(OUT / "group_shares.csv", index=False)
    R, C, P = estimates(E, S)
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
    cols = ["truth_pct", "sample_pct", "groups_local_pct", "groups_pooled_pct", "lower_pooled_pct", "flagged_pct"]
    pd.concat([best(R, c) for c in cols[:5]]).to_csv(OUT / "best_per_video.csv", index=False)
    across(R, cols).to_csv(OUT / "across_videos.csv", index=False)
    paired(R, cols).to_csv(OUT / "paired_against_teacher.csv", index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
