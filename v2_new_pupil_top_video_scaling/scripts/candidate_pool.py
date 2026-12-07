#!/usr/bin/env python3
"""Repair candidate pool (test, plan approved 2026-12-04). Only the repair step changes: every suspect point gets
several candidate positions instead of the second heatmap peak alone. Finder, closed-eye rule, acceptance test and the
rule that picks among the passing combinations are those of the final loop's repair (self_training.PIPE_FORMAL, the
stored results/self_training/videoNN/repair_formal), unchanged. Model: the plateau model of each video. No training,
no new labels, no temporal smoothing; nothing existing is modified; outputs only under results/candidate_pool/.

    python candidate_pool.py baseline            the current repair again on every labeled frame, checked against the
                                                 stored one; writes labeled_frames.csv and the frames to extract
    python candidate_pool_extract.py             (needs the model) the candidates on the flagged labeled frames
    python candidate_pool.py pool                the pool on every labeled frame: ceiling, choice, score, verdict

Definitions (fixed 2026-12-04 before the model was run):
  suspect points    unchanged: flag_and_repair.candidates_either_all (fitting: every point over the threshold; PCA: the
                    point with the largest residual).
  candidates of a suspect point
    peak2           the stored second heatmap peak (the only candidate of the current repair)
    peak3           the highest 3 x 3 local maximum at least 3 cells from peak 1 and from peak 2; pixel position as for
                    peak 2 (cell x stride + the point's median offset in the video); no minimum peak value
    median          coordinate-wise median of the model's prediction on 8 changed copies of the frame (rotation -15, -10,
                    -5, 5, 10, 15 degrees, scale 0.9, 1.1), each mapped back to the frame
    shape           the position inferred from the frame's non-suspect points by a PCA model of the video's own training
                    labels (posterior mean); not measured in the image, so it is used only when no combination of the
                    image-based candidates passes, it replaces all suspect points at once, needs at least 4 non-suspect
                    points, and is counted separately
  combinations      every subset of the suspect points on their second peak (any size: exactly what the current repair
                    tries, in its order), then every combination that changes at most 3 suspect points, each to any of
                    its image-based candidates
  acceptance, choice   unchanged: flag_and_repair.range_margin >= 0 (the same test as plausible()); among the passing
                    combinations the one with the largest margin; on a tie the one tried first, so the current repair's
                    combinations win ties
  tiers             the pool restricted to some candidate kinds; "current (second peak)" must reproduce the stored repair
                    frame by frame (asserted). Verdict on PRIMARY_TIER only.

Frames scored (primary set): the 70 truth frames of every video and the check frames (final 15 videos, blind and
supplement 4 videos), each with its own labels. The other labeled sets (whole-video sample, turn-2 and turn-3 checks)
are carried along as a side set.
Frame error = second_peak_repair.frame_rmse / self_training.teacher_eye_width, wrong = error > the line of
results/error_tier/tier.csv (0.14): the formula of blind_test_set.errors.
"""
import argparse
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blind_test_set as B  # noqa: E402
import final_check_set as FC  # noqa: E402
import flag_and_repair as FR  # noqa: E402
import remaining_wrong_frames as RW  # noqa: E402
import unreliable_frames_sweep as U  # noqa: E402
from acceptance_thresholds import QUANTS  # noqa: E402
from outline_region import OQUANTS, VideoRef  # noqa: E402
from second_peak_repair import BPS, P4, PL, RES, Geometry, frame_rmse, load, peak2_pixels, pooled_bands, xy_frame  # noqa: E402
from final_loop_summary import mcnemar  # noqa: E402
from self_training import LINE, teacher_eye_width  # noqa: E402

OUT = RES / "candidate_pool"
ST = RES / "self_training"
PRIMARY = ("truth", "final", "blind", "supplement")
VIDEOS = sorted(int(v) for v in PL.video)
MAX_NEW = 3                 # a new combination changes at most this many suspect points
MIN_KNOWN = 4               # shape inference needs at least this many non-suspect points
TIERS = {                   # name: (image-based kinds besides peak2, shape inference as fallback)
    "current (second peak)": ((), False),
    "+ third peak": (("peak3",), False),
    "+ changed-copy median": (("median",), False),
    "+ shape inference": ((), True),
    "image-based (third peak + median)": (("peak3", "median"), False),
    "all (shape as fallback)": (("peak3", "median"), True),
}
CURRENT, PRIMARY_TIER = "current (second peak)", "all (shape as fallback)"
TARGETS = ("wrong, not repaired", "wrong, passes the check", "wrong, repaired but still wrong")


def labels(v):
    """Labeled frames of a video: the primary sets with their own labels first, then every other labeled frame
    (remaining_wrong_frames.labels_of) as the side set. One row per frame."""
    parts = [("truth", load(v)[4])]

    def add(name, fn):
        try:
            L = fn()
            parts.append((name, L[0] if isinstance(L, tuple) else L))
        except (SystemExit, FileNotFoundError, KeyError, IndexError):
            pass

    add("final", lambda: FC.read_labels(v, "final"))
    for sup, name in ((False, "blind"), (True, "supplement")):
        B.SUP = sup
        add(name, lambda: B.read_labels(v))
    B.SUP = False
    side = RW.labels_of(v)
    parts += [(s, side[side["set"] == s]) for s in sorted(set(side["set"]) - set(PRIMARY))]
    rows, seen = [], set()
    for name, L in parts:
        L = L[[c for c in L.columns if c.startswith("human_")]].copy()
        L.index = L.index.astype(int)
        L = L[~L.index.isin(seen)]
        L["set"] = name
        seen |= set(L.index)
        rows.append(L)
    L = pd.concat(rows)
    L["labeled_points"] = sum(np.isfinite(L[f"human_{b}_x"]).astype(int) for b in BPS)
    return L[L.labeled_points > 0]


class Setup:
    """Everything flag_and_repair.main() builds for the final loop's repair of the plateau model (PIPE_FORMAL:
    --finder either --accept labelregion --points all --replace smallest --order deviation --tiebreak margin-all
    --closed confidence), in the same order and from the same files. lovo: the acceptance ranges of the other 18
    videos (--lovo-range), for the side check on the truth frames."""

    def __init__(self, v, lovo=False):
        self.v = v
        self.rr, self.d, self.P, self.H, self.truth, fwd, _ = load(v)
        d = self.d
        self.xy = {b: np.c_[d[b]["x"].to_numpy(float), d[b]["y"].to_numpy(float)] for b in BPS}
        self.p2, self.off = peak2_pixels(d, self.P)
        _, scale = pooled_bands(RES / "second_peak_repair")
        closed_line = float(pd.read_csv(RES / "flag_and_repair" / "closed_frames" / "closed_line_chosen.csv").iloc[0].pupil_confidence_line)
        self.closed = np.nanmean(np.c_[[d[b]["likelihood"].to_numpy(float) for b in P4]].T, axis=1) < closed_line
        self.G = Geometry(self.xy, scale, closed=self.closed)
        self.n = len(d)
        self.thr = float(pd.read_csv(RES / "fit_threshold" / "chosen.csv").iloc[0].threshold_eye_widths)
        self.dev = fwd["200"] / self.G.Wm
        z = np.load(RES / "finder_comparison" / "pca_cache" / f"video{v:02d}_pca.npz")
        self.pca_res, self.pca_rel, self.thr_pca = z["residuals"], z["score"], float(z["threshold"])
        assert abs(float(z["eye_width_px"]) - self.G.Wm) < 0.5
        self.flag_fit = np.nanmax(self.dev, axis=1) > self.thr
        self.flag_pca = self.pca_rel > self.thr_pca
        self.flag = self.flag_fit | self.flag_pca
        self.cdev = np.fmax(self.dev / self.thr, self.pca_res / self.thr_pca)
        at = RES / "acceptance_thresholds"
        if lovo:
            Rl = pd.read_csv(at / "label_region_lovo_ranges.csv")
            self.R = Rl[Rl.held_out_video == v].set_index("quantity")[["min", "max", "margin"]]
            Rl = pd.read_csv(at / "label_region_outline_lovo_ranges.csv")
            self.R_out = Rl[Rl.held_out_video == v].set_index("quantity")[["min", "max", "margin"]]
        else:
            self.R = pd.read_csv(at / "label_region_margin.csv").set_index("quantity")
            self.R_out = pd.read_csv(at / "label_region_outline.csv").set_index("quantity")
        assert len(self.R) == len(QUANTS) and len(self.R_out) == len(OQUANTS)
        self.ref = VideoRef(self.xy)
        self.peak2 = {b: self.H[f"{b}_peak2"].to_numpy(float) for b in BPS}
        self.Wm = teacher_eye_width(d)                      # the eye width the frame error is divided by (blind_test_set.errors)

    def cand(self, i):
        return FR.candidates_either_all(self.dev, self.pca_res, i, self.thr, bool(self.flag_fit[i]), bool(self.flag_pca[i]))

    def current(self, i, info=None):
        """The current repair of frame i: (status, points, new positions)."""
        return FR.repair_scored(self.G, self.xy, self.p2, self.peak2, self.dev, i, self.thr, bool(self.flag[i]), "labelregion", None, self.R, self.n,
                                self.cand, self.R_out, self.ref, True, order_score=self.cdev[i], tiebreak="all", info=info)

    def error(self, pts, hr):
        return frame_rmse(pts, hr) / self.Wm


def category(wrong_before, wrong_after, status, flag):
    if not flag:
        return "not flagged"
    if not wrong_before:
        return "false alarm"
    if not wrong_after:
        return "fixed"
    return {"closed": "wrong, called closed", "flagged_not_repaired": "wrong, not repaired", "repaired": "wrong, repaired but still wrong",
            "flagged_passes_check": "wrong, passes the check"}[status]


def baseline(videos):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in videos:
        S = Setup(v)
        L = labels(v)
        stored = pd.read_csv(ST / f"video{v:02d}" / "repair_formal" / "frames_all.csv.gz", usecols=["frame", "status", "points", "flag", "flag_fit", "flag_pca"]).set_index("frame")
        coords = B.coords_of(ST / f"video{v:02d}" / "repair_formal" / "coords_after.csv.gz")
        assert (stored.flag.to_numpy(bool) == S.flag).all(), f"video {v}: flags differ from the stored repair"
        worst = 0.0
        for f, hr in L.iterrows():
            info = {}
            st, rep, new = S.current(f, info)
            assert st == stored.status[f] and "+".join(rep) == (stored.points[f] if isinstance(stored.points[f], str) else ""), (v, f, st, rep, stored.status[f], stored.points[f])
            worst = max(worst, max(float(np.nanmax(np.abs(new[b] - coords[b][f]))) for b in BPS))
            before = xy_frame(S.xy, f)
            eb, ea = S.error(before, hr), S.error(new, hr)
            c = S.cand(f) if S.flag[f] else None
            r = {"video": v, "frame": f, "set": hr["set"], "primary": hr["set"] in PRIMARY, "labeled_points": int(hr.labeled_points), "flag": bool(S.flag[f]),
                 "flag_fit": bool(S.flag_fit[f]), "flag_pca": bool(S.flag_pca[f]), "closed": bool(S.closed[f]), "suspect_points": "+".join(c or []),
                 "status": st, "points": "+".join(rep), "n_passing": info.get("n_passing", 0), "error_before": eb, "error_after": ea,
                 "category": category(eb > LINE, ea > LINE, st, bool(S.flag[f]))}
            for b in BPS:
                r[f"{b}_n_peaks"] = S.H[f"{b}_n_peaks"].to_numpy(float)[f]
                r[f"{b}_ratio"] = S.H[f"{b}_ratio"].to_numpy(float)[f]
            rows.append(r)
        assert worst < 0.002, f"video {v}: positions differ from the stored repair by {worst} px"
        g = pd.DataFrame([r for r in rows if r["video"] == v and r["primary"]])
        print(f"video {v}: {len(L)} labeled frames ({len(g)} primary), current repair reproduced (largest position difference {worst:.4f} px); "
              f"primary: wrong before {int((g.error_before > LINE).sum())}, after {int((g.error_after > LINE).sum())}", flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "labeled_frames.csv", index=False, float_format="%.5f")
    P = T[T.primary]
    tr, ck = P[P.set == "truth"], P[P.set != "truth"]
    if set(videos) == set(VIDEOS):
        got = (int((tr.error_before > LINE).sum()), int(((tr.error_before > LINE) & (tr.error_after <= LINE)).sum()),
               int(((tr.error_before > LINE) & (tr.status == "flagged_not_repaired")).sum()), int(((tr.error_before > LINE) & (tr.status == "closed")).sum()))
        assert got == (23, 16, 2, 5), f"truth frames: wrong / fixed / not repaired / closed = {got}, stored summaries say 23 / 16 / 2 / 5"
        print(f"truth frames: wrong {got[0]}, fixed {got[1]}, still flagged {got[2]}, called closed {got[3]} (as stored)")
        print(f"check frames: {len(ck)} frames, wrong before {int((ck.error_before > LINE).sum())}, after {int((ck.error_after > LINE).sum())}")
    tab = P.groupby(["category"]).size().rename("frames").to_frame()
    tab["truth"] = tr.groupby("category").size()
    tab["check"] = ck.groupby("category").size()
    print(tab.fillna(0).astype(int).to_string())
    pv = P.pivot_table(index="video", columns="category", values="frame", aggfunc="count", fill_value=0)
    pv.to_csv(OUT / "baseline_by_video.csv")
    X = T[T.flag][["video", "frame", "set", "primary", "closed", "status", "category"]]
    X.to_csv(OUT / "frames_to_extract.csv", index=False)
    print(f"flagged labeled frames (to extract candidates on): {len(X)} ({int(X.primary.sum())} primary); written {OUT / 'frames_to_extract.csv'}")


def shape_fit(S):
    """PCA shape model of the video: its own complete training labels up to the plateau step (as pca_threshold reads
    them), pixel coordinates, components for 99 % of the variance (at least 2)."""
    X = U.labeled_poses(S.rr.unit, max(1, int(S.rr.labels_at_plateau) // 20))
    X = X.reshape(len(X), -1)
    p = PCA(n_components=0.99, svd_solver="full").fit(X)
    if p.n_components_ < 2:
        p = PCA(n_components=2, svd_solver="full").fit(X)
    return p


def shape_infer(p, x, miss):
    """x (8, 2); the points with index in miss are unknown: posterior mean of the PCA model given the other points
    (noise variance = the model's, at least 1 px^2)."""
    K = np.array([j for b in range(8) if b not in miss for j in (2 * b, 2 * b + 1)])
    M = np.array([j for b in miss for j in (2 * b, 2 * b + 1)])
    V, mu, lam = p.components_, p.mean_, p.explained_variance_
    s2 = max(float(p.noise_variance_), 1.0)
    z = np.linalg.solve(V[:, K] @ V[:, K].T / s2 + np.diag(1 / lam), V[:, K] @ (x.reshape(-1)[K] - mu[K]) / s2)
    out = x.copy()
    out.reshape(-1)[M] = mu[M] + V[:, M].T @ z
    return out


class Candidates:
    """Pixel positions of the image-based candidates on the extracted frames of a video."""

    def __init__(self, S):
        z = np.load(OUT / "candidates" / f"video{S.v:02d}.npz")
        self.row = {int(f): j for j, f in enumerate(z["frames"])}
        stride = float(z["stride"])
        geo = [j for j, c in enumerate(z["changes"]) if not str(c).startswith("brightness")]
        assert len(geo) == 8, z["changes"]
        self.pos = {}
        for k, b in enumerate(BPS):
            off = np.array(S.off[b])
            self.pos[b] = {"peak2": z["cells"][:, k, 1] * stride + off, "peak3": z["cells"][:, k, 2] * stride + off,
                           "median": np.nanmedian(z["changed"][:, geo, k, :2], axis=1)}
            f = z["frames"].astype(int)
            assert np.allclose(self.pos[b]["peak2"], S.p2[b][f], atol=1e-6, equal_nan=True), f"video {S.v}: {b} second peak differs from the stored one"
            assert np.nanmax(np.abs(z["prediction"][:, k, :2] - S.xy[b][f])) < 1.0

    def of(self, b, i):
        j = self.row[i]
        return {k: q[j] for k, q in self.pos[b].items() if np.isfinite(q[j]).all()}


def tried(S, C, shape, i, hr):
    """Frame i: (status, None, None) when the repair does not search (closed, not flagged, no suspect point, raw frame
    passes), else (None, entries, shape entry). An entry = (kinds used besides peak2, points, kinds, margin, error, new
    positions), in the order tried."""
    raw = xy_frame(S.xy, i)
    if S.closed[i]:
        return "closed", None, None
    if not S.flag[i]:
        return "ok", None, None
    cand = S.cand(i)
    if not cand:
        return "flagged_not_repaired", None, None
    if FR.plausible(raw, S.G, S.R, S.R_out, S.ref):
        return "flagged_passes_check", None, None
    opt = {b: C.of(b, i) for b in cand}
    order = sorted(cand, key=lambda b: -float(np.nan_to_num(S.cdev[i][BPS.index(b)], nan=-1)))
    out = []

    def add(sub, kinds):
        new = xy_frame(S.xy, i)
        for b, k in zip(sub, kinds):
            new[b] = opt[b][k]
        out.append((frozenset(kinds) - {"peak2"}, sub, kinds, FR.range_margin(new, S.G, S.R, S.R_out, S.ref), S.error(new, hr), new))

    pool2 = [b for b in order if "peak2" in opt[b]]                 # the current repair's combinations, in its order
    for k in range(1, len(pool2) + 1):
        for sub in combinations(pool2, k):
            add(sub, ("peak2",) * k)
    pool = [b for b in order if opt[b]]
    for k in range(1, min(MAX_NEW, len(pool)) + 1):
        for sub in combinations(pool, k):
            for kinds in product(*[list(opt[b]) for b in sub]):
                if set(kinds) != {"peak2"}:
                    add(sub, kinds)
    sh = None
    x = np.array([S.xy[b][i] for b in BPS])
    miss = [BPS.index(b) for b in cand]
    if len(BPS) - len(miss) >= MIN_KNOWN and np.isfinite(np.delete(x, miss, axis=0)).all():
        y = shape_infer(shape, x, miss)
        new = xy_frame(S.xy, i)
        for b in cand:
            new[b] = y[BPS.index(b)]
        sh = (frozenset({"shape"}), tuple(cand), ("shape",) * len(cand), FR.range_margin(new, S.G, S.R, S.R_out, S.ref), S.error(new, hr), new)
    return None, out, sh


def choose(entries, sh, kinds, use_shape):
    """The tier's choice among the tried combinations: (status, points, kinds, margin, error or None, passing
    combinations, some combination is right, some passing combination is right, new positions or None)."""
    allowed = [e for e in entries if e[0] <= set(kinds)]
    best, n_pass = None, 0
    for e in allowed:
        if e[3] >= 0:
            n_pass += 1
            if best is None or e[3] > best[3]:
                best = e
    if use_shape and sh is not None:
        allowed = allowed + [sh]
        if best is None and sh[3] >= 0:
            best = sh
    right = any(e[4] <= LINE for e in allowed)
    right_pass = any(e[4] <= LINE and e[3] >= 0 for e in allowed)
    if best is None:
        return "flagged_not_repaired", (), (), np.nan, None, n_pass, right, right_pass, None
    return "repaired", best[1], best[2], best[3], best[4], n_pass, right, right_pass, best[5]


def run(videos, lovo=False):
    """One row per labeled frame and tier, and one row per replaced labeled point (its distance to the human label
    before and after, in eye widths). lovo: acceptance ranges without the video's own labels, truth frames only."""
    T = pd.read_csv(OUT / "labeled_frames.csv")
    rows, prow = [], []
    for v in videos:
        S = Setup(v, lovo=lovo)
        C, shape, L = Candidates(S), shape_fit(S), labels(v)
        base = T[T.video == v].set_index("frame")
        if lovo:
            L = L[L["set"] == "truth"]
        for f, hr in L.iterrows():
            eb = S.error(xy_frame(S.xy, f), hr)
            st, entries, sh = tried(S, C, shape, f, hr)
            for tier, (kinds, use_shape) in TIERS.items():
                if st is not None:
                    r = (st, (), (), np.nan, None, 0, False, False, None)
                else:
                    r = choose(entries, sh, kinds, use_shape)
                ea = eb if r[4] is None else r[4]
                if tier == CURRENT and not lovo:          # the pool restricted to the second peak = the stored repair
                    b0 = base.loc[f]
                    assert r[0] == b0.status and "+".join(r[1]) == (b0.points if isinstance(b0.points, str) else "") and abs(ea - b0.error_after) < 1e-4, (v, f, r[:3], b0.status, b0.points)
                rows.append({"video": v, "frame": f, "set": hr["set"], "primary": hr["set"] in PRIMARY, "baseline_category": base.category[f], "tier": tier, "flag": bool(S.flag[f]),
                             "status": r[0], "points": "+".join(r[1]), "kinds": "+".join(r[2]), "margin": r[3], "n_passing": r[5], "exists_right": r[6], "exists_right_passing": r[7],
                             "error_before": eb, "error_after": ea})
                for b, k in zip(r[1], r[2]):
                    h = np.array([hr[f"human_{b}_x"], hr[f"human_{b}_y"]])
                    if np.isfinite(h).all():
                        prow.append({"video": v, "frame": f, "set": hr["set"], "primary": hr["set"] in PRIMARY, "tier": tier, "point": b, "kind": k, "frame_wrong_before": eb > LINE, "frame_wrong_after": ea > LINE,
                                     "point_error_before": np.hypot(*(S.xy[b][f] - h)) / S.Wm, "point_error_after": np.hypot(*(r[8][b] - h)) / S.Wm})
        print(f"video {v}: {len(L)} labeled frames{' (truth, ranges without this video)' if lovo else ''} done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(prow)


def score(F, name):
    """Summary per tier of a frame table, each tier against the current repair on the same frames."""
    cur = F[F.tier == CURRENT].set_index(["video", "frame"])
    wc = cur.error_after > LINE
    rows, byv = [], []
    for tier in TIERS:
        g = F[F.tier == tier].set_index(["video", "frame"]).loc[cur.index]
        wb, wa = g.error_before > LINE, g.error_after > LINE
        good = ~wb
        rep = g.status == "repaired"
        b, c = int((wc & ~wa).sum()), int((~wc & wa).sum())
        pv = pd.DataFrame({"current": wc.groupby(level=0).sum(), "tier": wa.groupby(level=0).sum()})
        tg = g.baseline_category.isin(TARGETS)
        rows.append({"frames_set": name, "tier": tier, "frames": len(g), "wrong_before": int(wb.sum()), "wrong_after": int(wa.sum()), "current_wrong_now_right": b, "current_right_now_wrong": c,
                     "p_exact_mcnemar": mcnemar(b, c), "repaired": int(rep.sum()), "repaired_and_wrong": int((rep & wa).sum()), "still_flagged_not_repaired": int((g.status == "flagged_not_repaired").sum()),
                     "good_pushed_over_line": int((good & wa).sum()), "good_worse_by_1pct": int((good & (g.error_after - g.error_before > FR.WORSE)).sum()),
                     "videos_fewer_wrong": int((pv.tier < pv.current).sum()), "videos_more_wrong": int((pv.tier > pv.current).sum()), "videos_same": int((pv.tier == pv.current).sum()),
                     "targets": int(tg.sum()), "targets_some_combination_right": int((tg & g.exists_right).sum()), "targets_some_passing_combination_right": int((tg & g.exists_right_passing).sum()),
                     "targets_right_after": int((tg & ~wa).sum()), "uses_peak3": int(g.kinds.str.contains("peak3").sum()), "uses_median": int(g.kinds.str.contains("median").sum()),
                     "uses_shape": int(g.kinds.str.contains("shape").sum()), "choice_differs_from_current": int(((g.points != cur.points) | (g.kinds != cur.kinds)).sum())})
        pv["tier_name"] = tier
        byv.append(pv.reset_index())
    return pd.DataFrame(rows), pd.concat(byv)


def pool(videos):
    F, Pt = run(videos)
    F.to_csv(OUT / "pool_frames.csv", index=False, float_format="%.5f")
    Pt.to_csv(OUT / "pool_points.csv", index=False, float_format="%.5f")
    S1, V1 = score(F[F.primary], "primary (truth + check frames)")
    S2, _ = score(F[F.primary & (F.set == "truth")], "truth frames")
    S3, _ = score(F[F.primary & (F.set != "truth")], "check frames")
    S4, _ = score(F[~F.primary], "side set (whole-video sample, turn-2 and turn-3 checks)")
    Fl, _ = run(videos, lovo=True)
    Fl.to_csv(OUT / "pool_frames_lovo_truth.csv", index=False, float_format="%.5f")
    S5, _ = score(Fl, "truth frames, acceptance ranges without the video's own labels")
    S = pd.concat([S1, S2, S3, S4, S5])
    S.to_csv(OUT / "pool_summary.csv", index=False, float_format="%.4g")
    V1.to_csv(OUT / "pool_by_video.csv", index=False)
    pd.set_option("display.width", 250)
    for name, g in S.groupby("frames_set", sort=False):
        print(f"\n{name}: {int(g.frames.iloc[0])} frames, wrong before {int(g.wrong_before.iloc[0])}")
        print(g.drop(columns=["frames_set", "frames", "wrong_before"]).set_index("tier").T.to_string(float_format=lambda x: f"{x:.4g}"))
    r, c = S1[S1.tier == PRIMARY_TIER].iloc[0], S1[S1.tier == CURRENT].iloc[0]
    k1 = r.wrong_after < c.wrong_after and r.p_exact_mcnemar < 0.05
    k2 = r.good_pushed_over_line <= c.good_pushed_over_line and r.good_worse_by_1pct <= c.good_worse_by_1pct
    k3 = r.videos_fewer_wrong > r.videos_more_wrong and r.videos_fewer_wrong >= 3      # not carried by one or two videos
    print(f"\nVERDICT on '{PRIMARY_TIER}' (declared before the run), primary set:")
    print(f"  1 fewer wrong frames after repair, paired p < 0.05: {c.wrong_after} -> {r.wrong_after}, p = {r.p_exact_mcnemar:.4g}: {'yes' if k1 else 'no'}")
    print(f"  2 good frames damaged not more than now: pushed over the line {c.good_pushed_over_line} -> {r.good_pushed_over_line}, worse by > 1 % {c.good_worse_by_1pct} -> {r.good_worse_by_1pct}: {'yes' if k2 else 'no'}")
    print(f"  3 direction over the videos: fewer wrong in {r.videos_fewer_wrong}, more in {r.videos_more_wrong}, same in {r.videos_same}: {'yes' if k3 else 'no'}")
    print(f"  all three: {'PASSED' if k1 and k2 and k3 else 'NOT PASSED'}")
    g = Pt[Pt.primary & (Pt.tier == PRIMARY_TIER)]
    q = g.groupby("kind").agg(points=("point", "size"), median_before=("point_error_before", "median"), median_after=("point_error_after", "median"),
                              p90_after=("point_error_after", lambda x: x.quantile(0.9)), over_line_after=("point_error_after", lambda x: int((x > LINE).sum())))
    q[["median_before", "median_after", "p90_after"]] *= 100
    print(f"replaced labeled points of '{PRIMARY_TIER}', primary set: distance to the human label in % of the eye width")
    print(q.round(1).to_string())
    c = F[F.primary & (F.tier == CURRENT)].set_index(["video", "frame"])
    n = F[F.primary & (F.tier == PRIMARY_TIER)].set_index(["video", "frame"]).loc[c.index]
    for name, m in (("good before (false alarms)", (c.error_before <= LINE) & c.flag), ("fixed by the current repair", (c.error_before > LINE) & (c.error_after <= LINE))):
        ch = m & ((n.points != c.points) | (n.kinds != c.kinds))
        d = (n.error_after - c.error_after)[ch]
        print(f"  {name}: {int(m.sum())} frames, choice changed in {int(ch.sum())}; frame error of those, current -> pool: median {100 * c.error_after[ch].median():.1f} -> {100 * n.error_after[ch].median():.1f} %, "
              f"better in {int((d < 0).sum())}, worse in {int((d > 0).sum())}, largest worsening {100 * d.max() if len(d) else 0:.1f} % of the eye width")
    p1 = V1[V1.tier_name == PRIMARY_TIER].set_index("video")[["current", "tier"]]
    print("wrong frames after repair by video (current / pool):", {int(v): f"{int(a)}/{int(b)}" for v, (a, b) in p1.iterrows() if a or b})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["baseline", "pool"])
    ap.add_argument("--videos", type=int, nargs="*", default=VIDEOS)
    a = ap.parse_args()
    if a.cmd == "baseline":
        baseline(a.videos)
    else:
        pool(a.videos)


if __name__ == "__main__":
    main()
