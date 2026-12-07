#!/usr/bin/env python3
"""Checks made before the model was run for the candidate-pool test (candidate_pool.py; 2026-12-04). No model.

    python candidate_pool_precheck.py targets    the wrong frames the current repair leaves (not called closed): which
                                                 finder flagged them, how many suspect points, whether every wrong point
                                                 is a suspect point, and the ceiling of any pool (suspect points put on
                                                 the human label); writes precheck_targets.csv
    python candidate_pool_precheck.py shape      how accurate the shape inference is: one human point hidden and inferred
                                                 from the other seven; and the suspect points of the flagged frames
                                                 inferred from the model's other points; writes precheck_shape_*.csv
Needs results/candidate_pool/labeled_frames.csv (candidate_pool.py baseline).
"""
import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import candidate_pool as CP  # noqa: E402
import flag_and_repair as FR  # noqa: E402
from second_peak_repair import BPS, P4, xy_frame  # noqa: E402

LINE = CP.LINE


def targets():
    T = pd.read_csv(CP.OUT / "labeled_frames.csv")
    T = T[T.primary & T.category.str.startswith("wrong") & (T.category != "wrong, called closed")]
    rows = []
    for v, g in T.groupby("video"):
        S = CP.Setup(int(v)); L = CP.labels(int(v))
        for _, r in g.iterrows():
            f = int(r.frame); hr = L.loc[f]
            sus = r.suspect_points.split("+") if isinstance(r.suspect_points, str) and r.suspect_points else []
            base = xy_frame(S.xy, f)
            pe = {b: np.hypot(base[b][0] - hr[f"human_{b}_x"], base[b][1] - hr[f"human_{b}_y"]) / S.Wm for b in BPS}
            bad = [b for b in BPS if np.isfinite(pe[b]) and pe[b] > LINE]
            # oracle with second peaks only (no acceptance)
            fin = [b for b in sus if np.isfinite(S.p2[b][f]).all()]
            best2, best2_pass = r.error_before, np.inf
            for k in range(1, len(fin) + 1):
                for sub in combinations(fin, k):
                    new = xy_frame(S.xy, f)
                    for b in sub: new[b] = S.p2[b][f]
                    e = S.error(new, hr); best2 = min(best2, e)
                    if FR.plausible(new, S.G, S.R, S.R_out, S.ref): best2_pass = min(best2_pass, e)
            # perfect candidates on the suspect points (human label where labeled)
            new = xy_frame(S.xy, f)
            for b in sus:
                if np.isfinite(hr[f"human_{b}_x"]): new[b] = np.array([hr[f"human_{b}_x"], hr[f"human_{b}_y"]])
            e_perf = S.error(new, hr); pass_perf = FR.plausible(new, S.G, S.R, S.R_out, S.ref)
            # the human label itself (all labeled points) through the acceptance
            hum = xy_frame(S.xy, f)
            for b in BPS:
                if np.isfinite(hr[f"human_{b}_x"]): hum[b] = np.array([hr[f"human_{b}_x"], hr[f"human_{b}_y"]])
            pass_hum = FR.plausible(hum, S.G, S.R, S.R_out, S.ref)
            rows.append({"video": v, "frame": f, "set": r.set, "category": r.category, "fit": r.flag_fit, "pca": r.flag_pca, "labeled_points": r.labeled_points, "n_suspect": len(sus), "suspect": r.suspect_points,
                         "n_bad": len(bad), "bad": "+".join(bad), "bad_in_suspect": set(bad) <= set(sus), "n_bad_outside": len(set(bad) - set(sus)),
                         "error_before": r.error_before, "oracle_peak2": best2, "oracle_peak2_passing": best2_pass, "perfect_suspect": e_perf, "perfect_passes": pass_perf, "human_passes": pass_hum,
                         "max_n_peaks_bad": max([r[f"{b}_n_peaks"] for b in bad], default=np.nan), "n_suspect_no_peak2": len(sus) - len(fin),
                         "bad_suspect_n_peaks_ge3": sum(r[f"{b}_n_peaks"] >= 3 for b in bad if b in sus), "bad_suspect": len([b for b in bad if b in sus])})
    X = pd.DataFrame(rows); X.to_csv(CP.OUT / "precheck_targets.csv", index=False, float_format="%.4f")
    n = len(X); print("target frames", n, X.category.value_counts().to_dict())
    print("flagged by: fit only", int((X.fit & ~X.pca).sum()), "pca only", int((~X.fit & X.pca).sum()), "both", int((X.fit & X.pca).sum()))
    print("suspect points per frame:", X.n_suspect.value_counts().sort_index().to_dict())
    print("points over 0.14 per frame (labeled):", X.n_bad.value_counts().sort_index().to_dict())
    print("frames whose every point over 0.14 is a suspect point:", int(X.bad_in_suspect.sum()))
    print("ceiling, any pool: suspect points put on the human label -> frame right:", int((X.perfect_suspect <= LINE).sum()), "; and passes the acceptance:", int(((X.perfect_suspect <= LINE) & X.perfect_passes).sum()))
    print("human label itself passes the acceptance:", int(X.human_passes.sum()), "of", n)
    print("second peaks only, no acceptance: some subset makes the frame right:", int((X.oracle_peak2 <= LINE).sum()), "; a passing subset that is right:", int((X.oracle_peak2_passing <= LINE).sum()))
    print("frames with a suspect point that has no second peak:", int((X.n_suspect_no_peak2 > 0).sum()))
    print("wrong suspect points:", int(X.bad_suspect.sum()), "of them with >= 3 local maxima above 0.3 x peak 1:", int(X.bad_suspect_n_peaks_ge3.sum()))
    print("which points are over 0.14:", pd.Series("+".join(X.bad).split("+")).value_counts().to_dict())
    print("by video:"); print(X.groupby("video").agg(frames=("frame","size"), bad_in_suspect=("bad_in_suspect","sum"), ceiling=("perfect_suspect", lambda s: int((s<=LINE).sum())), ceiling_pass=("perfect_passes","sum"), human_passes=("human_passes","sum"), peak2_oracle=("oracle_peak2", lambda s: int((s<=LINE).sum()))).T.to_string())


def shape():
    T = pd.read_csv(CP.OUT / "labeled_frames.csv"); T = T[T.primary]
    rowsA, rowsB = [], []
    for v in CP.VIDEOS:
        S = CP.Setup(v); L = CP.labels(v)
        p = CP.shape_fit(S)
        # (a) truth frames, complete human poses: hide one point, infer it from the other seven human points
        tr = L[(L["set"] == "truth") & (L.labeled_points == 8)]
        for f, hr in tr.iterrows():
            x = np.array([[hr[f"human_{b}_x"], hr[f"human_{b}_y"]] for b in BPS])
            for k, b in enumerate(BPS):
                y = CP.shape_infer(p, x, [k]); rowsA.append({"video": v, "point": b, "err": np.hypot(*(y[k] - x[k])) / S.Wm, "poses": int(p.n_samples_), "comp": p.n_components_})
        # (b) flagged, not closed frames: infer the suspect points from the model's other points
        g = T[(T.video == v) & T.flag & ~T.closed]
        for _, r in g.iterrows():
            f = int(r.frame); hr = L.loc[f]
            sus = r.suspect_points.split("+") if isinstance(r.suspect_points, str) and r.suspect_points else []
            if not sus or len(sus) > 4: continue
            x = np.array([S.xy[b][f] for b in BPS]); y = CP.shape_infer(p, x, [BPS.index(b) for b in sus])
            new = xy_frame(S.xy, f)
            for b in sus: new[b] = y[BPS.index(b)]
            pe = [np.hypot(y[BPS.index(b)][0] - hr[f"human_{b}_x"], y[BPS.index(b)][1] - hr[f"human_{b}_y"]) / S.Wm for b in sus]
            rowsB.append({"video": v, "frame": f, "category": r.category, "status": r.status, "n_suspect": len(sus), "error_before": r.error_before, "error_after_current": r.error_after,
                          "error_shape": S.error(new, hr), "passes": FR.plausible(new, S.G, S.R, S.R_out, S.ref), "max_point_err": np.nanmax(pe) if np.isfinite(pe).any() else np.nan})
    A = pd.DataFrame(rowsA); Bq = pd.DataFrame(rowsB)
    A.to_csv(CP.OUT / "precheck_shape_hidden_point.csv", index=False, float_format="%.4f"); Bq.to_csv(CP.OUT / "precheck_shape_on_flagged.csv", index=False, float_format="%.4f")
    print("(a) one human point hidden, inferred from the other seven human points; error in % of the eye width")
    print((100 * A.groupby("point").err.describe(percentiles=[.5, .9])[["50%", "90%", "max"]]).round(1).reindex(BPS).to_string())
    print("share of inferred points off by more than 0.14:", round(100 * (A.err > LINE).mean(), 1), "%; pupil points:", round(100 * (A[A.point.isin(P4)].err > LINE).mean(), 1), "%")
    print("worst videos (median, pupil points):", (100 * A[A.point.isin(P4)].groupby("video").err.median()).round(1).sort_values().tail(5).to_dict())
    print("(b) suspect points inferred from the model's other points, by current outcome")
    for c, g in Bq.groupby("category"):
        print(f"  {c:34s} frames {len(g):4d}  right after shape {int((g.error_shape <= LINE).sum()):4d}  right and passes {int(((g.error_shape <= LINE) & g.passes).sum()):4d}  passes but wrong {int(((g.error_shape > LINE) & g.passes).sum()):4d}  median error before {100*g.error_before.median():.1f} current {100*g.error_after_current.median():.1f} shape {100*g.error_shape.median():.1f}")


if __name__ == "__main__":
    {"targets": targets, "shape": shape}[sys.argv[1]]()
