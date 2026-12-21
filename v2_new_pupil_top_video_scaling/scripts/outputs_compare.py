"""Every number that the page reports about the outputs (pupil area, eye opening), for the plateau model and for the model
after one turn of the loop, side by side (added 2026-12-12).

    python outputs_compare.py

Reads only the tables written by blink_and_area.py, blink_per_mouse_threshold_px_v2.py and blink_px_validation.py:
  plateau model   results/blink_and_area/, results/blink_eyelid_distance/results/every_mouse/px/
                  (+ results/outputs_after_loop/plateau_reference/judged_frames_values.csv, the table of the judged frames
                  that the threshold script writes since 2026-12-12, from a run with --model plateau)
  after one turn  results/outputs_after_loop/blink_and_area/, results/outputs_after_loop/blink_eyelid_distance_px/
No formula of an analysis is repeated here except the counts at a threshold (O < T, mean confidence < t).

Also counted, for the model after one turn:
  - the judged frames that are among the model-labeled frames of the turn's own training set
    (results/self_training/videoNN/pseudo_formal/pseudo_frames.csv, kept == True), and the accuracy without them
  - the accuracy of the plateau model's thresholds (147.5 / 150.5 px) on the new model's values
  - the closed-eye confidence line 0.527 on the frames that are not human labels of the model

Output: results/outputs_after_loop/comparison_plateau_vs_loop.csv (section, quantity, plateau, after_one_turn) and
        results/outputs_after_loop/judged_frames_in_training.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scale_step import HERE  # noqa: E402

RES = HERE / "results"
NEW = RES / "outputs_after_loop"
DIRS = {"plateau": dict(A=RES / "blink_and_area", P=RES / "blink_eyelid_distance" / "results" / "every_mouse" / "px",
                        J=NEW / "plateau_reference" / "judged_frames_values.csv"),
        "after_one_turn": dict(A=NEW / "blink_and_area", P=NEW / "blink_eyelid_distance_px", J=NEW / "blink_eyelid_distance_px" / "judged_frames_values.csv")}
OLD_T = {"Pluto": 147.5, "Terra": 150.5}
PUPIL_THR, PUPIL_ALT = 0.527, 0.412
rows = {}


def put(section, quantity, model, value):
    rows.setdefault((section, quantity), {})[model] = value


def rng(a, d=1):
    a = np.asarray(a, float)
    return f"{a.min():.{d}f}-{a.max():.{d}f}"


def confusion(g, T):
    y, p = g.notopen.to_numpy(bool), (g.O_now.to_numpy(float) < T)
    hit, miss, fa, cr = int((p & y).sum()), int((~p & y).sum()), int((p & ~y).sum()), int((~p & ~y).sum())
    return hit, miss, fa, cr


# the model-labeled frames of the turn's own training set
PSEUDO = {}
for f in sorted((RES / "self_training").glob("video*/pseudo_formal/pseudo_frames.csv")):
    q = pd.read_csv(f, usecols=["frame", "kept"])
    PSEUDO[int(f.parts[-3][5:])] = set(q[q.kept.astype(bool)].frame.astype(int))
assert len(PSEUDO) == 19, len(PSEUDO)

for model, d in DIRS.items():
    # ---------------- area ----------------
    A = pd.read_csv(d["A"] / "blink_area_area_methods_all_videos.csv")
    pool = A[A.video == "all"].set_index("rule")
    per = A[A.video != "all"].copy(); per["video"] = per.video.astype(int)
    pv = per.pivot(index="video", columns="rule", values="median_abs_err_pct")
    put("area", "test frames with four labeled pupil points", model, int(pool.loc["four", "n"]))
    for r in ("four", "no_top", "no_bottom", "no_left", "no_right", "drop_lowconf", "four_fallback", "four_med5", "four_med31", "no_top_on_human_labels"):
        put("area", f"pooled median error %, rule {r}", model, pool.loc[r, "median_abs_err_pct"])
    put("area", "pooled 90th percentile %, rule four", model, pool.loc["four", "p90_abs_err_pct"])
    put("area", "videos where four < no_top", model, int((pv.four < pv.no_top).sum()))
    put("area", "videos where no_top is lower", model, " ".join(str(v) for v in pv.index[pv.no_top < pv.four]))
    for v in pv.index:
        put("area per video", f"video {v}: four / no_top / four_med31 (median error %)", model, f"{pv.four[v]:.1f} / {pv.no_top[v]:.1f} / {pv.four_med31[v]:.1f}")
    put("area", "videos with four <= 10%", model, " ".join(str(v) for v in pv.index[pv.four <= 10]))
    put("area", "videos with four > 10%", model, " ".join(f"{v} ({pv.four[v]:.1f})" for v in pv.index[pv.four > 10]))

    # ---------------- closed-eye confidence line ----------------
    F = pd.read_csv(d["A"] / "blink_area_closure_frames_all_videos.csv")
    C, O = F[F.closed], F[~F.closed]
    RU = pd.read_csv(d["A"] / "blink_area_closure_rules_all_videos.csv").set_index("rule")
    put("closed-eye line", "frames used (not open / open)", model, f"{len(F)} ({len(C)} / {len(O)})")
    put("closed-eye line", "sets used", model, " ".join(f"{k}:{n}" for k, n in F.groupby(F.set.str.replace(r"\d+$", "", regex=True)).size().items()))
    put("closed-eye line", "mean confidence line the same criterion gives on these frames", model, RU.loc["mean_conf < t", "threshold_all_frames"])
    for t in (PUPIL_THR, PUPIL_ALT):
        put("closed-eye line", f"mean confidence < {t}: found of the not-open frames", model, f"{int((C.mean_conf < t).sum())} of {len(C)}")
        put("closed-eye line", f"mean confidence < {t}: open frames misjudged", model, f"{int((O.mean_conf < t).sum())} of {len(O)} ({100 * (O.mean_conf < t).mean():.1f}%)")
    if model == "after_one_turn":
        inp = np.array([int(f) in PSEUDO[int(v)] for v, f in zip(F.video, F.frame)])
        put("closed-eye line", "of these frames, model-labeled frames of the turn's training set", model, f"{int(inp.sum())} ({int((inp & F.closed).sum())} not open)")

    # ---------------- thresholds on the judged frames ----------------
    TT = pd.read_csv(d["P"] / "threshold_per_mouse.csv").set_index("mouse")
    J = pd.read_csv(d["J"]); J["notopen"] = J.notopen.astype(bool); J["trusted_now"] = J.trusted_now.astype(bool)
    put("judged frames", "frames with a verdict / not open", model, f"{len(J)} / {int(J.notopen.sum())}")
    put("judged frames", "with plausible eyelid points (used for the threshold) / not open", model, f"{int(J.trusted_now.sum())} / {int(J[J.trusted_now].notopen.sum())}")
    JT = J[J.trusted_now]
    for m in ("Pluto", "Terra"):
        g = JT[JT.mouse == m]; T = float(TT.loc[m, "threshold_px"])
        hit, miss, fa, cr = confusion(g, T)
        put(f"threshold {m}", "threshold px", model, T)
        put(f"threshold {m}", "best range px", model, f"{TT.loc[m, 'best_range_low_px']:g}-{TT.loc[m, 'best_range_high_px']:g}")
        put(f"threshold {m}", "leave-one-video-out range px", model, f"{TT.loc[m, 'leave_one_video_out_min_px']:g}-{TT.loc[m, 'leave_one_video_out_max_px']:g}")
        put(f"threshold {m}", "videos / frames (not open, open)", model, f"{g.video.nunique()} / {len(g)} ({int(g.notopen.sum())}, {int((~g.notopen).sum())})")
        put(f"threshold {m}", "hits, misses, false alarms, correct rejections", model, f"{hit}, {miss}, {fa}, {cr}")
        put(f"threshold {m}", "recall % / false-alarm rate % / difference", model, f"{100 * hit / (hit + miss):.1f} / {100 * fa / (fa + cr):.1f} / {100 * hit / (hit + miss) - 100 * fa / (fa + cr):.1f}")
        put(f"threshold {m}", "accuracy at threshold %", model, f"{100 * (hit + cr) / len(g):.1f}")
        put(f"threshold {m}", "accuracy at 120 / 140 / 160 / 180 px %", model, " / ".join(f"{TT.loc[m, f'accuracy_at_{c}px_pct']:.1f}" for c in (120, 140, 160, 180)))
        wrong = g[(g.O_now < T) != g.notopen]; dist = (wrong.O_now - T).abs().sort_values()
        put(f"threshold {m}", "misjudged frames: count; distances from the threshold (px)", model, f"{len(wrong)}; " + " ".join(f"{x:.0f}" for x in dist))
        h2, m2, f2, c2 = confusion(g, OLD_T[m])
        put(f"threshold {m}", f"accuracy at the plateau model's threshold {OLD_T[m]} px %", model, f"{100 * (h2 + c2) / len(g):.1f} (recall - false alarms {100 * h2 / (h2 + m2) - 100 * f2 / (f2 + c2):.1f})")
        acc = [(t, np.mean((g.O_now < t) == g.notopen) * 100) for t in np.arange(140, 166, 1.0)]
        put(f"threshold {m}", "accuracy % from 147 to 160 px (min-max)", model, rng([a for t, a in acc if 147 <= t <= 160]))
        if model == "after_one_turn":
            inp = np.array([int(f) in PSEUDO[int(v)] for v, f in zip(g.video, g.frame)])
            k = g[~inp]; hh, mm, ff, cc = confusion(k, T)
            put(f"threshold {m}", "judged frames among the model-labeled training frames of the turn", model, int(inp.sum()))
            put(f"threshold {m}", "accuracy at threshold without them %", model, f"{100 * (hh + cc) / len(k):.1f} ({len(k)} frames)")
    g = JT[JT.mouse == "mouse A"]
    put("threshold mouse A", "frames / not open", model, f"{len(g)} / {int(g.notopen.sum())}")
    if model == "after_one_turn":
        J["in_turn_training_frames"] = [int(f) in PSEUDO[int(v)] for v, f in zip(J.video, J.frame)]
        J.to_csv(NEW / "judged_frames_in_training.csv", index=False)
        put("judged frames", "among the model-labeled training frames of the turn (all 327 / plausible)", model, f"{int(J.in_turn_training_frames.sum())} / {int(J[J.trusted_now].in_turn_training_frames.sum())}")

    # ---------------- label against model on the test frames ----------------
    S = pd.read_csv(d["P"] / "eyelid_distance_label_vs_model_summary.csv")
    for r in S[S.mouse.notna()].itertuples():
        put("eyelid distance, label vs model", f"{r.mouse}: test frames; median, 90th pct, max |diff| px; bias px", model,
            f"{int(r.test_frames)}; {r.median_absdiff_px}, {r.p90_absdiff_px}, {r.max_absdiff_px:.0f}; {r.median_bias_px:+.1f}")
        if np.isfinite(r.threshold_px):
            put("eyelid distance, label vs model", f"{r.mouse}: other side of the threshold; within 20 px of it", model,
                f"{int(r.different_side)} ({r.different_side_pct}%); {int(r.near_different_side)} / {int(r.near_frames)} ({r.near_different_side_pct:.0f}%)")
    b = S[S.mouse.isna()]
    put("eyelid distance, label vs model", "by opening band (<100, 100-150, 150-200, 200-250, >250): frames", model, " / ".join(str(int(x)) for x in b.test_frames))
    put("eyelid distance, label vs model", "by opening band: median |diff| px", model, " / ".join(f"{x}" for x in b.median_absdiff_px))
    put("eyelid distance, label vs model", "by opening band: 90th pct px", model, " / ".join(f"{x}" for x in b.p90_absdiff_px))
    D = pd.read_csv(d["P"] / "eyelid_distance_label_vs_model.csv")
    put("eyelid distance, label vs model", "test frames with labeled eyelid points", model, len(D))
    put("eyelid distance, label vs model", "Pluto + Terra: 90% of the frames within px", model, f"{D[D.mouse != 'mouse A'].absdiff_px.quantile(.9):.1f}")

    # ---------------- per video ----------------
    E = pd.read_csv(d["P"] / "eye_position_per_video.csv").set_index("video")
    SH = pd.read_csv(d["P"] / "small_opening_share_per_video.csv").set_index("video")
    put("per video", "implausible eyelid frames % (min-max over videos)", model, rng(E.implausible_frames_pct, 2))
    ref = float(E.loc[1:7, "eye_width_median_px"].median())
    put("eye width", "median of Pluto videos 1-7 px", model, f"{ref:.0f}")
    for v in (10, 9, 8):
        put("eye width", f"Pluto video {v}: W px; against that median; share < threshold / 140 / 120 px %", model,
            f"{E.eye_width_median_px[v]:.0f}; {100 * (E.eye_width_median_px[v] / ref - 1):+.0f}%; {SH.share_lt_mouse_threshold_pct[v]} / {SH.share_lt_140px_pct[v]} / {SH.share_lt_120px_pct[v]}")
    for name, vs in (("Pluto videos 1-7", list(range(1, 8))), ("Terra videos 11-18", list(range(11, 19)))):
        put("eye width", f"{name}: W px; against the Pluto median; share < threshold / 140 / 120 px %", model,
            f"{rng(E.eye_width_median_px[vs], 0)}; {100 * (E.eye_width_median_px[vs].min() / ref - 1):+.0f}% to {100 * (E.eye_width_median_px[vs].max() / ref - 1):+.0f}%; "
            f"{rng(SH.share_lt_mouse_threshold_pct[vs])} / {rng(SH.share_lt_140px_pct[vs])} / {rng(SH.share_lt_120px_pct[vs])}")
    put("eye width", "all videos but Pluto 8-10: largest difference of W between days of a mouse %", model,
        f"Pluto 1-7 {100 * (E.eye_width_median_px[1:7].max() / E.eye_width_median_px[1:7].min() - 1):.1f}, Terra {100 * (E.eye_width_median_px[11:18].max() / E.eye_width_median_px[11:18].min() - 1):.1f}")
    for v in SH.index:
        thr = "-" if SH.mouse[v] == "mouse A" else f"{SH.share_lt_mouse_threshold_pct[v]}"
        put("per video", f"video {v} ({SH.mouse[v]}): median opening px; share < threshold / 140 / 160 px %", model,
            f"{SH.opening_median_px[v]:.0f}; {thr} / {SH.share_lt_140px_pct[v]} / {SH.share_lt_160px_pct[v]}")
    s = SH[SH.mouse != "mouse A"].share_lt_mouse_threshold_pct
    s0 = pd.concat([s, pd.Series({0: SH.share_lt_140px_pct[0]})]).sort_index()
    for lab, lo, hi in (("below 2%", -1, 2), ("2 to 20%", 2, 20), ("20% and more", 20, 101), ("55% and more", 55, 101)):
        k = s0[(s0 >= lo) & (s0 < hi)]
        put("per video", f"videos with a share {lab} below the threshold (video 0 at 140 px)", model, " ".join(str(v) for v in k.index) + (f"  [{k.min()}-{k.max()}%]" if len(k) else ""))

T = pd.DataFrame([{"section": s, "quantity": q, **v} for (s, q), v in rows.items()])
T = T[["section", "quantity", "plateau", "after_one_turn"]]
T.to_csv(NEW / "comparison_plateau_vs_loop.csv", index=False)
pd.set_option("display.width", 320); pd.set_option("display.max_rows", 400); pd.set_option("display.max_colwidth", 110)
print(T.fillna("").to_string(index=False))
