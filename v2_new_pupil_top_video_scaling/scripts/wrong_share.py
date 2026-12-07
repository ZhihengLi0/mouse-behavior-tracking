#!/usr/bin/env python3
"""Share of wrong frames over a whole video, for every model, from one hand-labeled random sample.
Rule fixed on 2026-11-29 (version 2, plan approved by the user that evening); the same rule for every video.

The question: at every stage (starting model, each loop turn, both arms) how many frames of the video are wrong BY THE
EXISTING DEFINITION, labeled once and reused for every model; the same labels also judge the finder flags.

Definition (unchanged, imported, never re-implemented here): a frame is wrong when the RMSE over its human-labeled
points / the video's eye width is above the line 0.14 (second_peak_repair.frame_rmse through blind_test_set.errors,
self_training.LINE, self_training.teacher_eye_width: one eye width per video for every model).

Design: a stratified random sample of the WHOLE video with known inclusion probabilities.
  population   every frame of the video; nothing is left out. (Version 1 left out the frames within 5 frames of a
               human label; on video 17 that band held 139 of the 609 frames flagged at all four stages, so leaving
               it out would bias the share downwards.) Recorded per frame instead: distance to the nearest human
               training label, kept training frame of which arm, inside the bands no turn trains on.
  stages       0 = starting model, 1, 2, 3 = loop turns. A stage flags a frame when the model of ANY arm at that
               stage flags it (fitting or PCA, as that arm's loop saw it). The four stages are treated alike.
  layers       S4   flagged at all four stages
               S23  flagged at two or three stages
               S1   flagged at one stage
               D    never flagged, but two models differ by more than 0.07 eye width (RMS over the 8 points)
               E    the rest: never flagged, predictions stable
  quota        S4 20, S23 14, S1 16, D 8, E 12 per 71,748 frames (video 0: 3); a smaller layer is taken whole.
  random       every frame has one fixed random number u (seed, video). A layer's sample = its frames with the
               smallest u = simple random sampling inside the layer. The quota depends on nothing but this rule.
  later models are scored on the same labeled frames (the labels are positions, the inclusion probabilities do not
               depend on the model). If more detail is wanted, a layer is only ever SPLIT by the new model's flag and
               a small cell is topped up with its next frames in u order; inside every cell the labeled frames stay
               the smallest-u frames, so no label is ever discarded. (Top-up is not implemented yet; `draw` refuses
               to run twice.)
  estimate     W = sum over layers of (layer frames that can be judged / all such frames) * (wrong / judged in the
               layer sample). A sampled frame without any labeled point "cannot be judged": neither right nor
               wrong, its share is reported.
  interval     per layer the two Beta laws behind the Clopper-Pearson limits, drawn and summed over the layers
               (conservative; checked by `simulate`).
  flags        for every model: flagged share, wrong share among its flagged frames (precision), wrong share among
               its unflagged frames, and the range of the recall. Sub-cell sizes are known exactly.
  rules fixed before any label was scored: "a turn has an effect" = pooled over videos the interval of the change
               excludes 0 and the sign test passes (rule of 2026-11-24); "no meaningful change" = the pooled
               interval of the change lies inside +-0.1 percentage point.

    python wrong_share.py cells --video V       -> results/wrong_share/videoNN/cells.csv.gz, cells_summary.csv
    python wrong_share.py draw --video V [--dry-run]
                                                -> sample_key.csv (do not open before labeling), design.json,
                                                   labeling/blind/img5NN.png
    python wrong_share.py score --video V       -> per_frame.csv, wrong_share.csv, changes.csv, flags_eval.csv
    python wrong_share.py verify --video V      truth frames through the same scorer must equal eval.csv
    python wrong_share.py simulate --video V    bias and coverage of the estimate for a known per-frame answer

Reads results only; writes only under results/wrong_share/. Does not start DeepLabCut.
"""
import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blind_test_set as B  # noqa: E402
from scale_step import HERE, ROOT  # noqa: E402
from second_peak_repair import BPS, RES, load  # noqa: E402
from self_training import GUARD, LINE, blind_frames, start_h5, teacher_eye_width, teacher_h5, unit_of  # noqa: E402

OUT = RES / "wrong_share"
ST_A, ST_C = RES / "self_training", RES / "self_training_noal"
LOC_A, LOC_C = ROOT / "local_data" / "self_training", ROOT / "local_data" / "self_training_noal"
VERSION = 2
STAGES = (0, 1, 2, 3)
LAYERS = {"S4": "flagged at all four stages", "S23": "flagged at two or three stages", "S1": "flagged at one stage",
          "D": "never flagged, two models more than 0.07 eye width apart", "E": "never flagged, predictions stable"}
QUOTA = {"S4": 20, "S23": 14, "S1": 16, "D": 8}
E_FULL, FULL_FRAMES, E_MIN = 12, 71748, 3     # layer E: 12 frames per 71,748 frames of video, at least 3
MOVE = 0.07                                   # half the line
HUMAN_BAND = 5
FIRST_NAME, SEED, DRAWS = 501, 20261129, 20000
CONTROL_VIDEOS = (17, 15, 9, 16, 11, 14, 10, 18, 4, 0)     # videos with a control arm: drawn only when it has all four stages


def vdir(v):
    return OUT / f"video{v:02d}"


def quota_of(n):
    return {**QUOTA, "E": max(E_MIN, int(round(n * E_FULL / FULL_FRAMES)))}


def rule_of(n):
    return {"version": VERSION, "seed": SEED, "population": "every frame of the video", "stages": list(STAGES),
            "layers": LAYERS, "quota": quota_of(n), "move": MOVE, "line": float(LINE)}


def models_of(v):
    """{name: (arm, stage, prediction h5, per-frame flags or None)} for every model whose whole-video prediction is on disk."""
    m = {}

    def flags(p, col=None):
        if not Path(p).exists():
            return None
        F = pd.read_csv(p)
        return F[col].to_numpy(bool) if col else (F.fit_flag | F.pca_flag).to_numpy(bool)

    m["teacher"] = ("A", 0, Path(teacher_h5(v)), flags(ST_A / f"video{v:02d}" / "repair_formal" / "frames_all.csv.gz", "flag"))   # as the loop saw them
    for r in (1, 2, 3):
        h = sorted((LOC_A / f"video{v:02d}" / f"round{r}_formal" / "predictions").glob("*.h5"))
        if h:
            m[f"round{r}_formal"] = ("A", r, h[-1], flags(ST_A / f"video{v:02d}" / f"round{r}_formal" / "flags.csv.gz"))
    if (ST_C / f"video{v:02d}" / "round0_noal" / "flags.csv.gz").exists():
        m["round0_noal"] = ("C", 0, Path(start_h5(v, "noal")), flags(ST_C / f"video{v:02d}" / "round0_noal" / "flags.csv.gz"))
        for r in (1, 2, 3):
            h = sorted((LOC_C / f"video{v:02d}" / f"round{r}_noal" / "predictions").glob("*.h5"))
            f = ST_C / f"video{v:02d}" / f"round{r}_noal" / "flags.csv.gz"
            if h and f.exists():
                m[f"round{r}_noal"] = ("C", r, h[-1], flags(f))
    return m


def human_training_labels(v):
    """Frames a human labeled for training or model selection in this video: every active-learning batch and val20."""
    val = [int(Path(p).stem[3:]) for p in glob.glob(str(HERE / unit_of(v) / "training-data" / "labels" / "val20" / "img*.png"))]
    return sorted(set(B.label_frames(v)) | set(val))


def training_frames(v, root, pat):
    fr = []
    for f in sorted((root / f"video{v:02d}").glob(pat)):
        K = pd.read_csv(f, usecols=["frame", "kept"])
        fr += K[K.kept].frame.astype(int).tolist()
    return sorted(set(fr))


def nearest(n, frames):
    fr = np.array(sorted(frames))
    if not len(fr):
        return np.full(n, -1)
    x = np.arange(n)
    pos = np.searchsorted(fr, x)
    lo, hi = fr[np.clip(pos - 1, 0, len(fr) - 1)], fr[np.clip(pos, 0, len(fr) - 1)]
    return np.minimum(np.abs(x - lo), np.abs(hi - x))


def cells(v, seed):
    rr, dt, P, H, truth, fwd, sig = load(v)
    n, Wm = len(dt), teacher_eye_width(dt)
    M = models_of(v)
    arms = sorted({x[0] for x in M.values()})
    for arm in arms:
        have = sorted(x[1] for x in M.values() if x[0] == arm and x[3] is not None)
        assert have == list(STAGES), f"video {v}: arm {arm} has per-frame flags for stages {have}, all of {STAGES} are needed"
    assert v not in CONTROL_VIDEOS or "C" in arms, f"video {v} has a control arm that is not finished: wait for its three turns"
    D = pd.DataFrame({"frame": np.arange(n)})
    S = np.zeros((n, len(STAGES)), bool)
    XY = {}
    for k, (arm, r, h5, fl) in M.items():
        assert len(fl) == n, (k, len(fl), n)
        D[f"flag_{k}"] = fl
        S[:, r] |= fl
        c = B.coords_of(h5)
        XY[k] = np.stack([c[b] for b in BPS], 1)                 # (n, 8, 2)
        assert len(XY[k]) == n, (k, len(XY[k]), n)
    apart = np.zeros(n)
    names = list(M)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d = np.sqrt(np.mean(np.sum((XY[names[i]] - XY[names[j]]) ** 2, axis=2), axis=1)) / Wm
            apart = np.fmax(apart, np.where(np.isfinite(d), d, np.inf))
    k = S.sum(1)
    D["stages_flagged"] = k
    D["apart"] = np.round(np.where(np.isfinite(apart), apart, 9.0), 5)
    D["layer"] = np.where(k == len(STAGES), "S4", np.where(k >= 2, "S23", np.where(k == 1, "S1", np.where(apart > MOVE, "D", "E"))))
    D["u"] = np.random.default_rng([seed, v]).random(n)
    D["never_trained"] = B.band(n, truth.index.astype(int).to_numpy(), GUARD) | B.band(n, blind_frames(v), GUARD)
    tA = training_frames(v, ST_A, "pseudo_formal*/pseudo_frames.csv")
    tC = training_frames(v, ST_C, "pseudo_noal*/pseudo_frames.csv")
    D["train_A"], D["train_C"] = np.isin(D.frame, tA), np.isin(D.frame, tC)
    D["train_distance"] = nearest(n, set(tA) | set(tC))
    D["human_label_distance"] = nearest(n, human_training_labels(v))
    out = vdir(v)
    out.mkdir(parents=True, exist_ok=True)
    D.to_csv(out / "cells.csv.gz", index=False, float_format="%.6f")
    D["near_human_label"] = D.human_label_distance <= HUMAN_BAND
    T = D.groupby("layer").agg(frames=("frame", "size"), never_trained=("never_trained", "sum"), train_A=("train_A", "sum"), train_C=("train_C", "sum"),
                               near_human_label=("near_human_label", "sum")).reindex(list(LAYERS)).fillna(0).astype(int)
    T["share_pct"] = (100 * T.frames / n).round(3)
    T.insert(0, "meaning", [LAYERS[c] for c in T.index])
    T["quota"] = [min(quota_of(n)[c], int(T.frames[c])) for c in T.index]
    T.loc["all"] = ["", n, int(D.never_trained.sum()), int(D.train_A.sum()), int(D.train_C.sum()), int(D.near_human_label.sum()), 100.0, int(T.quota.sum())]
    T.insert(0, "video", v)
    T["models"], T["eye_width_px"], T["seed"] = " ".join(M), round(Wm, 1), seed
    T.to_csv(out / "cells_summary.csv")
    pd.set_option("display.width", 250)
    print(f"video {v}: {n} frames; arms {arms}; stages from {', '.join(M)}")
    print(T[["frames", "share_pct", "quota", "never_trained", "train_A", "train_C", "near_human_label"]].to_string())


def wanted(D):
    q = quota_of(len(D))
    return {c: D[D.layer == c].sort_values("u").head(q[c]).frame.astype(int).tolist() for c in LAYERS}


def digest(frames):
    return hashlib.sha1(",".join(str(f) for f in sorted(frames)).encode()).hexdigest()[:12]


def draw(v, seed, dry):
    out = vdir(v)
    D = pd.read_csv(out / "cells.csv.gz")
    keyf = out / "sample_key.csv"
    want = wanted(D)
    frames = [f for c in LAYERS for f in want[c]]
    line = ", ".join(f"{c} {len(want[c])} of {int((D.layer == c).sum())}" for c in LAYERS)
    if dry:
        print(f"video {v}: {len(frames)} frames ({line}); digest {digest(frames)}")
        return
    if keyf.exists():
        raise SystemExit(f"video {v} is already drawn ({keyf}); adding frames for a new model is a separate, not yet written step")
    names = np.random.default_rng([seed, v, 1]).permutation(len(frames))
    key = pd.DataFrame({"blind_name": [f"img{FIRST_NAME + int(i):03d}.png" for i in names], "frame": frames}).sort_values("blind_name")
    key = key.merge(D[["frame", "layer", "u", "stages_flagged", "never_trained", "train_A", "train_C", "train_distance", "human_label_distance"]], on="frame", how="left")
    key["layer_frames"] = key.layer.map(D.layer.value_counts())
    key["layer_sampled"] = key.layer.map(key.layer.value_counts())
    key["inclusion_prob"] = (key.layer_sampled / key.layer_frames).round(8)
    key["video"] = v
    assert key.frame.is_unique and key.blind_name.is_unique
    ld = out / "labeling" / "blind"
    ld.mkdir(parents=True, exist_ok=True)
    B.write_pngs(v, dict(zip(key.frame.astype(int), key.blind_name)), ld)
    key.to_csv(keyf, index=False)
    J = {"video": v, "frames": int(len(D)), "rule": rule_of(len(D)), "layer_frames": {c: int((D.layer == c).sum()) for c in LAYERS},
         "layer_sampled": {c: len(want[c]) for c in LAYERS}, "models": [c[5:] for c in D.columns if c.startswith("flag_")], "digest": digest(frames)}
    (out / "design.json").write_text(json.dumps(J, indent=1))
    print(f"video {v}: {len(key)} frames drawn ({line}); digest {digest(frames)}")
    print(f"PNGs in {ld}; key in {keyf} (do not open it before labeling)")


def check_design(v, D, key):
    """The stored rule must be the rule in this file, and the key must be the smallest-u frames of every layer."""
    J = json.loads((vdir(v) / "design.json").read_text())
    if J["rule"] != json.loads(json.dumps(rule_of(len(D)))):
        raise SystemExit(f"video {v}: the rule in design.json differs from the rule in this script; nothing is scored")
    want = wanted(D)
    for c in LAYERS:
        got = sorted(key[key.layer == c].frame.astype(int))
        if got != sorted(want[c]):
            raise SystemExit(f"video {v}: layer {c} of the key is not the smallest-u sample of the current layers (models changed after the draw?)")
    return want


def read_labels(v):
    """One row per frame of the key; a frame without any labeled point has labeled_points = 0 (cannot be judged)."""
    out = vdir(v)
    key = pd.read_csv(out / "sample_key.csv")
    csv = sorted(glob.glob(str(out / "labeling" / "blind" / "CollectedData_*.csv")))
    if not csv:
        raise SystemExit(f"no CollectedData csv in {out / 'labeling' / 'blind'}: label first")
    df = pd.read_csv(csv[-1], header=[0, 1, 2], index_col=[0, 1, 2])
    sc = df.columns.get_level_values(0)[0]
    saved = {Path(i[-1] if isinstance(i, tuple) else i).name: row for i, row in df.iterrows()}
    rows = []
    for nm, f in zip(key.blind_name, key.frame.astype(int)):
        r = {"blind_name": nm, "frame": f}
        for b in BPS:
            r[f"human_{b}_x"] = float(saved[nm][(sc, b, "x")]) if nm in saved else np.nan
            r[f"human_{b}_y"] = float(saved[nm][(sc, b, "y")]) if nm in saved else np.nan
        rows.append(r)
    L = pd.DataFrame(rows).set_index("frame")
    L["labeled_points"] = sum(np.isfinite(L[f"human_{b}_x"]).astype(int) for b in BPS)
    return L, key


def interval(Wh, x, n, rng):
    """95 % interval of sum Wh * p_h. Per layer the lower limit is drawn from Beta(x, n - x + 1) (0 when x = 0) and the
    upper limit from Beta(x + 1, n - x) (1 when x = n; a layer without a judged frame is 0 to 1), the two Beta laws
    behind the Clopper-Pearson limits, and the draws are summed over the layers. An equal-tailed Jeffreys law covered
    the known answer in only 36 to 79 % of the repeats (simulate, 2026-11-29)."""
    Wh, x, n = (np.asarray(a, float) for a in (Wh, x, n))
    lo = np.where(x > 0, rng.beta(np.maximum(x, 1e-9), n - x + 1, size=(DRAWS, len(x))), 0.0)
    hi = np.where(x < n, rng.beta(x + 1, np.maximum(n - x, 1e-9), size=(DRAWS, len(x))), 1.0)
    return float(np.quantile((lo * Wh).sum(1), 0.025)), float(np.quantile((hi * Wh).sum(1), 0.975)), lo, hi


def core(N, n, j, x, rng):
    """N frames of the part per layer, n sampled, j of them judged, x of them wrong -> estimate, interval, weights."""
    N, n, j, x = (np.asarray(a, float) for a in (N, n, j, x))
    q = np.divide(j, n, out=np.ones_like(j), where=n > 0)       # judged share of the layer (1 where nothing was sampled)
    Wt = N * q
    Wh = Wt / Wt.sum() if Wt.sum() > 0 else np.zeros_like(Wt)
    has = j > 0
    est = float(np.sum(Wh[has] * x[has] / j[has]) / Wh[has].sum()) if has.any() and Wh[has].sum() > 0 else np.nan
    lo, hi, dlo, dhi = interval(Wh, x, j, rng)
    return est, lo, hi, Wh, dlo, dhi


def tally(D, want, judged, wrong, dom):
    """Per layer, inside the part `dom` (boolean over the frames): frames, sampled, judged, wrong."""
    lay = D.layer.to_numpy()
    N, n, j, x = [], [], [], []
    for c in LAYERS:
        fr = [f for f in want[c] if dom[f]]
        fj = [f for f in fr if f in judged]
        N.append(int(((lay == c) & dom).sum())); n.append(len(fr)); j.append(len(fj)); x.append(int(sum(bool(wrong[f]) for f in fj)))
    return N, n, j, x


def row_of(D, want, judged, wrong, dom, rng):
    N, n, j, x = tally(D, want, judged, wrong, dom)
    est, lo, hi, Wh, _, _ = core(N, n, j, x, rng)
    pct = lambda a: round(100 * a, 3) if np.isfinite(a) else np.nan
    return {"frames": int(sum(N)), "sampled": int(sum(n)), "judged": int(sum(j)), "cannot_judge": int(sum(n) - sum(j)), "wrong_in_sample": int(sum(x)),
            "wrong_share_pct": pct(est), "lo_pct": pct(lo), "hi_pct": pct(hi),
            "layers_without_judged_sample": " ".join(c for c, k, W in zip(LAYERS, j, N) if k == 0 and W > 0),
            "by_layer": "; ".join(f"{c} {a}/{b} of {W}" for c, a, b, W in zip(LAYERS, x, j, N))}


def changes(D, want, judged, Wr, pairs, dom, rng):
    """Paired change between two models on the same frames: fixed (wrong -> right), broken (right -> wrong), still wrong.
    Intervals as in `interval`; the net change takes the lower draws of broken minus the upper draws of fixed and the
    reverse (conservative)."""
    rows = []
    pct = lambda a: round(100 * float(a), 3)
    for a, b in pairs:
        if a not in Wr or b not in Wr:
            continue
        r = {"from": a, "to": b}
        keep = {}
        for nm, w in (("fixed", {f: Wr[a][f] and not Wr[b][f] for f in judged}), ("broken", {f: (not Wr[a][f]) and Wr[b][f] for f in judged}),
                      ("still_wrong", {f: Wr[a][f] and Wr[b][f] for f in judged})):
            N, n, j, x = tally(D, want, judged, w, dom)
            est, lo, hi, Wh, dlo, dhi = core(N, n, j, x, rng)
            keep[nm] = (est, Wh, dlo, dhi)
            r[f"{nm}_frames"], r[f"{nm}_pct"], r[f"{nm}_lo"], r[f"{nm}_hi"] = int(sum(x)), pct(est), pct(lo), pct(hi)
        (ef, Wh, flo, fhi), (eb, _, blo, bhi) = keep["fixed"], keep["broken"]
        r["judged"] = int(sum(j))
        r["change_pct"] = pct(eb - ef)
        r["change_lo"], r["change_hi"] = pct(np.quantile(((blo - fhi) * Wh).sum(1), 0.025)), pct(np.quantile(((bhi - flo) * Wh).sum(1), 0.975))
        rows.append(r)
    return pd.DataFrame(rows)


def score(v, write=True):
    out = vdir(v)
    D = pd.read_csv(out / "cells.csv.gz")
    assert (D.frame.to_numpy() == np.arange(len(D))).all()
    L, key = read_labels(v)
    want = check_design(v, D, key)
    L["stratum"], L["weight"] = key.set_index("frame").layer.reindex(L.index).to_numpy(), np.nan
    M = models_of(v)
    Lp = L[L.labeled_points > 0]
    if Lp.empty:
        raise SystemExit("no frame with a labeled point yet")
    E, Wm = B.errors(v, Lp, {k: x[2] for k, x in M.items()})
    E["wrong"] = E.error > LINE                                 # the existing definition, the existing line
    judged = set(int(f) for f in Lp.index)
    Wr = {m: {int(f): bool(w) for f, w in zip(Em.frame, Em.wrong)} for m, Em in E.groupby("model", sort=False)}
    rng = np.random.default_rng(SEED)
    lay = D.layer.to_numpy()
    whole = np.ones(len(D), bool)
    parts = {"whole video": whole, "never trained on (bands)": D.never_trained.to_numpy(bool),
             f"more than {HUMAN_BAND} frames from a human training label": (D.human_label_distance > HUMAN_BAND).to_numpy() | (D.human_label_distance < 0).to_numpy(),
             "layers S4 to D (flagged at some stage, or models apart)": lay != "E", "layer E (never flagged, stable)": lay == "E"}
    R = []
    for m in M:
        for nm, dom in parts.items():
            R.append({"video": v, "model": m, "arm": M[m][0], "stage": M[m][1], "part": nm, **row_of(D, want, judged, Wr[m], dom, rng)})
    R = pd.DataFrame(R)
    order = sorted(M, key=lambda k: (M[k][0], M[k][1]))
    pairs = [(a, b) for a in order for b in order if M[a][0] == M[b][0] and M[b][1] == M[a][1] + 1]
    pairs += [(a, b) for a in order for b in order if M[a][0] == M[b][0] and M[a][1] == 0 and M[b][1] > 1]
    C = []
    for nm in ("whole video", "layers S4 to D (flagged at some stage, or models apart)"):
        T = changes(D, want, judged, Wr, pairs, parts[nm], rng)
        T.insert(0, "part", nm)
        C.append(T)
    C = pd.concat(C, ignore_index=True)
    C.insert(0, "video", v)
    F = []
    for m in M:
        fl = D[f"flag_{m}"].to_numpy(bool)
        a, b = row_of(D, want, judged, Wr[m], fl, rng), row_of(D, want, judged, Wr[m], ~fl, rng)
        s = float(fl.mean())
        wf, wu = [s * a[k] for k in ("wrong_share_pct", "lo_pct", "hi_pct")], [(1 - s) * b[k] for k in ("wrong_share_pct", "lo_pct", "hi_pct")]
        rec = lambda p, q: round(100 * p / (p + q), 1) if np.isfinite(p + q) and p + q > 0 else np.nan
        F.append({"video": v, "model": m, "arm": M[m][0], "stage": M[m][1], "flagged_pct": round(100 * s, 3),
                  "flagged_judged": a["judged"], "flagged_wrong": a["wrong_in_sample"], "precision_pct": a["wrong_share_pct"], "precision_lo": a["lo_pct"], "precision_hi": a["hi_pct"],
                  "unflagged_judged": b["judged"], "unflagged_wrong": b["wrong_in_sample"], "wrong_among_unflagged_pct": b["wrong_share_pct"], "unflagged_lo": b["lo_pct"], "unflagged_hi": b["hi_pct"],
                  "wrong_and_flagged_pct_of_video": round(wf[0], 3), "wrong_and_unflagged_pct_of_video": round(wu[0], 3),
                  "recall_pct": rec(wf[0], wu[0]), "recall_lo": rec(wf[1], wu[2]), "recall_hi": rec(wf[2], wu[1]),
                  "flagged_layers_without_judged_sample": a["layers_without_judged_sample"]})
    F = pd.DataFrame(F)
    if write:
        E.merge(D[["frame", "layer", "never_trained", "train_A", "train_C", "train_distance", "human_label_distance"]], on="frame", how="left").round(5).to_csv(out / "per_frame.csv", index=False)
        R.to_csv(out / "wrong_share.csv", index=False)
        C.to_csv(out / "changes.csv", index=False)
        F.to_csv(out / "flags_eval.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"video {v}: {len(L)} frames in the key, {int((L.labeled_points == 0).sum())} without a point (cannot be judged); eye width {Wm:.1f} px; line {LINE}")
    print(R[R.part == "whole video"][["model", "judged", "wrong_in_sample", "wrong_share_pct", "lo_pct", "hi_pct", "by_layer"]].to_string(index=False))
    print(R[R.part.str.startswith("layers S4")][["model", "wrong_share_pct", "lo_pct", "hi_pct"]].to_string(index=False))
    print(C[C.part != "whole video"][["from", "to", "fixed_pct", "broken_pct", "still_wrong_pct", "change_pct", "change_lo", "change_hi"]].to_string(index=False))
    print(F[["model", "flagged_pct", "precision_pct", "precision_lo", "precision_hi", "wrong_among_unflagged_pct", "unflagged_hi", "recall_pct", "recall_lo", "recall_hi"]].to_string(index=False))
    return R, C, F


def verify(v):
    """The truth frames through the scorer used here must give the wrong-frame count stored in each model's eval.csv."""
    rr, dt, P, H, truth, fwd, sig = load(v)
    L = truth.copy()
    L["blind_name"], L["stratum"], L["weight"] = "", "truth", np.nan
    L["labeled_points"] = sum(np.isfinite(L[f"human_{b}_x"]).astype(int) for b in BPS)
    M = models_of(v)
    E, _ = B.errors(v, L, {k: x[2] for k, x in M.items()})
    bad = 0
    for k, x in M.items():
        got = int((E[E.model == k].error > LINE).sum())
        f = (ST_A if x[0] == "A" else ST_C) / f"video{v:02d}" / k / "eval.csv"
        exp = int(pd.read_csv(f).iloc[0].wrong_frames) if f.exists() else None
        ok = exp is None or exp == got
        bad += not ok
        print(f"video {v} {k:14s} wrong truth frames {got}  eval.csv {exp}  {'ok' if ok else 'DIFFERENT'}")
    if bad:
        raise SystemExit("the scorer disagrees with eval.csv")


def simulate(v, reps=1000):
    """Bias and coverage when the per-frame answer is known: 'wrong' := flagged by each model in turn, over the whole
    video and inside the frames flagged by the starting model (a part, as in the flag table)."""
    global DRAWS
    DRAWS = 2000
    D = pd.read_csv(vdir(v) / "cells.csv.gz")
    q = quota_of(len(D))
    rng = np.random.default_rng(1)
    lay = D.layer.to_numpy()
    idx = {c: np.flatnonzero(lay == c) for c in LAYERS}
    cols = [c for c in D.columns if c.startswith("flag_")]
    for part, dom in (("whole video", np.ones(len(D), bool)), (f"inside {cols[0]}", D[cols[0]].to_numpy(bool))):
        N = [int(dom[idx[c]].sum()) for c in LAYERS]
        for col in cols:
            y = D[col].to_numpy(bool)
            true = float(y[dom].mean())
            hit, width, ests = 0, [], []
            for _ in range(reps):
                n, x = [], []
                for c in LAYERS:
                    s = rng.choice(idx[c], size=min(q[c], len(idx[c])), replace=False) if len(idx[c]) else np.array([], int)
                    s = s[dom[s]]
                    n.append(len(s)); x.append(int(y[s].sum()))
                est, lo, hi, _, _, _ = core(N, n, n, x, rng)
                hit += lo <= true <= hi
                width.append(hi - lo); ests.append(est)
            print(f"video {v} {part:22s} answer={col:20s} true {100 * true:7.3f} %  mean estimate {100 * float(np.nanmean(ests)):7.3f} %  covered {100 * hit / reps:5.1f} % of {reps}  median width {100 * float(np.median(width)):.2f} points")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cells", "draw", "score", "verify", "simulate"])
    ap.add_argument("--video", type=int, required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--dry-run", action="store_true", help="draw: print the sample sizes and the digest, write nothing")
    ap.add_argument("--no-write", action="store_true", help="score: print only")
    a = ap.parse_args()
    assert a.seed == SEED, "the seed is part of the fixed rule"
    if a.cmd == "cells":
        cells(a.video, a.seed)
    elif a.cmd == "draw":
        draw(a.video, a.seed, a.dry_run)
    elif a.cmd == "score":
        score(a.video, not a.no_write)
    elif a.cmd == "verify":
        verify(a.video)
    else:
        simulate(a.video)


if __name__ == "__main__":
    main()
