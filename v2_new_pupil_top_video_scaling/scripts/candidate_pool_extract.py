#!/usr/bin/env python3
"""Candidates for the repair candidate pool (candidate_pool.py): runs the plateau model of a video once more on the
flagged labeled frames (results/candidate_pool/frames_to_extract.csv) and stores, per frame and key point,

  the K = 5 highest heatmap peaks      rank 1 = the highest cell; rank r = the highest 3 x 3 local maximum at least
                                       MIN_CELLS (3) cells away from every peak of rank < r. Rank 2 is exactly the
                                       stored second peak (heatmap_signals.heatmap_stats); checked on every frame.
                                       Cells and values only; the pixel position is cell x stride + the per-point
                                       median offset of the video (second_peak_repair.peak2_pixels), as for peak 2.
  the prediction on changed copies     rotation -15, -10, -5, 5, 10, 15 degrees and scale 0.9, 1.1 about the image
  of the frame                         centre (inside what the model was trained with: rotation up to 30 degrees,
                                       scale 0.5 to 1.25), and brightness x 0.8, x 1.2 (NOT a training augmentation:
                                       stored, not part of the candidate); every prediction mapped back to the frame.

No training. Model = the plateau model (the one results/heatmap_signals and repair_formal used); the prediction on
the unchanged frame must equal the stored whole-video prediction within 1 px. Output: results/candidate_pool/
candidates/videoNN.npz. One DeepLabCut process: run it only when nothing else is training or predicting.

    python candidate_pool_extract.py [--videos 17 15] [--device mps]
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heatmap_signals as HS  # noqa: E402
import pupil_trace as pt  # noqa: E402
from second_peak_repair import BPS, RES  # noqa: E402
from self_training import teacher_h5  # noqa: E402

OUT = RES / "candidate_pool"
K = 5
CHANGES = [("rotation", -15.0), ("rotation", -10.0), ("rotation", -5.0), ("rotation", 5.0), ("rotation", 10.0), ("rotation", 15.0),
           ("scale", 0.9), ("scale", 1.1), ("brightness", 0.8), ("brightness", 1.2)]


def top_peaks(H, k=K, min_cells=HS.MIN_CELLS):
    """H (B, P, h, w), negative values already set to 0. Returns cells (B, P, k, 2) as (x, y) and values (B, P, k);
    NaN where no further peak exists."""
    B, P, h, w = H.shape
    lm = H == Fn.max_pool2d(H, 3, stride=1, padding=1)
    yy = torch.arange(h, device=H.device).view(1, 1, h, 1).float()
    xx = torch.arange(w, device=H.device).view(1, 1, 1, w).float()
    val, idx = H.reshape(B, P, -1).max(dim=2)
    free = torch.ones_like(lm)
    cells, vals = [], []
    nan = torch.full_like(val, float("nan"))
    for _ in range(k):
        y, x = (idx // w).float(), (idx % w).float()
        ok = val > 0
        cells.append(torch.stack([torch.where(ok, x, nan), torch.where(ok, y, nan)], dim=2))
        vals.append(torch.where(ok, val, nan))
        d = torch.sqrt((yy - y.view(B, P, 1, 1)) ** 2 + (xx - x.view(B, P, 1, 1)) ** 2)
        free = free & (d >= min_cells)
        val, idx = torch.where(lm & free, H, torch.zeros_like(H)).reshape(B, P, -1).max(dim=2)
    return torch.stack(cells, dim=2).cpu().numpy(), torch.stack(vals, dim=2).cpu().numpy()


def change(im, kind, value):
    """The changed image and the 2 x 3 matrix that maps its pixel coordinates back to the frame."""
    h, w = im.shape[:2]
    if kind == "brightness":
        return np.clip(im.astype(np.float32) * value, 0, 255).astype(np.uint8), np.array([[1.0, 0, 0], [0, 1.0, 0]])
    M = cv2.getRotationMatrix2D((w / 2, h / 2), value if kind == "rotation" else 0.0, value if kind == "scale" else 1.0)
    return cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0), cv2.invertAffineTransform(M)


def video(v, frames, device, batch, folder_name="candidates"):
    unit = HS.unit_of(v)
    shuffle, step, h5 = HS.plateau_shuffle(v)
    assert Path(h5).resolve() == Path(teacher_h5(v)).resolve(), "plateau prediction differs from the one the repair used"
    folder = next(HS.MODELS.glob(f"*shuffle{shuffle}"))
    snap = folder / "train" / "snapshot-120.pt"
    if not snap.exists():
        snap = next((folder / "train").glob("snapshot-best-120.pt"))
    stats, peaks = [], []
    runner, snap = HS.build_runner_at(folder, snap, batch, device, stats, peaks=True)   # the stored statistics again (rank 1 and 2 as stored)
    pred = runner.model.heads["bodypart"].predictor
    inner = pred.forward

    def forward(stride, outputs):
        with torch.no_grad():
            H = outputs["heatmap"]
            if pred.apply_sigmoid:
                H = torch.sigmoid(H)
            peaks.append(top_peaks(H.float().clamp(min=0)))
        return inner(stride, outputs)

    pred.forward = forward
    want = sorted({int(f) for f in frames})
    back = []
    t0 = time.time()

    def gen():
        cap = cv2.VideoCapture(str(HS.HERE / unit / f"{unit}.mp4"))
        ws, i, last = set(want), 0, want[-1]
        while i <= last:
            if not cap.grab():
                break
            if i in ws:
                ok, im = cap.retrieve()
                assert ok
                im = im[..., ::-1].copy()        # RGB, as heatmap_signals.peaks_for_frames feeds the runner
                yield im
                ms = []
                for kind, value in CHANGES:
                    im2, Mi = change(im, kind, value)
                    ms.append(Mi)
                    yield im2
                back.append(ms)
            i += 1
        cap.release()

    out = np.stack([np.asarray(p["bodyparts"])[0, :, :3] for p in runner.inference(images=gen())])
    G = 1 + len(CHANGES)
    assert len(out) == G * len(want) == G * len(back), (len(out), len(want), len(back))
    out = out.reshape(len(want), G, len(BPS), 3)
    cells = np.concatenate([c for c, _ in peaks]).reshape(len(want), G, len(BPS), K, 2)[:, 0]
    vals = np.concatenate([x for _, x in peaks]).reshape(len(want), G, len(BPS), K)[:, 0]
    S = np.concatenate(stats).reshape(len(want), G, len(BPS), -1)[:, 0]
    stride = float(S[0, 0, len(HS.STATS) + 4])
    changed = np.full((len(want), len(CHANGES), len(BPS), 3), np.nan)
    for i in range(len(want)):
        for j in range(len(CHANGES)):
            p = out[i, 1 + j]
            changed[i, j, :, :2] = p[:, :2] @ back[i][j][:, :2].T + back[i][j][:, 2]
            changed[i, j, :, 2] = p[:, 2]

    # checks against what is stored: the prediction, and the cells of peak 1 and peak 2
    d = pt.load(str(h5))
    xy = np.stack([np.c_[d[b]["x"].to_numpy(float)[want], d[b]["y"].to_numpy(float)[want]] for b in BPS], axis=1)
    worst = float(np.nanmax(np.hypot(*(out[:, 0, :, :2] - xy).transpose(2, 0, 1))))
    assert worst < 1.0, f"video {v}: the runner's points differ from the stored prediction by {worst:.2f} px"
    P = pd.read_csv(sorted((RES / "heatmap_signals").glob(f"video{v:02d}_shuffle*_peaks.csv"))[-1]).set_index("frame").loc[want]
    for k, b in enumerate(BPS):
        for r, (cx, cy) in enumerate((("x1c", "y1c"), ("x2c", "y2c"))):
            for j, c in enumerate((cx, cy)):
                assert np.allclose(cells[:, k, r, j], P[f"{b}_{c}"].to_numpy(float), equal_nan=True), f"video {v}: {b} rank {r + 1} cell differs from the stored peaks file"
                assert np.allclose(S[:, k, len(HS.STATS) + 2 * r + j], P[f"{b}_{c}"].to_numpy(float), equal_nan=True), f"video {v}: {b} {c} of heatmap_stats differs from the stored peaks file"
    geo = [j for j, (kind, _) in enumerate(CHANGES) if kind != "brightness"]
    dist = np.hypot(*(changed[:, geo, :, :2] - out[:, None, 0, :, :2]).transpose(3, 0, 1, 2))
    (OUT / folder_name).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / folder_name / f"video{v:02d}.npz", frames=np.array(want), cells=cells, values=vals, stride=stride, prediction=out[:, 0],
                        changed=changed, changes=np.array([f"{k} {x:g}" for k, x in CHANGES]), shuffle=shuffle, snapshot=str(snap))
    print(f"video {v}: shuffle {shuffle}, {len(want)} frames in {(time.time() - t0) / 60:.1f} min; prediction equals the stored one within {worst:.2f} px; "
          f"peak 1 and 2 cells equal the stored ones; a third peak on {100 * np.isfinite(vals[:, :, 2]).mean():.0f} % of the points; "
          f"changed copies, median distance to the unchanged prediction {np.nanmedian(dist):.1f} px (90 % within {np.nanquantile(dist, 0.9):.1f} px)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=int, nargs="*", default=None)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=33)
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames of each video (test)")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    X = pd.read_csv(OUT / "frames_to_extract.csv")
    failed = []
    for v in (a.videos if a.videos else sorted(X.video.unique())):
        f = sorted(X[X.video == v].frame.astype(int))
        if a.limit:
            f = f[: a.limit]
        if not f:
            continue
        if (OUT / "candidates" / f"video{int(v):02d}.npz").exists() and not a.redo and not a.limit:
            print(f"video {v}: done earlier", flush=True)
            continue
        try:
            video(int(v), f, a.device, a.batch, "candidates_test" if a.limit else "candidates")
        except Exception as e:                      # one video failing must not stop the others; nothing is written for it
            failed.append(int(v))
            print(f"video {v}: FAILED: {type(e).__name__}: {e}", flush=True)
    print(f"EXTRACTION DONE; failed videos: {failed if failed else 'none'}", flush=True)


if __name__ == "__main__":
    main()
