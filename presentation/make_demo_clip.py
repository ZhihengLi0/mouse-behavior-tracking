#!/usr/bin/env python3
"""Short demo clip for the talk: the eight points and the pupil ellipse drawn on the raw video.

    /Users/lizhiheng/miniforge3/envs/DEEPLABCUT/bin/python make_demo_clip.py

Uses the whole-video prediction of the plateau model that is already on disk (no model is run). The points are
drawn exactly as predicted, frame by frame, with no smoothing. Output: figures/demo_clip.mp4 (H.264, half speed,
kept local: *.mp4 is git-ignored), figures/demo_frame.jpg (one frame with the points, shown if the clip cannot play)
and figures/raw_frame.jpg (the same frame as the camera gives it).
"""
import os
import subprocess

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.join(os.path.dirname(HERE), "v2_new_pupil_top_video_scaling")
UNIT = "16_20251010_Terra_spont_1"
SHUFFLE = 1712                      # plateau model of video 16 (40 labels)
VIDEO = os.path.join(V2, UNIT, UNIT + ".mp4")
H5 = os.path.join(V2, UNIT, "training-data", "predictions_step02",
                  "%sDLC_Resnet50_EyePupilEllipseSep20shuffle%d_snapshot_120.h5" % (UNIT, SHUFFLE))
SECONDS, FPS_IN, FPS_OUT = 8, 60, 30
OUT = os.path.join(HERE, "figures", "demo_clip.mp4")
TMP = os.path.join(HERE, "figures", "_demo_tmp.mp4")
FRAME = os.path.join(HERE, "figures", "demo_frame.jpg")
RED, CYAN, WHITE = (60, 60, 240), (235, 190, 60), (255, 255, 255)      # BGR

d = pd.read_hdf(H5)
d.columns = d.columns.droplevel(0)
P = {k: d[k][["x", "y"]].to_numpy() for k in d.columns.get_level_values(0).unique()}
n = SECONDS * FPS_IN
opening = np.hypot(*(P["eyelid_top"] - P["eyelid_bottom"]).T)
width = np.hypot(*(P["pupil_left"] - P["pupil_right"]).T)
med = np.median(opening)
# a window that has a clear blink near its middle and a pupil that changes size
best, start = -1, 0
for c in np.where(opening < 0.6 * med)[0][::15]:
    s = int(c - n // 2)
    if s < 0 or s + n > len(opening):
        continue
    w = width[s:s + n]
    score = (np.percentile(w, 90) - np.percentile(w, 10)) - 3.0 * np.mean(opening[s:s + n] < 0.6 * med) * 100
    if score > best:
        best, start = score, s
print("window: frames %d to %d (%.1f s into the video)" % (start, start + n - 1, start / FPS_IN))

allpts = np.concatenate([P[k][start:start + n] for k in P])
cx, cy = np.median(allpts, axis=0)
half_w = 1.25 * (np.percentile(allpts[:, 0], 99) - np.percentile(allpts[:, 0], 1)) / 2
half_h = half_w * 9 / 16 * 1.15
x0, x1, y0, y1 = int(cx - half_w), int(cx + half_w), int(cy - half_h), int(cy + half_h)
cap = cv2.VideoCapture(VIDEO)
W_, H_ = int(cap.get(3)), int(cap.get(4))
x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W_, x1), min(H_, y1)
SC = 1.5
size = (int((x1 - x0) * SC) // 2 * 2, int((y1 - y0) * SC) // 2 * 2)
vw = cv2.VideoWriter(TMP, cv2.VideoWriter_fourcc(*"mp4v"), FPS_OUT, size)
cap.set(cv2.CAP_PROP_POS_FRAMES, start)


def pt(a):
    return int(round((a[0] - x0) * SC)), int(round((a[1] - y0) * SC))


for i in range(start, start + n):
    ok, fr = cap.read()
    if not ok:
        break
    im = cv2.resize(fr[y0:y1, x0:x1], size, interpolation=cv2.INTER_CUBIC)
    if i == start + n // 4:
        cv2.imwrite(os.path.join(HERE, "figures", "raw_frame.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 93])
    t, b, l, r = (P[k][i] for k in ("pupil_top", "pupil_bottom", "pupil_left", "pupil_right"))
    c = (t + b + l + r) / 4
    a1, a2 = np.hypot(*(r - l)) / 2, np.hypot(*(b - t)) / 2
    ang = np.degrees(np.arctan2(r[1] - l[1], r[0] - l[0]))
    cv2.ellipse(im, pt(c), (int(a1 * SC), int(a2 * SC)), ang, 0, 360, RED, 2, cv2.LINE_AA)
    for k in ("eye_nasal_corner", "eyelid_top", "eye_temporal_corner", "eyelid_bottom"):
        cv2.circle(im, pt(P[k][i]), 6, CYAN, -1, cv2.LINE_AA); cv2.circle(im, pt(P[k][i]), 6, WHITE, 1, cv2.LINE_AA)
    for k in ("pupil_top", "pupil_bottom", "pupil_left", "pupil_right"):
        cv2.circle(im, pt(P[k][i]), 6, RED, -1, cv2.LINE_AA); cv2.circle(im, pt(P[k][i]), 6, WHITE, 1, cv2.LINE_AA)
    cv2.putText(im, "t = %.2f s   half speed   raw output, no smoothing" % ((i - start) / FPS_IN), (14, size[1] - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2, cv2.LINE_AA)
    vw.write(im)
    if i == start + n // 4:
        cv2.imwrite(FRAME, im, [cv2.IMWRITE_JPEG_QUALITY, 93])
vw.release(); cap.release()
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", TMP, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "25", "-preset", "slow",
                "-movflags", "+faststart", OUT], check=True)
os.remove(TMP)
import json
json.dump({"unit": UNIT, "shuffle": SHUFFLE, "start": int(start), "end": int(start + n), "fps_in": FPS_IN, "fps_out": FPS_OUT},
          open(os.path.join(HERE, "figures", "demo_clip.json"), "w"))
print("wrote", OUT, "%.1f MB" % (os.path.getsize(OUT) / 1e6), "size", size)
