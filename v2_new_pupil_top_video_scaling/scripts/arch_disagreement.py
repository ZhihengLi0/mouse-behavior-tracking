#!/usr/bin/env python3
"""ResNet-50 against HRNet-W32 (side item of the candidate-pool plan, 2026-12-04; preliminary, two videos): do the two
network structures go wrong on the same frames, and does the distance between their predictions find wrong frames?

Models: the first active-learning step (20 labels, the same training frames) of videos 17 and 15, ResNet-50 (the
starting model of the no-labeling control, shuffles 1811 / 1611) and HRNet-W32 (shuffles 31811 / 31611); the stored
whole-video predictions, nothing is run. Labeled frames: every hand-labeled frame of the video (candidate_pool.labels).
They are not a random sample of the video (check frames were drawn by strata of other models' flags), so the counts
describe these frames only.
Frame error = second_peak_repair.frame_rmse / the eye width self_training uses for the video (teacher_eye_width of the
plateau prediction), wrong = error > 0.14: the formula of self_training.evaluate.
Disagreement of a frame = the largest distance, over the 8 points, between the two models' predictions / eye width.
Compared with the ResNet-50 model's own flags (fitting or PCA, results/self_training_noal/videoNN/round0_noal/
flags.csv.gz) at the same flagged share of the whole video.

    python arch_disagreement.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import candidate_pool as CP  # noqa: E402
import heatmap_signals as HS  # noqa: E402
import pupil_trace as pt  # noqa: E402
from second_peak_repair import BPS, RES, frame_rmse  # noqa: E402
from self_training import LINE, teacher_eye_width, teacher_h5  # noqa: E402

OUT = RES / "arch_disagreement"
FILES = {17: ("predictions_step01", "predictions_hrnet_w32_step01"), 15: ("predictions_step01", "predictions_hrnet_w32_step01")}


def auc(score, positive):
    """Probability that a positive frame has the larger score (ties count half)."""
    r = pd.Series(score).rank().to_numpy()
    n1, n0 = int(positive.sum()), int((~positive).sum())
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, summ = [], []
    for v, folders in FILES.items():
        unit = HS.unit_of(v)
        d = []
        for f in folders:
            h5 = list((HS.HERE / unit / "training-data" / f).glob("*snapshot_120.h5"))
            assert len(h5) == 1, h5
            d.append(pt.load(str(h5[0])))
        Wm = teacher_eye_width(pt.load(str(teacher_h5(v))))
        xy = [np.stack([np.c_[m[b]["x"].to_numpy(float), m[b]["y"].to_numpy(float)] for b in BPS], axis=1) for m in d]
        n = min(len(xy[0]), len(xy[1]))
        D = np.nanmax(np.hypot(*(xy[0][:n] - xy[1][:n]).transpose(2, 0, 1)), axis=1) / Wm
        F = pd.read_csv(RES / "self_training_noal" / f"video{v:02d}" / "round0_noal" / "flags.csv.gz").set_index("frame")
        flag = (F.fit_flag | F.pca_flag).to_numpy(bool)[:n]
        share = float(flag.mean())
        cut = float(np.nanquantile(D, 1 - share))                 # disagreement line that flags the same share of the video
        L = CP.labels(v)
        for f, hr in L.iterrows():
            e = [frame_rmse({b: xy[m][f, k] for k, b in enumerate(BPS)}, hr) / Wm for m in (0, 1)]
            rows.append({"video": v, "frame": f, "set": hr["set"], "error_resnet50": e[0], "error_hrnet_w32": e[1], "disagreement": D[f], "flag_fit_or_pca_resnet50": bool(flag[f]),
                         "flag_disagreement_same_share": bool(D[f] > cut)})
        g = pd.DataFrame([r for r in rows if r["video"] == v])
        wr, wh = (g.error_resnet50 > LINE).to_numpy(), (g.error_hrnet_w32 > LINE).to_numpy()
        fa, fd = g.flag_fit_or_pca_resnet50.to_numpy(), g.flag_disagreement_same_share.to_numpy()
        summ.append({"video": v, "labeled_frames": len(g), "wrong_resnet50": int(wr.sum()), "wrong_hrnet_w32": int(wh.sum()), "wrong_both": int((wr & wh).sum()),
                     "wrong_resnet50_only": int((wr & ~wh).sum()), "wrong_hrnet_w32_only": int((~wr & wh).sum()),
                     "wrong_both_expected_if_independent": round(float(wr.mean() * wh.mean() * len(g)), 1),
                     "flagged_share_whole_video_pct": round(100 * share, 2), "disagreement_line_eye_widths": round(cut, 4),
                     "resnet50_wrong_found_by_fit_or_pca": int((wr & fa).sum()), "resnet50_wrong_found_by_disagreement": int((wr & fd).sum()), "resnet50_wrong_found_by_either": int((wr & (fa | fd)).sum()),
                     "labeled_flagged_by_fit_or_pca": int(fa.sum()), "labeled_flagged_by_disagreement": int(fd.sum()),
                     "auc_disagreement_for_resnet50_wrong": round(auc(g.disagreement.to_numpy(), wr), 3),
                     "auc_disagreement_for_either_model_wrong": round(auc(g.disagreement.to_numpy(), wr | wh), 3)})
    pd.DataFrame(rows).to_csv(OUT / "frames.csv", index=False, float_format="%.5f")
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "summary.csv", index=False)
    print(S.set_index("video").T.to_string())


if __name__ == "__main__":
    main()
