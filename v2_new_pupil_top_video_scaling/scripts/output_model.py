"""Which model's whole-video prediction the output analyses read, and where they write (added 2026-12-12).

The analyses of what the lab gets from a video (pupil area, eye opening, whole-video traces: blink_and_area.py,
blink_per_mouse_threshold_px_v2.py, blink_px_validation.py, area_timeseries.py) were written for the model at the
plateau point of each video. The pipeline now ends with one turn of the loop (find, repair, retrain), so the same
analyses are also run on the model after that turn. Only the prediction file and the output folder change; every
formula, constant and frame set stays in the analysis script itself.

    --model plateau   (default) the model at the plateau point: <unit>/training-data/predictions_stepNN/*snapshot*120*.h5,
                      step = max(1, labels_at_plateau // 20); output folder = the script's own folder, as before
    --model loop1     the model after one turn of the loop on that video (self_training.py, experiment 5b / 5d, model
                      name round1_formal): local_data/self_training/videoNN/round1_formal/predictions/*.h5, the raw
                      network output of every frame (no repair applied); output folder =
                      results/outputs_after_loop/<name>/
    --out DIR         write to DIR instead (used to check that the default still gives the committed results)

The loop keeps 60 frames on each side of the 70 truth frames (test50 + val20) out of every training set, so the test
and validation frames are frames the loop1 model never trained on. Its human labels are those of the plateau model:
the batches up to the plateau point.
"""
import argparse
import glob
from pathlib import Path

from scale_step import HERE

MODELS = ("plateau", "loop1")
LOCAL = HERE.parent / "local_data" / "self_training"          # as self_training.LOCAL
AFTER = HERE / "results" / "outputs_after_loop"
LOOP_NAME = "round1_formal"


def parse(default_out, name):
    """(model, output folder) from the command line; the folder is created."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="plateau")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else (Path(default_out) if a.model == "plateau" else AFTER / name)
    out.mkdir(parents=True, exist_ok=True)
    return a.model, out


def plateau_step(labels_at_plateau):
    return max(1, int(labels_at_plateau) // 20)


def prediction(unit, video, step, model):
    """Path of the whole-video prediction (h5) of `model` on a video; `step` is the step of the plateau route."""
    if model == "plateau":
        h = sorted(glob.glob(str(HERE / unit / "training-data" / f"predictions_step{step:02d}" / "*snapshot*120*.h5")))
        return h[-1] if h else None
    h = sorted((LOCAL / f"video{int(video):02d}" / LOOP_NAME / "predictions").glob("*.h5"))
    assert len(h) == 1, (video, h)
    return str(h[0])


def short(model):
    """Short name of the model inside a sentence of a figure title."""
    return "plateau model" if model == "plateau" else "model after one turn of the loop"


def phrase(model, labels_at_plateau=None):
    """How a figure title names the model."""
    n = "" if labels_at_plateau is None else f" ({int(labels_at_plateau)} labels)"
    if model == "plateau":
        return f"model at the plateau point{n}"
    return "model after one turn of the loop" + ("" if labels_at_plateau is None else f" (plateau point: {int(labels_at_plateau)} labels)")
