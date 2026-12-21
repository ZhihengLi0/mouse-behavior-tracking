# Outputs with the model after one turn of the loop: pupil area, eye opening, whole-video traces

Purpose: the pipeline ends with one turn of the loop (find wrong frames, repair, retrain on the video's own frames),
so the three analyses of what a video gives (pupil area, eye opening / not-open threshold, traces of every frame) are
run again with that model. Only the model changes. Every formula, constant and frame set is the one of the plateau
analysis, because both come from the same scripts (`--model plateau`, the default, and `--model loop1`). Run on
2026-12-12.

## Basic information

| item | value |
|---|---|
| videos | all 19 (0 to 18; mouse A 1, Pluto 10, Terra 8) |
| model | after one turn of the loop on each video (`round1_formal` of `scripts/self_training.py`), starting from the model at the plateau point of that video |
| prediction | `local_data/self_training/videoNN/round1_formal/predictions/*.h5`: every frame, raw network output, no repair, no confidence cut-off, no smoothing |
| truth | the same as in the plateau analysis: 50 frozen test frames per video (area: 940 frames with four labeled pupil points; eyelid distance: 949 frames), 327 blind-judged frames (open / not open) |
| frames kept out of training | the turn keeps 60 frames on each side of every test and validation frame out of its training set |
| label standard | the keypoint definitions of 2026-09-20 |
| scripts | `scripts/output_model.py` (which prediction file, which output folder), `blink_and_area.py`, `blink_per_mouse_threshold_px_v2.py`, `blink_px_validation.py`, `area_timeseries.py`, each with `--model loop1`; `outputs_compare.py` |

## Folders

| folder | content | plateau counterpart |
|---|---|---|
| `blink_and_area/` | area rules on the test frames (part A), closed-eye signals (part B), per-video traces with the closure rule (part C) | `results/blink_and_area/` |
| `blink_eyelid_distance_px/` | per-mouse pixel threshold on the judged frames, share of frames below it per video, example frames, the two checks | `results/blink_eyelid_distance/results/every_mouse/px/` |
| `area_timeseries/` | traces of every frame of every video | `results/area_timeseries/` |
| `plateau_reference/judged_frames_values.csv` | the judged frames with the values the plateau model gives them (written by the threshold script with `--model plateau`); used only by the comparison | |
| `comparison_plateau_vs_loop.csv` | every number the page reports, plateau model and model after one turn side by side | |
| `judged_frames_in_training.csv` | the 327 judged frames with a column saying whether the frame is among the model-labeled frames of the turn's training set | |

## Result

| quantity | plateau model | after one turn |
|---|---|---|
| area, four-point rule, median error on 940 test frames | 5.4% | 5.1% |
| area, three-point rule | 8.4% | 8.6% |
| area, video 4 / video 8 (four-point) | 43.8% / 24.0% | 47.5% / 21.2% |
| judged frames with plausible eyelid points | 289 of 327 | 307 of 327 |
| threshold Pluto (leave-one-video-out range) | 147.5 px (147.5 to 160.5) | 155 px (149.5 to 160) |
| threshold Terra | 150.5 px (143.5 to 154.5) | 153 px (153 to 155.5) |
| accuracy at the threshold, Pluto / Terra | 94.0% / 88.9% | 93.8% / 90.3% |
| accuracy of the plateau thresholds (147.5 / 150.5 px) on the same frames | 94.0% / 88.9% | 93.8% / 88.8% |
| eyelid distance, median difference label vs model, Pluto / Terra | 1.9 / 2.2 px | 1.6 / 2.2 px |
| frames with implausible eyelid points per video | 0.02 to 1.62% | 0.01 to 0.96% |
| closed-eye confidence line 0.527: not-open frames found, open frames misjudged | 42 of 43, 87 of 2328 (3.7%) | 30 of 31, 14 of 2064 (0.7%) |

## What does not carry over one to one

1. The thresholds are derived again with the same method. For Pluto the optimum is flat (accuracy 92.5 to 93.8%
   from 147 to 160 px), so the threshold moves from 147.5 to 155 px with almost no change in accuracy. The share of
   frames below the threshold follows the threshold: video 1 has 9.1% below 147.5 px (plateau model) and 18.2% below
   155 px (model after one turn), while at a fixed 140 px it has 4.9% and 4.7%, and at 160 px 24.1% and 24.6%.
2. The lower row of `opening_distribution_with_verdicts.png` uses the opening that the model after one turn gives to
   the judged frames (the plateau version used the values stored when the frames were sampled).
3. The closed-eye line 0.527 was set with the models before the loop: every label batch was scored by the model of the
   step before it. One model cannot repeat that, so here the line is only checked, on the 2095 frames that are not
   human labels of this model (940 test, 378 validation, 777 frames of the batches after the plateau point). 37 of
   them are in the training set of the turn with the model's own predictions as labels; all 37 are open frames.
4. The 327 judged frames were sampled in strata of the plateau model's opening. 11 of them are in the training set of
   the turn with the model's own predictions as labels; without them the accuracies are 93.6% (Pluto, 157 frames) and
   89.8% (Terra, 128 frames).

## Check that the plateau results are unchanged

With the default `--model plateau` and `--out` pointing to a temporary folder, the four scripts reproduce every table
of the three plateau folders byte for byte (12 csv files compared on 2026-12-12).
