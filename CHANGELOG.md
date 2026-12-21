# Changelog

Experiment phases for the mouse eye keypoint pipeline. Each version marks a
state where results were audited and published, so a later phase can be
compared against exactly what was known before it.

Only aggregate tables, figures, reports, and code are versioned here. Videos,
frames, labels, model weights, and predictions stay in ignored local
directories.

## Milestones

One row per phase of the project, oldest first. The same table is on the front page (`README.md`); the tables below list every tag.

| phase | tag | state of | what it established |
|---|---|---|---|
| Training recipe | `v0.1.0`, `v0.2.0`, [`v0.3.0`](https://github.com/ZhihengLi0/mouse-behavior-tracking/tree/v0.3.0) | 2026-09-11 | Batch size and network chosen on a rebuilt validation split: batch 2 selected, internal and external scores agree. |
| Active learning on one video, first label standard | `v0.4.0`, `v0.5.0`, [`v0.5.1`](https://github.com/ZhihengLi0/mouse-behavior-tracking/tree/v0.5.1) | 2026-09-18 | The error stays flat through 12 rounds and the three ways of picking frames are tied. One claim was retracted after an audit found a change of the metric formula (`v0.5.1`). |
| New label standard: the pupil as an ellipse | `v0.6.0-pre-cleanup`, `v0.7.0-newstd-corner-v1`, [`v0.9.0-convention2`](https://github.com/ZhihengLi0/mouse-behavior-tracking/tree/v0.9.0-convention2) | 2026-09-26 | The four pupil points are the ends of the pupil ellipse; labeling convention v2; four-point rule for the pupil area; first back-test of every model on every test set. |
| Labels per video: 19 videos of 3 mice | one tag per finished video, last [`v0.9.20-video18-plateau`](https://github.com/ZhihengLi0/mouse-behavior-tracking/tree/v0.9.20-video18-plateau) | 2026-10-12 | Each new video is brought to its plateau with active learning: 0 to 80 own labels per video. Adding videos does not hurt the earlier ones. |
| Report page | [`v1.0.0-labels-per-video-report`](https://github.com/ZhihengLi0/mouse-behavior-tracking/tree/v1.0.0-labels-per-video-report) | 2026-10-23 | Every step of the experiment written up on the project page; accepted at the group meeting of 2026-10-24. |
| Finding wrong frames | [`v1.1.0-wrong-frame-finders`](https://github.com/ZhihengLi0/mouse-behavior-tracking/tree/v1.1.0-wrong-frame-finders) | 2026-10-25 | Every signal and two trained detectors compared on held-out videos; the fitting signal on the pupil points stays the best (AUC 0.850 for frames more than 20 px off, 0.973 for more than 50 px). |
| Automatic repair | [`v1.2.0-automatic-repair`](https://github.com/ZhihengLi0/mouse-behavior-tracking/tree/v1.2.0-automatic-repair) | 2026-10-31 | A wrong frame is a frame whose root-mean-square error over its labeled points is above 0.14 eye width. Two finders (fitting, PCA) each find 23 of 23 wrong truth frames; a flagged point moves to the second peak of its heat map only if the eye shape passes the check. |
| Retraining loop on four videos | [`v1.3.0-retraining-loop`](https://github.com/ZhihengLi0/mouse-behavior-tracking/tree/v1.3.0-retraining-loop) | 2026-11-15 | The model is retrained on its own repaired and ordinary frames and judged on blind hand-labeled frames; every chain stopped by the fixed rule. |
| Final loop on all 19 videos | [`v1.4.0-final-loop-all-videos`](https://github.com/ZhihengLi0/mouse-behavior-tracking/tree/v1.4.0-final-loop-all-videos) | 2026-11-28 | Turn 1 lowers the wrong frames from 266 to 88 of 629 hand-labeled check frames; turn 2 shows no effect (98 to 91 of 601). |
| Controls and extensions | [`v1.5.0-controls-and-extensions`](https://github.com/ZhihengLi0/mouse-behavior-tracking/tree/v1.5.0-controls-and-extensions) | 2026-12-06 | The loop straight from 20 labels against active learning, whole-video estimate of the wrong share, a second network (HRNet-W32), the candidate-pool test for the repair step, literature survey. |
| Talk for the Mitra lab | not tagged yet | in preparation | Deck, speaker script and number checks under `presentation/`. |

Tags are annotated tags on `main`. From `v1.0.0` on, `v1.x.0` marks a finished phase and `v1.x.y` an addition or a correction inside it. The six `v1.x.0` tags were added on 2026-12-19, each on the last commit of its phase.

## Version tags (from v0.6.0 on)

Each tag marks an audited state; `git checkout <tag>` restores the code, README and aggregate results of that moment.
Important changes (a video finished, a protocol or label-convention change, a new analysis) get a tag when they happen.

| tag | date | what it marks |
|---|---|---|
| `v1.5.1-outputs-after-one-turn` | 2026-12-21 | Page steps 10 to 12 (pupil area, eye opening, whole-video traces) now use the model after one turn of the loop, the model the pipeline ends with; only the model changes, the scripts take `--model plateau` or `--model loop1`. Pooled median area error 5.4 % to 5.1 %; old and new side by side in `results/outputs_after_loop/comparison_plateau_vs_loop.csv`. Figures 5-4, 6-1 and 7-1 drawn with a dashed line from the plateau-point model to the next block; Figure 8-1 subtitles corrected to 19 videos. |
| `v1.5.0-controls-and-extensions` | 2026-12-06 | Controls and extensions: the loop straight from 20 labels against active learning (page section 5e), whole-video estimate of the wrong share, a second network (HRNet-W32), the candidate-pool test for the repair step; `docs/` holds the literature survey, the related-work comparison and the design of the control experiment. |
| `v1.4.0-final-loop-all-videos` | 2026-11-28 | Final loop on all 19 videos, judged on hand-labeled frames drawn once per turn: turn 1 lowers the wrong frames from 266 to 88 of 629; turn 2 shows no effect (98 to 91 of 601). Turn 3 was run on every video; its own check frames were still being labeled at this state (the turn-3 model on the turn-2 frames: 91 to 94 of 601). |
| `v1.3.0-retraining-loop` | 2026-11-15 | Retraining loop tested on four videos (experiments 1 to 5 of page section 9.4): the model is retrained on its own repaired and ordinary frames and judged on blind hand-labeled frames; every chain stopped by the fixed rule (`results/self_training/README.md`). |
| `v1.2.0-automatic-repair` | 2026-10-31 | Automatic find and repair on all 19 videos. Errors in units of the eye width; a wrong frame is a frame whose root-mean-square error over its labeled points is above 0.14 eye width. Two finders (fitting, PCA) each find 23 of 23 wrong truth frames. A flagged point moves to the second peak of its heat map only if the eye shape then lies inside the range of the human labels; frames that are not flagged stay untouched, nothing is smoothed over time. |
| `v1.1.0-wrong-frame-finders` | 2026-10-25 | Finding wrong frames without labels: every signal and two trained detectors compared on held-out videos. `fit_pupil` stays the best: AUC 0.850 for frames more than 20 px off and 0.973 for more than 50 px; with 5 % of the frames flagged it finds 35 % of the frames more than 20 px off (`results/error_detector/README.md`). |
| `v1.0.0-labels-per-video-report` | 2026-10-23 | Labels-per-video experiment reported: 19 videos of 3 mice, each brought to its plateau with active learning; every step on the project page, accepted at the group meeting of 2026-10-24, which opened the next phase (find and repair the frames that cannot be trusted). |
| `v0.9.20-video18-plateau` | 2026-10-12 | Video 18 (Terra, 2025-10-08; the last video of the set) finished: plateau at 40 labels, 12.38 px (0 / 20 / 40 / 60 / 80 = 38.24 / 13.13 / 12.38 / 12.27 / 13.96 px; rule fired at 80; closed under the standing rule). All 19 videos are now at their plateau. |
| `v0.9.19-video17-plateau` | 2026-10-11 | Video 17 (Terra, 2025-10-09) finished: plateau at 40 labels, 4.47 px (0 / 20 / 40 / 60 / 80 = 6.38 / 4.75 / 4.47 / 4.89 / 4.50 px; rule fired at 80; closed under the standing rule); batches 1-2 carried, 780 labels into video 18. Video 18 (the last video) started. |
| `v0.9.18-video16-plateau` | 2026-10-10 | Video 16 (Terra, 2025-10-10) finished: plateau at 40 labels, 7.15 px (0 / 20 / 40 / 60 / 80 = 11.35 / 7.72 / 7.15 / 7.26 / 7.78 px; rule fired at 80; user decision); batches 1-2 carried, 740 labels into video 17. Video 17 started. |
| `v0.9.17-video15-plateau` | 2026-10-08 | Video 15 (Terra, 2025-10-13) finished: plateau at 40 labels, 9.73 px (0 / 20 / 40 / 60 / 80 = 10.57 / 11.42 / 9.73 / 9.61 / 10.24 px; rule fired at 80; user decision); batches 1-2 carried, 700 labels into video 16. Video 16 started (frames extracted, pre-labels from model 1612). |
| `v0.9.16-video14-plateau` | 2026-10-07 | Video 14 (Terra, 2025-10-14) finished: plateau at 60 labels, 10.30 px (0 / 20 / 40 / 60 / 80 / 100 = 13.33 / 10.83 / 12.41 / 10.30 / 10.45 / 10.24 px; rule fired at 100; user decision); batches 1-3 carried, 660 labels into video 15. Fewer-labels 5: 10.93 / 10.22, 10: 9.82 / 10.06 px. Video 15 started (val20 / batch01 pre-labeled with model 1513; test50 had been labeled on 2026-10-06 from model-1511 pre-labels, recorded as a deviation). |
| `v0.9.15-video13-plateau` | 2026-10-06 | Video 13 (Terra, 2025-10-15) finished: plateau at 20 labels, 9.43 px (0 / 20 / 40 / 60 = 69.13 / 9.43 / 9.44 / 9.67 px; rule fired at 60; user decision); batch01 carried, 600 labels go into video 14. Also since v0.9.14: blink first-round rule (eyelid distance + failed-eyelid handling, 137-item spot check, `results/blink_eyelid_distance/`), second blind spot check drawn; DLC's fitting detector added to the unreliable-frames check (`results/unreliable_frames/`); page steps 8.1, 10, 12 updated. |
| `v0.9.14-video12-zero-labels` | 2026-10-04 | Video 12 (Terra, 2025-10-16) finished: plateau at 0 labels, 5.13 px (0 / 20 / 40 = 5.13 / 5.77 / 5.84 px; rule fired at 40; the video-11 model already fits); no labels carried, video 13 starts with the same 580 labels. Blink / pupil-area and per-keypoint confidence analyses on all finished videos (`results/blink_and_area/`, `results/keypoint_confidence_error/`); summary page: 12 steps + appendix, English-only version `report/index_en.html`; phase-1 material archived to the lab's Drive |
| `v0.9.13-video11-plateau` | 2026-10-04 | Video 11 (Terra = mouse C, 2025-10-17, first video of a new mouse) finished: plateau at 40 labels, 8.86 px (0 / 20 / 40 / 60 / 80 = 25.96 / 9.24 / 8.86 / 8.77 / 8.65 px; rule fired at 80); 40 labels carried into video 12 (580 in total); fewer-labels study complete for videos 0-11; `keypoint_definitions/` added; summary page reduced to 9 steps with basic information and metric formulas |
| `v0.9.12-video10-plateau` | 2026-10-03 | Video 10 (2025-10-22, v2 line, last Pluto video) finished: plateau at 40 labels, 10.32 px (0 / 20 / 40 / 60 / 80 = 18.13 / 11.83 / 10.32 / 10.49 / 10.76 px; rule fired at 80); 40 labels carried into video 11 (540 in total); fewer-labels study extended to videos 6, 8, 9, 10; summary page (`report/`) rewritten as a plain step-by-step record |
| `v0.9.11-video9-plateau` | 2026-10-01 | Video 9 (2025-10-23, v2 line) finished: plateau at 80 labels, 8.20 px (0 / 20 / 40 / 60 / 80 / 100 / 120 = 23.41 / 10.39 / 8.55 / 8.67 / 8.20 / 9.39 / 8.63 px; rule fired at 120); 80 labels carried into video 10; summary page (`report/`) extended to era 3 |
| `v0.9.10-carry-rule` | 2026-10-01 | Rule fixed for which labels of a finished video go into later training sets: only the labels up to the plateau point (in force since video 4; videos 0-3 carry the 320 labels that existed when the next video started); documented in the READMEs with the per-video table |
| `v0.9.9-terra-into-v2` | 2026-09-30 | v3 folder removed (user decision; its labelling guide v0.2 stays in git history); the 8 Terra videos (mouse C, 2025-10-17 -> 10-08) join v2 as units 11-18, newest first |
| `v0.9.8-video8-plateau` | 2026-09-30 | Video 8 (2025-10-24, v2 line) finished: plateau at 20 labels, 25.34 px (40: 30.03, 60: 33.77; 12-16% of frames > 50 px at every step); labels_to_plateau figure added |
| `v0.9.7-video7-zero-labels` | 2026-09-29 | Video 7 (2025-10-27, v2 line) finished: the plateau rule fires at 0 labels - the video-6 model scores 5.36 px unchanged (20: 5.86, 40: 5.84); first video that needed no labels of its own |
| `v0.9.6-video6-plateau` | 2026-09-29 | Video 6 (2025-10-28, v2 line) finished: plateau at 20 labels, 6.75 px (40: 8.46, 60: 10.68); pupil-definition decision recorded (light band = pupil) |
| `v0.9.5-v3-guide-v0.1` | 2026-09-28 | v3 labelling guide v0.1 (`v3_pupil_vedio_scaling/docs/LABELING_GUIDE.md`): pupil = flat black core, ellipse extremes, anatomy-not-optics principle; AI procedure with numbers + human instructions with 12 figures; written from a continuous read of videos 0-15 |
| `v0.9.4-v3-layout` | 2026-09-28 | Era folders renamed (v1_old_pupil_top, v2_new_pupil_top_video_scaling); v2 units 2/3 renamed to their lab-Drive sessions (2_20251031_Pluto_spont_3, 3_20251031_Pluto_spont_2; the old names pluton2/pluto3 had them swapped); v3_pupil_vedio_scaling started (one Pluto spont_1 video per day, moved from v2) |
| `v0.9.3-fewer-labels` | 2026-09-28 | Fewer-labels study (videos 0-5): 5 labels enough only on videos 3 and 5; 20 labels the smallest batch that worked on every video |
| `v0.9.2-video5-plateau` | 2026-09-27 | Video 5 (2025-10-29, convention v2) finished at 20 labels, 15.85 px (0 labels: 11.90 px median but 12% of frames > 50 px; 40 labels 16.58 px); fewer-labels study (5 / 10 labels, videos 0-5) started |
| `v0.9.1-video4-run2-plateau` | 2026-09-27 | Video 4 run 2 (convention v2) finished: plateau at 40 labels, 15.01 px (run 1 under v1: 140 labels) |
| `v0.9.0-convention2` | 2026-09-26 | Labeling convention v2 (double pupil contour -> left edge); video 4 restarted from 50/20/20 under v2, run 1 archived |
| `v0.8.0-video4-convention1` | 2026-09-26 | Last state under convention v1: video 4 run 1 finished (plateau 140 labels, 14.74 px), video 5 step 1 (5.92 px) |
| `v0.7.7-blink-area-consistency` | 2026-09-25 | Blink / pupil-area consistency across videos: 4-point area better on 7 of 8 test sets; lowest pupil confidence separates human closed-eye frames; area moves with eye opening |
| `v0.7.6-layout-timeseries` | 2026-09-25 | Uniform per-video results layout (`selection_sheets/`, `blink_area_analysis/`) and per-video eye time series |
| `v0.7.5-era3-readme` | 2026-09-24 | Top-level README rewritten for era 3; videos 4 (2025-10-30) and 5 (2025-10-29) added |
| `v0.7.4-pupil-area-4pt` | 2026-09-23 | Pupil-area study: 4-point ellipse rule 3.7% vs 3-point 6.9% area error |
| `v0.7.3-cross-video-backtest` | 2026-09-23 | First cross-video back-test (every model on every frozen test set) |
| `v0.7.2-videos1-3-plateau` | 2026-09-23 | Videos 1-3 (Pluto 2025-10-31) finished, each plateaus at 20 labels |
| `v0.7.1-video0-plateau` | 2026-09-20 | 5-minute video finished under the ellipse standard, plateau at 60 labels |
| `v0.7.0-newstd-corner-v1` | 2026-09-20 | First new-standard video-1 run with the first temporal-corner definition (superseded) |
| `v0.6.0-pre-cleanup` | 2026-09-19 | Snapshot before the 2026-09-19 cleanup (old label standard, 3-point pupil method) |

## v0.2.0 - 2026-09-10 - Architecture screening, and why it has to be redone

Tag: `v0.2.0`

This is the end of the first experimental era and the point at which the
hyperparameter selection restarts on a rebuilt validation set. Everything below
was produced with a 95 training / 5 internal validation split and a 200-epoch
budget.

**Added**

- `results/02_architecture_sweep/`: five bottom-up backbones (HRNet-W18,
  HRNet-W32, HRNet-W48, ResNet-50, CSPNeXt-S) on the identical 95/5 split,
  identical labels, batch 2, 200 epochs, CPU, seed 42, evaluated on the same
  100 final-minute frames. RTMPose-S excluded by design as a top-down model
  with an SSDLite detector.
- `results/03_checkpoint_matrix/`: every architecture evaluated at every
  surviving checkpoint, 25 evaluations, no retraining. Reports four views of
  the same data and claims a ranking only where two error ranges do not
  overlap.
- `scripts/publish_eye_architecture_sweep.py`,
  `scripts/publish_eye_checkpoint_matrix.py`,
  `scripts/run_eye_checkpoint_matrix.sh`.

**Findings that invalidate the architecture ranking**

- Each model was tested at the checkpoint DeepLabCut selects by maximum
  internal mAP over five validation frames. Those five labels carry a slight
  offset, noticed mid-sweep and deliberately left unchanged so the comparison
  variables stayed fixed.
- Checkpoint choice alone moves a single model by up to 16 px, which is larger
  than several architecture gaps. The published one-number-per-architecture
  table was therefore not measuring architecture.
- CSPNeXt-S is not a 70 px model. That figure came from an epoch-10 checkpoint.
  Across epochs 100-200 it sits at 25.8 px and is the most stable backbone
  tested, SD 0.10 px.
- The five-frame rule cost ResNet-50 9.75 px and CSPNeXt-S 44.40 px, but cost
  HRNet-W32 only 0.16 px. HRNet-W32 led the table largely because the selection
  rule happened to suit it.
- On the mean over the five checkpoints every model kept, which selects nothing
  and never reads the validation labels, ResNet-50 (20.47 px, SD 1.72) and
  HRNet-W32 (21.57 px, SD 2.25) are within one standard deviation and cannot be
  separated.
- HRNet-W48 cannot be formally ruled out, because its comparable checkpoint no
  longer exists. Its training was interrupted twice and resuming destroyed the
  best snapshot: DeepLabCut's snapshot manager restarts with no memory of the
  best metric, so the first evaluation after a resume writes a new best; when
  that epoch matched the existing best epoch the manager overwrote the file and
  then deleted it as a stale copy. No later epoch strictly exceeded the previous
  best mAP, so it was never recreated, and the epochs holding the maximum
  internal mAP had already been pruned. Evidence does not suggest it was
  underrated: on the leakage-free mean it is second worst, and in the other
  models the early internally selected checkpoints were usually worse
  externally, sometimes much worse.

**Changed**

- `scripts/train_eye_model.py` refuses to retrain over weights that already
  reached the epoch budget but lost their best snapshot, instead of silently
  discarding finished work. It also subtracts the resume epoch from the epoch
  target, because DeepLabCut treats `epochs` as additional epochs beyond a
  resumed snapshot.
- `scripts/evaluate_eye_test_set.py` accepts `--snapshot-index` so a specific
  numbered snapshot can be evaluated.

**Known limitations carried forward**

- Single run per configuration; only large gaps are resolvable.
- The final-minute 100 frames have been inspected and relabeled during earlier
  debugging, so they are a controlled comparison set rather than a pristine test
  set. Any new video needs a fresh untouched confirmation set.
- Batch 2 was chosen because it had the lowest final-minute error, which used
  the report-only set for a selection decision. This is a known protocol
  deviation, so batch 2 is provisional.
- No backbone produces enough points above likelihood 0.6 for a hard `pcutoff`
  filter, which constrains the `uncertain` outlier detector.

## v0.1.0 - 2026-09-06 - Batch-size sweep

Tag: `v0.1.0`

**Added**

- `results/01_batch_size_sweep/`: HRNet-W32 at batch 1, 2, 4, 8, 16, 200
  epochs, identical 95/5 split, same 100 final-minute frames.
- Restartable sweep runner with an `fcntl` lock, resource watchdog, and status
  script.

**Findings**

- The pre-specified internal rule selected batch 16; the final-minute set was
  best at batch 2. First time the internal and external signals disagreed.
- Minimum internal validation losses span only 5.8% across all five runs while
  external error spans 156%, so the internal signal had no separating power.
- Batch 32 was stopped before epoch 1 because swap reached about 14.5 GiB on a
  16 GiB Mac. No valid result; batch 64 excluded.

## Next phase, not yet released

Hyperparameters are being settled again before the active-learning experiment,
agreed with the advisor:

1. All 100 training-pool labels reviewed, including the five offset validation
   frames.
2. Internal split changes from 95/5 to 80/20 so internal validation can
   separate models.
3. Epoch budget drops from 200 to 100, because validation loss bottoms out near
   epoch 50-75.

Two configuration changes are required for the shorter schedule to stay a valid
experiment:

- Learning-rate milestones scale from `[160, 190]` to `[80, 95]`. Left
  unchanged they never fire in a 100-epoch run, so the model would train at the
  initial rate throughout and never reach its fine-tuning phase.
- `save_epochs` drops from 25 to 10 with raised retention, because the
  surviving checkpoints in v0.2.0 were too coarse to locate a real optimum.

Interrupted runs are restarted from scratch rather than resumed, to avoid the
best-snapshot destruction described above.

## v0.3.0 - 2026-09-11 - Second-era batch sweep: internal and external agree

Tag: `v0.3.0`

First result of the second era (reviewed labels, temporal block 80/20 split,
100 epochs, milestones [80, 95], snapshots every 10 epochs, no-resume policy).

- Internal rule (declared before results): within-run snapshot-best by
  internal mAP; across batches lowest minimum validation loss. It selected
  **batch 2** (0.01107 at epoch 50).
- The reviewed final-minute set, used report-only, independently ranks batch 2
  lowest: 21.07 px overall RMSE, 11.08 px pupil-center RMSE, 375/800 points at
  likelihood >= 0.6 (era-1 best was 59/800).
- **Internal and external agree for the first time**, the direct evidence that
  the rebuilt validation set resolves what the five-frame one could not.
- Best snapshots land mid-training (epochs 90/60/50/50), not at epoch 10-20.
- The rescaled LR milestones fired on schedule (loss drop at epoch 80).
- Published: `results/batch-size-selection/`. Not comparable with v0.1.0.

Architecture comparison at batch 2 started the same morning (shuffles 25-28
plus shuffle 21 reused for HRNet-W32).

## v0.4.0 - 2026-09-12 - Active learning complete: a decisive null result

Tag: `v0.4.0`

Five rounds, three branches (uncertain / jump / fitting), 300 human-reviewed
frames added under the frozen protocol, every point scored once on the
report-only final-minute set.

- Median frame error flat for every branch and round (16.3-17.5 px, inside
  the measured ±2.4 px single-run noise band); no mean finished below the
  17.70 px baseline. The frozen plateau rule fires at round 2 everywhere.
- Detectors statistically indistinguishable; the branch means' excursions
  (up to 48 px) trace to 3-6 blink/occlusion frames - all branches kept
  rediscovering the same 160.5-160.7 s event from different suspicion logics.
- Conclusion delivered by the curves: ~80 consistent labels saturate
  typical-frame accuracy here; the residual budget is label-noise-order floor
  plus ill-posed occluded frames, so the next lever is likelihood-gated
  blink/occlusion handling, not more keypoint labels.
- Operationally: MPS training (9x) plus interleaved human/machine scheduling
  compressed the planned 5-day experiment into ~30 hours; 15/15 label batches
  audited; per-round provenance in active-learning/branches (local).

## v0.5.0 - 2026-09-14

Active learning extension (rounds 6-11) and closure. Round 6, the first
round labeled under the amended blink-eyelid rule, dropped all three branch
medians together (17 -> 14-15 px floor); rounds 7-11 confirmed a second
saturation by pre-registered referee rules, and the experiment closed at
round 11 (cap 12). New units: time-series-analysis (unsupervised error
mining: 120 events, 11.4% of frames, blink signals) and
active-learning/analysis-120frame-spike (the round-2 mean spike autopsied
to 3-5 teleporting frames). Central finding upgraded: labeling standards,
not label count, move the error floor; detector choice never mattered.

## v0.5.1 - 2026-09-18 (correction)

Audit finding: the median-frame-error series mixed two definitions (per-frame
RMSE for rounds 0-5, per-frame mean-abs for rounds 6-11 and production_v1).
The v0.5.0 claims of a round-6 drop, a second saturation, and "labeling
standards move the error floor" are retracted; under one definition the
curve is flat through all 12 rounds. convergence.csv and the figure are
recomputed with both definitions in explicitly named columns. Unaffected:
saturation at ~80 labels, detector equivalence, the 120-frame spike
analysis, time-series/blink/saccade work, the Pluto generalization result.
