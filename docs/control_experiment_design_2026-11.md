# Design draft: active learning against "no active learning + loop", then another backbone and an ensemble

Written 2026-11-28. Local draft for the user and Kaiwen, not pushed. **Nothing here has been run.** It is a design to
approve or change; decisions already taken by the user are marked "decided".

## 1. Basic information

- **Why:** professor and Kaiwen (2026-11-28): DeepLabCut users normally correct a model by active learning (pick
  frames, a person labels them, retrain). Question: with **no active learning at all**, how far does the loop with
  heatmap repair get, compared with the active-learning result? If the gap is small this is the core of a short
  workshop paper (`literature_selftraining_2026-11.md`: no animal-pose paper compares the two).
- **Videos:** one good and one ordinary video with reference value (Kaiwen). Start with these two before anything
  larger.
- **Model configuration:** exactly the original one (ResNet-50, 120 epochs, batch 2, same augmentation;
  `scripts/scale_step.py:38-39, 213-220`). Only the thing under test changes in each part.
- **Metric and error line:** frame error = RMSE over the labeled points / eye width; wrong above 14 % of the eye
  width. Same as the page.
- **No temporal smoothing** anywhere (Kaiwen's rule).

## 2. Which videos can be used

The control starts from the first 20 labels of the video. On a video whose active learning already stopped at 20
labels (videos 1, 2, 3, 5, 6, 8, 13) or at 0 (videos 7, 12) the two arms are the same model, so only videos whose
plateau is at 40 labels or more can show a difference:

| Video | Labels at plateau | Plateau error (median, px) | Starting model: flagged share (fitting + PCA) | Blind frames |
|---|---|---|---|---|
| 17 | 40 | 4.47 | 1.39 % | no |
| 16 | 40 | 7.15 | 0.67 % | no |
| 9 | 80 | 8.20 | 1.75 % | no |
| 11 | 40 | 8.86 | 4.02 % | no |
| 15 | 40 | 9.73 | 7.67 % | yes |
| 14 | 60 | 10.30 | 2.95 % | no |
| 10 | 40 | 10.32 | 2.70 % | no |
| 0 | 60 | 12.04 | 1.22 % | no |
| 18 | 40 | 12.38 | 6.60 % | no |
| 4 | 40 | 15.01 (poor image quality) | 3.67 % | no |

Proposal: **video 17 as the good one; video 15 or video 9 as the ordinary one.** Video 15 has blind frames (most
check material, and the stop rule applies). Video 9 had the most active learning (80 labels), so the two arms differ
most. The user chooses.

The 20-label models of these videos already exist with their whole-video predictions (shuffles 1811, 1611, 1011;
`<video>/training-data/predictions_step01`), so the control needs no new starting model.

## 3. Part 1: active learning against no active learning

| | Arm A (existing) | Arm B (control) |
|---|---|---|
| Human labels of this video | 20 + active-learning batches up to the plateau (40 or 80) | the first 20 only |
| Labels of earlier videos in the training set | yes | yes, the same (decided) |
| Starting model of the loop | plateau model | the 20-label model, i.e. step 1 of the same active learning (decided) |
| Finders | fitting + PCA | fitting + PCA |
| PCA fitted on | the video's labels up to the plateau | the video's 20 labels (decided); multiple 3.93 unchanged |
| Repair and acceptance | second heatmap peak; label-range two-step acceptance | the same |
| Acceptance ranges | truth frames | truth frames of the **other 18 videos** (leave-one-video-out version, which gave the same truth-frame outcome before; `results/flag_and_repair/README.md`) |
| Turns | 3, already run | 3 |
| Frame selection of the active learning | batch 1 k-means on images, later batches jump + k-means, threshold 3 % of the eye width (`scripts/select_frames.py`) | none |

For a clean comparison arm A should use the leave-one-video-out ranges too. Because the outcome was the same before,
the existing arm-A runs are used as they are and this is stated; if a reviewer asks, arm A can be rerun.

What the acceptance needs (checked in the code on 2026-11-28): the ranges come from the 1,330 truth frames, never from
the active-learning labels, so the acceptance works unchanged without active learning. The parts of the loop that do
read the active-learning labels are the PCA finder, the choice of the starting model (`labels_to_plateau.csv`), the
training set copied from the starting model (with an assertion `own == 20 × step`, `self_training.py:640-665`) and the
number of epochs.

**Code needed (additive, to be approved before writing):** an option of `self_training.py` that names the starting
step of a video instead of reading the plateau step, used by the lookup of the starting model, the PCA labels and the
training set; results written to a separate folder (for example `results/self_training/videoNN/noal_round1`) and
separate shuffle numbers, so no existing result is overwritten.

**Comparisons (all on the same hand-labeled frames):**

1. 20-label model against plateau model: what the active learning bought.
2. Arm B after turn 1 against the 20-label model: what the loop adds without active learning.
3. Arm B after turn 1 (and 2, 3) against the plateau model: can the loop replace the active learning.
4. Arm B after turn 1 against arm A after turn 1: is active learning still worth it when the loop is used.

**Frames for the comparison:** the 70 truth frames of the video, plus the hand-labeled check frames the video already
has (video 17: the 33 frames of its first check set; video 9: 34 frames; video 15: its 34 blind frames and its 24
frames of 5c). The third-round check sets of these three videos are drawn but not labeled yet (28 frames on videos 9
and 15, 25 on video 17). All of them lie at least 31 frames from every training frame as long as arm B keeps the
same reserved bands, which the option above must guarantee. Caveat to state: the check frames were drawn by the flags of arm A's models, so they are enriched for frames
arm A finds hard; the truth frames carry no such bias. Whether to draw and label a fresh set by arm B's flags (about 28
frames per video) is the user's decision.

**Also reported, no labels needed:** flagged share (fitting + PCA) and the control flag (jump) of every model, frames
the model supplied to the training set, machine hours.

**Human cost per arm:** arm A = labels up to the plateau (40 or 80 frames of the video); arm B = 20 frames. The
comparison table states wrong frames next to labeled frames.

**Machine time:** about 3 hours per turn and video (training about 90 minutes, whole-video prediction about 90
minutes): 2 videos × 3 turns ≈ 18 hours, one process at a time.

**Decision rule, fixed before the run (proposal):** on each video, arm B "reaches" arm A when its wrong count on the
comparison frames is within the seed band of arm A's (band = 2 √(p N), p = 9 / 108 as in 5d). With two videos this is
a pilot: the result is reported per video, without a significance claim, and decides only whether the comparison is
worth running on all ten eligible videos.

## 4. Part 2: the same flow with the second-best backbone

- October model selection (`v1_old_pupil_top/model-selection/results/model_selection_summary.csv`): ResNet-50 20.1 px,
  **HRNet-W32 21.1 px**, HRNet-W48 24.7, CSPNeXt-S 35.4, HRNet-W18 47.9 (overall RMSE on 100 test frames).
- Run on the same two videos with HRNet-W32 and nothing else changed: active learning from the first 20 labels, then
  the loop.
- **New labels are needed (user agreed):** the first batch (k-means on images) does not depend on the model, so the
  existing 20 labels are reused. From batch 2 on the frames are chosen by the new model's jumps, so they differ and
  must be labeled: about 20 frames per step, typically 2 to 4 steps until the plateau rule fires, so about 40 to 80
  frames per video.
- **Code needed (additive, to be approved):** the backbone is fixed in two places (`scale_step.py:213`,
  `self_training.py:733`) and in the name of the prediction files (`self_training.py:795`); the minimum distance
  between two heatmap peaks is counted in heatmap cells (`heatmap_signals.py:76`), and HRNet has a finer stride, so
  the same distance in pixels needs a different cell count. To check before the run: the acceptance ranges and the
  fitting threshold do not depend on the backbone; the PCA multiple 3.93 is kept.
- **Machine time (estimate from October):** HRNet-W32 trained about 2.1 times slower than ResNet-50 on CPU, so roughly
  3 hours of training per step instead of 90 minutes. To be measured on the first step.

## 5. Part 3: combining models (ensemble)

- Members: ResNet-50 and HRNet-W32 models of the same video, same labels. With two members mean and median are the
  same number, so a third member is needed for the median to mean anything: a second seed of ResNet-50 (seed 43 exists
  for turn 1 on videos 1, 6, 8, 15; it would have to be trained for the two videos chosen here).
- Combine per keypoint and frame: **mean** and **median** of the predicted positions; also report the spread between
  members as a detector (share of wrong frames it finds at a given flagged share).
- Known from the literature and from our own check: an ensemble does not help where all members are wrong together
  (5c, 108 frames: averaging two seeds gave 29 wrong against 25 and 26, while disagreement found 23 of 25 wrong
  frames). Different backbones are expected to disagree more than different seeds; whether that helps is the question.
- No smoothing over time: the ensemble Kalman smoother of Lightning Pose is not used as a method here (it smooths in
  time); it may appear only as a baseline, clearly marked.

## 6. Baselines for a paper, not in this pilot

Listed in `literature_selftraining_2026-11.md`, section 7: random or k-means labeling at the same label count,
filter-only self-training without repair, same extra training without model frames, semi-supervised Lightning Pose on
the same 20 labels, 5-seed ensemble. They are decided after the pilot.

## 7. Order and what needs the user's word

1. Choose the two videos.
2. Approve the option for the starting step (Part 1 code), then run arm B: about 18 machine hours, no labeling.
3. Decide whether a fresh check set by arm B's flags is labeled (about 56 frames).
4. Approve the backbone switch (Part 2 code), run the HRNet-W32 active learning with labeling, then the loop.
5. Train the third member and compare mean and median (Part 3).

Open from before and not touched here: third-round check frames of videos 9 to 18 (212 frames).
