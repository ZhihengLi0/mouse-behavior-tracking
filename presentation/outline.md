# Outline of the talk

Written by build_pptx.py from the same text as the deck. 17 main slides (20 minutes); slides marked STAR are skipped in the 15-minute version.

Storyline: the lab needs pupil and blink signals that are right frame by frame -> 20 to 40 labels per new video -> find the frames not to trust without labels -> repair with the model's own heat map, accept by shape -> retrain once on the video's own frames -> about 1% of a whole video still wrong -> per-frame traces.

### 1. Title

### 2. What the lab needs
figure: `figures/raw_frame.jpg`
- Wanted for every frame: pupil size, blinks, eye position.
- They are compared with brain signals frame by frame, so we do not smooth over time.
- Question 1: how many frames must a person label?
- Question 2: which frames can we trust?

### 3. Data and the eight points
figure: `figures/keypoints_one.jpg`
- 3 mice, 19 videos, 1.3 million frames; about 20 minutes per video at 60 frames per second.
- Red: four points on the pupil edge. The pupil is treated as an ellipse.
- Blue: the middle of the upper and lower eyelid, and the two eye corners.
- The same written definitions in every video. Corner to corner = eye width, our main unit.

### 4. The pipeline
figure: `figures/pipeline.png`
- First, in orange: active learning. A person labels 20 frames at a time, until the error stops improving.
- Then, in blue: automatic repair. Find, repair, retrain, with no new labels.
- Dashed arrow: we ran three turns, and one is enough. After each turn, a hand-labeled sample checks the result.

### 5. Labels needed per new video
figure: `figures/page_all_view_main.jpg`
- Each block is one video: 20 labels at a time, picked by a jump rule and clustering, until the test error stops improving.
- 16 of 19 videos reach the plateau within 40 labels.

### 6. STAR Do new videos hurt the earlier ones?
figure: `figures/talk_backtest_connected.png`
- Block = the video being added. Line = the video being tested: grey before its labels are added, colour after.
- The lines stay flat. With the last model, 18 of 19 videos are within 20% of the error at their own plateau.
- One model can work for all the videos.

### 7. What counts as a wrong frame
figure: `figures/page_fig_error_line.png`
- Frame error: RMS error of the labeled points, divided by the eye width.
- Wrong frame: error above 14% of the eye width (about 61 px).
- 23 of 1,330 hand-labeled frames are wrong. No frame lies between 12.7% and 15.3%.

### 8. Finding wrong frames without labels
figure: `figures/page_fig_finders_share.png`
- Fitting: a point is far from where its own track predicts it (a jump in time).
- PCA: the eight points do not fit the eye shapes of the labeled frames.
- Both find all 23 wrong frames. Together they flag 4.2% of all frames (fitting + PCA).

### 9. Repair: second heat-map peak, checked by shape
figure: `figures/repair_example.jpg`
- The model gives a heat map for each point. When a point is thrown, the second peak is often at the right place.
- A repair is accepted only if the eye shape is inside the range of the human labels. Otherwise nothing changes.
- 15 of 23 wrong frames repaired. By eye, 149 of 174 repairs are right.

### 10. Retrain on the video's own frames
figure: `figures/loop_training_set.png`
- Into training: every 30th frame that was never flagged, and the repaired frames that pass the shape check.
- About 1,900 frames of the video are added, with no new human label.
- One turn: about 3 hours of computer time per video.

### 11. STAR Which frames carry the gain
figure: `figures/training_sets.png`
- Four videos, 136 blind frames. Repaired frames alone in training are effective: 48 → 15 wrong.
- Frames never flagged alone: 17. Both kinds: 14. Both kinds are effective, so we do not rank them.
- In the pipeline both kinds go into the training set.

### 12. Result on all 19 videos
figure: `figures/check_turn1.png`
- 629 check frames labeled by hand, drawn mostly from flagged frames: wrong frames 266 → 88.
- 18 of 19 videos have fewer wrong frames, none has more.
- On the 1,330 truth frames: 23 wrong before, 8 after.

### 13. How many frames are still wrong
figure: `figures/wrong_share_layers.png`
- Every frame goes into one of five layers; a sample of each layer is labeled by hand (139 frames here).
- Video 15, wrong frames in the whole video: 3.2% at the plateau, 1.2% after one turn of the loop.
- Only 80 frames of the stable layer are checked, so the 95% upper limit is still 6.0%.

### 14. Do more turns help? (1) Wrong frames
figure: `figures/talk_noal_layers.png`
- Left group: 20 labels only (dark grey), then the loop directly (solid). Right group: after active learning (black), then the loop (hatched).
- Turn 1 lowers the wrong frames in both groups, on all 4 videos. Turns 2 and 3: no clear further change.
- All 19 videos: the second turn changes the wrong check frames from 98 to 91 of 601, inside the random-seed noise (about 14 frames).

### 15. STAR Do more turns help? (2) Normal frames
figure: `figures/talk_noal_median.png`
- 20-label model (dark grey) and plateau model (black): close, but less accurate: 0.05 to 0.59 points of the eye width higher on these 4 videos.
- The turns: turn 1 does not change the median error; then it slowly rises: 2.21 → 2.26 → 2.33% of the eye width after turns 1, 2, 3 (mean of the 19 videos; 2.20% before the loop).
- The two parts work together: labels make the points accurate, the repair removes the wrong frames.

### 16. Analyzing the model output, frame by frame
figure: `figures/page_eyets_video16.jpg`
- Pupil area from the four pupil points: median error 5.1% on 940 test frames.
- Eye open or not, frame by frame. Threshold: 35% of the eye width, the same for every mouse. Right on 91% of 307 frames judged by eye.
- Raw traces: every frame, no smoothing. Frames still flagged keep a flag.

### 17. Summary, open questions and next steps
- Labels: 20 to 40 per new video (16 of 19 videos).
- Find: fitting and PCA find all 23 known wrong frames and flag 4.2% of all frames.
- Repair and one turn of retraining: wrong check frames 266 → 88, with no new labels.
- Whole video: 0.3 to 2.9% of frames still wrong after one turn (4 videos checked).
- Pupil area, eye opening, confidence, position.
- About 100 papers: each step builds on a known method. This combination, and a comparison of active learning with automatic repair, we did not find elsewhere.
- Closed-eye frames are not repaired.
- How to estimate the wrong frames of a whole video accurately, with few labels? Now one or two wrong frames can change the result a lot.
- In the repair step: not only the second peak, but several candidate positions (third peak, eye shape), inspired by DeepFly3D. First test, without the eye shape: wrong frames after repair 143 → 108.
- Train different backbones and let them vote (an ensemble): may allow further improvement.
- Put active learning and the repair into one loop: label 20 frames, run one turn of the repair, repeat. Not tested yet.

## Backup

### 18. Backup: index

### 19. Backup: model and settings

### 20. Backup: backbone
figure: `figures/backup_fig_model_selection.jpg`
- Five backbones on the first video: ResNet-50 has the lowest test error and a short training time.

### 21. Backup: how each point is defined
figure: `figures/point_definitions.png`
- Pupil: an ellipse. The four points are the ends of its two axes; hidden parts are completed with the ellipse.
- Corners: where the upper and lower eyelid margins cross, on the outer side of the shadow and of the reflections.
- Eyelid points: midpoints of the margins. Corner-to-corner distance = eye width, the unit of most errors and thresholds.
- A point that cannot be judged is left blank.

### 22. Backup: how the error is computed
figure: `figures/error_example.png`
- Frames: the video's 50 test frames, labeled by hand, never used in training. Example: video 1 at its plateau.
- One point: the distance in pixels between the model and the human label. One frame: the root mean square of the distances of its labeled points (at most 8).
- One video, one model: the median over the test frames. This is the y-axis of the main slide.

### 23. Backup: labels per video and error at the plateau
figure: `figures/labels_to_plateau.png`
- Left: labels of each video at its plateau; 16 of 19 videos need 40 or fewer. Colour = mouse.
- Right: error on the video's test frames before it has its own labels (open circle) and at the plateau (filled dot).

### 24. Backup: a first batch of 5 or 10 labels
figure: `figures/backup_all_view_fewer.jpg`
- 5 or 10 labels cannot replace 20: the result depends on which frames are taken (wide bands).

### 25. Backup: error and confidence of each point
figure: `figures/backup_fig_kp_conf_error.jpg`
- Pupil top is the least accurate point: the eyelid often hides it.
- For every point, lower confidence goes with larger error.

### 26. Backup: all 23 wrong truth frames
figure: `figures/wrong_frames_sheet.jpg`
- Green: human label. Red: model. Yellow line: a point more than 14% of the eye width away.
- In every frame a point has jumped to another structure.
- They are in 7 of the 19 videos.

### 27. Backup: how the finders were chosen (1), all signals
figure: `figures/backup_fig_finders_all_signals.png`
- Each signal's threshold is set to just find all 23 wrong frames. The bar: right frames flagged by mistake; further left is better.
- First: of the three DeepLabCut signals (jump, low confidence, fitting), fitting is by far the best. Then: the PCA is as good.

### 28. Backup: how the finders were chosen (2), why both
figure: `figures/backup_fig_finder_disagreement.png`
- Frames that only one of them flags, judged by eye without knowing which one: 33 of 51 (PCA only) and 3 of 66 (fitting only) are actually wrong.
- Estimate for all videos: fitting alone misses about 2,600 wrong frames, the PCA alone about 1,400. So we take the union.
- Cost of the union: 4.2% of all frames flagged (fitting + PCA), against 3.8% (fitting) and 2.4% (PCA).

### 29. Backup: the PCA with few labels
figure: `figures/backup_fig_pca_vs_labels.png`
- With one fixed threshold (red), a PCA from few labels flags far too many frames.
- So the threshold is relative: 3.9 times the video's own median score (blue). It stays stable from 5 to 80 labels.

### 30. Backup: how the shape check works
- Allowed range of each quantity: from the smallest to the largest value in the 1,330 human-labeled truth frames, made a little wider so that the labels of a video left out still fall inside.
- Two steps: a flagged frame already inside the range is left as it is. Otherwise the points over the threshold are replaced by their second peak, and the repair is kept only if all 20 quantities are then inside the range.

### 31. Backup: acceptance checks compared
figure: `figures/backup_fig_acceptance_by_finder.png`
- Frames: the 1,330 human-labeled truth frames (70 per video, 19 videos). By the labels, 23 are wrong. Fitting flags these 23 and 28 right frames; PCA flags these 23 and 14 right frames.
- x-axis: seven ways to accept a repair (pupil points only). y-axis: number of frames. Repaired and made worse are judged against the human labels. We use the first way: the range of the human labels.

### 32. Backup: repairs checked by eye
figure: `figures/spotcheck_review_talk.png`
- Frames: drawn at random from the whole videos, frames without human labels. At most 10 repaired and 10 still-flagged frames per video, 358 in all, judged by eye. Each bar is one video; the y-axis is the number of frames shown.
- Repaired frames: 149 of 174 right, 19 closer but not right, 4 not better.
- Frames that stay flagged: 101 of 184 are actually wrong.

### 33. Backup: more repair examples
figure: `figures/repair_examples_more.jpg`
- Top: repaired wrong frames (red = model, blue = accepted second peak, green = human label).
- Bottom: wrong frames that stay flagged.

### 34. Backup: three turns of the loop, all 19 videos

### 35. Backup: the hand-labeled frames, three sets

### 36. Backup: how the check frames were drawn
- 15 videos: one draw per video after turn 2, up to 34 frames. The same frames compare the starting model with turn 1, and turn 1 with turn 2.
- Where: places fixed before the loop, with 60 frames on each side kept out of every training set. So each check frame is at least 31 frames from any training frame.
- Inside a layer the frames are spread over the eye shapes, not over time. Frames within 5 frames of a human label are left out.
- Videos 1, 6, 8, 15: for turn 1, 34 frames per video drawn before this loop; for turn 2, 24 to 28 frames per video drawn after turn 2 by the flags of turn 1 and turn 2 (108 in all).

### 37. Backup: how the whole-video sample was drawn
- The 4 stages: starting model and turns 1, 2, 3. Flagged = by fitting or PCA, by the model of either route at that stage. Every frame of the video is in exactly one layer.
- Inside a layer the frames are drawn at random (a smaller layer is taken whole) and labeled once. A label is a position, so the same frames score every model, also the one after turn 1.
- The 70 truth frames are added to their layers: 138 to 140 labeled frames per video. Labeled so far: videos 9, 10, 15, 17.
- Wrong share of the video = sum over the layers of (layer's share of the video) × (wrong among its labeled frames). The 95% interval combines the intervals of the layers.

### 38. Backup: how a closed eye is recognised in the repair
figure: `figures/backup_fig_loop_exp4a.png`
- In the repair, closed = the pupil cannot be seen: mean confidence of the four pupil points below 0.40. These frames are not repaired and never go into training.
- Why not the eyelid distance: when the eyelid points are wrong, an open eye looks closed. On 79 frames judged by eye, the best eyelid line is right on 61%, the confidence line on 92%.
- A half-open eye with a visible pupil is repaired like any other frame. The blink signal (35% of the eye width) is a different question, is the eye open, and uses the final model.

### 39. Backup: which frames go into training, two turns

### 40. Backup: 20 labels and the loop against the plateau, four models
figure: `figures/whole_video.png`
- The main slide with four of its nine models: 20 labels, 20 labels + one turn, plateau, plateau + one turn.
- Videos 9, 10, 15, 17; 138 to 140 hand-labeled frames per video; lines: 95% intervals.

### 41. Backup: moving the 14% line
figure: `figures/backup_fig_remaining_wrong_line_curve.png`
- Left, flagged frames (fitting + PCA): after the loop, a smaller share is above the line, from 10% to 30%.
- Right, frames not flagged: almost none is above the line once it is at 13% or higher.

### 42. Backup: next step, more candidate positions
- 1,959 labeled frames (truth + check frames). 16 videos have fewer wrong frames, 0 have more; 0 right frames pushed over the line.
- The last row is inferred from shape, not measured in the image; whether to use it is not decided.

### 43. Backup: how the four signals are calculated

### 44. Backup: 30 seconds of the traces
figure: `figures/traces.png`
- Left: pupil area, eye opening and horizontal pupil position of video 16, every frame. Right: 30 seconds enlarged, with the 8 s of the clip shaded.
- Dashed line: the threshold of this mouse; below it the eye is not open.

### 45. Backup: pupil area, four points or three
figure: `figures/backup_fig_eye_area.jpg`
- Four points: median error 5.1% on 940 test frames. Three points, without the top: 8.6%.
- Why: with three points, the height is twice the distance from the bottom point to the left-right line, so a small offset of these points counts twice.
- A median filter over time changes the error little: 5.0% (5 frames), 5.1% (31 frames).

### 46. Backup: how the open / not open threshold was chosen
figure: `figures/backup_fig_open_threshold.png`
- One dot is one frame. Step 1: I judged frames by eye, seeing only the image. The line at 35% of the eye width splits the two groups well.
- Step 2: I judged new frames of other videos. The same line is right on 91% of them.
- Both steps together: right on 92% for Pluto, 89% for Terra. Most mistakes are close to the line.

### 47. Backup: related work

### 48. Backup: the estimate with 95% confidence intervals
figure: `figures/page_fig_noal_vs_al_by_layers.png`
- Frames: the hand-labeled sample of each layer, as on slide 13, for 4 videos. The same bars as on the main slide.
- Black line: the 95% confidence interval of the bar, the range where the value for the whole video can be.
- The lines are long: the stable layer is most of the video, and only a few dozen of its frames are checked (the second open question).

### 49. Backup: where the 0.3 to 2.9% comes from
figure: `figures/backup_fig_whole_video_range.png`
- Each bar is one video, calculated as on slide 13: five layers, weighted by their size. Lines: 95% intervals.
- After one turn (pink): lowest 0.3% in video 17, highest 2.9% in video 10. Video 15, the example on slide 13, goes from 3.2 to 1.2%.
- Video 10: 1.3 points of its 2.9% come from 1 wrong frame among 73 checked frames of the stable layer.

### 50. Backup: slide 4, The pipeline

### 51. Backup: slide 5, Labels needed per new video

### 52. Backup: slide 7, What counts as a wrong frame

### 53. Backup: slide 8, Finding wrong frames without labels

### 54. Backup: slide 9, Repair: second heat-map peak, checked by shape

### 55. Backup: slide 10, Retrain on the video's own frames

### 56. Backup: slide 12, Result on all 19 videos

### 57. Backup: slide 13, How many frames are still wrong

### 58. Backup: slide 14, Do more turns help? (1) Wrong frames

### 59. Backup: slide 16, Analyzing the model output, frame by frame

### 60. Backup: slide 17, Summary, open questions and next steps

## Where each number comes from

Every number is computed by `make_figures.py` from a result table and stored in `stats.json`; `build_pptx.py` reads only `stats.json`.
All paths are under `v2_new_pupil_top_video_scaling/results/`.

| stats.json | Used on slide | Source table |
|---|---|---|
| `data` (videos, mice, frames, eye width) | 3, backup settings | `error_tier/eye_width.csv` |
| `labels` (labels at the plateau, error before and at the plateau) | 6, 16, 19 | `labels_to_plateau.csv` |
| `transfer` (last model on every test set) | 7 | `cross_video_matrix.csv`, `labels_to_plateau.csv` |
| `wrong` (line, truth frames, wrong frames, gap) | 8, 9 | `error_tier/tier.csv`, `error_tier/truth_errors.csv` |
| `finders` (found, right frames flagged, flagged share) | 9, 19 | `flag_and_repair/all_videos/finders.csv` |
| `repair` (repaired, checked by eye) | 10, backup | `flag_and_repair/all_videos/full_repair.csv` (run "smallest"), `flag_and_repair/spotcheck_review/spotcheck_review_result.csv` |
| `loop` (check frames, truth frames, verdicts, cost; median error on the truth frames per turn) | 11, 13, 14, 19, backup | `self_training/final_loop_summary.csv`, `self_training/final_loop_cost.csv` |
| `training_sets` (which frames go into training) | 12, backup | `self_training/round2_analysis/summary.csv` |
| `layers_example`, `whole_video` (whole-video share of wrong frames) | 15, 16, 19 | `remaining_wrong/by_layers.csv`, `self_training_noal/noal_vs_al_summary.csv` |
| `area` | 17, backup | `blink_and_area/blink_area_area_methods_all_videos.csv` |
| `blink` | 17, backup | `blink_eyelid_distance/results/every_mouse/px/threshold_per_mouse.csv`, `eyelid_distance_label_vs_model_summary.csv` |
| `traces` | 3, 17 | whole-video prediction of video 16 (plateau model), `16_20251010_Terra_spont_1/training-data/predictions_step02/` |
| `candidate_pool` | 19, backup | `candidate_pool/pool_summary.csv` |
| `two_networks` | backup | `arch_disagreement/summary.csv` |

The facts about other papers on the related-work slide (7 cameras, about 6,000 frames corrected by hand, about 100 papers surveyed)
come from `docs/literature_summary_short_2026-12-04.html`; they are the only numbers not in `stats.json`.

## Fixed wording

- Wrong frame: the root-mean-square error of the labeled points of a frame, divided by the eye width, above 0.14.
- Frames predicted by the model that go into training (no other name for them).
- A flagged share always names its algorithm: (fitting + PCA). The two signals are shown side by side.
- Repaired frames alone in training are effective (48 to 15). The three training sets are close and are not ranked.
- Turn 2: no effect seen. Turn 3: not judged yet.
- Related work: we did not find identical work; a new combination, not a new idea.
- No smoothing over time is a requirement of the lab (comparison with brain signals frame by frame).

## Places where the page and the documents give two numbers

The deck uses the result tables. These places were found while reading everything; the page is not changed here.

1. Eye width: 363 to 497 px (human labels) and 392 to 497 px (predictions) on the page; `eye_width.csv` gives 391.6 to 493.2 px (used here).
2. Check frames of turn 3: labeled on videos 0 to 8 (step 9.4) against "3 of them only" (step 13). The table gives 9 videos (used here).
3. Repairs right by eye: 149 of 174 = 85.6% ("about six of seven") against 87% in the usable-methods document. The deck says 149 of 174.
4. Third mouse (Terra): "9.2 px after 20 labels" in the conclusion against a plateau at 40 labels (8.86 px) in the table. The deck shows only the second mouse (208 to 10 px with 20 labels).
5. Pupil-top shift: about 50 px (header) against 52 px (table). Not used.
6. Total frames: 1,309,478 (tables, used here) against 1.37 million (literature document) and 1,310,718 (October analysis).
7. The README's October numbers (line above 50 px, 32 wrong frames) are older than the page. Not used.
8. Test frames: 949 (step 11) against 940 (step 10). The deck says 940 for the area, as its table does.
9. Closed-eye rule: three different criteria on the page (9.3, experiment 4a, step 11). The deck only says "judged closed".
10. Judged frames: 239 (appendix A2) against 327 (step 11). The deck gives the per-mouse counts of the threshold table (151 and 126).
11. Experiment 5c: 59, 25, 27 after review against 63, 28, 34 before. Not used.
12. Whole-video share of wrong frames: 0.40 / 0.41 / 0.47% (November) against 0.53 / 0.51 / 0.49% (December), two estimators. The deck uses the layer-weighted estimate of `by_layers.csv`.
13. Models trained on mouse A alone, tested on Pluto: 150 to 430 px (page) against 170 to 350 px (README). Not used.
14. Figures 9-36 and 9-37 give 9.08% and 2.55% for the same bar (video 10, plateau + turn 3); one stable frame weighs 1/12 in one and 1/73 in the other. The deck uses the second (2.55%).
15. Figure 9-37: subtitle "about 150" frames per video, caption 138 to 140. The deck says 138 to 140.
16. Figure 9-3: the PCA finds "22 of 23" on held-out videos (threshold 7.2 times the median) while the text says all 23 (3.9 times). The backup slide shows the figure as it is.
17. The control without repair: "not run" (document of 11-29) against experiment 1 = 17 (page). The deck uses 17.
18. The remaining-wrong document cites "Figure 9-38" for the five-layer estimate; on the page it is 9-37.
19. First frame above the line: 15.4% on the page, 15.3% in `tier.csv` (used here).
20. Flagged share (fitting + PCA): 4.2% of all frames pooled (`finders.csv`, main slides) against 4.1% as the mean of the 19 videos (`final_loop_summary.csv`, backup table of the three turns).
