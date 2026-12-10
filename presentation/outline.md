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

### 4. The pipeline
figure: `figures/pipeline.png`
- A person labels only in step 1, 20 frames at a time (active learning).
- Steps 3 to 5 add no labels. Nothing is smoothed over time.
- After each turn, a new hand-labeled sample measures what changed.

### 5. Labels needed per new video
figure: `figures/page_all_view_main.jpg`
- Each block is one video: 20 labels at a time, picked by the computer, until the test error stops improving.
- 16 of 19 videos stop with 40 labels or fewer.

### 6. STAR One model for all videos
figure: `figures/page_all_view_backtest.jpg`
- The same figure: each video keeps one colour after its own block and is tested with every later model.
- The lines stay flat. Last model: 3.5 to 21.1 px on the 19 test sets, within 20% of the video's own plateau on 18 videos.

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
- 15 of 23 wrong frames repaired. By eye, 149 of 174 repairs are right. No frame is deleted.

### 10. Retrain on the video's own frames
figure: `figures/loop_training_set.png`
- Into training: every 30th frame that was never flagged, and the repaired frames that pass the shape check.
- About 1,900 frames of the video are added, with no new human label.
- One turn: about 3 hours of computer time per video.

### 11. Result on all 19 videos
figure: `figures/page_fig_loop_final_check_turn1.png`
- 629 check frames labeled by hand, drawn mostly from flagged frames: wrong frames 266 → 88.
- 18 of 19 videos have fewer wrong frames, none has more.
- On the 1,330 truth frames: 23 wrong before, 8 after.

### 12. STAR Which frames carry the gain, and more turns
figure: `figures/training_sets.png`
- Four videos, 136 blind frames. Repaired frames alone in training are effective: 48 → 15 wrong.
- Frames never flagged alone: 17. Both kinds: 14. The three are close; we do not rank them.
- Second turn: no effect seen (98 → 91 wrong of 601 check frames). Third turn: not judged yet.

### 13. How many frames are still wrong
figure: `figures/wrong_share_layers.png`
- Every frame goes into one of five layers; a sample of each layer is labeled by hand (139 frames here).
- Video 15, wrong frames in the whole video: 3.2% at the plateau, 1.0% after the loop.
- Only 80 frames of the stable layer are checked, so the 95% upper limit is still 5.8%.

### 14. Do we need active learning?
figure: `figures/page_fig_noal_vs_al_by_layers.png`
- In each video: left group = 20 labels, then the loop directly; right group = plateau model, then the loop.
- Wrong frames in the whole video: 0.2 to 1.1% (20 labels + loop), 0.5 to 3.2% (plateau), 0.3 to 2.5% (plateau + loop).
- Median error 0.3 to 0.7 points of the eye width above the plateau. Intervals overlap: not judged yet.

### 15. What you get: pupil area, eye opening, position
figure: `figures/page_eyets_video16.jpg`
- Pupil area from the four pupil points: median error 5.4% on 940 test frames.
- Eye opening, one threshold per mouse: agrees with the labeler on 94% (Pluto) and 89% (Terra) of judged frames.
- Raw traces: every frame, no smoothing, no frame removed. Frames still flagged keep a flag.

### 16. STAR Related work

### 17. Summary, and what is still open
- Labels: 20 to 40 per new video (16 of 19 videos).
- Finding: fitting and PCA find all 23 known wrong frames and flag 4.2% of all frames (fitting + PCA).
- Repair and one turn of retraining: wrong check frames 266 → 88, with no new labels.
- Whole video: 0.2 to 2.5% of frames still wrong after the loop (4 videos checked).
- Closed-eye frames are not repaired.
- A second turn of the loop: no effect seen.
- Without active learning: only 4 videos, not judged yet.
- Next: more candidate positions in the repair (wrong after repair 143 → 108 on 1,959 labeled frames, image only), and the control on more videos.

## Backup

### 18. Backup: model and settings

### 19. Backup: backbone
figure: `figures/backup_fig_model_selection.jpg`
- Five backbones on the first video: ResNet-50 has the lowest test error and a short training time.

### 20. Backup: the eight points on each mouse
figure: `figures/keypoints.jpg`
- Red: pupil top, bottom, left, right (PT, PB, PL, PR), the ends of the two axes of the pupil ellipse.
- Blue: eyelid top and bottom (ET, EB), the midpoints of the lid margins; nasal and temporal corner (NC, TC).
- Where the eyelid hides the pupil top, the labeler estimates it from the ellipse. A point that cannot be judged is left blank.

### 21. Backup: labels per video and error at the plateau
figure: `figures/labels_to_plateau.png`
- Left: labels of each video at its plateau; 16 of 19 videos need 40 or fewer. Colour = mouse.
- Right: error on the video's test frames before it has its own labels (open circle) and at the plateau (filled dot).

### 22. Backup: a first batch of 5 or 10 labels
figure: `figures/backup_all_view_fewer.jpg`
- 5 or 10 labels cannot replace 20: the result depends on which frames are taken (wide bands).

### 23. Backup: error and confidence of each point
figure: `figures/backup_fig_kp_conf_error.jpg`
- Pupil top is the least accurate point: the eyelid often hides it.
- For every point, lower confidence goes with larger error.

### 24. Backup: all 23 wrong truth frames
figure: `figures/wrong_frames_sheet.jpg`
- Green: human label. Red: model. Yellow line: a point more than 14% of the eye width away.
- In every frame a point has jumped to another structure.
- They are in 7 of the 19 videos.

### 25. Backup: the two signals on the truth frames
figure: `figures/finders.png`
- Left: wrong truth frames found, all 23 by each signal. Middle: right truth frames flagged by mistake, 28 (fitting) and 14 (PCA) of 1,307.
- Right: share of all 1.3 million frames flagged: 3.8% (fitting), 2.4% (PCA), 4.2% (fitting + PCA).

### 26. Backup: other signals for finding wrong frames
figure: `figures/backup_fig_finders_all_signals.png`
- Share of right frames each signal flags when its threshold just finds all 23 wrong frames; further left is better.
- The PCA and fitting are among the signals that flag the fewest right frames; low confidence and jump flag many more.

### 27. Backup: acceptance checks compared
figure: `figures/backup_fig_acceptance_by_finder.png`
- Seven ways to accept a repair, on the frames each finder flags (pupil points only). We use the first: the range of the human labels.

### 28. Backup: repairs checked by eye
figure: `figures/backup_fig_spotcheck_review.png`
- Repaired frames: 149 of 174 right, 19 closer but not right, 4 not better.
- Frames that stay flagged: 101 of 184 are really wrong.

### 29. Backup: more repair examples
figure: `figures/repair_examples_more.jpg`
- Top: repaired wrong frames (red = model, blue = accepted second peak, green = human label).
- Bottom: wrong frames that stay flagged.

### 30. Backup: three turns of the loop, all 19 videos

### 31. Backup: which frames go into training, two turns

### 32. Backup: 20 labels and the loop against the plateau, four models
figure: `figures/whole_video.png`
- The main slide with four of its nine models: 20 labels, 20 labels + loop (3 turns), plateau, plateau + loop.
- Videos 9, 10, 15, 17; 138 to 140 hand-labeled frames per video; lines: 95% intervals.

### 33. Backup: moving the 14% line
figure: `figures/backup_fig_remaining_wrong_line_curve.png`
- Share of frames above the line when the line is moved from 5% to 30% of the eye width.
- Right panel: among the truth frames that are not flagged, almost none is above the line wherever it is put between 13% and 30%.

### 34. Backup: next step, more candidate positions
- 1,959 labeled frames (truth + check frames). 16 videos have fewer wrong frames, 0 have more; 0 right frames pushed over the line.
- The last row is inferred from shape, not measured in the image; whether to use it is not decided.

### 35. Backup: a second network on the same labels
- Two videos so far. The frames where both networks are wrong are several times more than chance.
- So the hard frames are hard for both networks; a second network may still help to find them.

### 36. Backup: 30 seconds of the traces
figure: `figures/traces.png`
- Left: pupil area, eye opening and horizontal pupil position of video 16, every frame. Right: 30 seconds enlarged, with the 8 s of the clip shaded.
- Dashed line: the threshold of this mouse; below it the eye is not open.

### 37. Backup: pupil area on every video
figure: `figures/backup_fig_eye_area.jpg`
- Four-point area: median error 5.4% on 940 test frames; 8.4% without the top point.
- With a median filter over time the error is 5.2% (5 frames) and 5.3% (31 frames): smoothing changes the area error little.

### 38. Backup: eye opening and the threshold per mouse
figure: `figures/backup_fig_blink_dist.jpg`
- Not open = eyelid distance below the threshold: Pluto 147.5 px, Terra 150.5 px.
- Agreement with the labeler: 94% of 151 judged frames (Pluto), 89% of 126 (Terra). Model and label eyelid distance differ by 1.9 and 2.2 px (median).

## Where each number comes from

Every number is computed by `make_figures.py` from a result table and stored in `stats.json`; `build_pptx.py` reads only `stats.json`.
All paths are under `v2_new_pupil_top_video_scaling/results/`.

| stats.json | Used on slide | Source table |
|---|---|---|
| `data` (videos, mice, frames, eye width) | 3, backup settings | `error_tier/eye_width.csv` |
| `labels` (labels at the plateau, error before and at the plateau) | 5, 14, 17 | `labels_to_plateau.csv` |
| `transfer` (last model on every test set) | 6 | `cross_video_matrix.csv`, `labels_to_plateau.csv` |
| `wrong` (line, truth frames, wrong frames, gap) | 7, 8 | `error_tier/tier.csv`, `error_tier/truth_errors.csv` |
| `finders` (found, right frames flagged, flagged share) | 8, 17 | `flag_and_repair/all_videos/finders.csv` |
| `repair` (repaired, checked by eye) | 9, backup | `flag_and_repair/all_videos/full_repair.csv` (run "smallest"), `flag_and_repair/spotcheck_review/spotcheck_review_result.csv` |
| `loop` (check frames, truth frames, verdicts, cost) | 10, 11, 12, 17, backup | `self_training/final_loop_summary.csv`, `self_training/final_loop_cost.csv` |
| `training_sets` (which frames go into training) | 12, backup | `self_training/round2_analysis/summary.csv` |
| `layers_example`, `whole_video` (whole-video share of wrong frames) | 13, 14, 17 | `remaining_wrong/by_layers.csv`, `self_training_noal/noal_vs_al_summary.csv` |
| `area` | 15, backup | `blink_and_area/blink_area_area_methods_all_videos.csv` |
| `blink` | 15, backup | `blink_eyelid_distance/results/every_mouse/px/threshold_per_mouse.csv`, `eyelid_distance_label_vs_model_summary.csv` |
| `traces` | 3, 15 | whole-video prediction of video 16 (plateau model), `16_20251010_Terra_spont_1/training-data/predictions_step02/` |
| `candidate_pool` | 17, backup | `candidate_pool/pool_summary.csv` |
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
