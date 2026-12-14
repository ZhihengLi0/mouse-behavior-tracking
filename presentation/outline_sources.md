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
