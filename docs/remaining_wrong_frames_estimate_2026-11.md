# How many wrong frames are left? First estimate from the labels we already have

Written 2026-11-28. Local draft, not pushed. No new labels and no new training: every number below is recomputed from
tables already on disk (`results/self_training/videoNN/<model>/truth_errors.csv` and `flags.csv.gz`).

## 1. Basic information

- **Question (professor / Kaiwen, 2026-11-28):** with the best model, what share of the frames of a video is still
  wrong, and how can this be estimated with as little hand labeling as possible?
- **Wrong frame:** frame error (RMSE over the labeled points / eye width) above 14 % of the eye width, the same line
  as everywhere on the page.
- **Models:** starting model (plateau of the active-learning steps) and turns 1, 2, 3 of the final loop (5d).
- **Labels used here:** the 1,330 truth frames (70 per video: test50 + val20). No model was trained on them, and the
  loop keeps 60 frames on each side of every truth frame out of every training set.
- **Where the truth frames are (important):** they are evenly spaced, but only inside the last part of each video:
  frames 57,278 to 71,747 of 71,748 (the last 20 %) on 18 videos, the last 40 % on video 0. They are a systematic
  sample of that part, not of the whole video.
- **Flag:** fitting or PCA (fitting + PCA), per frame, from each model's own `flags.csv.gz`.

## 2. Result

Wrong truth frames of all 19 videos, with a 95 % Wilson interval:

| Model | Wrong / frames | Share | 95 % interval |
|---|---|---|---|
| Starting model | 23 / 1,330 | 1.73 % | 1.16 to 2.58 % |
| Turn 1 | 8 / 1,330 | 0.60 % | 0.31 to 1.18 % |
| Turn 2 | 8 / 1,330 | 0.60 % | 0.31 to 1.18 % |
| Turn 3 | 7 / 1,330 | 0.53 % | 0.26 to 1.08 % |

These match the page (23 → 8 → 8 → 7).

Split by whether the model's own finders flag the frame (fitting + PCA):

| Model | Flagged truth frames: wrong | Unflagged truth frames: wrong | Flagged share, whole video |
|---|---|---|---|
| Turn 1 | 8 of 29 (27.6 %; 14.7 to 45.7 %) | 0 of 1,301 (0 %; upper bound 0.29 %) | 1.46 % |
| Turn 2 | 8 of 24 (33.3 %; 18.0 to 53.3 %) | 0 of 1,306 (0 %; upper bound 0.29 %) | 1.24 % |
| Turn 3 | 6 of 16 (37.5 %; 18.5 to 61.4 %) | 1 of 1,314 (0.08 %; 0.01 to 0.43 %) | 1.06 % |

The starting model has a per-frame flag table on only 9 videos (3, 5, 9, 10, 11, 13, 14, 16, 17), so its split is
not shown; on those 9 videos it is 8 of 21 flagged wrong and 0 of 609 unflagged wrong.

Reading:

1. **About 0.4 to 0.6 % of the frames are still wrong after turn 1**, with an interval of roughly 0.3 to 1.2 %.
   Weighting the two strata by their size in the whole video (flagged share × wrong rate among flagged + unflagged
   share × wrong rate among unflagged) gives 0.40 % for turn 1, 0.41 % for turn 2 and 0.47 % for turn 3. This assumes
   the wrong rate inside each stratum is the same in the whole video as in the last part.
2. **Every wrong truth frame of turns 1 and 2 is a flagged frame** (8 of 8). For turn 3 it is 6 of 7. So the wrong
   frames that remain are almost all inside the 1 to 1.5 % of frames the finders already flag; about one flagged
   frame in three is truly wrong.
3. **Among unflagged frames no wrong frame was seen in about 1,300** (turns 1 and 2). With 0 wrong in n frames the
   95 % upper bound is about 3 / n, here below 0.3 %.
4. The remaining wrong truth frames sit on few videos: 0, 1, 2, 10, 11, 14 (turn 1: 2, 1, 2, 1, 1, 1 frames).

## 3. Limits of this first estimate

- **Only the last part of each video.** The truth frames do not cover the first 80 %. One check that needs no label:
  the flagged share of the turn-1 model is 1.46 % in the earlier part and 1.48 % in the last part, so the finders see
  the two parts alike. For turns 2 and 3 the last part is slightly lower (1.07 vs 1.28 %, 0.87 vs 1.11 %).
- **Truth frames are a harder condition than a typical frame.** They are at least 61 frames from every training
  frame, while the loop puts about 1,900 model frames per video into the training set, so a typical frame has a
  training frame much closer. The estimate is therefore more likely too high than too low for the whole video.
- **Few flagged truth frames** (29, 24, 16): the wrong rate among flagged frames has a wide interval (15 to 46 % for
  turn 1). This is the largest part of the uncertainty.
- **Why the weighted share in `final_loop_summary.csv` is larger (2.9 % for turn 1).** Those weights are "stratum
  share of the eligible frames / frames drawn", and the eligible frames are only those within 30 frames of a truth
  frame or a reserved centre; half of the reserved centres were placed on frames the starting model flags
  (`scripts/final_check_set.py`, `blind_turn2_set.py`, both say the weighted numbers refer to the eligible part of
  the video). Inside a stratum the check frames are also spread over the pose space by k-means, not drawn at random.
  So the check frames answer "does a turn reduce wrong frames", not "what share of the video is wrong".
- 14 % of the eye width is the error line; a different line gives a different share.

## 4. How to tighten it with the least labeling

Two-phase stratified sampling (the standard survey estimator; the same thing as stratified prediction-powered
inference when the flag is yes / no):

    share wrong = W_flag × (wrong_flag / n_flag) + W_unflag × (wrong_unflag / n_unflag)
    variance    = W_flag² × p_flag (1 − p_flag) / n_flag + W_unflag² × p_unflag (1 − p_unflag) / n_unflag

W is known exactly from the flag tables (all 1.37 million frames), so only the two wrong rates need labels.

| What to label | Frames | What it buys |
|---|---|---|
| Random frames among the flagged frames of the chosen model, all 19 videos pooled, drawn over the whole video | about 170 | wrong rate among flagged frames to about ± 7 points, i.e. ± 0.1 % on the overall share |
| Random unflagged frames from the first 80 % of the videos (about 16 per video) | about 300 | checks that "no wrong frame among unflagged frames" also holds outside the last part |
| (optional) more unflagged frames | to reach about 3,000 clean | upper bound for missed wrong frames 0.1 % instead of 0.3 % |

Rules for the draw, so that the estimate is unbiased:

- uniform random inside each stratum, not spread by k-means and not chosen by any score;
- the same blind protocol as the check frames (image only, no frame number, no model points);
- at least 31 frames from every training frame of every turn when possible; where that is impossible (first 80 %),
  record the distance to the nearest training frame and report the result by distance;
- fix the model first (which turn is "the best model") and the error line before looking at the labels.

About 470 frames in all for the first two rows, roughly the size of the third-round check sets (439 frames).

## 5. Open decisions

1. Which model is "the best model" for this estimate: turn 1 (the only turn judged to reduce wrong frames) or turn 3.
2. Whether a whole-video claim is needed, or the held-out last part is enough.
3. Whether to spend the about 470 frames, given that the third-round check sets of videos 9 to 18 (212 frames) are
   also still unlabeled.

## 6. How the numbers were computed

One read-only script, kept outside the repository for now
(`~/.claude/projects/-Users-lizhiheng/tools/remaining_estimate_1128.py`): for every model and video it reads
`truth_errors.csv` (70 rows, `error` = frame error in eye widths) and `flags.csv.gz` (`fit_flag`, `pca_flag` per
frame), counts `error > 0.14`, and joins the flag of the same frame. If the estimate goes on the page, the script
should move into `scripts/` with a results CSV.
