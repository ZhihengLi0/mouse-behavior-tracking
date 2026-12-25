# Several networks: HRNet-W32 with its own picked frames against HRNet-W32 on the shared labels

Started 2026-12-22. Question: when a second network is added to ResNet-50, does it need its own active learning
(its own picked frames, labeled by a person), or can it be trained on the labels the ResNet-50 active learning already
produced? In real use the first way doubles the labeling.

## Basic information

| item | value |
|---|---|
| videos | 17 (`17_20251009_Terra_spont_1`) and 15 (`15_20251013_Terra_spont_1`); the ResNet-50 plateau is 40 labels on both |
| network | HRNet-W32, DeepLabCut's default learning rate for it; everything else is the frozen recipe of `scripts/scale_step.py` (batch 2, 120 epochs, milestones 96 / 114, seed 42, from scratch) |
| approach 1, own picked frames | this video's batch 1 (20 frames, chosen by image clustering, the same as for ResNet-50) + the 20 frames HRNet-W32 picked itself after its step 1 (`training-data/labels_hrnet_w32/batch02`, labeled by hand on 2026-12-02 / 12-03); shuffles 31812 / 31612, tag `hrnet_w32` |
| approach 2, shared labels | this video's batch 1 + batch 2 of the ResNet-50 active learning (`training-data/labels`); shuffles 41812 / 41612, tag `hrnet_w32_shared` |
| labels carried in from earlier videos | identical in both approaches (the prior list of the video's ResNet-50 run) |
| training frames | video 17: 780 in both approaches, 763 in common, 17 differ (3 of the frames HRNet-W32 picked are frames ResNet-50 had picked too); video 15: 700 in both, 682 in common, 18 differ |
| validation / test | the video's val20 (monitoring only) / test50 (scored once, never trained on), as in every step |
| machine | the lab's Linux machine (GTX 1070, 8 GB), DeepLabCut 3.0.1 as on the Mac, `--device cuda`. Step 1 of approach 1 (shuffles 31811 / 31611) was trained on the Mac in November; it only supplied the picked frames, every model compared here is trained on the lab machine |
| metric | median over the 50 test frames of the per-frame RMSE (px), `scale_step.py::evaluate`; wrong frames by the fixed definition (frame RMSE / eye width > 0.14) once the whole-video predictions exist |

## How far each approach goes (the same rule as for ResNet-50)

- Approach 1 follows the active learning exactly as it was done for ResNet-50: after each step the model predicts the
  whole video, `select_frames.py --stage batch` picks the next 20 frames from that prediction, a person labels them
  (pre-labeled with the same model, then checked by hand), and the next step trains from scratch on all of them. It
  stops by the same plateau rule: a step counts as improving when the median test error is more than 3 % better than
  the best so far; two steps in a row that do not improve close the video, and the plateau is the last improving step.
  For ResNet-50 this took 80 labels on both videos (20 / 40 / 60 / 80 = 4.75 / 4.47 / 4.89 / 4.50 px on video 17 and
  11.42 / 9.73 / 9.61 / 10.24 px on video 15; plateau 40 on both). Approach 1 needs at least the 60-label step, because
  the rule needs two steps without improvement: if the 40-label and the 60-label step both do not improve, it stops
  there with the plateau at 20; if the 40-label step improves, the 80-label step is needed as well. Each further step
  takes 20 new hand labels per video.
- Approach 2 uses the labels of the ResNet-50 plateau (40) and needs no new labels.
- Order of the jobs on the lab machine (changed 2026-12-22 17:50, before any job had finished): both approach-1 jobs
  first, so that the frames to label for both videos are ready as early as possible, then the two approach-2 jobs.

## Approach 2 on the other videos (added 2026-12-22 evening)

- The labeling of approach 1 does not hold up the machine: after the four jobs above the queue goes on with approach 2
  on videos 18, 16, 14, 13, 11, 10, 9, and the Mac runs approach 2 on videos 0, 1, 2, 3, 4, 5, 6, 8 at the same time
  (`mac_shared_queue.sh`, `--device mps`, started 18:09; the ResNet-50 models were trained on the Mac too), each trained on the labels of its ResNet-50 plateau. No new
  labels are needed. Shuffle = 40000 + the shuffle of the ResNet-50 plateau model; tag `hrnet_w32_shared`.
- Checked before adding (`check_new_jobs.py`): the training frames of each job are exactly those in the record of the
  video's ResNet-50 plateau model (videos 1 to 5: after mapping old folder names to the present ones), and none of the
  video's own training frames is in its val20 or test50. Carried-in labels: `carried_in/`.
- Videos 7 and 12 (plateau at 0 labels) have no training on the video itself: the model of the video before is scored
  on their 50 test frames and predicts the whole video. Video 0 has no carried-in labels.
- A job is added to the list on the lab machine once its video file has arrived there (`send_and_add.sh`).

## Where this differs from the ResNet-50 runs

- Machine: the ResNet-50 curves and step 1 of approach 1 were trained on the Mac (Apple GPU, torch 2.13); steps 2 and
  later of approach 1 and all of approach 2 are trained on the lab machine (NVIDIA GPU, torch 2.6). The step-1 to
  step-2 comparison inside approach 1 therefore mixes the two machines. Training step 1 again on the lab machine
  removes this; not run yet.
- The labels carried in from earlier videos are the frames the ResNet-50 active learning picked, in both approaches.
  Only the frames of the video itself differ. A second network used from the first video on would have picked its own
  frames on every video.

## Checks before training (2026-12-22)

- The training set assembled on the lab machine for step 1 has exactly the frames of the Mac's records for shuffles
  31811 (760 frames) and 31611 (680 frames): `check_trainset.py`, identical lists.
- The training settings written on the lab machine for shuffle 31812 equal the Mac's for shuffle 31811 apart from
  paths and the shuffle number.
- Overlap of the frames HRNet-W32 picked with the labeled frames used for scoring: video 17, one frame is the same
  (frame 3640) and 3 are within 5 frames of a scoring frame; video 15, none the same, 1 within 5 frames. Of the
  frames ResNet-50 picked (approach 2), one frame of video 17 is within 5 frames of a scoring frame. All these scoring
  frames have to be left out for every model, so that both approaches are scored on the same frames.

## Files

`lab_queue.sh` (the queue on the lab machine: train, score on test50, predict the whole video), `jobs.txt` (the four
jobs in order), `status.sh`, `check_trainset.py`. Results are added here when the jobs finish.

`watchdog.sh` runs beside the queue on the lab machine and protects it: it reads the temperatures, free memory and free
disk every 5 s; when the machine is too hot (GPU 88 C, or the hottest CPU core at a five-minute mean of 99 C; until
24 Dec a one-minute mean of 98 C, see the run log) it freezes the training until the machine has cooled down and then
lets it go on, so nothing is lost; only memory or disk running out stops the queue. `lab_watch.sh` runs on the Mac and
reports alerts and finished jobs.

## Run log

- 2026-12-22 17:08 queue started. 17:20 stopped after 5 epochs by the first version of the watchdog, which treated one
  CPU reading of 100 C as an emergency; on this laptop the hottest core touches 100 C for moments under any load
  (the processor slows itself down there). 17:22 started again from scratch with the watchdog above.
- Readings while training HRNet-W32: GPU 72 C; hottest CPU core 92 C on average with moments at 100 C. A pause of 6 s
  brings the core to 69 C.
- 17:45 CPU rule raised from a one-minute mean of 95 C to 98 C. With 95 C the training was frozen 7 times in 18 minutes
  (5 to 6 s each, every 70 to 90 s at the end); the mean of the hottest core stayed at 92 C and an epoch took about
  5 % longer, so the rule cost time without cooling the machine. The watchdog now also reports when the power cable is
  not connected (report only).
- 22 to 23 Dec, Mac, approach 2, videos 0 to 4 finished. Median frame error on the 50 test frames of each video, both
  networks trained on the same labels:

  | video | labels of this video | HRNet-W32 | ResNet-50 |
  |---|---|---|---|
  | 0 | 60 | 12.33 px | 12.04 px |
  | 1 | 20 | 14.46 px | 10.37 px |
  | 2 | 20 | 9.27 px | 7.73 px |
  | 3 | 20 | 3.63 px | 3.40 px |
  | 4 | 40 | 15.30 px | 15.01 px |

  Every whole-video prediction has as many rows as the video has frames and no missing value.
- 22 Dec, about 21:13 to 21:54: macOS withdrew the Desktop permission. Video 1 failed while its prediction table was
  being saved and videos 2 to 5 did not start. The table of video 1 was rebuilt from the predictions already saved
  (`rebuild_h5_from_full.py`; on video 0 it gives exactly the table DeepLabCut wrote), videos 2 to 5 were started again
  at 22:07. The Mac queue now waits for the permission and writes predictions outside the Desktop first.
- 23 Dec: videos 6 and 8 moved from the lab machine's list to the Mac (`mac_shared_q2.sh`), after video 5. Their
  training sets (400 and 420 frames) are the same frames as the ResNet-50 plateau models'.
- From 22 Dec, about 18:14, until the morning of 23 Dec the Mac could not reach the lab machine. The machine itself had
  not stopped: its Wi-Fi address had changed, and the queue went on. The Mac now looks up the address before every
  connection (`lab_ip.sh`).
- 23 Dec, state at 14:00. Median frame error on the 50 test frames (final snapshot, one training run each):

  | video | labels of this video | approach 1 (own picked frames) | approach 2 (shared labels) | ResNet-50 (plateau) |
  |---|---|---|---|---|
  | 17 | 20 | 5.50 px | | |
  | 17 | 40 | 5.35 px | 5.60 px | 4.47 px |
  | 15 | 20 | 10.48 px | | |
  | 15 | 40 | 10.28 px | 11.04 px | 9.73 px |
  | 5 | 20 | | 15.87 px | 15.85 px |
  | 6 | 20 | | 9.83 px | 6.75 px |

  Approach 1: the 40-label step is 2.7 % (video 17) and 1.9 % (video 15) better than the 20-label step, so it does not
  count as improving on either video and the 60-label step is needed. HRNet-W32 picked the 20 frames of batch 3 on each
  video from its step-2 predictions; they are being labeled by hand (pre-labels from the same predictions,
  `prelabel_from_h5.py`). The whole-video predictions of videos 15 (approach 2) and 6 were still running.
- Overlap check of picked frames with the labeled scoring frames: `check_hrnet_batch.py`, to be run on every new batch.
- 23 Dec 14:50, video 17, approach 1: batch 3 labeled by hand (20 frames, all 160 points; no point outside the image,
  none in the wrong order). Overlap with the labeled scoring frames: picked frame 3459 is within 5 frames of two frames
  of the whole-video sample (3455 and 3457); these two are left out for every model, like the earlier ones. The 60-label
  step (shuffle 31813) is in the lab machine's list, right after video 18.
- 23 Dec 14:28, video 15, approach 2: whole video predicted, 71,748 rows for 71,748 frames, no missing value.
- 23 Dec 14:58, video 15, approach 1: batch 3 labeled by hand (20 frames, 156 of 160 points; one frame without the four
  pupil points; no point outside the image, none in the wrong order; no picked frame within 5 frames of a labeled
  scoring frame). The 60-label step (shuffle 31613) is in the lab machine's list after video 17's.
- 23 Dec 14:59, video 6, approach 2 (Mac): whole video predicted; video 8 training started.

- 23 Dec 18:45, video 8, approach 2 (Mac): 22.00 px (ResNet-50 plateau 25.34 px); whole video predicted, 71,748 rows, no
  missing value. The Mac's first list (videos 0 to 6 and 8) is finished.
- 23 Dec 20:12, video 18, approach 2 (lab machine): 13.46 px (ResNet-50 plateau 12.38 px); whole video predicted, 71,748
  rows, no missing value.
- 23 Dec 22:35, change of machines: the jobs of videos 9, 10, 11 and 13 had not started on the lab machine and were moved
  to the Mac (taken out of the lab machine's list; that list is now videos 16 and 14). On the Mac they run from a copy of
  the project kept outside the repository, with the same `scale_step.py` (byte-identical), the same arguments and the
  same carried-in lists (`carried_in/priorS*.txt`); 500 and 540 training frames for videos 9 and 10, as in the reference
  lists.
- 24 Dec 01:50, video 17, approach 1, 60-label step: 6.37 px. 24 Dec 07:03, video 15, approach 1, 60-label step:
  11.43 px. Whole videos predicted (71,748 rows each, no missing value).

  Approach 1 is closed on both videos by the plateau rule: neither the 40-label nor the 60-label step is more than 3 %
  better than the best so far, two steps in a row, so the plateau is the 20-label step.

  | Video | HRNet-W32, own picked frames: 20 / 40 / 60 labels | Plateau | HRNet-W32, shared labels (40) | ResNet-50 plateau (40) |
  |---|---|---|---|---|
  | 17 | 5.50 / 5.35 / 6.37 px | 20 labels, 5.50 px | 5.60 px | 4.47 px |
  | 15 | 10.48 / 10.28 / 11.43 px | 20 labels, 10.48 px | 11.04 px | 9.73 px |

  The 20-label step is the batch both approaches share, so on these two videos neither the frames HRNet-W32 picked
  itself nor the frames ResNet-50 picked brought an improvement by the rule. The 20-label step was trained on the Mac,
  the later steps on the lab machine (see "Where this differs").
- 24 Dec 02:54 and 07:17, videos 9 and 10, approach 2 (Mac): 9.19 px and 10.83 px (ResNet-50 plateau 8.20 and 10.32 px);
  whole videos predicted, 71,748 rows each, no missing value. Video 11 is training on the Mac, video 16 on the lab
  machine; videos 13 (Mac) and 14 (lab machine) wait.
- 24 Dec 09:30, approach 2 so far (median frame RMSE on test50, px; final snapshot):

  | Video | Labels of the video | HRNet-W32 on the shared labels | ResNet-50 plateau | Difference |
  |---|---|---|---|---|
  | 0 | 60 | 12.33 | 12.04 | +0.29 |
  | 1 | 20 | 14.46 | 10.37 | +4.09 |
  | 2 | 20 | 9.27 | 7.73 | +1.54 |
  | 3 | 20 | 3.63 | 3.40 | +0.23 |
  | 4 | 40 | 15.30 | 15.01 | +0.29 |
  | 5 | 20 | 15.87 | 15.85 | +0.02 |
  | 6 | 20 | 9.83 | 6.75 | +3.08 |
  | 8 | 20 | 22.00 | 25.34 | −3.34 |
  | 9 | 80 | 9.19 | 8.20 | +0.99 |
  | 10 | 40 | 10.83 | 10.32 | +0.51 |
  | 15 | 40 | 11.04 | 9.73 | +1.31 |
  | 17 | 40 | 5.60 | 4.47 | +1.13 |
  | 18 | 40 | 13.46 | 12.38 | +1.08 |

  13 of the 17 videos with training on the video itself. ResNet-50 has the lower error on 12, HRNet-W32 on 1 (video 8);
  median difference +0.99 px. One training run per network and video (seed 42), so single differences of this size are
  within what a change of seed can do. Still to come: videos 11, 13, 14, 16.
- 24 Dec 11:48, video 11, approach 2 (Mac): 9.12 px (ResNet-50 plateau 8.86 px, difference +0.26); 580 training frames,
  the same number as the reference list; whole video predicted, 71,748 rows, no missing value. With it: 14 of the 17
  videos, ResNet-50 lower on 13, HRNet-W32 on 1, median difference +0.75 px. Video 13 starts on the Mac; video 16 is
  predicting its whole video on the lab machine, video 14 waits there.
- 24 Dec 12:22, video 16, approach 2 (lab machine): 7.86 px (ResNet-50 plateau 7.15 px, difference +0.71); 740 training
  frames, the same number as the reference list; whole video predicted, 71,748 rows, no missing value. With it: 15 of
  the 17 videos, ResNet-50 lower on 14, HRNet-W32 on 1 (video 8), median difference +0.71 px. Video 14 is training on
  the lab machine, video 13 on the Mac.
- 24 Dec, about 12:24 to 13:10: macOS withdrew the Desktop permission again. No job was touched (the Mac job runs from
  the copy outside the Desktop, the lab machine is separate); only this record was written later.
- 24 Dec 16:57, video 13, approach 2 (Mac): 8.88 px (ResNet-50 plateau 9.43 px, difference −0.55); 600 training
  frames, the same set as the reference list; whole video predicted, 71,748 rows, no missing value. With it: 16 of
  the 17 videos, ResNet-50 lower on 14, HRNet-W32 on 2 (videos 8 and 13), median difference +0.61 px. Video 14 is
  predicting its whole video on the lab machine; the Mac goes on with the whole-video predictions of videos 7 and 12.
- 24 Dec 17:16, video 14, approach 2 (lab machine): 9.18 px (ResNet-50 plateau 10.30 px, difference −1.12); 660
  training frames, the same set as the reference list; whole video predicted, 71,748 rows, no missing value. The lab
  machine's list is finished. All 17 videos with training on the video itself are now done (median frame RMSE on
  test50, px; final snapshot):

  | Video | Labels of the video | HRNet-W32 on the shared labels | ResNet-50 plateau | Difference |
  |---|---|---|---|---|
  | 0 | 60 | 12.33 | 12.04 | +0.29 |
  | 1 | 20 | 14.46 | 10.37 | +4.09 |
  | 2 | 20 | 9.27 | 7.73 | +1.54 |
  | 3 | 20 | 3.63 | 3.40 | +0.23 |
  | 4 | 40 | 15.30 | 15.01 | +0.29 |
  | 5 | 20 | 15.87 | 15.85 | +0.02 |
  | 6 | 20 | 9.83 | 6.75 | +3.08 |
  | 8 | 20 | 22.00 | 25.34 | −3.34 |
  | 9 | 80 | 9.19 | 8.20 | +0.99 |
  | 10 | 40 | 10.83 | 10.32 | +0.51 |
  | 11 | 40 | 9.12 | 8.86 | +0.26 |
  | 13 | 20 | 8.88 | 9.43 | −0.55 |
  | 14 | 60 | 9.18 | 10.30 | −1.12 |
  | 15 | 40 | 11.04 | 9.73 | +1.31 |
  | 16 | 40 | 7.86 | 7.15 | +0.71 |
  | 17 | 40 | 5.60 | 4.47 | +1.13 |
  | 18 | 40 | 13.46 | 12.38 | +1.08 |

  ResNet-50 has the lower error on 14 videos, HRNet-W32 on 3 (videos 8, 13 and 14); median difference +0.51 px.
  One training run per network and video (seed 42). Still running on the Mac: the whole-video predictions of videos 7
  and 12, which have no training of their own and use the model of the video before.
- 24 Dec 17:36, after the lab machine's list was finished: watchdog rule relaxed, its notifications switched off. In
  the 47 hours under the 98 C rule it froze the training 311 times for about 5 s each (1,675 s in all, 1 % of the
  time), every time because the CPU one-minute mean reached 98 C; the GPU never went above 80 C (it slows itself down
  at 94 C). Every freeze and every restart also put a notification on the machine's screen. New rule: freeze only
  when the five-minute mean of the hottest core is 99 C or more, that is, the core stays at its limit although the
  processor slows itself down. Notifications only for an emergency stop, a pulled power cable, or a machine still hot
  after 15 minutes frozen; everything is still written to the log. Checked with simulated readings: constant 97 C and
  98 C give no freeze; constant 100 C gives a freeze after five minutes and no notification; a pulled power cable
  gives one notification. The earlier version is kept on the lab machine as `watchdog_v3_cpu98_popups.sh`.
- 24 Dec 18:46, video 7 (Mac), no training of its own: the video-6 model of approach 2 (shuffle 40711, 400 training
  frames, 20 of them from video 6) on video 7's 50 test frames gives 7.59 px (ResNet-50 with the same labels, also
  without labels of video 7: 5.36 px, difference +2.23); 90 % of the frames within 10.13 px, no frame above 50 px,
  97.3 % of the points with confidence of 0.6 or more, 400 test points. Whole video predicted: 71,748 frames x 24
  columns, no missing value; `scale_step.py` identical to the repository. Table:
  `7_20251027_Pluto_spont1/results/scale_curve_hrnet_w32.csv`. The Mac goes on with video 12 (model of video 11).
- 24 Dec 21:23, video 12 (Mac), no training of its own: the video-11 model of approach 2 (shuffle 41212, 580 training
  frames, 40 of them from video 11) on video 12's 50 test frames gives 14.20 px (ResNet-50 with the same labels, also
  without labels of video 12: 5.13 px, difference +9.07); 90 % of the frames within 17.20 px, no frame above 50 px,
  89.0 % of the points with confidence of 0.6 or more, 400 test points. The largest point errors are at the top of the
  pupil (29.7 px), the upper eyelid (17.7 px) and the nasal corner (14.7 px). Whole video predicted: 71,748 frames x 24
  columns, no missing value; `scale_step.py` identical to the repository. Table:
  `12_20251016_Terra_spont_2/results/scale_curve_hrnet_w32.csv`. The Mac's list is finished. With videos 7 and 12 every
  one of the 19 videos has an HRNet-W32 score on its test frames: ResNet-50 has the lower error on 16, HRNet-W32 on
  3, median difference +0.71 px (the 17 videos with training of their own: +0.51 px).

## Not decided yet

How the two networks are combined (mean of the two, the shape check choosing between them, or a third network and the
median) and the decision rule are written down before the combined results are looked at.
