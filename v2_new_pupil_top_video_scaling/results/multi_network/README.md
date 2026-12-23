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

## Checks before training (2026-12-22)

- The training set assembled on the lab machine for step 1 has exactly the frames of the Mac's records for shuffles
  31811 (760 frames) and 31611 (680 frames): `check_trainset.py`, identical lists.
- The training settings written on the lab machine for shuffle 31812 equal the Mac's for shuffle 31811 apart from
  paths and the shuffle number.
- Overlap of the frames HRNet-W32 picked with the labeled frames used for scoring: video 17, one frame is the same
  (frame 3640) and 3 are within 5 frames of a scoring frame; video 15, none the same, 1 within 5 frames. These scoring
  frames have to be left out when approach 1 is scored.

## Files

`lab_queue.sh` (the queue on the lab machine: train, score on test50, predict the whole video), `jobs.txt` (the four
jobs in order), `status.sh`, `check_trainset.py`. Results are added here when the jobs finish.

`watchdog.sh` runs beside the queue on the lab machine and protects it: it reads the temperatures, free memory and free
disk every 5 s; when the machine is too hot (GPU 88 C, or the hottest CPU core at a one-minute mean of 98 C) it freezes
the training until the machine has cooled down and then lets it go on, so nothing is lost; only memory or disk running
out stops the queue. `lab_watch.sh` runs on the Mac and reports alerts and finished jobs.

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

## Not decided yet

How the two networks are combined (mean of the two, the shape check choosing between them, or a third network and the
median) and the decision rule are written down before the combined results are looked at.
