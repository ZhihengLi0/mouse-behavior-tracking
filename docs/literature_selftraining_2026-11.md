# Literature: label-free correction and self-training in animal pose tracking, and where our loop stands

Written 2026-11-28. Local draft, not pushed (it discusses what could be claimed in a paper). It continues
`literature_unreliable_frames.md` (2026-10-25), which covers the detectors and repair routes of DeepLabCut, SLEAP,
Lightning Pose / EKS, Deep Graph Pose, Anipose, refineDLC and the pupil tools in detail; those cards are not repeated.

How it was made: three searches with about 270 queries and page reads on 2026-11-28. Reading level per source:
**[F]** full text read, **[P]** part of the full text (long pages are cut by the fetch tool), **[A]** abstract only,
**[S]** search snippet only. A statement resting on [A] or [S] is not to be used as a fact in a paper before the
source is read.

## 0. Our method, as checked against the literature

Single-view infrared video of a mouse eye, 8 keypoints, one DeepLabCut (heatmap) model per video.
Loop with no human relabeling: (1) predict the whole video; (2) flag unreliable frames with label-free signals:
deviation from a time-series fit of each trajectory (DLC `fitting`) and a Pose-PCA reconstruction error; (3) repair a
flagged frame from the same model's heatmap by moving a keypoint to its second peak, accepted only if geometric checks
on pupil and eyelid pass; (4) add repaired frames and unflagged model frames to the training set, retrain from the
pretrained weights; repeat. Result on 19 videos: turn 1 reduces wrong frames (266 → 88 of 629 check frames), turn 2
shows no effect, turn 3 is not judged yet.

## 1. Has anyone done this? The five closest works

| # | Work | What is the same | What differs |
|---|---|---|---|
| 1 | **DeepFly3D**, Günel et al., eLife 2019 ([link](https://elifesciences.org/articles/48571)) [P, first half] | 10 local maxima per joint heatmap; a geometric model picks the candidate; corrected poses become training data and the network is retrained | The geometry is 3D from 7 cameras; part of the corrections are manual (of 40,063 annotated images 5,063 manual, 29,000 auto-corrected, 6,000 manually corrected); no temporal or PCA flagging; no per-round analysis |
| 2 | **Aharon et al.**, arXiv 2510.09903 (2025) [F]; later "Lightning Pose 3D", bioRxiv 2026 ([link](https://pmc.ncbi.nlm.nih.gov/articles/PMC13131684/)) [P] | Automatically corrected predictions are used as training frames with no new human labels | Ensemble of 3 networks + multi-view Kalman smoother; correction by smoothing, not peak switching; keeps the lowest-variance frames and drops the uncertain ones; one round; fly, treadmill mouse, chickadee, 2 to 6 views, about 200 labels |
| 3 | **Charles et al.**, CVPR 2016, "Personalizing human video pose estimation" ([link](https://arxiv.org/abs/1511.06676)) [F] | Per video, fully automatic, iterated (five iterations, shrinking gains), plausibility checks, candidates re-sampled for failed parts, then fine-tuning | Human upper body; uses optical flow and extra detectors, not the model's own heatmap peaks; fine-tunes instead of retraining |
| 4 | **SuperAnimal video adaptation**, Ye et al., Nat Commun 2024 ([link](https://pmc.ncbi.nlm.nih.gov/articles/PMC11192880)) [F, incl. Methods] | Per-video self-training of a single model on its own predictions, no target labels | Filter only (low-confidence predictions masked), no repair; one pass of about 1,000 iterations on a foundation model; judged by jitter, not pixel error |
| 5 | **ScarceNet**, Li & Lee, CVPR 2023 ([link](https://arxiv.org/abs/2303.15023)) [F] | Rejected pseudo-labels are re-labeled after a check instead of being dropped | Still images (AP-10K, TigDog); the new label is a fresh argmax that passes an augmentation-agreement check, not another peak; no geometry; no outer rounds |

Also close in one part each:

- Peak candidates chosen by a temporal or geometric model, but only as post-processing, never fed back into training:
  Anipose Viterbi filter (Karashchuk et al., Cell Reports 2021; code read:
  [filter_pose.py](https://github.com/lambdaloop/anipose/blob/master/anipose/filter_pose.py)); Pavlakos et al., CVPR
  2017 ([link](https://arxiv.org/abs/1704.04793)) [F] (multi-view, heatmaps into a 3D pictorial structure, keeps the
  70 % most confident, personalizes the network); Zhou, Ren & Hua, ECCV 2020 [P] (re-scores heatmap local maxima with
  temporal context, inference only).
- Iterated retraining on filtered automatic labels: Simon et al., CVPR 2017, multiview bootstrapping
  ([link](https://arxiv.org/abs/1704.07809)) [F] (31 or more views, humans inspect top frames); Mu et al., CVPR 2020,
  "Learning from synthetic animals" / CC-SSL ([link](https://arxiv.org/abs/1912.08265)) [F] (pseudo-labels regenerated
  every 10 epochs; a low-confidence frame may be replaced by the flow-propagated previous prediction); Li & Lee, CVPR
  2021, "From synthetic to real" ([link](https://arxiv.org/abs/2103.14843)) [F] (online coarse-to-fine pseudo-label
  replacement).
- Pseudo-label correction with two or more models, human pose: SSPCM, Huang et al., arXiv 2303.04346
  ([link](https://arxiv.org/abs/2303.04346)) [F] (CVPR 2023 venue not confirmed by us); "Denoising and selecting
  pseudo-heatmaps", arXiv 2310.00099 [P]; Maximum Discrepant Students, arXiv 2311.01770 [A]. None re-selects a peak
  from one model's heatmap.
- Multi-modal heatmaps read as several candidates: SemiMultiPose, Blau et al., arXiv 2204.07072 [F] (multi-animal, no
  correction, no rounds).
- Geometric gates on pseudo-labels from single-view video: Liu et al., CVPR 2021, hand-object
  ([link](https://arxiv.org/abs/2106.05266)) [F] (bone length, joint angle and temporal constraints; filter only, one
  round).
- Not self-training but related use of heatmaps: Mighty Mouse, Aharon et al., NeurIPS 2026 workshop
  ([link](https://neurips.cc/virtual/2026/159770)) [A + README] (keypoints without annotation supervised by a frozen
  base model's heatmaps).

**Verdict.** We did not find the exact loop published: single view, single model, no human, a flagged keypoint moved to
its second heatmap peak, accepted on 2D geometry, then retraining with a per-round analysis.

**What cannot be claimed as new:**

- choosing among heatmap peaks with a geometric or temporal model (DeepFly3D, Anipose, Pavlakos);
- automatically corrected predictions as training data (DeepFly3D, Simon, Aharon);
- label-free flagging by a temporal fit or Pose-PCA (DeepLabCut, Lightning Pose);
- per-video self-training (Charles, SuperAnimal).

**Remaining uncertainty.** This is a negative result of a web search, not an exhaustive database query. Not read
beyond snippets: MVCRNet, DTAP, Pcapose (ScarceNet-style relabeling on stills). Could not be opened: US patent
12626404 ("Training a pose estimation model to determine anatomy keypoints"; its snippet mentions selectively
regenerating pseudo-heatmaps), the Anipose paper text, refineDLC, the second half of DeepFly3D. Theses, forum posts
and 2026 workshop papers are poorly indexed.

## 2. "Turn 1 helps, later turns do not" is a known pattern

- Chen et al., ECCV 2022 ([link](https://arxiv.org/abs/2204.07049)) [F], 6D object pose: "the first iteration usually
  accounts for the most improvement"; saturation after about 5 iterations.
- PLACL, Wang et al., ICLR 2022 ([link](https://arxiv.org/abs/2201.08613)) [F], keypoints: re-initializes every round;
  more rounds bring no significant gain; a cross-training step (the labeling model never trained on those images)
  targets the feedback loop and removing it costs 3.6 PCK.
- Charles et al. 2016 [F]: coverage gains shrink per iteration.
- Feng et al., WACV 2023 [F]: pseudo-labels drift unless frames are never re-pseudo-labeled.
- Noisy Student and Arazo et al. (confirmation bias): [S] only.

So our turn-2 and turn-3 result is confirmation, not a finding. It should be reported as such.

## 3. Active learning against label-free self-training

**No animal-pose paper compares the two.** Nearest evidence:

- Feng et al., WACV 2023 ([link](https://arxiv.org/abs/2112.13709)) [F]: the only pose paper found with both arms.
  Human multi-view (CMU Panoptic, 5,008 training frames × 8 views) and InterHand2.6M. Multi-view-consistency active
  learning beats random; multiple-peak entropy does not; random + self-training lies between random and active
  learning; active learning + self-training is best; self-training closes 20 to 50 % of the gap between 10 % and 20 %
  labels. There is no arm with zero further labels.
- General machine learning: Mittal et al. 2019 ([link](https://ar5iv.labs.arxiv.org/html/1912.05361)) [F] (with
  augmentation the active-learning methods fall within about 0.4 % of each other; semi-supervised learning with random
  labels at 5K matches active learning at 20K); Siméoni et al. 2020
  ([link](https://ar5iv.labs.arxiv.org/html/1911.08177)) [F] (using the unlabeled data gives more than the choice of
  acquisition function; random is strong at low budget); Bengar et al., ICCVW 2021
  ([link](https://ar5iv.labs.arxiv.org/html/2108.11458)) [F] (self-supervised pretraining outweighs active learning,
  which helps only at high budgets).
- Video-specific active learning: Taketsugu & Ukita, WACV 2024 ([link](https://ar5iv.labs.arxiv.org/html/2311.05041))
  [F]: per-video fine-tuning with frames chosen by temporal heatmap continuity, pose unnaturalness and a diversity
  term; PoseTrack21, JRDB-Pose. At 5 % labels plain k-means beats it; pure uncertainty methods are worse than random.
  No pseudo-labels.
- Human-pose active learning in general: Liu & Ferrari, ICCV 2017 [P] (multiple-peak entropy; 80 % of full accuracy
  with 23 % of the annotation time); Yoo & Kweon, CVPR 2019 [P] (+1.8 PCKh over random on MPII); VL4Pose, BMVC 2022
  [F]; MATAL, CVPR 2022 [P].

**How good are DeepLabCut's own selectors?** No published precision or recall for `jump`, `fitting` or `uncertain`
(source code read: [outlier_frames.py](https://github.com/DeepLabCut/DeepLabCut/blob/main/deeplabcut/refine_training_dataset/outlier_frames.py)).
Nearest evidence: Lightning Pose [P] reports the correlation with pixel error on labeled out-of-distribution frames:
temporal difference 0.26, confidence −0.54, multi-view PCA 0.88, Pose-PCA 0.91. A DeepLabCut blog post reports that
on Horse-10 neither multiple-peak entropy nor influence beat uniform sampling ([S] only, page blocked). Our
1,330-frame evaluation of the detectors is itself something the literature lacks.

## 4. Ensembles

- Lightning Pose / EKS ([paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12087009), [P];
  [code](https://github.com/paninski-lab/eks), [F]): 5 members; "substantial improvements" from 2. Members differ by
  seed or data split of the same ResNet-50, never by backbone. The current code combines by the median
  (`avg_mode='median'`) and uses a confidence-weighted variance as observation noise. Pupil smoother: latent =
  diameter + centre x, y; fitted smoothing parameters. IBL pupil, 65 sessions: trial consistency DLC 0.35, LP 0.62,
  LP + EKS 0.74. Error rises with ensemble spread (figure; no AUROC).
- Shared-failure caveat (Lightning Pose 3D): when all members are confidently wrong the variance is low and the
  smoother follows the error; their fix needs several views. This matches our check on the 108 frames of 5c (averaging
  two seeds: 29 wrong against 25 and 26).
- Mixed backbones: no animal-pose paper found (search not exhaustive). General results: Gontijo-Lopes et al., ICLR
  2022 [F] (re-initialisation about +1.1 points, a different architecture +1.3 to +3.5, different pretraining data up
  to +7); Abe et al. 2023 [S] (diversity bought with weaker members usually loses); ViTPose [P] (3-model ensemble
  +0.2 AP on COCO). SuperAnimal aggregates multi-scale predictions by the median.

## 5. Eye and pupil tracking

Common pattern in every tool read: threshold on likelihood, drop, interpolate. None repairs from heatmap peaks and
none reports hand-checked frames on full-length videos.

| Work | Tracked | Errors, blinks | Validation and data | Read |
|---|---|---|---|---|
| Pupil-DLC, Seyfourian et al., J Neurosci Methods 435:110848, July 2026 ([DOI](https://doi.org/10.1016/j.jneumeth.2026.110848)) | 12 pupil-contour points + 4 eye reference points | keypoints below 0.9 dropped, ellipse needs 6 points, else NaN; no blink or whisker handling, no repair | journal abstract: 21,909 labeled frames; preprint v3: 21,750 from more than 140 videos, 69 mice; head-fixed, 30 Hz, 640×480; General model (no per-session labels) and Individual model (150 labels per video); checked against manual ImageJ diameters on small samples | journal [A], preprint [F] |
| MEYE, Mazziotti et al., eNeuro 2021 | U-Net pupil segmentation + eye and blink probabilities | blink epochs removed, linear interpolation, 0.5 s median filter | 11,897 images; Dice | [F] |
| EyeLoop, Arvin et al. 2021 | edge walk-out + ellipse fit | fallback search, else frame marked as blink; weak with whiskers and eyelid overlap | compared with DLC only | [F] |
| IBL pupil pipeline ([code](https://github.com/int-brain-lab/ibllib/blob/master/brainbox/behavior/dlc.py)) | 4 pupil points | likelihood below 0.9 → NaN; median of 6 diameter estimates; gaps over 1 s left NaN | QC only | [F, code] |
| Lightning Pose pupil EKS | 4 points, 5-model ensemble | Kalman smoother, 3-dimensional latent | indirect metrics, no pixel error | [F] |
| Facemap, Syeda et al., Nat Neurosci 2024 | 13 face keypoints (4 eye points, no pupil) | likelihood and 25 px jump filters, interpolation | 2,400 training frames, 16 mice | [F] |
| Meyer et al. 2020 (freely moving) | pupil centre + 2 corners, head-mounted, 60 Hz | probability at least 0.99; corners used to exclude blinks | 50 to 100 labels per day out of 70,000 to 210,000 frames | [F] |
| Michaiel et al. 2020 | 8 pupil points, ellipse | none described | states there is no ground truth | [F] |
| Huang et al. 2022 | 9 DLC points fused with segmentation | likelihood below 0.8 dropped; adaptive Kalman fusion | 600 labels; manual ellipses on up to 150 frames | [F] |
| Badkul et al., Machine Graphics & Vision 2024 | DLC with 2 to 9 markers against classical algorithms | none | 30 training and 20 test frames | [F, 8 of 14 pages] |
| Privitera et al., Nat Protoc 2020 | DLC points | not verified | paywalled | [A] |

Corrections to earlier notes: Sehara et al. (eNeuro 2021) track whisker tips, not eyes; the Machine Graphics & Vision
comparison is from 2024; Facemap does not track the pupil.

## 6. What data the correction and semi-supervised papers use, and how ours differs

| Dataset (paper) | Subject | Views | Rate | Keypoints | Labeled frames |
|---|---|---|---|---|---|
| mirror-mouse (Lightning Pose) | head-fixed mouse on a wheel | 2 (mirror) | 250 Hz | 17 | 789 + 253 out of distribution |
| mirror-fish (Lightning Pose) | mormyrid fish | 3 | 300 Hz | 51 | 373 + 94 |
| CRIM13 (Lightning Pose) | two mice, top view | 1 | 30 Hz | 14 | 3,986 + 1,274 |
| IBL-pupil (Lightning Pose) | head-fixed mouse, 100×100 crop | 1 | not stated | 4 | not found |
| Deep Graph Pose datasets | mouse, fly, fish | 1 | — | — | 13 to 55; one 1,000-frame clip fully labeled |
| TopViewMouse-5K, Quadruped-80K (SuperAnimal) | many | 1 | images | 27 / 39 | about 5k / 80k images; video adaptation scored by jitter on 7 short videos |
| AP-10K, TigDog (ScarceNet) | 54 species; horse, tiger | 1 | stills / frames | 17 | 5 to 25 per species used |
| DeepFly3D | tethered fly | 7 | — | 38 | 40,063 (see above) |

Unlabeled video enters these papers as short clips; "true errors" are mostly defined by disagreement between views.
Only Deep Graph Pose (one 1,000-frame clip) and Horse-30 have dense hand labels.

Our data, as supportable statements:

- one camera, close-up of the eye: no multi-view signal is available, so every published "strong" detector that
  relies on views is out;
- 19 unbroken videos of about 72,000 frames (1.37 million frames), one model per video;
- 1,330 held-out truth frames plus hand-labeled check frames drawn by the flags of consecutive turns, labeled blind;
  pupil papers use tens of frames or indirect metrics;
- the main failure is eyelid, fur and glint occlusion, which the pupil tools handle by dropping frames.

## 7. What a small paper could be, and what a reviewer would ask for

Possible contributions, from strongest to weakest:

1. **A controlled comparison of active learning with label-free self-training in animal pose**, at stated human
   cost: none exists.
2. **Repair instead of drop, from a single model's heatmap with a 2D geometric gate**, on single-view data where the
   multi-view methods cannot be used; with the honest per-turn result (gain in turn 1, none later).
3. **Measured precision and recall of label-free detectors** (DLC fitting, Pose-PCA, jump) against per-frame hand
   labels on long videos, and an estimate of the remaining wrong-frame share
   (`remaining_wrong_frames_estimate_2026-11.md`).

Baselines a reviewer would expect:

1. random and k-means frame labeling at the same label counts (they beat uncertainty-based active learning at low
   budget in several papers);
2. a stronger selector than jump: ensemble variance, Pose-PCA, multiple-peak entropy + diversity;
3. semi-supervised Lightning Pose on the same 20 labels;
4. SuperAnimal-style filter-only self-training (no repair), to show what the repair adds;
5. a 5-seed ensemble with the pupil EKS, and the single model distilled from it;
6. a control with the same extra optimisation but no model frames;
7. EKS-style smoothing or a Viterbi pass as post-processing baselines;
8. several seeds, learning curves with human minutes on the x-axis, and a stopping rule fixed in advance.

Weak points today: no effect after turn 1; one species and one camera setup; no baseline from the list above has been
run; the seed band comes from 4 videos and one extra seed.

## 8. Venues

Confirmed for 2027 (source pages read on 2026-11-28):

| Venue | Dates | Format | Fit |
|---|---|---|---|
| CVPR 2027 workshops ([dates](https://cvpr.thecvf.com/Conferences/2027/Dates)) | Seattle, workshops 20 to 21 June 2027; workshop decisions 22 to 23 Dec 2026 | per workshop | host of CV4Animals |
| ICLR 2027 workshops ([call](https://iclr.cc/Conferences/2027/CallForWorkshops)) | 29 to 30 April 2027; suggested paper deadline 1 Feb 2027; workshop list due 7 Dec 2026 | short tracks encouraged; papers generated by AI are barred from them ([guidelines](https://iclr.cc/Conferences/2027/WorkshopGuidelines)) | depends on the accepted workshops |
| ICCV 2027 | Hong Kong, 2 to 8 Oct 2027; no workshop call yet | — | watch |
| SfN 2027 | Chicago, 23 to 27 Oct 2027 | poster | easy |

Guesses from earlier years:

- **CV4Animals** (best fit; not yet announced for 2027): the 2026 edition
  ([site](https://sites.google.com/view/cv4animals)) [F] had its deadline on 17 March, extended to 24 March;
  4 pages + references, CVPR style, double-blind, non-archival, plus a track for already published work. 2024: 27
  March, extended to 9 April. Expect mid to late March 2027.
- **Foundation Models for the Brain and Body** (NeurIPS 2026,
  [call](https://brainbodyfm-workshop.github.io/call-for-papers)) [F]: deadline 5 September, 5 pages, non-archival,
  scope includes pose from video. Early September 2027 if it runs again.

Already closed: COSYNE 2027 abstracts, Measuring Behavior 2027 (deadline was 6 Nov 2026).

Practical point: the project repository is public and a web search finds this pipeline, which matters for
double-blind review.
