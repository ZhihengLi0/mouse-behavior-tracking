# One-page storyline / 一页纸

脱稿用：每页记住第一句（怎么开口）和最后一句（结论）。★ = 15 分钟版跳过。时间：20 分钟版约 19.9 分钟，15 分钟版约 15.9 分钟。

| # | Slide | First sentence | Last sentence | 这一页只说 |
|---|---|---|---|---|
| 1 | Title | Hi everyone, I'm Zhiheng, an undergraduate at the University of Minnesota. | I'll go in four steps: how many labels a new video needs, how we find wrong frames, how we repair them, and what you get in the end. | 开场：我是谁，和谁做，标题两行，讲四步。 |
| 2 | What the lab needs | I start with the goal. | Second, after the model runs, which frames can we trust? | 只说一件事：每一帧都要对，所以不做平滑；留下两个问题。 |
| 3 | Data and the eight points | Here is the data: 19 videos from 3 mice. | You can see the pupil change size, and one blink. | 数据规模 + 8 个点是什么；最后放视频。 |
| 4 ★ | How each point is defined | What exactly do we label? | The distance between the corners is the eye width, our unit for all errors and thresholds. | （15 分钟版跳过）瞳孔 = 椭圆；眼角 = 两条眼睑边缘的交点；眼宽是单位。 |
| 5 | The pipeline | This is the whole pipeline, in two parts. | At the bottom is the human check: after each turn we label a new sample by hand. | 两段：先橙色（主动学习，到误差不再下降），再蓝色（找错、修复、再训练，不加标注）；虚线 = 跑了三圈，多跑没有更多改进，一圈就够；每圈之后人工抽查。 |
| 6 | Labels needed per new video | First, how many labels does a new video need? | 16 of the 19 videos stop with 40 labels or fewer. | 只说一件事：19 个视频里 16 个，40 帧以内就到平台。图：一块一个视频，彩色线是这个视频自己的下降。 |
| 7 ★ | One model for all videos | Do we need one model per video? | So one model can serve all the videos. | （15 分钟版跳过）只说一件事：同一张图，每个视频一种颜色画到最后，线是平的，新视频不伤旧视频。 |
| 8 | What counts as a wrong frame | Before we find wrong frames, we must define them. | It is a point in the wrong place. | 只说一件事：错帧不是小误差，是点跳到了别的地方；线在眼宽的 14%。 |
| 9 | Finding wrong frames without labels | Second, how do we find wrong frames without labels? | So we catch every known wrong frame, and we look at only about 4 percent of the video. | 只说一件事：两种信号并列，都找出全部 23 帧，只标出约 4% 的帧。图：每个视频两根柱，蓝 fitting，红 PCA。 |
| 10 | Repair: second heat-map peak, checked by shape | Third, the repair. | And no frame is deleted. | 只说一件事：正确位置常常在第二个峰；形状合理才接受；不删帧。 |
| 11 | Retrain on the video's own frames | Now we close the loop. | One turn costs about 3 hours of computer time per video. | 只说一件事：两种帧进训练集（没被标出的每 30 帧取 1、修好的），不加人工标注。 |
| 12 ★ | Which frames carry the gain | Which frames help? | We put both into the training set. | （15 分钟版跳过）只放修好的帧就有效（48 → 15）；两种帧都有效，不用排名，两种都放。 |
| 13 | Result on all 19 videos | Now the main result, on all 19 videos. | So one turn of the loop removes about two thirds of the wrong frames, with no extra labeling. | 主结果：266 → 88，18 个视频变好；真值帧 23 → 8。 |
| 14 ★ | Do more turns help? | Do more turns help? | So we use one turn. | （15 分钟版跳过）只说一件事：第一圈之后错帧不再降，普通帧的误差却慢慢变大，所以只用一圈。 |
| 15 | How many frames are still wrong | So how many frames of a whole video are still wrong? | One caution: we checked only 80 stable frames, so the upper limit is still about 6 percent. | 只说一件事：按层抽样估整段；视频 15：3.2% → 1.2%；上限还有约 6%。 |
| 16 | Do we need active learning? | A new question: do we need to label up to the plateau at all? | But 20 labels and the loop may be enough. | 只说一件事：20 帧直接进循环，整段错帧 0.3% 到 1.3%，错帧不比平台点多，但点稍微不准一点（中位误差略高）；只有 4 个视频。图：每个视频左边一组是直接循环，右边一组是平台点加循环。 |
| 17 | What you get: pupil area, eye opening, position | Finally, what do you get? | Frames that are still flagged keep a flag, so you decide how to treat them. | 只说一件事：逐帧的原始曲线，来自循环一圈之后的模型；面积误差 5.1%。图：视频 16 整段，四行。 |
| 18 ★ | Related work | Every part of the pipeline exists somewhere. | It is a new combination, not a new idea. | （15 分钟版跳过）每个零件都有人做过；没找到一样的组合；是新组合，不是新想法。 |
| 19 | Summary, and what is still open | To sum up. | Thank you. I'm happy to take questions. | 四句总结 + 两个没解决 + 下一步。最后说 Thank you。 |

## Numbers to know by heart / 要背的 12 组数字

1. Data: 19 videos, 3 mice, 1.3 million frames.
2. Labels: 20 to 40 per new video; 16 of 19 videos need 40 or fewer.
3. New mouse: 208 px with no labels, 10 px after 20 labels.
4. Wrong frame: above 14% of the eye width (about 61 px); 23 of 1,330 truth frames.
5. Finding: both signals find 23 of 23; they flag 4.2% of all frames (fitting + PCA).
6. Repair: 15 of 23 wrong frames repaired; by eye 149 of 174 repairs right.
7. Retrain: about 1,900 frames of the video added; about 3 hours per video per turn.
8. Main result: wrong check frames 266 to 88 (of 629); 18 of 19 videos better, none worse.
9. Truth frames: 23 wrong before the loop, 8 after one turn.
10. Whole video (video 15): 3.2% wrong at the plateau, 1.2% after one turn; upper limit about 6%.
11. 20 labels + one turn of the loop (4 videos): 0.3 to 1.3% wrong; median error 0.1 to 0.5 points of the eye width higher.
12. Outputs: area error 5.1%; open or not open agrees with the labeler on 94% (Pluto) and 90% (Terra).

Only for the ★ slides: repaired frames alone 48 to 15 (unflagged alone 17, both 14); second turn 98 to 91, no effect seen.

## Fixed phrases / 固定说法

- wrong frame = error above 14% of the eye width (never another definition)
- "flag 4.2% of all frames (fitting + PCA)": always name the two signals, side by side
- "repaired frames alone in training are effective"; the three versions are close, we do not rank them
- turn 2: "no effect seen"; more turns: the median error on the truth frames rises, so we use one turn
- turn 3 on its own check frames (backup table only): "not judged yet"
- "we did not find identical work"; "a new combination, not a new idea"
- "we do not smooth over time" because the signals are compared with brain signals frame by frame
