# One-page storyline / 一页纸

脱稿用：每页记住第一句（怎么开口）和最后一句（结论）。★ = 15 分钟版跳过。时间：20 分钟版约 20.1 分钟，15 分钟版约 17.0 分钟。

| # | Slide | First sentence | Last sentence | 这一页只说 |
|---|---|---|---|---|
| 1 | Title | Hi everyone, I'm Zhiheng, an undergraduate from the University of Minnesota. | I'll go in four steps: how many labels a new video needs, how we find wrong frames, how we repair them, and what we get from the model output. | 开场：我是谁，和谁做，标题两行，讲四步。 |
| 2 | What the lab needs | The lab uses an infrared camera to capture the mouse eye. | And after the model runs, which frames can we trust? | 只说一件事：每一帧都要对，所以不做平滑；留下两个问题。 |
| 3 | Data and the eight points | We have 3 mice and 19 videos, 1.3 million frames in total. | So the same method can carry over to other videos and mice. | 数据规模 → 先放左边的视频 → 8 个点是什么。 |
| 4 | The pipeline | This is the whole pipeline. | That is one turn of the loop. | 两段：先橙色（主动学习，到误差不再下降），再蓝色（找错、修复、再训练，不加标注）；虚线 = 跑了三圈，多跑没有更多改进，一圈就够；每圈之后人工抽查。 |
| 5 | Labels needed per new video | First question: how many labels does a new video need? | Out of our 19 videos, 16 reach the plateau within 40 labels. | 只说一件事：19 个视频里 16 个，40 帧以内就到平台。图：一块一个视频，彩色线是这个视频自己的下降。 |
| 6 ★ | Do new videos hurt the earlier ones? | The next question: when we add labels from new videos, does the model get worse on the earlier ones? | So one model can work for all the videos. | （15 分钟版跳过）只说一件事：同一张图，每个视频一种颜色画到最后，线是平的，新视频不伤旧视频。 |
| 7 | What counts as a wrong frame | Now we enter the stage of automatic repair. | It is a real mistake. | 只说一件事：错帧不是小误差，是点跳到了别的地方；线在眼宽的 14%。 |
| 8 | Finding wrong frames without labels | Now we have the definition of a wrong frame. | Together, fitting and PCA flag only 4.2 percent of all the frames. | 只说一件事：两种信号并列，都找出全部 23 帧，只标出约 4% 的帧。图：每个视频两根柱，蓝 fitting，红 PCA。 |
| 9 | Repair: second heat-map peak, checked by shape | Now the repair. | I checked 174 repairs by eye, and 149 of them are right. | 只说一件事：正确位置常常在第二个峰；形状合理才替换。 |
| 10 | Retrain on the video's own frames | After the repair, we have three kinds of frames. | Then we train again, with no new human labels. | 只说一件事：两种帧进训练集（没被标出的每 30 帧取 1、修好的），不加人工标注。 |
| 11 ★ | Which frames carry the gain | Let me remind you: two kinds of frames go into retraining, the ones never flagged and the repaired ones. | These three are about the same, so both kinds help, and we use both. | （15 分钟版跳过）只放修好的帧就有效（48 → 15）；两种帧都有效，不用排名，两种都放。 |
| 12 | Result on all 19 videos | This is the result after one turn, on all 19 videos. | So one turn removes about two thirds of the wrong frames, with no new labels. | 主结果：266 → 88，18 个视频变好；真值帧 23 → 8。 |
| 13 | How many frames are still wrong | But how many frames are still wrong in the whole video? | This is an estimate from a sample, so the real number can be higher, up to about 6 percent. | 先说思路（分层 → 数错帧 → 加权），再说实验跑了三圈；视频 15：3.2% → 1.2%；上限还有约 6%。 |
| 14 | Do more turns help? (1) Wrong frames | Now we know how to estimate the wrong frames in a whole video. | So one turn is enough. | 只说一件事：不管从哪里开始，第一圈都让错帧变少，再多跑没有明显变少。图：每个视频左边一组是 20 帧直接循环，右边一组是主动学习再循环。 |
| 15 ★ | Do more turns help? (2) Normal frames | Now the second side: the normal frames. | So the two parts work together: active learning makes the points accurate, and the repair removes the wrong frames. | （15 分钟版跳过）两件事：第一圈不伤普通帧，再多跑误差慢慢变大；标注和修复是互补的。 |
| 16 | Analyzing the model output, frame by frame | Now we can use the model output to analyze the eye. | We analyze every frame, with no smoothing. | 只说一件事：用循环一圈之后的模型输出，逐帧分析四个量；眨眼的时候四条曲线一起变。图：视频 16 整段，四行。 |
| 17 | Summary, open questions and next steps | To sum up, I have three points. | Thank you. I'm happy to take questions. | 三点总结，两个问题，两个下一步。最后说 Thank you。 |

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
