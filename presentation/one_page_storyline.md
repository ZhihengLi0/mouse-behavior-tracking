# One-page storyline / 一页纸

脱稿用：每页记住第一句（怎么开口）和最后一句（结论）。★ = 15 分钟版跳过。时间：20 分钟版约 26.8 分钟，15 分钟版约 22.1 分钟。

| # | Slide | First sentence | Last sentence | 这一页只说 |
|---|---|---|---|---|
| 1 | Title | Hi everyone, I'm Zhiheng, an undergraduate from the University of Minnesota. | And fourth, we use the model output to analyze the pupil and the blinks. | 开场：我是谁，和谁做，标题两行，讲四步。 |
| 2 | What the lab needs | I'll start with the goal. | And second, after the model runs, which frames can we trust? | 只说一件事：每一帧都要对，所以不做平滑；留下两个问题。 |
| 3 | Data and the eight points | First, the data. | You can see the pupil change size, and one blink. | 数据规模 + 8 个点是什么；最后放视频。 |
| 4 | The pipeline | This is the whole pipeline. | After each turn, we label a new sample by hand to check the result. | 两段：先橙色（主动学习，到误差不再下降），再蓝色（找错、修复、再训练，不加标注）；虚线 = 跑了三圈，多跑没有更多改进，一圈就够；每圈之后人工抽查。 |
| 5 | Labels needed per new video | First question: how many labels does a new video need? | 16 of the 19 videos reach it with 40 labels or fewer. | 只说一件事：19 个视频里 16 个，40 帧以内就到平台。图：一块一个视频，彩色线是这个视频自己的下降。 |
| 6 ★ | Do new videos hurt the earlier ones? | The next question is also very important. | So one model can work for all the videos. | （15 分钟版跳过）只说一件事：同一张图，每个视频一种颜色画到最后，线是平的，新视频不伤旧视频。 |
| 7 | What counts as a wrong frame | So far, we have finished active learning. | It is really wrong. | 只说一件事：错帧不是小误差，是点跳到了别的地方；线在眼宽的 14%。 |
| 8 | Finding wrong frames without labels | Now we have defined what a wrong frame is. | Together, fitting and PCA flag only 4.2 percent of all the frames. | 只说一件事：两种信号并列，都找出全部 23 帧，只标出约 4% 的帧。图：每个视频两根柱，蓝 fitting，红 PCA。 |
| 9 | Repair: second heat-map peak, checked by shape | After we flag the suspicious frames, we want to repair them. | I also checked 174 repairs by eye, from the whole videos, and 149 of them are right. | 只说一件事：正确位置常常在第二个峰；形状合理才替换。 |
| 10 | Retrain on the video's own frames | After the repair, we have three kinds of frames. | There are no new human labels, and one turn takes about 3 hours of computer time. | 只说一件事：两种帧进训练集（没被标出的每 30 帧取 1、修好的），不加人工标注。 |
| 11 ★ | Which frames carry the gain | So which kind of frames really helps? | That's why we put both of them into the training set. | （15 分钟版跳过）只放修好的帧就有效（48 → 15）；两种帧都有效，不用排名，两种都放。 |
| 12 | Result on all 19 videos | This slide shows the result after one turn of the automatic repair, on all 19 videos. | The truth frames show the same thing, from 23 to 8. | 主结果：266 → 88，18 个视频变好；真值帧 23 → 8。 |
| 13 | How many frames are still wrong | So far, we want to know how many frames are still wrong in the whole video. | The upper limit is about 6 percent. | 只说一件事：按层抽样估整段；视频 15：3.2% → 1.2%；上限还有约 6%。 |
| 14 | Do more turns help? (1) Wrong frames | From the last slide, we know that in video 15, about 1.2 percent of the frames are still wrong after one turn. | So one turn is enough. | 只说一件事：不管从哪里开始，第一圈都让错帧变少，再多跑没有明显变少。图：每个视频右边一组是主动学习再循环，左边一组是 20 帧直接循环。 |
| 15 ★ | Do more turns help? (2) Normal frames | Now let's look at the second part, the normal frames. | So the two parts work together: active learning makes the points accurate, and the repair removes the wrong frames. | （15 分钟版跳过）两件事：第一圈不伤普通帧，再多跑误差慢慢变大；标注和修复是互补的。 |
| 16 | Analyzing the model output, frame by frame | Now we have a pretty good model, so we can use its output to analyze the eye. | The frames that are still flagged keep a flag, so you can decide to keep them or leave them out. | 只说一件事：用循环一圈之后的模型输出，逐帧分析四个量；眨眼的时候四条曲线一起变。图：视频 16 整段，四行。 |
| 17 | Summary, open questions and next steps | To sum up, the first part is active learning. | Thank you. I'm happy to take questions. | 总结分两大块：主动学习、自动修复，再一句模型输出。然后两个问题，三个下一步。最后说 Thank you。 |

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
