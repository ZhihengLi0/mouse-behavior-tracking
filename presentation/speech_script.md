# Speaker Script / 演讲稿: Mouse eye tracking with few labels per video

20 分钟版：19 页正片，约 1195 秒（19.9 分钟，2233 个英文词）。15 分钟版：跳过标 ★ 的 5 页，剩 14 页，约 955 秒（15.9 分钟，1788 个词）。语速按每分钟 112 个词。后面是备用页（只在被问到时用）。每页先中文、后英文，意思一样，英文可以直接照着念。

20-minute version: 19 slides, about 1195 s (2233 words). 15-minute version: skip the 5 slides marked ★, about 955 s (1788 words). Bold = said while pointing at the screen.

一句话主线：组里需要逐帧都对的瞳孔和眨眼信号 → 每个新视频只标 20 到 40 帧 → 不用标注找出不可信的帧 → 用模型自己的热图修、用形状验收 → 用这个视频自己的帧再训练一次 → 整段视频里大约 1% 的帧还是错的 → 输出逐帧的瞳孔面积、睁眼高度和位置。

记号：**加粗** = 指着屏幕说的句子；*灰色斜体* = 只给自己看的提示；★ = 15 分钟版跳过。

脱稿的办法：每一页的话都按屏幕上的顺序讲（标题 → 图 → 要点从上到下 → 最后一句结论），讲稿里的每句话在屏幕上都有对应的东西。每页的“看屏幕的顺序”就是这一页的提纲：眼睛按这个顺序看屏幕，看到哪里说哪里。

时间（秒）：1 Title 40，2 What the lab needs 50，3 Data and the eight points 60，4 ★How each point is defined 50，5 The pipeline 80，6 Labels needed per new video 75，7 ★One model for all videos 50，8 What counts as a wrong frame 70，9 Finding wrong frames without labels 75，10 Repair: second heat-map peak, checked by shape 80，11 Retrain on the video's own frames 50，12 ★Which frames carry the gain 35，13 Result on all 19 videos 60，14 ★Do more turns help? 50，15 How many frames are still wrong 80，16 Do we need active learning? 85，17 What you get: pupil area, eye opening, position 75，18 ★Related work 55，19 Summary, and what is still open 75；合计约 1195 秒（不含 ★：955 秒）。

---

## Slide 1: Title（约 40 秒）

*开场：我是谁，和谁做，标题两行，讲四步。*

*看屏幕的顺序：① 下半屏：名字、学校、和 Kaiwen 合作 ② 标题第一行：每个视频只标少量帧 ③ 标题第二行：自己找出并修复错帧 ④ 报四步：标多少、怎么找、怎么修、拿到什么。*

**中文**：大家好，我是李志恒，明尼苏达大学的本科生。我和 Kaiwen 一起做小鼠眼睛的追踪，用的是组里的视频。标题就是我们做的事：每个视频只标少量帧来追踪眼睛，流程自己找出并修复错帧。我分四步讲：一个新视频要标多少帧，怎么找出错的帧，怎么修，最后你们能拿到什么。

**English**: Hi everyone, I'm Zhiheng, an undergraduate at the University of Minnesota. I work with Kaiwen on tracking the mouse eye in the lab's videos. The title says what we built: eye tracking with few labels per video, and a pipeline that finds and repairs its own wrong frames. I'll go in four steps: how many labels a new video needs, how we find wrong frames, how we repair them, and what you get in the end.


---

## Slide 2: What the lab needs（约 50 秒）

*只说一件事：每一帧都要对，所以不做平滑；留下两个问题。*

*看屏幕的顺序：① 左图：一帧原始图像（头部固定，红外相机）② 右边第 1 条：每一帧要三样东西 ③ 第 2 条：和脑信号逐帧对比，所以不平滑 ④ 问题一 ⑤ 问题二。*

**中文**：我从目标讲起。组里用一台红外相机拍头部固定的小鼠的眼睛。**这是一帧原始图像。**我们想从这些视频里得到每一帧的三样东西：瞳孔大小、眨眼、眼睛的位置。之后这些信号要和脑信号逐帧对比。所以每一帧自己都要对，我们也不做时间平滑。这样就剩下两个问题。第一，人要标多少帧？第二，模型跑完之后，哪些帧可以信？

**English**: I start with the goal. The lab records the eye of a head-fixed mouse with an infrared camera. **This is one raw frame.** From these videos we want three things for every frame: the pupil size, the blinks, and the eye position. Later these signals are compared with brain signals, frame by frame. So each frame has to be right on its own, and we do not smooth over time. This leaves two questions. First, how many frames does a person have to label? Second, after the model runs, which frames can we trust?


---

## Slide 3: Data and the eight points（约 60 秒）

*数据规模 + 8 个点是什么；最后放视频。*

*看屏幕的顺序：① 下面第 1 条：数据规模 ② 右图和第 2 条：红色四个瞳孔点，瞳孔当成椭圆 ③ 第 3 条：蓝色四个点 ④ 最后点左边的视频：原始输出，半速，瞳孔在变，一次眨眼。*

**中文**：这是数据：3 只小鼠的 19 个视频。大部分视频长 20 分钟，每秒 60 帧，一共 131 万帧。我们追踪 8 个点，右边这张图上都标出来了。**红色的四个点在瞳孔边缘：上、下、左、右。**我们把瞳孔当成一个椭圆，这四个点就给出它的大小。**蓝色的四个点给出眼睛睁开的程度：上下眼睑的中点，和两个眼角。**左边这段视频是模型的原始输出，半速播放，没有做平滑。可以看到瞳孔大小在变，还有一次眨眼。

**English**: Here is the data: 19 videos from 3 mice. Most videos are 20 minutes long at 60 frames per second, so 1.3 million frames in total. We track eight points, shown on the right. **The four red points are on the pupil edge: top, bottom, left and right.** We treat the pupil as an ellipse, so they give its size. **The four blue points give the eye opening: the middle of the upper and lower eyelid, and the two corners.** The clip on the left is the raw output of the model, at half speed, with no smoothing. You can see the pupil change size, and one blink.


---

## Slide 4: ★ How each point is defined（约 50 秒）

*（15 分钟版跳过）瞳孔 = 椭圆；眼角 = 两条眼睑边缘的交点；眼宽是单位。*

*看屏幕的顺序：① 左图和第 1 条：瞳孔是椭圆，四个点是两条轴的端点，被挡住也按椭圆标 ② 右图和第 2 条：眼角是两条眼睑边缘的交点，取阴影外侧 ③ 第 3 条：眼睑点是边缘的中点；眼宽是所有误差和阈值的单位。*

**中文**：我们到底标的是什么？**左边是瞳孔。**它是一个椭圆，四个点就是它两条轴的端点。上眼睑挡住瞳孔的时候，我们标的仍然是完整椭圆的最高点。**右边是眼角。**我们沿着上、下两条眼睑边缘往外走，一直到它们相交，交点就是眼角，取在阴影的外侧。两个眼睑点是这两条边缘的中点。两个眼角之间的距离叫眼宽，后面所有的误差和阈值都用它做单位。

**English**: What exactly do we label? **On the left, the pupil.** It is an ellipse, and the four points are the ends of its two axes. Where the lid hides the pupil, we still mark the top of the full ellipse. **On the right, the corners.** We follow the two lid margins until they cross: that is the corner, on the outer side of the shadow. The eyelid points are the midpoints of the two margins. The distance between the corners is the eye width, our unit for all errors and thresholds.


---

## Slide 5: The pipeline（约 80 秒）

*两段：先橙色（主动学习，到误差不再下降），再蓝色（找错、修复、再训练，不加标注）；虚线 = 跑了三圈，多跑没有更多改进，一圈就够；每圈之后人工抽查。*

*看屏幕的顺序：跟着图上的数字走。① 橙色：框 1 标 20 帧，框 2 训练并预测每一帧，上面的箭头是 jump 规则加聚类再挑 20 帧，一直到误差不再下降 ② 蓝色（不加标注）：框 3 找，框 4 修，框 5 再训练（放进两种帧：框 3 没标出的、框 4 修好的），这是一圈 ③ 虚线：跑了三圈，一圈就够 ④ 最下面的框：每圈之后人工抽查。*

**中文**：这一页是整个流程，分两段。**先是橙色这一段：主动学习。**框 1：人在新视频上标 20 帧。框 2：训练一个 DeepLabCut 模型，预测每一帧。然后用 jump 规则加聚类再挑 20 帧让人标，这样一轮一轮走，一直到误差不再下降。**这之后才开始蓝色这一段，它不需要新的标注。**框 3：找出不该信的帧。框 4：用模型自己的热图把错的点修好。框 5：再训练一次，这次训练集里多放这个视频自己的两种帧：一种是框 3 没有标出的帧，一种是框 4 成功修好的帧。**这就是循环的一圈。**回去的箭头画成虚线：我们一共跑了三圈，多跑的圈没有带来更多改进，一圈就够。最下面是人工抽查：每一圈之后，我们人工再标一批新的帧，量一量变化。

**English**: This is the whole pipeline, in two parts. **The orange part comes first: active learning.** Box one: a person labels 20 frames of the new video. Box two: we train a DeepLabCut model and predict every frame. Then a jump rule and clustering pick 20 more frames, and we go around, until the error stops improving. **Only then the blue part starts. It needs no new labels.** Box three: we find the frames we should not trust. Box four: we repair the wrong points with the model's own heat map. Box five: we train again, adding two kinds of frames: those box three did not flag, and those box four repaired. **That is one turn of the loop.** The arrow back is dashed: we ran three turns, and one was enough. At the bottom is the human check: after each turn we label a new sample by hand.


---

## Slide 6: Labels needed per new video（约 75 秒）

*只说一件事：19 个视频里 16 个，40 帧以内就到平台。图：一块一个视频，彩色线是这个视频自己的下降。*

*看屏幕的顺序：① 标题的问题和第 1 条：每次标 20 帧，误差不再下降就停，这个点叫平台点 ② 图：一块一个视频，横轴是标注数，纵轴是误差 ③ 彩色线、灰线、空心圈 ④ 图上的字：视频 1，208 → 10 px ⑤ 第 2 条：19 个里 16 个，40 帧以内。*

**中文**：第一点，一个新视频要标多少帧？我们每次标 20 帧，等这个视频测试帧上的误差不再下降就停。这个点我们叫平台点。**这张图是全部 19 个视频。每一块是一个视频。在一块里面，横轴是这个视频自己的标注数，从 0 重新开始。纵轴是它测试帧上的误差，单位是像素，对数坐标。****彩色的线是这一块的视频，灰色的线是其他视频。空心圈是它还没有自己的标注的时候。**看视频 1，它是一只新小鼠的第一个视频。没有标注时误差是 208 像素，标了 20 帧之后是 10 像素。19 个视频里有 16 个，标到 40 帧或更少就停了。

**English**: First, how many labels does a new video need? We label 20 frames at a time, and we stop when the error on the video's test frames stops improving. We call that point the plateau. **This figure shows all 19 videos. Each block is one video. Inside a block, x is the number of labels of that video, starting again at zero. And y is the error on its test frames, in pixels, on a log scale.** **The coloured line is the video of that block, and the grey lines are the other videos. The open circle is before it has any label of its own.** Look at video 1, the first video of a new mouse. With no labels the error is 208 pixels. With 20 labels it is 10. 16 of the 19 videos stop with 40 labels or fewer.


---

## Slide 7: ★ One model for all videos（约 50 秒）

*（15 分钟版跳过）只说一件事：同一张图，每个视频一种颜色画到最后，线是平的，新视频不伤旧视频。*

*看屏幕的顺序：① 标题：每个视频要不要单独一个模型？不用 ② 第 1 条和图：同一张图，每个视频一种颜色，用后面每个模型来测 ③ 图上的字：线是平的 ④ 第 2 条：最后一个模型 3.5 到 21.1 px，18 个视频在自己平台点的 20% 以内 ⑤ 结论：一个模型用于所有视频。*

**中文**：每个视频都要单独一个模型吗？不用。每个新视频都是和前面所有视频的标注一起训练的。**这是同一张图。现在每个视频在自己那一块之后，一直保持一种颜色。粗线是它的测试误差，用后面每一个模型去量。**如果新视频会伤到旧视频，这些线就会往上走。但它们是平的。最右边是最后一个模型：误差是 3.5 到 21.1 像素。18 个视频上，这和它自己的平台点相差不到 20%。所以一个模型可以用于所有视频。

**English**: Do we need one model per video? No. Each new video is trained together with the labels of all earlier videos. **This is the same figure. Now each video keeps one colour after its own block. The bold line is its test error, measured with every later model.** If new videos hurt the old ones, these lines would go up. But they stay flat. At the right end is the last model: 3.5 to 21.1 pixels. On 18 videos that is within 20 percent of the video's own plateau. So one model can serve all the videos.


---

## Slide 8: What counts as a wrong frame（约 70 秒）

*只说一件事：错帧不是小误差，是点跳到了别的地方；线在眼宽的 14%。*

*看屏幕的顺序：① 右边第 1 条：帧误差 = 已标注点的误差除以眼宽（1,330 张人工标注帧）② 左上直方图：大部分帧在 2% 左右 ③ 第 2 条：线在 14%，约 61 px ④ 第 3 条：23 帧在线以上，线附近没有帧 ⑤ 左下三张例子：绿是人，红是模型，点跳到了别处 ⑥ 结论：错帧是点放错了地方。*

**中文**：找错帧之前，先要定义什么是错帧。每个视频有 70 张人工标注、模型没有训练过的帧，一共 1,330 帧。每一帧，我们算它已标注的点的误差，再除以眼宽。**这张直方图就是这些误差，对数坐标。**大部分帧在眼宽的 2% 左右。我们把线画在 14%，大约 61 像素。有 23 帧在线以上，而且线的附近没有帧。**下面是其中三帧：绿色是人工标注，红色是模型。**每一帧里都有一个点跳到了别的结构上，比如从瞳孔边缘跳到了毛上。所以错帧不是小误差，而是点放错了地方。

**English**: Before we find wrong frames, we must define them. Each video has 70 hand-labeled frames that the model never trained on, 1,330 in total. For each frame we take the error over its labeled points and divide it by the eye width. **This histogram shows these errors on a log scale.** Most frames are around 2 percent of the eye width. We put the line at 14 percent, about 61 pixels. 23 frames are above it, and no frame is close to the line. **Below are three of them: green is the human label, red is the model.** In each one, a point has jumped to a different structure, for example from the pupil edge to the fur. So a wrong frame is not a small error. It is a point in the wrong place.


---

## Slide 9: Finding wrong frames without labels（约 75 秒）

*只说一件事：两种信号并列，都找出全部 23 帧，只标出约 4% 的帧。图：每个视频两根柱，蓝 fitting，红 PCA。*

*看屏幕的顺序：① 第 1 条：fitting，时间上的跳变 ② 第 2 条：PCA，形状不对 ③ 图：每个视频两根柱，蓝是 fitting，红是 PCA；图注里的 3.8% 和 2.4%，合起来 4.2% ④ 第 3 条：两种都找出全部 23 帧 ⑤ 结论：只需要看约 4% 的视频。*

**中文**：第二点，没有标注，怎么找出错帧？我们并列用两种信号。第一种叫 fitting。它用一个时间序列模型，根据前面的帧预测每个点的位置。如果一个点离这个预测很远，这一帧就被标出。第二种是对眼睛形状做 PCA，形状是从这个视频的标注帧学来的。如果 8 个点不符合这个形状，这一帧就被标出。**每一对柱子是一个视频。蓝色是 fitting 标出的帧占这个视频的比例，红色是 PCA。**把所有视频合起来，fitting 标出 3.8% 的帧，PCA 标出 2.4%，两种合起来是 4.2%。在真值帧上，两种信号都找出了全部 23 张错帧。所以已知的错帧我们都能抓到，而且只需要看大约 4% 的视频。

**English**: Second, how do we find wrong frames without labels? We use two signals, side by side. The first we call fitting. A time-series model predicts each point from the frames before. If a point is far from that prediction, the frame is flagged. The second is a PCA of the eye shape, learned from the labeled frames of this video. If the eight points do not fit that shape, the frame is flagged. **Each pair of bars is one video. Blue is the share of its frames that fitting flags, and red is the PCA.** Over all videos, fitting flags 3.8 percent of the frames, the PCA 2.4, and the two together 4.2 percent. On the truth frames, both signals find all 23 wrong frames. So we catch every known wrong frame, and we look at only about 4 percent of the video.


---

## Slide 10: Repair: second heat-map peak, checked by shape（约 80 秒）

*只说一件事：正确位置常常在第二个峰；形状合理才接受；不删帧。*

*看屏幕的顺序：① 右边第 1 条：每个点有一张热图，平时取最高的峰 ② 左边四格按 1、2、3、4 走：有个点离开了眼睛；热图上最高峰在右上角，还有第二个峰（蓝圈）；放大看它在瞳孔边缘上；把点移过去 ③ 第 2 条：形状在人工标注的范围里才接受，否则不改 ④ 第 3 条：23 张修好 15 张；人眼核对 174 次里 149 次对；不删帧。*

**中文**：第三点，修复。对每个点，模型给的是一张热图，也就是图像上每个位置的分数。平时我们取最高的峰。**这是一张错帧。第 1 格里，红圈是模型的点，有一个瞳孔点离眼睛很远。第 2 格是这个点的热图：最高的峰在右上角。但还有第二个峰，就是蓝圈。第 3 格把它放大：它在瞳孔边缘上。第 4 格里，我们已经把这个点移到了那里。**然后验收形状：眼睛的形状在不在人工标注的范围里？在，就接受这次修复。不在，就什么都不改，这一帧继续标出。23 张错帧里修好了 15 张。在整段视频上人眼核对，174 次修复里 149 次是对的。而且我们不删任何帧。

**English**: Third, the repair. For every point the model gives a heat map: a score for every place in the image. Normally we take the highest peak. **This is one wrong frame. In panel one, the red circles are the model's points, and one pupil point is far from the eye. Panel two is the heat map of that point: the highest peak is in the top right corner. But there is a second peak, the blue circle. Panel three enlarges it: it sits on the pupil edge. In panel four we have moved the point there.** Then we check the shape: is the eye inside the range of the human labels? If yes, we accept the repair. If not, we change nothing, and the frame stays flagged. Of the 23 wrong frames, 15 are repaired. Checked by eye on the whole videos, 149 of 174 repairs are right. And no frame is deleted.


---

## Slide 11: Retrain on the video's own frames（约 50 秒）

*只说一件事：两种帧进训练集（没被标出的每 30 帧取 1、修好的），不加人工标注。*

*看屏幕的顺序：① 图的蓝色路和第 1 条前半：从来没被标出的帧，每 30 帧取 1 ② 棕色路和第 1 条后半：修好并通过形状验收的帧；还被标出的和闭眼的不放 ③ 第 2 条：约 1,900 帧，不加人工标注 ④ 第 3 条：一圈约 3 小时机器时间。*

**中文**：现在把流程接成循环。修复之后，有两种帧上模型的点是可以信的。**蓝色这条路：从来没被标出的帧，每 30 帧取 1 帧。棕色这条路：被标出、修好、并且通过形状验收的帧。**还被标出的帧，和判为闭眼的帧，不放进去。这样每个视频大约有 1,900 帧。我们把它们和人工标注放在一起，用同样的设置再训练一次。这一步没有人标任何东西。一圈大约是每个视频 3 小时的机器时间。

**English**: Now we close the loop. After the repair we trust the model's points on two kinds of frames. **The blue path: frames that were never flagged. We take every thirtieth. The brown path: flagged frames that were repaired and passed the shape check.** Frames that are still flagged, or judged closed, are left out. This gives about 1,900 frames of the same video. We add them to the human labels and train again with the same settings. Nobody labels anything here. One turn costs about 3 hours of computer time per video.


---

## Slide 12: ★ Which frames carry the gain（约 35 秒）

*（15 分钟版跳过）只放修好的帧就有效（48 → 15）；两种帧都有效，不用排名，两种都放。*

*看屏幕的顺序：① 第 1 条：四个视频，136 张盲标帧；只放修好的帧，48 → 15 ② 第 2 条：只放没被标出的帧是 17，两种都放是 14；两种帧都有效，不排名 ③ 第 3 条：流程里两种帧都放。*

**中文**：哪种帧起作用？在四个视频上我们训练了三个版本，在 136 张人工标注的帧上数错帧。**只把修好的帧放进训练，错帧从 48 降到 15。只放从来没被标出的帧，是 17。两种都放，是 14。**两种帧都有效，所以不需要给它们排名，直接把两种帧都放进训练集。

**English**: Which frames help? On four videos we trained three versions and counted wrong frames on 136 hand-labeled frames. **With only the repaired frames in training, the wrong frames fall from 48 to 15. With only the frames that were never flagged, 17. With both, 14.** Both kinds are effective, so we do not need to rank them. We put both into the training set.


---

## Slide 13: Result on all 19 videos（约 60 秒）

*主结果：266 → 88，18 个视频变好；真值帧 23 → 8。*

*看屏幕的顺序：① 第 1 条前半：629 张人工标注的检验帧，主要从被标出的帧里抽 ② 图：每个视频两根柱，灰是循环之前（平台点的模型），粉是一圈之后 ③ 第 1 条后半：266 → 88 ④ 第 2 条：19 个视频里 18 个变少，没有变多的 ⑤ 第 3 条：真值帧 23 → 8 ⑥ 结论：一圈去掉约三分之二的错帧。*

**中文**：现在是主要结果，全部 19 个视频。为了检验这个循环，我们人工新标了一批帧，每个视频大约 30 帧，一共 629 帧。这些帧主要是从被标出的帧里抽的，所以数字看起来偏高。**每一对柱子是一个视频。灰色是起点的模型，也就是平台点的模型，循环之前。粉色是循环一圈之后。**错帧从 266 降到 88。19 个视频里 18 个错帧变少了，没有一个变多。在 1,330 张真值帧上，错帧从 23 降到 8。所以循环一圈就去掉了大约三分之二的错帧，而且没有多标一帧。

**English**: Now the main result, on all 19 videos. To check the loop, we labeled new frames by hand, about 30 per video, 629 in total. We drew them mostly from flagged frames, so the counts look high. **Each pair of bars is one video. Grey is the starting model: the plateau model, before the loop. Pink is after one turn.** The wrong frames fall from 266 to 88. 18 of the 19 videos have fewer wrong frames, and none has more. On our 1,330 truth frames, the wrong frames go from 23 to 8. So one turn of the loop removes about two thirds of the wrong frames, with no extra labeling.


---

## Slide 14: ★ Do more turns help?（约 50 秒）

*（15 分钟版跳过）只说一件事：第一圈之后错帧不再降，普通帧的误差却慢慢变大，所以只用一圈。*

*看屏幕的顺序：① 第 1 条：第二圈，错帧 98 → 91，少的 7 帧在随机种子的噪声（约 14 帧）之内，没看到效果 ② 图和第 2 条：四个视频真值帧上的中位误差；只看斜线的柱子，粉、紫、棕是第 1、2、3 圈，一圈比一圈高；19 个视频里 16 个 ③ 第 3 条：只用一圈。*

**中文**：多跑几圈有没有用？在全部 19 个视频上，第二圈让检验帧里的错帧从 98 变成 91。少了 7 帧，但这在随机种子的噪声范围之内，噪声大约是 14 帧。所以我们没看到效果。而且多跑是有代价的。**这张图是四个视频在真值帧上的中位误差。看斜线的柱子：粉、紫、棕是第一、二、三圈。**每多跑一圈，误差就高一点。19 个视频里有 16 个，三圈之后比一圈之后高。所以我们只用一圈。

**English**: Do more turns help? On all 19 videos, the second turn changes the wrong check frames from 98 to 91. Seven frames is inside the random-seed noise, about 14 frames. So we saw no effect. And there is a cost. **The figure shows the median error on the truth frames, for four videos. Look at the hatched bars: pink, purple and brown are turns one, two and three.** The error creeps up with every turn. On 16 of 19 videos it is higher after three turns than after one. So we use one turn.


---

## Slide 15: How many frames are still wrong（约 80 秒）

*只说一件事：按层抽样估整段；视频 15：3.2% → 1.2%；上限还有约 6%。*

*看屏幕的顺序：① 第 1 条：每一帧分到五层，每层抽一些帧人工标注 ② 左图：每层有多大，87% 的帧在稳定层 ③ 右图：灰是平台点的模型，粉是一圈之后；稳定层 80 帧里 0 帧错；每次都被标出的那一层 19 帧里 17 → 10 ④ 第 2 条：整段视频 3.2% → 1.2% ⑤ 第 3 条：稳定层只查了 80 帧，上限还有约 6%。*

**中文**：那么整段视频里还有多少帧是错的？这是我们对视频 15 的估计。每一帧按它在各圈里被标出的次数，分到五层之一。**左图是每一层有多大：87% 的帧从来没被 fitting 或 PCA 标出，而且很稳定。****右图：从每一层取一些帧，人工标注。灰色是平台点的模型，粉色是循环一圈之后。**在稳定的那一层，80 帧里 0 帧错。在每次都被标出的那一层，循环之前 19 帧里 17 帧错，之后是 10 帧。按每一层的大小加权，循环之前整段视频有 3.2% 的帧是错的，之后是 1.2%。要提醒一点：稳定的那一层只查了 80 帧，所以上限仍然有大约 6%。

**English**: So how many frames of a whole video are still wrong? Here is our estimate for video 15. Every frame goes into one of five layers, by how often it was flagged across the turns. **On the left is the size of each layer: 87 percent of the video is never flagged by fitting or PCA, and stable.** **On the right, we take frames from each layer and label them by hand. Grey is the plateau model, pink is after one turn.** In the stable layer, 0 of 80 frames are wrong. In the layer that is flagged every time, 17 of 19 are wrong before the loop, and 10 after. Weighted by the size of the layers, that is 3.2 percent of the whole video before the loop, and 1.2 percent after. One caution: we checked only 80 stable frames, so the upper limit is still about 6 percent.


---

## Slide 16: Do we need active learning?（约 85 秒）

*只说一件事：20 帧直接进循环，整段错帧 0.3% 到 1.3%，错帧不比平台点多，但点稍微不准一点（中位误差略高）；只有 4 个视频。图：每个视频左边一组是直接循环，右边一组是平台点加循环。*

*看屏幕的顺序：① 标题的问题：真的要标到平台点吗 ② 第 1 条和图：每个视频左边一组是 20 帧直接循环（深灰、粉、紫、棕），右边一组是平台点（黑）加循环（斜线）；第 2、3 圈只作参考 ③ 第 2 条：粉色实心 0.3 到 1.3%，不比黑色高，区间重叠 ④ 第 3 条：中位误差高 0.1 到 0.5 个点，点稍微不准一点 ⑤ 结论：20 帧加循环可能就够了。*

**中文**：有了这个估计，就可以问一个新问题：真的需要一直标到平台点吗？这里我们标到 20 帧就停，直接开始循环，目前做了四个视频。**每个视频左边一组是直接循环这条路。深灰是 20 帧的模型，粉、紫、棕是循环的第 1、2、3 圈。右边一组从黑色的平台点模型开始，它用了 40 到 80 帧标注。斜线的柱子是它之后的循环。**图上也画了第二圈和第三圈的结果，作为参考；它们和第一圈的差别都在区间之内，这也再次说明不需要更多圈。我们只用第一圈。粉色实心的柱子，也就是 20 帧加一圈循环，在 0.3% 到 1.3% 之间，四个视频上都不比黑色高。细线是 95% 区间，它们大部分是重叠的。有一点稍差：四个视频上中位误差都高了眼宽的 0.1 到 0.5 个百分点。所以只标 20 帧，点会稍微不准一点。但 20 帧加上循环可能就够了。

**English**: A new question: do we need to label up to the plateau at all? Here we stop at 20 labels and start the loop directly, on four videos so far. **In each video, the left group is this direct route. Dark grey is the 20-label model. Pink, purple and brown are turns one, two and three. The right group starts from the plateau model in black, with 40 to 80 labels. The hatched bars are the loop after it.** Turns two and three are shown for reference. They stay inside the intervals of turn one: again, no need for more turns. The solid pink bars, 20 labels and one turn, are between 0.3 and 1.3 percent, never higher than the black bars. The 95 percent intervals overlap widely. One thing is slightly worse: the median error is 0.1 to 0.5 points higher on all four videos. So the points are slightly less accurate. But 20 labels and the loop may be enough.


---

## Slide 17: What you get: pupil area, eye opening, position（约 75 秒）

*只说一件事：逐帧的原始曲线，来自循环一圈之后的模型；面积误差 5.1%。图：视频 16 整段，四行。*

*看屏幕的顺序：① 图注：视频 16 整段，循环一圈之后的模型 ② 第 1 行和第 1 条：瞳孔面积，中位误差 5.1% ③ 第 2 行和第 2 条：睁眼高度，尖刺是眨眼，每只小鼠一个阈值，Pluto 94%、Terra 90% ④ 第 3、4 行：置信度和位置 ⑤ 第 3 条：原始曲线，不平滑，不删帧，仍被标出的帧带标记。*

**中文**：最后，你们能拿到什么？这是视频 16 整段的曲线，一共 20 分钟。它们来自循环一圈之后的模型。**第一行是瞳孔面积**，由四个瞳孔点的椭圆算出，在测试帧上中位误差是 5.1%。**第二行是眼睛睁开的高度**，就是两个眼睑点之间的距离。往下的尖刺是眨眼。低于每只小鼠各自的阈值，就算眼睛没有睁开。这个判断和标注者一致的比例，Pluto 是 94%，Terra 是 90%。**最后两行是置信度和瞳孔的位置。**这些都是原始曲线：每一帧都在，没有平滑，也没有删帧。仍然被标出的帧会带一个标记，怎么处理由你们决定。

**English**: Finally, what do you get? These are the traces of video 16, all 20 minutes. They come from the model after one turn of the loop. **The first row is the pupil area**, from the ellipse through the four pupil points. Its median error on our test frames is 5.1 percent. **The second row is the eye opening**, the distance between the two eyelid points. The sharp dips are blinks. Below one threshold per mouse, the eye counts as not open. This agrees with the labeler on 94 percent of the judged frames for Pluto, and 90 for Terra. **The last two rows are the confidence and the pupil position.** All of this is raw: every frame, no smoothing, no frame removed. Frames that are still flagged keep a flag, so you decide how to treat them.


---

## Slide 18: ★ Related work（约 55 秒）

*（15 分钟版跳过）每个零件都有人做过；没找到一样的组合；是新组合，不是新想法。*

*看屏幕的顺序：顺着表格一行一行往下。① DeepLabCut：有挑可疑帧的规则，但由人重新标 ② DeepFly3D：取多个峰，修正后再训练，但要 7 台相机，约 6,000 帧是人手改的 ③ Lightning Pose：用可信的帧再训练，但多台相机加平滑 ④ 瞳孔工具：坏帧删掉或平滑 ⑤ 最后一行是我们：一台相机，不平滑，修复不用人；没找到一样的工作；新组合，不是新想法。*

**中文**：流程里的每一部分都有人做过。DeepLabCut 有挑可疑帧的规则，但这些帧要人重新标。DeepFly3D 取热图的多个峰，并用修正过的帧再训练，但它需要七台相机，而且仍然有大约六千帧是人手改的。Lightning Pose 那个组用可信的帧再训练，但用了多台相机和时间平滑。瞳孔工具把坏帧删掉，或者平滑掉。最后一行是我们：只有一台相机，不做平滑，修复这一步没有人参与。我们没有找到完全一样的工作。这是一个新的组合，不是一个新的想法。

**English**: Every part of the pipeline exists somewhere. DeepLabCut has rules to pick suspicious frames, but a person relabels them. DeepFly3D takes several heat-map peaks and retrains on corrected frames. But it needs seven cameras, and people still corrected about six thousand frames by hand. The Lightning Pose group retrains on confident frames, but with several cameras and smoothing over time. Pupil tools delete or smooth the bad frames. Ours is the last row: one camera, no smoothing, and no person in the repair step. We did not find identical work. It is a new combination, not a new idea.


---

## Slide 19: Summary, and what is still open（约 75 秒）

*四句总结 + 两个没解决 + 下一步。最后说 Thank you。*

*看屏幕的顺序：左栏从上到下四条：标注 20 到 40 帧；找帧，23 帧全找到，标出约 4%；修复加一圈，266 → 88，一圈就够；整段视频还有 0.3 到 2.9%。右栏从上到下：闭眼的帧没修；不做主动学习，点稍微不准，只有 4 个视频；下一步。最后说 Thank you。*

**中文**：总结一下。一个新视频需要 20 到 40 帧标注。fitting 和 PCA 这两种信号能找出全部已知的错帧，只标出大约 4% 的视频。修复用的是模型自己的热图；再训练一圈，检验帧里的错帧从 266 降到 88，没有多标一帧。一圈就够：多跑的圈没有带来更多改进。在我们查过的四个视频上，循环一圈之后整段视频里还有 0.3% 到 2.9% 的帧是错的。还有两件事没解决。闭眼的帧没有修。不做主动学习，点会稍微不准一点，而且目前只有四个视频。下一步，我们会在修复里试更多的候选位置，并把对照扩到更多视频。谢谢大家，欢迎提问。

**English**: To sum up. A new video needs 20 to 40 labels. Two signals, fitting and the PCA, find all the known wrong frames and flag about 4 percent of a video. The repair uses the model's own heat map, and one turn of retraining cuts the wrong check frames from 266 to 88, with no new labels. One turn is enough: more turns gave no further gain. On the four videos we checked, 0.3 to 2.9 percent of the frames are still wrong after one turn. Two things are still open. Closed-eye frames are not repaired. And without active learning the points are slightly less accurate, with only four videos so far. Next, we will try more candidate positions in the repair, and run the control on more videos. Thank you. I'm happy to take questions.


---

## 备用页 / Backup slides（被问到才翻）

**20. Backup: model and settings**
中文：所有模型的设置。
English: Settings of every model in the talk.

**21. Backup: backbone**
中文：为什么用 ResNet-50：第一个视频上五种里测试误差最低，而且快。
English: Why ResNet-50: lowest test error of the five on the first video, and fast.

**22. Backup: the eight points on each mouse**
中文：每只小鼠一帧上的 8 个点。
English: The eight points on one frame of each mouse.

**23. Backup: labels per video and error at the plateau**
中文：和正片同样的数字，每个视频一根柱。
English: The same numbers as the main slide, one bar per video.

**24. Backup: a first batch of 5 or 10 labels**
中文：第一批少标一些。
English: Fewer labels in the first batch.

**25. Backup: error and confidence of each point**
中文：每个点的误差。
English: Per-point error.

**26. Backup: all 23 wrong truth frames**
中文：所有错的真值帧。
English: Every wrong truth frame.

**27. Backup: the two signals on the truth frames**
中文：两种信号在真值帧和全部帧上。
English: Both signals on the truth frames and on all frames.

**28. Backup: other signals for finding wrong frames**
中文：为什么选 fitting 和 PCA。
English: Why fitting and PCA.

**29. Backup: acceptance checks compared**
中文：形状验收是怎么选的。
English: How the shape check was chosen.

**30. Backup: repairs checked by eye**
中文：整段视频上的人眼核对。
English: Check by eye on the whole videos.

**31. Backup: more repair examples**
中文：例子。
English: Examples.

**32. Backup: three turns of the loop, all 19 videos**
中文：第一圈减少错帧；第二圈没看到效果；第三圈还不能判断。
English: Turn 1 reduces wrong frames; turn 2: no effect seen; turn 3: not judged yet.

**33. Backup: the hand-labeled frames, three sets**
中文：三套人工标注的帧，都从不用于训练。
English: Three sets of hand-labeled frames. None of them is ever trained on.

**34. Backup: how the check frames were drawn**
中文：每个视频在第 2 圈之后抽一次，按哪些模型标出这一帧分五层。
English: One draw per video after turn 2, in five layers by which models flag the frame.

**35. Backup: how the whole-video sample was drawn**
中文：每个视频在三圈都跑完后随机抽一次，标一次，所有模型共用。
English: One random sample per video after all three turns, labeled once and reused for every model.

**36. Backup: which frames go into training, two turns**
中文：只放修好的帧就有效；三个版本接近。
English: Repaired frames alone are effective; the three versions are close.

**37. Backup: 20 labels and the loop against the plateau, four models**
中文：比较所涉及的四个模型。
English: The four models that the comparison is about.

**38. Backup: moving the 14% line**
中文：对这条线位置的敏感性。
English: Sensitivity to the line.

**39. Backup: next step, more candidate positions**
中文：只改了修复这一步；没有训练，没有新标注。还没有在整段视频上跑。
English: Only the repair step changes; no training and no new labels. Not yet run on whole videos.

**40. Backup: a second network on the same labels**
中文：两种网络错的帧有重叠，所以不是独立的。
English: Two networks fail on overlapping frames, so they are not independent.

**41. Backup: 30 seconds of the traces**
中文：逐帧看一次眨眼，没有平滑。
English: A blink frame by frame, no smoothing.

**42. Backup: pupil area on every video**
中文：不同算法、不同视频的面积误差。
English: Area error by rule and by video.

**43. Backup: eye opening and the threshold per mouse**
中文：每只小鼠的眨眼阈值。
English: Blink threshold per mouse.

---

## 可能被问的问题 / Likely questions（回答一两句就够）

**Q1. 为什么不做时间平滑？ / Why no smoothing over time?**
中文：这些信号之后要和脑信号逐帧对比。平滑会把相邻的帧混在一起，时间就不准了。所以我们只改被标出的帧，而且每次只改这一帧自己。
English: The signals are later compared with brain signals frame by frame. Smoothing mixes neighbouring frames, so the timing is no longer exact. So we only change flagged frames, and each one on its own.

**Q2. 可是 fitting 不是用了时间吗？ / But fitting uses time, doesn't it?**
中文：对，但只用来把一帧标出来，从来不用它去改数值。修复用的是这一帧自己的热图。
English: Yes, but only to flag a frame. It never changes a value. The repair uses the heat map of that frame alone.

**Q3. 为什么不直接多标一些帧？ / Why not simply label more frames?**
中文：到平台点之后，再多标误差也不降了。剩下的错帧是很少见的跳变，随便多标几帧很难碰到它们。循环不用人，一圈就把检验帧里的错帧从 266 降到 88。
English: After the plateau, more labels do not lower the error. The wrong frames that remain are rare jumps, and a few more labels rarely hit them. The loop needs no person, and one turn cuts the wrong check frames from 266 to 88.

**Q4. 14% 这条线是怎么定的？ / How did you choose the 14 percent line?**
中文：是从直方图上读出来的。主体在眼宽的 13% 左右结束，12.7% 到 15.3% 之间一帧都没有。所以线稍微移动一点，结果不变。
English: We read it off the histogram. The main group ends at about 13 percent of the eye width, and there is no frame between 12.7 and 15.3 percent. So moving the line a little does not change the result.

**Q5. 修复到底有没有用？ / Does the repair really help?**
中文：有。只把修好的帧放进训练，四个视频上错帧就从 48 降到 15。只放没被标出的帧是 17，两种都放是 14。三者很接近，所以我们不排名。
English: Yes. With only the repaired frames in training, the wrong frames on four videos fall from 48 to 15. With only the frames never flagged it is 17, and with both 14. The three are close, so we do not rank them.

**Q6. 剩下的错帧是什么样的帧？ / What are the frames that are still wrong?**
中文：它们几乎都在每次都被标出的那一层。主要是眼睛闭着或半闭的帧、好几个点同时被甩走的帧，还有瞳孔边缘模糊的视频。从来没被标出的稳定帧里，错帧非常少：四个视频一共查了 304 帧，只有 1 帧是错的。
English: Almost all of them are in the layer that is flagged every time. They are mostly frames with a closed or half-closed eye, frames where several points are thrown at once, and videos with a blurry pupil edge. In the stable frames that are never flagged, wrong frames are very rare: of 304 such frames checked on four videos, 1 was wrong.

**Q7. 换一只新小鼠要多少帧？ / How many labels does a new mouse need?**
中文：新小鼠需要自己的标注，但 20 帧就能起步。第二只小鼠没有标注时误差是 208 像素，标 20 帧后是 10 像素。第三只小鼠没有标注时就只有 26 像素了，因为模型已经见过两只。
English: A new mouse needs its own labels, but 20 are enough to start. For the second mouse the error was 208 pixels with no labels and 10 pixels after 20 labels. For the third mouse it was only 26 pixels with no labels, because the model had already seen two mice.

**Q8. 换一台设备或者别的相机呢？ / What about another rig or camera?**
中文：还没有试过。所有阈值都用眼宽做单位，不是像素，所以应该能直接用，但这一点还需要验证。
English: We have not tested that. All thresholds are in units of the eye width, not pixels, so they should carry over. But this still needs to be checked.

**Q9. 一个视频要花多少时间？ / How long does one video take?**
中文：人只需要标 20 到 40 帧，模型先预标，人再改。机器这边，一圈是训练约 101 分钟，预测整段视频约 88 分钟，在一台笔记本上。
English: A person labels 20 to 40 frames; the model pre-labels them and the person corrects. For the computer, one turn is about 101 minutes of training and about 88 minutes to predict the whole video, on a laptop.

**Q10. 和 Lightning Pose、Facemap 比怎么样？ / How does it compare with Lightning Pose or Facemap?**
中文：我们还没有做正面的比较。这些工具用了时间平滑或者多台相机，我们的条件是单相机、不平滑。这个比较在待办里。
English: We have not run a head-to-head comparison yet. Those tools use smoothing over time or several cameras. Our setting is one camera and no smoothing. This comparison is on our list.

**Q11. 为什么第二圈没有用？ / Why does a second turn not help?**
中文：第一圈之后还错的帧，基本就是每一圈都被标出的那些帧。它们修不好，就一直不进训练集，所以模型从来没见过它们的正确样子。下一步试更多的候选位置，就是为了这些帧。
English: The frames still wrong after turn one are mostly the frames that are flagged in every turn. They cannot be repaired, so they never enter the training set, and the model never sees a correct example of them. Trying more candidate positions is meant for these frames.

**Q12. 瞳孔上缘被眼睑挡住的时候怎么办？ / What if the eyelid covers the top of the pupil?**
中文：标注者按椭圆来估计上点的位置。上点确实是最不准的一个点。但用四个点算面积，误差是 5.1%，不用上点是 8.6%，所以还是用四个点更好。
English: The labeler estimates the top point from the ellipse. The top point is the least accurate of the eight. But the area from four points has an error of 5.1 percent, against 8.6 percent without the top point, so four points are still better.

**Q13. 为什么不用模型自己的置信度来找错帧？ / Why not use the model's confidence to find wrong frames?**
中文：我们比过。置信度低的时候误差确实更大，但要找出全部错帧，它会误标更多对的帧。fitting 和 PCA 误标得最少。备用页里有这张图。
English: We compared it. Low confidence does go with larger error. But to find all the wrong frames, it flags more right frames by mistake. Fitting and the PCA flag the fewest. There is a backup slide on this.

**Q14. 眨眼的时间过程分析了吗？ / Did you analyse the timing of blinks?**
中文：还没有。现在是逐帧判断眼睛睁没睁开。一次眨眼的开始、结束和频率，是下一步单独的分析。
English: Not yet. For now we judge frame by frame whether the eye is open. The start, the end and the rate of blinks are a separate analysis, still to do.

**Q15. 为什么用 ResNet-50？ / Why ResNet-50?**
中文：在第一个视频上我们比了五种网络。ResNet-50 的测试误差最低，训练也快。备用页里有图。
English: We compared five backbones on the first video. ResNet-50 had the lowest test error, and it trains fast. There is a backup slide.

**Q16. 代码和结果在哪里？ / Where are the code and the results?**
中文：都在项目的 GitHub 仓库里，还有一个网页，写了每一步的做法和数字。我可以把链接发给大家。
English: Everything is in the project's GitHub repository, and there is a web page that documents every step and every number. I can share the link.

---

## 术语自查 / Glossary（只给自己看）

- **plateau**（平台点）：再多标误差也不降的那一步。读作 pla-TOE。
- **truth frames**（真值帧）：每个视频 70 张（50 测试 + 20 验证），人工标注，从不训练。共 1,330 张。
- **check frames**（检验帧）：每一圈之后新标的帧，主要从被标出的帧里抽。第一圈 629 张。
- **blind frames**（盲标帧）：循环开始前抽好的 34 张，标的人看不到模型的点。四个视频共 136 张。
- **flagged**（被标出）：被 fitting 或 PCA 认为不可信。说标出率时要带上 (fitting + PCA)。
- **fitting**（fitting）：时间序列模型预测点的位置，偏离大于眼宽的 14% 就标出。
- **PCA**（PCA）：读作 P-C-A。眼睛形状的主成分分析，形状不合理就标出。
- **heat map / second peak**（热图 / 第二个峰）：模型对每个点输出的分数图；最高峰是它报的位置，第二峰常常是对的位置。
- **turn**（圈）：找帧、修复、再训练、再预测，算一圈。
- **layer**（层）：按被标出的次数把整段视频的帧分成五层，用来估整段的错帧比例。
- **eye width**（眼宽）：两个眼角的距离（视频中位数），392 到 493 像素。
- **ellipse**（椭圆）：读作 i-LIPS。
