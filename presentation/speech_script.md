# Speaker Script / 演讲稿: Mouse eye tracking with few labels per video

20 分钟版：18 页正片，约 1495 秒（24.9 分钟，2791 个英文词）。15 分钟版：跳过标 ★ 的 4 页，剩 14 页，约 1190 秒（19.8 分钟，2225 个词）。语速按每分钟 112 个词。后面是备用页（只在被问到时用）。每页先中文、后英文，意思一样，英文可以直接照着念。

20-minute version: 18 slides, about 1495 s (2791 words). 15-minute version: skip the 4 slides marked ★, about 1190 s (2225 words). Bold = said while pointing at the screen.

一句话主线：组里需要逐帧都对的瞳孔和眨眼信号 → 每个新视频只标 20 到 40 帧 → 不用标注找出不可信的帧 → 用模型自己的热图修、用形状验收 → 用这个视频自己的帧再训练一次 → 整段视频里大约 1% 的帧还是错的 → 输出逐帧的瞳孔面积、睁眼高度和位置。

记号：**加粗** = 指着屏幕说的句子；*灰色斜体* = 只给自己看的提示；★ = 15 分钟版跳过。

脱稿的办法：每一页的话都按屏幕上的顺序讲（标题 → 图 → 要点从上到下 → 最后一句结论），讲稿里的每句话在屏幕上都有对应的东西。每页的“看屏幕的顺序”就是这一页的提纲：眼睛按这个顺序看屏幕，看到哪里说哪里。

时间（秒）：1 Title 50，2 What the lab needs 45，3 Data and the eight points 105，4 The pipeline 110，5 Labels needed per new video 75，6 ★Do new videos hurt the earlier ones? 110，7 What counts as a wrong frame 115，8 Finding wrong frames without labels 110，9 Repair: second heat-map peak, checked by shape 105，10 Retrain on the video's own frames 70，11 ★Which frames carry the gain 60，12 Result on all 19 videos 70，13 How many frames are still wrong 110，14 Do more turns help? (1) Wrong frames 80，15 ★Do more turns help? (2) Normal frames 80，16 What you get: pupil area, eye opening, position 70，17 ★Related work 55，18 Summary, and what is still open 75；合计约 1495 秒（不含 ★：1190 秒）。

---

## Slide 1: Title（约 50 秒）

*开场：我是谁，和谁做，标题两行，讲四步。*

*看屏幕的顺序：① 下半屏：名字、学校、和 Kaiwen 合作 ② 标题第一行：每个视频只标少量帧 ③ 标题第二行：自己找出并修复错帧 ④ 报四步：标多少、怎么找、怎么修、拿到什么。*

**中文**：大家好，我是李志恒，明尼苏达大学的本科生，和 Kaiwen 一起做小鼠眼睛 8 个关键点的追踪。我们做了一套流程：每个视频人只标很少的帧，流程自动找出并修复自己的错帧。主要的目标是降低误差，让输出可靠。我分四步讲。第一，一个新视频要标多少帧。第二，怎么找出错的帧。第三，怎么修。第四，最后你们能拿到什么。

**English**: Hi everyone, I'm Zhiheng, an undergraduate from the University of Minnesota. I work with Kaiwen on tracking eight key points of the mouse eye. We built a pipeline. A person labels only a few frames per video, and the pipeline finds and repairs its own wrong frames automatically. Our main goal is to lower the error, and make the output reliable. I'll go in four steps. First, how many labels a new video needs. Second, how we find wrong frames. Third, how we repair them. And fourth, what you get in the end.


---

## Slide 2: What the lab needs（约 45 秒）

*只说一件事：每一帧都要对，所以不做平滑；留下两个问题。*

*看屏幕的顺序：① 左图：一帧原始图像（头部固定，红外相机）② 右边第 1 条：每一帧要三样东西 ③ 第 2 条：和脑信号逐帧对比，所以不平滑 ④ 问题一 ⑤ 问题二。*

**中文**：我从目标讲起。组里用红外相机拍小鼠的眼睛，头是固定的。**左边是一帧原始图像。**每一帧我们要三样东西：瞳孔大小、眨眼、眼睛的位置。之后它们要和脑信号逐帧对比，所以不做时间平滑。这样就有两个问题。第一，人要标多少帧？第二，模型跑完之后，哪些帧可以信？

**English**: I'll start with the goal. The lab uses an infrared camera to capture the mouse eye, with the head fixed. **On the left, this is one raw frame.** What we want from each frame is three things: pupil size, blinks, and eye position. Later they will be compared with brain signals, frame by frame, so we do not smooth over time. And this leaves us two questions. First, how many frames does a person need to label? And second, after the model runs, which frames can we trust?


---

## Slide 3: Data and the eight points（约 105 秒）

*数据规模 + 8 个点是什么；最后放视频。*

*看屏幕的顺序：① 下面第 1 条：数据规模 ② 右图和第 2 条：红色四个瞳孔点，瞳孔当成椭圆 ③ 第 3 条：蓝色四个点 ④ 第 4 条：每个点都有明确的定义，所有视频一样（细节在备用页）；两个眼角的距离 = 眼宽，是误差和阈值的单位 ⑤ 最后点左边的视频：原始输出，半速，瞳孔在变，一次眨眼。*

**中文**：先看数据。到现在我们有 3 只小鼠，19 个视频，一共 131 万帧。大部分视频长 20 分钟，每秒 60 帧。**右边这张图是我们怎么标的，一共 8 个点。**我们把瞳孔当成一个椭圆，就是这个红圈。**四个红点是它的上、下、左、右**，它们给出瞳孔大小。**四个蓝点是上眼睑、下眼睑和两个眼角**，它们给出眼睛睁开的程度。每个点我们都写了明确的定义，所有视频都用同一套。比如眼角，是两条眼睑边缘相交的地方，取阴影和反光的外侧。细节在备用页里。两个眼角之间的距离就是眼宽。它很稳定，所以大部分误差和阈值用它做单位，这样同一套方法可以用到其他视频和小鼠上。**左边是模型的原始输出**，半速播放，没有做平滑。可以看到瞳孔大小在变，还有一次眨眼。

**English**: First, the data. So far we have 3 mice and 19 videos, 1.3 million frames in total. Most videos are 20 minutes, at 60 frames per second. **On the right is how we label them, with eight points.** We treat the pupil as an ellipse, the red circle here. **The four red points are its top, bottom, left and right.** They give the pupil size. **The four blue points are the eyelid top, the eyelid bottom, and the two corners.** They give the eye opening. We wrote a clear definition for every point, and we use the same one for all the videos. For example, a corner is where the two eyelid margins cross, on the outer side of the shadow and the reflections. The details are in the backup slides. The distance between the two corners is the eye width. It is quite stable, so we use it as the unit for most errors and thresholds, and the same method can carry over to other videos and mice. **On the left is the raw output of the model**, at half speed, with no smoothing. You can see the pupil change size, and one blink.


---

## Slide 4: The pipeline（约 110 秒）

*两段：先橙色（主动学习，到误差不再下降），再蓝色（找错、修复、再训练，不加标注）；虚线 = 跑了三圈，多跑没有更多改进，一圈就够；每圈之后人工抽查。*

*看屏幕的顺序：跟着图上的数字走。① 橙色：框 1 标 20 帧，框 2 训练并预测每一帧，上面的箭头是 jump 规则加聚类再挑 20 帧，一直到误差不再下降 ② 蓝色（不加标注）：框 3 找，框 4 修，框 5 再训练（放进两种帧：框 3 没标出的、框 4 修好的），这是一圈 ③ 虚线：跑了三圈，一圈就够 ④ 最下面的框：每圈之后人工抽查。*

**中文**：这是整个流程，分橙色和蓝色两段。**橙色是主动学习。**一开始，人在新视频上标 20 帧，训练模型，预测每一帧。每个视频还有 70 帧真值帧，人工标注，从不进训练，用来量误差。然后用 DeepLabCut 的 jump 规则标出点突然跳变的可疑帧，聚类后再挑 20 帧标注，加进训练集再训练。一直重复到误差不再下降。**这之后才进入蓝色：自动修复，不需要新的标注。**框 3 用 fitting 和 PCA 找出不该信的帧。框 4 用模型自己的热图和形状检查，把错的点修好。框 5 把从没被标出的帧和修好的帧放进训练集，再训练一次，得到新模型。**这就是一圈。**箭头是虚线，因为我们也跑了第二、第三圈，没有看到更多改进，一圈就够。每圈之后，我们人工标一批新的帧来检查结果。

**English**: This is the whole pipeline. It has two stages, orange and blue. **The orange stage is active learning.** At the beginning, a person labels 20 frames of a new video. We train the model and predict every frame. Each video also has 70 truth frames. They are labeled by hand and never used for training, so we can measure the error on them. Then the jump rule in DeepLabCut flags suspicious frames, where a point suddenly jumps. We cluster them, pick 20, label them, and train again. We repeat this until the error stops improving. **Only then we enter the blue stage: automatic repair, with no new labels.** Box three finds the frames we should not trust, with fitting and PCA. Box four repairs the wrong points, with the model's own heat map and a shape check. Box five puts the frames that were never flagged and the repaired frames into the training set, and we train again. **That is one turn of the loop.** The arrow is dashed, because we also ran a second and a third turn and saw no further gain. So one turn is enough. After each turn, we label a new sample by hand to check the result.


---

## Slide 5: Labels needed per new video（约 75 秒）

*只说一件事：19 个视频里 16 个，40 帧以内就到平台。图：一块一个视频，彩色线是这个视频自己的下降。*

*看屏幕的顺序：① 标题的问题和第 1 条：每次标 20 帧，误差不再下降就停，这个点叫平台点 ② 图：一块一个视频，横轴是标注数，纵轴是误差 ③ 彩色线、灰线、空心圈 ④ 图上的字：视频 1，208 → 10 px ⑤ 第 2 条：19 个里 16 个，40 帧以内。*

**中文**：第一个问题，一个新视频要标多少帧？看这张图。**一块是一个视频。黑线把图分成三只小鼠：A、Pluto 和 Terra。**横轴是这个视频的标注数，纵轴是它测试帧上的误差，对数坐标。**彩色的线是这一块的视频。空心圈是起点，这时模型还没有这个视频的标注。**比如看视频 1。一开始误差是 208 像素，标了 20 帧之后降到 10 像素。大多数视频的误差在前 20 帧就降下来，然后变平。变平的地方我们叫平台点。19 个视频里有 16 个，40 帧或更少就到平台点。

**English**: First question: how many labels does a new video need? Let's look at this graph. **One block is one video. The black lines divide the graph into three mice: mouse A, Pluto and Terra.** The x-axis is the number of labels of that video. The y-axis is the error on its test frames, on a log scale. **The coloured line is the video of that block. The open circle is the start, when the model has no labels from this video yet.** For example, look at video 1. At the beginning the error is 208 pixels. After we label 20 frames, it goes down to 10. In most videos the error goes down with the first 20 labels, and then it stays flat. We call that point the plateau. 16 of the 19 videos reach it with 40 labels or fewer.


---

## Slide 6: ★ Do new videos hurt the earlier ones?（约 110 秒）

*（15 分钟版跳过）只说一件事：同一张图，每个视频一种颜色画到最后，线是平的，新视频不伤旧视频。*

*看屏幕的顺序：① 标题的问题，先说答案：不会 ② 和上一页是同一张图，颜色不同：一块一个视频，纵轴是测试帧误差 ③ 一条线 = 在同一个视频上测，变的是模型；加入它的标注之后才有颜色 ④ 指着视频 13 的黄线：之前是灰的，加了标注误差降下来，之后基本是平的 ⑤ 第 2 条：19 个里有 18 个和自己平台点相差不到 20% ⑥ 最下面那条线的两个箭头：视频 3，3.4 和 3.5 px，只差 3% ⑦ 结论：一个模型用于所有视频。*

**中文**：下一个问题也很重要：加入新视频的标注，会让模型在旧视频上变差吗？答案是不会。**这和上一页是同一张图，只是颜色不同。一块还是一个视频，纵轴还是测试帧上的误差。**一条线，是在同一个视频上的测试。所以沿着这条线，测试帧不变，变的只有模型。加入这个视频的标注之后，线才有颜色。**拿视频 13 举例，这条黄线。在它自己的那一块之前，它是灰色的：我们已经在它上面测试，但模型还没见过它的标注。加入标注之后，误差降下来，然后基本一直是平的。**我们也拿最后一个模型，和每个视频自己的平台点比较。19 个视频里有 18 个，相差不到 20%。**比如最下面这条线，视频 3。它自己的平台点是 3.4 像素，最后一个模型是 3.5 像素，只差 3%，远小于 20%。**所以一个模型就可以用于所有视频。

**English**: The next question is also very important. When we add labels from new videos, does the model get worse on the earlier ones? The answer is no. **This is the same graph as the last one, but with different colours. Each block is still one video, and the y-axis is still the error on the test frames.** One line is the test on one video. So along the line, the test frames stay the same. The only change is the model. The line gets its colour only after the labels from that video are added. **Take video 13 as an example, the yellow line here. Before its own block, it is grey. We already test on it, but the model has never seen its labels. Then we add its labels, the error goes down, and after that it stays mostly flat.** We also compared the last model with each video's own plateau. For 18 of the 19 videos, the difference is within 20 percent. **For example, the lowest line is video 3. Its own plateau is 3.4 pixels, and the last model is 3.5. That is only 3 percent, far below 20.** So one model can work for all the videos.


---

## Slide 7: What counts as a wrong frame（约 115 秒）

*只说一件事：错帧不是小误差，是点跳到了别的地方；线在眼宽的 14%。*

*看屏幕的顺序：① 过渡：主动学习讲完，进入第二阶段，自动修复；要修错帧，先要定义什么是错帧 ② 思路：找一条线，把小误差和真的错分开 ③ 直方图：横轴是误差（除以眼宽，对数坐标），纵轴是帧数，共 1,330 帧真值帧 ④ 蓝色一大群在 2% 左右，右边红色 23 帧 ⑤ 中间有空档，线画在 14%，约 61 px ⑥ 下面三张：绿是人，红是模型，点跳到了别的结构上。*

**中文**：到现在为止，主动学习讲完了。接下来进入第二阶段，自动修复。这一段的主要目标，是修好错帧。所以先要定义：什么算错帧？我的想法是找一条线，把小误差和真的错分开。小误差就是噪声范围内的误差，连人眼都很难说准确的位置在哪里。**所以我画了这张直方图，用的是全部 1,330 帧真值帧。横轴是一帧的误差，除以眼宽，对数坐标。纵轴是有多少帧。**大部分帧在 2% 左右，形状像一个钟形。**但是最右边有一块红色的，这些帧的误差非常大，一共 23 帧。**两群中间有一个空档，一帧都没有。所以我把线画在这里，眼宽的 14%，大约 61 像素。这个空档是有意义的。**看下面三张图：绿色是人工标注，红色是模型的输出。**点跳到了别的结构上，比如从瞳孔边缘跳到了毛上。所以这不是小误差，是真的错了。

**English**: So far, we have finished active learning. Now we move on to the second stage, the automatic repair. The main goal here is to repair the wrong frames. So first, we need to define what a wrong frame is. My idea is to find a line that separates small errors from real mistakes. A small error is within the noise: even the human eye cannot tell the exact position. **So I drew this histogram, with all 1,330 truth frames. The x-axis is the error of a frame, divided by the eye width, on a log scale. The y-axis is the number of frames.** Most frames are around 2 percent, and the shape is like a bell. **But on the very right, there is a red part. These frames have a very large error, and there are 23 of them.** Between the two groups there is a gap, with no frames at all. So I put the line here, at 14 percent of the eye width, about 61 pixels. And this gap has a meaning. **Look at the three pictures below. Green is the human label, and red is the model output.** The point has jumped to a different structure, for example from the pupil edge to the fur. So it is not a small error. It is really wrong.


---

## Slide 8: Finding wrong frames without labels（约 110 秒）

*只说一件事：两种信号并列，都找出全部 23 帧，只标出约 4% 的帧。图：每个视频两根柱，蓝 fitting，红 PCA。*

*看屏幕的顺序：① 标题：14% 那条线要有人工标注才能量，视频的其他帧没有标注 ② 第 1 条：fitting，离前面几帧的预测太远，时间上的跳变 ③ 第 2 条：PCA，不像正常的眼睛形状 ④ 图：横轴是视频编号（下面一行小字是 PCA 用的标注帧数，不是错帧数），纵轴是被标出的比例，蓝是 fitting，红是 PCA ⑤ 第 3 条：两种都找出全部 23 帧，合起来标出 4.2%。*

**中文**：错帧已经定义好了。有人工标注，就能准确知道一帧是不是错的。但视频里大部分帧没有标注，所以我们需要一个能自动标出错帧的方法。我的方法是两种一起用：fitting 和 PCA。只要其中一种标出了，这一帧就算标出。fitting 是 DeepLabCut 里本来就有的，我做了改进，也调了阈值，让它适合我们对错帧的定义。它的原理很简单：根据前面几帧预测每个点的位置，如果模型的输出离预测很远，就标出这一帧。PCA 是我自己做的。它从人工标注的帧里学到正常的眼睛形状，如果 8 个点不符合这个形状，就标出这一帧。**这张图是每个视频有多少帧被标出。横轴是视频，纵轴是被标出的比例。蓝色是 fitting，红色是 PCA。**真值帧里有 23 张错帧，两种方法各自都全部找到了。两种合起来，只标出全部帧的 4.2%。

**English**: Now we have defined what a wrong frame is. If we have a human label, we know exactly whether a frame is wrong. But most frames in a video have no label, so we need a way to flag the wrong frames automatically. I use two methods together: fitting and PCA. If one of them flags a frame, the frame is flagged. Fitting is already in DeepLabCut. I improved it, and set the threshold to match our definition of a wrong frame. The idea is simple: it predicts each point from the past few frames, and if the model output is far away from this prediction, we flag the frame. The PCA is my own part. It learns the normal eye shape from the human labels, and if the eight points do not fit this shape, we flag the frame. **This graph shows how much of each video is flagged. The x-axis is the video, and the y-axis is the percentage of frames that are flagged. Blue is fitting, and red is PCA.** In our truth frames, there are 23 wrong frames, and each method finds all of them. Together, fitting and PCA flag only 4.2 percent of all the frames.


---

## Slide 9: Repair: second heat-map peak, checked by shape（约 105 秒）

*只说一件事：正确位置常常在第二个峰；形状合理才替换。*

*看屏幕的顺序：① 右边第 1 条：每个点有一张热图，平时取最高的峰；点错了，正确位置常常在第二个峰 ② 左边四格按 1、2、3、4 走：瞳孔左点不见了；热图上最高峰（红圈）在右上角，第二个峰（蓝圈）在眼睛里；放大看，它在瞳孔边缘上；把点移过去 ③ 第 2 条：先过形状检查才替换，几个都通过就选余量最大的 ④ 第 3 条：23 帧修好 15 帧；人眼核对 174 次里 149 次对。*

**中文**：标出可疑的帧之后，我们要修复它们。思路是这样的。对每个点，模型给的是一张热图，表示这个点在每个位置的可能性。平时我们取最高的峰。但是点错了的时候，正确的位置常常就在第二个峰。**看这个例子。第 1 格，红圈是模型的点，瞳孔左点不见了。看第 2 格，它落到了离眼睛很远的地方，在右上角。蓝圈是热图的第二个峰。第 3 格是放大图，第二个峰正好在瞳孔边缘上。第 4 格，我们把点移到了那里。**替换之前要先过形状检查：眼睛的形状必须在人工标注的范围里。如果有几个候选都通过，就选余量最大的那个。真值帧里有 23 张错帧，我们修好了 15 张。我还用人眼核对了整段视频里的 174 次修复，149 次是对的。

**English**: After we flag the suspicious frames, we want to repair them. Here is the idea. For each point, the model gives a heat map. It shows how likely the point is at each position. Normally we take the highest peak. But when the point is wrong, the right position is often at the second peak. **Let's look at this example. In picture one, the red circles are the model's points, and the pupil left point is missing. In picture two, we can see it landed far away from the eye, up here in the corner. The blue circle is the second peak of the heat map. Picture three is enlarged, and the second peak is right on the pupil edge. So in picture four, we move the point there.** Before we replace a point, it has to pass a shape check: the eye shape must be inside the range of the human labels. If several candidates pass, we take the one with the largest margin. On the truth frames, there are 23 wrong frames, and we repaired 15 of them. I also checked 174 repairs by eye, from the whole videos, and 149 of them are right.


---

## Slide 10: Retrain on the video's own frames（约 70 秒）

*只说一件事：两种帧进训练集（没被标出的每 30 帧取 1、修好的），不加人工标注。*

*看屏幕的顺序：① 先说有三类帧：蓝色从来没被标出；棕色修好并通过形状检查；中间灰字是还被标出的和闭眼的 ② 第三类不放 ③ 蓝色每 30 帧取 1（相邻的帧很像，也不想冲淡人工标注）④ 棕色放进去 ⑤ 右边：人工标注加上约 1,900 帧（两类合计），再训练，不用新标注，一圈约 3 小时。*

**中文**：修复之后，我们有三类帧。**蓝色是从来没被标出的帧。棕色是修好、并且通过形状检查的帧。**第三类是很小的一部分：仍然被标出，或者眼睛闭上了。这一类我们不放。蓝色的帧，我们每 30 帧取 1 帧，因为相邻的帧很像，放太多会冲淡人工标注。棕色的帧，修好了，我们就放进去。**所以训练集就是人工标注，加上每个视频大约 1,900 张模型的帧。**然后我们再训练一次。不需要新的人工标注，一圈大约 3 小时的机器时间。

**English**: After the repair, we have three kinds of frames. **The blue one is the frames that have never been flagged. The orange one is the frames that have been repaired, and passed the shape check.** The third one is a small part: the frames that are still flagged, or the eye is closed. We just leave them out. For the blue ones, we take every 30th frame, because nearby frames look almost the same, and too many of them would dilute the human labels. For the orange ones, we trust the repair, so we put them in. **So now the training set has the human labels, and about 1,900 model frames per video.** Then we train again. There are no new human labels, and one turn takes about 3 hours of computer time.


---

## Slide 11: ★ Which frames carry the gain（约 60 秒）

*（15 分钟版跳过）只放修好的帧就有效（48 → 15）；两种帧都有效，不用排名，两种都放。*

*看屏幕的顺序：① 说明：这个实验是在定流程之前做的，问题是哪种帧起作用 ② 4 个视频，136 帧人工标注，数错帧 ③ 灰柱：主动学习之后的模型，48 帧错 ④ 棕柱：只放修好的帧，15 ⑤ 蓝柱：只放没被标出的，17 ⑥ 粉柱：两种都放，14 ⑦ 结论：差不多，都有效，所以两种都放。*

**中文**：那到底是哪种帧起作用？在定下前一页的流程之前，我先做了这个实验。在四个视频上，我用不同的帧再训练模型，然后在 136 张人工标注的帧上数错帧。**灰色的柱子是起点，主动学习之后的模型，有 48 张错帧。棕色是只放修好的帧，降到 15。蓝色是只放没被标出的帧，17。粉色是两种都放，14。**三个结果差不多，所以两种帧都有效。这就是我们把两种都放进训练集的原因。

**English**: So which kind of frames really helps? I did this experiment before I decided on the process on the last slide. On four videos, I retrained the model with different frames, and then counted the wrong frames on 136 hand-labeled frames. **The gray bar is the start, the model after active learning. It has 48 wrong frames. If we put only the repaired frames into the training set, it goes down to 15. If we put only the frames that were never flagged, it is 17. And with both, it is 14.** These three are about the same, so both kinds are effective. That's why we put both of them into the training set.


---

## Slide 12: Result on all 19 videos（约 70 秒）

*主结果：266 → 88，18 个视频变好；真值帧 23 → 8。*

*看屏幕的顺序：① 标题：整个流程在全部 19 个视频上的结果 ② 第 1 条：另外人工标了 629 帧来检查，主要从被标出的帧里抽，所以数字偏高 ③ 图：横轴是视频，纵轴是错帧数；灰色是主动学习之后、循环之前，粉色是一圈之后 ④ 266 → 88，没有一个视频变差（视频 16 是 0 和 0）⑤ 第 3 条：真值帧 23 → 8。*

**中文**：这一页是自动修复一圈之后，在全部 19 个视频上的结果。为了检查它，我又人工标了 629 帧新的帧。这些帧主要是从被标出的帧里抽的，所以数字看起来偏高。**横轴是视频，纵轴是错帧的数量。灰色是起点，主动学习之后的模型。粉色是一圈之后。**可以看到，几乎每个视频的错帧都变少了，没有一个视频的错帧比之前多。加起来，错帧从 266 降到 88，去掉了大约三分之二，而且没有给模型加任何新的标注。真值帧上也一样，从 23 降到 8。

**English**: This slide shows the result after one turn of the automatic repair, on all 19 videos. To check it, I labeled 629 new frames by hand. Most of them were selected from the flagged frames, so the numbers look high. **The x-axis is the video, and the y-axis is the number of wrong frames. The gray bar is the starting model, after active learning. The pink bar is after one turn.** We can see the wrong frames go down in almost every video, and no video has more wrong frames than before. In total, they go from 266 down to 88. So one turn removes about two thirds of the wrong frames, and the model gets no new labels. The truth frames show the same thing, from 23 to 8.


---

## Slide 13: How many frames are still wrong（约 110 秒）

*只说一件事：按层抽样估整段；视频 15：3.2% → 1.2%；上限还有约 6%。*

*看屏幕的顺序：① 标题的问题：整段视频还有多少帧是错的 ② 做法：不能每一帧都标，所以分五层 ③ 按每一帧被标出几次来分（为什么是 4 次：放在问答里，有人问再说）④ 视频 15，两张图纵轴一样；左图蓝色是每层占视频多少 ⑤ 右图是抽查的帧里有多少是错的，灰色是循环之前，粉色是一圈之后 ⑥ 按每层大小加权：3.2% → 1.2% ⑦ 一句提醒：这是估计，上限约 6%。*

**中文**：那么整段视频里，还有多少帧是错的？我们不可能把每一帧都标一遍。所以我的思路是把所有的帧分成五层，看每一帧被标出过几次。**这两张图以视频 15 为例，纵轴是一样的五层。左图是每一层占视频的百分之多少。大部分的帧，87%，从来没被标出，在最下面。****右图是抽查的帧里有多少是错的。灰色是平台点的模型，粉色是一圈之后。**错帧大多在最上面一层，也就是每次都被标出的帧。最下面这一层，一帧错的都没找到。所以错的帧，就在我们标出来的那些帧里。然后按每一层的大小加权，得到整段视频的比例。一圈之后，错帧从 3.2% 降到 1.2%。要提醒一点：这是抽样估计出来的，所以真实的数字可能更高，上限大约是 6%。

**English**: So far, we want to know how many frames are still wrong in the whole video. We cannot label every frame. So my idea is to put all the frames into five layers, based on how many times each frame was flagged. **These two graphs take video 15 as an example, and they share the same y-axis, the five layers. The blue bars show how big each layer is. Most of the frames, 87 percent, were never flagged by fitting or PCA. They are at the bottom.** **The right graph shows how many of the checked frames are wrong. Gray is the plateau model, and pink is after one turn.** Most of the wrong frames are in the top layer, the frames that were flagged every time. In the bottom layer, we found no wrong frame. So the wrong frames are the ones we flagged. Then we weight each layer by its size, and we get one number for the whole video. After one turn, it goes from 3.2 percent down to 1.2 percent. One thing I want to mention is that this is an estimate from a sample, so the real number can be higher. The upper limit is about 6 percent.


---

## Slide 14: Do more turns help? (1) Wrong frames（约 80 秒）

*只说一件事：不管从哪里开始，第一圈都让错帧变少，再多跑没有明显变少。图：每个视频右边一组是主动学习再循环，左边一组是 20 帧直接循环。*

*看屏幕的顺序：① 标题的问题，分两面看，这一页看错帧 ② 图：四个视频，纵轴和上一页一样，是整段视频的错帧比例 ③ 右边一组：黑色是主动学习之后，斜线是第 1、2、3 圈 ④ 左边一组：深灰是只标 20 帧，实心的是直接修复的第 1、2、3 圈 ⑤ 两组的第一圈都降，后面没有明显再降 ⑥ 结论：修复必须做，一圈就够。*

**中文**：多跑几圈有没有用？我们分两面来看。先看错帧。**这张图是四个视频，因为这种估计要另外人工标注，目前标完了四个。纵轴和上一页一样，是整段视频里错帧的比例。**每个视频有两组柱子。**右边一组，黑色是主动学习之后的模型，斜线的是修复的第一、二、三圈。左边一组，深灰色是只标 20 帧的模型，实心的柱子是直接开始修复。**两组都一样：第一圈之后，四个视频的错帧都变少了。第二圈、第三圈就没有明显再变少。所以这个修复是需要的，而且一圈就够。

**English**: Do more turns help? We look at it in two ways. First, the wrong frames. **This graph shows four videos, because this estimate needs extra hand labels, and so far I have finished four. The y-axis is the same as on the last slide: the wrong frames in the whole video.** Each video has two groups. **In the right group, the black bar is the model after active learning, and the hatched bars are one, two and three turns of the repair. In the left group, the dark grey bar is the model with only 20 labels, and the solid bars are when we start the repair directly.** Both groups show the same thing. After the first turn, the wrong frames go down in all four videos. After the second and the third turn, they do not clearly go down any more. So we need the repair, and one turn is enough.


---

## Slide 15: ★ Do more turns help? (2) Normal frames（约 80 秒）

*（15 分钟版跳过）两件事：第一圈不伤普通帧，再多跑误差慢慢变大；标注和修复是互补的。*

*看屏幕的顺序：① 这一页看普通帧：修复会不会让它们变差 ② 图：同样的视频、同样的模型，纵轴换成真值帧上的中位误差 ③ 斜线的柱子：第一圈和黑色几乎一样，第二、三圈慢慢变高 ④ 再比较两条路：粉色实心（20 帧加一圈）和黑色很接近，只高一点 ⑤ 结论：标注让点准，修复去掉错帧，两个互补。*

**中文**：第二面，看普通帧。修复会不会让它们变差？**还是同样的视频、同样的模型，只是纵轴换成了真值帧上的中位误差。****看斜线的柱子。**第一圈之后，误差和黑色的几乎一样。但是第二圈、第三圈之后，误差慢慢变高。所以我们只用一圈。现在比较一下两条路。**粉色实心的柱子，是只标 20 帧加一圈修复。**它和黑色很接近，只高一点。所以 20 帧就已经接近平台点了，这和前面的结果一致。但是上一页我们看到，光靠多标注，错帧不一定变少。所以这两部分是互补的：主动学习让点更准，修复去掉错帧。

**English**: Second, the normal frames. Does the repair make them worse? **These are the same videos and the same models, but now the y-axis is the median error on the truth frames.** **Look at the hatched bars.** After the first turn, the error is almost the same as the black bar. But after the second and the third turn, it slowly goes up. So we use only one turn. Now let's compare the two groups. **The solid pink bar is only 20 labels and one turn of the repair.** It is close to the black bar, just a little higher. So with 20 labels we are already near the plateau, and this agrees with what we saw before. But on the last slide, more labels alone did not always bring the wrong frames down. So the two parts work together: active learning makes the points accurate, and the repair removes the wrong frames.


---

## Slide 16: What you get: pupil area, eye opening, position（约 70 秒）

*只说一件事：逐帧的原始曲线，来自循环一圈之后的模型；面积误差 5.1%。图：视频 16 整段，四行。*

*看屏幕的顺序：① 图注：视频 16 整段，循环一圈之后的模型 ② 第 1 行和第 1 条：瞳孔面积，中位误差 5.1% ③ 第 2 行和第 2 条：睁眼高度，尖刺是眨眼，每只小鼠一个阈值，Pluto 94%、Terra 90% ④ 第 3、4 行：置信度和位置 ⑤ 第 3 条：原始曲线，不平滑，仍被标出的帧带标记。*

**中文**：最后，你们能拿到什么？这是视频 16 整段的曲线，一共 20 分钟。它们来自循环一圈之后的模型。**第一行是瞳孔面积**，由四个瞳孔点的椭圆算出，在测试帧上中位误差是 5.1%。**第二行是眼睛睁开的高度**，就是两个眼睑点之间的距离。往下的尖刺是眨眼。低于每只小鼠各自的阈值，就算眼睛没有睁开。这个判断和标注者一致的比例，Pluto 是 94%，Terra 是 90%。**最后两行是置信度和瞳孔的位置。**这些都是原始曲线：每一帧都在，没有平滑。仍然被标出的帧会带一个标记，怎么处理由你们决定。

**English**: Finally, what do you get? These are the traces of video 16, all 20 minutes. They come from the model after one turn of the loop. **The first row is the pupil area**, from the ellipse through the four pupil points. Its median error on our test frames is 5.1 percent. **The second row is the eye opening**, the distance between the two eyelid points. The sharp dips are blinks. Below one threshold per mouse, the eye counts as not open. This agrees with the labeler on 94 percent of the judged frames for Pluto, and 90 for Terra. **The last two rows are the confidence and the pupil position.** All of this is raw: every frame, no smoothing. Frames that are still flagged keep a flag, so you decide how to treat them.


---

## Slide 17: ★ Related work（约 55 秒）

*（15 分钟版跳过）每个零件都有人做过；没找到一样的组合；是新组合，不是新想法。*

*看屏幕的顺序：顺着表格一行一行往下。① DeepLabCut：有挑可疑帧的规则，但由人重新标 ② DeepFly3D：取多个峰，修正后再训练，但要 7 台相机，约 6,000 帧是人手改的 ③ Lightning Pose：用可信的帧再训练，但多台相机加平滑 ④ 瞳孔工具：坏帧删掉或平滑 ⑤ 最后一行是我们：一台相机，不平滑，修复不用人；没找到一样的工作；新组合，不是新想法。*

**中文**：流程里的每一部分都有人做过。DeepLabCut 有挑可疑帧的规则，但这些帧要人重新标。DeepFly3D 取热图的多个峰，并用修正过的帧再训练，但它需要七台相机，而且仍然有大约六千帧是人手改的。Lightning Pose 那个组用可信的帧再训练，但用了多台相机和时间平滑。瞳孔工具把坏帧删掉，或者平滑掉。最后一行是我们：只有一台相机，不做平滑，修复这一步没有人参与。我们没有找到完全一样的工作。这是一个新的组合，不是一个新的想法。

**English**: Every part of the pipeline exists somewhere. DeepLabCut has rules to pick suspicious frames, but a person relabels them. DeepFly3D takes several heat-map peaks and retrains on corrected frames. But it needs seven cameras, and people still corrected about six thousand frames by hand. The Lightning Pose group retrains on confident frames, but with several cameras and smoothing over time. Pupil tools delete or smooth the bad frames. Ours is the last row: one camera, no smoothing, and no person in the repair step. We did not find identical work. It is a new combination, not a new idea.


---

## Slide 18: Summary, and what is still open（约 75 秒）

*四句总结 + 两个没解决 + 下一步。最后说 Thank you。*

*看屏幕的顺序：左栏从上到下四条：标注 20 到 40 帧；找帧，23 帧全找到，标出约 4%；修复加一圈，266 → 88，一圈就够；整段视频还有 0.3 到 2.9%。右栏从上到下：闭眼的帧没修；不做主动学习，点稍微不准，只有 4 个视频；下一步。最后说 Thank you。*

**中文**：总结一下。一个新视频需要 20 到 40 帧标注。fitting 和 PCA 这两种信号能找出全部已知的错帧，只标出大约 4% 的视频。修复用的是模型自己的热图；再训练一圈，检验帧里的错帧从 266 降到 88，没有多标一帧。一圈就够：多跑的圈没有带来更多改进。在我们查过的四个视频上，循环一圈之后整段视频里还有 0.3% 到 2.9% 的帧是错的。还有两件事没解决。闭眼的帧没有修。不做主动学习，点会稍微不准一点，而且目前只有四个视频。下一步，我们会在修复里试更多的候选位置，并把对照扩到更多视频。谢谢大家，欢迎提问。

**English**: To sum up. A new video needs 20 to 40 labels. Two signals, fitting and the PCA, find all the known wrong frames and flag about 4 percent of a video. The repair uses the model's own heat map, and one turn of retraining cuts the wrong check frames from 266 to 88, with no new labels. One turn is enough: more turns gave no further gain. On the four videos we checked, 0.3 to 2.9 percent of the frames are still wrong after one turn. Two things are still open. Closed-eye frames are not repaired. And without active learning the points are slightly less accurate, with only four videos so far. Next, we will try more candidate positions in the repair, and run the control on more videos. Thank you. I'm happy to take questions.


---

## 备用页 / Backup slides（被问到才翻）

**19. Backup: model and settings**
中文：所有模型的设置。
English: Settings of every model in the talk.

**20. Backup: backbone**
中文：为什么用 ResNet-50：第一个视频上五种里测试误差最低，而且快。
English: Why ResNet-50: lowest test error of the five on the first video, and fast.

**21. Backup: how each point is defined**
中文：每个点怎么定义？**左边，瞳孔是一个椭圆。**四个红点是它两条轴的端点。有时候眼睑或毛挡住了最上面，我们就把椭圆补全，仍然标它的最高点。**右边是四个蓝点。**上、下眼睑点是两条眼睑边缘的中点。眼角是两条边缘相交的地方。我们取阴影的外侧和反光的外侧，因为我们认为这两处仍然是眼睛的一部分。两个眼角之间的距离就是眼宽。大部分误差和阈值用它做单位，这样同一套方法可以用到其他视频和小鼠上。
English: So how do we define each point? **On the left, the pupil is an ellipse.** The four red points are the ends of its two axes. Sometimes the lid or the fur hides the top. Then we complete the ellipse, and still mark its top. **On the right are the four blue points.** The eyelid top and bottom are the midpoints of the two lid margins. The corners are where the two margins cross. We take the outer side of the shadow and the outer side of the reflections, because we think both are still part of the eye. The distance between the two corners is the eye width. We use it as the unit for most errors and thresholds, so the same method can carry over to other videos and mice.

**22. Backup: labels per video and error at the plateau**
中文：和正片同样的数字，每个视频一根柱。
English: The same numbers as the main slide, one bar per video.

**23. Backup: a first batch of 5 or 10 labels**
中文：第一批少标一些。
English: Fewer labels in the first batch.

**24. Backup: error and confidence of each point**
中文：每个点的误差。
English: Per-point error.

**25. Backup: all 23 wrong truth frames**
中文：所有错的真值帧。
English: Every wrong truth frame.

**26. Backup: the two signals on the truth frames**
中文：两种信号在真值帧和全部帧上。
English: Both signals on the truth frames and on all frames.

**27. Backup: how the finders were chosen (1), all signals**
中文：我们先比了 DeepLabCut 自带的信号：jump、低置信度和 fitting，fitting 明显最好。后来试了眼睛形状的 PCA，效果一样好。另外两种好的是专门训练的检测器和几种信号的组合，都更复杂。
English: We first compared the signals in DeepLabCut: jump, low confidence and fitting. Fitting was clearly the best. Then we tried a PCA of the eye shape, and it works just as well. The other good ones are a trained detector and combinations, which are more complex.

**28. Backup: how the finders were chosen (2), why both**
中文：它们看的东西不同，所以各自都会漏。fitting 看时间，几个点一起偏过去并停在那里，它就看不出来。PCA 看形状，形状还像正常的，它就看不出来。漏掉一张错帧，比误标一张对的更糟：误标最多是这一帧不进训练。所以取并集。
English: They look at different things, so each one misses some wrong frames. Fitting looks at time, so it misses frames where the points move together and stay there. The PCA looks at shape, so it misses frames where the shape still looks normal. Missing a wrong frame is worse than flagging a right one, because a flagged right frame is at most not used for training. So we take the union.

**29. Backup: the PCA with few labels**
中文：PCA 是从人工标注里学的，所以我们担心标注太少。用固定阈值时，这确实是个问题。改成相对这个视频自己中位数的阈值，就稳定了。而且 fitting 完全不需要标注。
English: The PCA learns from the human labels, so we were worried about few labels. With a fixed threshold that was a real problem. With a threshold relative to the video's own median, it is stable. And fitting needs no labels at all.

**30. Backup: acceptance checks compared**
中文：形状验收是怎么选的。
English: How the shape check was chosen.

**31. Backup: repairs checked by eye**
中文：整段视频上的人眼核对。
English: Check by eye on the whole videos.

**32. Backup: more repair examples**
中文：例子。
English: Examples.

**33. Backup: three turns of the loop, all 19 videos**
中文：第一圈里，191 帧从错变对，13 帧从对变错。第一圈减少错帧；第二圈没看到效果；第三圈还不能判断。
English: In turn 1, 191 wrong frames became right, and 13 right frames became wrong. Turn 1 reduces wrong frames; turn 2: no effect seen; turn 3: not judged yet.

**34. Backup: the hand-labeled frames, three sets**
中文：三套人工标注的帧，都从不用于训练。
English: Three sets of hand-labeled frames. None of them is ever trained on.

**35. Backup: how the check frames were drawn**
中文：每个视频在第 2 圈之后抽一次，按哪些模型标出这一帧分五层。
English: One draw per video after turn 2, in five layers by which models flag the frame.

**36. Backup: how the whole-video sample was drawn**
中文：每个视频在三圈都跑完后随机抽一次，标一次，所有模型共用。
English: One random sample per video after all three turns, labeled once and reused for every model.

**37. Backup: which frames go into training, two turns**
中文：只放修好的帧就有效；三个版本接近。
English: Repaired frames alone are effective; the three versions are close.

**38. Backup: 20 labels and the loop against the plateau, four models**
中文：比较所涉及的四个模型。
English: The four models that the comparison is about.

**39. Backup: moving the 14% line**
中文：如果移动这条线呢？这里只移动线，被标出的帧不变。左边是每个模型自己标出的帧，曲线是其中有多少超过这条线。黑线是循环之前，彩色线是循环之后。黑线一直在最上面，说明循环之后，标出的帧里超过线的更少。右边是没被标出的帧，在我们这条线附近几乎没有超过线的，所以漏掉的很少。线稍微移动，这两个结果都不变。
English: What if we move the line? Here we only move the line. The flagged frames stay the same. On the left are the frames each model flags, and the curve shows how many of them are above the line. The black curve is before the loop, the colored curves are after it. The black curve stays on top, so after the loop, fewer of the flagged frames are above it. On the right are the frames we did not flag. Near our line, almost none of them is above it, so we do not miss much. Both results stay the same if we move the line a little.

**40. Backup: next step, more candidate positions**
中文：只改了修复这一步；没有训练，没有新标注。还没有在整段视频上跑。
English: Only the repair step changes; no training and no new labels. Not yet run on whole videos.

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

**Q1. 第 13 页：为什么写着 4 次里被标出 4 次？ / Slide 13: what does flagged 4 times of 4 mean?**
中文：做这个实验的时候，我把自动修复跑了三圈。所以一共看四次：循环之前一次，每一圈之后各一次。分层只决定我去哪里抽帧来标注，不会让结果偏高或者偏低。这一页只看一圈之后的结果。
English: In this experiment, I ran the automatic repair for three turns. So we check the flags four times: before the repair, and after each turn. The layers only decide where I take the frames to label. They don't bias the result. On this slide, we only look at the result after one turn.

**Q2. 第 12 页：修复之后有没有新的错帧？ / Slide 12: are there any new wrong frames after the repair?**
中文：有，但是很少。第一圈里，191 帧从错变对，13 帧从对变错。可以点 Three turns 按钮看表。
English: Yes, a few. In turn 1, 191 wrong frames became right, and 13 right frames became wrong. The table is on the backup slide, the Three turns button.

**Q3. 为什么不做时间平滑？ / Why no smoothing over time?**
中文：这些信号之后要和脑信号逐帧对比。平滑会把相邻的帧混在一起，时间就不准了。所以我们只改被标出的帧，而且每次只改这一帧自己。
English: The signals are later compared with brain signals frame by frame. Smoothing mixes neighbouring frames, so the timing is no longer exact. So we only change flagged frames, and each one on its own.

**Q4. 可是 fitting 不是用了时间吗？ / But fitting uses time, doesn't it?**
中文：对，但只用来把一帧标出来，从来不用它去改数值。修复用的是这一帧自己的热图。
English: Yes, but only to flag a frame. It never changes a value. The repair uses the heat map of that frame alone.

**Q5. 为什么不直接多标一些帧？ / Why not simply label more frames?**
中文：到平台点之后，再多标误差也不降了。剩下的错帧是很少见的跳变，随便多标几帧很难碰到它们。循环不用人，一圈就把检验帧里的错帧从 266 降到 88。
English: After the plateau, more labels do not lower the error. The wrong frames that remain are rare jumps, and a few more labels rarely hit them. The loop needs no person, and one turn cuts the wrong check frames from 266 to 88.

**Q6. 14% 这条线是怎么定的？ / How did you choose the 14 percent line?**
中文：是从直方图上读出来的。主体在眼宽的 13% 左右结束，12.7% 到 15.3% 之间一帧都没有。所以线稍微移动一点，结果不变。
English: We read it off the histogram. The main group ends at about 13 percent of the eye width, and there is no frame between 12.7 and 15.3 percent. So moving the line a little does not change the result.

**Q7. 修复到底有没有用？ / Does the repair really help?**
中文：有。只把修好的帧放进训练，四个视频上错帧就从 48 降到 15。只放没被标出的帧是 17，两种都放是 14。三者很接近，所以我们不排名。
English: Yes. With only the repaired frames in training, the wrong frames on four videos fall from 48 to 15. With only the frames never flagged it is 17, and with both 14. The three are close, so we do not rank them.

**Q8. 剩下的错帧是什么样的帧？ / What are the frames that are still wrong?**
中文：它们几乎都在每次都被标出的那一层。主要是眼睛闭着或半闭的帧、好几个点同时被甩走的帧，还有瞳孔边缘模糊的视频。从来没被标出的稳定帧里，错帧非常少：四个视频一共查了 304 帧，只有 1 帧是错的。
English: Almost all of them are in the layer that is flagged every time. They are mostly frames with a closed or half-closed eye, frames where several points are thrown at once, and videos with a blurry pupil edge. In the stable frames that are never flagged, wrong frames are very rare: of 304 such frames checked on four videos, 1 was wrong.

**Q9. 换一只新小鼠要多少帧？ / How many labels does a new mouse need?**
中文：新小鼠需要自己的标注，但 20 帧就能起步。第二只小鼠没有标注时误差是 208 像素，标 20 帧后是 10 像素。第三只小鼠没有标注时就只有 26 像素了，因为模型已经见过两只。
English: A new mouse needs its own labels, but 20 are enough to start. For the second mouse the error was 208 pixels with no labels and 10 pixels after 20 labels. For the third mouse it was only 26 pixels with no labels, because the model had already seen two mice.

**Q10. 换一台设备或者别的相机呢？ / What about another rig or camera?**
中文：还没有试过。大部分阈值用眼宽做单位，不是像素，所以应该能直接用，但这一点还需要验证。
English: We have not tested that. Most thresholds are in units of the eye width, not pixels, so they should carry over. But this still needs to be checked.

**Q11. 一个视频要花多少时间？ / How long does one video take?**
中文：人只需要标 20 到 40 帧，模型先预标，人再改。机器这边，一圈是训练约 101 分钟，预测整段视频约 88 分钟，在一台笔记本上。
English: A person labels 20 to 40 frames; the model pre-labels them and the person corrects. For the computer, one turn is about 101 minutes of training and about 88 minutes to predict the whole video, on a laptop.

**Q12. 和 Lightning Pose、Facemap 比怎么样？ / How does it compare with Lightning Pose or Facemap?**
中文：我们还没有做正面的比较。这些工具用了时间平滑或者多台相机，我们的条件是单相机、不平滑。这个比较在待办里。
English: We have not run a head-to-head comparison yet. Those tools use smoothing over time or several cameras. Our setting is one camera and no smoothing. This comparison is on our list.

**Q13. 为什么第二圈没有用？ / Why does a second turn not help?**
中文：第一圈之后还错的帧，基本就是每一圈都被标出的那些帧。它们修不好，就一直不进训练集，所以模型从来没见过它们的正确样子。下一步试更多的候选位置，就是为了这些帧。
English: The frames still wrong after turn one are mostly the frames that are flagged in every turn. They cannot be repaired, so they never enter the training set, and the model never sees a correct example of them. Trying more candidate positions is meant for these frames.

**Q14. 瞳孔上缘被眼睑挡住的时候怎么办？ / What if the eyelid covers the top of the pupil?**
中文：标注者按椭圆来估计上点的位置。上点确实是最不准的一个点。但用四个点算面积，误差是 5.1%，不用上点是 8.6%，所以还是用四个点更好。
English: The labeler estimates the top point from the ellipse. The top point is the least accurate of the eight. But the area from four points has an error of 5.1 percent, against 8.6 percent without the top point, so four points are still better.

**Q15. 为什么不用模型自己的置信度来找错帧？ / Why not use the model's confidence to find wrong frames?**
中文：我们比过。置信度低的时候误差确实更大，但要找出全部错帧，它会误标更多对的帧。fitting 和 PCA 误标得最少。备用页里有这张图。
English: We compared it. Low confidence does go with larger error. But to find all the wrong frames, it flags more right frames by mistake. Fitting and the PCA flag the fewest. There is a backup slide on this.

**Q16. 眨眼的时间过程分析了吗？ / Did you analyse the timing of blinks?**
中文：还没有。现在是逐帧判断眼睛睁没睁开。一次眨眼的开始、结束和频率，是下一步单独的分析。
English: Not yet. For now we judge frame by frame whether the eye is open. The start, the end and the rate of blinks are a separate analysis, still to do.

**Q17. 为什么用 ResNet-50？ / Why ResNet-50?**
中文：在第一个视频上我们比了五种网络。ResNet-50 的测试误差最低，训练也快。备用页里有图。
English: We compared five backbones on the first video. ResNet-50 had the lowest test error, and it trains fast. There is a backup slide.

**Q18. 代码和结果在哪里？ / Where are the code and the results?**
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
