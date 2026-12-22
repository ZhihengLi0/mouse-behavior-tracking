# Speaker Script / 演讲稿: Mouse eye tracking with few labels per video

20 分钟版：17 页正片，约 1255 秒（20.9 分钟，2336 个英文词）。15 分钟版：跳过标 ★ 的 3 页，剩 14 页，约 1060 秒（17.7 分钟，1980 个词）。语速按每分钟 112 个词。后面是备用页（只在被问到时用）。每页先中文、后英文，意思一样，英文可以直接照着念。

20-minute version: 17 slides, about 1255 s (2336 words). 15-minute version: skip the 3 slides marked ★, about 1060 s (1980 words). Bold = said while pointing at the screen.

一句话主线：组里需要逐帧都对的瞳孔和眨眼信号 → 每个新视频只标 20 到 40 帧 → 不用标注找出不可信的帧 → 用模型自己的热图修、用形状验收 → 用这个视频自己的帧再训练一次 → 整段视频里大约 1% 的帧还是错的 → 输出逐帧的瞳孔面积、睁眼高度和位置。

记号：**加粗** = 指着屏幕说的句子；*灰色斜体* = 只给自己看的提示；★ = 15 分钟版跳过。

脱稿的办法：每一页的话都按屏幕上的顺序讲（标题 → 图 → 要点从上到下 → 最后一句结论），讲稿里的每句话在屏幕上都有对应的东西。每页的“看屏幕的顺序”就是这一页的提纲：眼睛按这个顺序看屏幕，看到哪里说哪里。

时间（秒）：1 Title 40，2 What the lab needs 40，3 Data and the eight points 70，4 The pipeline 75，5 Labels needed per new video 60，6 ★Do new videos hurt the earlier ones? 75，7 What counts as a wrong frame 100，8 Finding wrong frames without labels 85，9 Repair: second heat-map peak, checked by shape 75，10 Retrain on the video's own frames 55，11 ★Which frames carry the gain 50，12 Result on all 19 videos 50，13 How many frames are still wrong 110，14 Do more turns help? (1) Wrong frames 95，15 ★Do more turns help? (2) Normal frames 70，16 Analyzing the model output, frame by frame 70，17 Summary, open questions and next steps 135；合计约 1255 秒（不含 ★：1060 秒）。

---

## Slide 1: Title（约 40 秒）

*开场：我是谁，和谁做，标题两行，讲四步。*

*看屏幕的顺序：① 名字、学校、和 Kaiwen 合作 ② 标题：只标少量帧，自己找出并修复错帧 ③ 报四步，一步一句：第一标多少，第二怎么找，第三怎么修，第四得到什么。*

**中文**：大家好，我是李志恒，明尼苏达大学的本科生，和 Kaiwen 一起做小鼠眼睛 8 个关键点的追踪。我们做了一套流程：每个视频人只标很少的帧，流程自己找出并修复错帧。我分四步讲。第一，一个新视频要标多少帧。第二，怎么找出错帧。第三，怎么修。第四，从模型的输出里能得到什么。

**English**: Hi everyone, I'm Zhiheng, an undergraduate from the University of Minnesota. I work with Kaiwen on tracking eight key points of the mouse eye. We built a pipeline. A person labels only a few frames per video, and it finds and repairs its own wrong frames. I'll go in four steps. First, how many labels a new video needs. Second, how we find wrong frames. Third, how we repair them. Fourth, what we get from the model output.


---

## Slide 2: What the lab needs（约 40 秒）

*只说一件事：每一帧都要对，所以不做平滑；留下两个问题。*

*看屏幕的顺序：① 左图：一帧原始图像（红外相机）② 每一帧要三样东西 ③ 和脑信号逐帧对比，所以不平滑 ④ 两个问题。*

**中文**：组里用红外相机拍小鼠的眼睛。**左边是一帧原始图像。**每一帧我们要三样东西：瞳孔大小、眨眼、眼睛的位置。之后它们要和脑信号逐帧对比，所以不做时间平滑。这样就有两个问题。人要标多少帧？模型跑完之后，哪些帧可以信？

**English**: The lab uses an infrared camera to capture the mouse eye. **On the left, this is one raw frame.** We want three things from each frame: pupil size, blinks, and eye position. Later they will be compared with brain signals, frame by frame, so we do not smooth over time. This leaves us two questions. How many frames does a person need to label? And after the model runs, which frames can we trust?


---

## Slide 3: Data and the eight points（约 70 秒）

*数据规模 → 先放左边的视频 → 8 个点是什么。*

*看屏幕的顺序：① 数据规模 ② 先点左边的视频：模型的原始输出，半速，瞳孔在变，一次眨眼 ③ 右图：瞳孔当成椭圆，红色四个点 ④ 蓝色四个点 ⑤ 眼宽 = 两个眼角的距离，很稳定，大部分阈值和误差用它做单位，所以方法能用到别的视频和小鼠。*

**中文**：我们有 3 只小鼠，19 个视频，一共 131 万帧。**左边是模型的原始输出**，半速播放。可以看到瞳孔大小在变，还有一次眨眼。**右边这张图是我们怎么标的，一共 8 个点。**我们把瞳孔当成一个椭圆，就是这个红圈。**四个红点是它的上、下、左、右**，它们给出瞳孔大小。**四个蓝点是上眼睑、下眼睑和两个眼角**，它们给出眼睛睁开的程度。两个眼角之间的距离就是眼宽。它很稳定，所以我们大部分的阈值和误差都用它做单位。这样同一套方法可以用到其他视频和小鼠上。

**English**: We have 3 mice and 19 videos, 1.3 million frames in total. **On the left is the raw output of the model**, at half speed. You can see the pupil change size, and one blink. **On the right is how we label them, with eight points.** We treat the pupil as an ellipse, the red circle here. **The four red points are its top, bottom, left and right.** They give the pupil size. **The four blue points are the eyelid top, the eyelid bottom, and the two corners.** They give the eye opening. The distance between the two corners is the eye width. It is quite stable, so we use it as the unit for most of our thresholds and errors. So the same method can carry over to other videos and mice.


---

## Slide 4: The pipeline（约 75 秒）

*两段：先橙色（主动学习，到误差不再下降），再蓝色（找错、修复、再训练，不加标注）；虚线 = 跑了三圈，多跑没有更多改进，一圈就够；每圈之后人工抽查。*

*看屏幕的顺序：跟着图上的数字走。① 橙色：框 1 标 20 帧，框 2 训练并预测，jump 规则（紫色：标出可疑帧）加聚类再挑 20 帧，一直到误差不再下降 ② 蓝色（不加标注）：框 3 找可能需要修复的帧，框 4 根据热图修、要过形状检查，框 5 用没被标出的帧和修好的帧再训练、再预测，这是一圈。（虚线：多跑几圈没有更多改进，有人问再说）*

**中文**：这是整个流程，分橙色和蓝色两段。**橙色是主动学习。**一开始，人在新视频上标 20 帧，训练模型，预测每一帧。然后用 DeepLabCut 的 jump 规则标出点突然跳变的可疑帧，聚类后挑 20 帧标注，再训练。一直重复到误差不再下降。**这之后才进入蓝色：自动修复，不需要新的标注。**框 3 用 fitting 和 PCA 找出可能需要修复的帧。框 4 根据模型自己的热图来修复，每一次修复都要通过形状检查。框 5 用没被标出的帧和修好的帧再训练，然后重新预测。**这就是一圈。**

**English**: This is the whole pipeline. It has two stages, orange and blue. **The orange stage is active learning.** First, a person labels 20 frames of a new video. We train the model and predict every frame. Then the jump rule in DeepLabCut flags suspicious frames, where a point suddenly jumps. We cluster them, pick 20, label them, and train again. We repeat this until the error stops improving. **Only then we enter the blue stage: automatic repair, with no new labels.** Box three finds the frames that may need repair, with fitting and PCA. Box four repairs them based on the model's own heat map, and every repair has to pass a shape check. Box five retrains on the unflagged frames and the repaired frames, and then predicts again. **That is one turn of the loop.**


---

## Slide 5: Labels needed per new video（约 60 秒）

*只说一件事：19 个视频里 16 个，40 帧以内就到平台。图：一块一个视频，彩色线是这个视频自己的下降。*

*看屏幕的顺序：① 标题的问题 ② 图：一块一个视频，三只小鼠，横轴是标注数，纵轴是误差 ③ 彩色线、空心圈 ④ 视频 1，208 → 10 px ⑤ 平台点；19 个里 16 个，40 帧以内。*

**中文**：第一个问题，一个新视频要标多少帧？**一块是一个视频。黑线把图分成三只小鼠：A、Pluto 和 Terra。**横轴是标注数，纵轴是测试帧上的误差。**彩色的线是这一块的视频。空心圈是起点，这时模型还没有这个视频的标注。**比如看视频 1。没有标注时误差是 208 像素，标了 20 帧之后降到 10 像素，然后变平。这个点我们叫平台点。我们的 19 个视频里，有 16 个在 40 帧以内到达平台点。

**English**: First question: how many labels does a new video need? **One block is one video. The black lines divide the graph into three mice: mouse A, Pluto and Terra.** The x-axis is the number of labels, and the y-axis is the error on the test frames. **The coloured line is the video of that block. The open circle is the start, when the model has no labels from this video yet.** For example, look at video 1. The error starts at 208 pixels with no labels, and goes down to 10 with 20 labels. Then it stays flat. We call that point the plateau. Out of our 19 videos, 16 reach the plateau within 40 labels.


---

## Slide 6: ★ Do new videos hurt the earlier ones?（约 75 秒）

*（15 分钟版跳过）只说一件事：同一张图，每个视频一种颜色画到最后，线是平的，新视频不伤旧视频。*

*看屏幕的顺序：① 标题的问题，先说答案：不会 ② 同一张图，颜色不同；一条线 = 在同一个视频上测，变的是模型 ③ 指着视频 4 的线（不提箭头）：之前是灰的，加了标注误差降下来，之后基本是平的 ④ 和自己的平台点比：还是视频 4，两个箭头之间只高 7%；再说 19 个里有 18 个相差不到 20% ⑤ 一个模型用于所有视频。（全页只用视频 4 一个例子）*

**中文**：下一个问题：加入新视频的标注，会让模型在旧视频上变差吗？答案是不会。**这是同一张图，只是颜色不同。**一条线，是在同一个视频上的测试。所以沿着这条线，变的只有模型。**拿视频 4 举例。在它自己的那一块之前，它是灰色的，因为模型还没见过它的标注。加入标注之后，误差降下来，然后基本一直是平的。**我们也拿最后一个模型，和每个视频自己的平台点比较。**视频 4 从它自己的平台点到最后一个模型，误差只高了 7%。**19 个视频里有 18 个，相差不到 20%。所以一个模型就可以用于所有视频。

**English**: The next question: when we add labels from new videos, does the model get worse on the earlier ones? The answer is no. **This is the same graph, but with different colours.** One line is the test on one video. So along the line, the only change is the model. **Take video 4 as an example. Before its own block, it is grey, because the model has never seen its labels. Then we add its labels, the error goes down, and after that it stays mostly flat.** We also compared the last model with each video's own plateau. **For video 4, from its own plateau to the last model, the error is only 7 percent higher.** For 18 of the 19 videos, the difference is within 20 percent. So one model can work for all the videos.


---

## Slide 7: What counts as a wrong frame（约 100 秒）

*只说一件事：错帧不是小误差，是点跳到了别的地方；线在眼宽的 14%。*

*看屏幕的顺序：① 进入自动修复阶段：要修错帧，所以第一件事是定义什么是错帧 ② 思路：找一条线，把真的错和小误差分开 ③ 直方图：横轴是误差（除以眼宽），纵轴是帧数 ④ 大部分在 2% 左右，蓝色部分像一口钟；右边红色 23 帧（图上红字 23） ⑤ 中间有空档，线画在 14% ⑥ 下面三张：绿是人，红是模型，点跳到了别的结构上。*

**中文**：接下来进入自动修复这个阶段。我们要修的是错帧，所以第一件事是定义什么算错帧。我的想法是找一条线，把真的错和小误差分开。**所以我画了这张直方图，用的是全部 1,330 帧真值帧，它们是人工标注的，从不进训练。横轴是一帧的误差，除以眼宽。纵轴是有多少帧。**大部分帧在 2% 左右。蓝色这部分的形状像一口钟。**但是最右边有一块红色的，23 帧，误差非常大。**两群中间有一个空档，一帧都没有。所以我把线画在这里，眼宽的 14%。**看下面三张图：绿色是人工标注，红色是模型的输出。**点跳到了别的结构上，比如从瞳孔边缘跳到了毛上。所以这不是小误差，是真的错了。

**English**: Now we enter the stage of automatic repair. We want to repair the wrong frames, so the first thing is to define what a wrong frame is. My idea is to find a line that separates real mistakes from small errors. **So I drew this histogram, with all 1,330 truth frames. They are labeled by hand, and never used for training. The x-axis is the error of a frame, divided by the eye width. The y-axis is the number of frames.** Most frames are around 2 percent. The blue part looks like a bell. **But on the very right, there is a red part, 23 frames with a very large error.** Between the two groups there is a gap, with no frames at all. So I put the line here, at 14 percent of the eye width. **Look at the three pictures below. Green is the human label, and red is the model output.** The point has jumped to a different structure, for example from the pupil edge to the fur. So it is not a small error. It is a real mistake.


---

## Slide 8: Finding wrong frames without labels（约 85 秒）

*只说一件事：两种信号并列，都找出全部 23 帧，只标出约 4% 的帧。图：每个视频两根柱，蓝 fitting，红 PCA。*

*看屏幕的顺序：① 有了定义；不可能逐帧标注整个视频，所以要找办法自动标出可能需要修复的帧 ② 两种一起用，一种标出就算 ③ fitting：DeepLabCut 已有，离前面几帧的预测太远 ④ PCA：自己加的，不像正常的眼睛形状 ⑤ 图：每个视频被标出的比例，蓝是 fitting，红是 PCA ⑥ 两种都找出全部 23 帧，合起来只标出 4.2%。*

**中文**：现在有了错帧的定义。但是我们不可能把整个视频一帧一帧都标出来，所以需要找一个办法，自动把可能需要修复的帧标出来。我把两种方法一起用：fitting 和 PCA。只要有一种标出这一帧，它就算被标出。**fitting 是 DeepLabCut 里已有的，我把阈值设成和错帧的定义一致。**它用前面几帧预测每个点的位置，模型的输出离预测太远，就标出这一帧。**PCA 是我自己加的。**它从人工标注里学正常的眼睛形状，8 个点不符合这个形状，就标出这一帧。**这张图是每个视频有多少帧被标出。蓝色是 fitting，红色是 PCA。**真值帧里的 23 张错帧，每一种方法都全部找到了。两种合起来，只标出全部帧的 4.2%。

**English**: Now we have the definition of a wrong frame. But we cannot label a whole video frame by frame. So we need to find a way to automatically flag the frames that may need repair. I use two methods together, fitting and PCA. A frame is flagged if either one flags it. **Fitting is already in DeepLabCut, and I set the threshold to match our definition.** It predicts each point from the past few frames, and if the model output is far from the prediction, we flag the frame. **The PCA is my own part.** It learns the normal eye shape from the human labels, and flags the frame if the eight points do not fit. **This graph shows how much of each video is flagged. Blue is fitting, and red is PCA.** Each method finds all 23 wrong frames in our truth frames. Together, fitting and PCA flag only 4.2 percent of all the frames.


---

## Slide 9: Repair: second heat-map peak, checked by shape（约 75 秒）

*只说一件事：正确位置常常在第二个峰；形状合理才替换。*

*看屏幕的顺序：① 每个点有一张热图，平时取最高的峰；点错了，正确位置常常在第二个峰 ② 左边四格按 1、2、3、4 走：瞳孔左点不见了；它在右上角，红圈是最高的峰，蓝圈是第二个峰；放大看，第二个峰就是正确的位置；把点移过去 ③ 先过形状检查才替换 ④ 人眼核对 174 次里 149 次对。（真值帧 23 修好 15 在页面上，不用念）*

**中文**：现在来修复。每个点，模型都给出一张热图，表示这个点在每个位置的可能性有多大。平时我们取最高的峰。但是点错了的时候，正确的位置常常在第二个峰。**第一张图里，瞳孔左点不见了。第二张图里可以看到，它落在离眼睛很远的地方，在右上角。这个红圈是最高的峰。蓝圈是第二个峰。第三张是放大图，第二个峰就是正确的位置。所以第四张图里，我们把点移过去。**替换之前，要先通过形状检查：眼睛的形状要在人工标注的范围里。我用眼睛核对了 174 次修复，其中 149 次是对的。

**English**: Now the repair. For each point, the model gives a heat map. It shows how likely the point is at each position. Normally we take the highest peak. But when the point is wrong, the right position is often at the second peak. **In picture one, the pupil left point is missing. In picture two, we can see it landed far away from the eye, up here in the corner. The red circle here is the highest peak. The blue circle is the second peak. Picture three is enlarged, and the second peak is the right position. So in picture four, we move the point there.** Before we replace a point, it has to pass a shape check. The eye shape must be inside the range of the human labels. I checked 174 repairs by eye, and 149 of them are right.


---

## Slide 10: Retrain on the video's own frames（约 55 秒）

*只说一件事：两种帧进训练集（没被标出的每 30 帧取 1、修好的），不加人工标注。*

*看屏幕的顺序：① 三类帧：蓝色从来没被标出；橙色修好并通过形状检查；第三类还被标出或者闭眼，不放 ② 蓝色每 30 帧取 1（相邻的帧很像，也不想冲淡人工标注），橙色也放 ③ 现在的训练集：原来的人工标注加上新加入的约 1,900 帧，再训练，不用新标注。*

**中文**：修复之后，有三类帧。**蓝色的从来没有被标出。橙色的修好了，也通过了形状检查。**第三类是很小的一部分：仍然被标出，或者眼睛是闭着的。这些我们不放。蓝色的每 30 帧取 1 帧，因为相邻的帧几乎一样，放太多会冲淡人工标注。橙色的也放进去。所以现在训练集里有原来的人工标注，加上每个视频大约 1,900 张新加入的模型的帧。然后再训练一次，没有新的人工标注。

**English**: After the repair, we have three kinds of frames. **The blue ones have never been flagged. The orange ones have been repaired, and passed the shape check.** The third kind is a small part, still flagged or eye closed, and we leave them out. For the blue ones, we take every 30th frame, because nearby frames look almost the same, and too many would dilute the human labels. The orange ones all go in. So right now, the training set has the original human labels, and about 1,900 newly added model frames per video. Then we train again, with no new human labels.


---

## Slide 11: ★ Which frames carry the gain（约 50 秒）

*（15 分钟版跳过）只放修好的帧就有效（48 → 15）；两种帧都有效，不用排名，两种都放。*

*看屏幕的顺序：① 先回忆：进训练集的帧有两种（没被标出的、修好的）；问题：哪种在起作用 ② 4 个视频，136 帧人工标注，数错帧 ③ 灰柱：主动学习之后的平台点模型，48 ④ 只放修好的，15；只放没被标出的，17；两种都放，14 ⑤ 两种都放更低；两种都有效，所以两种都放。（这个实验是在定流程之前做的，有人问再说）*

**中文**：先帮大家回忆一下：进入再训练的帧有两种，从没被标出的，和修好的。那么到底是哪一种在起作用？在四个视频上，我分别用每一种帧重新训练，然后在 136 张人工标注的帧上数错帧。**灰柱是主动学习之后的平台点模型，有 48 张错帧。**只放修好的帧，降到 15。只放从没被标出的帧，是 17。两种都放，更低，是 14。所以两种帧都有效，我们两种都用。

**English**: Let me remind you: two kinds of frames go into retraining, the ones never flagged and the repaired ones. So which kind really helps? On four videos, I retrained with each kind, and counted the wrong frames on 136 hand-labeled frames. **The gray bar is the plateau model after active learning, with 48 wrong frames.** With only the repaired frames, it goes down to 15. With only the frames never flagged, it is 17. With both, it is even lower, 14. So both kinds help, and we use both.


---

## Slide 12: Result on all 19 videos（约 50 秒）

*主结果：266 → 88，18 个视频变好；真值帧 23 → 8。*

*看屏幕的顺序：① 一圈之后，全部 19 个视频 ② 另外人工标了 629 帧来检查，主要从被标出的帧里抽，所以数字偏高 ③ 图：灰色是主动学习之后，粉色是一圈之后 ④ 没有一个视频变差，266 → 88，去掉约三分之二。（真值帧 23 → 8 在页面上，不用念）*

**中文**：这是一圈之后的结果，全部 19 个视频。为了检查，我另外人工标了 629 帧。大部分是从被标出的帧里抽的，所以数字看起来偏高。**灰柱是主动学习之后的模型，粉柱是一圈之后。**可以看到，几乎每个视频的错帧都变少了，没有一个视频的错帧变多。一共从 266 降到 88。所以一圈去掉了大约三分之二的错帧，没有新的标注。

**English**: This is the result after one turn, on all 19 videos. To check it, I labeled 629 new frames by hand. Most of them were selected from the flagged frames, so the numbers look high. **The gray bar is the model after active learning, and the pink bar is after one turn.** The wrong frames go down in almost every video, and no video has more than before. In total, they go from 266 down to 88. So one turn removes about two thirds of the wrong frames, with no new labels.


---

## Slide 13: How many frames are still wrong（约 110 秒）

*先说思路（分层 → 数错帧 → 加权），再说实验跑了三圈；视频 15：3.2% → 1.2%；上限还有约 6%。*

*看屏幕的顺序：① 标题的问题：整段视频还有多少帧是错的 ② 不能每一帧都标；思路：分层 → 数每层的错帧 → 按大小加权 ③ 实验：修复跑了三圈只是测试，后面会讲一圈就够，所以最后的流程只留一圈；fitting 和 PCA 共跑 4 次（修复前 + 每圈之后），按被标出几次分五层 ④ 左图：每层占视频多少，最下面 87% 从来没被标出 ⑤ 右图：抽查的帧里有多少是错的，灰色是之前，粉色是一圈之后 ⑥ 错帧在最上面，最下面没有，所以 fitting 和 PCA 找错帧找得好 ⑦ 加权之后：3.2% → 1.2% ⑧ 这是估计，上限约 6%。*

**中文**：但是整段视频里，还有多少帧是错的？我们不可能把每一帧都标一遍。我的想法是把帧分层，数每一层里有多少错帧，再按每层的大小加权。修复我们一共跑了三圈，作为测试。后面我会讲到一圈就够，所以最后的流程里只保留一圈。所以 fitting 和 PCA 一共跑了四次：修复之前一次，每一圈之后各一次。按每一帧被标出过几次，分成五层。**这两张图以视频 15 为例。蓝柱是每一层有多大。大部分的帧，87%，从来没被标出，在最下面。****右图是抽查的帧里有多少是错的。灰色是修复之前，粉色是一圈之后。**错帧大多在最上面一层，也就是四次都被标出的帧。最下面这一层，一帧错的都没找到。所以 fitting 和 PCA 找错帧找得很好。加权之后，整段视频一圈之后从 3.2% 降到 1.2%。这是抽样估计出来的，所以真实的数字可能更高。上限大约是 6%。

**English**: But how many frames are still wrong in the whole video? We cannot label every frame. My idea is to split the frames into layers, count the wrong frames in each layer, and weight them by size. We ran the repair for three turns as a test. Later, I will show that one turn is enough, so we keep only one turn in the final pipeline. Fitting and PCA run four times, before the repair and after each turn. That gives five layers, by how often a frame was flagged. **These graphs take video 15 as an example. The blue bars show how big each layer is. Most of the frames, 87 percent, were never flagged by fitting or PCA.** **The right graph shows how many of the checked frames are wrong. Gray is before the repair, pink is after one turn.** Most of the wrong frames are in the top layer, flagged all four times. In the bottom layer, we found none. So fitting and PCA work well in finding wrong frames. After weighting, one turn takes the video from 3.2 percent to 1.2 percent. This is an estimate from a sample, so the real number can be higher, up to 6 percent.


---

## Slide 14: Do more turns help? (1) Wrong frames（约 95 秒）

*只说一件事：不管从哪里开始，第一圈都让错帧变少，再多跑没有明显变少。图：每个视频左边一组是 20 帧直接循环，右边一组是主动学习再循环。*

*看屏幕的顺序：① 先理逻辑：已经会估计整段视频的错帧 → 用同样的方法看更多视频 → 同时回答：多跑几圈有没有用？两个方面：第一是整段视频里的错帧还在不在继续减少（这一页），第二是普通帧变没变差（下一页）② 图：四个视频，纵轴和上一页一样 ③ 先讲左边一组：深灰是只标 20 帧（不做主动学习），彩色是修复 1、2、3 圈（最左边浅灰是没有标注，不用念）④ 再讲右边一组：黑色是主动学习之后，斜线是同样的三圈 ⑤ 第一圈都降，第二、三圈变化很小 ⑥ 一圈就够。（19 个视频的噪声范围在页面上，有人问再说）*

**中文**：现在我们知道怎么估计整段视频里的错帧了。所以我们用同样的方法看更多的视频。同时也想回答一个问题：修复多跑几圈有没有用？我们从两个方面看。第一，先看整段视频里的错帧，还在继续减少吗？第二，下一页再看普通帧，它们是变差了，还是保持不变？**这张图是四个视频，纵轴和上一页一样。**每个视频有两组柱子。**左边一组，从只标 20 帧的模型开始，也就是深灰色的柱子，不做主动学习。彩色的柱子是修复一圈、两圈、三圈之后。右边一组，从主动学习之后的模型开始，也就是黑色的柱子。斜线的柱子是同样的三圈。**第一圈之后，两组的错帧在四个视频上都变少了。第二圈、第三圈的变化很小。所以一圈就够。

**English**: Now we know how to estimate the wrong frames in a whole video. So let's use the same method on more videos. We also want to answer one question: do more turns of the repair help? We look at it from two sides. First, we look at the wrong frames in the whole video. Do they keep going down? Second, on the next slide, we look at the normal frames. Do they get worse, or stay the same? **This graph shows four videos. The y-axis is the same as on the last slide.** **On the left, we start from the model with only 20 labels, the dark gray bar, without active learning. The coloured bars are after one, two and three turns of the repair. On the right, we start from the model after active learning, the black bar. The hatched bars are the same three turns.** After the first turn, the wrong frames go down in all four videos, in both groups. In turn 2 and turn 3, they only change a little. So one turn is enough.


---

## Slide 15: ★ Do more turns help? (2) Normal frames（约 70 秒）

*（15 分钟版跳过）两件事：第一圈不伤普通帧，再多跑误差慢慢变大；标注和修复是互补的。*

*看屏幕的顺序：① 第二个方面：普通帧（变差了还是不变）② 纵轴换成真值帧上的中位误差，柱子和上一页一样 ③ 比较深灰和黑色：20 帧的模型和平台点模型接近，但没那么准，和前面的结果一致（大部分视频 40 帧以内到平台点；具体数字屏幕上有，不念）④ 第一圈变化很小，之后慢慢变高，所以只用一圈 ⑤ 结论：标注让点准，修复去掉错帧。*

**中文**：现在看第二个方面：普通帧。**这里的纵轴是真值帧上的中位误差，真值帧绝大部分都是普通帧。**柱子和上一页一样。**先比较深灰色和黑色两根柱子。**20 帧的模型和平台点模型很接近，但没那么准。这和前面的结果一致：大部分视频 40 帧以内就到平台点。**再看每一圈。**第一圈之后，误差变化很小。第二圈、第三圈之后，两组的误差都慢慢变高。这也是我们只用一圈的原因。所以这两部分是互补的：主动学习让点更准，修复去掉错帧。

**English**: Now the second side: the normal frames. **The y-axis here is the median error on the truth frames, and almost all of them are normal frames.** The bars are the same as on the last slide. **First, compare the dark gray bar and the black bar.** The 20-label model is close to the plateau model, but a little less accurate. So it is consistent with the earlier result. Most videos reach the plateau within 40 labels. **Then look at the turns.** After turn 1, the error changes only a little. After turn 2 and turn 3, it slowly goes up, in both groups. That's also why we use only one turn. So the two parts work together: active learning makes the points accurate, and the repair removes the wrong frames.


---

## Slide 16: Analyzing the model output, frame by frame（约 70 秒）

*只说一件事：用循环一圈之后的模型输出，逐帧分析四个量；眨眼的时候四条曲线一起变。图：视频 16 整段，四行。*

*看屏幕的顺序：① 用模型的输出来分析：四条曲线 = 四个信号 ② 瞳孔面积：四个点算出来，中位误差 5.1% ③ 睁眼高度：低于眼宽的 35% 算没睁开，每只小鼠一样，91% 判对 ④ 指着第 2 行往下的尖刺：眨眼，另外三条也在变，对得上 ⑤ 每一帧，不平滑。（仍被标出的帧带标记：屏幕上有，不念）*

**中文**：现在可以用模型的输出来分析眼睛。**这是视频 16 整段 20 分钟的四个信号：瞳孔面积、睁眼高度、最低置信度、瞳孔位置。**瞳孔面积由四个瞳孔点算出来。在测试帧上，中位误差是 5.1%。睁眼高度是上下眼睑点之间的距离。低于眼宽的 35%，就算眼睛没有睁开。每只小鼠用的都是同一个数，在我用眼睛判断过的帧上，91% 是对的。**看睁眼高度这些往下的尖刺，这就是眨眼。**同一时刻，另外三条曲线也在变。我们分析每一帧，不做平滑。

**English**: Now we can use the model output to analyze the eye. **These are four signals of video 16, all 20 minutes: the pupil area, the eye opening, the lowest confidence, and the pupil position.** The pupil area is calculated from the four pupil points. On the test frames, the median error is 5.1 percent. The eye opening is the distance between the top and the bottom eyelid points. If it is below 35 percent of the eye width, we say the eye is not open. We use the same number for every mouse, and it is right on 91 percent of the frames I judged by eye. **Now look at these dips in the eye opening. These are blinks.** The other three traces change at the same points. We analyze every frame, with no smoothing.


---

## Slide 17: Summary, open questions and next steps（约 135 秒）

*三点总结，两个问题，三个下一步。最后说 Thank you。*

*看屏幕的顺序：左栏讲三点：① 主动学习：40 帧以内 ② 自动修复：一圈之后还有 0.3% 到 2.9% ③ 模型输出：四个信号（文献那一条屏幕上有，不念）。右栏上面两个问题：④ 闭眼的帧没有修 ⑤ 怎么用很少的标注准确估计：现在一两张错帧影响就很大。右栏下面三个下一步：⑥ 多个候选位置，受 DeepFly3D 启发（我们现在只取第二个峰）；初步测试已经有改进 ⑦ Kaiwen 提出的：换几种骨干网络投票，ensemble，可能进一步改进 ⑧ 我刚想到的，还没测试：主动学习和修复现在是分开的两步，放进同一个循环（标 20 帧 → 修复一圈 → 重复），每一轮都有新标注，错帧可能进一步下降，普通帧也可能保持准确。最后说 Thank you。*

**中文**：总结一下，一共三点。第一，主动学习。一个新视频只需要标 40 帧以内。第二，自动修复。在我们查过的四个视频上，一圈之后还有 0.3% 到 2.9% 的帧是错的。第三，模型输出。每一帧都能得到四个信号。还有两个没解决的问题。第一，闭眼的帧没有被修复。第二，怎么用很少的标注，准确地估计整段视频里有多少错帧？现在一两张错帧就能让结果变很多。下一步我有三个想法。第一个是受一篇文章 DeepFly3D 的启发。他们取好几个候选位置。我们现在只取第二个峰，所以可以扩大候选的范围，比如第三峰，或者用眼睛的形状推出来的位置。我们的初步测试已经看到了改进。第二个想法是 Kaiwen 提出的。训练几种不同的骨干网络，让它们投票，也就是 ensemble（集成）。这可能带来进一步的改进。第三个是我刚想到的，还没有测试。现在主动学习和修复是分开的两步。我们可以把它们放进同一个循环：标 20 帧，跑一圈修复，然后重复。每一轮都有新的标注，错帧可能会进一步下降。普通帧也可能保持准确。谢谢大家，欢迎提问。

**English**: To sum up, I have three points. First, active learning. We only need to label up to 40 frames for a new video. Second, the automatic repair. On the four videos we checked, after one turn, 0.3 to 2.9 percent of frames are still wrong. And third, the model output. We get four signals in every frame. We have two open questions. First, the closed-eye frames are not repaired. Second, how can we estimate the wrong frames in a whole video accurately, with few labels? Right now, one or two wrong frames can change the result a lot. For next steps, I have three ideas. The first one is inspired by a paper, DeepFly3D. They take several candidate positions. We only take the second peak, so we can enlarge our candidate set: for example, the third peak, or a position predicted from the eye shape. Our first test has already shown an improvement. The second idea was suggested by Kaiwen. We train different backbones and let them vote, as an ensemble. It may allow further improvement. The third one is an idea I just came up with, and it is not tested yet. Now active learning and the repair are two separate steps. We could put them into one loop: label 20 frames, run one turn of the repair, and repeat. With new labels in every round, the wrong frames may go down further. And it may keep the normal frames accurate. Thank you. I'm happy to take questions.


---

## 备用页 / Backup slides（被问到才翻）

**18. Backup: index**
中文：备用页目录。
English: Index of the backup slides.

**19. Backup: model and settings**
中文：所有模型的设置。
English: Settings of every model in the talk.

**20. Backup: backbone**
中文：为什么用 ResNet-50：第一个视频上五种里测试误差最低，而且快。
English: Why ResNet-50: lowest test error of the five on the first video, and fast.

**21. Backup: how each point is defined**
中文：每个点怎么定义？**左边，瞳孔是一个椭圆。**四个红点是它两条轴的端点。有时候眼睑或毛挡住了最上面，我们就把椭圆补全，仍然标它的最高点。**右边是四个蓝点。**上、下眼睑点是两条眼睑边缘的中点。眼角是两条边缘相交的地方。我们取阴影的外侧和反光的外侧，因为我们认为这两处仍然是眼睛的一部分。两个眼角之间的距离就是眼宽。大部分误差和阈值用它做单位，这样同一套方法可以用到其他视频和小鼠上。
English: So how do we define each point? **On the left, the pupil is an ellipse.** The four red points are the ends of its two axes. Sometimes the lid or the fur hides the top. Then we complete the ellipse, and still mark its top. **On the right are the four blue points.** The eyelid top and bottom are the midpoints of the two lid margins. The corners are where the two margins cross. We take the outer side of the shadow and the outer side of the reflections, because we think both are still part of the eye. The distance between the two corners is the eye width. We use it as the unit for most errors and thresholds, so the same method can carry over to other videos and mice.

**22. Backup: how the error is computed**
中文：误差的单位是像素。一个点的误差，是模型的位置和人工标注之间的距离。一帧的误差，是 8 个距离的均方根。一个视频的误差，是它 50 张测试帧的中位数，所以少数几张偏得很远的帧不会改变这个数。
English: The error is in pixels. For one point, it is the distance between the model and the human label. For one frame, we take the root mean square of the eight distances. For one video, we take the median over its 50 test frames, so a few frames that are far off do not change the number.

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

**27. Backup: how the finders were chosen (1), all signals**
中文：我们先比了 DeepLabCut 自带的信号：jump、低置信度和 fitting，fitting 明显最好。后来试了眼睛形状的 PCA，效果一样好。另外两种好的是专门训练的检测器和几种信号的组合，都更复杂。
English: We first compared the signals in DeepLabCut: jump, low confidence and fitting. Fitting was clearly the best. Then we tried a PCA of the eye shape, and it works just as well. The other good ones are a trained detector and combinations, which are more complex.

**28. Backup: how the finders were chosen (2), why both**
中文：它们看的东西不同，所以各自都会漏。fitting 看时间，几个点一起偏过去并停在那里，它就看不出来。PCA 看形状，形状还像正常的，它就看不出来。漏掉一张错帧，比误标一张对的更糟：误标最多是这一帧不进训练。所以取并集。
English: They look at different things, so each one misses some wrong frames. Fitting looks at time, so it misses frames where the points move together and stay there. The PCA looks at shape, so it misses frames where the shape still looks normal. Missing a wrong frame is worse than flagging a right one, because a flagged right frame is at most not used for training. So we take the union.

**29. Backup: the PCA with few labels**
中文：PCA 是从人工标注里学的，所以我们担心标注太少。用固定阈值时，这确实是个问题。改成相对这个视频自己中位数的阈值，就稳定了。而且 fitting 完全不需要标注。
English: The PCA learns from the human labels, so we were worried about few labels. With a fixed threshold that was a real problem. With a threshold relative to the video's own median, it is stable. And fitting needs no labels at all.

**30. Backup: how the shape check works**
中文：形状检查分两部分。瞳孔的点对照同一帧的眼角和眼睑来检查。眼角对照整个视频来检查，眼睑对照眼角来检查。
English: The shape check has two parts. The pupil points are checked against the corners and eyelids of the same frame. The corners are checked against the whole video, and the eyelids against the corners.

**31. Backup: acceptance checks compared**
中文：我们在真值帧上比了七种验收办法。上面一行是 fitting 标出的帧，下面一行是 PCA 标出的帧。左边，蓝柱越高越好：修好的错帧更多。右边，灰柱越高越好：没被动的对帧更多；红色是把对的帧改坏了。第一种，也就是人工标注的范围，在两行里都是最好的，所以我们用它。
English: We compared seven ways to accept a repair, on the truth frames. The top row is for the frames that fitting flags, the bottom row for the PCA. On the left, a higher blue bar is better: more wrong frames are repaired. On the right, a higher grey bar is better: more right frames are left alone. Red means a right frame was made worse. The first way, the range of the human labels, is the best in both rows. So we use it.

**32. Backup: repairs checked by eye**
中文：这是在整段视频上、没有标注的帧上做的人眼核对。174 张修复过的帧里，149 张是对的。184 张仍被标出的帧里，101 张是真错，其余大多是对的、但被 fitting 标出。这次核对只用了 fitting，是在加入 PCA 之前做的。
English: This is a check by eye on the whole videos, on frames without labels. Of 174 repaired frames, 149 are right. Of 184 frames that stay flagged, 101 are really wrong. The rest are mostly right, but flagged by fitting. This check was done with fitting only, before we added the PCA.

**33. Backup: more repair examples**
中文：例子。
English: Examples.

**34. Backup: three turns of the loop, all 19 videos**
中文：第一圈里，191 帧从错变对，13 帧从对变错。第一圈减少错帧；第二圈没看到效果；第三圈还不能判断。
English: In turn 1, 191 wrong frames became right, and 13 right frames became wrong. Turn 1 reduces wrong frames; turn 2: no effect seen; turn 3: not judged yet.

**35. Backup: the hand-labeled frames, three sets**
中文：三套人工标注的帧，都从不用于训练。
English: Three sets of hand-labeled frames. None of them is ever trained on.

**36. Backup: how the check frames were drawn**
中文：每个视频在第 2 圈之后抽一次，按哪些模型标出这一帧分五层。
English: One draw per video after turn 2, in five layers by which models flag the frame.

**37. Backup: how the whole-video sample was drawn**
中文：每个视频在三圈都跑完后随机抽一次，标一次，所有模型共用。
English: One random sample per video after all three turns, labeled once and reused for every model.

**38. Backup: how a closed eye is recognised in the repair**
中文：修复里，瞳孔看不见才算闭眼。用瞳孔四个点的置信度判断，不用眼睑的距离，因为这时候眼睑的点本身可能是错的。
English: In the repair, an eye counts as closed when the pupil cannot be seen. We measure this with the confidence of the four pupil points, not with the eyelid distance, because at this stage the eyelid points themselves can be wrong.

**39. Backup: which frames go into training, two turns**
中文：只放修好的帧就有效；三个版本接近。
English: Repaired frames alone are effective; the three versions are close.

**40. Backup: 20 labels and the loop against the plateau, four models**
中文：比较所涉及的四个模型。
English: The four models that the comparison is about.

**41. Backup: moving the 14% line**
中文：如果移动这条线呢？这里只移动线，被标出的帧不变。左边是每个模型自己标出的帧，曲线是其中有多少超过这条线。黑线是循环之前，彩色线是循环之后。黑线一直在最上面，说明循环之后，标出的帧里超过线的更少。右边是没被标出的帧，在我们这条线附近几乎没有超过线的，所以漏掉的很少。线稍微移动，这两个结果都不变。
English: What if we move the line? Here we only move the line. The flagged frames stay the same. On the left are the frames each model flags, and the curve shows how many of them are above the line. The black curve is before the loop, the colored curves are after it. The black curve stays on top, so after the loop, fewer of the flagged frames are above it. On the right are the frames we did not flag. Near our line, almost none of them is above it, so we do not miss much. Both results stay the same if we move the line a little.

**42. Backup: next step, more candidate positions**
中文：只改了修复这一步；没有训练，没有新标注。还没有在整段视频上跑。
English: Only the repair step changes; no training and no new labels. Not yet run on whole videos.

**43. Backup: how the four signals are calculated**
中文：四个量都来自同一帧的八个点。瞳孔面积是椭圆的面积：四分之 π，乘宽，乘高。睁眼高度是两个眼睑点之间的距离。置信度取四个瞳孔点里最低的一个。位置是瞳孔的中心。
English: All four come from the eight points of the same frame. The pupil area is the area of the ellipse: pi over four, times the width, times the height. The eye opening is the distance between the two eyelid points. The confidence is the lowest one of the four pupil points. The position is the center of the pupil.

**44. Backup: 30 seconds of the traces**
中文：逐帧看一次眨眼，没有平滑。
English: A blink frame by frame, no smoothing.

**45. Backup: pupil area, four points or three**
中文：上点是最难标的点，但还是需要它。只用三个点，是量一半的高度再乘 2。所以点偏 5 个像素，高度就差 10 个像素。所以四个点更好。
English: The top point is the hardest point, but we still need it. With three points, we measure half of the height and double it. So if a point is 5 pixels off, the height is 10 pixels off. So four points are better.

**46. Backup: how the open / not open threshold was chosen**
中文：我们分两步做的。第一步，我用眼睛判断了 226 帧，判断的时候看不到任何数字。两群能分开，所以线画在眼宽的 35%。第二步，我又判断了别的视频的 81 张新帧，用同一条线检验，91% 是对的。
English: We did it in two steps. First, I judged 226 frames by eye, without seeing any number. The two groups separate, so we put the line at 35 percent of the eye width. Then I judged 81 new frames, from other videos, and tested the same line. It is right on 91 percent of them.

**47. Backup: related work**
中文：流程里的每一部分都有人做过。DeepLabCut 有挑可疑帧的规则，但这些帧要人重新标。DeepFly3D 取热图的多个峰，并用修正过的帧再训练，但它需要七台相机，而且仍然有大约六千帧是人手改的。Lightning Pose 那个组用可信的帧再训练，但用了多台相机和时间平滑。瞳孔工具把坏帧删掉，或者平滑掉。最后一行是我们：只有一台相机，不做平滑，修复这一步没有人参与。我们没有找到完全一样的工作。这是一个新的组合，不是一个新的想法。
English: Every part of the pipeline exists somewhere. DeepLabCut has rules to pick suspicious frames, but a person relabels them. DeepFly3D takes several heat-map peaks and retrains on corrected frames. But it needs seven cameras, and people still corrected about six thousand frames by hand. The Lightning Pose group retrains on confident frames, but with several cameras and smoothing over time. Pupil tools delete or smooth the bad frames. Ours is the last row: one camera, no smoothing, and no person in the repair step. We did not find identical work. It is a new combination, not a new idea. We also did not find a paper that compares active learning with automatic repair on the same videos.

**48. Backup: the estimate with 95% confidence intervals**
中文：黑线是 95% 置信区间。柱子是在抽样帧上数出来的，所以整段视频的真实值可能落在黑线上的任何位置。黑线很长，是因为稳定层占了视频的大部分，而这一层我们只检查了几十帧。
English: The black lines are 95 percent confidence intervals. The bars are counted on a sample, so the real value for the whole video can be anywhere on the line. The lines are long because the stable layer is most of the video, and we only checked a few dozen of its frames.

**49. Backup: where the 0.3 to 2.9% comes from**
中文：对四个视频做了和第 13 页一样的计算。粉色是一圈之后。最低是视频 17，0.3%，最高是视频 10，2.9%，这就是这个范围。视频 10 的稳定层里找到了一张错帧。这一层占视频的 94%，所以这一张就加了 1.3 个百分点。这也是为什么怎么估计还是一个没解决的问题。
English: We did the same calculation as on slide 13 for four videos. The pink bars are after one turn. The lowest one is video 17, 0.3 percent, and the highest one is video 10, 2.9 percent. That is the range. In video 10, we found one wrong frame in the stable layer. This layer is 94 percent of the video, so this one frame adds 1.3 points. That is why the estimate is still an open question.

**50. Backup: slide 4, The pipeline**
中文：第 4 页的备用页。
English: The backup slides of slide 4.

**51. Backup: slide 5, Labels needed per new video**
中文：第 5 页的备用页。
English: The backup slides of slide 5.

**52. Backup: slide 7, What counts as a wrong frame**
中文：第 7 页的备用页。
English: The backup slides of slide 7.

**53. Backup: slide 8, Finding wrong frames without labels**
中文：第 8 页的备用页。
English: The backup slides of slide 8.

**54. Backup: slide 9, Repair: second heat-map peak, checked by shape**
中文：第 9 页的备用页。
English: The backup slides of slide 9.

**55. Backup: slide 10, Retrain on the video's own frames**
中文：第 10 页的备用页。
English: The backup slides of slide 10.

**56. Backup: slide 12, Result on all 19 videos**
中文：第 12 页的备用页。
English: The backup slides of slide 12.

**57. Backup: slide 13, How many frames are still wrong**
中文：第 13 页的备用页。
English: The backup slides of slide 13.

**58. Backup: slide 14, Do more turns help? (1) Wrong frames**
中文：第 14 页的备用页。
English: The backup slides of slide 14.

**59. Backup: slide 16, Analyzing the model output, frame by frame**
中文：第 16 页的备用页。
English: The backup slides of slide 16.

**60. Backup: slide 17, Summary, open questions and next steps**
中文：第 17 页的备用页。
English: The backup slides of slide 17.

---

## 可能被问的问题 / Likely questions（回答一两句就够）

**Q1. 第 13 页：为什么写着 4 次里被标出 4 次？ / Slide 13: what does flagged 4 times of 4 mean?**
中文：做这个实验的时候，我把自动修复跑了三圈。所以一共看四次：循环之前一次，每一圈之后各一次。分层只决定我去哪里抽帧来标注，不会让结果偏高或者偏低。这一页只看一圈之后的结果。
English: In this experiment, I ran the automatic repair for three turns. So we check the flags four times: before the repair, and after each turn. The layers only decide where I take the frames to label. They don't bias the result. On this slide, we only look at the result after one turn.

**Q2. 第 14 页：噪声范围是怎么得到的？ / Slide 14: how do you get the noise level?**
中文：我用同样的训练帧，换一个随机种子，把同一个模型再训练一次，看有多少张检验帧的对错不一样。按这个比例算，601 张检验帧里，光是随机就可以差大约 14 张。第二圈是 98 到 91，只差 7 张，所以在噪声以内。
English: I trained the same model again, with the same training frames but a different random seed, and compared the two models on the check frames. From this, on 601 check frames, the number of wrong frames can change by about 14 just by chance. In turn 2, it goes from 98 to 91. That is only 7 frames, so it is within the noise.

**Q3. 第 12 页：修复之后有没有新的错帧？ / Slide 12: are there any new wrong frames after the repair?**
中文：有，但是很少。第一圈里，191 帧从错变对，13 帧从对变错。备用页里有这张表。
English: Yes, a few. In turn 1, 191 wrong frames became right, and 13 right frames became wrong. The table is on a backup slide.

**Q4. 第 10 页：怎么判断眼睛是闭着的？为什么和后面的眨眼阈值不一样？ / Slide 10: how do you decide that an eye is closed? Why is it not the blink threshold?**
中文：修复这一步问的是：这一帧的瞳孔还看不看得见。我们用瞳孔四个点的平均置信度，低于 0.40 就算闭眼。这些帧不修，也不进训练集。这里不用上下眼睑的距离，因为这时候眼睑的点本身可能是错的，睁着的眼也会被算成闭眼。后面的眨眼信号问的是另一件事：眼睛睁没睁开。它用的是最后那个模型的输出。半闭但瞳孔看得见的帧，照常修复。
English: In the repair, the question is whether the pupil can still be seen. We use the mean confidence of the four pupil points. Below 0.40, the frame counts as closed. We do not repair it, and it does not go into training. We do not use the eyelid distance here, because at this stage the eyelid points themselves can be wrong, and then an open eye looks closed. The blink signal later asks a different question, whether the eye is open, and it uses the output of the final model. A half-closed eye with a visible pupil is repaired like any other frame.

**Q5. 第 9 页：形状检查具体是怎么做的？ / Slide 9: how does the shape check work?**
中文：分两部分。瞳孔的 4 个点，量的是它们相对于同一帧的眼角和眼睑的位置。眼角，是和整个视频里通常的眼睛比：眼宽、角度、中心位置。眼睑的点，量的是它们相对于眼角的位置。每个量允许的范围都来自人工标注。修复之后所有的量都在范围内，才保留这次修复。
English: It has two parts. For the four pupil points, we measure where they sit relative to the corners and the eyelids of the same frame. For the corners, we compare with the usual eye of the whole video: its width, its angle and its centre. For the eyelid points, we measure them relative to the corners. For every quantity, the allowed range comes from the human labels. A repair is kept only if all of them are inside the range.

**Q6. 为什么不做时间平滑？ / Why no smoothing over time?**
中文：这些信号之后要和脑信号逐帧对比。平滑会把相邻的帧混在一起，时间就不准了。所以我们只改被标出的帧，而且每次只改这一帧自己。
English: The signals are later compared with brain signals frame by frame. Smoothing mixes neighbouring frames, so the timing is no longer exact. So we only change flagged frames, and each one on its own.

**Q7. 可是 fitting 不是用了时间吗？ / But fitting uses time, doesn't it?**
中文：对，但只用来把一帧标出来，从来不用它去改数值。修复用的是这一帧自己的热图。
English: Yes, but only to flag a frame. It never changes a value. The repair uses the heat map of that frame alone.

**Q8. 为什么不直接多标一些帧？ / Why not simply label more frames?**
中文：到平台点之后，再多标误差也不降了。剩下的错帧是很少见的跳变，随便多标几帧很难碰到它们。循环不用人，一圈就把检验帧里的错帧从 266 降到 88。
English: After the plateau, more labels do not lower the error. The wrong frames that remain are rare jumps, and a few more labels rarely hit them. The loop needs no person, and one turn cuts the wrong check frames from 266 to 88.

**Q9. 14% 这条线是怎么定的？ / How did you choose the 14 percent line?**
中文：是从直方图上读出来的。主体在眼宽的 13% 左右结束，12.7% 到 15.3% 之间一帧都没有。所以线稍微移动一点，结果不变。
English: We read it off the histogram. The main group ends at about 13 percent of the eye width, and there is no frame between 12.7 and 15.3 percent. So moving the line a little does not change the result.

**Q10. 修复到底有没有用？ / Does the repair really help?**
中文：有。只把修好的帧放进训练，四个视频上错帧就从 48 降到 15。只放没被标出的帧是 17，两种都放是 14。三者很接近，所以我们不排名。
English: Yes. With only the repaired frames in training, the wrong frames on four videos fall from 48 to 15. With only the frames never flagged it is 17, and with both 14. The three are close, so we do not rank them.

**Q11. 剩下的错帧是什么样的帧？ / What are the frames that are still wrong?**
中文：它们几乎都在每次都被标出的那一层。主要是眼睛闭着或半闭的帧、好几个点同时被甩走的帧，还有瞳孔边缘模糊的视频。从来没被标出的稳定帧里，错帧非常少：四个视频一共查了 304 帧，只有 1 帧是错的。
English: Almost all of them are in the layer that is flagged every time. They are mostly frames with a closed or half-closed eye, frames where several points are thrown at once, and videos with a blurry pupil edge. In the stable frames that are never flagged, wrong frames are very rare: of 304 such frames checked on four videos, 1 was wrong.

**Q12. 换一只新小鼠要多少帧？ / How many labels does a new mouse need?**
中文：新小鼠需要自己的标注，但 20 帧就能起步。第二只小鼠没有标注时误差是 208 像素，标 20 帧后是 10 像素。第三只小鼠没有标注时就只有 26 像素了，因为模型已经见过两只。
English: A new mouse needs its own labels, but 20 are enough to start. For the second mouse the error was 208 pixels with no labels and 10 pixels after 20 labels. For the third mouse it was only 26 pixels with no labels, because the model had already seen two mice.

**Q13. 换一台设备或者别的相机呢？ / What about another rig or camera?**
中文：还没有试过。大部分阈值用眼宽做单位，不是像素，所以应该能直接用，但这一点还需要验证。
English: We have not tested that. Most thresholds are in units of the eye width, not pixels, so they should carry over. But this still needs to be checked.

**Q14. 一个视频要花多少时间？ / How long does one video take?**
中文：人只需要标 20 到 40 帧，模型先预标，人再改。机器这边，一圈是训练约 101 分钟，预测整段视频约 88 分钟，在一台笔记本上。
English: A person labels 20 to 40 frames; the model pre-labels them and the person corrects. For the computer, one turn is about 101 minutes of training and about 88 minutes to predict the whole video, on a laptop.

**Q15. 和 Lightning Pose、Facemap 比怎么样？ / How does it compare with Lightning Pose or Facemap?**
中文：我们还没有做正面的比较。这些工具用了时间平滑或者多台相机，我们的条件是单相机、不平滑。这个比较在待办里。
English: We have not run a head-to-head comparison yet. Those tools use smoothing over time or several cameras. Our setting is one camera and no smoothing. This comparison is on our list.

**Q16. 为什么第二圈没有用？ / Why does a second turn not help?**
中文：第一圈之后还错的帧，基本就是每一圈都被标出的那些帧。它们修不好，就一直不进训练集，所以模型从来没见过它们的正确样子。下一步试更多的候选位置，就是为了这些帧。
English: The frames still wrong after turn one are mostly the frames that are flagged in every turn. They cannot be repaired, so they never enter the training set, and the model never sees a correct example of them. Trying more candidate positions is meant for these frames.

**Q17. 瞳孔上缘被眼睑挡住的时候怎么办？ / What if the eyelid covers the top of the pupil?**
中文：标注者按椭圆来估计上点的位置。上点确实是最不准的一个点。但用四个点算面积，误差是 5.1%，不用上点是 8.6%，所以还是用四个点更好。
English: The labeler estimates the top point from the ellipse. The top point is the least accurate of the eight. But the area from four points has an error of 5.1 percent, against 8.6 percent without the top point, so four points are still better.

**Q18. 为什么不用模型自己的置信度来找错帧？ / Why not use the model's confidence to find wrong frames?**
中文：我们比过。置信度低的时候误差确实更大，但要找出全部错帧，它会误标更多对的帧。fitting 和 PCA 误标得最少。备用页里有这张图。
English: We compared it. Low confidence does go with larger error. But to find all the wrong frames, it flags more right frames by mistake. Fitting and the PCA flag the fewest. There is a backup slide on this.

**Q19. 第 17 页：为什么换骨干网络，而不是换随机种子？ / Slide 17: why different backbones, and not only different random seeds?**
中文：我们在一个视频上试过两个随机种子，它们错的帧几乎一样，所以投票帮助不大。初步看了两个视频，ResNet-50 和 HRNet-W32 有一部分错在不同的帧上，所以换骨干网络值得试。
English: We tried two random seeds on one video, and they were wrong on almost the same frames, so voting would not help much. In a first look at two videos, ResNet-50 and HRNet-W32 were partly wrong on different frames. So different backbones are worth trying.

**Q20. 第 16 页：没睁开就是眨眼吗？ / Slide 16: is not open the same as a blink?**
中文：不一定。有些视频里，小鼠的眼睛会很长时间半闭着，这些帧也算没睁开。眨眼是很短的、往下的尖刺。
English: Not always. In some videos, the mouse keeps the eye half closed for a long time, and these frames also count as not open. A blink is a short, sharp dip.

**Q21. 眨眼的时间过程分析了吗？ / Did you analyse the timing of blinks?**
中文：还没有。现在是逐帧判断眼睛睁没睁开。一次眨眼的开始、结束和频率，是下一步单独的分析。
English: Not yet. For now we judge frame by frame whether the eye is open. The start, the end and the rate of blinks are a separate analysis, still to do.

**Q22. 为什么用 ResNet-50？ / Why ResNet-50?**
中文：在第一个视频上我们比了五种网络。ResNet-50 的测试误差最低，训练也快。备用页里有图。
English: We compared five backbones on the first video. ResNet-50 had the lowest test error, and it trains fast. There is a backup slide.

**Q23. 代码和结果在哪里？ / Where are the code and the results?**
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
