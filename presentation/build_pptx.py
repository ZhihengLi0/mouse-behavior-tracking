#!/usr/bin/env python3
"""Build the talk for the Mitra lab (16:9, speaker notes on every slide), its speaker script and its outline.

    /Users/lizhiheng/miniforge3/envs/DEEPLABCUT/bin/python make_figures.py      (figures/ and stats.json)
    /Users/lizhiheng/miniforge3/bin/python build_pptx.py          -> MouseEyeTracking_MitraLab_202612.pptx,
                                                                     speech_script.md, outline.md
    /Users/lizhiheng/miniforge3/bin/python build_pptx.py --zh     -> ..._zh.pptx: the same deck with Chinese text (for reading)

Format follows the LED talk of 2026-12-02: white, Arial, title top left with a thin rule, one figure and at most
three short lines per slide, details in the backup. 17 main slides for 20 minutes; the three slides marked STAR
are skipped in the 15-minute version. Every number on a slide or in the script is read from stats.json
(written by make_figures.py from the result tables); nothing is typed in, except the facts about other papers on
the related-work slide, which come from docs/literature_summary_short_2026-12-04.html.
"""
import json
import os
import re
import sys

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ZH = "--zh" in sys.argv
STILL = "--still" in sys.argv   # deck without the video clip (a still frame instead): the copy the PDFs are made from


def Z(en, zh):
    return zh if ZH else en


HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
NAME = "MouseEyeTracking_MitraLab_202612"
PPTX = os.path.join(HERE, NAME + ("_zh" if ZH else "") + ("_still" if STILL else "") + ".pptx")
SPEECH = os.path.join(HERE, "speech_script.md")
OUTLINE = os.path.join(HERE, "outline.md")
WPM = 112                      # speaking rate of the LED talk

NAVY, DARK, GRAY = RGBColor(0x1F, 0x38, 0x64), RGBColor(0x33, 0x33, 0x33), RGBColor(0x66, 0x66, 0x66)
HEAD = RGBColor(0xEE, 0xF2, 0xF8)
SW, SH = Inches(13.333), Inches(7.5)
L, T, W = Inches(0.55), Inches(1.25), Inches(12.3)

st = json.load(open(os.path.join(HERE, "stats.json")))
D, LB, TR, WR, FD, RP, LP = st["data"], st["labels"], st["transfer"], st["wrong"], st["finders"], st["repair"], st["loop"]
TS, WV, LY, AR, BK, CP, TN, TC = (st["training_sets"], st["whole_video"], st["layers_example"], st["area"], st["blink"],
                                  st["candidate_pool"], st["two_networks"], st["traces"])

prs = Presentation()
prs.slide_width, prs.slide_height = SW, SH
BLANK = prs.slide_layouts[6]
n_slide = 0
speech = []          # dicts: n, title, star, backup, sec, cue_zh, zh, en, lines, fig


# ───────────────────────────────────────────────────────────────── helpers (as in the LED talk)
def textbox(s, l, t, w, h):
    tb = s.shapes.add_textbox(l, t, w, h)
    tb.text_frame.word_wrap = True
    return tb


def run(p, text, size, color=DARK, bold=False, italic=False):
    r = p.add_run()
    r.text = text
    r.font.size, r.font.color.rgb, r.font.name = Pt(size), color, "Arial"
    r.font.bold, r.font.italic = bold, italic
    if ZH:
        rpr = r._r.get_or_add_rPr()
        rpr.append(rpr.makeelement(qn("a:ea"), {"typeface": "Microsoft YaHei"}))
    return r


def title(s, text, sub=None):
    tb = textbox(s, L, Inches(0.25), W, Inches(0.8))
    run(tb.text_frame.paragraphs[0], text, 26, NAVY, bold=True)
    if sub:
        run(tb.text_frame.add_paragraph(), sub, 14, GRAY)
    ln = s.shapes.add_shape(1, L, Inches(1.06), W, Emu(18000))
    ln.fill.solid(); ln.fill.fore_color.rgb = NAVY; ln.line.fill.background()


def lines(s, items, l, t, w, h, size=17, bullet=True):
    """One paragraph per item, with a real PowerPoint bullet (hanging indent) unless bullet=False."""
    tb = textbox(s, l, t, w, h)
    tf = tb.text_frame
    for i, txt in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        if bullet:
            pPr = p._p.get_or_add_pPr()
            ind = int(Pt(size) * 1.1)
            pPr.set("marL", str(ind)); pPr.set("indent", str(-ind))
            pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
            pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
        run(p, txt, size)
    speech[-1]["lines"] += list(items)


def pic(s, name, l, t, max_w, max_h, align="center"):
    path = os.path.join(FIG, name)
    w0, h0 = Image.open(path).size
    scale = min(max_w / w0, max_h / h0)
    w, h = int(w0 * scale), int(h0 * scale)
    x = l if align == "left" else l + int((max_w - w) / 2)
    s.shapes.add_picture(path, x, t + int((max_h - h) / 2), width=w, height=h)
    return x, t + int((max_h - h) / 2), w, h


def caption(s, text, l, t, w, size=11):
    tb = textbox(s, l, t, w, Inches(0.6))
    run(tb.text_frame.paragraphs[0], text, size, GRAY, italic=True)


def plain(text):
    return text.replace("**", "")


def seconds(en):
    return int(round(len(plain(en).split()) / WPM * 60 / 5.0)) * 5


def new(ttl, sub=None, fig=None, zh="", en="", cue="", star=False, backup=False):
    """One slide; zh / en are the spoken text (the speaker notes carry the text of the deck's language)."""
    global n_slide
    if fig and not os.path.exists(os.path.join(FIG, fig)):
        raise SystemExit("figure missing for '%s': %s (run make_figures.py first)" % (ttl, fig))
    n_slide += 1
    s = prs.slides.add_slide(BLANK)
    if ttl:
        title(s, ttl, sub)
    tb = textbox(s, Inches(12.5), Inches(7.05), Inches(0.6), Inches(0.35))
    run(tb.text_frame.paragraphs[0], str(n_slide), 10, GRAY)
    s.notes_slide.notes_text_frame.text = plain(zh if ZH else en) or (ttl or "")
    speech.append({"n": n_slide, "title": ttl or "Title", "star": star, "backup": backup, "sec": seconds(en), "cue": cue,
                   "zh": zh, "en": en, "lines": [], "fig": fig})
    return s


def table(s, rows, l, t, w, h, col_w=None, size=13):
    shape = s.shapes.add_table(len(rows), len(rows[0]), l, t, w, h)
    tbl = shape.table
    tblPr = shape._element.graphic.graphicData.tbl.tblPr
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None:
        sid.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"            # no style, table grid
    for j, cw in enumerate(col_w or []):
        tbl.columns[j].width = cw
    for i, row in enumerate(rows):
        for j, c_ in enumerate(row):
            c = tbl.cell(i, j)
            c.text = ""
            run(c.text_frame.paragraphs[0], str(c_), size, NAVY if i == 0 else DARK, bold=(i == 0))
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.04)
            if i == 0:
                c.fill.solid(); c.fill.fore_color.rgb = HEAD
    return tbl


def fig_top(s, name, h, items, cap=None, size=17):
    """Figure across the slide, optional grey caption, bullets below."""
    pic(s, name, L, T, W, Inches(h))
    y = T + Inches(h) + Inches(0.05)
    if cap:
        caption(s, cap, L, y, W)
        y += Inches(0.36)
    else:
        y += Inches(0.12)
    lines(s, items, L, y, W, SH - y - Inches(0.1), size=size)


def fig_left(s, name, w, h, items, cap=None, size=17, top=0.0):
    """Figure on the left, bullets on the right."""
    x, y, pw, ph = pic(s, name, L, T + Inches(top), Inches(w), Inches(h), align="left")
    if cap:
        caption(s, cap, L, y + ph + Inches(0.05), Inches(w))
    tl = L + Inches(w) + Inches(0.4)
    lines(s, items, tl, T + Inches(0.25), SW - tl - Inches(0.5), Inches(5.2), size=size)


def callout(s, text, l, t, w, h, size=13, color=NAVY):
    """A label in slide-size text on top of a page figure: white box, thin border. The figure file is not changed."""
    tb = textbox(s, l, t, w, h)
    tb.fill.solid(); tb.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    tb.line.color.rgb = color; tb.line.width = Pt(1)
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = Inches(0.06); tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    run(tf.paragraphs[0], text, size, color, bold=True)
    return tb


def fig_wide(s, name, items, cap, bands=(), ticks=(), notes=()):
    """A wide page figure across the whole slide, unchanged. Its own text is small on a slide, so a few labels in
    slide-size text are added around it and on it:
    bands = (x0, x1, text), fractions of the figure width, written above it with a line showing the extent;
    ticks = (y, text), fraction of the figure height, written left of it;
    notes = (x0, y0, x1, y1, text), fractions of the figure, a white box on it."""
    fl, ft = Inches(0.8), Inches(1.5)
    x, y, pw, ph = pic(s, name, fl, ft, SW - fl - Inches(0.1), Inches(4.15), align="left")
    for x0, x1, text in bands:
        bw = max(int(pw * (x1 - x0)), Inches(1.1))
        tb = textbox(s, x + int(pw * (x0 + x1) / 2) - int(bw / 2), y - Inches(0.36), bw, Inches(0.3))
        tb.text_frame.word_wrap = False
        tb.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
        run(tb.text_frame.paragraphs[0], text, 13, NAVY, bold=True)
        ln = s.shapes.add_shape(1, x + int(pw * x0), y - Inches(0.05), int(pw * (x1 - x0)), Emu(22000))
        ln.fill.solid(); ln.fill.fore_color.rgb = NAVY; ln.line.fill.background()
    for yf, text in ticks:
        tb = textbox(s, Inches(0.02), y + int(ph * yf) - Inches(0.17), fl - Inches(0.02), Inches(0.3))
        tb.text_frame.word_wrap = False
        tb.text_frame.margin_right = Inches(0.03)
        tb.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
        run(tb.text_frame.paragraphs[0], text, 12, DARK, bold=True)
    for x0, y0, x1, y1, text in notes:
        callout(s, text, x + int(pw * x0), y + int(ph * y0), int(pw * (x1 - x0)), int(ph * (y1 - y0)))
    yb = y + ph + Inches(0.03)
    caption(s, cap, L, yb, W)
    yb += Inches(0.42)
    lines(s, items, L, yb, W, SH - yb - Inches(0.1), size=16)


def n0(x):
    return format(int(round(x)), ",")


def pct(x, d=1):
    return ("%%.%df" % d) % x


# ───────────────────────────────────────────────────────────────── numbers used on the slides
frames_m = "%.1f" % (D["frames_total"] / 1e6)
frames_wan = "%d" % round(D["frames_total"] / 1e4)      # Chinese counts in units of 10,000
frames_k = int(round(D["frames_per_long_video"] / 1000.0))
minutes = int(round(D["minutes_long_video"]))
PF, TF = LB["pluto_first"], LB["terra_first"]
line_pct = int(round(WR["line"] * 100))
t1, t2, t3 = LP["turn1"], LP["turn2"], LP["turn3"]
cost = LP["cost"]
hours = int(round(cost["hours_per_video_turn"]))
model_frames = int(round(cost["model_frames_turn1_median"], -2))
wv = WV["by_video"]
VID = [str(v) for v in WV["videos"]]
lab4 = [LB["per_video"][int(v)] for v in VID]
ly = {x["key"]: x for x in LY["layers"]}
gap_lo, gap_hi = "%.1f" % WV["median_error_gap_min"], "%.1f" % WV["median_error_gap_max"]
after_lo = min(WV["direct_min"], WV["plateau_loop_min"]); after_hi = max(WV["direct_max"], WV["plateau_loop_max"])
hi_all = max(x["hi"] for v in VID for x in wv[v].values() if x is not wv[v]["round0_noal"])
turn1_cut = int(round(100.0 * (t1["wrong_before"] - t1["wrong_after"]) / t1["wrong_before"]))

# ═════════════════════════════════════════════════════════════════ 1 title
s = new(None, cue="开场：我是谁，和谁做，讲四点。",
        zh="大家好，我是李志恒，明尼苏达大学的本科生。我和 Kaiwen 一起做小鼠眼睛的追踪，用的是组里的视频。"
           "今天讲我们的流程和结果，分四点：一个新视频要标多少帧，怎么找出错的帧，怎么修，最后能拿到什么。",
        en="Hi everyone, I'm Zhiheng, an undergraduate at the University of Minnesota. I work with Kaiwen on tracking "
           "the mouse eye in the lab's videos. Today I'll show our pipeline and the results, in four points. First, how many "
           "labels a new video needs. Second, how we find wrong frames. Third, how we repair them. And last, what you get in the end.")
tb = textbox(s, Inches(0.9), Inches(2.2), Inches(11.5), Inches(2.0))
run(tb.text_frame.paragraphs[0], Z("Mouse eye tracking with few labels per video", "每个视频只标少量帧的小鼠眼睛追踪"), 36, NAVY, bold=True)
run(tb.text_frame.add_paragraph(), Z("a pipeline that finds and repairs its own wrong frames", "一套自己找出并修复错帧的流程"), 20, GRAY)
tb = textbox(s, Inches(0.9), Inches(4.8), Inches(11.5), Inches(1.4))
run(tb.text_frame.paragraphs[0], Z("Zhiheng Li, University of Minnesota", "李志恒，明尼苏达大学"), 16)
run(tb.text_frame.add_paragraph(), Z("with Kaiwen Sheng", "与 Kaiwen Sheng 合作"), 16)
run(tb.text_frame.add_paragraph(), Z("December 2026", "2026 年 12 月"), 14, GRAY)

# ═════════════════════════════════════════════════════════════════ 2 what the lab needs
s = new(Z("What the lab needs", "组里需要什么"), fig="raw_frame.jpg", cue="只说一件事：每一帧都要对，所以不做平滑；留下两个问题。",
        zh="我从目标讲起。组里用一台红外相机拍头部固定的小鼠的眼睛。**这是一帧原始图像。**"
           "我们想从这些视频里得到每一帧的三样东西：瞳孔大小、眨眼、眼睛的位置。之后这些信号要和脑信号逐帧对比。"
           "所以每一帧自己都要对，我们也不做时间平滑。这样就剩下两个问题。第一，人要标多少帧？第二，模型跑完之后，哪些帧可以信？",
        en="I start with the goal. The lab records the eye of a head-fixed mouse "
           "with an infrared camera. **This is one raw frame.** From these videos we want three things for every frame: "
           "the pupil size, the blinks, and the eye position. Later these signals are compared with brain signals, "
           "frame by frame. So each frame has to be right on its own, and we do not smooth over time. This leaves two "
           "questions. First, how many frames does a person have to label? Second, after the model runs, which "
           "frames can we trust?")
fig_left(s, "raw_frame.jpg", 7.2, 4.75, [
    Z("Wanted for every frame: pupil size, blinks, eye position.", "每一帧都要：瞳孔大小、眨眼、眼睛位置。"),
    Z("They are compared with brain signals frame by frame, so we do not smooth over time.",
      "它们要和脑信号逐帧对比，所以不做时间平滑。"),
    Z("Question 1: how many frames must a person label?", "问题一：人要标多少帧？"),
    Z("Question 2: which frames can we trust?", "问题二：哪些帧可以信？")],
    cap=Z("One raw frame: head-fixed mouse, one infrared camera, %d frames per second." % D["fps"],
          "一帧原始图像：头部固定的小鼠，一台红外相机，每秒 %d 帧。" % D["fps"]), size=18, top=0.15)

# ═════════════════════════════════════════════════════════════════ 3 data and the eight points
s = new(Z("Data and the eight points", "数据和 8 个点"), fig="keypoints_one.jpg", cue="数据规模 + 8 个点是什么；放视频。",
        zh="这是数据：%d 只小鼠的 %d 个视频。大部分视频长 %d 分钟，每秒 %d 帧，一共 %s 万帧。我们追踪 8 个点。"
           "**红色的四个点在瞳孔边缘：上、下、左、右。**我们把瞳孔当成一个椭圆，这四个点就给出它的大小。"
           "**蓝色的四个点给出眼睛睁开的程度：上下眼睑的中点，和两个眼角。**"
           "左边这段视频是模型的原始输出，半速播放，没有做平滑。可以看到瞳孔大小在变，还有一次眨眼。"
           % (D["mice"], D["videos"], minutes, D["fps"], frames_wan),
        en="Here is the data: %d videos from %d mice. Most videos are %d minutes long at %d frames per second, so %s "
           "million frames in total. We track eight points. **The four red points are on the pupil edge: top, bottom, "
           "left and right.** We treat the pupil as an ellipse, so they give its size. **The four blue points give the "
           "eye opening: the middle of the upper and lower eyelid, and the two corners.** The clip on the left is the "
           "raw output of the model, at half speed, with no smoothing. You can see the pupil change size, and one blink."
           % (D["videos"], D["mice"], minutes, D["fps"], frames_m))
MW, MH = Inches(5.45), Inches(5.45 * 576 / 888)
clip, poster = os.path.join(FIG, "demo_clip.mp4"), os.path.join(FIG, "demo_frame.jpg")
if os.path.exists(clip) and not STILL:
    s.shapes.add_movie(clip, L, T + Inches(0.05), MW, MH, poster_frame_image=poster, mime_type="video/mp4")
else:
    s.shapes.add_picture(poster, L, T + Inches(0.05), width=MW, height=MH)
    if not STILL:
        print("demo_clip.mp4 not found: slide 3 shows the still frame only (run make_demo_clip.py)")
clip_s = TC["clip_seconds"][1] - TC["clip_seconds"][0]
play = os.path.exists(clip) and not STILL
caption(s, Z("Model output on video %d: %s, no smoothing.%s" % (TC["video"], ("%d s of video at half speed" % clip_s) if play else "one frame", " Click to play." if play else ""),
             "模型在视频 %d 上的输出：%s，没有平滑。%s" % (TC["video"], ("%d 秒的视频，半速" % clip_s) if play else "其中一帧", "点击播放。" if play else "")), L, T + Inches(0.08) + MH, MW)
tl = L + MW + Inches(0.55)
x, y, pw, ph = pic(s, "keypoints_one.jpg", tl, T + Inches(0.05), SW - tl - Inches(0.5), MH, align="left")
caption(s, Z("One labeled frame. PT, PB, PL, PR: pupil top, bottom, left, right. ET, EB: eyelid top, bottom. NC, TC: nasal and temporal corner.",
             "一帧标注。PT、PB、PL、PR：瞳孔上、下、左、右。ET、EB：上、下眼睑。NC、TC：鼻侧和颞侧眼角。"), tl, T + Inches(0.08) + MH, SW - tl - Inches(0.5))
lines(s, [Z("%d mice, %d videos, %s million frames; about %d minutes per video at %d frames per second." % (D["mice"], D["videos"], frames_m, minutes, D["fps"]),
            "%d 只小鼠，%d 个视频，%s 万帧；每个视频约 %d 分钟，每秒 %d 帧。" % (D["mice"], D["videos"], frames_wan, minutes, D["fps"])),
          Z("Red: four points on the pupil edge. The pupil is treated as an ellipse.", "红色：瞳孔边缘的四个点。把瞳孔当成椭圆。"),
          Z("Blue: the middle of the upper and lower eyelid, and the two eye corners.", "蓝色：上下眼睑的中点，和两个眼角。")],
      L, T + MH + Inches(0.75), W, Inches(1.9))

# ═════════════════════════════════════════════════════════════════ 4 pipeline
s = new(Z("The pipeline", "整个流程"), fig="pipeline.png", cue="两个循环：上面是主动学习（人标），下面是修复再训练（不加标注）；每圈之后人工抽查。",
        zh="这一页是整个流程。**第一步是唯一由人做的一步**：在新视频上标 20 帧。第二步，训练一个 DeepLabCut 模型，预测每一帧。"
           "**上面这个小循环是主动学习**：电脑挑出下一批 20 帧，人来标，再训练，直到误差不再下降。"
           "第三步，找出不该信的帧。第四步，在这些帧里，用模型自己的热图把错的点修好。"
           "第五步，再训练一次，这次把这个视频里模型自己预测的帧也放进去。**这就是循环的一圈。**"
           "每一圈之后，我们人工再标一批新的帧，量一量模型是不是真的变好了。下面一步一步讲。",
        en="This is the whole pipeline. **Step one is the only step done by a person**: we label 20 frames of the "
           "new video. Step two: we train a DeepLabCut model and predict every frame. **The small loop on top is active "
           "learning.** The computer picks the next 20 frames, a person labels them, and we train again, until the error "
           "stops improving. Step three: we find the frames "
           "we should not trust. Step four: in those frames we repair the wrong points "
           "with the model's own heat map. Step five: we "
           "train again, and now we add frames of this video that the model predicted itself. **That is one turn of "
           "the loop.** After each turn we label a new sample by hand, to measure whether the model really got "
           "better. Now the steps one by one.")
fig_top(s, "pipeline.png", 4.35, [
    Z("A person labels only in step 1, 20 frames at a time (active learning).", "人只在第 1 步标注，每次 20 帧（主动学习）。"),
    Z("Steps 3 to 5 add no labels. Nothing is smoothed over time.", "第 3 到 5 步不加标注，也不做时间平滑。"),
    Z("After each turn, a new hand-labeled sample measures what changed.", "每一圈之后，人工再标一批帧，量出变化。")])

# ═════════════════════════════════════════════════════════════════ 5 labels per new video
AXES_CAP = Z("Figure of the project page. x: labels of the video itself, starting again at 0 in each block (blocks in training order). "
             "y: median error on that video's 50 test frames (px, log scale).",
             "项目网页的原图。横轴：这个视频自己的标注数，每一块从 0 重新开始（各块按训练顺序排列）。纵轴：这个视频 50 张测试帧上的中位误差（px，对数坐标）。")
MICE = [(0.027, 0.085, Z("mouse A", "小鼠 A")), (0.088, 0.568, "Pluto"), (0.571, 0.951, "Terra")]       # where the blocks of each mouse are in the figure
PX_TICKS = [(0.358, "100 px"), (0.677, "10 px")]                                                          # where the two labeled ticks are
s = new(Z("Labels needed per new video", "每个新视频要标多少帧"), fig="page_all_view_main.jpg",
        cue="只说一件事：%d 个视频里 %d 个，40 帧以内就到平台。图：一块一个视频，彩色线是这个视频自己的下降。" % (D["videos"], LB["videos_le_40"]),
        zh="第一点，一个新视频要标多少帧？我们每次标 20 帧，等这个视频测试帧上的误差不再下降就停。这个点我们叫平台点。"
           "**这张图是全部 %d 个视频。每一块是一个视频，按训练的顺序。在一块里面，横轴是这个视频自己的标注数，从 0 重新开始。"
           "纵轴是它测试帧上的误差，单位是像素，对数坐标。****彩色的线是这一块的视频。空心圈是它还没有自己的标注的时候。**"
           "看视频 1，它是一只新小鼠的第一个视频。没有标注时误差是 %d 像素，标了 %d 帧之后是 %d 像素。"
           "%d 个视频里有 %d 个，标到 40 帧或更少就停了。灰色的线是其他视频。"
           % (D["videos"], round(PF["zero_px"]), PF["labels"], round(PF["plateau_px"]), D["videos"], LB["videos_le_40"]),
        en="First, how many labels does a new video need? We label 20 frames at a time, and we stop when the error on "
           "the video's test frames stops improving. We call that point the plateau. **This figure shows all %d "
           "videos. Each block is one video, in the order we trained them. Inside a block, x is the number of labels "
           "of that video, starting again at zero. And y is the error on its test frames, in pixels, on a log scale.** "
           "**The coloured line is the video of that block. The open circle is before it has any label of its own.** "
           "Look at video 1, the first video of a new mouse. With no labels the error is %d pixels. With %d labels "
           "it is %d. %d of the %d videos stop with 40 labels or fewer. The grey lines "
           "are the other videos."
           % (D["videos"], round(PF["zero_px"]), PF["labels"], round(PF["plateau_px"]), LB["videos_le_40"], D["videos"]))
fig_wide(s, "page_all_view_main.jpg", [
    Z("Each block is one video: 20 labels at a time, picked by the computer, until the test error stops improving.",
      "每一块是一个视频：每次 20 帧，由电脑挑，直到测试误差不再下降。"),
    Z("%d of %d videos stop with 40 labels or fewer." % (LB["videos_le_40"], D["videos"]),
      "%d 个视频里 %d 个，标到 40 帧或更少就停。" % (D["videos"], LB["videos_le_40"]))],
    cap=AXES_CAP, bands=MICE, ticks=PX_TICKS,
    notes=[(0.152, 0.122, 0.515, 0.196, Z("%d px with no labels, %d px with %d labels" % (round(PF["zero_px"]), round(PF["plateau_px"]), PF["labels"]),
                                           "没有标注时 %d px，标 %d 帧后 %d px" % (round(PF["zero_px"]), PF["labels"], round(PF["plateau_px"]))))])

# ═════════════════════════════════════════════════════════════════ 6 STAR one model for all videos
s = new(Z("One model for all videos", "一个模型用于所有视频"), fig="page_all_view_backtest.jpg", star=True,
        cue="（15 分钟版跳过）只说一件事：同一张图，每个视频一种颜色画到最后，线是平的，新视频不伤旧视频。",
        zh="每个视频都要单独一个模型吗？不用。每个新视频都是和前面所有视频的标注一起训练的。"
           "**这是同一张图。现在每个视频在自己那一块之后，一直保持一种颜色。粗线是它的测试误差，用后面每一个模型去量。**"
           "如果新视频会伤到旧视频，这些线就会往上走。但它们是平的，一直到最右边。"
           "最右边的数字是最后一个模型的误差，它见过全部 %d 个视频：%.1f 到 %.1f 像素。所以加入新视频不会让旧视频变差，一个模型可以用于所有视频。"
           % (D["videos"], TR["px_min"], TR["px_max"]),
        en="Do we need one model per video? No. Each new video is trained together with the labels of all earlier "
           "videos. **This is the same figure. Now each video keeps one colour after its own block. The bold line is "
           "its test error, measured with every later model.** If new videos hurt the old ones, these lines would go "
           "up. But they stay flat, all the way to the right end. The numbers at the right end are the last model, "
           "which has seen all %d videos: %.1f to %.1f pixels. So adding new videos does not make the old ones worse, "
           "and one model can serve all the videos." % (D["videos"], TR["px_min"], TR["px_max"]))
fig_wide(s, "page_all_view_backtest.jpg", [
    Z("The same figure: each video keeps one colour after its own block and is tested with every later model.",
      "同一张图：每个视频在自己那一块之后保持一种颜色，用后面每一个模型来测。"),
    Z("The lines stay flat. Last model: %.1f to %.1f px on the %d test sets, within 20%% of the video's own plateau on %d videos."
      % (TR["px_min"], TR["px_max"], D["videos"], TR["videos_within_20pct_of_own_plateau"]),
      "线是平的。最后一个模型：%d 个测试集上 %.1f 到 %.1f px，%d 个视频与自己的平台点相差 20%% 以内。"
      % (D["videos"], TR["px_min"], TR["px_max"], TR["videos_within_20pct_of_own_plateau"]))],
    cap=AXES_CAP, bands=MICE, ticks=PX_TICKS,
    notes=[(0.634, 0.122, 0.945, 0.196, Z("flat: earlier videos do not get worse", "线是平的：旧视频没有变差"))])

# ═════════════════════════════════════════════════════════════════ 7 what counts as a wrong frame
s = new(Z("What counts as a wrong frame", "什么算错帧"), fig="page_fig_error_line.png",
        cue="只说一件事：错帧不是小误差，是点跳到了别的地方；线在眼宽的 %d%%。" % line_pct,
        zh="找错帧之前，先要定义什么是错帧。每个视频有 70 张人工标注、模型没有训练过的帧，一共 %s 帧。"
           "每一帧，我们算它已标注的点的误差，再除以眼宽。**这张直方图就是这些误差，对数坐标。**"
           "大部分帧在眼宽的 2%% 左右。然后有一段空白，右边远处还有少数几帧。我们把线画在 %d%%，大约 %d 像素。有 %d 帧在线以上。"
           "**下面是其中三帧：绿色是人工标注，红色是模型。**每一帧里都有一个点跳到了别的结构上，比如从瞳孔边缘跳到了毛上。"
           "所以错帧不是小误差，而是点放错了地方。"
           % (n0(WR["truth_frames"]), line_pct, round(WR["line_px_median"]), WR["wrong_frames"]),
        en="Before we find wrong frames, we must define them. Each video has 70 hand-labeled frames that the model "
           "never trained on, %s in total. For each frame we take the error over its labeled points and divide it by "
           "the eye width. **This histogram shows these errors on a log scale.** Most frames are around 2 percent of "
           "the eye width. Then there is a gap, and a few frames far to the right. We put the line at %d percent, "
           "about %d pixels. %d frames are above it. **Below are three of them: green is the human label, red is the "
           "model.** In each one, a point has jumped to a different structure, for example from the pupil edge to the "
           "fur. So a wrong frame is not a small error. It is a point in the wrong place."
           % (n0(WR["truth_frames"]), line_pct, round(WR["line_px_median"]), WR["wrong_frames"]))
FW = Inches(8.35)
pic(s, "page_fig_error_line.png", L, T, FW, Inches(3.55), align="left")
x, y, pw, ph = pic(s, "wrong_examples.jpg", L, Inches(4.85), Inches(7.6), Inches(1.85), align="left")
caption(s, Z("Three of the %d wrong frames. Green: human label. Red: model. Yellow: the point that jumped." % WR["wrong_frames"],
             "%d 张错帧里的三张。绿：人工标注。红：模型。黄线：跳走的点。" % WR["wrong_frames"]), L, y + ph + Inches(0.03), Inches(7.6))
tl = L + FW + Inches(0.35)
lines(s, [Z("Frame error: RMS error of the labeled points, divided by the eye width.", "帧误差：已标注点误差的均方根，除以眼宽。"),
          Z("Wrong frame: error above %d%% of the eye width (about %d px)." % (line_pct, round(WR["line_px_median"])),
            "错帧：误差大于眼宽的 %d%%（约 %d px）。" % (line_pct, round(WR["line_px_median"]))),
          Z("%d of %s hand-labeled frames are wrong. No frame lies between %.1f%% and %.1f%%."
            % (WR["wrong_frames"], n0(WR["truth_frames"]), WR["last_below_pct"], WR["first_above_pct"]),
            "%s 张人工标注帧里 %d 张是错帧。%.1f%% 到 %.1f%% 之间没有帧。"
            % (n0(WR["truth_frames"]), WR["wrong_frames"], WR["last_below_pct"], WR["first_above_pct"]))],
      tl, T + Inches(0.2), SW - tl - Inches(0.45), Inches(5.0))

# ═════════════════════════════════════════════════════════════════ 8 finding wrong frames
s = new(Z("Finding wrong frames without labels", "不用标注找出错帧"), fig="page_fig_finders_share.png",
        cue="只说一件事：两种信号并列，都找出全部 %d 帧，只标出约 4%% 的帧。图：每个视频两根柱，蓝 fitting，红 PCA。" % WR["wrong_frames"],
        zh="第二点，没有标注，怎么找出错帧？我们并列用两种信号。第一种叫 fitting。"
           "它用一个时间序列模型，根据前面的帧预测每个点的位置。如果一个点离这个预测很远，这一帧就被标出。"
           "第二种是对眼睛形状做 PCA，形状是从这个视频的标注帧学来的。如果 8 个点不符合这个形状，这一帧就被标出。"
           "**每一对柱子是一个视频。蓝色是 fitting 标出的帧占这个视频的比例，红色是 PCA。**"
           "视频 1 最高，它是那只新小鼠。在真值帧上，两种信号都找出了全部 %d 张错帧。"
           "把所有视频合起来，fitting 标出 %.1f%% 的帧，PCA 标出 %.1f%%，两种合起来是 %.1f%%。所以已知的错帧我们都能抓到，而且只需要看大约 4%% 的视频。"
           % (WR["wrong_frames"], FD["fit"]["flagged_pct"], FD["pca"]["flagged_pct"], FD["either"]["flagged_pct"]),
        en="Second, how do we find wrong frames without labels? We use two signals, side by side. The first we call "
           "fitting. A time-series model predicts each point from the frames before. If a point is far from that "
           "prediction, the frame is flagged. The second is a PCA of the eye shape, learned from the labeled frames "
           "of this video. If the eight points do not fit that shape, the frame is flagged. **Each pair of bars is "
           "one video. Blue is the share of its frames that fitting flags, and red is the PCA.** Video 1, the new "
           "mouse, is the highest. On the truth frames, both signals find all %d wrong frames. Over all videos, "
           "fitting flags %.1f percent of the frames, the PCA %.1f, and the two together %.1f percent. So we catch "
           "every known wrong frame, and we look at only about 4 percent of the video."
           % (WR["wrong_frames"], FD["fit"]["flagged_pct"], FD["pca"]["flagged_pct"], FD["either"]["flagged_pct"]))
fig_top(s, "page_fig_finders_share.png", 3.75, [
    Z("Fitting: a point is far from where its own track predicts it (a jump in time).", "fitting：一个点离它自己轨迹预测的位置很远（时间上的跳变）。"),
    Z("PCA: the eight points do not fit the eye shapes of the labeled frames.", "PCA：8 个点不符合标注帧里的眼睛形状。"),
    Z("Both find all %d wrong frames. Together they flag %.1f%% of all frames (fitting + PCA)." % (WR["wrong_frames"], FD["either"]["flagged_pct"]),
      "两种都找出全部 %d 张错帧。合起来的标出率（fitting + PCA）是 %.1f%%。" % (WR["wrong_frames"], FD["either"]["flagged_pct"]))],
    cap=Z("Figure of the project page: share of each video's frames flagged by fitting (blue) and by the PCA (red). All %s million frames: fitting %.1f%%, PCA %.1f%%."
          % (frames_m, FD["fit"]["flagged_pct"], FD["pca"]["flagged_pct"]),
          "项目网页的原图：每个视频里被 fitting（蓝）和 PCA（红）标出的帧的比例。全部 %s 万帧：fitting %.1f%%，PCA %.1f%%。"
          % (frames_wan, FD["fit"]["flagged_pct"], FD["pca"]["flagged_pct"])))

# ═════════════════════════════════════════════════════════════════ 9 repair
s = new(Z("Repair: second heat-map peak, checked by shape", "修复：换到热图的第二个峰，用形状验收"), fig="repair_example.jpg",
        cue="只说一件事：正确位置常常在第二个峰；形状合理才接受；不删帧。",
        zh="第三点，修复。对每个点，模型给的是一张热图，也就是图像上每个位置的分数。平时我们取最高的峰。"
           "**这是一张错帧。第一格里，红圈是模型的点，有一个瞳孔点不在眼睛上。第二格是它的热图：最高的峰在右上角，远离眼睛。"
           "但还有第二个峰，就是蓝圈，它在瞳孔边缘上。**所以我们把这个点移到第二个峰。**最后一格是结果。**"
           "然后验收：眼睛的形状在不在人工标注的范围里？在，就接受这次修复。不在，就什么都不改，这一帧继续标出。"
           "我们不删任何帧。%d 张错帧里修好了 %d 张。在整段视频上人眼核对，%d 次修复里 %d 次是对的。"
           % (RP["wrong_before"], RP["repaired_to_good"], RP["eye_shown"], RP["eye_right"]),
        en="Third, the repair. For every point the model gives a heat map: a score for every place in the image. "
           "Normally we take the highest peak. **This is one wrong frame. In the first panel, the red circles are the "
           "model's points, and one pupil point is missing from the eye. The second panel is its heat map: the "
           "highest peak is in the top right corner, far from the eye. But there is a second peak, the blue circle, "
           "and it sits on the pupil edge.** So we move the point to the second peak. **The last panel is the "
           "result.** Then we check: is the eye shape inside the range of the human labels? If yes, we accept the "
           "repair. If not, we change nothing, and the frame stays flagged. We never delete a frame. Of the %d wrong "
           "frames, %d are repaired. Checked by eye on the whole videos, %d of %d repairs are right."
           % (RP["wrong_before"], RP["repaired_to_good"], RP["eye_right"], RP["eye_shown"]))
x, y, pw, ph = pic(s, "repair_example.jpg", L, T + Inches(0.05), W, Inches(2.45))
for k, lab_ in enumerate([Z("1  Before: the model's eight points", "1  修复前：模型的 8 个点"),
                          Z("2  Heat map of the thrown point:\nhighest peak (red), second peak (blue)", "2  被甩走的点的热图：\n最高峰（红），第二个峰（蓝）"),
                          Z("3  The dashed box enlarged:\nthe second peak is on the pupil edge", "3  虚线框放大：\n第二个峰在瞳孔边缘上"),
                          Z("4  After: the point moved\nto the second peak (blue)", "4  修复后：这个点移到了\n第二个峰（蓝）")]):
    tb = textbox(s, x + int(pw * k / 4), y + ph + Inches(0.02), int(pw / 4), Inches(0.6))
    for j, part in enumerate(lab_.split("\n")):
        p_ = tb.text_frame.paragraphs[0] if j == 0 else tb.text_frame.add_paragraph()
        p_.alignment = PP_ALIGN.CENTER
        run(p_, part, 12, GRAY)
lines(s, [Z("The model gives a heat map for each point. When a point is thrown, the second peak is often at the right place.",
            "模型对每个点给出一张热图。点被甩走时，第二个峰常常在正确的位置。"),
          Z("A repair is accepted only if the eye shape is inside the range of the human labels. Otherwise nothing changes.",
            "只有眼睛形状落在人工标注的范围内才接受修复，否则不改。"),
          Z("%d of %d wrong frames repaired. By eye, %d of %d repairs are right. No frame is deleted."
            % (RP["repaired_to_good"], RP["wrong_before"], RP["eye_right"], RP["eye_shown"]),
            "%d 张错帧修好 %d 张。人眼核对，%d 次修复里 %d 次是对的。不删任何帧。"
            % (RP["wrong_before"], RP["repaired_to_good"], RP["eye_shown"], RP["eye_right"]))],
      L, y + ph + Inches(1.0), W, Inches(2.6), size=18)
caption(s, Z("One wrong frame of video 10: the pupil-left point.", "视频 10 的一张错帧：瞳孔左点。"), L, Inches(6.95), Inches(6))

# ═════════════════════════════════════════════════════════════════ 10 retrain
s = new(Z("Retrain on the video's own frames", "用这个视频自己的帧再训练"), fig="loop_training_set.png",
        cue="只说一件事：两种帧进训练集（没被标出的每 30 帧取 1、修好的），不加人工标注。",
        zh="第四点，把流程接成循环。修复之后，有两种帧上模型的点是可以信的。**蓝色这条路：从来没被标出的帧，每 30 帧取 1 帧。"
           "棕色这条路：被标出、修好、并且通过形状验收的帧。**还被标出的帧，和判为闭眼的帧，不放进去。"
           "这样每个视频大约有 %s 帧。我们把它们和人工标注放在一起，用同样的设置再训练一次。这一步没有人标任何东西。"
           "一圈大约是每个视频 %d 小时的机器时间。" % (n0(model_frames), hours),
        en="Fourth, we close the loop. After the repair we trust the model's points on two kinds of frames. **The blue "
           "path: frames that were never flagged. We take every thirtieth. The brown path: flagged frames that were "
           "repaired and passed the shape check.** Frames that are still flagged, or judged closed, are left out. "
           "This gives about %s frames of the same video. We add them to the human labels and train again with the "
           "same settings. Nobody labels anything here. One turn costs about %d hours of computer time per video."
           % (n0(model_frames), hours))
fig_top(s, "loop_training_set.png", 3.45, [
    Z("Into training: every 30th frame that was never flagged, and the repaired frames that pass the shape check.",
      "进训练集的帧：没被标出的帧每 30 帧取 1，加上通过形状验收的修好的帧。"),
    Z("About %s frames of the video are added, with no new human label." % n0(model_frames),
      "每个视频加入约 %s 帧，不增加人工标注。" % n0(model_frames)),
    Z("One turn: about %d hours of computer time per video." % hours, "一圈：每个视频约 %d 小时机器时间。" % hours)])

# ═════════════════════════════════════════════════════════════════ 11 result on all videos
s = new(Z("Result on all %d videos" % D["videos"], "全部 %d 个视频上的结果" % D["videos"]), fig="page_fig_loop_final_check_turn1.png",
        cue="主结果：%d → %d，%d 个视频变好；真值帧 %d → %d。" % (t1["wrong_before"], t1["wrong_after"], t1["videos_better"], LP["truth"][0], LP["truth"][1]),
        zh="现在是主要结果，全部 %d 个视频。为了检验这个循环，我们人工新标了一批帧，每个视频大约 30 帧，一共 %d 帧。"
           "这些帧主要是从被标出的帧里抽的，所以数字看起来偏高。标的人只看图像，看不到模型的点。"
           "**每一对柱子是一个视频。灰色是起点的模型，也就是平台点的模型，循环之前。粉色是循环一圈之后。**"
           "错帧从 %d 降到 %d。%d 个视频里 %d 个错帧变少了，没有一个变多。"
           "在 %s 张真值帧上，错帧从 %d 降到 %d。所以循环一圈就去掉了大约三分之二的错帧，而且没有多标一帧。"
           % (D["videos"], t1["frames"], t1["wrong_before"], t1["wrong_after"], D["videos"], t1["videos_better"],
              n0(WR["truth_frames"]), LP["truth"][0], LP["truth"][1]),
        en="Now the main result, on all %d videos. To check the loop, we labeled new frames by hand, about 30 per "
           "video, %d in total. We drew them mostly from flagged frames, so the counts look high. The labeler saw "
           "only the image, not the model's points. **Each pair of bars is one video. Grey is the starting model: the "
           "plateau model, before the loop. Pink is after one turn.** The wrong frames fall from %d to %d. %d of the "
           "%d videos have fewer wrong frames, and none has more. On our %s truth frames, the wrong frames go from %d to %d. So one turn of the loop removes about "
           "two thirds of the wrong frames, with no extra labeling."
           % (D["videos"], t1["frames"], t1["wrong_before"], t1["wrong_after"], t1["videos_better"], D["videos"],
              n0(WR["truth_frames"]), LP["truth"][0], LP["truth"][1]))
fig_top(s, "page_fig_loop_final_check_turn1.png", 3.7, [
    Z("%d check frames labeled by hand, drawn mostly from flagged frames: wrong frames %d → %d." % (t1["frames"], t1["wrong_before"], t1["wrong_after"]),
      "%d 张人工标注的检验帧，主要从被标出的帧里抽：错帧 %d → %d。" % (t1["frames"], t1["wrong_before"], t1["wrong_after"])),
    Z("%d of %d videos have fewer wrong frames, none has more." % (t1["videos_better"], D["videos"]),
      "%d 个视频里 %d 个错帧变少，没有变多的。" % (D["videos"], t1["videos_better"])),
    Z("On the %s truth frames: %d wrong before, %d after." % (n0(WR["truth_frames"]), LP["truth"][0], LP["truth"][1]),
      "在 %s 张真值帧上：之前 %d 张错，之后 %d 张。" % (n0(WR["truth_frames"]), LP["truth"][0], LP["truth"][1]))],
    cap=Z("Figure of the project page. Under each video: frames compared. Seed band (%.1f frames): the change a different random seed alone gives." % LP["seed_band"],
          "项目网页的原图。视频编号下面：比较的帧数。seed band（%.1f 帧）：只换随机种子带来的变化。" % LP["seed_band"]))

# ═════════════════════════════════════════════════════════════════ 12 STAR which frames, more turns
s = new(Z("Which frames carry the gain, and more turns", "哪种帧起作用，多跑几圈有没有用"), fig="training_sets.png", star=True,
        cue="（15 分钟版跳过）只放修好的帧就有效（%d → %d）；第二圈没看到效果。" % (TS["start"], TS["repaired_only"]),
        zh="关于循环还有两个问题。第一，哪种帧起作用？在四个视频上我们训练了三个版本。**只把修好的帧放进训练，错帧从 %d 降到 %d。"
           "只放从来没被标出的帧，是 %d。两种都放，是 %d。**所以只放修好的帧就有效，三个版本很接近，我们不给它们排名。"
           "第二，多跑几圈有没有用？在全部 %d 个视频上，第二圈让检验帧里的错帧从 %d 变成 %d，这在换一个随机种子的波动范围之内。"
           "所以第二圈我们没看到效果。第三圈还不能下判断，因为只有 %d 个视频标完了。"
           % (TS["start"], TS["repaired_only"], TS["ordinary_only"], TS["both"], D["videos"], t2["wrong_before"], t2["wrong_after"], LP["turn3_videos_labeled"]),
        en="Two more questions about the loop. First, which frames help? On four videos we trained three versions. "
           "**With only the repaired frames in training, the wrong frames fall from %d to %d. With only the frames "
           "that were never flagged, %d. With both, %d.** So the repaired frames alone are effective, and the three "
           "versions are close. We do not rank them. Second, do more turns help? On all %d videos, the second turn "
           "changes the wrong check frames from %d to %d. That is inside the spread we get from a different random "
           "seed. So for the second turn we see no effect. The third turn is not judged yet, because only %d videos "
           "are labeled."
           % (TS["start"], TS["repaired_only"], TS["ordinary_only"], TS["both"], D["videos"], t2["wrong_before"], t2["wrong_after"], LP["turn3_videos_labeled"]))
fig_left(s, "training_sets.png", 8.3, 4.3, [
    Z("Four videos, %d blind frames. Repaired frames alone in training are effective: %d → %d wrong." % (TS["blind_frames"], TS["start"], TS["repaired_only"]),
      "四个视频，%d 张盲标帧。只放修好的帧进训练就有效：错帧 %d → %d。" % (TS["blind_frames"], TS["start"], TS["repaired_only"])),
    Z("Frames never flagged alone: %d. Both kinds: %d. The three are close; we do not rank them." % (TS["ordinary_only"], TS["both"]),
      "只放没被标出的帧：%d。两种都放：%d。三者接近，不排名。" % (TS["ordinary_only"], TS["both"])),
    Z("Second turn: no effect seen (%d → %d wrong of %d check frames). Third turn: not judged yet."
      % (t2["wrong_before"], t2["wrong_after"], t2["frames"]),
      "第二圈：没看到效果（%d 张检验帧里错帧 %d → %d）。第三圈：还不能判断。" % (t2["frames"], t2["wrong_before"], t2["wrong_after"]))],
    cap=Z("Videos 1, 6, 8 and 15, 34 blind frames each, after one turn.", "视频 1、6、8、15，各 34 张盲标帧，一圈之后。"), top=0.1)

# ═════════════════════════════════════════════════════════════════ 13 how many frames are still wrong
s = new(Z("How many frames are still wrong", "还有多少帧是错的"), fig="wrong_share_layers.png",
        cue="只说一件事：按层抽样估整段；视频 %d：%.1f%% → %.1f%%；上限还有约 6%%。" % (LY["video"], LY["plateau_pct"], LY["loop_pct"]),
        zh="那么整段视频里还有多少帧是错的？这是我们对视频 %d 的估计。每一帧按它在各圈里被标出的次数，分到五层之一。"
           "**左图是每一层有多大：%d%% 的帧从来没被 fitting 或 PCA 标出，而且很稳定。**"
           "**右图：从每一层取一些帧，人工标注。灰色是平台点的模型，粉色是循环之后。**在稳定的那一层，%d 帧里 %d 帧错。"
           "在每次都被标出的那一层，循环之前 %d 帧里 %d 帧错，之后是 %d 帧。按每一层的大小加权，"
           "循环之前整段视频有 %.1f%% 的帧是错的，之后是 %.1f%%。要提醒一点：稳定的那一层只查了 %d 帧，所以上限仍然有大约 %d%%。"
           % (LY["video"], round(ly["E"]["share_pct"]), ly["E"]["checked"], ly["E"]["wrong_loop"], ly["S4"]["checked"], ly["S4"]["wrong_plateau"],
              ly["S4"]["wrong_loop"], LY["plateau_pct"], LY["loop_pct"], ly["E"]["checked"], round(LY["loop_hi"])),
        en="So how many frames of a whole video are still wrong? Here is our estimate for video %d. "
           "Every frame goes into one of five layers, by how often it was flagged across the turns. **On the left is "
           "the size of each layer: %d percent of the video is never flagged by fitting or PCA, and stable.** **On the right, we take "
           "frames from each layer and label them by hand. Grey is the plateau model, pink is after the "
           "loop.** In the stable layer, %d of %d frames are wrong. In the layer that is flagged every time, %d of %d "
           "are wrong before the loop, and %d after. Weighted by the size of the layers, that is %.1f percent of the "
           "whole video before the loop, and %.1f percent after. One caution: we checked only %d stable frames, so "
           "the upper limit is still about %d percent."
           % (LY["video"], round(ly["E"]["share_pct"]), ly["E"]["wrong_loop"], ly["E"]["checked"], ly["S4"]["wrong_plateau"], ly["S4"]["checked"],
              ly["S4"]["wrong_loop"], LY["plateau_pct"], LY["loop_pct"], ly["E"]["checked"], round(LY["loop_hi"])))
fig_top(s, "wrong_share_layers.png", 3.85, [
    Z("Every frame goes into one of five layers; a sample of each layer is labeled by hand (%d frames here)." % LY["checked_total"],
      "每一帧分到五层之一；每层取一些帧人工标注（这里共 %d 帧）。" % LY["checked_total"]),
    Z("Video %d, wrong frames in the whole video: %.1f%% at the plateau, %.1f%% after the loop." % (LY["video"], LY["plateau_pct"], LY["loop_pct"]),
      "视频 %d，整段视频的错帧：平台点 %.1f%%，循环之后 %.1f%%。" % (LY["video"], LY["plateau_pct"], LY["loop_pct"])),
    Z("Only %d frames of the stable layer are checked, so the 95%% upper limit is still %.1f%%." % (ly["E"]["checked"], LY["loop_hi"]),
      "稳定层只查了 %d 帧，所以 95%% 上限仍是 %.1f%%。" % (ly["E"]["checked"], LY["loop_hi"]))],
    cap=Z("Video %d. Flagged = flagged by fitting or PCA, before the loop or after turn 1, 2 or 3." % LY["video"],
          "视频 %d。被标出 = 被 fitting 或 PCA 标出，循环前或第 1、2、3 圈之后。" % LY["video"]))

# ═════════════════════════════════════════════════════════════════ 14 do we need active learning
s = new(Z("Do we need active learning?", "需要主动学习吗？"), fig="page_fig_noal_vs_al_by_layers.png",
        cue="只说一件事：20 帧直接进循环，整段错帧 %.1f%% 到 %.1f%%，不比平台点差；只有 4 个视频，不下判断。图：每个视频左边一组是直接循环，右边一组是平台点加循环。" % (WV["direct_min"], WV["direct_max"]),
        zh="有了这个估计，就可以问一个新问题：真的需要一直标到平台点吗？这里我们标到 20 帧就停，直接开始循环，目前做了四个视频。"
           "**每个视频左边一组是直接循环这条路。深灰是 20 帧的模型，粉、紫、棕是循环的第 1、2、3 圈。"
           "右边一组从黑色的平台点模型开始，它用了 %d 到 %d 帧标注。斜线的柱子是它之后的循环。**"
           "棕色实心的柱子，也就是 20 帧加三圈循环，在 %.1f%% 到 %.1f%% 之间，四个视频上都不比黑色高。细线是 95%% 区间，它们大部分是重叠的。"
           "有一点稍差：中位误差高了眼宽的 %s 到 %s 个百分点。所以我们现在不下判断。但 20 帧加上循环可能就够了。"
           % (min(lab4), max(lab4), WV["direct_min"], WV["direct_max"], gap_lo, gap_hi),
        en="This estimate lets us ask a new question: do we need to label up to the plateau at all? Here we stop at 20 "
           "labels and start the loop directly, on four videos so far. **In each video, the left group is this direct "
           "route. Dark grey is the model with 20 labels. Pink, purple and brown are turns one, two and three of the "
           "loop. The right group starts from the plateau model in black, with %d to %d labels. The hatched bars are "
           "the loop after it.** The solid brown bars, 20 labels and three turns, are between %.1f and "
           "%.1f percent, and on all four videos they are not higher than the black bars. The thin lines are the 95 "
           "percent intervals, and they overlap widely. One thing is slightly worse: the median error is %s to %s "
           "points of the eye width higher. So we do not judge this yet. But 20 labels and the loop may be enough."
           % (min(lab4), max(lab4), WV["direct_min"], WV["direct_max"], gap_lo, gap_hi))
fig_top(s, "page_fig_noal_vs_al_by_layers.png", 4.25, [
    Z("In each video: left group = 20 labels, then the loop directly; right group = plateau model, then the loop.",
      "每个视频：左边一组 = 标 20 帧后直接循环；右边一组 = 平台点模型，然后循环。"),
    Z("Wrong frames in the whole video: %.1f to %.1f%% (20 labels + loop), %.1f to %.1f%% (plateau), %.1f to %.1f%% (plateau + loop)."
      % (WV["direct_min"], WV["direct_max"], WV["plateau_min"], WV["plateau_max"], WV["plateau_loop_min"], WV["plateau_loop_max"]),
      "整段视频的错帧：%.1f 到 %.1f%%（20 帧 + 循环），%.1f 到 %.1f%%（平台点），%.1f 到 %.1f%%（平台点 + 循环）。"
      % (WV["direct_min"], WV["direct_max"], WV["plateau_min"], WV["plateau_max"], WV["plateau_loop_min"], WV["plateau_loop_max"])),
    Z("Median error %s to %s points of the eye width above the plateau. Intervals overlap: not judged yet." % (gap_lo, gap_hi),
      "中位误差比平台点高眼宽的 %s 到 %s 个百分点。区间重叠：还不下判断。" % (gap_lo, gap_hi))], size=16)

# ═════════════════════════════════════════════════════════════════ 15 what you get
s = new(Z("What you get: pupil area, eye opening, position", "最后拿到什么：瞳孔面积、睁眼程度、位置"), fig="page_eyets_video16.jpg",
        cue="只说一件事：逐帧的原始曲线，不平滑、不删帧；面积误差 %.1f%%。图：视频 16 整段，四行。" % AR["four_pct"],
        zh="最后，你们能拿到什么？这是视频 %d 整段的曲线，就是开头那段视频所在的视频，一共 %d 分钟。每个点是一帧，没有平滑，也没有删帧。"
           "**第一行是瞳孔面积**，由四个瞳孔点的椭圆算出，在测试帧上中位误差是 %.1f%%。**第二行是眼睛睁开的高度**，就是两个眼睑点之间的距离。"
           "往下的尖刺是眨眼。低于每只小鼠各自的阈值，就算眼睛没有睁开。这个判断和标注者一致的比例，Pluto 是 %d%%，Terra 是 %d%%。"
           "**最后两行是置信度和瞳孔的位置。**仍然被标出的帧会带一个标记，怎么处理由你们决定。"
           % (TC["video"], minutes, AR["four_pct"], BK["Pluto"]["accuracy_pct"], BK["Terra"]["accuracy_pct"]),
        en="Finally, what do you get? These are the traces of video %d, the video of the clip, all %d minutes. Every "
           "point is one frame, with no smoothing and no frame removed. **The first row is the pupil area**, from the "
           "ellipse through the four pupil points. Its median error on our test frames is %.1f percent. **The second "
           "row is the eye opening**, the distance between the two eyelid points. The sharp dips are blinks. Below "
           "one threshold per mouse, the eye counts as not open. This agrees with the labeler on %d percent of the "
           "judged frames for Pluto, and %d for Terra. **The last two rows are the confidence and the pupil "
           "position.** Frames that are still flagged keep a flag, so you decide how to treat them."
           % (TC["video"], minutes, AR["four_pct"], BK["Pluto"]["accuracy_pct"], BK["Terra"]["accuracy_pct"]))
x, y, pw, ph = pic(s, "page_eyets_video16.jpg", L + Inches(2.3), T, W - Inches(2.3), Inches(4.3), align="left")
for yf, lab_ in ((0.14, Z("pupil area", "瞳孔面积")), (0.37, Z("eye opening", "睁眼高度")),
                 (0.61, Z("lowest confidence", "最低置信度")), (0.845, Z("pupil position", "瞳孔位置"))):
    tb = textbox(s, L, y + int(ph * yf) - Inches(0.19), Inches(2.25), Inches(0.35))
    tb.text_frame.word_wrap = False
    tb.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    run(tb.text_frame.paragraphs[0], lab_, 14, NAVY, bold=True)
caption(s, Z("Figure of the project page: video %d, every frame of the %d minutes. x: time (s)." % (TC["video"], minutes),
             "项目网页的原图：视频 %d，%d 分钟里的每一帧。横轴：时间（秒）。" % (TC["video"], minutes)), L + Inches(2.3), y + ph + Inches(0.02), Inches(9))
lines(s, [
    Z("Pupil area from the four pupil points: median error %.1f%% on %d test frames." % (AR["four_pct"], AR["frames"]),
      "瞳孔面积由四个瞳孔点算出：%d 张测试帧上中位误差 %.1f%%。" % (AR["frames"], AR["four_pct"])),
    Z("Eye opening, one threshold per mouse: agrees with the labeler on %d%% (Pluto) and %d%% (Terra) of judged frames."
      % (BK["Pluto"]["accuracy_pct"], BK["Terra"]["accuracy_pct"]),
      "睁眼高度，每只小鼠一个阈值：与标注者一致的比例 Pluto %d%%、Terra %d%%。" % (BK["Pluto"]["accuracy_pct"], BK["Terra"]["accuracy_pct"])),
    Z("Raw traces: every frame, no smoothing, no frame removed. Frames still flagged keep a flag.",
      "原始曲线：每一帧，不平滑，不删帧。仍被标出的帧带标记。")], L, y + ph + Inches(0.42), W, Inches(1.6), size=16)

# ═════════════════════════════════════════════════════════════════ 16 STAR related work
s = new(Z("Related work", "相近的工作"), star=True, cue="（15 分钟版跳过）每个零件都有人做过；没找到一样的组合；是新组合，不是新想法。",
        zh="这和以前的工作是什么关系？流程里的每一部分都有人做过。DeepLabCut 本身就有挑可疑帧的规则。"
           "DeepFly3D 也取热图的多个峰，并用修正过的帧再训练，但它需要七台相机和一个三维骨架来选峰，而且仍然有大约六千帧是人手改的。"
           "Lightning Pose 那个组最近的工作用可信的帧再训练，但用了多台相机和时间平滑。瞳孔追踪的工具通常把坏帧删掉、插值或者平滑。"
           "我们的情况有三点不同：只有一台相机，不做时间平滑，修复这一步没有人参与。而且每一圈都用新的人工标注来量。"
           "我们没有找到完全一样的工作。但要说清楚：这是一个新的组合，不是一个新的想法。",
        en="How does this relate to earlier work? Every part of the pipeline exists somewhere. DeepLabCut already has "
           "rules to pick suspicious frames. DeepFly3D takes several heat-map peaks and retrains on corrected frames. "
           "But it needs seven cameras and a 3D skeleton to choose the peak, and people still corrected about six "
           "thousand frames by hand. Recent work from the Lightning Pose group retrains on confident frames, but it "
           "uses several cameras and smoothing over time. Pupil tools usually delete, interpolate or smooth bad "
           "frames. Our case is different in three ways: one camera, no smoothing over time, and no person in the "
           "repair step. And we measure every turn with new hand labels. We did not find identical work. But I want "
           "to be clear: this is a new combination, not a new idea.")
rows = [[Z("Work", "工作"), Z("What it does", "做了什么"), Z("Difference from ours", "和我们的不同")],
        ["DeepLabCut", Z("Rules to pick suspicious frames (jump, low confidence, fitting); a person relabels them.", "挑可疑帧的规则（跳变、低置信度、fitting），由人重新标注。"),
         Z("We test the rules frame by frame against hand labels, then repair without a person.", "我们逐帧对照人工标注检验这些规则，然后不用人去修。")],
        ["DeepFly3D (2019)", Z("Several heat-map peaks; a 3D skeleton picks one; corrected frames retrain the network.", "取热图多个峰，用三维骨架挑一个，修正后的帧再训练。"),
         Z("Needs 7 cameras; about 6,000 frames corrected by hand; gain from retraining not reported.", "需要 7 台相机；约 6,000 帧人手修改；没有报告再训练的效果。")],
        [Z("Lightning Pose group (2025)", "Lightning Pose 组（2025）"), Z("Ensemble of models with smoothing picks confident frames; retrain once.", "多个模型集成加平滑，挑可信的帧再训练一次。"),
         Z("Several cameras; smoothing over time; uncertain frames are left out.", "多台相机；用时间平滑；不确定的帧不用。")],
        [Z("Pupil tools (MEYE, Facemap, ...)", "瞳孔工具（MEYE、Facemap 等）"), Z("Bad frames are deleted, interpolated or smoothed.", "坏帧删掉、插值或平滑。"),
         Z("No repair followed by retraining.", "没有修好再训练。")],
        [Z("This work", "本工作"), Z("One camera, one model: second heat-map peak, shape check, retrain; each turn measured on new hand labels.",
                                  "单相机、单模型：换到热图第二峰，形状验收，再训练；每一圈用新的人工标注来量。"),
         Z("We did not find identical work. A new combination, not a new idea.", "没有找到完全一样的工作。是新的组合，不是新的想法。")]]
table(s, rows, L, T + Inches(0.15), W, Inches(4.2), col_w=[Inches(2.6), Inches(5.1), Inches(4.6)], size=14)
caption(s, Z("About 100 papers surveyed, about 70 read in full.", "调研约 100 篇论文，其中约 70 篇读了全文。"), L, Inches(6.55), W)

# ═════════════════════════════════════════════════════════════════ 17 summary
s = new(Z("Summary, and what is still open", "总结，以及还没解决的问题"),
        cue="四句总结 + 三个没解决 + 下一步。最后说 Thank you。",
        zh="总结一下。一个新视频需要 20 到 40 帧标注。fitting 和 PCA 这两种信号能找出全部已知的错帧，只标出大约 4%% 的视频。"
           "修复用的是模型自己的热图；再训练一圈，检验帧里的错帧从 %d 降到 %d，没有多标一帧。在我们查过的四个视频上，循环之后整段视频里还有 %.1f%% 到 %.1f%% 的帧是错的。"
           "还有三件事没解决。闭眼的帧没有修。第二圈循环目前没有帮助。不做主动学习的测试只有四个视频。"
           "下一步，我们会在修复里试更多的候选位置，并把对照扩到更多视频。谢谢大家，欢迎提问。"
           % (t1["wrong_before"], t1["wrong_after"], after_lo, after_hi),
        en="To sum up. A new video needs 20 to 40 labels. Two signals, fitting and the PCA, find all the known wrong "
           "frames and flag about 4 percent of a video. The repair uses the model's own heat map, and one turn of "
           "retraining cuts the wrong check frames from %d to %d, with no new labels. On the four videos we checked, "
           "%.1f to %.1f percent of the frames are still wrong after the loop. Three things are still open. "
           "Closed-eye frames are not repaired. A second turn does not help yet. And the test without active "
           "learning has only four videos. Next, we will try more candidate positions in the repair, and run the "
           "control on more videos. Thank you. I'm happy to take questions."
           % (t1["wrong_before"], t1["wrong_after"], after_lo, after_hi))
CW = Inches(6.0)
tb = textbox(s, L, T + Inches(0.1), CW, Inches(0.4)); run(tb.text_frame.paragraphs[0], Z("Summary", "总结"), 18, NAVY, bold=True)
lines(s, [Z("Labels: 20 to 40 per new video (%d of %d videos)." % (LB["videos_le_40"], D["videos"]), "标注：每个新视频 20 到 40 帧（%d 个视频里 %d 个）。" % (D["videos"], LB["videos_le_40"])),
          Z("Finding: fitting and PCA find all %d known wrong frames and flag %.1f%% of all frames (fitting + PCA)." % (WR["wrong_frames"], FD["either"]["flagged_pct"]),
            "找帧：fitting 和 PCA 找出全部 %d 张已知错帧，标出率（fitting + PCA）%.1f%%。" % (WR["wrong_frames"], FD["either"]["flagged_pct"])),
          Z("Repair and one turn of retraining: wrong check frames %d → %d, with no new labels." % (t1["wrong_before"], t1["wrong_after"]),
            "修复加一圈再训练：检验帧里的错帧 %d → %d，不增加标注。" % (t1["wrong_before"], t1["wrong_after"])),
          Z("Whole video: %.1f to %.1f%% of frames still wrong after the loop (4 videos checked)." % (after_lo, after_hi),
            "整段视频：循环之后还有 %.1f 到 %.1f%% 的帧是错的（查了 4 个视频）。" % (after_lo, after_hi))],
      L, T + Inches(0.65), CW, Inches(4.6))
R0 = L + CW + Inches(0.5)
tb = textbox(s, R0, T + Inches(0.1), SW - R0 - Inches(0.5), Inches(0.4)); run(tb.text_frame.paragraphs[0], Z("Still open, and next", "还没解决的，和下一步"), 18, NAVY, bold=True)
lines(s, [Z("Closed-eye frames are not repaired.", "闭眼的帧没有修。"),
          Z("A second turn of the loop: no effect seen.", "循环第二圈：没看到效果。"),
          Z("Without active learning: only 4 videos, not judged yet.", "不做主动学习：只有 4 个视频，还不下判断。"),
          Z("Next: more candidate positions in the repair (wrong after repair %d → %d on %s labeled frames, image only), and the control on more videos."
            % (CP["wrong_second_peak"], CP["wrong_image_based"], n0(CP["frames"])),
            "下一步：修复时试更多候选位置（%s 张已标注帧上，修复后的错帧 %d → %d，只用图像），对照扩到更多视频。"
            % (n0(CP["frames"]), CP["wrong_second_peak"], CP["wrong_image_based"]))],
      R0, T + Inches(0.65), SW - R0 - Inches(0.5), Inches(4.6))
N_MAIN = n_slide


# ═════════════════════════════════════════════════════════════════ backup
def backup(ttl_en, ttl_zh, fig, items, h=4.6, note_en="", note_zh="", cap=None, left=None):
    s_ = new(Z("Backup: " + ttl_en, "备用：" + ttl_zh), fig=fig, backup=True, en=note_en, zh=note_zh)
    if fig and left:
        fig_left(s_, fig, left[0], left[1], items, cap=cap, size=16)
    elif fig:
        fig_top(s_, fig, h, items, cap=cap, size=16)
    return s_


s = backup("model and settings", "模型和设置", None, [], note_en="Settings of every model in the talk.", note_zh="所有模型的设置。")
rows = [[Z("Item", "项目"), Z("Value", "取值")],
        [Z("Network", "网络"), Z("DeepLabCut 3 (PyTorch), ResNet-50, 8 points", "DeepLabCut 3（PyTorch），ResNet-50，8 个点")],
        [Z("Training", "训练"), Z("batch 2, 120 epochs, final snapshot; every step trained anew from ImageNet weights", "batch 2，120 个 epoch，取最后一个快照；每一步都从 ImageNet 权重重新训练")],
        [Z("Video", "视频"), Z("928 x 736 px, %d frames per second, about %d minutes (%s frames)" % (D["fps"], minutes, n0(D["frames_per_long_video"])),
                             "928 x 736 px，每秒 %d 帧，约 %d 分钟（%s 帧）" % (D["fps"], minutes, n0(D["frames_per_long_video"])))],
        [Z("Test frames", "测试帧"), Z("50 frames from the last 10% of each video, labeled by hand and frozen", "每个视频最后 10% 里的 50 帧，人工标注后冻结")],
        [Z("Validation frames", "验证帧"), Z("20 frames from the 10% before the test part", "测试段之前 10% 里的 20 帧")],
        [Z("Truth frames", "真值帧"), Z("test + validation = 70 per video, %s in all, never trained on" % n0(WR["truth_frames"]), "测试 + 验证 = 每个视频 70 帧，共 %s 帧，从不用于训练" % n0(WR["truth_frames"]))],
        [Z("Eye width", "眼宽"), Z("median corner-to-corner distance of the video, %d to %d px" % (round(D["eye_width_px_min"]), round(D["eye_width_px_max"])),
                                 "视频里两个眼角距离的中位数，%d 到 %d px" % (round(D["eye_width_px_min"]), round(D["eye_width_px_max"])))],
        [Z("One turn of the loop", "循环一圈"), Z("training about %d min, predicting the video about %d min (medians)" % (cost["train_min_median"], cost["predict_min_median"]),
                                             "训练约 %d 分钟，预测整段视频约 %d 分钟（中位数）" % (cost["train_min_median"], cost["predict_min_median"]))]]
table(s, rows, L, T + Inches(0.15), W, Inches(4.6), col_w=[Inches(2.8), Inches(9.5)], size=14)

backup("backbone", "网络的选择", "backup_fig_model_selection.jpg",
       [Z("Five backbones on the first video: ResNet-50 has the lowest test error and a short training time.", "第一个视频上比较五种网络：ResNet-50 测试误差最低，训练时间短。")],
       h=4.9, note_en="Why ResNet-50: lowest test error of the five on the first video, and fast.", note_zh="为什么用 ResNet-50：第一个视频上五种里测试误差最低，而且快。")
backup("the eight points on each mouse", "每只小鼠上的 8 个点", "keypoints.jpg",
       [Z("Red: pupil top, bottom, left, right (PT, PB, PL, PR), the ends of the two axes of the pupil ellipse.", "红：瞳孔上、下、左、右（PT、PB、PL、PR），瞳孔椭圆两条轴的端点。"),
        Z("Blue: eyelid top and bottom (ET, EB), the midpoints of the lid margins; nasal and temporal corner (NC, TC).", "蓝：上、下眼睑（ET、EB），眼睑边缘的中点；鼻侧和颞侧眼角（NC、TC）。"),
        Z("Where the eyelid hides the pupil top, the labeler estimates it from the ellipse. A point that cannot be judged is left blank.",
          "上缘被眼睑挡住时，标注者按椭圆估计它的位置。无法判断的点留空。")],
       h=3.3, note_en="The eight points on one frame of each mouse.", note_zh="每只小鼠一帧上的 8 个点。")
backup("labels per video and error at the plateau", "每个视频的标注数和平台点的误差", "labels_to_plateau.png",
       [Z("Left: labels of each video at its plateau; %d of %d videos need 40 or fewer. Colour = mouse." % (LB["videos_le_40"], D["videos"]),
          "左：每个视频到平台点时的标注数；%d 个视频里 %d 个不超过 40 帧。颜色 = 小鼠。" % (D["videos"], LB["videos_le_40"])),
        Z("Right: error on the video's test frames before it has its own labels (open circle) and at the plateau (filled dot).",
          "右：这个视频测试帧上的误差，还没有自己的标注时（空心圈）和平台点（实心点）。")],
       h=4.2, note_en="The same numbers as the main slide, one bar per video.", note_zh="和正片同样的数字，每个视频一根柱。")
backup("a first batch of 5 or 10 labels", "第一批只标 5 或 10 帧", "backup_all_view_fewer.jpg",
       [Z("5 or 10 labels cannot replace 20: the result depends on which frames are taken (wide bands).", "5 或 10 帧不能代替 20 帧：结果取决于取到哪些帧（带子很宽）。")],
       h=4.7, note_en="Fewer labels in the first batch.", note_zh="第一批少标一些。")
backup("error and confidence of each point", "每个点的误差和置信度", "backup_fig_kp_conf_error.jpg",
       [Z("Pupil top is the least accurate point: the eyelid often hides it.", "瞳孔上点最不准：它常被眼睑挡住。"),
        Z("For every point, lower confidence goes with larger error.", "每个点都是置信度越低误差越大。")],
       h=4.2, note_en="Per-point error.", note_zh="每个点的误差。")
backup("all %d wrong truth frames" % WR["wrong_frames"], "全部 %d 张错的真值帧" % WR["wrong_frames"], "wrong_frames_sheet.jpg",
       [Z("Green: human label. Red: model. Yellow line: a point more than %d%% of the eye width away." % line_pct, "绿：人工标注。红：模型。黄线：偏离超过眼宽 %d%% 的点。" % line_pct),
        Z("In every frame a point has jumped to another structure.", "每一帧里都有一个点跳到了别的结构上。"),
        Z("They are in %d of the %d videos." % (WR["videos_with_wrong"], D["videos"]), "它们分布在 %d 个视频里的 %d 个。" % (D["videos"], WR["videos_with_wrong"]))],
       left=(7.4, 5.7), note_en="Every wrong truth frame.", note_zh="所有错的真值帧。")
backup("the two signals on the truth frames", "两种信号在真值帧上", "finders.png",
       [Z("Left: wrong truth frames found, all %d by each signal. Middle: right truth frames flagged by mistake, %d (fitting) and %d (PCA) of %s."
          % (WR["wrong_frames"], FD["fit"]["good_flagged"], FD["pca"]["good_flagged"], n0(FD["good_total"])),
          "左：找出的错真值帧，两种信号都是全部 %d 张。中：误标的对真值帧，%s 张里 %d 张（fitting）和 %d 张（PCA）。"
          % (WR["wrong_frames"], n0(FD["good_total"]), FD["fit"]["good_flagged"], FD["pca"]["good_flagged"])),
        Z("Right: share of all %s million frames flagged: %.1f%% (fitting), %.1f%% (PCA), %.1f%% (fitting + PCA)."
          % (frames_m, FD["fit"]["flagged_pct"], FD["pca"]["flagged_pct"], FD["either"]["flagged_pct"]),
          "右：全部 %s 万帧的标出率：%.1f%%（fitting），%.1f%%（PCA），%.1f%%（fitting + PCA）。"
          % (frames_wan, FD["fit"]["flagged_pct"], FD["pca"]["flagged_pct"], FD["either"]["flagged_pct"]))],
       h=4.0, note_en="Both signals on the truth frames and on all frames.", note_zh="两种信号在真值帧和全部帧上。")
backup("other signals for finding wrong frames", "其他找错帧的信号", "backup_fig_finders_all_signals.png",
       [Z("Share of right frames each signal flags when its threshold just finds all %d wrong frames; further left is better." % WR["wrong_frames"],
          "每种信号在刚好找出全部 %d 张错帧时误标的对帧比例；越靠左越好。" % WR["wrong_frames"]),
        Z("The PCA and fitting are among the signals that flag the fewest right frames; low confidence and jump flag many more.", "PCA 和 fitting 属于误标最少的几种；低置信度和跳变误标多得多。")],
       h=4.2, note_en="Why fitting and PCA.", note_zh="为什么选 fitting 和 PCA。")
backup("acceptance checks compared", "几种验收方法的比较", "backup_fig_acceptance_by_finder.png",
       [Z("Seven ways to accept a repair, on the frames each finder flags (pupil points only). We use the first: the range of the human labels.",
          "七种验收方法，分别用在两种信号标出的帧上（只看瞳孔点）。我们用第一种：人工标注的范围。")],
       h=4.6, note_en="How the shape check was chosen.", note_zh="形状验收是怎么选的。")
backup("repairs checked by eye", "人眼核对修复结果", "backup_fig_spotcheck_review.png",
       [Z("Repaired frames: %d of %d right, %d closer but not right, %d not better." % (RP["eye_right"], RP["eye_shown"], RP["eye_closer"], RP["eye_not_better"]),
          "修好的帧：%d 帧里 %d 帧对，%d 帧更近但还不对，%d 帧没有更好。" % (RP["eye_shown"], RP["eye_right"], RP["eye_closer"], RP["eye_not_better"])),
        Z("Frames that stay flagged: %d of %d are really wrong." % (RP["still_flagged_really_wrong"], RP["still_flagged_shown"]),
          "仍被标出的帧：%d 帧里 %d 帧确实是错的。" % (RP["still_flagged_shown"], RP["still_flagged_really_wrong"]))],
       h=4.0, note_en="Check by eye on the whole videos.", note_zh="整段视频上的人眼核对。")
backup("more repair examples", "更多修复的例子", "repair_examples_more.jpg",
       [Z("Top: repaired wrong frames (red = model, blue = accepted second peak, green = human label).", "上：修好的错帧（红 = 模型，蓝 = 接受的第二峰，绿 = 人工标注）。"),
        Z("Bottom: wrong frames that stay flagged.", "下：仍被标出的错帧。")],
       h=4.2, note_en="Examples.", note_zh="例子。")

s = backup("three turns of the loop, all %d videos" % D["videos"], "循环三圈，全部 %d 个视频" % D["videos"], None, [],
           note_en="Turn 1 reduces wrong frames; turn 2: no effect seen; turn 3: not judged yet.", note_zh="第一圈减少错帧；第二圈没看到效果；第三圈还不能判断。")
arrow = " → "
rows = [["", Z("Start", "起点"), Z("Turn 1", "第 1 圈"), Z("Turn 2", "第 2 圈"), Z("Turn 3", "第 3 圈")],
        [Z("Wrong of the %s truth frames" % n0(WR["truth_frames"]), "%s 张真值帧里的错帧" % n0(WR["truth_frames"]))] + [str(v) for v in LP["truth"]],
        [Z("Flagged share (fitting + PCA), mean of the videos, %", "标出率（fitting + PCA），各视频平均，%")] + ["%.1f" % v for v in LP["flagged_mean_pct"]],
        [Z("Median error on the truth frames, % of eye width", "真值帧上的中位误差，眼宽的 %")] + ["%.2f" % v for v in LP["truth_median_error_pct"]],
        [Z("Wrong check frames, before and after the turn", "检验帧里的错帧，这一圈前后"), "",
         "%d%s%d (%d)" % (t1["wrong_before"], arrow, t1["wrong_after"], t1["frames"]),
         "%d%s%d (%d)" % (t2["wrong_before"], arrow, t2["wrong_after"], t2["frames"]),
         "%d%s%d (%d)" % (t3["wrong_before"], arrow, t3["wrong_after"], t3["frames"])],
        [Z("Videos better / worse / same", "视频 变好 / 变差 / 不变"), "",
         "%d / %d / %d" % (t1["videos_better"], t1["videos_worse"], t1["videos_same"]),
         "%d / %d / %d" % (t2["videos_better"], t2["videos_worse"], t2["videos_same"]),
         "%d / %d / %d" % (t3["videos_better"], t3["videos_worse"], t3["videos_same"])],
        [Z("Verdict", "判断"), "", Z("reduces wrong frames", "减少错帧"), Z("no effect seen", "没看到效果"), Z("not judged yet (%d videos labeled)" % LP["turn3_videos_labeled"], "还不能判断（标了 %d 个视频）" % LP["turn3_videos_labeled"])]]
table(s, rows, L, T + Inches(0.15), W, Inches(3.6), col_w=[Inches(5.3), Inches(1.3), Inches(1.9), Inches(1.9), Inches(1.9)], size=14)
caption(s, Z("Check frames in brackets = frames labeled to judge that turn. Every turn trains on the human labels plus that turn's frames only.",
             "括号里是为判断这一圈而标的检验帧数。每一圈只用人工标注加这一圈自己的帧训练。"), L, Inches(5.3), W)

s = backup("which frames go into training, two turns", "哪种帧进训练集，两圈", None, [],
           note_en="Repaired frames alone are effective; the three versions are close.", note_zh="只放修好的帧就有效；三个版本接近。")
rows = [[Z("Frames added to the human labels", "加到人工标注里的帧"), Z("Start", "起点"), Z("Turn 1", "第 1 圈"), Z("Turn 2", "第 2 圈")],
        [Z("Repaired frames only", "只放修好的帧"), TS["start"], TS["repaired_only"], TS["repaired_only_turn2"]],
        [Z("Frames never flagged only (every 30th)", "只放没被标出的帧（每 30 帧取 1）"), TS["start"], TS["ordinary_only"], TS["ordinary_only_turn2"]],
        [Z("Both kinds", "两种都放"), TS["start"], TS["both"], TS["both_turn2"]]]
table(s, rows, L, T + Inches(0.15), W, Inches(2.2), col_w=[Inches(6.6), Inches(1.9), Inches(1.9), Inches(1.9)], size=15)
caption(s, Z("Wrong frames among the %d blind frames of videos 1, 6, 8 and 15 (34 each)." % TS["blind_frames"],
             "视频 1、6、8、15 的 %d 张盲标帧（各 34 张）里的错帧数。" % TS["blind_frames"]), L, Inches(3.85), W)

backup("20 labels and the loop against the plateau, four models", "20 帧加循环和平台点比较，四个模型", "whole_video.png",
       [Z("The main slide with four of its nine models: 20 labels, 20 labels + loop (3 turns), plateau, plateau + loop.",
          "正片那张图九个模型里的四个：20 帧、20 帧 + 循环（3 圈）、平台点、平台点 + 循环。"),
        Z("Videos %s; %d to %d hand-labeled frames per video; lines: 95%% intervals." % (", ".join(VID), min(WV["labeled_frames_per_video"]), max(WV["labeled_frames_per_video"])),
          "视频 %s；每个视频 %d 到 %d 张人工标注帧；细线：95%% 区间。" % ("、".join(VID), min(WV["labeled_frames_per_video"]), max(WV["labeled_frames_per_video"])))],
       h=4.2, note_en="The four models that the comparison is about.", note_zh="比较所涉及的四个模型。")
backup("moving the %d%% line" % line_pct, "移动 %d%% 这条线" % line_pct, "backup_fig_remaining_wrong_line_curve.png",
       [Z("Share of frames above the line when the line is moved from 5% to 30% of the eye width.", "把线从眼宽的 5% 移到 30% 时，线以上的帧的比例。"),
        Z("Right panel: among the truth frames that are not flagged, almost none is above the line wherever it is put between 13% and 30%.", "右图：没被标出的真值帧里，线放在 13% 到 30% 之间的任何位置，线以上都几乎没有帧。")],
       h=4.3, note_en="Sensitivity to the line.", note_zh="对这条线位置的敏感性。")

s = backup("next step, more candidate positions", "下一步：更多候选位置", None, [],
           note_en="Only the repair step changes; no training and no new labels. Not yet run on whole videos.", note_zh="只改了修复这一步；没有训练，没有新标注。还没有在整段视频上跑。")
rows = [[Z("Candidates tried for a thrown point", "对被甩走的点试的候选"), Z("Wrong frames after repair", "修复后的错帧")],
        [Z("None (plateau model as it is)", "不修（平台点模型本身）"), CP["wrong_plateau"]],
        [Z("Second heat-map peak (the repair used in this talk)", "热图第二峰（本次汇报用的修复）"), CP["wrong_second_peak"]],
        [Z("+ third peak, + median over slightly changed copies of the image (image only)", "+ 第三峰，+ 图像稍作变化后预测的中位数（只用图像）"), CP["wrong_image_based"]],
        [Z("+ position inferred from the other points by the eye shape, as a fallback", "+ 用眼睛形状从其他点推出的位置，作为最后的备选"), CP["wrong_all"]]]
table(s, rows, L, T + Inches(0.15), W, Inches(2.6), col_w=[Inches(9.3), Inches(3.0)], size=15)
lines(s, [Z("%s labeled frames (truth + check frames). %d videos have fewer wrong frames, %d have more; %d right frames pushed over the line."
            % (n0(CP["frames"]), CP["videos_fewer_wrong"], CP["videos_more_wrong"], CP["good_pushed_over_line"]),
            "%s 张已标注帧（真值帧 + 检验帧）。%d 个视频错帧变少，%d 个变多；被改到线以上的对帧 %d 张。"
            % (n0(CP["frames"]), CP["videos_fewer_wrong"], CP["videos_more_wrong"], CP["good_pushed_over_line"])),
          Z("The last row is inferred from shape, not measured in the image; whether to use it is not decided.", "最后一行是按形状推出来的，不是在图像上量出来的；是否使用还没有定。")],
      L, Inches(4.45), W, Inches(2.2), size=16)

s = backup("a second network on the same labels", "同样的标注换一种网络", None, [],
           note_en="Two networks fail on overlapping frames, so they are not independent.", note_zh="两种网络错的帧有重叠，所以不是独立的。")
rows = [[Z("Video", "视频"), Z("Labeled frames", "已标注帧"), Z("Wrong: ResNet-50", "错帧：ResNet-50"), Z("Wrong: HRNet-W32", "错帧：HRNet-W32"),
         Z("Wrong in both", "两个都错"), Z("Expected if independent", "若相互独立的期望值")]]
for r in TN:
    rows.append([r["video"], r["labeled_frames"], r["wrong_resnet50"], r["wrong_hrnet_w32"], r["wrong_both"], "%.1f" % r["expected_if_independent"]])
table(s, rows, L, T + Inches(0.15), W, Inches(1.6), col_w=[Inches(1.3), Inches(2.0), Inches(2.3), Inches(2.3), Inches(2.0), Inches(2.4)], size=15)
lines(s, [Z("Two videos so far. The frames where both networks are wrong are several times more than chance.", "目前两个视频。两个网络都错的帧，比随机重合多好几倍。"),
          Z("So the hard frames are hard for both networks; a second network may still help to find them.", "所以难的帧对两种网络都难；第二个网络也许仍可以帮助找出它们。")],
      L, Inches(3.4), W, Inches(2.2), size=16)

backup("30 seconds of the traces", "曲线里的 30 秒", "traces.png",
       [Z("Left: pupil area, eye opening and horizontal pupil position of video %d, every frame. Right: 30 seconds enlarged, with the 8 s of the clip shaded." % TC["video"],
          "左：视频 %d 每一帧的瞳孔面积、睁眼高度和瞳孔水平位置。右：其中 30 秒放大，阴影是视频片段的 8 秒。" % TC["video"]),
        Z("Dashed line: the threshold of this mouse; below it the eye is not open.", "虚线：这只小鼠的阈值；低于它眼睛算没有睁开。")],
       h=4.4, note_en="A blink frame by frame, no smoothing.", note_zh="逐帧看一次眨眼，没有平滑。")
backup("pupil area on every video", "每个视频的瞳孔面积", "backup_fig_eye_area.jpg",
       [Z("Four-point area: median error %.1f%% on %d test frames; %.1f%% without the top point." % (AR["four_pct"], AR["frames"], AR["no_top_pct"]),
          "四点法面积：%d 张测试帧上中位误差 %.1f%%；不用上点时 %.1f%%。" % (AR["frames"], AR["four_pct"], AR["no_top_pct"])),
        Z("With a median filter over time the error is %.1f%% (5 frames) and %.1f%% (31 frames): smoothing changes the area error little." % (AR["four_med5_pct"], AR["four_med31_pct"]),
          "加时间中值滤波后误差是 %.1f%%（5 帧）和 %.1f%%（31 帧）：平滑对面积误差影响很小。" % (AR["four_med5_pct"], AR["four_med31_pct"]))],
       h=4.2, note_en="Area error by rule and by video.", note_zh="不同算法、不同视频的面积误差。")
backup("eye opening and the threshold per mouse", "睁眼高度和每只小鼠的阈值", "backup_fig_blink_dist.jpg",
       [Z("Not open = eyelid distance below the threshold: Pluto %.1f px, Terra %.1f px." % (BK["Pluto"]["threshold_px"], BK["Terra"]["threshold_px"]),
          "没睁开 = 眼睑距离低于阈值：Pluto %.1f px，Terra %.1f px。" % (BK["Pluto"]["threshold_px"], BK["Terra"]["threshold_px"])),
        Z("Agreement with the labeler: %d%% of %d judged frames (Pluto), %d%% of %d (Terra). Model and label eyelid distance differ by %.1f and %.1f px (median)."
          % (BK["Pluto"]["accuracy_pct"], BK["Pluto"]["judged_frames"], BK["Terra"]["accuracy_pct"], BK["Terra"]["judged_frames"], BK["Pluto"]["model_vs_label_px"], BK["Terra"]["model_vs_label_px"]),
          "与标注者一致：Pluto %d 张判断帧里 %d%%，Terra %d 张里 %d%%。模型和标注的眼睑距离相差 %.1f 和 %.1f px（中位数）。"
          % (BK["Pluto"]["judged_frames"], BK["Pluto"]["accuracy_pct"], BK["Terra"]["judged_frames"], BK["Terra"]["accuracy_pct"], BK["Pluto"]["model_vs_label_px"], BK["Terra"]["model_vs_label_px"]))],
       h=4.2, note_en="Blink threshold per mouse.", note_zh="每只小鼠的眨眼阈值。")

prs.save(PPTX)
print("wrote %s (%d slides, %d main)" % (os.path.basename(PPTX), n_slide, N_MAIN))
if STILL:
    sys.exit(0)

# ═════════════════════════════════════════════════════════════════ speaker script and outline (English run only)
QA = [
    ("为什么不做时间平滑？", "Why no smoothing over time?",
     "这些信号之后要和脑信号逐帧对比。平滑会把相邻的帧混在一起，时间就不准了。所以我们只改被标出的帧，而且每次只改这一帧自己。",
     "The signals are later compared with brain signals frame by frame. Smoothing mixes neighbouring frames, so the timing is no longer exact. "
     "So we only change flagged frames, and each one on its own."),
    ("可是 fitting 不是用了时间吗？", "But fitting uses time, doesn't it?",
     "对，但只用来把一帧标出来，从来不用它去改数值。修复用的是这一帧自己的热图。",
     "Yes, but only to flag a frame. It never changes a value. The repair uses the heat map of that frame alone."),
    ("为什么不直接多标一些帧？", "Why not simply label more frames?",
     "到平台点之后，再多标误差也不降了。剩下的错帧是很少见的跳变，随便多标几帧很难碰到它们。循环不用人，一圈就把检验帧里的错帧从 %d 降到 %d。" % (t1["wrong_before"], t1["wrong_after"]),
     "After the plateau, more labels do not lower the error. The wrong frames that remain are rare jumps, and a few more labels rarely hit them. "
     "The loop needs no person, and one turn cuts the wrong check frames from %d to %d." % (t1["wrong_before"], t1["wrong_after"])),
    ("%d%% 这条线是怎么定的？" % line_pct, "How did you choose the %d percent line?" % line_pct,
     "是从直方图上读出来的。主体在眼宽的 13%% 左右结束，%.1f%% 到 %.1f%% 之间一帧都没有。所以线稍微移动一点，结果不变。" % (WR["last_below_pct"], WR["first_above_pct"]),
     "We read it off the histogram. The main group ends at about 13 percent of the eye width, and there is no frame between %.1f and %.1f percent. "
     "So moving the line a little does not change the result." % (WR["last_below_pct"], WR["first_above_pct"])),
    ("修复到底有没有用？", "Does the repair really help?",
     "有。只把修好的帧放进训练，四个视频上错帧就从 %d 降到 %d。只放没被标出的帧是 %d，两种都放是 %d。三者很接近，所以我们不排名。" % (TS["start"], TS["repaired_only"], TS["ordinary_only"], TS["both"]),
     "Yes. With only the repaired frames in training, the wrong frames on four videos fall from %d to %d. With only the frames never flagged it is %d, "
     "and with both %d. The three are close, so we do not rank them." % (TS["start"], TS["repaired_only"], TS["ordinary_only"], TS["both"])),
    ("剩下的错帧是什么样的帧？", "What are the frames that are still wrong?",
     "它们几乎都在每次都被标出的那一层。主要是眼睛闭着或半闭的帧、好几个点同时被甩走的帧，还有瞳孔边缘模糊的视频。"
     "从来没被标出的稳定帧里，错帧非常少：四个视频一共查了 %d 帧，只有 %d 帧是错的。" % (WV["stable_checked"], WV["stable_wrong_plateau_loop"]),
     "Almost all of them are in the layer that is flagged every time. They are mostly frames with a closed or half-closed eye, frames where several points are thrown at once, "
     "and videos with a blurry pupil edge. In the stable frames that are never flagged, wrong frames are very rare: "
     "of %d such frames checked on four videos, %d was wrong." % (WV["stable_checked"], WV["stable_wrong_plateau_loop"])),
    ("换一只新小鼠要多少帧？", "How many labels does a new mouse need?",
     "新小鼠需要自己的标注，但 %d 帧就能起步。第二只小鼠没有标注时误差是 %d 像素，标 %d 帧后是 %d 像素。第三只小鼠没有标注时就只有 %d 像素了，因为模型已经见过两只。"
     % (PF["labels"], round(PF["zero_px"]), PF["labels"], round(PF["plateau_px"]), round(TF["zero_px"])),
     "A new mouse needs its own labels, but %d are enough to start. For the second mouse the error was %d pixels with no labels and %d pixels after %d labels. "
     "For the third mouse it was only %d pixels with no labels, because the model had already seen two mice."
     % (PF["labels"], round(PF["zero_px"]), round(PF["plateau_px"]), PF["labels"], round(TF["zero_px"]))),
    ("换一台设备或者别的相机呢？", "What about another rig or camera?",
     "还没有试过。所有阈值都用眼宽做单位，不是像素，所以应该能直接用，但这一点还需要验证。",
     "We have not tested that. All thresholds are in units of the eye width, not pixels, so they should carry over. But this still needs to be checked."),
    ("一个视频要花多少时间？", "How long does one video take?",
     "人只需要标 20 到 40 帧，模型先预标，人再改。机器这边，一圈是训练约 %d 分钟，预测整段视频约 %d 分钟，在一台笔记本上。" % (cost["train_min_median"], cost["predict_min_median"]),
     "A person labels 20 to 40 frames; the model pre-labels them and the person corrects. For the computer, one turn is about %d minutes of training "
     "and about %d minutes to predict the whole video, on a laptop." % (cost["train_min_median"], cost["predict_min_median"])),
    ("和 Lightning Pose、Facemap 比怎么样？", "How does it compare with Lightning Pose or Facemap?",
     "我们还没有做正面的比较。这些工具用了时间平滑或者多台相机，我们的条件是单相机、不平滑。这个比较在待办里。",
     "We have not run a head-to-head comparison yet. Those tools use smoothing over time or several cameras. Our setting is one camera and no smoothing. "
     "This comparison is on our list."),
    ("为什么第二圈没有用？", "Why does a second turn not help?",
     "第一圈之后还错的帧，基本就是每一圈都被标出的那些帧。它们修不好，就一直不进训练集，所以模型从来没见过它们的正确样子。下一步试更多的候选位置，就是为了这些帧。",
     "The frames still wrong after turn one are mostly the frames that are flagged in every turn. They cannot be repaired, so they never enter the training set, "
     "and the model never sees a correct example of them. Trying more candidate positions is meant for these frames."),
    ("瞳孔上缘被眼睑挡住的时候怎么办？", "What if the eyelid covers the top of the pupil?",
     "标注者按椭圆来估计上点的位置。上点确实是最不准的一个点。但用四个点算面积，误差是 %.1f%%，不用上点是 %.1f%%，所以还是用四个点更好。" % (AR["four_pct"], AR["no_top_pct"]),
     "The labeler estimates the top point from the ellipse. The top point is the least accurate of the eight. But the area from four points has an error of %.1f percent, "
     "against %.1f percent without the top point, so four points are still better." % (AR["four_pct"], AR["no_top_pct"])),
    ("为什么不用模型自己的置信度来找错帧？", "Why not use the model's confidence to find wrong frames?",
     "我们比过。置信度低的时候误差确实更大，但要找出全部错帧，它会误标更多对的帧。fitting 和 PCA 误标得最少。备用页里有这张图。",
     "We compared it. Low confidence does go with larger error. But to find all the wrong frames, it flags more right frames by mistake. Fitting and the PCA flag the fewest. "
     "There is a backup slide on this."),
    ("眨眼的时间过程分析了吗？", "Did you analyse the timing of blinks?",
     "还没有。现在是逐帧判断眼睛睁没睁开。一次眨眼的开始、结束和频率，是下一步单独的分析。",
     "Not yet. For now we judge frame by frame whether the eye is open. The start, the end and the rate of blinks are a separate analysis, still to do."),
    ("为什么用 ResNet-50？", "Why ResNet-50?",
     "在第一个视频上我们比了五种网络。ResNet-50 的测试误差最低，训练也快。备用页里有图。",
     "We compared five backbones on the first video. ResNet-50 had the lowest test error, and it trains fast. There is a backup slide."),
    ("代码和结果在哪里？", "Where are the code and the results?",
     "都在项目的 GitHub 仓库里，还有一个网页，写了每一步的做法和数字。我可以把链接发给大家。",
     "Everything is in the project's GitHub repository, and there is a web page that documents every step and every number. I can share the link."),
]
GLOSSARY = [
    ("plateau", "平台点", "再多标误差也不降的那一步。读作 pla-TOE。"),
    ("truth frames", "真值帧", "每个视频 70 张（50 测试 + 20 验证），人工标注，从不训练。共 %s 张。" % n0(WR["truth_frames"])),
    ("check frames", "检验帧", "每一圈之后新标的帧，主要从被标出的帧里抽。第一圈 %d 张。" % t1["frames"]),
    ("blind frames", "盲标帧", "循环开始前抽好的 34 张，标的人看不到模型的点。四个视频共 %d 张。" % TS["blind_frames"]),
    ("flagged", "被标出", "被 fitting 或 PCA 认为不可信。说标出率时要带上 (fitting + PCA)。"),
    ("fitting", "fitting", "时间序列模型预测点的位置，偏离大于眼宽的 %d%% 就标出。" % line_pct),
    ("PCA", "PCA", "读作 P-C-A。眼睛形状的主成分分析，形状不合理就标出。"),
    ("heat map / second peak", "热图 / 第二个峰", "模型对每个点输出的分数图；最高峰是它报的位置，第二峰常常是对的位置。"),
    ("turn", "圈", "找帧、修复、再训练、再预测，算一圈。"),
    ("layer", "层", "按被标出的次数把整段视频的帧分成五层，用来估整段的错帧比例。"),
    ("eye width", "眼宽", "两个眼角的距离（视频中位数），%d 到 %d 像素。" % (round(D["eye_width_px_min"]), round(D["eye_width_px_max"]))),
    ("ellipse", "椭圆", "读作 i-LIPS。"),
]

if not ZH:
    main = [x for x in speech if not x["backup"]]
    full = sum(x["sec"] for x in main)
    short = sum(x["sec"] for x in main if not x["star"])
    words_full = sum(len(plain(x["en"]).split()) for x in main)
    words_short = sum(len(plain(x["en"]).split()) for x in main if not x["star"])
    o = ["# Speaker Script / 演讲稿: Mouse eye tracking with few labels per video", "",
         "20 分钟版：%d 页正片，约 %d 秒（%.1f 分钟，%d 个英文词）。15 分钟版：跳过标 ★ 的 %d 页，剩 %d 页，约 %d 秒（%.1f 分钟，%d 个词）。"
         "语速按每分钟 %d 个词。后面是备用页（只在被问到时用）。每页先中文、后英文，意思一样，英文可以直接照着念。"
         % (len(main), full, full / 60.0, words_full, sum(x["star"] for x in main), sum(not x["star"] for x in main), short, short / 60.0, words_short, WPM), "",
         "20-minute version: %d slides, about %d s (%d words). 15-minute version: skip the %d slides marked ★, about %d s (%d words). "
         "Bold = said while pointing at the screen." % (len(main), full, words_full, sum(x["star"] for x in main), short, words_short), "",
         "一句话主线：组里需要逐帧都对的瞳孔和眨眼信号 → 每个新视频只标 20 到 40 帧 → 不用标注找出不可信的帧 → 用模型自己的热图修、用形状验收 → "
         "用这个视频自己的帧再训练一次 → 整段视频里大约 1% 的帧还是错的 → 输出逐帧的瞳孔面积、睁眼高度和位置。", "",
         "记号：**加粗** = 指着屏幕说的句子；*灰色斜体* = 只给自己看的提示；★ = 15 分钟版跳过。", "",
         "时间（秒）：" + "，".join("%d %s%s %d" % (x["n"], "★" if x["star"] else "", x["title"], x["sec"]) for x in main) + "；合计约 %d 秒（不含 ★：%d 秒）。" % (full, short), ""]
    for x in main:
        o += ["---", "", "## Slide %d: %s%s（约 %d 秒）" % (x["n"], "★ " if x["star"] else "", x["title"], x["sec"]), ""]
        if x["cue"]:
            o += ["*%s*" % x["cue"], ""]
        o += ["**中文**：" + x["zh"], "", "**English**: " + x["en"], "", ""]
    o += ["---", "", "## 备用页 / Backup slides（被问到才翻）", ""]
    for x in speech:
        if x["backup"]:
            o += ["**%d. %s**" % (x["n"], x["title"]), "中文：" + x["zh"], "English: " + x["en"], ""]
    o += ["---", "", "## 可能被问的问题 / Likely questions（回答一两句就够）", ""]
    for i, (qz, qe, az, ae) in enumerate(QA, 1):
        o += ["**Q%d. %s / %s**" % (i, qz, qe), "中文：" + az, "English: " + ae, ""]
    o += ["---", "", "## 术语自查 / Glossary（只给自己看）", ""]
    for en_, zh_, note in GLOSSARY:
        o += ["- **%s**（%s）：%s" % (en_, zh_, note)]
    o += [""]
    open(SPEECH, "w").write("\n".join(o))
    print("wrote speech_script.md: 20-min version %d words, %.1f min; 15-min version %d words, %.1f min"
          % (words_full, full / 60.0, words_short, short / 60.0))

    # one page to rehearse from: the first and the last sentence of every slide, and the numbers to know by heart
    def sents(t):
        return [x for x in re.split(r"(?<=[.?!])\s+", plain(t)) if x]
    o = ["# One-page storyline / 一页纸", "",
         "脱稿用：每页记住第一句（怎么开口）和最后一句（结论）。★ = 15 分钟版跳过。时间：20 分钟版约 %.1f 分钟，15 分钟版约 %.1f 分钟。" % (full / 60.0, short / 60.0), "",
         "| # | Slide | First sentence | Last sentence | 这一页只说 |", "|---|---|---|---|---|"]
    for x in main:
        ss = sents(x["en"])
        o += ["| %d%s | %s | %s | %s | %s |" % (x["n"], " ★" if x["star"] else "", x["title"], ss[0], ss[-1] if x["n"] < len(main) else " ".join(ss[-2:]), x["cue"])]
    o += ["", "## Numbers to know by heart / 要背的 12 组数字", "",
          "1. Data: %d videos, %d mice, %s million frames." % (D["videos"], D["mice"], frames_m),
          "2. Labels: 20 to 40 per new video; %d of %d videos need 40 or fewer." % (LB["videos_le_40"], D["videos"]),
          "3. New mouse: %d px with no labels, %d px after %d labels." % (round(PF["zero_px"]), round(PF["plateau_px"]), PF["labels"]),
          "4. Wrong frame: above %d%% of the eye width (about %d px); %d of %s truth frames." % (line_pct, round(WR["line_px_median"]), WR["wrong_frames"], n0(WR["truth_frames"])),
          "5. Finding: both signals find %d of %d; they flag %.1f%% of all frames (fitting + PCA)." % (FD["fit"]["wrong_found"], WR["wrong_frames"], FD["either"]["flagged_pct"]),
          "6. Repair: %d of %d wrong frames repaired; by eye %d of %d repairs right." % (RP["repaired_to_good"], RP["wrong_before"], RP["eye_right"], RP["eye_shown"]),
          "7. Retrain: about %s frames of the video added; about %d hours per video per turn." % (n0(model_frames), hours),
          "8. Main result: wrong check frames %d to %d (of %d); %d of %d videos better, none worse." % (t1["wrong_before"], t1["wrong_after"], t1["frames"], t1["videos_better"], D["videos"]),
          "9. Truth frames: %d wrong before the loop, %d after one turn." % (LP["truth"][0], LP["truth"][1]),
          "10. Whole video (video %d): %.1f%% wrong at the plateau, %.1f%% after the loop; upper limit about %d%%." % (LY["video"], LY["plateau_pct"], LY["loop_pct"], round(LY["loop_hi"])),
          "11. 20 labels + loop (4 videos): %.1f to %.1f%% wrong; median error %s to %s points of the eye width higher." % (WV["direct_min"], WV["direct_max"], gap_lo, gap_hi),
          "12. Outputs: area error %.1f%%; open or not open agrees with the labeler on %d%% (Pluto) and %d%% (Terra)." % (AR["four_pct"], BK["Pluto"]["accuracy_pct"], BK["Terra"]["accuracy_pct"]),
          "", "Only for the ★ slides: repaired frames alone %d to %d (unflagged alone %d, both %d); second turn %d to %d, no effect seen."
          % (TS["start"], TS["repaired_only"], TS["ordinary_only"], TS["both"], t2["wrong_before"], t2["wrong_after"]), "",
          "## Fixed phrases / 固定说法", "",
          "- wrong frame = error above %d%% of the eye width (never another definition)" % line_pct,
          "- \"flag %.1f%% of all frames (fitting + PCA)\": always name the two signals, side by side" % FD["either"]["flagged_pct"],
          "- \"repaired frames alone in training are effective\"; the three versions are close, we do not rank them",
          "- turn 2: \"no effect seen\"; turn 3: \"not judged yet\"",
          "- \"we did not find identical work\"; \"a new combination, not a new idea\"",
          "- \"we do not smooth over time\" because the signals are compared with brain signals frame by frame", ""]
    open(os.path.join(HERE, "one_page_storyline.md"), "w").write("\n".join(o))
    print("wrote one_page_storyline.md")

    # outline: one block per slide, with the lines shown on it
    o = ["# Outline of the talk", "",
         "Written by build_pptx.py from the same text as the deck. %d main slides (20 minutes); slides marked STAR are skipped in the 15-minute version." % len(main), "",
         "Storyline: the lab needs pupil and blink signals that are right frame by frame -> 20 to 40 labels per new video -> find the frames not to trust without labels -> "
         "repair with the model's own heat map, accept by shape -> retrain once on the video's own frames -> about 1% of a whole video still wrong -> per-frame traces.", ""]
    for x in speech:
        if x["n"] == N_MAIN + 1:
            o += ["## Backup", ""]
        o += ["### %d. %s%s" % (x["n"], "STAR " if x["star"] else "", x["title"])]
        if x["fig"]:
            o += ["figure: `figures/%s`" % x["fig"]]
        o += ["- " + t for t in x["lines"]] + [""]
    o += open(os.path.join(HERE, "outline_sources.md")).read().split("\n") if os.path.exists(os.path.join(HERE, "outline_sources.md")) else []
    open(OUTLINE, "w").write("\n".join(o))
    print("wrote outline.md")
