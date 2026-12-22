#!/usr/bin/env python3
"""Build the talk for the Mitra lab (16:9, speaker notes on every slide), its speaker script and its outline.

    /Users/lizhiheng/miniforge3/envs/DEEPLABCUT/bin/python make_figures.py      (figures/ and stats.json)
    /Users/lizhiheng/miniforge3/bin/python build_pptx.py          -> MouseEyeTracking_MitraLab_202612.pptx,
                                                                     speech_script.md, outline.md
    /Users/lizhiheng/miniforge3/bin/python build_pptx.py --zh     -> ..._zh.pptx: the same deck with Chinese text (for reading)

Format follows the LED talk of 2026-12-02: white, Arial, title top left with a thin rule, one figure and at most
three short lines per slide, details in the backup. 19 main slides for 20 minutes; the five slides marked STAR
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


EN_OF = {}                                     # text as shown -> its English version (finds a slide by its English title in both decks)


def Z(en, zh):
    EN_OF[zh if ZH else en] = en
    return zh if ZH else en


def R(en, zh):
    """A bullet line the speaker has to say after the figure: drawn with a larger red bullet (see lines)."""
    return "¤" + Z(en, zh)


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


def lines(s, items, l, t, w, h, size=17, bullet=True, gap=10):
    """One paragraph per item, with a real PowerPoint bullet (hanging indent) unless bullet=False."""
    tb = textbox(s, l, t, w, h)
    tf = tb.text_frame
    for i, txt in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        if bullet:
            pPr = p._p.get_or_add_pPr()
            ind = int(Pt(size) * 1.1)
            pPr.set("marL", str(ind)); pPr.set("indent", str(-ind))
            if txt.startswith("¤"):                  # a line to say after the figure: larger red bullet, text unchanged
                txt = txt[1:]
                clr = pPr.makeelement(qn("a:buClr"), {})
                clr.append(clr.makeelement(qn("a:srgbClr"), {"val": "C0392B"}))
                pPr.append(clr)
                pPr.append(pPr.makeelement(qn("a:buSzPct"), {"val": "160000"}))
            pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
            pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
        if txt.startswith("§"):                      # the point to remember, red like the reminder numbers
            run(p, txt[1:], size, RGBColor(0xC0, 0x39, 0x2B), bold=True)
        else:
            run(p, txt, size)
    speech[-1]["lines"] += [t.lstrip("§¤") for t in items]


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


def new(ttl, sub=None, fig=None, zh="", en="", cue="", star=False, backup=False, order=""):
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
                   "zh": zh, "en": en, "lines": [], "fig": fig, "order": order})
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


def fig_top(s, name, h, items, cap=None, size=17, gap=10):
    """Figure across the slide, optional grey caption, bullets below. For a dense page figure: a large h (the figure
    is the thing to read) with a small size and gap for the bullets."""
    pic(s, name, L, T, W, Inches(h))
    y = T + Inches(h) + Inches(0.05)
    if cap:
        caption(s, cap, L, y, W)
        y += Inches(0.36)
    else:
        y += Inches(0.12)
    lines(s, items, L, y, W, SH - y - Inches(0.1), size=size, gap=gap)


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
    for x0, y0, x1, y1, text, *style in notes:                          # style: size, colour
        callout(s, text, x + int(pw * x0), y + int(ph * y0), int(pw * (x1 - x0)), int(ph * (y1 - y0)), *style)
    yb = y + ph + Inches(0.03)
    caption(s, cap, L, yb, W)
    yb += Inches(0.42)
    lines(s, items, L, yb, W, SH - yb - Inches(0.1), size=16, gap=10 if len(items) < 3 else 4)   # three lines: closer, clear of the buttons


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
CR = st["closed_rule"]                                     # closed eye in the repair: mean pupil confidence (experiment 4a)
BR = st["blink_ratio"]                                      # open / not open: one threshold in % of the eye width (make_blink_ratio.py)
ly = {x["key"]: x for x in LY["layers"]}
gap_lo, gap_hi = "%.1f" % WV["median_error_gap_min"], "%.1f" % WV["median_error_gap_max"]
after_lo = min(WV["direct_min"], WV["plateau_loop_min"]); after_hi = max(WV["direct_max"], WV["plateau_loop_max"])
hi_all = max(x["hi"] for v in VID for x in wv[v].values() if x is not wv[v]["round0_noal"])
turn1_cut = int(round(100.0 * (t1["wrong_before"] - t1["wrong_after"]) / t1["wrong_before"]))

# ═════════════════════════════════════════════════════════════════ 1 title
s = new(None, cue="开场：我是谁，和谁做，标题两行，讲四步。",
        order="① 名字、学校、和 Kaiwen 合作 ② 标题：只标少量帧，自己找出并修复错帧 ③ 报四步，一步一句：第一标多少，第二怎么找，第三怎么修，第四得到什么。",
        zh="大家好，我是李志恒，明尼苏达大学的本科生，和 Kaiwen 一起做小鼠眼睛 8 个关键点的追踪。"
           "我们做了一套流程：每个视频人只标很少的帧，流程自己找出并修复错帧。"
           "我分四步讲。第一，一个新视频要标多少帧。第二，怎么找出错帧。第三，怎么修。第四，从模型的输出里能得到什么。",
        en="Hi everyone, I'm Zhiheng, an undergraduate from the University of Minnesota. I work with Kaiwen on tracking eight key points of the mouse eye. "
           "We built a pipeline. A person labels only a few frames per video, and it finds and repairs its own wrong frames. "
           "I'll go in four steps. First, how many labels a new video needs. Second, how we find wrong frames. Third, how we repair them. Fourth, what we get from the model output.")
tb = textbox(s, Inches(0.9), Inches(2.2), Inches(11.5), Inches(2.0))
run(tb.text_frame.paragraphs[0], Z("Mouse eye tracking with few labels per video", "每个视频只标少量帧的小鼠眼睛追踪"), 36, NAVY, bold=True)
run(tb.text_frame.add_paragraph(), Z("a pipeline that finds and repairs its own wrong frames", "一套自己找出并修复错帧的流程"), 20, GRAY)
tb = textbox(s, Inches(0.9), Inches(4.8), Inches(11.5), Inches(1.4))
run(tb.text_frame.paragraphs[0], Z("Zhiheng Li, University of Minnesota", "李志恒，明尼苏达大学"), 16)
run(tb.text_frame.add_paragraph(), Z("with Kaiwen Sheng", "与 Kaiwen Sheng 合作"), 16)
run(tb.text_frame.add_paragraph(), Z("December 2026", "2026 年 12 月"), 14, GRAY)

# ═════════════════════════════════════════════════════════════════ 2 what the lab needs
s = new(Z("What the lab needs", "组里需要什么"), fig="raw_frame.jpg", cue="只说一件事：每一帧都要对，所以不做平滑；留下两个问题。",
        order="① 左图：一帧原始图像（红外相机）② 每一帧要三样东西 ③ 和脑信号逐帧对比，所以不平滑 ④ 两个问题。",
        zh="组里用红外相机拍小鼠的眼睛。**左边是一帧原始图像。**"
           "每一帧我们要三样东西：瞳孔大小、眨眼、眼睛的位置。之后它们要和脑信号逐帧对比，所以不做时间平滑。"
           "这样就有两个问题。人要标多少帧？模型跑完之后，哪些帧可以信？",
        en="The lab uses an infrared camera to capture the mouse eye. **On the left, this is one raw frame.** "
           "We want three things from each frame: pupil size, blinks, and eye position. "
           "Later they will be compared with brain signals, frame by frame, so we do not smooth over time. "
           "This leaves us two questions. How many frames does a person need to label? And after the model runs, which frames can we trust?")
fig_left(s, "raw_frame.jpg", 7.2, 4.75, [
    Z("Wanted for every frame: pupil size, blinks, eye position.", "每一帧都要：瞳孔大小、眨眼、眼睛位置。"),
    Z("They are compared with brain signals frame by frame, so we do not smooth over time.",
      "它们要和脑信号逐帧对比，所以不做时间平滑。"),
    Z("Question 1: how many frames must a person label?", "问题一：人要标多少帧？"),
    Z("Question 2: which frames can we trust?", "问题二：哪些帧可以信？")],
    cap=Z("One raw frame: head-fixed mouse, one infrared camera, %d frames per second." % D["fps"],
          "一帧原始图像：头部固定的小鼠，一台红外相机，每秒 %d 帧。" % D["fps"]), size=18, top=0.15)

# ═════════════════════════════════════════════════════════════════ 3 data and the eight points
s = new(Z("Data and the eight points", "数据和 8 个点"), fig="keypoints_one.jpg", cue="数据规模 → 先放左边的视频 → 8 个点是什么。",
        order="① 数据规模 ② 先点左边的视频：模型的原始输出，半速，瞳孔在变，一次眨眼 ③ 右图：瞳孔当成椭圆，红色四个点 ④ 蓝色四个点 ⑤ 眼宽 = 两个眼角的距离，很稳定，大部分阈值和误差用它做单位，所以方法能用到别的视频和小鼠。",
        zh="我们有 %d 只小鼠，%d 个视频，一共 %s 万帧。"
           "**左边是模型的原始输出**，半速播放。可以看到瞳孔大小在变，还有一次眨眼。"
           "**右边这张图是我们怎么标的，一共 8 个点。**我们把瞳孔当成一个椭圆，就是这个红圈。**四个红点是它的上、下、左、右**，它们给出瞳孔大小。"
           "**四个蓝点是上眼睑、下眼睑和两个眼角**，它们给出眼睛睁开的程度。"
           "两个眼角之间的距离就是眼宽。它很稳定，所以我们大部分的阈值和误差都用它做单位。这样同一套方法可以用到其他视频和小鼠上。"
           % (D["mice"], D["videos"], frames_wan),
        en="We have %d mice and %d videos, %s million frames in total. "
           "**On the left is the raw output of the model**, at half speed. You can see the pupil change size, and one blink. "
           "**On the right is how we label them, with eight points.** We treat the pupil as an ellipse, the red circle here. "
           "**The four red points are its top, bottom, left and right.** They give the pupil size. "
           "**The four blue points are the eyelid top, the eyelid bottom, and the two corners.** They give the eye opening. "
           "The distance between the two corners is the eye width. It is quite stable, so we use it as the unit for most of our thresholds and errors. So the same method can carry over to other videos and mice."
           % (D["mice"], D["videos"], frames_m))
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
caption(s, Z("One labeled frame (mouse A). PT, PB, PL, PR: pupil top, bottom, left, right. ET, EB: eyelid top, bottom. NC, TC: nasal and temporal corner. Dashed lines: a guide only.",
             "一帧标注（小鼠 A）。PT、PB、PL、PR：瞳孔上、下、左、右。ET、EB：上、下眼睑。NC、TC：鼻侧和颞侧眼角。虚线只是辅助线。"), tl, T + Inches(0.08) + MH, SW - tl - Inches(0.5))
lines(s, [Z("%d mice, %d videos, %s million frames; about %d minutes per video at %d frames per second." % (D["mice"], D["videos"], frames_m, minutes, D["fps"]),
            "%d 只小鼠，%d 个视频，%s 万帧；每个视频约 %d 分钟，每秒 %d 帧。" % (D["mice"], D["videos"], frames_wan, minutes, D["fps"])),
          Z("Red: four points on the pupil edge. The pupil is treated as an ellipse.", "红色：瞳孔边缘的四个点。把瞳孔当成椭圆。"),
          Z("Blue: the middle of the upper and lower eyelid, and the two eye corners.", "蓝色：上下眼睑的中点，和两个眼角。"),
          R("The same written definitions in every video. Corner to corner = eye width, our main unit.",
            "每个点都有书面定义，所有视频一样。两个眼角的距离 = 眼宽，是主要的单位。")],
      L, T + MH + Inches(0.66), W, Inches(1.6), size=16, gap=4)

# ═════════════════════════════════════════════════════════════════ 4 pipeline
s = new(Z("The pipeline", "整个流程"), fig="pipeline.png",
        cue="两段：先橙色（主动学习，到误差不再下降），再蓝色（找错、修复、再训练，不加标注）；虚线 = 跑了三圈，多跑没有更多改进，一圈就够；每圈之后人工抽查。",
        order="跟着图上的数字走。① 橙色：框 1 标 20 帧，框 2 训练并预测，jump 规则（紫色：标出可疑帧）加聚类再挑 20 帧，一直到误差不再下降 ② 蓝色（不加标注）：框 3 找可能需要修复的帧，框 4 根据热图修、要过形状检查，框 5 用没被标出的帧和修好的帧再训练、再预测，这是一圈。（虚线：多跑几圈没有更多改进，有人问再说）",
        zh="这是整个流程，分橙色和蓝色两段。**橙色是主动学习。**一开始，人在新视频上标 20 帧，训练模型，预测每一帧。"
           "然后用 DeepLabCut 的 jump 规则标出点突然跳变的可疑帧，聚类后挑 20 帧标注，再训练。一直重复到误差不再下降。"
           ""
           "**这之后才进入蓝色：自动修复，不需要新的标注。**框 3 用 fitting 和 PCA 找出可能需要修复的帧。框 4 根据模型自己的热图来修复，每一次修复都要通过形状检查。"
           "框 5 用没被标出的帧和修好的帧再训练，然后重新预测。**这就是一圈。**",
        en="This is the whole pipeline. It has two stages, orange and blue. **The orange stage is active learning.** "
           "First, a person labels 20 frames of a new video. We train the model and predict every frame. "
           "Then the jump rule in DeepLabCut flags suspicious frames, where a point suddenly jumps. We cluster them, pick 20, label them, and train again. We repeat this until the error stops improving. "
           ""
           "**Only then we enter the blue stage: automatic repair, with no new labels.** Box three finds the frames that may need repair, with fitting and PCA. "
           "Box four repairs them based on the model's own heat map, and every repair has to pass a shape check. "
           "Box five retrains on the unflagged frames and the repaired frames, and then predicts again. **That is one turn of the loop.**")
fig_top(s, "pipeline.png", 4.35, [
    Z("First, in orange: active learning. A person labels 20 frames at a time, until the error stops improving.",
      "先是橙色：主动学习。人每次标 20 帧，直到误差不再下降。"),
    Z("Then, in blue: automatic repair. Find, repair, retrain, with no new labels.",
      "然后是蓝色：自动修复。找错、修复、再训练，不加标注。"),
    Z("Dashed arrow: we ran three turns, and one is enough. After each turn, a hand-labeled sample checks the result.",
      "虚线箭头：一共跑了三圈，一圈就够。每一圈之后，人工再标一批帧来检查。")], size=16, gap=6)

# ═════════════════════════════════════════════════════════════════ 5 labels per new video
AXES_CAP = Z("Figure of the project page. x: labels of the video itself, starting again at 0 in each block (blocks in training order). "
             "y: median error on that video's 50 test frames (px, log scale). Dashed: each block starts from the plateau model of the block before.",
             "项目网页的原图。横轴：这个视频自己的标注数，每一块从 0 重新开始（各块按训练顺序排列）。纵轴：这个视频 50 张测试帧上的中位误差（px，对数坐标）。虚线：每一块都从前一个视频的平台点模型接着走。")
MICE = [(0.027, 0.085, Z("mouse A", "小鼠 A")), (0.088, 0.568, "Pluto"), (0.571, 0.951, "Terra")]       # where the blocks of each mouse are in the figure
PX_TICKS = [(0.358, "100 px"), (0.677, "10 px")]                                                          # where the two labeled ticks are
s = new(Z("Labels needed per new video", "每个新视频要标多少帧"), fig="page_all_view_main.jpg",
        cue="只说一件事：%d 个视频里 %d 个，40 帧以内就到平台。图：一块一个视频，彩色线是这个视频自己的下降。" % (D["videos"], LB["videos_le_40"]),
        order="① 标题的问题 ② 图：一块一个视频，三只小鼠，横轴是标注数，纵轴是误差 ③ 彩色线、空心圈 ④ 视频 1，208 → 10 px ⑤ 平台点；19 个里 16 个，40 帧以内。",
        zh="第一个问题，一个新视频要标多少帧？**一块是一个视频。黑线把图分成三只小鼠：A、Pluto 和 Terra。**"
           "横轴是标注数，纵轴是测试帧上的误差。"
           "**彩色的线是这一块的视频。空心圈是起点，这时模型还没有这个视频的标注。**"
           "比如看视频 1。没有标注时误差是 %d 像素，标了 %d 帧之后降到 %d 像素，然后变平。"
           "这个点我们叫平台点。我们的 %d 个视频里，有 %d 个在 40 帧以内到达平台点。"
           % (round(PF["zero_px"]), PF["labels"], round(PF["plateau_px"]), D["videos"], LB["videos_le_40"]),
        en="First question: how many labels does a new video need? "
           "**One block is one video. The black lines divide the graph into three mice: mouse A, Pluto and Terra.** "
           "The x-axis is the number of labels, and the y-axis is the error on the test frames. "
           "**The coloured line is the video of that block. The open circle is the start, when the model has no labels from this video yet.** "
           "For example, look at video 1. The error starts at %d pixels with no labels, and goes down to %d with %d labels. Then it stays flat. "
           "We call that point the plateau. "
           "Out of our %d videos, %d reach the plateau within 40 labels."
           % (round(PF["zero_px"]), round(PF["plateau_px"]), PF["labels"], D["videos"], LB["videos_le_40"]))
fig_wide(s, "page_all_view_main.jpg", [
    Z("Each block is one video: 20 labels at a time, picked by a jump rule and clustering, until the test error stops improving.",
      "每一块是一个视频：每次 20 帧，由 jump 规则加聚类挑出，直到测试误差不再下降。"),
    R("%d of %d videos reach the plateau within 40 labels." % (LB["videos_le_40"], D["videos"]),
      "%d 个视频里 %d 个，40 帧以内到达平台点。" % (D["videos"], LB["videos_le_40"]))],
    cap=AXES_CAP, bands=MICE, ticks=PX_TICKS,
    notes=[(0.152, 0.122, 0.515, 0.196, Z("%d px with no labels, %d px with %d labels" % (round(PF["zero_px"]), round(PF["plateau_px"]), PF["labels"]),
                                           "没有标注时 %d px，标 %d 帧后 %d px" % (round(PF["zero_px"]), PF["labels"], round(PF["plateau_px"]))))])

# ═════════════════════════════════════════════════════════════════ 6 STAR one model for all videos
s = new(Z("Do new videos hurt the earlier ones?", "加入新视频，会让旧视频变差吗？"), fig="talk_backtest_connected.png", star=True,
        cue="（15 分钟版跳过）只说一件事：同一张图，每个视频一种颜色画到最后，线是平的，新视频不伤旧视频。",
        order="① 标题的问题，先说答案：不会 ② 同一张图，颜色不同；一条线 = 在同一个视频上测，变的是模型 ③ 指着视频 4 的线（不提箭头）：之前是灰的，加了标注误差降下来，之后基本是平的 ④ 和自己的平台点比：还是视频 4，两个箭头之间只高 7%；再说 19 个里有 18 个相差不到 20% ⑤ 一个模型用于所有视频。（全页只用视频 4 一个例子）",
        zh="下一个问题：加入新视频的标注，会让模型在旧视频上变差吗？答案是不会。"
           "**这是同一张图，只是颜色不同。**一条线，是在同一个视频上的测试。所以沿着这条线，变的只有模型。"
           "**拿视频 %d 举例。在它自己的那一块之前，它是灰色的，因为模型还没见过它的标注。加入标注之后，误差降下来，然后基本一直是平的。**"
           "我们也拿最后一个模型，和每个视频自己的平台点比较。**视频 %d 从它自己的平台点到最后一个模型，误差只高了 %d%%。**"
           "%d 个视频里有 %d 个，相差不到 20%%。"
           "所以一个模型就可以用于所有视频。"
           % (TR["example_video"], TR["example_video"], TR["example_pct_above_plateau"], D["videos"], TR["videos_within_20pct_of_own_plateau"]),
        en="The next question: when we add labels from new videos, does the model get worse on the earlier ones? The answer is no. "
           "**This is the same graph, but with different colours.** One line is the test on one video. So along the line, the only change is the model. "
           "**Take video %d as an example. Before its own block, it is grey, because the model has never seen its labels. "
           "Then we add its labels, the error goes down, and after that it stays mostly flat.** "
           "We also compared the last model with each video's own plateau. **For video %d, from its own plateau to the last model, the error is only %d percent higher.** "
           "For %d of the %d videos, the difference is within 20 percent. "
           "So one model can work for all the videos."
           % (TR["example_video"], TR["example_video"], TR["example_pct_above_plateau"], TR["videos_within_20pct_of_own_plateau"], D["videos"]))
fig_wide(s, "talk_backtest_connected.png", [
    Z("Block = the video being added. Line = the video being tested: grey before its labels are added, colour after.",
      "一块 = 正在加入的视频。一条线 = 用来测试的视频：加入它的标注之前是灰色，之后是彩色。"),
    R("The lines stay flat. With the last model, %d of %d videos are within 20%% of the error at their own plateau."
      % (TR["videos_within_20pct_of_own_plateau"], D["videos"]),
      "线是平的。用最后一个模型来测，%d 个视频里有 %d 个和自己平台点的误差相差 20%% 以内。"
      % (D["videos"], TR["videos_within_20pct_of_own_plateau"])),
    Z("§One model can work for all the videos.", "§一个模型就可以用于所有视频。")],
    cap=AXES_CAP.replace("Figure of the project page. ", "").replace("项目网页的原图。", ""), bands=MICE, ticks=[(0.33, "100 px"), (0.601, "10 px")],
    notes=[(0.634, 0.122, 0.945, 0.196, Z("flat: earlier videos do not get worse", "线是平的：旧视频没有变差"))])

# ═════════════════════════════════════════════════════════════════ 7 what counts as a wrong frame
s = new(Z("What counts as a wrong frame", "什么算错帧"), fig="page_fig_error_line.png",
        cue="只说一件事：错帧不是小误差，是点跳到了别的地方；线在眼宽的 %d%%。" % line_pct,
        order="① 进入自动修复阶段：要修错帧，所以第一件事是定义什么是错帧 ② 思路：找一条线，把真的错和小误差分开 ③ 直方图：横轴是误差（除以眼宽），纵轴是帧数 ④ 大部分在 2% 左右，蓝色部分像一口钟；右边红色 23 帧（图上红字 23） ⑤ 中间有空档，线画在 14% ⑥ 下面三张：绿是人，红是模型，点跳到了别的结构上。",
        zh="接下来进入自动修复这个阶段。我们要修的是错帧，所以第一件事是定义什么算错帧。"
           "我的想法是找一条线，把真的错和小误差分开。"
           "**所以我画了这张直方图，用的是全部 %s 帧真值帧，它们是人工标注的，从不进训练。横轴是一帧的误差，除以眼宽。纵轴是有多少帧。**"
           "大部分帧在 2%% 左右。蓝色这部分的形状像一口钟。**但是最右边有一块红色的，%d 帧，误差非常大。**"
           "两群中间有一个空档，一帧都没有。所以我把线画在这里，眼宽的 %d%%。"
           "**看下面三张图：绿色是人工标注，红色是模型的输出。**点跳到了别的结构上，比如从瞳孔边缘跳到了毛上。所以这不是小误差，是真的错了。"
           % (n0(WR["truth_frames"]), WR["wrong_frames"], line_pct),
        en="Now we enter the stage of automatic repair. We want to repair the wrong frames, so the first thing is to define what a wrong frame is. "
           "My idea is to find a line that separates real mistakes from small errors. "
           "**So I drew this histogram, with all %s truth frames. They are labeled by hand, and never used for training. The x-axis is the error of a frame, divided by the eye width. The y-axis is the number of frames.** "
           "Most frames are around 2 percent. The blue part looks like a bell. **But on the very right, there is a red part, %d frames with a very large error.** "
           "Between the two groups there is a gap, with no frames at all. So I put the line here, at %d percent of the eye width. "
           "**Look at the three pictures below. Green is the human label, and red is the model output.** "
           "The point has jumped to a different structure, for example from the pupil edge to the fur. So it is not a small error. It is a real mistake."
           % (n0(WR["truth_frames"]), WR["wrong_frames"], line_pct))
FW = Inches(8.35)
fx7, fy7, fw7, fh7 = pic(s, "page_fig_error_line.png", L, T, FW, Inches(3.55), align="left")
# a reminder for the speaker, on top of the figure (the figure file is not changed): how many frames are in the red part
tb = textbox(s, fx7 + int(fw7 * 0.767) - Inches(0.5), fy7 + int(fh7 * 0.68), Inches(1.0), Inches(0.4))
tb.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
run(tb.text_frame.paragraphs[0], "%d" % WR["wrong_frames"], 20, RGBColor(0xC0, 0x39, 0x2B), bold=True)
x, y, pw, ph = pic(s, "wrong_examples.jpg", L, Inches(4.85), Inches(7.6), Inches(1.85), align="left")
caption(s, Z("Three of the %d wrong frames. Green: human label. Red: model. Yellow: the point that jumped." % WR["wrong_frames"],
             "%d 张错帧里的三张。绿：人工标注。红：模型。黄线：跳走的点。" % WR["wrong_frames"]), L, y + ph + Inches(0.03), Inches(7.6))
tl = L + FW + Inches(0.35)
lines(s, [Z("Frame error: RMS error of the labeled points, divided by the eye width.", "帧误差：已标注点误差的均方根，除以眼宽。"),
          R("Wrong frame: error above %d%% of the eye width (about %d px)." % (line_pct, round(WR["line_px_median"])),
            "错帧：误差大于眼宽的 %d%%（约 %d px）。" % (line_pct, round(WR["line_px_median"]))),
          Z("%d of %s hand-labeled frames are wrong. No frame lies between %.1f%% and %.1f%%."
            % (WR["wrong_frames"], n0(WR["truth_frames"]), WR["last_below_pct"], WR["first_above_pct"]),
            "%s 张人工标注帧里 %d 张是错帧。%.1f%% 到 %.1f%% 之间没有帧。"
            % (n0(WR["truth_frames"]), WR["wrong_frames"], WR["last_below_pct"], WR["first_above_pct"]))],
      tl, T + Inches(0.2), SW - tl - Inches(0.45), Inches(5.0))

# ═════════════════════════════════════════════════════════════════ 8 finding wrong frames
s = new(Z("Finding wrong frames without labels", "不用标注找出错帧"), fig="page_fig_finders_share.png",
        cue="只说一件事：两种信号并列，都找出全部 %d 帧，只标出约 4%% 的帧。图：每个视频两根柱，蓝 fitting，红 PCA。" % WR["wrong_frames"],
        order="① 有了定义；不可能逐帧标注整个视频，所以要找办法自动标出可能需要修复的帧 ② 两种一起用，一种标出就算 ③ fitting：DeepLabCut 已有，离前面几帧的预测太远 ④ PCA：自己加的，不像正常的眼睛形状 ⑤ 图：每个视频被标出的比例，蓝是 fitting，红是 PCA ⑥ 两种都找出全部 23 帧，合起来只标出 4.2%。",
        zh="现在有了错帧的定义。但是我们不可能把整个视频一帧一帧都标出来，所以需要找一个办法，自动把可能需要修复的帧标出来。"
           "我把两种方法一起用：fitting 和 PCA。只要有一种标出这一帧，它就算被标出。"
           "**fitting 是 DeepLabCut 里已有的，我把阈值设成和错帧的定义一致。**它用前面几帧预测每个点的位置，模型的输出离预测太远，就标出这一帧。"
           "**PCA 是我自己加的。**它从人工标注里学正常的眼睛形状，8 个点不符合这个形状，就标出这一帧。"
           "**这张图是每个视频有多少帧被标出。蓝色是 fitting，红色是 PCA。**"
           "真值帧里的 %d 张错帧，每一种方法都全部找到了。两种合起来，只标出全部帧的 %.1f%%。"
           % (WR["wrong_frames"], FD["either"]["flagged_pct"]),
        en="Now we have the definition of a wrong frame. But we cannot label a whole video frame by frame. So we need to find a way to automatically flag the frames that may need repair. "
           "I use two methods together, fitting and PCA. A frame is flagged if either one flags it. "
           "**Fitting is already in DeepLabCut, and I set the threshold to match our definition.** It predicts each point from the past few frames, and if the model output is far from the prediction, we flag the frame. "
           "**The PCA is my own part.** It learns the normal eye shape from the human labels, and flags the frame if the eight points do not fit. "
           "**This graph shows how much of each video is flagged. Blue is fitting, and red is PCA.** "
           "Each method finds all %d wrong frames in our truth frames. Together, fitting and PCA flag only %.1f percent of all the frames."
           % (WR["wrong_frames"], FD["either"]["flagged_pct"]))
fig_top(s, "page_fig_finders_share.png", 4.3, [
    Z("Fitting: a point is far from where its own track predicts it (a jump in time).", "fitting：一个点离它自己轨迹预测的位置很远（时间上的跳变）。"),
    Z("PCA: the eight points do not fit the eye shapes of the labeled frames.", "PCA：8 个点不符合标注帧里的眼睛形状。"),
    R("Both find all %d wrong frames. Together they flag %.1f%% of all frames (fitting + PCA)." % (WR["wrong_frames"], FD["either"]["flagged_pct"]),
      "两种都找出全部 %d 张错帧。合起来的标出率（fitting + PCA）是 %.1f%%。" % (WR["wrong_frames"], FD["either"]["flagged_pct"]))],
    cap=Z("Figure of the project page: share of each video's frames flagged by fitting (blue) and by the PCA (red). All %s million frames: fitting %.1f%%, PCA %.1f%%."
          % (frames_m, FD["fit"]["flagged_pct"], FD["pca"]["flagged_pct"]),
          "项目网页的原图：每个视频里被 fitting（蓝）和 PCA（红）标出的帧的比例。全部 %s 万帧：fitting %.1f%%，PCA %.1f%%。"
          % (frames_wan, FD["fit"]["flagged_pct"], FD["pca"]["flagged_pct"])), size=15, gap=6)

# ═════════════════════════════════════════════════════════════════ 9 repair
s = new(Z("Repair: second heat-map peak, checked by shape", "修复：换到热图的第二个峰，用形状验收"), fig="repair_example.jpg",
        cue="只说一件事：正确位置常常在第二个峰；形状合理才替换。",
        order="① 每个点有一张热图，平时取最高的峰；点错了，正确位置常常在第二个峰 ② 左边四格按 1、2、3、4 走：瞳孔左点不见了；它在右上角，红圈是最高的峰，蓝圈是第二个峰；放大看，第二个峰就是正确的位置；把点移过去 ③ 先过形状检查才替换 ④ 人眼核对 174 次里 149 次对。（真值帧 23 修好 15 在页面上，不用念）",
        zh="现在来修复。每个点，模型都给出一张热图，表示这个点在每个位置的可能性有多大。平时我们取最高的峰。"
           "但是点错了的时候，正确的位置常常在第二个峰。"
           "**第一张图里，瞳孔左点不见了。第二张图里可以看到，它落在离眼睛很远的地方，在右上角。这个红圈是最高的峰。蓝圈是第二个峰。第三张是放大图，第二个峰就是正确的位置。所以第四张图里，我们把点移过去。**"
           "替换之前，要先通过形状检查：眼睛的形状要在人工标注的范围里。"
           "我用眼睛核对了 %d 次修复，其中 %d 次是对的。"
           % (RP["eye_shown"], RP["eye_right"]),
        en="Now the repair. For each point, the model gives a heat map. It shows how likely the point is at each position. Normally we take the highest peak. "
           "But when the point is wrong, the right position is often at the second peak. "
           "**In picture one, the pupil left point is missing. In picture two, we can see it landed far away from the eye, up here in the corner. The red circle here is the highest peak. The blue circle is the second peak. "
           "Picture three is enlarged, and the second peak is the right position. So in picture four, we move the point there.** "
           "Before we replace a point, it has to pass a shape check. The eye shape must be inside the range of the human labels. "
           "I checked %d repairs by eye, and %d of them are right."
           % (RP["eye_shown"], RP["eye_right"]))
PH_, COL_ = Inches(2.5), Inches(3.85)                      # four panels, two by two: each panel larger than in one row of four
for k, lab_ in enumerate([Z("1  Before: the model's eight points", "1  修复前：模型的 8 个点"),
                          Z("2  Heat map of the thrown point:\nhighest peak (red), second peak (blue)", "2  被甩走的点的热图：\n最高峰（红），第二个峰（蓝）"),
                          Z("3  The dashed box enlarged:\nthe second peak is on the pupil edge", "3  虚线框放大：\n第二个峰在瞳孔边缘上"),
                          Z("4  After: moved to the second peak (blue)\n§(first it has to pass a shape check)", "4  修复后：这个点移到了第二个峰（蓝）\n§（替换之前，先要通过形状检查）")]):
    cx, cy = L + COL_ * (k % 2), T + (PH_ + Inches(0.52)) * (k // 2)
    pic(s, "repair_panel_%d.jpg" % (k + 1), cx, cy, COL_ - Inches(0.12), PH_)
    tb = textbox(s, cx, cy + PH_, COL_ - Inches(0.12), Inches(0.5))
    for j, part in enumerate(lab_.split("\n")):
        p_ = tb.text_frame.paragraphs[0] if j == 0 else tb.text_frame.add_paragraph()
        p_.alignment = PP_ALIGN.CENTER
        if part.startswith("§"):                     # reminder for the speaker, red like the reminder numbers
            run(p_, part[1:], 12, RGBColor(0xC0, 0x39, 0x2B), bold=True)
        else:
            run(p_, part, 12, GRAY)
tl = L + COL_ * 2 + Inches(0.25)
lines(s, [Z("The model gives a heat map for each point. When a point is thrown, the second peak is often at the right place.",
            "模型对每个点给出一张热图。点被甩走时，第二个峰常常在正确的位置。"),
          R("A repair is accepted only if the eye shape is inside the range of the human labels. Otherwise nothing changes.",
            "只有眼睛形状落在人工标注的范围内才接受修复，否则不改。"),
          R("%d of %d wrong frames repaired. By eye, %d of %d repairs are right."
            % (RP["repaired_to_good"], RP["wrong_before"], RP["eye_right"], RP["eye_shown"]),
            "%d 张错帧修好 %d 张。人眼核对，%d 次修复里 %d 次是对的。"
            % (RP["wrong_before"], RP["repaired_to_good"], RP["eye_shown"], RP["eye_right"]))],
      tl, T + Inches(0.1), SW - tl - Inches(0.45), Inches(4.6), size=15, gap=10)
caption(s, Z("One wrong frame of video 10: the pupil-left point.", "视频 10 的一张错帧：瞳孔左点。"), tl, T + Inches(4.8), SW - tl - Inches(0.45))

# ═════════════════════════════════════════════════════════════════ 10 retrain
s = new(Z("Retrain on the video's own frames", "用这个视频自己的帧再训练"), fig="loop_training_set.png",
        cue="只说一件事：两种帧进训练集（没被标出的每 30 帧取 1、修好的），不加人工标注。",
        order="① 三类帧：蓝色从来没被标出；橙色修好并通过形状检查；第三类还被标出或者闭眼，不放 ② 蓝色每 30 帧取 1（相邻的帧很像，也不想冲淡人工标注），橙色也放 ③ 现在的训练集：原来的人工标注加上新加入的约 1,900 帧，再训练，不用新标注。",
        zh="修复之后，有三类帧。**蓝色的从来没有被标出。橙色的修好了，也通过了形状检查。**"
           "第三类是很小的一部分：仍然被标出，或者眼睛是闭着的。这些我们不放。"
           "蓝色的每 30 帧取 1 帧，因为相邻的帧几乎一样，放太多会冲淡人工标注。橙色的也放进去。"
           "所以现在训练集里有原来的人工标注，加上每个视频大约 %s 张新加入的模型的帧。然后再训练一次，没有新的人工标注。"
           % n0(model_frames),
        en="After the repair, we have three kinds of frames. **The blue ones have never been flagged. The orange ones have been repaired, and passed the shape check.** "
           "The third kind is a small part, still flagged or eye closed, and we leave them out. "
           "For the blue ones, we take every 30th frame, because nearby frames look almost the same, and too many would dilute the human labels. The orange ones all go in. "
           "So right now, the training set has the original human labels, and about %s newly added model frames per video. Then we train again, with no new human labels."
           % n0(model_frames))
fig_top(s, "loop_training_set.png", 3.45, [
    Z("Into training: every 30th frame that was never flagged, and the repaired frames that pass the shape check.",
      "进训练集的帧：没被标出的帧每 30 帧取 1，加上通过形状验收的修好的帧。"),
    Z("About %s frames of the video are added, with no new human label." % n0(model_frames),
      "每个视频加入约 %s 帧，不增加人工标注。" % n0(model_frames)),
    Z("One turn: about %d hours of computer time per video." % hours, "一圈：每个视频约 %d 小时机器时间。" % hours)])

# ═════════════════════════════════════════════════════════════════ 11 STAR which frames carry the gain
s = new(Z("Which frames carry the gain", "哪种帧起作用"), fig="training_sets.png", star=True,
        cue="（15 分钟版跳过）只放修好的帧就有效（%d → %d）；两种帧都有效，不用排名，两种都放。" % (TS["start"], TS["repaired_only"]),
        order="① 先回忆：进训练集的帧有两种（没被标出的、修好的）；问题：哪种在起作用 ② 4 个视频，136 帧人工标注，数错帧 ③ 灰柱：主动学习之后的平台点模型，48 ④ 只放修好的，15；只放没被标出的，17；两种都放，14 ⑤ 两种都放更低；两种都有效，所以两种都放。（这个实验是在定流程之前做的，有人问再说）",
        zh="先帮大家回忆一下：进入再训练的帧有两种，从没被标出的，和修好的。那么到底是哪一种在起作用？在四个视频上，我分别用每一种帧重新训练，然后在 %d 张人工标注的帧上数错帧。"
           "**灰柱是主动学习之后的平台点模型，有 %d 张错帧。**只放修好的帧，降到 %d。只放从没被标出的帧，是 %d。两种都放，更低，是 %d。"
           "所以两种帧都有效，我们两种都用。"
           % (TS["blind_frames"], TS["start"], TS["repaired_only"], TS["ordinary_only"], TS["both"]),
        en="Let me remind you: two kinds of frames go into retraining, the ones never flagged and the repaired ones. So which kind really helps? On four videos, I retrained with each kind, and counted the wrong frames on %d hand-labeled frames. "
           "**The gray bar is the plateau model after active learning, with %d wrong frames.** With only the repaired frames, it goes down to %d. With only the frames never flagged, it is %d. With both, it is even lower, %d. "
           "So both kinds help, and we use both."
           % (TS["blind_frames"], TS["start"], TS["repaired_only"], TS["ordinary_only"], TS["both"]))
fig_left(s, "training_sets.png", 8.3, 4.3, [
    Z("Four videos, %d blind frames. Repaired frames alone in training are effective: %d → %d wrong." % (TS["blind_frames"], TS["start"], TS["repaired_only"]),
      "四个视频，%d 张盲标帧。只放修好的帧进训练就有效：错帧 %d → %d。" % (TS["blind_frames"], TS["start"], TS["repaired_only"])),
    Z("Frames never flagged alone: %d. Both kinds: %d. Both kinds are effective, so we do not rank them." % (TS["ordinary_only"], TS["both"]),
      "只放没被标出的帧：%d。两种都放：%d。两种帧都有效，所以不排名。" % (TS["ordinary_only"], TS["both"])),
    R("In the pipeline both kinds go into the training set.", "流程里两种帧都放进训练集。")],
    cap=Z("Videos 1, 6, 8 and 15, 34 blind frames each, after one turn.", "视频 1、6、8、15，各 34 张盲标帧，一圈之后。"), top=0.1)
# a reminder for the speaker, on top of the figure (the figure file is not changed): how many frames were labeled by hand
_w0, _h0 = Image.open(os.path.join(FIG, "training_sets.png")).size
_sc = min(Inches(8.3) / _w0, Inches(4.3) / _h0)
_pw, _ph = int(_w0 * _sc), int(_h0 * _sc)
_fy = T + Inches(0.1) + int((Inches(4.3) - _ph) / 2)
tb = textbox(s, L + int(_pw * 0.37), _fy + int(_ph * 0.03), Inches(4.6), Inches(0.45))
run(tb.text_frame.paragraphs[0], "%d" % TS["blind_frames"], 22, RGBColor(0xC0, 0x39, 0x2B), bold=True)
run(tb.text_frame.paragraphs[0], Z(" (hand-labeled frames)", "（人工标注的帧）"), 15, RGBColor(0xC0, 0x39, 0x2B))

# ═════════════════════════════════════════════════════════════════ 12 result on all videos
s = new(Z("Result on all %d videos" % D["videos"], "全部 %d 个视频上的结果" % D["videos"]), fig="check_turn1.png",
        cue="主结果：%d → %d，%d 个视频变好；真值帧 %d → %d。" % (t1["wrong_before"], t1["wrong_after"], t1["videos_better"], LP["truth"][0], LP["truth"][1]),
        order="① 一圈之后，全部 19 个视频 ② 另外人工标了 629 帧来检查，主要从被标出的帧里抽，所以数字偏高 ③ 图：灰色是主动学习之后，粉色是一圈之后 ④ 没有一个视频变差，266 → 88，去掉约三分之二。（真值帧 23 → 8 在页面上，不用念）",
        zh="这是一圈之后的结果，全部 %d 个视频。为了检查，我另外人工标了 %d 帧。大部分是从被标出的帧里抽的，所以数字看起来偏高。"
           "**灰柱是主动学习之后的模型，粉柱是一圈之后。**可以看到，几乎每个视频的错帧都变少了，没有一个视频的错帧变多。"
           "一共从 %d 降到 %d。所以一圈去掉了大约三分之二的错帧，没有新的标注。"
           % (D["videos"], t1["frames"], t1["wrong_before"], t1["wrong_after"]),
        en="This is the result after one turn, on all %d videos. To check it, I labeled %d new frames by hand. "
           "Most of them were selected from the flagged frames, so the numbers look high. "
           "**The gray bar is the model after active learning, and the pink bar is after one turn.** "
           "The wrong frames go down in almost every video, and no video has more than before. "
           "In total, they go from %d down to %d. So one turn removes about two thirds of the wrong frames, with no new labels."
           % (D["videos"], t1["frames"], t1["wrong_before"], t1["wrong_after"]))
fig_top(s, "check_turn1.png", 4.5, [
    R("%d check frames labeled by hand, drawn mostly from flagged frames: wrong frames %d → %d." % (t1["frames"], t1["wrong_before"], t1["wrong_after"]),
      "%d 张人工标注的检验帧，主要从被标出的帧里抽：错帧 %d → %d。" % (t1["frames"], t1["wrong_before"], t1["wrong_after"])),
    R("%d of %d videos have fewer wrong frames, none has more." % (t1["videos_better"], D["videos"]),
      "%d 个视频里 %d 个错帧变少，没有变多的。" % (D["videos"], t1["videos_better"])),
    Z("On the %s truth frames: %d wrong before, %d after." % (n0(WR["truth_frames"]), LP["truth"][0], LP["truth"][1]),
      "在 %s 张真值帧上：之前 %d 张错，之后 %d 张。" % (n0(WR["truth_frames"]), LP["truth"][0], LP["truth"][1]))],
    cap=Z("Same numbers as the figure on the project page. %d to %d check frames per video." % tuple(LP["check_frames_per_video"]),
          "和项目网页上的图是同一组数字。每个视频 %d 到 %d 张检验帧。" % tuple(LP["check_frames_per_video"])), size=14, gap=5)
# a reminder for the speaker, above the figure (the figure file is not changed)
RED12 = RGBColor(0xC0, 0x39, 0x2B)
tb = textbox(s, L + Inches(0.7), T - Inches(0.24), Inches(8.0), Inches(0.42))
p12 = tb.text_frame.paragraphs[0]
run(p12, "%d" % t1["frames"], 20, RED12, bold=True)
run(p12, Z(" (human labels, mostly flagged frames): ", "（人工标注，大部分是被标出的帧）："), 13, RED12)
run(p12, "%d → %d" % (t1["wrong_before"], t1["wrong_after"]), 20, RED12, bold=True)

# ═════════════════════════════════════════════════════════════════ 13 how many frames are still wrong
s = new(Z("How many frames are still wrong", "还有多少帧是错的"), fig="wrong_share_layers.png",
        cue="先说思路（分层 → 数错帧 → 加权），再说实验跑了三圈；视频 %d：%.1f%% → %.1f%%；上限还有约 6%%。" % (LY["video"], LY["plateau_pct"], LY["loop_pct"]),
        order="① 标题的问题：整段视频还有多少帧是错的 ② 不能每一帧都标；思路：分层 → 数每层的错帧 → 按大小加权 ③ 实验：修复跑了三圈只是测试，后面会讲一圈就够，所以最后的流程只留一圈；fitting 和 PCA 共跑 4 次（修复前 + 每圈之后），按被标出几次分五层 ④ 左图：每层占视频多少，最下面 87% 从来没被标出 ⑤ 右图：抽查的帧里有多少是错的，灰色是之前，粉色是一圈之后 ⑥ 错帧在最上面，最下面没有，所以 fitting 和 PCA 找错帧找得好 ⑦ 加权之后：3.2% → 1.2% ⑧ 这是估计，上限约 6%。",
        zh="但是整段视频里，还有多少帧是错的？我们不可能把每一帧都标一遍。"
           "我的想法是把帧分层，数每一层里有多少错帧，再按每层的大小加权。"
           "修复我们一共跑了三圈，作为测试。后面我会讲到一圈就够，所以最后的流程里只保留一圈。"
           "所以 fitting 和 PCA 一共跑了四次：修复之前一次，每一圈之后各一次。"
           "按每一帧被标出过几次，分成五层。"
           "**这两张图以视频 %d 为例。蓝柱是每一层有多大。大部分的帧，%d%%，从来没被标出，在最下面。**"
           "**右图是抽查的帧里有多少是错的。灰色是修复之前，粉色是一圈之后。**"
           "错帧大多在最上面一层，也就是四次都被标出的帧。最下面这一层，一帧错的都没找到。所以 fitting 和 PCA 找错帧找得很好。"
           "加权之后，整段视频一圈之后从 %.1f%% 降到 %.1f%%。"
           "这是抽样估计出来的，所以真实的数字可能更高。上限大约是 %d%%。"
           % (LY["video"], round(ly["E"]["share_pct"]), LY["plateau_pct"], LY["loop_pct"], round(LY["loop_hi"])),
        en="But how many frames are still wrong in the whole video? We cannot label every frame. "
           "My idea is to split the frames into layers, count the wrong frames in each layer, and weight them by size. "
           "We ran the repair for three turns as a test. Later, I will show that one turn is enough, so we keep only one turn in the final pipeline. "
           "Fitting and PCA run four times, before the repair and after each turn. "
           "That gives five layers, by how often a frame was flagged. "
           "**These graphs take video %d as an example. The blue bars show how big each layer is. Most of the frames, %d percent, were never flagged by fitting or PCA.** "
           "**The right graph shows how many of the checked frames are wrong. Gray is before the repair, pink is after one turn.** "
           "Most of the wrong frames are in the top layer, flagged all four times. In the bottom layer, we found none. So fitting and PCA work well in finding wrong frames. "
           "After weighting, one turn takes the video from %.1f percent to %.1f percent. "
           "This is an estimate from a sample, so the real number can be higher, up to %d percent."
           % (LY["video"], round(ly["E"]["share_pct"]), LY["plateau_pct"], LY["loop_pct"], round(LY["loop_hi"])))
fig_top(s, "wrong_share_layers.png", 3.85, [
    Z("Every frame goes into one of five layers; a sample of each layer is labeled by hand (%d frames here)." % LY["checked_total"],
      "每一帧分到五层之一；每层取一些帧人工标注（这里共 %d 帧）。" % LY["checked_total"]),
    R("Video %d, wrong frames in the whole video: %.1f%% at the plateau, %.1f%% after one turn of the loop." % (LY["video"], LY["plateau_pct"], LY["loop_pct"]),
      "视频 %d，整段视频的错帧：平台点 %.1f%%，循环一圈之后 %.1f%%。" % (LY["video"], LY["plateau_pct"], LY["loop_pct"])),
    R("Only %d frames of the stable layer are checked, so the 95%% upper limit is still %.1f%%." % (ly["E"]["checked"], LY["loop_hi"]),
      "稳定层只查了 %d 帧，所以 95%% 上限仍是 %.1f%%。" % (ly["E"]["checked"], LY["loop_hi"]))],
    cap=Z("Video %d. Flagged = flagged by fitting or PCA, before the loop or after turn 1, 2 or 3." % LY["video"],
          "视频 %d。被标出 = 被 fitting 或 PCA 标出，循环前或第 1、2、3 圈之后。" % LY["video"]))

# ═════════════════════════════════════════════════════════════════ 14 more turns (1): wrong frames
s = new(Z("Do more turns help? (1) Wrong frames", "多跑几圈有没有用？（1）错帧"), fig="talk_noal_layers.png",
        cue="只说一件事：不管从哪里开始，第一圈都让错帧变少，再多跑没有明显变少。图：每个视频左边一组是 20 帧直接循环，右边一组是主动学习再循环。",
        order="① 先理逻辑：已经会估计整段视频的错帧 → 用同样的方法看更多视频 → 同时回答：多跑几圈有没有用？两个方面：第一是整段视频里的错帧还在不在继续减少（这一页），第二是普通帧变没变差（下一页）② 图：四个视频，纵轴和上一页一样 ③ 先讲左边一组：深灰是只标 20 帧（不做主动学习），彩色是修复 1、2、3 圈（最左边浅灰是没有标注，不用念）④ 再讲右边一组：黑色是主动学习之后，斜线是同样的三圈 ⑤ 第一圈都降，第二、三圈变化很小 ⑥ 一圈就够。（19 个视频的噪声范围在页面上，有人问再说）",
        zh="现在我们知道怎么估计整段视频里的错帧了。所以我们用同样的方法看更多的视频。同时也想回答一个问题：修复多跑几圈有没有用？我们从两个方面看。第一，先看整段视频里的错帧，还在继续减少吗？第二，下一页再看普通帧，它们是变差了，还是保持不变？"
           "**这张图是四个视频，纵轴和上一页一样。**每个视频有两组柱子。"
           "**左边一组，从只标 20 帧的模型开始，也就是深灰色的柱子，不做主动学习。彩色的柱子是修复一圈、两圈、三圈之后。"
           "右边一组，从主动学习之后的模型开始，也就是黑色的柱子。斜线的柱子是同样的三圈。**"
           "第一圈之后，两组的错帧在四个视频上都变少了。第二圈、第三圈的变化很小。所以一圈就够。",
        en="Now we know how to estimate the wrong frames in a whole video. So let's use the same method on more videos. We also want to answer one question: do more turns of the repair help? We look at it from two sides. First, we look at the wrong frames in the whole video. Do they keep going down? Second, on the next slide, we look at the normal frames. Do they get worse, or stay the same? "
           "**This graph shows four videos. The y-axis is the same as on the last slide.** "
           "**On the left, we start from the model with only 20 labels, the dark gray bar, without active learning. The coloured bars are after one, two and three turns of the repair. "
           "On the right, we start from the model after active learning, the black bar. The hatched bars are the same three turns.** "
           "After the first turn, the wrong frames go down in all four videos, in both groups. In turn 2 and turn 3, they only change a little. So one turn is enough.")
fig_top(s, "talk_noal_layers.png", 4.85, [
    Z("Left group: 20 labels only (dark grey), then the loop directly (solid). Right group: after active learning (black), then the loop (hatched).",
      "左边一组：只标 20 帧（深灰），直接循环（实心）。右边一组：主动学习之后（黑），再循环（斜线）。"),
    R("Turn 1 lowers the wrong frames in both groups, on all %d videos. Turns 2 and 3: no clear further change." % len(VID),
      "第 1 圈让两组的错帧都变少，%d 个视频都是。第 2、3 圈没有明显再变少。" % len(VID)),
    Z("All %d videos: the second turn changes the wrong check frames from %d to %d of %d, inside the random-seed noise (about %d frames)."
      % (D["videos"], t2["wrong_before"], t2["wrong_after"], t2["frames"], round(LP["seed_band_turn2"])),
      "全部 %d 个视频：第二圈让 %d 张检验帧里的错帧 %d → %d，在随机种子的噪声范围内（约 %d 帧）。"
      % (D["videos"], t2["frames"], t2["wrong_before"], t2["wrong_after"], round(LP["seed_band_turn2"])))], size=13, gap=5)

# ═════════════════════════════════════════════════════════════════ 15 STAR more turns (2): normal frames
tme, m31 = LP["truth_median_error_pct"], LP["median_error_turn3_vs_turn1"]
s = new(Z("Do more turns help? (2) Normal frames", "多跑几圈有没有用？（2）普通帧"), fig="talk_noal_median.png", star=True,
        cue="（15 分钟版跳过）两件事：第一圈不伤普通帧，再多跑误差慢慢变大；标注和修复是互补的。",
        order="① 第二个方面：普通帧（变差了还是不变）② 纵轴换成真值帧上的中位误差，柱子和上一页一样 ③ 比较深灰和黑色：20 帧的模型和平台点模型接近，但没那么准，和前面的结果一致（大部分视频 40 帧以内到平台点；具体数字屏幕上有，不念）④ 第一圈变化很小，之后慢慢变高，所以只用一圈 ⑤ 结论：标注让点准，修复去掉错帧。",
        zh="现在看第二个方面：普通帧。"
           "**这里的纵轴是真值帧上的中位误差，真值帧绝大部分都是普通帧。**柱子和上一页一样。"
           "**先比较深灰色和黑色两根柱子。**20 帧的模型和平台点模型很接近，但没那么准。这和前面的结果一致：大部分视频 40 帧以内就到平台点。"
           "**再看每一圈。**第一圈之后，误差变化很小。第二圈、第三圈之后，两组的误差都慢慢变高。这也是我们只用一圈的原因。"
           "所以这两部分是互补的：主动学习让点更准，修复去掉错帧。",
        en="Now the second side: the normal frames. "
           "**The y-axis here is the median error on the truth frames, and almost all of them are normal frames.** The bars are the same as on the last slide. "
           "**First, compare the dark gray bar and the black bar.** The 20-label model is close to the plateau model, but a little less accurate. So it is consistent with the earlier result. Most videos reach the plateau within 40 labels. "
           "**Then look at the turns.** After turn 1, the error changes only a little. After turn 2 and turn 3, it slowly goes up, in both groups. That's also why we use only one turn. "
           "So the two parts work together: active learning makes the points accurate, and the repair removes the wrong frames.")
# the axis label is written horizontally beside the figure (the figure copy has no vertical label), "truth frames" in its own colour
ACC_ = RGBColor(0xC0, 0x39, 0x2B)
x, y, pw, ph = pic(s, "talk_noal_median.png", L + Inches(1.95), T, W - Inches(1.95), Inches(4.35), align="left")
tb = textbox(s, L - Inches(0.1), y + int(ph * 0.43) - Inches(0.62), Inches(2.05), Inches(1.3))
tb.text_frame.word_wrap = False
for k_, (t_, sz_, c_, b_, i_) in enumerate([(Z("median error on the", "中位误差，在"), 13, NAVY, True, False), (Z("truth frames", "真值帧上"), 15, ACC_, True, False),
                                            (Z("(mostly normal frames)", "（绝大部分是普通帧）"), 12, ACC_, False, True), (Z("% of the eye width", "眼宽的 %"), 12, GRAY, False, False)]):
    p_ = tb.text_frame.paragraphs[0] if k_ == 0 else tb.text_frame.add_paragraph()
    p_.alignment = PP_ALIGN.RIGHT
    run(p_, t_, sz_, c_, bold=b_, italic=i_)
y = y + ph + Inches(0.05)
caption(s, Z("Same four videos and bars as the last slide. Black = plateau model; hatched = the loop after it; dark grey = 20 labels; solid = the loop after that (pink, purple, brown = turns 1, 2, 3).",
             "和上一页是同样的四个视频和柱子。黑 = 平台点模型；斜线 = 之后的循环；深灰 = 20 帧；实心 = 之后的循环（粉、紫、棕 = 第 1、2、3 圈）。"), L, y, W)
y += Inches(0.36)
lines(s, [
    Z("20-label model (dark grey) and plateau model (black): close, but less accurate: %.2f to %.2f points of the eye width higher on these %d videos."
      % (WV["median_error_gap20_min"], WV["median_error_gap20_max"], len(VID)),
      "20 帧的模型（深灰）和平台点模型（黑）：很接近，但没那么准：这 %d 个视频上高出眼宽的 %.2f 到 %.2f 个百分点。"
      % (len(VID), WV["median_error_gap20_min"], WV["median_error_gap20_max"])),
    Z("The turns: turn 1 does not change the median error; then it slowly rises: %.2f → %.2f → %.2f%% of the eye width after turns 1, 2, 3 (mean of the %d videos; %.2f%% before the loop)."
      % (tme[1], tme[2], tme[3], D["videos"], tme[0]),
      "每一圈：第 1 圈之后中位误差基本不变，之后慢慢变大：第 1、2、3 圈之后是眼宽的 %.2f → %.2f → %.2f%%（%d 个视频平均；循环之前 %.2f%%）。"
      % (tme[1], tme[2], tme[3], D["videos"], tme[0])),
    Z("§The two parts work together: labels make the points accurate, the repair removes the wrong frames.",
      "§两部分互补：标注让点更准，修复去掉错帧。")], L, y, W, SH - y - Inches(0.1), size=13, gap=5)

# ═════════════════════════════════════════════════════════════════ 16 what you get
s = new(Z("Analyzing the model output, frame by frame", "用模型的输出逐帧分析"), fig="page_eyets_video16.jpg",
        cue="只说一件事：用循环一圈之后的模型输出，逐帧分析四个量；眨眼的时候四条曲线一起变。图：视频 16 整段，四行。",
        order="① 用模型的输出来分析：四条曲线 = 四个信号 ② 瞳孔面积：四个点算出来，中位误差 5.1% ③ 睁眼高度：低于眼宽的 35% 算没睁开，每只小鼠一样，91% 判对 ④ 指着第 2 行往下的尖刺：眨眼，另外三条也在变，对得上 ⑤ 每一帧，不平滑。（仍被标出的帧带标记：屏幕上有，不念）",
        zh="现在可以用模型的输出来分析眼睛。**这是视频 %d 整段 %d 分钟的四个信号：瞳孔面积、睁眼高度、最低置信度、瞳孔位置。**"
           "瞳孔面积由四个瞳孔点算出来。在测试帧上，中位误差是 %.1f%%。"
           "睁眼高度是上下眼睑点之间的距离。低于眼宽的 %d%%，就算眼睛没有睁开。每只小鼠用的都是同一个数，在我用眼睛判断过的帧上，%d%% 是对的。"
           "**看睁眼高度这些往下的尖刺，这就是眨眼。**同一时刻，另外三条曲线也在变。"
           "我们分析每一帧，不做平滑。"
           % (TC["video"], minutes, AR["four_pct"], BR["ratio_pct"], BR["accuracy_pct"]),
        en="Now we can use the model output to analyze the eye. **These are four signals of video %d, all %d minutes: the pupil area, the eye opening, the lowest confidence, and the pupil position.** "
           "The pupil area is calculated from the four pupil points. On the test frames, the median error is %.1f percent. "
           "The eye opening is the distance between the top and the bottom eyelid points. If it is below %d percent of the eye width, we say the eye is not open. "
           "We use the same number for every mouse, and it is right on %d percent of the frames I judged by eye. "
           "**Now look at these dips in the eye opening. These are blinks.** The other three traces change at the same points. "
           "We analyze every frame, with no smoothing."
           % (TC["video"], minutes, AR["four_pct"], BR["ratio_pct"], BR["accuracy_pct"]))
x, y, pw, ph = pic(s, "page_eyets_video16.jpg", L + Inches(2.3), T, W - Inches(2.3), Inches(4.75), align="left")
ACC16 = RGBColor(0xC0, 0x39, 0x2B)
NOTES16 = {0.14: [Z("(four-point method)", "（四点法）"), Z("(median error %.1f%%)" % AR["four_pct"], "（中位误差 %.1f%%）" % AR["four_pct"])],
           0.61: [Z("(in each frame: the confidence of", "（每一帧里：置信度最低的"), Z("the least confident of the 8 points)", "那个点的置信度，共 8 个点）")],
           0.37: [Z("(< %d%% of the eye width: not open)" % BR["ratio_pct"], "（< 眼宽的 %d%%：没睁开）" % BR["ratio_pct"]),
                  Z("(%d%% right \u2713)" % BR["accuracy_pct"], "（%d%% 判对 \u2713）" % BR["accuracy_pct"])]}
for yf, lab_ in ((0.14, Z("pupil area", "瞳孔面积")), (0.37, Z("eye opening", "睁眼高度")),
                 (0.61, Z("lowest confidence", "最低置信度")), (0.845, Z("pupil position", "瞳孔位置"))):
    tb = textbox(s, L - Inches(0.4), y + int(ph * yf) - Inches(0.19), Inches(2.65), Inches(0.35))
    tb.text_frame.word_wrap = False
    tb.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    run(tb.text_frame.paragraphs[0], lab_, 14, NAVY, bold=True)
    for note_ in NOTES16.get(yf, []):                   # what to say about this row, in brackets under its name
        p_ = tb.text_frame.add_paragraph(); p_.alignment = PP_ALIGN.RIGHT
        run(p_, note_, 11, ACC16)
caption(s, Z("Video %d, every frame of the %d minutes, model after one turn of the loop. x: time (s)." % (TC["video"], minutes),
             "视频 %d，%d 分钟里的每一帧，循环一圈之后的模型。横轴：时间（秒）。" % (TC["video"], minutes)), L + Inches(2.3), y + ph + Inches(0.02), Inches(9))
lines(s, [
    R("Pupil area from the four pupil points: median error %.1f%% on %d test frames." % (AR["four_pct"], AR["frames"]),
      "瞳孔面积由四个瞳孔点算出：%d 张测试帧上中位误差 %.1f%%。" % (AR["frames"], AR["four_pct"])),
    R("Eye open or not, frame by frame. Threshold: %d%% of the eye width, the same for every mouse. Right on %d%% of %d frames judged by eye."
      % (BR["ratio_pct"], BR["accuracy_pct"], BR["frames"]),
      "逐帧判断眼睛睁没睁开。阈值：眼宽的 %d%%，每只小鼠一样。在 %d 张人眼判断过的帧上，判对 %d%%。" % (BR["ratio_pct"], BR["frames"], BR["accuracy_pct"])),
    R("Raw traces: every frame, no smoothing. Frames still flagged keep a flag.",
      "原始曲线：每一帧，不平滑。仍被标出的帧带标记。")], L, y + ph + Inches(0.3), W, Inches(0.8), size=13, gap=1)

# ═════════════════════════════════════════════════════════════════ 17 summary
s = new(Z("Summary, open questions and next steps", "总结、未解决的问题和下一步"),
        cue="三点总结，两个问题，三个下一步。最后说 Thank you。",
        order="左栏讲三点：① 主动学习：40 帧以内 ② 自动修复：一圈之后还有 0.3% 到 2.9% ③ 模型输出：四个信号（文献那一条屏幕上有，不念）。右栏上面两个问题：④ 闭眼的帧没有修 ⑤ 怎么用很少的标注准确估计：现在一两张错帧影响就很大。右栏下面三个下一步：⑥ 多个候选位置，受 DeepFly3D 启发（我们现在只取第二个峰）；初步测试已经有改进 ⑦ Kaiwen 提出的：换几种骨干网络投票，ensemble，可能进一步改进 ⑧ 我刚想到的，还没测试：主动学习和修复现在是分开的两步，放进同一个循环（标 20 帧 → 修复一圈 → 重复），每一轮都有新标注，错帧可能进一步下降，普通帧也可能保持准确。最后说 Thank you。",
        zh="总结一下，一共三点。第一，主动学习。一个新视频只需要标 40 帧以内。"
           "第二，自动修复。在我们查过的四个视频上，一圈之后还有 %.1f%% 到 %.1f%% 的帧是错的。"
           "第三，模型输出。每一帧都能得到四个信号。"
           "还有两个没解决的问题。第一，闭眼的帧没有被修复。"
           "第二，怎么用很少的标注，准确地估计整段视频里有多少错帧？现在一两张错帧就能让结果变很多。"
           "下一步我有三个想法。第一个是受一篇文章 DeepFly3D 的启发。他们取好几个候选位置。"
           "我们现在只取第二个峰，所以可以扩大候选的范围，比如第三峰，或者用眼睛的形状推出来的位置。"
           "我们的初步测试已经看到了改进。"
           "第二个想法是 Kaiwen 提出的。训练几种不同的骨干网络，让它们投票，也就是 ensemble（集成）。这可能带来进一步的改进。"
           "第三个是我刚想到的，还没有测试。现在主动学习和修复是分开的两步。我们可以把它们放进同一个循环：标 20 帧，跑一圈修复，然后重复。"
           "每一轮都有新的标注，错帧可能会进一步下降。普通帧也可能保持准确。谢谢大家，欢迎提问。"
           % (after_lo, after_hi),
        en="To sum up, I have three points. First, active learning. We only need to label up to 40 frames for a new video. "
           "Second, the automatic repair. On the four videos we checked, after one turn, %.1f to %.1f percent of frames are still wrong. "
           "And third, the model output. We get four signals in every frame. "
           "We have two open questions. First, the closed-eye frames are not repaired. "
           "Second, how can we estimate the wrong frames in a whole video accurately, with few labels? Right now, one or two wrong frames can change the result a lot. "
           "For next steps, I have three ideas. The first one is inspired by a paper, DeepFly3D. They take several candidate positions. "
           "We only take the second peak, so we can enlarge our candidate set: for example, the third peak, or a position predicted from the eye shape. "
           "Our first test has already shown an improvement. "
           "The second idea was suggested by Kaiwen. We train different backbones and let them vote, as an ensemble. It may allow further improvement. "
           "The third one is an idea I just came up with, and it is not tested yet. Now active learning and the repair are two separate steps. "
           "We could put them into one loop: label 20 frames, run one turn of the repair, and repeat. "
           "With new labels in every round, the wrong frames may go down further. And it may keep the normal frames accurate. "
           "Thank you. I'm happy to take questions."
           % (after_lo, after_hi))


def part(s_, title, items, l, t, w, h, gap=0.36, size=16, color=NAVY):
    tb_ = textbox(s_, l, t, w, Inches(0.35)); run(tb_.text_frame.paragraphs[0], title, size + 1, color, bold=True)
    lines(s_, items, l, t + Inches(gap), w, h, size=size, gap=5)


def column(s_, title, l, t, w):
    tb_ = textbox(s_, l, t, w, Inches(0.4)); run(tb_.text_frame.paragraphs[0], title, 20, NAVY, bold=True)


CW = Inches(6.05); R0 = L + CW + Inches(0.45); RW = SW - R0 - Inches(0.5)
BLUE_ = RGBColor(0x4E, 0x79, 0xA7)
column(s, Z("Summary", "总结"), L, T, CW)
part(s, Z("Active learning", "主动学习"),
     [Z("Labels: 20 to 40 per new video (%d of %d videos)." % (LB["videos_le_40"], D["videos"]), "标注：每个新视频 20 到 40 帧（%d 个视频里 %d 个）。" % (D["videos"], LB["videos_le_40"]))],
     L, T + Inches(0.5), CW, Inches(0.5), color=BLUE_)
part(s, Z("Automatic repair", "自动修复"),
     [Z("Find: fitting and PCA find all %d known wrong frames and flag %.1f%% of all frames." % (WR["wrong_frames"], FD["either"]["flagged_pct"]),
        "找帧：fitting 和 PCA 找出全部 %d 张已知错帧，标出全部帧的 %.1f%%。" % (WR["wrong_frames"], FD["either"]["flagged_pct"])),
      Z("Repair and one turn of retraining: wrong check frames %d → %d, with no new labels." % (t1["wrong_before"], t1["wrong_after"]),
        "修复加一圈再训练：检验帧里的错帧 %d → %d，不增加标注。" % (t1["wrong_before"], t1["wrong_after"])),
      Z("Whole video: %.1f to %.1f%% of frames still wrong after one turn (4 videos checked)." % (after_lo, after_hi),
        "整段视频：一圈之后还有 %.1f%% 到 %.1f%% 的帧是错的（查了 4 个视频）。" % (after_lo, after_hi))],
     L, T + Inches(1.45), CW, Inches(2.2), color=BLUE_)
part(s, Z("Model output", "模型输出"),
     [Z("Pupil area, eye opening, confidence, position.", "每一帧：瞳孔面积、睁眼高度、置信度、位置。")],
     L, T + Inches(3.8), CW, Inches(0.5), color=BLUE_)
part(s, Z("Related work", "相近的工作"),
     [Z("About 100 papers: each step builds on a known method. This combination, and a comparison of active learning with automatic repair, we did not find elsewhere.",
        "查了约 100 篇论文：每一步的方法原理之前都出现过；但这样的组合，以及主动学习和自动修复的对比实验，没有找到。")],
     L, T + Inches(4.55), CW, Inches(0.95), color=BLUE_)
column(s, Z("Open questions", "未解决的问题"), R0, T, RW)
lines(s, [Z("Closed-eye frames are not repaired.", "闭眼的帧没有修。"),
          Z("How to estimate the wrong frames of a whole video accurately, with few labels? Now one or two wrong frames can change the result a lot.", "怎么用很少的标注，准确估计整段视频的错帧？现在一两张错帧就能让结果变很多。")],
      R0, T + Inches(0.5), RW, Inches(1.4), size=16, gap=5)
column(s, Z("Next steps", "下一步"), R0, T + Inches(2.05), RW)
lines(s, [Z("In the repair step: not only the second peak, but several candidate positions (third peak, eye shape), inspired by DeepFly3D. First test, without the eye shape: wrong frames after repair %d → %d." % (CP["wrong_second_peak"], CP["wrong_image_based"]),
            "修复这一步：不只试第二峰，而是多个候选位置（第三峰、眼睛形状），受 DeepFly3D 启发。初步测试（不含眼睛形状）：修复后的错帧 %d → %d。" % (CP["wrong_second_peak"], CP["wrong_image_based"])),
          Z("Train different backbones and let them vote (an ensemble): may allow further improvement.", "训练几种不同的骨干网络，让它们投票（ensemble）：可能进一步改进。"),
          Z("Put active learning and the repair into one loop: label 20 frames, run one turn of the repair, repeat. Not tested yet.",
            "把主动学习和修复放进同一个循环：标 20 帧，跑一圈修复，然后重复。还没有测试。")],
      R0, T + Inches(2.55), RW, Inches(2.6), size=16, gap=5)
N_MAIN = n_slide
MAIN_EN = [EN_OF.get(x["title"], x["title"]) for x in speech]
MAIN_TTL = [x["title"] for x in speech]         # in the language of the deck
# the main slides carry no boxes (Kaiwen, 2026-12-21): the page number of a main slide is the way to its backup slides. With one backup
# slide it jumps there; with several it jumps to a list of that slide's own backup slides (own_list, at the end of the deck).
# This index lists the questions of every main slide; the lists link to it.
IDX = new(Z("Backup: index", "备用：目录"), backup=True, en="Index of the backup slides.", zh="备用页目录。")


# ═════════════════════════════════════════════════════════════════ backup
BACKUPS = {}                                    # English title -> slide, for the jump buttons


def backup(ttl_en, ttl_zh, fig, items, h=4.6, note_en="", note_zh="", cap=None, left=None):
    s_ = new(Z("Backup: " + ttl_en, "备用：" + ttl_zh), fig=fig, backup=True, en=note_en, zh=note_zh)
    if fig and left:
        fig_left(s_, fig, left[0], left[1], items, cap=cap, size=16)
    elif fig:
        fig_top(s_, fig, h, items, cap=cap, size=16)
    BACKUPS[ttl_en] = s_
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
backup("how each point is defined", "每个点怎么定义", "point_definitions.png",
       [Z("Pupil: an ellipse. The four points are the ends of its two axes; hidden parts are completed with the ellipse.",
      "瞳孔：当成椭圆，四个点是两条轴的端点；被挡住的部分按椭圆补全。"),
    Z("Corners: where the upper and lower eyelid margins cross, on the outer side of the shadow and of the reflections.",
      "眼角：上、下眼睑边缘的交点，取阴影和反光的外侧。"),
    Z("Eyelid points: midpoints of the margins. Corner-to-corner distance = eye width, the unit of most errors and thresholds.",
      "眼睑点：眼睑边缘的中点。两个眼角的距离 = 眼宽，大部分误差和阈值以它为单位。"),
        Z("A point that cannot be judged is left blank.", "无法判断的点留空，不标。")],
       h=3.75, note_en="So how do we define each point? **On the left, the pupil is an ellipse.** The four red points are the ends of its two axes. "
           "Sometimes the lid or the fur hides the top. Then we complete the ellipse, and still mark its top. "
           "**On the right are the four blue points.** The eyelid top and bottom are the midpoints of the two lid margins. "
           "The corners are where the two margins cross. We take the outer side of the shadow and the outer side of the reflections, "
           "because we think both are still part of the eye. The distance between the two corners is the eye width. "
           "We use it as the unit for most errors and thresholds, so the same method can carry over to other videos and mice.",
       note_zh="每个点怎么定义？**左边，瞳孔是一个椭圆。**四个红点是它两条轴的端点。有时候眼睑或毛挡住了最上面，我们就把椭圆补全，仍然标它的最高点。"
           "**右边是四个蓝点。**上、下眼睑点是两条眼睑边缘的中点。眼角是两条边缘相交的地方。"
           "我们取阴影的外侧和反光的外侧，因为我们认为这两处仍然是眼睛的一部分。"
           "两个眼角之间的距离就是眼宽。大部分误差和阈值用它做单位，这样同一套方法可以用到其他视频和小鼠上。")
EX = st["error_example"]
backup("how the error is computed", "误差怎么算的", "error_example.png",
       [Z("Frames: the video's %d test frames, labeled by hand, never used in training. Example: video %d at its plateau."
          % (EX["test_frames"], EX["video"]),
          "用的帧：这个视频的 %d 张测试帧，人工标注，从不进训练。例子：视频 %d，平台点的模型。" % (EX["test_frames"], EX["video"])),
        Z("One point: the distance in pixels between the model and the human label. One frame: the root mean square of the distances of its labeled points (at most %d)."
          % EX["points"],
          "一个点：模型的位置和人工标注之间的距离（像素）。一帧：这一帧里已标注的点（最多 %d 个）距离的均方根。" % EX["points"]),
        Z("One video, one model: the median over the test frames. This is the y-axis of the main slide.",
          "一个视频、一个模型：测试帧的中位数。这就是正片的纵坐标。")],
       h=4.0, note_en="The error is in pixels. For one point, it is the distance between the model and the human label. "
                       "For one frame, we take the root mean square of the eight distances. "
                       "For one video, we take the median over its 50 test frames, so a few frames that are far off do not change the number.",
       note_zh="误差的单位是像素。一个点的误差，是模型的位置和人工标注之间的距离。一帧的误差，是 8 个距离的均方根。"
               "一个视频的误差，是它 50 张测试帧的中位数，所以少数几张偏得很远的帧不会改变这个数。")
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
DG = st["disagree"]
backup("how the finders were chosen (1), all signals", "两种找法怎么选出来的（1）：全部信号", "backup_fig_finders_all_signals.png",
       [Z("Each signal's threshold is set to just find all %d wrong frames. The bar: right frames flagged by mistake; further left is better." % WR["wrong_frames"],
          "每种信号的阈值都调到刚好找出全部 %d 张错帧。柱子：误标的对帧比例，越靠左越好。" % WR["wrong_frames"]),
        Z("First: of the three DeepLabCut signals (jump, low confidence, fitting), fitting is by far the best. Then: the PCA is as good.",
          "先比 DeepLabCut 自带的三种（jump、低置信度、fitting），fitting 明显最好。之后发现 PCA 一样好。")],
       h=4.4, note_en="We first compared the signals in DeepLabCut: jump, low confidence and fitting. Fitting was clearly the best. "
                      "Then we tried a PCA of the eye shape, and it works just as well. The other good ones are a trained detector and combinations, which are more complex.",
       note_zh="我们先比了 DeepLabCut 自带的信号：jump、低置信度和 fitting，fitting 明显最好。后来试了眼睛形状的 PCA，效果一样好。另外两种好的是专门训练的检测器和几种信号的组合，都更复杂。")
backup("how the finders were chosen (2), why both", "两种找法怎么选出来的（2）：为什么两种都用", "backup_fig_finder_disagreement.png",
       [Z("Frames that only one of them flags, judged by eye without knowing which one: %d of %d (PCA only) and %d of %d (fitting only) are actually wrong."
          % (DG["pca_only"]["wrong"], DG["pca_only"]["judged"], DG["fit_only"]["wrong"], DG["fit_only"]["judged"]),
          "只被其中一种标出的帧，不知道是哪种标的，用眼判断：只有 PCA 标出的 %d 帧里 %d 帧真错，只有 fitting 标出的 %d 帧里 %d 帧真错。"
          % (DG["pca_only"]["judged"], DG["pca_only"]["wrong"], DG["fit_only"]["judged"], DG["fit_only"]["wrong"])),
        Z("Estimate for all videos: fitting alone misses about %s wrong frames, the PCA alone about %s. So we take the union."
          % (n0(DG["pca_only"]["est_wrong_all_videos"]), n0(DG["fit_only"]["est_wrong_all_videos"])),
          "按全部视频估计：只用 fitting 漏掉约 %s 张错帧，只用 PCA 漏掉约 %s 张。所以取并集。"
          % (n0(DG["pca_only"]["est_wrong_all_videos"]), n0(DG["fit_only"]["est_wrong_all_videos"]))),
        Z("Cost of the union: %.1f%% of all frames flagged (fitting + PCA), against %.1f%% (fitting) and %.1f%% (PCA)."
          % (FD["either"]["flagged_pct"], FD["fit"]["flagged_pct"], FD["pca"]["flagged_pct"]),
          "并集的代价：标出全部帧的 %.1f%%（fitting + PCA），单用是 %.1f%%（fitting）和 %.1f%%（PCA）。"
          % (FD["either"]["flagged_pct"], FD["fit"]["flagged_pct"], FD["pca"]["flagged_pct"]))],
       h=4.0, note_en="They look at different things, so each one misses some wrong frames. Fitting looks at time, so it misses frames where the points move together and stay there. "
                      "The PCA looks at shape, so it misses frames where the shape still looks normal. Missing a wrong frame is worse than flagging a right one, "
                      "because a flagged right frame is at most not used for training. So we take the union.",
       note_zh="它们看的东西不同，所以各自都会漏。fitting 看时间，几个点一起偏过去并停在那里，它就看不出来。PCA 看形状，形状还像正常的，它就看不出来。"
               "漏掉一张错帧，比误标一张对的更糟：误标最多是这一帧不进训练。所以取并集。")
backup("the PCA with few labels", "标注很少时的 PCA", "backup_fig_pca_vs_labels.png",
       [Z("With one fixed threshold (red), a PCA from few labels flags far too many frames.", "用一个固定阈值（红），标注很少时 PCA 会标出太多帧。"),
        Z("So the threshold is relative: 3.9 times the video's own median score (blue). It stays stable from 5 to 80 labels.", "所以改用相对的阈值：这个视频自己中位数的 3.9 倍（蓝）。从 5 帧到 80 帧标注都稳定。")],
       h=4.5, note_en="The PCA learns from the human labels, so we were worried about few labels. With a fixed threshold that was a real problem. "
                      "With a threshold relative to the video's own median, it is stable. And fitting needs no labels at all.",
       note_zh="PCA 是从人工标注里学的，所以我们担心标注太少。用固定阈值时，这确实是个问题。改成相对这个视频自己中位数的阈值，就稳定了。而且 fitting 完全不需要标注。")
# how the shape check works: scripts acceptance_thresholds.py (12 pupil quantities) and outline_region.py (8 outline quantities),
# ranges in results/acceptance_thresholds/label_region.csv and label_region_outline.csv
s = backup("how the shape check works", "形状检查是怎么做的", None, [],
           note_en="The shape check has two parts. The pupil points are checked against the corners and eyelids of the same frame. "
                   "The corners are checked against the whole video, and the eyelids against the corners.",
           note_zh="形状检查分两部分。瞳孔的点对照同一帧的眼角和眼睑来检查。眼角对照整个视频来检查，眼睑对照眼角来检查。")
rows = [[Z("Points", "哪些点"), Z("What is measured", "量什么"), Z("Measured against", "对照什么")],
        [Z("Pupil points (4)", "瞳孔的 4 个点"),
         Z("12 quantities: where each point sits along the line between the corners, where it sits between the two eyelids, "
           "and how far it is from the pupil's centre line compared with the pupil's other diameter",
           "12 个量：每个点沿两个眼角连线的位置，在上下眼睑之间的位置，以及它离瞳孔中线的距离和瞳孔另一条直径的比"),
         Z("The corners and eyelids of the same frame", "同一帧的眼角和眼睑")],
        [Z("Corners (2)", "2 个眼角"),
         Z("3 quantities: the eye width, the angle of the line between the corners, and the position of its midpoint", "3 个量：眼宽，眼角连线的角度，连线中点的位置"),
         Z("The medians of the whole video", "整个视频的中位数")],
        [Z("Eyelid points (2)", "2 个眼睑点"),
         Z("5 quantities: where each eyelid point sits along and across the line between the corners, and the opening between the two",
           "5 个量：每个眼睑点沿眼角连线和垂直于连线的位置，以及两个眼睑点之间的开度"),
         Z("The corners of the same frame", "同一帧的眼角")]]
table(s, rows, L, T + Inches(0.15), W, Inches(3.3), col_w=[Inches(2.3), Inches(6.6), Inches(3.4)], size=14)
lines(s, [Z("Allowed range of each quantity: from the smallest to the largest value in the %s human-labeled truth frames, made a little wider so that the labels of a video left out still fall inside."
            % n0(WR["truth_frames"]),
            "每个量允许的范围：%s 张人工标注的真值帧里的最小值到最大值，再放宽一点，使得留出一个视频时它的标注仍然在范围内。" % n0(WR["truth_frames"])),
          Z("Two steps: a flagged frame already inside the range is left as it is. Otherwise the points over the threshold are replaced by their second peak, "
            "and the repair is kept only if all 20 quantities are then inside the range.",
            "两步：被标出的帧如果已经在范围内，就不动。否则把超过阈值的点换成第二个峰，换完之后 20 个量都在范围内，才保留这次修复。")],
      L, T + Inches(3.65), W, Inches(2.0), size=15, gap=7)

# what the figure counts: results/flag_and_repair/all_videos/acceptance_by_finder.csv (the table behind the page figure)
import csv
_acc = {r_["finder"]: r_ for r_ in csv.DictReader(open(os.path.join(HERE, "..", "v2_new_pupil_top_video_scaling", "results", "flag_and_repair",
                                                                   "all_videos", "acceptance_by_finder.csv"))) if r_["accept"] == "labelregion"}
assert int(_acc["fit"]["wrong_before"]) == int(_acc["pca"]["wrong_flagged"]) == int(_acc["fit"]["wrong_flagged"]) == WR["wrong_frames"]
backup("acceptance checks compared", "几种验收方法的比较", "backup_fig_acceptance_by_finder.png",
       [Z("Frames: the %s human-labeled truth frames (%d per video, %d videos). By the labels, %d are wrong. "
          "Fitting flags these %d and %d right frames; PCA flags these %d and %d right frames."
          % (n0(WR["truth_frames"]), WR["truth_frames"] // D["videos"], D["videos"], WR["wrong_frames"],
             WR["wrong_frames"], int(_acc["fit"]["good_flagged"]), WR["wrong_frames"], int(_acc["pca"]["good_flagged"])),
          "用的帧：%s 张人工标注的真值帧（每个视频 %d 张，%d 个视频）。对照标注，其中 %d 张是错的。"
          "fitting 标出这 %d 张，另外标出 %d 张对的帧；PCA 标出这 %d 张，另外标出 %d 张对的帧。"
          % (n0(WR["truth_frames"]), WR["truth_frames"] // D["videos"], D["videos"], WR["wrong_frames"],
             WR["wrong_frames"], int(_acc["fit"]["good_flagged"]), WR["wrong_frames"], int(_acc["pca"]["good_flagged"]))),
        Z("x-axis: seven ways to accept a repair (pupil points only). y-axis: number of frames. "
          "Repaired and made worse are judged against the human labels. We use the first way: the range of the human labels.",
          "横轴：七种验收方法（只看瞳孔点）。纵轴：帧数。修好和改坏都对照人工标注来判断。我们用第一种：人工标注的范围。")],
       h=4.15, note_en="We compared seven ways to accept a repair, on the truth frames. The top row is for the frames that fitting flags, the bottom row for the PCA. "
                       "On the left, a higher blue bar is better: more wrong frames are repaired. "
                       "On the right, a higher grey bar is better: more right frames are left alone. Red means a right frame was made worse. "
                       "The first way, the range of the human labels, is the best in both rows. So we use it.",
       note_zh="我们在真值帧上比了七种验收办法。上面一行是 fitting 标出的帧，下面一行是 PCA 标出的帧。"
               "左边，蓝柱越高越好：修好的错帧更多。右边，灰柱越高越好：没被动的对帧更多；红色是把对的帧改坏了。"
               "第一种，也就是人工标注的范围，在两行里都是最好的，所以我们用它。")
backup("repairs checked by eye", "人眼核对修复结果", "spotcheck_review_talk.png",
       [Z("Frames: drawn at random from the whole videos, frames without human labels. At most 10 repaired and 10 still-flagged frames "
          "per video, %d in all, judged by eye. Each bar is one video; the y-axis is the number of frames shown."
          % (RP["eye_shown"] + RP["still_flagged_shown"]),
          "用的帧：从整段视频里随机抽的、没有人工标注的帧。每个视频最多 10 张修过的和 10 张仍被标出的，共 %d 张，人眼判断。"
          "每根柱子是一个视频，纵轴是看了多少帧。" % (RP["eye_shown"] + RP["still_flagged_shown"])),
        Z("Repaired frames: %d of %d right, %d closer but not right, %d not better." % (RP["eye_right"], RP["eye_shown"], RP["eye_closer"], RP["eye_not_better"]),
          "修好的帧：%d 帧里 %d 帧对，%d 帧更近但还不对，%d 帧没有更好。" % (RP["eye_shown"], RP["eye_right"], RP["eye_closer"], RP["eye_not_better"])),
        Z("Frames that stay flagged: %d of %d are actually wrong." % (RP["still_flagged_really_wrong"], RP["still_flagged_shown"]),
          "仍被标出的帧：%d 帧里 %d 帧确实是错的。" % (RP["still_flagged_shown"], RP["still_flagged_really_wrong"]))],
       h=3.75, note_en="This is a check by eye on the whole videos, on frames without labels. Of %d repaired frames, %d are right. "
                       "Of %d frames that stay flagged, %d are really wrong. The rest are mostly right, but flagged by fitting. "
                       "This check was done with fitting only, before we added the PCA."
                       % (RP["eye_shown"], RP["eye_right"], RP["still_flagged_shown"], RP["still_flagged_really_wrong"]),
       note_zh="这是在整段视频上、没有标注的帧上做的人眼核对。%d 张修复过的帧里，%d 张是对的。"
               "%d 张仍被标出的帧里，%d 张是真错，其余大多是对的、但被 fitting 标出。这次核对只用了 fitting，是在加入 PCA 之前做的。"
               % (RP["eye_shown"], RP["eye_right"], RP["still_flagged_shown"], RP["still_flagged_really_wrong"]))
backup("more repair examples", "更多修复的例子", "repair_examples_more.jpg",
       [Z("Top: repaired wrong frames (red = model, blue = accepted second peak, green = human label).", "上：修好的错帧（红 = 模型，蓝 = 接受的第二峰，绿 = 人工标注）。"),
        Z("Bottom: wrong frames that stay flagged.", "下：仍被标出的错帧。")],
       h=4.2, note_en="Examples.", note_zh="例子。")

s = backup("three turns of the loop, all %d videos" % D["videos"], "循环三圈，全部 %d 个视频" % D["videos"], None, [],
           note_en="In turn 1, %d wrong frames became right, and %d right frames became wrong. Turn 1 reduces wrong frames; turn 2: no effect seen; turn 3: not judged yet." % (t1["wrong_to_right"], t1["right_to_wrong"]), note_zh="第一圈里，%d 帧从错变对，%d 帧从对变错。第一圈减少错帧；第二圈没看到效果；第三圈还不能判断。" % (t1["wrong_to_right"], t1["right_to_wrong"]))
arrow = " → "
rows = [["", Z("Start", "起点"), Z("Turn 1", "第 1 圈"), Z("Turn 2", "第 2 圈"), Z("Turn 3", "第 3 圈")],
        [Z("Wrong of the %s truth frames" % n0(WR["truth_frames"]), "%s 张真值帧里的错帧" % n0(WR["truth_frames"]))] + [str(v) for v in LP["truth"]],
        [Z("Flagged share (fitting + PCA), mean of the videos, %", "标出率（fitting + PCA），各视频平均，%")] + ["%.1f" % v for v in LP["flagged_mean_pct"]],
        [Z("Median error on the truth frames, % of eye width", "真值帧上的中位误差，眼宽的 %")] + ["%.2f" % v for v in LP["truth_median_error_pct"]],
        [Z("Wrong check frames, before and after the turn", "检验帧里的错帧，这一圈前后"), "",
         "%d%s%d (%d)" % (t1["wrong_before"], arrow, t1["wrong_after"], t1["frames"]),
         "%d%s%d (%d)" % (t2["wrong_before"], arrow, t2["wrong_after"], t2["frames"]),
         "%d%s%d (%d)" % (t3["wrong_before"], arrow, t3["wrong_after"], t3["frames"])],
        [Z("Check frames: wrong → right / right → wrong", "检验帧：错变对 / 对变错"), ""]
        + ["%d / %d" % (q["wrong_to_right"], q["right_to_wrong"]) for q in (t1, t2, t3)],
        [Z("Videos better / worse / same", "视频 变好 / 变差 / 不变"), "",
         "%d / %d / %d" % (t1["videos_better"], t1["videos_worse"], t1["videos_same"]),
         "%d / %d / %d" % (t2["videos_better"], t2["videos_worse"], t2["videos_same"]),
         "%d / %d / %d" % (t3["videos_better"], t3["videos_worse"], t3["videos_same"])],
        [Z("Verdict", "判断"), "", Z("reduces wrong frames", "减少错帧"), Z("no effect seen", "没看到效果"), Z("not judged yet (%d videos labeled)" % LP["turn3_videos_labeled"], "还不能判断（标了 %d 个视频）" % LP["turn3_videos_labeled"])]]
table(s, rows, L, T + Inches(0.15), W, Inches(4.1), col_w=[Inches(5.3), Inches(1.3), Inches(1.9), Inches(1.9), Inches(1.9)], size=14)
caption(s, Z("Check frames in brackets = frames labeled to judge that turn. Every turn trains on the human labels plus that turn's frames only.",
             "括号里是为判断这一圈而标的检验帧数。每一圈只用人工标注加这一圈自己的帧训练。"), L, Inches(5.85), W)

# three backup slides on how the hand-labeled frames were drawn (numbers: stats.json "sampling", read from the project's scripts)
SM = st["sampling"]
cq, wq, fv = SM["check"]["quota"], SM["whole_video"]["quota"], SM["four_videos"]
s = backup("the hand-labeled frames, three sets", "人工标注的帧：三套", None, [],
           note_en="Three sets of hand-labeled frames. None of them is ever trained on.", note_zh="三套人工标注的帧，都从不用于训练。")
rows = [[Z("Set", "哪一套"), Z("When and how it is drawn", "什么时候抽、怎么抽"), Z("Frames", "帧数"), Z("What it answers", "回答什么问题")],
        [Z("Truth frames", "真值帧"),
         Z("Before any model: %d test frames evenly spaced over the last %d%% of the video, %d validation frames from the %d%% before it"
           % (SM["truth"]["test_frames"], SM["truth"]["test_part_pct"], SM["truth"]["validation_frames"], SM["truth"]["validation_part_pct"]),
           "有模型之前：视频最后 %d%% 里等间隔取 %d 张测试帧，再往前 %d%% 里取 %d 张验证帧"
           % (SM["truth"]["test_part_pct"], SM["truth"]["test_frames"], SM["truth"]["validation_part_pct"], SM["truth"]["validation_frames"])),
         Z("70 per video, %s in all" % n0(WR["truth_frames"]), "每个视频 70 张，共 %s 张" % n0(WR["truth_frames"])),
         Z("The error of every model, on frames chosen without any model", "每个模型的误差；选帧时不看任何模型")],
        [Z("Check frames, turns 1 and 2", "检验帧，第 1、2 圈"),
         Z("After turn 2: five layers by the flags (fitting + PCA) of the starting model, turn 1 and turn 2 (next slide)",
           "第 2 圈之后：按起点模型、第 1 圈、第 2 圈的标出情况（fitting + PCA）分五层（见下一页）"),
         Z("%d (turn 1), %d (turn 2)" % (t1["frames"], t2["frames"]), "%d（第 1 圈），%d（第 2 圈）" % (t1["frames"], t2["frames"])),
         Z("Does a turn reduce the wrong frames? Drawn mostly from flagged frames, so changes are visible", "一圈有没有减少错帧？主要从被标出的帧里抽，所以看得出变化")],
        [Z("Check frames, turn 3", "检验帧，第 3 圈"),
         Z("After turn 3: layers by the flags of turn 2 and turn 3", "第 3 圈之后：按第 2 圈和第 3 圈的标出情况分层"),
         Z("%d (%d of %d videos labeled)" % (SM["turn3"]["frames"], SM["turn3"]["videos_labeled"], D["videos"]),
           "%d（%d 个视频里标了 %d 个）" % (SM["turn3"]["frames"], D["videos"], SM["turn3"]["videos_labeled"])),
         Z("Turn 3 against turn 2", "第 3 圈和第 2 圈比")],
        [Z("Whole-video sample", "整段视频的抽样"),
         Z("After all three turns: drawn at random inside five layers that cover every frame of the video (two slides later)",
           "三圈都跑完之后：把整段视频的每一帧分成五层，层内随机抽（见后两页）"),
         Z("%d to %d per video with the truth frames (%d videos)" % (SM["whole_video"]["labeled_min"], SM["whole_video"]["labeled_max"], len(VID)),
           "每个视频 %d 到 %d 张，含真值帧（%d 个视频）" % (SM["whole_video"]["labeled_min"], SM["whole_video"]["labeled_max"], len(VID))),
         Z("What share of the whole video is wrong, for any model: labeled once, scores every model", "整段视频里错帧占多少，任何模型都能估：标一次，给所有模型打分")]]
table(s, rows, L, T + Inches(0.15), W, Inches(4.3), col_w=[Inches(2.3), Inches(5.0), Inches(2.3), Inches(2.7)], size=13)
caption(s, Z("The same definition of a wrong frame for every set: error over the labeled points above %d%% of the eye width." % line_pct,
             "三套帧用同一个错帧定义：已标注点的误差超过眼宽的 %d%%。" % line_pct), L, Inches(6.3), W)

s = backup("how the check frames were drawn", "检验帧是怎么抽的", None, [],
           note_en="One draw per video after turn 2, in five layers by which models flag the frame.", note_zh="每个视频在第 2 圈之后抽一次，按哪些模型标出这一帧分五层。")
rows = [[Z("Layer", "层"), Z("Flagged (fitting + PCA) by", "被谁标出（fitting + PCA）"), Z("What the layer tests", "这一层检验什么"), Z("Frames per video", "每个视频抽几帧")],
        ["S", Z("the starting model only", "只有起点模型"), Z("frames turn 1 may have fixed", "第 1 圈可能修好的帧"), cq["S"]],
        ["T1", Z("turn 1, not turn 2", "第 1 圈标出，第 2 圈没有"), Z("frames turn 2 may have fixed", "第 2 圈可能修好的帧"), cq["T1"]],
        ["TB", Z("turn 1 and turn 2", "第 1 圈和第 2 圈都标出"), Z("frames never fixed", "一直没修好的帧"), cq["TB"]],
        ["T2", Z("turn 2, not turn 1", "第 2 圈标出，第 1 圈没有"), Z("possible new errors of turn 2", "第 2 圈可能新弄错的帧"), cq["T2"]],
        ["N", Z("none of the three models", "三个模型都没标出"), Z("control", "对照"), cq["N"]]]
table(s, rows, L, T + Inches(0.1), W, Inches(2.5), col_w=[Inches(1.0), Inches(4.2), Inches(4.6), Inches(2.5)], size=13)
lines(s, [
    Z("%d videos: one draw per video after turn 2, up to %d frames. The same frames compare the starting model with turn 1, and turn 1 with turn 2."
      % (SM["check"]["videos"], SM["check"]["per_video"]),
      "%d 个视频：每个视频在第 2 圈之后抽一次，最多 %d 帧。同一批帧既比起点模型和第 1 圈，也比第 1 圈和第 2 圈。" % (SM["check"]["videos"], SM["check"]["per_video"])),
    Z("Where: places fixed before the loop, with %d frames on each side kept out of every training set. So each check frame is at least %d frames from any training frame."
      % (SM["check"]["kept_out_of_training_each_side"], SM["check"]["min_distance_to_training_frames"]),
      "位置：循环开始前就定好的地方，两边各 %d 帧不进任何训练集。所以每张检验帧离任何训练帧至少 %d 帧。"
      % (SM["check"]["kept_out_of_training_each_side"], SM["check"]["min_distance_to_training_frames"])),
    Z("Inside a layer the frames are spread over the eye shapes, not over time. Frames within %d frames of a human label are left out."
      % SM["check"]["left_out_around_human_labels"],
      "层内按眼睛的形状分散取帧，不是按时间。离人工标注帧 %d 帧以内的不取。" % SM["check"]["left_out_around_human_labels"]),
    Z("Videos %s: for turn 1, %d frames per video drawn before this loop; for turn 2, %d to %d frames per video drawn after turn 2 by the flags of turn 1 and turn 2 (%d in all)."
      % (", ".join(str(v) for v in fv["videos"]), fv["blind_per_video"], fv["turn2_frames_min"], fv["turn2_frames_max"], fv["turn2_frames"]),
      "视频 %s：第 1 圈用循环之前抽的每个视频 %d 帧；第 2 圈用第 2 圈之后按第 1、2 圈的标出情况另抽的每个视频 %d 到 %d 帧（共 %d 帧）。"
      % ("、".join(str(v) for v in fv["videos"]), fv["blind_per_video"], fv["turn2_frames_min"], fv["turn2_frames_max"], fv["turn2_frames"]))],
    L, T + Inches(2.85), W, Inches(3.2), size=14, gap=7)

s = backup("how the whole-video sample was drawn", "整段视频的抽样是怎么抽的", None, [],
           note_en="One random sample per video after all three turns, labeled once and reused for every model.", note_zh="每个视频在三圈都跑完后随机抽一次，标一次，所有模型共用。")
rows = [[Z("Layer", "层"), Z("Frames in the layer", "这一层里的帧"), Z("Frames drawn at random", "随机抽几帧")],
        ["S4", Z("flagged at all %d stages" % SM["whole_video"]["stages"], "%d 个阶段都被标出" % SM["whole_video"]["stages"]), wq["S4"]],
        ["S23", Z("flagged at 2 or 3 stages", "2 或 3 个阶段被标出"), wq["S23"]],
        ["S1", Z("flagged at 1 stage", "1 个阶段被标出"), wq["S1"]],
        ["D", Z("never flagged, but two models are more than %.2f eye width apart" % SM["whole_video"]["apart_eye_width"],
                "从没被标出，但有两个模型相差超过 %.2f 个眼宽" % SM["whole_video"]["apart_eye_width"]), wq["D"]],
        ["E", Z("never flagged, predictions stable", "从没被标出，预测稳定"), wq["E"]]]
table(s, rows, L, T + Inches(0.1), W, Inches(2.5), col_w=[Inches(1.0), Inches(8.3), Inches(3.0)], size=13)
lines(s, [
    Z("The %d stages: starting model and turns 1, 2, 3. Flagged = by fitting or PCA, by the model of either route at that stage. Every frame of the video is in exactly one layer."
      % SM["whole_video"]["stages"],
      "%d 个阶段：起点模型和第 1、2、3 圈。被标出 = 这个阶段任一条路线的模型用 fitting 或 PCA 标出。整段视频的每一帧都在且只在一层里。" % SM["whole_video"]["stages"]),
    Z("Inside a layer the frames are drawn at random (a smaller layer is taken whole) and labeled once. A label is a position, so the same frames score every model, also the one after turn 1.",
      "层内随机抽（帧数不够的层全取），只标一次。标注的是位置，所以同一批帧可以给每个模型打分，包括第 1 圈之后的模型。"),
    Z("The %d truth frames are added to their layers: %d to %d labeled frames per video. Labeled so far: videos %s."
      % (SM["whole_video"]["truth_added"], SM["whole_video"]["labeled_min"], SM["whole_video"]["labeled_max"], ", ".join(VID)),
      "%d 张真值帧也放进各自的层：每个视频 %d 到 %d 张已标注的帧。目前标完的：视频 %s。"
      % (SM["whole_video"]["truth_added"], SM["whole_video"]["labeled_min"], SM["whole_video"]["labeled_max"], "、".join(VID))),
    Z("Wrong share of the video = sum over the layers of (layer's share of the video) × (wrong among its labeled frames). The %d%% interval combines the intervals of the layers."
      % SM["whole_video"]["interval_pct"],
      "整段视频的错帧比例 = 各层的（这一层占视频的比例）×（这一层已标注帧里错的比例）之和。%d%% 区间由各层的区间合并得到。" % SM["whole_video"]["interval_pct"])],
    L, T + Inches(2.85), W, Inches(3.2), size=14, gap=7)

backup("how a closed eye is recognised in the repair", "修复里怎么判断闭眼", "backup_fig_loop_exp4a.png",
       [Z("In the repair, closed = the pupil cannot be seen: mean confidence of the four pupil points below %.2f. These frames are not repaired and never go into training."
          % CR["confidence_line"],
          "修复里的闭眼 = 瞳孔看不见：瞳孔四个点的平均置信度低于 %.2f。这些帧不修，也不进训练集。" % CR["confidence_line"]),
        Z("Why not the eyelid distance: when the eyelid points are wrong, an open eye looks closed. On %d frames judged by eye, the best eyelid line is right on %d%%, the confidence line on %d%%."
          % (CR["judged"], CR["opening_best_right_pct"], CR["confidence_right_pct"]),
          "为什么不用上下眼睑的距离：眼睑点预测错的时候，睁着的眼也会像闭眼。在 %d 张人眼判断的帧上，最好的眼睑线判对 %d%%，置信度线判对 %d%%。"
          % (CR["judged"], CR["opening_best_right_pct"], CR["confidence_right_pct"])),
        Z("A half-open eye with a visible pupil is repaired like any other frame. The blink signal (%d%% of the eye width) is a different question, is the eye open, and uses the final model."
          % BR["ratio_pct"],
          "半闭但瞳孔看得见的帧照常修复。后面的眨眼信号（眼宽的 %d%%）问的是另一件事：眼睛睁没睁开，用的是最后那个模型的输出。" % BR["ratio_pct"])],
       h=3.5, note_en="In the repair, an eye counts as closed when the pupil cannot be seen. We measure this with the confidence of the four pupil points, "
               "not with the eyelid distance, because at this stage the eyelid points themselves can be wrong.",
       note_zh="修复里，瞳孔看不见才算闭眼。用瞳孔四个点的置信度判断，不用眼睑的距离，因为这时候眼睑的点本身可能是错的。",
       cap=Z("Figure of the project page. %d frames judged by eye: %d fully closed, %d half open with a visible pupil, %d open with wrong eyelid points. "
             "(a) by eyelid opening, (b) by pupil confidence, (c) share judged right for each candidate line."
             % (CR["judged"], CR["fully_closed"], CR["half_open"], CR["open_wrong_eyelid"]),
             "项目网页的原图。人眼判断的 %d 帧：%d 帧全闭，%d 帧半闭但瞳孔看得见，%d 帧睁着但眼睑点错了。(a) 按眼睑开度，(b) 按瞳孔置信度，(c) 每条候选线判对的比例。"
             % (CR["judged"], CR["fully_closed"], CR["half_open"], CR["open_wrong_eyelid"])))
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
       [Z("The main slide with four of its nine models: 20 labels, 20 labels + one turn, plateau, plateau + one turn.",
          "正片那张图九个模型里的四个：20 帧、20 帧 + 循环一圈、平台点、平台点 + 循环一圈。"),
        Z("Videos %s; %d to %d hand-labeled frames per video; lines: 95%% intervals." % (", ".join(VID), min(WV["labeled_frames_per_video"]), max(WV["labeled_frames_per_video"])),
          "视频 %s；每个视频 %d 到 %d 张人工标注帧；细线：95%% 区间。" % ("、".join(VID), min(WV["labeled_frames_per_video"]), max(WV["labeled_frames_per_video"])))],
       h=4.2, note_en="The four models that the comparison is about.", note_zh="比较所涉及的四个模型。")
backup("moving the %d%% line" % line_pct, "移动 %d%% 这条线" % line_pct, "backup_fig_remaining_wrong_line_curve.png",
       [Z("Left, flagged frames (fitting + PCA): after the loop, a smaller share is above the line, from 10% to 30%.", "左图，被标出的帧（fitting + PCA）：线放在 10% 到 30% 时，循环之后超过线的比例都更小。"),
        Z("Right, frames not flagged: almost none is above the line once it is at 13% or higher.", "右图，没被标出的帧：线放在 13% 或更高时，几乎没有帧超过它。")],
       h=4.3, note_en="What if we move the line? Here we only move the line. The flagged frames stay the same. On the left are the frames each model flags, and the curve shows how many of them are above the line. The black curve is before the loop, the colored curves are after it. "
                      "The black curve stays on top, so after the loop, fewer of the flagged frames are above it. On the right are the frames we did not flag. Near our line, almost none of them is above it, "
                      "so we do not miss much. Both results stay the same if we move the line a little.",
       note_zh="如果移动这条线呢？这里只移动线，被标出的帧不变。左边是每个模型自己标出的帧，曲线是其中有多少超过这条线。黑线是循环之前，彩色线是循环之后。黑线一直在最上面，说明循环之后，标出的帧里超过线的更少。"
               "右边是没被标出的帧，在我们这条线附近几乎没有超过线的，所以漏掉的很少。线稍微移动，这两个结果都不变。")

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

CALC, AREA = "how the four signals are calculated", "pupil area, four points or three"
s = backup(CALC, "四个信号怎么算", None, [],
           note_en="All four come from the eight points of the same frame. The pupil area is the area of the ellipse: pi over four, times the width, times the height. "
                   "The eye opening is the distance between the two eyelid points. The confidence is the lowest one of the four pupil points. The position is the center of the pupil.",
           note_zh="四个量都来自同一帧的八个点。瞳孔面积是椭圆的面积：四分之 π，乘宽，乘高。睁眼高度是两个眼睑点之间的距离。置信度取四个瞳孔点里最低的一个。位置是瞳孔的中心。")
rows = [[Z("Signal", "信号"), Z("How it is calculated, in every frame", "每一帧怎么算"), Z("Why this way", "为什么这样算")],
        [Z("Pupil area (px²)", "瞳孔面积（px²）"),
         Z("Area of the ellipse: π/4 × width × height. Width = left point to right point, height = top point to bottom point.", "椭圆的面积：π/4 × 宽 × 高。宽 = 左点到右点，高 = 上点到下点。"),
         Z("Four points: median error %.1f%%. Without the top point: %.1f%%." % (AR["four_pct"], AR["no_top_pct"]), "四个点：中位误差 %.1f%%。不用上点：%.1f%%。" % (AR["four_pct"], AR["no_top_pct"]))],
        [Z("Eye opening (px)", "睁眼高度（px）"),
         Z("Vertical distance between the upper and the lower eyelid point. Below %d%% of the eye width = not open." % BR["ratio_pct"], "上下眼睑点之间的竖直距离。低于眼宽的 %d%% = 没睁开。" % BR["ratio_pct"]),
         Z("It works on a single frame, and the same number is used for every mouse.", "只看这一帧就能判断，每只小鼠用同一个数。")],
        [Z("Lowest confidence", "最低置信度"),
         Z("The model gives a confidence for each point. We take the lowest one of the four pupil points.", "模型给每个点一个置信度。取四个瞳孔点里最低的一个。"),
         Z("One uncertain point already makes the area uncertain.", "只要有一个点不确定，面积就不确定。")],
        [Z("Pupil position (px)", "瞳孔位置（px）"),
         Z("Center of the pupil: x from the left and right points, y from the top and bottom points, minus the median position of the video.", "瞳孔的中心：x 用左右两点，y 用上下两点，再减去整段视频的中位位置。"),
         Z("It shows how far the pupil is from its usual position.", "看瞳孔离平时的位置有多远。")]]
table(s, rows, L, T + Inches(0.15), W, Inches(4.2), col_w=[Inches(2.3), Inches(6.0), Inches(4.0)], size=14)
caption(s, Z("All four use the raw points of the same frame: no smoothing.", "四个量都用同一帧的原始点：不做平滑。"), L, Inches(6.2), W)
backup("30 seconds of the traces", "曲线里的 30 秒", "traces.png",
       [Z("Left: pupil area, eye opening and horizontal pupil position of video %d, every frame. Right: 30 seconds enlarged, with the 8 s of the clip shaded." % TC["video"],
          "左：视频 %d 每一帧的瞳孔面积、睁眼高度和瞳孔水平位置。右：其中 30 秒放大，阴影是视频片段的 8 秒。" % TC["video"]),
        Z("Dashed line: the threshold of this mouse; below it the eye is not open.", "虚线：这只小鼠的阈值；低于它眼睛算没有睁开。")],
       h=4.4, note_en="A blink frame by frame, no smoothing.", note_zh="逐帧看一次眨眼，没有平滑。")
backup(AREA, "瞳孔面积：四个点还是三个点", "backup_fig_eye_area.jpg",
       [Z("Four points: median error %.1f%% on %d test frames. Three points, without the top: %.1f%%." % (AR["four_pct"], AR["frames"], AR["no_top_pct"]),
          "四个点：%d 张测试帧上中位误差 %.1f%%。三个点，不用上点：%.1f%%。" % (AR["frames"], AR["four_pct"], AR["no_top_pct"])),
        Z("Why: with three points, the height is twice the distance from the bottom point to the left-right line, so a small offset of these points counts twice.",
          "原因：只用三个点时，高 = 下点到左右连线的距离乘 2，所以这几个点偏一点，误差就翻倍。"),
        Z("A median filter over time changes the error little: %.1f%% (5 frames), %.1f%% (31 frames)." % (AR["four_med5_pct"], AR["four_med31_pct"]),
          "加时间中值滤波，误差变化很小：%.1f%%（5 帧）、%.1f%%（31 帧）。" % (AR["four_med5_pct"], AR["four_med31_pct"]))],
       h=4.2, note_en="The top point is the hardest point, but we still need it. With three points, we measure half of the height and double it. So if a point is 5 pixels off, the height is 10 pixels off. So four points are better.",
       note_zh="上点是最难标的点，但还是需要它。只用三个点，是量一半的高度再乘 2。所以点偏 5 个像素，高度就差 10 个像素。所以四个点更好。")
backup("how the open / not open threshold was chosen", "睁没睁开的阈值怎么选的", "backup_fig_open_threshold.png",
       [Z("One dot is one frame. Step 1: I judged frames by eye, seeing only the image. The line at %d%% of the eye width splits the two groups well." % BR["ratio_pct"],
          "一个点是一帧。第 1 步：只看图像，用眼睛判断每一帧睁没睁开。两群能分开，线画在眼宽的 %d%%。" % BR["ratio_pct"]),
        Z("Step 2: I judged new frames of other videos. The same line is right on %d%% of them." % BR["step2"]["accuracy_pct"],
          "第 2 步：又判断了别的视频的新帧。同一条线在 %d%% 的帧上是对的。" % BR["step2"]["accuracy_pct"]),
        Z("Both steps together: right on %d%% for Pluto, %d%% for Terra. Most mistakes are close to the line." % (BR["Pluto"]["accuracy_pct"], BR["Terra"]["accuracy_pct"]),
          "两步合起来：Pluto 判对 %d%%，Terra %d%%。判错的大多在线的附近。" % (BR["Pluto"]["accuracy_pct"], BR["Terra"]["accuracy_pct"]))],
       h=4.3, note_en="We did it in two steps. First, I judged %d frames by eye, without seeing any number. The two groups separate, so we put the line at %d percent of the eye width. "
                      "Then I judged %d new frames, from other videos, and tested the same line. It is right on %d percent of them."
                      % (BR["step1"]["frames"], BR["ratio_pct"], BR["step2"]["frames"], BR["step2"]["accuracy_pct"]),
       note_zh="我们分两步做的。第一步，我用眼睛判断了 %d 帧，判断的时候看不到任何数字。两群能分开，所以线画在眼宽的 %d%%。第二步，我又判断了别的视频的 %d 张新帧，用同一条线检验，%d%% 是对的。"
               % (BR["step1"]["frames"], BR["ratio_pct"], BR["step2"]["frames"], BR["step2"]["accuracy_pct"]))

s = backup("related work", "相近的工作", None, [],
           note_zh="流程里的每一部分都有人做过。"
           "DeepLabCut 有挑可疑帧的规则，但这些帧要人重新标。"
           "DeepFly3D 取热图的多个峰，并用修正过的帧再训练，但它需要七台相机，而且仍然有大约六千帧是人手改的。"
           "Lightning Pose 那个组用可信的帧再训练，但用了多台相机和时间平滑。"
           "瞳孔工具把坏帧删掉，或者平滑掉。"
           "最后一行是我们：只有一台相机，不做平滑，修复这一步没有人参与。"
           "我们没有找到完全一样的工作。这是一个新的组合，不是一个新的想法。",
           note_en="Every part of the pipeline exists somewhere. "
           "DeepLabCut has rules to pick suspicious frames, but a person relabels them. "
           "DeepFly3D takes several heat-map peaks and retrains on corrected frames. "
           "But it needs seven cameras, and people still corrected about six "
           "thousand frames by hand. The Lightning Pose group retrains on confident frames, but "
           "with several cameras and smoothing over time. Pupil tools delete or smooth the bad frames. "
           "Ours is the last row: one camera, no smoothing, and no person in the "
           "repair step. We did not find identical work. "
           "It is a new combination, not a new idea. We also did not find a paper that compares active learning with automatic repair on the same videos.")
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

RG, RANGE = st["whole_video_range"], "where the %.1f to %.1f%% comes from" % (after_lo, after_hi)
assert (RG["lowest_pct"], RG["highest_pct"]) == (after_lo, after_hi)
CI_KEY = "the estimate with %d%% confidence intervals" % SM["whole_video"]["interval_pct"]
backup(CI_KEY, "带 %d%% 置信区间的估计" % SM["whole_video"]["interval_pct"], "page_fig_noal_vs_al_by_layers.png",
       [Z("Frames: the hand-labeled sample of each layer, as on slide 13, for %d videos. The same bars as on the main slide." % len(VID),
          "用的帧：每一层里人工标注的抽样帧，和第 13 页一样，%d 个视频。柱子和正片是同一组。" % len(VID)),
        Z("Black line: the %d%% confidence interval of the bar, the range where the value for the whole video can be."
          % SM["whole_video"]["interval_pct"],
          "黑线：这根柱子的 %d%% 置信区间。柱子是在抽样帧上数出来的；黑线是整段视频的真实值可能落在的范围。" % SM["whole_video"]["interval_pct"]),
        Z("The lines are long: the stable layer is most of the video, and only a few dozen of its frames are checked (the second open question).",
          "黑线很长，是因为稳定层占了视频的大部分，而这一层只检查了几十帧。这就是第二个未解决的问题。")],
       h=4.05, note_en="The black lines are %d percent confidence intervals. The bars are counted on a sample, so the real value for the whole video can be anywhere on the line. "
                      "The lines are long because the stable layer is most of the video, and we only checked a few dozen of its frames." % SM["whole_video"]["interval_pct"],
       note_zh="黑线是 %d%% 置信区间。柱子是在抽样帧上数出来的，所以整段视频的真实值可能落在黑线上的任何位置。"
               "黑线很长，是因为稳定层占了视频的大部分，而这一层我们只检查了几十帧。" % SM["whole_video"]["interval_pct"])
backup(RANGE, "%.1f%% 到 %.1f%% 是怎么来的" % (after_lo, after_hi), "backup_fig_whole_video_range.png",
       [Z("Each bar is one video, calculated as on slide 13: five layers, weighted by their size. Lines: %d%% intervals." % SM["whole_video"]["interval_pct"],
          "每根柱子是一个视频，算法和第 13 页一样：五层，按大小加权。细线：%d%% 区间。" % SM["whole_video"]["interval_pct"]),
        Z("After one turn (pink): lowest %.1f%% in video %s, highest %.1f%% in video %s. Video %d, the example on slide 13, goes from %.1f to %.1f%%."
          % (after_lo, RG["lowest_video"], after_hi, RG["highest_video"], LY["video"], LY["plateau_pct"], LY["loop_pct"]),
          "一圈之后（粉色）：最低是视频 %s 的 %.1f%%，最高是视频 %s 的 %.1f%%。第 13 页的例子视频 %d 从 %.1f%% 到 %.1f%%。"
          % (RG["lowest_video"], after_lo, RG["highest_video"], after_hi, LY["video"], LY["plateau_pct"], LY["loop_pct"])),
        Z("Video %s: %.1f points of its %.1f%% come from %d wrong frame among %d checked frames of the stable layer."
          % (RG["highest_video"], RG["stable_points"], after_hi, RG["stable_wrong"], RG["stable_checked"]),
          "视频 %s：%.1f%% 里有 %.1f 个百分点，来自稳定层 %d 张检查帧里的 %d 张错帧。"
          % (RG["highest_video"], after_hi, RG["stable_points"], RG["stable_checked"], RG["stable_wrong"]))],
       h=4.2, note_en="We did the same calculation as on slide 13 for four videos. The pink bars are after one turn. The lowest one is video %s, %.1f percent, and the highest one is video %s, %.1f percent. That is the range. "
                      "In video %s, we found one wrong frame in the stable layer. This layer is %d percent of the video, so this one frame adds %.1f points. That is why the estimate is still an open question."
                      % (RG["lowest_video"], after_lo, RG["highest_video"], after_hi, RG["highest_video"], round(RG["stable_share_pct"]), RG["stable_points"]),
       note_zh="对四个视频做了和第 13 页一样的计算。粉色是一圈之后。最低是视频 %s，%.1f%%，最高是视频 %s，%.1f%%，这就是这个范围。"
               "视频 %s 的稳定层里找到了一张错帧。这一层占视频的 %d%%，所以这一张就加了 %.1f 个百分点。这也是为什么怎么估计还是一个没解决的问题。"
               % (RG["lowest_video"], after_lo, RG["highest_video"], after_hi, RG["highest_video"], round(RG["stable_share_pct"]), RG["stable_points"]))

# ═════════════════════════════════════════════════════════════════ jump buttons
# A row of small buttons at the bottom: on a main slide, the likely questions, each one jumps to its backup slide; on a
# backup slide, back to the main slide(s) it belongs to. "web" opens the project page at that figure.
from urllib.parse import quote  # noqa: E402

PAGE = "https://zhihengli0.github.io/mouse-behavior-tracking/"


def page_at(fig):
    """The project page opened at a figure: report/fig/<figure>.html (make_figure_links.py). No "#" in the address, WPS does not pass that part on."""
    return PAGE + "fig/%s%s.html" % (fig, "_zh" if ZH else "")


def buttons(s, items, x0=Inches(2.2), y0=Inches(7.2), x1=Inches(12.45)):
    """items = (text, slide or web address[, web address]); a new row starts below when the width x0..x1 is used up.
    With a third entry the button has two halves: the left one jumps to the backup slide inside the file, the small dark
    one on the right opens the project page at the same figure. If the web does not work, the left half still does.
    The row starts at 2.2 in: the bottom left corner is under the toolbar of the WPS slide show."""
    x, y, BH = x0, y0, Inches(0.25)
    GAP = Inches(0.09)

    def half(shape, text, to, x, w, fill, ink):
        b = s.shapes.add_shape(shape, x, y, w, BH)
        b.fill.solid(); b.fill.fore_color.rgb = fill
        b.line.color.rgb = RGBColor(0xB8, 0xC4, 0xD6); b.line.width = Pt(0.75); b.shadow.inherit = False
        tf = b.text_frame
        tf.word_wrap = False
        tf.margin_left = tf.margin_right = Inches(0.03); tf.margin_top = tf.margin_bottom = 0
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        run(tf.paragraphs[0], text, 10, ink)
        if isinstance(to, str):
            b.click_action.hyperlink.address = to
        else:
            b.click_action.target_slide = to

    for text, to, *web in items:
        wide = sum(1.9 if ord(ch) > 0x2E80 else 1.0 for ch in text)
        w = Inches((0.16 if web else 0.24) + 0.078 * wide)
        w2 = Inches(0.4) if web else 0
        if x > x0 and x + w + w2 > x1:
            x, y = x0, y + BH + Inches(0.05)
        half(1 if web else 5, text, to, x, w, HEAD, NAVY)
        if web:
            half(1, Z("web", "网页"), web[0], x + w, w2, NAVY, RGBColor(0xFF, 0xFF, 0xFF))
        x += w + w2 + GAP
    assert y + BH <= SH, ("too many buttons", [i_[0] for i_ in items])
    return y + BH


MAIN = list(prs.slides)[:N_MAIN]
CHOSE1, CHOSE2, FEWPCA = "how the finders were chosen (1), all signals", "how the finders were chosen (2), why both", "the PCA with few labels"
QUESTIONS = {                                   # main slide title (start) -> questions (button text, backup slide) and page figure
    "Data and the eight": ([(Z("How is each point defined?", "每个点怎么定义？"), "how each point is defined")], None),
    "The pipeline": ([(Z("Model settings", "模型设置"), "model and settings"), (Z("Why ResNet-50", "为什么用 ResNet-50"), "backbone")], None),
    "Labels needed": ([(Z("Error formula", "误差怎么算的"), "how the error is computed"),
                       (Z("Numbers of each video", "每个视频的数字"), "labels per video and error at the plateau"),
                       (Z("Only 5 or 10 labels?", "只标 5 或 10 帧？"), "a first batch of 5 or 10 labels"),
                       (Z("Which point is the hardest?", "哪个点最难？"), "error and confidence of each point")], "5-4"),
    "Do new videos hurt": ([(Z("Numbers of each video", "每个视频的数字"), "labels per video and error at the plateau")], "7-1"),
    "What counts as": ([(Z("All wrong frames", "全部错帧"), "all %d wrong truth frames" % WR["wrong_frames"]),
                        (Z("What if the line moves?", "换一条线呢？"), "moving the %d%% line" % line_pct)], "9-1"),
    "Finding wrong frames": ([(Z("Why these two methods?", "为什么选这两种？"), CHOSE1), (Z("Why both, not one?", "为什么两种都用？"), CHOSE2),
                              (Z("PCA with few labels?", "标注少时 PCA 行吗？"), FEWPCA)], "9-5"),
    "Repair": ([(Z("Final shape check rule", "最终的形状检查规则"), "how the shape check works"), (Z("Compare different shape check rules", "比较不同的形状检查规则"), "acceptance checks compared"), (Z("Checked by eye", "人眼核对"), "repairs checked by eye"),
                (Z("More examples", "更多例子"), "more repair examples"), (Z("More candidates?", "更多候选位置？"), "next step, more candidate positions")], "9-7"),
    "Retrain": ([(Z("Model settings", "模型设置"), "model and settings"), (Z("Closed eye: how is it found?", "怎么判断闭眼？"), "how a closed eye is recognised in the repair")], None),
    "Which frames carry": ([(Z("Two turns", "两圈的结果"), "which frames go into training, two turns")], None),
    "Result on all": ([(Z("How were the check frames drawn?", "检验帧怎么抽的？"), "how the check frames were drawn"),
                       (Z("All hand-labeled frames", "全部人工标注的帧"), "the hand-labeled frames, three sets"),
                       (Z("Three turns", "三圈的结果"), "three turns of the loop, all %d videos" % D["videos"])], "9-31"),
    "How many frames are": ([(Z("How was the sample drawn?", "怎么抽样的？"), "how the whole-video sample was drawn"),
                             (Z("What if the line moves?", "换一条线呢？"), "moving the %d%% line" % line_pct)], "9-37"),
    "Do more turns help? (1)": ([(Z("%d%% confidence intervals" % SM["whole_video"]["interval_pct"], "%d%% 置信区间" % SM["whole_video"]["interval_pct"]), CI_KEY),
                                 (Z("Three turns, all videos", "三圈，全部视频"), "three turns of the loop, all %d videos" % D["videos"])], "9-37"),
    "Do more turns help? (2)": ([(Z("20 labels and the loop", "20 帧加循环"), "20 labels and the loop against the plateau, four models")], "9-34"),
    "Analyzing the model output": ([(Z("How are they calculated?", "怎么算的？"), CALC), (Z("Why four points?", "为什么用四个点？"), AREA),
                                    (Z("Blink threshold", "眨眼阈值"), "how the open / not open threshold was chosen"), (Z("30 seconds", "放大 30 秒"), "30 seconds of the traces")], "12-2"),
    "Summary": ([(Z("How did we get %.1f to %.1f%%?" % (after_lo, after_hi), "%.1f%% 到 %.1f%% 怎么来的？" % (after_lo, after_hi)), RANGE),
                 (Z("More candidates", "更多候选位置"), "next step, more candidate positions"), (Z("Related work", "相近的工作"), "related work")], None),
}
WEB_FIG = {                                     # backup slide -> the figure of the project page with the same content
    "backbone": "2-1", "how each point is defined": "4-2", "labels per video and error at the plateau": "5-2", "a first batch of 5 or 10 labels": "6-1",
    "error and confidence of each point": "8-1", "all %d wrong truth frames" % WR["wrong_frames"]: "9-2a", "moving the %d%% line" % line_pct: "9-38",
    CHOSE1: "9-3", CHOSE2: "9-6", FEWPCA: "9-4", "acceptance checks compared": "9-8", "repairs checked by eye": "9-11", "more repair examples": "9-10",
    "how a closed eye is recognised in the repair": "9-22", "which frames go into training, two turns": "9-19", "three turns of the loop, all %d videos" % D["videos"]: "9-29",
    "how the whole-video sample was drawn": "9-36", "20 labels and the loop against the plateau, four models": "9-37", RANGE: "9-37", CI_KEY: "9-37",
    "30 seconds of the traces": "12-2"}
assert set(WEB_FIG) <= set(BACKUPS), set(WEB_FIG) - set(BACKUPS)
# a web button that says what it opens, instead of the figure number (Figure 12-2 = the time series of every video, side by side)
WEB_LABEL = {"12-2": Z("web: these traces for all %d videos" % D["videos"], "网页：全部 %d 个视频的时序图" % D["videos"])}


def web_label(fig_):
    return WEB_LABEL.get(fig_, Z("web: Figure %s", "网页：图 %s") % fig_)


BACK, ROWS = {}, []
for key, (qs, fig_) in QUESTIONS.items():
    n_ = [i for i, k_ in enumerate(MAIN_EN) if k_.startswith(key)]
    assert len(n_) == 1, (key, n_)
    ROWS.append((n_[0], qs, fig_))
    for _, b_ in qs:
        BACK.setdefault(b_, []).append(n_[0])
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def no_style(shape):
    """Without the theme style of the shape: the style carries a shadow that some programs draw even when the shape says it has none."""
    st_ = shape._element.find("{http://schemas.openxmlformats.org/presentationml/2006/main}style")
    if st_ is not None:
        shape._element.remove(st_)


def corner(s_, n, to):
    """The page number of a main slide as the way to its backup slides: a white box with the number, so nothing new is seen on the slide."""
    b = s_.shapes.add_shape(1, Inches(12.42), Inches(7.0), Inches(0.7), Inches(0.42))
    b.fill.solid(); b.fill.fore_color.rgb = WHITE
    b.line.fill.background(); b.shadow.inherit = False
    tf = b.text_frame
    tf.margin_left = Inches(0.08); tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.paragraphs[0].alignment = PP_ALIGN.LEFT
    run(tf.paragraphs[0], str(n), 10, GRAY)
    b.click_action.target_slide = to
    no_style(b)


def own_list(i, qs, fig_):
    """The backup slides of one main slide, on a slide of their own (the user, 2026-12-21: the page number should lead to a list of
    this slide only, with a way back). Large rows to click; at the bottom: back to the main slide, the full index, the page figure."""
    s_ = new(Z("Backup: slide %d, %s", "备用：第 %d 页，%s") % (i + 1, MAIN_TTL[i]), backup=True,
             en="The backup slides of slide %d." % (i + 1), zh="第 %d 页的备用页。" % (i + 1))
    for k_, (text, b_) in enumerate(qs):
        b = s_.shapes.add_shape(5, L + Inches(0.3), T + Inches(0.25 + 0.78 * k_), Inches(7.6), Inches(0.58))
        b.fill.solid(); b.fill.fore_color.rgb = HEAD
        b.line.color.rgb = RGBColor(0xB8, 0xC4, 0xD6); b.line.width = Pt(0.75); b.shadow.inherit = False
        tf = b.text_frame
        tf.word_wrap = False
        tf.margin_left = Inches(0.2); tf.margin_top = tf.margin_bottom = 0
        tf.paragraphs[0].alignment = PP_ALIGN.LEFT
        run(tf.paragraphs[0], text, 18, NAVY)
        b.click_action.target_slide = BACKUPS[b_]
        no_style(b)
    b = s_.shapes.add_shape(5, L + Inches(0.3), T + Inches(0.25 + 0.78 * len(qs) + 0.25), Inches(3.4), Inches(0.58))      # the way back, as large as the rows
    b.fill.solid(); b.fill.fore_color.rgb = NAVY
    b.line.fill.background(); b.shadow.inherit = False
    tf = b.text_frame
    tf.word_wrap = False
    tf.margin_left = Inches(0.2); tf.margin_top = tf.margin_bottom = 0
    tf.paragraphs[0].alignment = PP_ALIGN.LEFT
    run(tf.paragraphs[0], Z("← Back to slide %d", "← 回到第 %d 页") % (i + 1), 18, WHITE)
    b.click_action.target_slide = MAIN[i]
    no_style(b)
    buttons(s_, [(Z("back to slide %d", "回到第 %d 页") % (i + 1), MAIN[i]), (Z("all backup slides", "全部备用页"), IDX)]
            + ([(web_label(fig_), page_at(fig_))] if fig_ else []))
    return s_


y_ = T + Inches(0.02)
for i, qs, fig_ in sorted(ROWS, key=lambda r_: r_[0]):
    corner(MAIN[i], i + 1, BACKUPS[qs[0][1]] if len(qs) == 1 else own_list(i, qs, fig_))
    lab = IDX.shapes.add_shape(1, L, y_, Inches(4.25), Inches(0.25))          # slide number and title: back to that main slide
    lab.fill.solid(); lab.fill.fore_color.rgb = WHITE
    lab.line.fill.background(); lab.shadow.inherit = False
    tf = lab.text_frame
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = Inches(0.03); tf.margin_top = tf.margin_bottom = 0
    tf.paragraphs[0].alignment = PP_ALIGN.LEFT
    run(tf.paragraphs[0], "%d   %s" % (i + 1, MAIN_TTL[i]), 11, NAVY, bold=True)
    lab.click_action.target_slide = MAIN[i]
    no_style(lab)
    y_ = buttons(IDX, [(text, BACKUPS[b_]) for text, b_ in qs] + ([(web_label(fig_), page_at(fig_))] if fig_ else []),
                 x0=L + Inches(4.4), y0=y_, x1=Inches(12.95)) + Inches(0.085)
for b_, slide_ in BACKUPS.items():
    assert b_ in BACK, "no button leads to the backup slide: " + b_
    buttons(slide_, [(Z("back to slide %d", "回到第 %d 页") % (i + 1), MAIN[i]) for i in BACK[b_]]
            + ([(web_label(WEB_FIG[b_]), page_at(WEB_FIG[b_]))] if b_ in WEB_FIG else []))

# saved beside and then swapped in: writing into the open file leaves WPS with slides without pictures
prs.save(PPTX + ".tmp")
os.replace(PPTX + ".tmp", PPTX)
print("wrote %s (%d slides, %d main)" % (os.path.basename(PPTX), n_slide, N_MAIN))
if STILL:
    sys.exit(0)

# ═════════════════════════════════════════════════════════════════ speaker script and outline (English run only)
QA = [
    ("第 13 页：为什么写着 4 次里被标出 4 次？", "Slide 13: what does flagged 4 times of 4 mean?",
     "做这个实验的时候，我把自动修复跑了三圈。所以一共看四次：循环之前一次，每一圈之后各一次。分层只决定我去哪里抽帧来标注，不会让结果偏高或者偏低。这一页只看一圈之后的结果。",
     "In this experiment, I ran the automatic repair for three turns. So we check the flags four times: before the repair, and after each turn. "
     "The layers only decide where I take the frames to label. They don't bias the result. On this slide, we only look at the result after one turn."),
    ("第 14 页：噪声范围是怎么得到的？", "Slide 14: how do you get the noise level?",
     "我用同样的训练帧，换一个随机种子，把同一个模型再训练一次，看有多少张检验帧的对错不一样。按这个比例算，%d 张检验帧里，光是随机就可以差大约 %d 张。第二圈是 %d 到 %d，只差 %d 张，所以在噪声以内。"
     % (t2["frames"], round(LP["seed_band_turn2"]), t2["wrong_before"], t2["wrong_after"], t2["wrong_before"] - t2["wrong_after"]),
     "I trained the same model again, with the same training frames but a different random seed, and compared the two models on the check frames. "
     "From this, on %d check frames, the number of wrong frames can change by about %d just by chance. In turn 2, it goes from %d to %d. That is only %d frames, so it is within the noise."
     % (t2["frames"], round(LP["seed_band_turn2"]), t2["wrong_before"], t2["wrong_after"], t2["wrong_before"] - t2["wrong_after"])),
    ("第 12 页：修复之后有没有新的错帧？", "Slide 12: are there any new wrong frames after the repair?",
     "有，但是很少。第一圈里，%d 帧从错变对，%d 帧从对变错。备用页里有这张表。" % (t1["wrong_to_right"], t1["right_to_wrong"]),
     "Yes, a few. In turn 1, %d wrong frames became right, and %d right frames became wrong. The table is on a backup slide."
     % (t1["wrong_to_right"], t1["right_to_wrong"])),
    ("第 10 页：怎么判断眼睛是闭着的？为什么和后面的眨眼阈值不一样？", "Slide 10: how do you decide that an eye is closed? Why is it not the blink threshold?",
     "修复这一步问的是：这一帧的瞳孔还看不看得见。我们用瞳孔四个点的平均置信度，低于 %.2f 就算闭眼。这些帧不修，也不进训练集。"
     "这里不用上下眼睑的距离，因为这时候眼睑的点本身可能是错的，睁着的眼也会被算成闭眼。"
     "后面的眨眼信号问的是另一件事：眼睛睁没睁开。它用的是最后那个模型的输出。半闭但瞳孔看得见的帧，照常修复。" % CR["confidence_line"],
     "In the repair, the question is whether the pupil can still be seen. We use the mean confidence of the four pupil points. Below %.2f, the frame counts as closed. "
     "We do not repair it, and it does not go into training. We do not use the eyelid distance here, because at this stage the eyelid points themselves can be wrong, "
     "and then an open eye looks closed. The blink signal later asks a different question, whether the eye is open, and it uses the output of the final model. "
     "A half-closed eye with a visible pupil is repaired like any other frame." % CR["confidence_line"]),
    ("第 9 页：形状检查具体是怎么做的？", "Slide 9: how does the shape check work?",
     "分两部分。瞳孔的 4 个点，量的是它们相对于同一帧的眼角和眼睑的位置。眼角，是和整个视频里通常的眼睛比：眼宽、角度、中心位置。"
     "眼睑的点，量的是它们相对于眼角的位置。每个量允许的范围都来自人工标注。修复之后所有的量都在范围内，才保留这次修复。",
     "It has two parts. For the four pupil points, we measure where they sit relative to the corners and the eyelids of the same frame. "
     "For the corners, we compare with the usual eye of the whole video: its width, its angle and its centre. For the eyelid points, we measure them relative to the corners. "
     "For every quantity, the allowed range comes from the human labels. A repair is kept only if all of them are inside the range."),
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
     "还没有试过。大部分阈值用眼宽做单位，不是像素，所以应该能直接用，但这一点还需要验证。",
     "We have not tested that. Most thresholds are in units of the eye width, not pixels, so they should carry over. But this still needs to be checked."),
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
    ("第 17 页：为什么换骨干网络，而不是换随机种子？", "Slide 17: why different backbones, and not only different random seeds?",
     "我们在一个视频上试过两个随机种子，它们错的帧几乎一样，所以投票帮助不大。初步看了两个视频，ResNet-50 和 HRNet-W32 有一部分错在不同的帧上，所以换骨干网络值得试。",
     "We tried two random seeds on one video, and they were wrong on almost the same frames, so voting would not help much. "
     "In a first look at two videos, ResNet-50 and HRNet-W32 were partly wrong on different frames. So different backbones are worth trying."),
    ("第 16 页：没睁开就是眨眼吗？", "Slide 16: is not open the same as a blink?",
     "不一定。有些视频里，小鼠的眼睛会很长时间半闭着，这些帧也算没睁开。眨眼是很短的、往下的尖刺。",
     "Not always. In some videos, the mouse keeps the eye half closed for a long time, and these frames also count as not open. A blink is a short, sharp dip."),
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
         "脱稿的办法：每一页的话都按屏幕上的顺序讲（标题 → 图 → 要点从上到下 → 最后一句结论），讲稿里的每句话在屏幕上都有对应的东西。"
         "每页的“看屏幕的顺序”就是这一页的提纲：眼睛按这个顺序看屏幕，看到哪里说哪里。", "",
         "时间（秒）：" + "，".join("%d %s%s %d" % (x["n"], "★" if x["star"] else "", x["title"], x["sec"]) for x in main) + "；合计约 %d 秒（不含 ★：%d 秒）。" % (full, short), ""]
    for x in main:
        o += ["---", "", "## Slide %d: %s%s（约 %d 秒）" % (x["n"], "★ " if x["star"] else "", x["title"], x["sec"]), ""]
        if x["cue"]:
            o += ["*%s*" % x["cue"], ""]
        if x["order"]:
            o += ["*看屏幕的顺序：%s*" % x["order"], ""]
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
          "10. Whole video (video %d): %.1f%% wrong at the plateau, %.1f%% after one turn; upper limit about %d%%." % (LY["video"], LY["plateau_pct"], LY["loop_pct"], round(LY["loop_hi"])),
          "11. 20 labels + one turn of the loop (4 videos): %.1f to %.1f%% wrong; median error %s to %s points of the eye width higher." % (WV["direct_min"], WV["direct_max"], gap_lo, gap_hi),
          "12. Outputs: area error %.1f%%; open or not open agrees with the labeler on %d%% (Pluto) and %d%% (Terra)." % (AR["four_pct"], BK["Pluto"]["accuracy_pct"], BK["Terra"]["accuracy_pct"]),
          "", "Only for the ★ slides: repaired frames alone %d to %d (unflagged alone %d, both %d); second turn %d to %d, no effect seen."
          % (TS["start"], TS["repaired_only"], TS["ordinary_only"], TS["both"], t2["wrong_before"], t2["wrong_after"]), "",
          "## Fixed phrases / 固定说法", "",
          "- wrong frame = error above %d%% of the eye width (never another definition)" % line_pct,
          "- \"flag %.1f%% of all frames (fitting + PCA)\": always name the two signals, side by side" % FD["either"]["flagged_pct"],
          "- \"repaired frames alone in training are effective\"; the three versions are close, we do not rank them",
          "- turn 2: \"no effect seen\"; more turns: the median error on the truth frames rises, so we use one turn",
          "- turn 3 on its own check frames (backup table only): \"not judged yet\"",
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
