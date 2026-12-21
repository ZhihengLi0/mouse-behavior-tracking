"""Checks on the finished talk. Run with /Users/lizhiheng/miniforge3/bin/python check_talk.py

1. every number on a slide or in the English speech is a number of stats.json (in one of its usual roundings)
   or is on the short list below, where each entry says what it is;
2. the fixed wording rules (key words that must not appear, flagged share named with its algorithm);
3. words and seconds per slide, the two totals, mean sentence length, words on each main slide;
4. the PDFs have as many pages as the decks have slides, and the text of the Chinese PDF is really Chinese.
Exit code 1 if a check fails.
"""
import json, os, re, subprocess, sys
from pptx import Presentation

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "MouseEyeTracking_MitraLab_202612"
WPM = 112.0
fails, notes = [], []


def fail(msg):
    fails.append(msg)


# ───────────────────────────────────────────────────────────── texts
def slide_texts(path):
    out = []
    for s in Presentation(path).slides:
        parts = []
        for sh in s.shapes:
            if sh.has_text_frame:
                parts.append(sh.text_frame.text)
            if getattr(sh, "has_table", False) and sh.has_table:
                for r in sh.table.rows:
                    for c in r.cells:
                        parts.append(c.text_frame.text)
        notes_ = s.notes_slide.notes_text_frame.text if s.has_notes_slide else ""
        out.append(("\n".join(parts), notes_))
    return out


en = slide_texts(os.path.join(HERE, NAME + ".pptx"))
zh = slide_texts(os.path.join(HERE, NAME + "_zh.pptx"))
md = open(os.path.join(HERE, "speech_script.md"), encoding="utf-8").read()
blocks = re.split(r"\n## ", md)
speech = {}                                     # slide number -> (title, starred, English text)
for b in blocks:
    m = re.match(r"Slide (\d+): (★ )?(.*?)（约 (\d+) 秒）", b)
    if m:
        e = re.search(r"\*\*English\*\*: (.*)", b)
        speech[int(m.group(1))] = (m.group(3), bool(m.group(2)), e.group(1).replace("**", "") if e else "", int(m.group(4)))
n_main = len(speech)
english_all = "\n".join(re.findall(r"\*\*English\*\*: (.*)", md)).replace("**", "")
english_all += "\n" + "\n".join(l for l in md.split("\n") if l.startswith("English: "))

# ───────────────────────────────────────────────────────────── 1. numbers
st = json.load(open(os.path.join(HERE, "stats.json"), encoding="utf-8"))
allowed = set()


def add(x):
    if isinstance(x, bool):
        return
    if isinstance(x, (int, float)):
        v = float(x)
        for r in (round(v), round(v, 1), round(v, 2), round(v / 1e6, 1), round(v / 60.0), round(v / 60.0, 1), round(v, -2), round(v / 1000.0, 1)):
            allowed.add(round(float(r), 4))
        allowed.add(round(abs(v), 4))
    elif isinstance(x, dict):
        for k, v in x.items():
            add(v)
            if re.fullmatch(r"-?\d+(\.\d+)?", str(k)):
                add(float(k))
    elif isinstance(x, (list, tuple)):
        allowed.add(float(len(x)))
        for v in x:
            add(v)
    elif isinstance(x, str):
        for t in re.findall(r"\d+(?:\.\d+)?", x):
            allowed.add(round(float(t), 4))


add(st)
# Numbers that are not results: what each one is.
OTHER = {
    "counting on the slides: steps 1 to 5 of the pipeline, panel numbers, turns 1 to 3, 'four points', 'two questions'": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "settings stated in words: 20 labels per step, 30th frame, 14% line, 95% intervals, 20% (within 20% of the plateau), 100%": [20, 30, 14, 95, 100, 40],
    "model names and settings: ResNet-50, HRNet-W32, batch 2, 120 epochs, 928 x 736 px, 60 frames per second": [50, 32, 120, 928, 736, 60, 2026, 12],
    "related work: DeepFly3D 2019 (7 cameras, about 6,000 frames corrected by hand), Lightning Pose group 2025, about 100 papers surveyed, 70 read": [2019, 7, 6000, 2025, 100, 70],
    "talk logistics in the script header: 15 and 20 minute versions, 112 words per minute": [15, 112],
    "from the page text, not from a table of this folder: 5 backbones, 5 or 10 first labels, median filters of 5 and 31 frames, 13% to 30% (range of the line figure), 5% to 30%": [5, 31, 13],
    "the clip: 8 s at half speed": [8, 0.5],
    "backup slide on the pupil area, spoken example: a point 5 px off makes the height 10 px off": [5, 10],
    "figure numbers of the project page on the web buttons (9-22, 9-31, 9-34, 9-37, 9-38); PCA threshold = 3.9 times the video's median": [22, 31, 34, 37, 38, 3.9],
    "backup slide on the check by eye: 358 frames shown = 174 repaired + 184 still flagged, both in stats.json (results/flag_and_repair/README.md, spot check by eye)": [358],
}
for why, vals in OTHER.items():
    for v in vals:
        allowed.add(float(v))


def numbers(text):
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)                 # 1,330 -> 1330
    text = re.sub(r"\b(PT|PB|PL|PR|ET|EB|NC|TC)\b", " ", text)
    return [float(t) for t in re.findall(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?", text)]


unknown = {}
for i, (t, _) in enumerate(en, 1):
    for v in numbers(t):
        if round(v, 4) not in allowed and v != i:                 # v == i: the slide number
            unknown.setdefault("slide %d" % i, []).append(v)
for i, (_, _, e, _) in speech.items():
    for v in numbers(e):
        if round(v, 4) not in allowed:
            unknown.setdefault("speech %d" % i, []).append(v)
for k, v in unknown.items():
    fail("number not in stats.json or the list: %s %s" % (k, v))

# ───────────────────────────────────────────────────────────── 2. wording
all_en = "\n".join(t for t, _ in en) + "\n" + "\n".join(n for _, n in en) + "\n" + english_all
all_zh = "\n".join(t for t, _ in zh) + "\n" + md
BANNED_EN = [r"pseudo", r"\bold rule\b", r"\bnew rule\b", r"\bnobody (has|else)\b", r"\bno one (has|else)\b", r"\bdrop(s|ped|ping)?\b", r"\bround \d", r"\bv\d\.\d",
             r"second era", r"does not support", r"recommendation letter", r"\bvisa\b", r"\bSlack\b"]
BANNED_ZH = ["伪标签", "旧规则", "新规则", "不支持修复", "推荐信", "签证"]
for pat in BANNED_EN:
    m = re.search(pat, all_en, flags=re.I)
    if m:
        fail("banned wording (English): %r near %r" % (pat, all_en[max(0, m.start() - 40):m.end() + 40].replace("\n", " ")))
for w in BANNED_ZH:
    if w in all_zh:
        fail("banned wording (Chinese): %s" % w)
for i, (t, _) in enumerate(en, 1):
    ttl = t.split("\n")[0]
    if re.search(r"[—–→]|->", ttl):
        fail("dash or arrow in the title of slide %d: %s" % (i, ttl))
# a flagged share must name its algorithm on the same line
for src, text in (("slides", "\n".join(t for t, _ in en)), ("speech", english_all)):
    for sent in re.split(r"(?<=[.!?])\s+|\n", text):
        if re.search(r"flag", sent, flags=re.I) and re.search(r"\d+(\.\d+)?\s*(%|percent)", sent) and not re.search(r"wrong|right|check", sent, flags=re.I):
            if not re.search(r"fitting|PCA", sent):
                fail("flagged share without its algorithm (%s): %s" % (src, sent.strip()[:140]))
if not re.search(r"did not find identical work", all_en):
    fail("the novelty sentence 'we did not find identical work' is missing")
if not re.search(r"no effect seen", all_en) or not re.search(r"not judged yet", all_en):
    fail("'no effect seen' (turn 2) or 'not judged yet' (turn 3) is missing")

# ───────────────────────────────────────────────────────────── 3. length
tot = tot15 = 0
print("slide  words   sec  on-slide words  title")
for i in sorted(speech):
    ttl, star, e, sec = speech[i]
    w = len(e.split())
    tot += w
    tot15 += 0 if star else w
    body = en[i - 1][0].split("\n", 1)
    on = len(re.findall(r"[A-Za-z0-9%.,']+", body[1] if len(body) > 1 else ""))
    print("%4d%s %6d %5d %10d      %s" % (i, "*" if star else " ", w, sec, on, ttl))
    if abs(w / WPM * 60 - sec) > 5:
        fail("slide %d: %d words is not about %d s at %d words per minute" % (i, w, sec, WPM))
sents = [s for s in re.split(r"(?<=[.!?])\s+", " ".join(speech[i][2] for i in sorted(speech))) if s.strip()]
mean_len = sum(len(s.split()) for s in sents) / float(len(sents))
long_ = [s for s in sents if len(s.split()) > 28]
print("20-minute version: %d words = %.1f min; 15-minute version: %d words = %.1f min" % (tot, tot / WPM, tot15, tot15 / WPM))
print("sentences: %d, mean length %.1f words, longest %d words" % (len(sents), mean_len, max(len(s.split()) for s in sents)))
if not 17.5 <= tot / WPM <= 20.0:
    fail("20-minute version is %.1f min" % (tot / WPM))
if not 14.0 <= tot15 / WPM <= 16.0:
    fail("15-minute version is %.1f min" % (tot15 / WPM))
if mean_len > 13:
    fail("mean sentence length %.1f words is above 13" % mean_len)
for s in long_:
    notes.append("long sentence (%d words): %s" % (len(s.split()), s[:110]))

# ───────────────────────────────────────────────────────────── 4. files
if len(en) != len(zh):
    fail("the two decks have different numbers of slides: %d and %d" % (len(en), len(zh)))
for i, ((_, n1), (_, n2)) in enumerate(zip(en, zh), 1):
    if not n1.strip() or not n2.strip():
        fail("slide %d has no speaker notes" % i)
for f, n in ((NAME + ".pdf", len(en)), (NAME + "_zh.pdf", len(zh))):
    p = os.path.join(HERE, f)
    if not os.path.exists(p):
        fail("missing %s (run make_pdf.sh)" % f)
        continue
    info = subprocess.run(["/opt/homebrew/bin/pdfinfo", p], capture_output=True, text=True).stdout
    pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
    if pages != n:
        fail("%s has %d pages, the deck has %d slides" % (f, pages, n))
    if os.path.getmtime(p) < os.path.getmtime(p[:-4] + ".pptx"):
        fail("%s is older than its deck (run make_pdf.sh)" % f)
txt = subprocess.run(["/opt/homebrew/bin/pdftotext", os.path.join(HERE, NAME + "_zh.pdf"), "-"], capture_output=True, text=True).stdout
if len(re.findall(r"[一-鿿]", txt)) < 2000:
    fail("the Chinese PDF has almost no Chinese characters: the fonts were not found when it was made")
fonts = subprocess.run(["/opt/homebrew/bin/pdffonts", os.path.join(HERE, NAME + ".pdf")], capture_output=True, text=True).stdout
if "Arial" not in fonts:
    fail("the English PDF is not set in Arial")
for f in ("speech_script.pdf", "speech_script_en.pdf", "one_page_storyline.md", "outline.md", "figures/demo_frame.jpg"):
    if not os.path.exists(os.path.join(HERE, f)):
        fail("missing %s" % f)
if not os.path.exists(os.path.join(HERE, "figures", "demo_clip.mp4")):
    notes.append("figures/demo_clip.mp4 is not here: slide 3 shows the still frame only (make_demo_clip.py makes the clip)")

print("%d slides (%d main), %d numbers allowed from stats.json and the list" % (len(en), n_main, len(allowed)))
for n in notes:
    print("note:", n)
for f in fails:
    print("FAIL:", f)
print("all checks passed" if not fails else "%d checks failed" % len(fails))
sys.exit(1 if fails else 0)
