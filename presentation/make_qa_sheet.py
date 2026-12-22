#!/usr/bin/env python3
"""Question-and-answer sheet for the talk, English beside Chinese, to read offline or print.

    python make_qa_sheet.py      -> qa_sheet.html   (make_pdf.sh prints it to qa_sheet.pdf)

Nothing is written by hand here: the answers are the ones of speech_script.md (the backup slides with a spoken answer
and the list of likely questions), and the slide a backup belongs to is read from its "back to slide N" button in the
English deck; Chinese titles come from the Chinese deck. Run build_pptx.py and build_pptx.py --zh first.
"""
import html
import os
import re

from pptx import Presentation

HERE = os.path.dirname(os.path.abspath(__file__))
md = open(os.path.join(HERE, "speech_script.md"), encoding="utf-8").read()
prs = Presentation(os.path.join(HERE, "MouseEyeTracking_MitraLab_202612.pptx"))
slides = list(prs.slides)
slides_zh = list(Presentation(os.path.join(HERE, "MouseEyeTracking_MitraLab_202612_zh.pptx")).slides)


def texts(sl):
    return [sh.text_frame.text for sh in sl.shapes if sh.has_text_frame and sh.text_frame.text.strip()]


TITLE = {}                                  # slide number -> title
BACK = {}                                   # backup slide number -> main slide numbers
for n, sl in enumerate(slides, 1):
    t = texts(sl)
    TITLE[n] = t[0] if t else ""
    for x in t:
        m = re.match(r"back to slide (\d+)$", x.strip())
        if m:
            BACK.setdefault(n, []).append(int(m.group(1)))
N_MAIN = min(BACK) - 2                      # the index sits between the main slides and the first backup slide
TITLE_ZH = {n: (texts(sl) or [""])[0] for n, sl in enumerate(slides_zh, 1)}      # the same slide in the Chinese deck
assert len(slides) == len(slides_zh)


def bold(s):
    return re.sub(r"\*\*(.+?)\*\*", r"\1", s)


rows = {}                                   # main slide number (0 = general) -> [(question en, question zh, answer en, answer zh, backup page)]
sec_b = md.split("## 备用页 / Backup slides")[1].split("\n---")[0]
for m in re.finditer(r"\*\*(\d+)\. Backup: (.+?)\*\*\n中文：(.*)\nEnglish: (.*)", sec_b):
    n, ttl, zh, en = int(m.group(1)), m.group(2), bold(m.group(3)), bold(m.group(4))
    if n not in BACK or len(re.findall(r"[.?!](?:\s|$)", en)) < 2:      # a one-line label is not an answer
        continue
    rows.setdefault(BACK[n][0], []).append((ttl[0].upper() + ttl[1:], TITLE_ZH[n].replace("备用：", ""), en, zh, n))
sec_q = md.split("## 可能被问的问题 / Likely questions")[1].split("\n---")[0]
for m in re.finditer(r"\*\*Q\d+\. (.+?) / (.+?)\*\*\n中文：(.*)\nEnglish: (.*)", sec_q):
    qz, qe, zh, en = m.groups()
    k = re.match(r"Slide (\d+): ", qe)
    rows.setdefault(int(k.group(1)) if k else 0, []).append((re.sub(r"^Slide \d+: ", "", qe), re.sub(r"^第 \d+ 页：", "", qz), bold(en), bold(zh), None))
for k in rows:                              # a first letter in capitals for the questions cut out of "Slide N: ..."
    rows[k] = [(a[0].upper() + a[1:], b, c, d, e) for a, b, c, d, e in rows[k]]

E = html.escape
o = ["<!doctype html><html><head><meta charset='utf-8'><title>Q&amp;A sheet</title><style>",
     "@page{size:Letter;margin:11mm 10mm}",
     "body{font:9.4pt/1.32 Arial,'PingFang SC','Microsoft YaHei',sans-serif;color:#222;margin:0}",
     "h1{font-size:14pt;color:#1F3864;margin:0 0 2pt}p.sub{margin:0 0 6pt;color:#555;font-size:8.6pt}",
     "h2{font-size:10.5pt;color:#fff;background:#1F3864;margin:7pt 0 0;padding:2pt 5pt;break-after:avoid}",
     "table{width:100%;border-collapse:collapse}td{vertical-align:top;padding:3pt 5pt;border-bottom:0.5pt solid #c9ced6;width:50%}",
     "tr{break-inside:avoid}b.q{color:#1F3864}span.pg{color:#C0392B;font-weight:bold;white-space:nowrap}",
     "</style></head><body>",
     "<h1>Mouse eye tracking talk: questions and answers / 可能被问到的问题和答法</h1>",
     "<p class='sub'>Left: what to say. Right: the same in Chinese. <span class='pg'>→ 28</span> = the backup slide for it: in the slide show, type the number and press Return "
     "(or click the page number of the main slide; slide %d is the index). 左边是要说的英文，右边是中文对照；红色数字是对应的备用页页码，放映时敲数字再按回车就跳过去。</p>" % (N_MAIN + 1)]
for k in sorted(rows, key=lambda x: (x == 0, x)):
    o.append("<h2>%s</h2><table>" % (E("Slide %d · %s · %s" % (k, TITLE[k], TITLE_ZH[k])) if k else "General questions · 一般的问题"))
    for qe, qz, en, zh, pg in rows[k]:
        tag = " <span class='pg'>→ %d</span>" % pg if pg else ""
        o.append("<tr><td><b class='q'>%s</b>%s<br>%s</td><td><b class='q'>%s</b><br>%s</td></tr>" % (E(qe), tag, E(en), E(qz) if qz else "&nbsp;", E(zh)))
    o.append("</table>")
o.append("</body></html>")
open(os.path.join(HERE, "qa_sheet.html"), "w", encoding="utf-8").write("\n".join(o))
print("wrote qa_sheet.html: %d questions on %d slides" % (sum(len(v) for v in rows.values()), len(rows)))
