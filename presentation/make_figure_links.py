import os,sys,re
root=sys.argv[1]; figs="2-1 4-2 5-2 5-4 6-1 7-1 8-1 9-1 9-2a 9-3 9-4 9-5 9-6 9-7 9-8 9-10 9-11 9-19 9-22 9-29 9-31 9-34 9-36 9-37 9-38 12-2".split()
os.makedirs(root+"/fig",exist_ok=True)
T='''<!DOCTYPE html>
<html lang="%(lang)s"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>%(label)s</title>
<style>html,body{margin:0;height:100%%;overflow:hidden}iframe{border:0;width:100%%;height:100%%;display:block}</style></head>
<body><iframe id="p" src="../%(page)s" title="%(label)s"></iframe>
<script>
// opens the project page at %(label)s; the address has no "#", which some slide programs do not pass on.
// It moves as soon as the figure is in the page, without waiting for the pictures, and stays on the figure while the
// pictures above it still load, until the reader scrolls, clicks or presses a key.
var f = document.getElementById("p"), tag = "%(tag)s", moved = false, seen = null, done = 0, g = null;
var timer = setInterval(function () {
  var d = f.contentDocument, w = f.contentWindow;
  if (!d || !d.body || d.URL === "about:blank") return;
  if (seen !== d) {
    seen = d; g = null;
    ["wheel", "touchstart", "keydown", "mousedown"].forEach(function (e) { w.addEventListener(e, function () { moved = true; }, {passive: true}); });
    w.focus();
  }
  if (moved) return clearInterval(timer);
  if (!g) {
    var t = d.querySelectorAll("figcaption .tag");
    for (var i = 0; i < t.length; i++) if (t[i].textContent.trim() === tag && t[i].getClientRects().length) { g = t[i].closest("figure") || t[i]; break; }
    if (!g) return;
  }
  var y = g.getBoundingClientRect().top - 12;
  if (Math.abs(y) > 2) w.scrollTo({top: w.pageYOffset + y, behavior: "instant"});
  if (d.readyState === "complete" && ++done > 30) clearInterval(timer);   // 3 s after everything has loaded
}, 100);
</script></body></html>
'''
for k in figs:
    for page,tag,label,lang,suf in (("index_en.html","Figure %s:"%k,"Figure "+k,"en",""),("index.html","图 %s："%k,"图 "+k,"zh","_zh")):
        src=open(root+"/"+page,encoding="utf-8").read()
        assert src.count('<span class="tag">%s</span>'%tag)==1,(page,tag,src.count('<span class="tag">%s</span>'%tag))
        open(root+"/fig/%s%s.html"%(k,suf),"w",encoding="utf-8").write(T%dict(lang=lang,page=page,tag=tag,label=label))
print(len(figs)*2,"files")
