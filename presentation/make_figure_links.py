import os,sys,re
root=sys.argv[1]; figs="5-4 6-1 7-1 9-1 9-3 9-4 9-5 9-6 9-7 9-8 9-11 9-31 9-34 9-37".split()
os.makedirs(root+"/fig",exist_ok=True)
T='''<!DOCTYPE html>
<html lang="%(lang)s"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>%(label)s</title>
<style>html,body{margin:0;height:100%%;overflow:hidden}iframe{border:0;width:100%%;height:100%%;display:block}</style></head>
<body><iframe id="p" src="../%(page)s" title="%(label)s"></iframe>
<script>
// opens the project page at %(label)s; the address has no "#", which some slide programs do not pass on
var f = document.getElementById("p"), tag = "%(tag)s", moved = false;
function go() {
  var d = f.contentDocument, t = d && d.querySelectorAll("figcaption .tag");
  if (moved || !t) return;
  for (var i = 0; i < t.length; i++) if (t[i].textContent.trim() === tag && t[i].getClientRects().length) {
    var g = t[i].closest("figure") || t[i];
    f.contentWindow.scrollTo({top: g.getBoundingClientRect().top + f.contentWindow.pageYOffset - 12, behavior: "instant"});
    return;
  }
}
f.addEventListener("load", function () {
  ["wheel", "touchstart", "keydown", "mousedown"].forEach(function (e) { f.contentWindow.addEventListener(e, function () { moved = true; }); });
  f.contentWindow.focus();
  go(); [200, 600, 1200, 2500].forEach(function (ms) { setTimeout(go, ms); });   // again while pictures above still load
});
</script></body></html>
'''
for k in figs:
    for page,tag,label,lang,suf in (("index_en.html","Figure %s:"%k,"Figure "+k,"en",""),("index.html","图 %s："%k,"图 "+k,"zh","_zh")):
        src=open(root+"/"+page,encoding="utf-8").read()
        assert src.count('<span class="tag">%s</span>'%tag)==1,(page,tag,src.count('<span class="tag">%s</span>'%tag))
        open(root+"/fig/%s%s.html"%(k,suf),"w",encoding="utf-8").write(T%dict(lang=lang,page=page,tag=tag,label=label))
print(len(figs)*2,"files")
