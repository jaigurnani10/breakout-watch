"""Redraw docs/og.png, the picture shown when a link to the site is shared, with this week's top players."""
import json, os, tempfile
from playwright.sync_api import sync_playwright

DOCS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs")
d = json.load(open(os.path.join(DOCS, "data.json"))); n = json.load(open(os.path.join(DOCS, "nfl.json")))
nba = sorted(d["players"], key=lambda p: -p["prob"])[:3]; nfl = n["players"][:3]
esc = lambda t: t.replace("&", "&amp;").replace("<", "&lt;")
row = lambda p, c: f'<div class="r"><span>{esc(p["player"])}</span><b style="color:{c}">{round(p["prob"]*100)}%</b></div>'
html = f'''<!doctype html><html><head><meta charset="utf-8"><style>
body{{margin:0;width:1200px;height:630px;font-family:"DejaVu Sans",sans-serif;background:#17120f;color:#fff;display:flex;flex-direction:column}}
.top{{padding:46px 60px 0}} h1{{font-size:68px;margin:0;letter-spacing:-1px}} p{{font-size:28px;margin:10px 0 0;opacity:.8}}
.g{{display:grid;grid-template-columns:1fr 1fr;gap:28px;padding:34px 60px 0}}
.c{{border-radius:16px;padding:20px 26px;background:#241d19}} .c h2{{margin:0 0 10px;font-size:26px;letter-spacing:3px}}
.nba{{border-top:8px solid #d9541e}} .nfl{{border-top:8px solid #2f7d32}}
.r{{display:flex;justify-content:space-between;font-size:30px;padding:6px 0}} .r b{{font-size:34px}}
.f{{margin-top:auto;padding:0 60px 30px;font-size:22px;opacity:.7}}
</style></head><body><div class="top"><h1>Breakout Watch</h1><p>Which young NBA and NFL players become stars</p></div>
<div class="g"><div class="c nba"><h2>NBA</h2>{"".join(row(p, "#ff8a5c") for p in nba)}</div><div class="c nfl"><h2>NFL</h2>{"".join(row(p, "#86d391") for p in nfl)}</div></div>
<div class="f">Every prediction locked and graded · Built by Jai</div></body></html>'''
with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
    f.write(html)
with sync_playwright() as pw:
    b = pw.chromium.launch(); pg = b.new_page(viewport={"width": 1200, "height": 630})
    pg.goto("file://" + f.name); pg.screenshot(path=os.path.join(DOCS, "og.png")); b.close()
os.unlink(f.name)
print("updated docs/og.png")
