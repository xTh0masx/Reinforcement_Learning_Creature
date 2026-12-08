"""Rebuilds slides 15-17: bewertung (click highlights), lernkurve (pictures at the curve, one line per click, no SMIL),
zeiten (timeline of the training days). Appends the styles to the served deck.css."""
import datetime
import json
import os
import re
import subprocess
import sys

SCR = os.path.dirname(os.path.abspath(__file__))
SERVED = os.path.join(SCR, "artifact-files", "cadf7767-032c-423f-a3c5-ced5149f42f6", "project")
DECK = os.path.join(SCR, "deck", "project")

# ------------------------------------------------------------------------------------------------ 15 bewertung
subprocess.run([sys.executable, os.path.join(SCR, "gen_bewertung.py")], check=True)
p = os.path.join(DECK, "slides", "bewertung.html")
s = open(p, encoding="utf-8").read()


def mark(row_label, idx, cols=None):
    """Add a click highlight (fragment 'mark', index idx) to the cells of one row (all or the given columns 1..4)."""
    global s
    m = re.search(r'<p class="hm-v r" style="--i:(\d+)">' + re.escape(row_label) + r'</p>((?:<p class="(?:fragment mark )?hm-c[^"]*" style="--i:\d+"(?: data-fragment-index="\d+")?>[^<]*</p>){4})', s)
    assert m, row_label
    cells = re.findall(r'<p class="[^"]*" style="--i:\d+"[^>]*>[^<]*</p>', m.group(2))
    new = []
    for k, c in enumerate(cells, 1):
        if cols is None or k in cols:
            c = c.replace('class="hm-c', 'class="fragment mark hm-c', 1).replace('">', f'" data-fragment-index="{idx}">', 1)
        new.append(c)
    s = s.replace(m.group(2), "".join(new), 1)


# the two tables have rows with the same labels: work on each half separately
half = s.index('<p class="hm-title blue')
myr, dc = s[:half], s[half:]
s = dc
mark("v6", 1); mark("v8", 1); mark("v12 ★", 3)
dc = s
s = myr
for v in ("v1", "v2", "v3", "v4", "v5", "v9", "v10", "v10 ★"):
    mark(v, 2, cols={3})
mark("v10 ★", 3, cols={1, 2, 4})
myr = s
s = myr + dc
callouts = """<p class="callout fragment" data-fragment-index="1">DC v6 und v8: neue, genauere Körper – Tempo und Rumpf brechen ein.</p>
<p class="callout fragment" data-fragment-index="2">Myrranox: Der Takt ist in jeder Version die Schwachstelle.</p>
<p class="callout fragment" data-fragment-index="3">★ Freigegeben: DC v12 mit 61,6 %, Myrranox v10 mit 26,5 %.</p>
"""
s = s.replace("<aside>", callouts + "<aside>", 1)
s = s.replace("Grün ist gut, gelb mittel, rot schwach.", "Grün ist gut, gelb mittel, rot schwach. Drei Klicks heben die wichtigsten Stellen hervor.", 1)
open(p, "w", encoding="utf-8").write(s)

# ------------------------------------------------------------------------------------------------ 16 lernkurve
SX, SY = 128, 290                    # the chart's place on the slide (svg 1664 x 580)
grid = ('<g stroke="#ECE7D9" stroke-opacity="0.12" stroke-width="2">'
        '<path d="M90 540 L1630 540"/><path d="M90 397.1 L1630 397.1"/><path d="M90 254.3 L1630 254.3"/><path d="M90 111.4 L1630 111.4"/></g>')
DC_PTS = [(120, 107.9), (254.5, 192.9), (389.1, 62.9), (523.6, 115), (658.2, 155.7), (792.7, 522.1), (1061.8, 452.1),
          (1196.4, 333.6), (1465.5, 308.6), (1600, 100)]
MY_PTS = [(120, 244.3), (254.5, 310), (389.1, 377.1), (523.6, 215), (658.2, 197.1), (1196.4, 332.1), (1330.9, 237.9)]


def star(cx, cy, color):
    pts = []
    import math
    for k in range(10):
        r = 26 if k % 2 == 0 else 11
        a = -math.pi / 2 + k * math.pi / 5
        pts.append(f"{cx + r * math.cos(a):.1f} {cy + r * math.sin(a):.1f}")
    return f'<path d="M{" L".join(pts)} Z" fill="#F2EDE1" stroke="{color}" stroke-width="4"/>'


def line_svg(pts, color, star_at, cls, label):
    d = "M" + " L".join(f"{x} {y}" for x, y in pts)
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="9"/>' for x, y in pts)
    return (f'<svg class="chart {cls}" width="1664" height="580" viewBox="0 0 1664 580" aria-label="{label}">'
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="7" stroke-linejoin="round" stroke-linecap="round"/>'
            f'<g fill="{color}">{dots}</g>{star(*star_at, color)}</svg>')


def thumb(img, cap, cls, left, top, idx, alt):
    return (f'<div class="thumb fragment" data-fragment-index="{idx}" style="left:{left}px; top:{top}px">'
            f'<img class="thumb-img {cls}" src="/_blob/{img}" alt="{alt}"><p class="thumb-cap">{cap}</p></div>')


lk = f"""<section id="lernkurve" class="forest">
<p class="eyebrow r" style="--i:0">Lernkurve</p>
<h2 class="r" style="--i:1">363 Gehirne im selben Test</h2>
<svg class="chart" width="1664" height="580" viewBox="0 0 1664 580" aria-hidden="true">{grid}</svg>
<div class="ylabels">
<p class="ylab" style="top:814px">0 %</p>
<p class="ylab" style="top:671px">20 %</p>
<p class="ylab" style="top:528px">40 %</p>
<p class="ylab" style="top:385px">60 %</p>
</div>
<div class="xlabels">
<p>v1</p><p>v2</p><p>v3</p><p>v4</p><p>v5</p><p>v6</p><p>v7</p><p>v8</p><p>v9</p><p>v10</p><p>v11</p><p>v12</p>
</div>
{line_svg(DC_PTS, "#86AEE6", (1600, 100), "fragment", "DC: Lauf-Qualität des besten Gehirns je Version, von 60 Prozent über den Einbruch in Version 6 und 8 auf 61,6 Prozent in Version 12").replace('class="chart fragment"', 'class="chart fragment" data-fragment-index="1"')}
{line_svg(MY_PTS, "#E59A1E", (1330.9, 350.7), "fragment", "Myrranox: Lauf-Qualität des besten Gehirns je Version zwischen 23 und 48 Prozent, freigegeben Version 10 mit 26,5 Prozent").replace('class="chart fragment"', 'class="chart fragment" data-fragment-index="2"')}
{thumb("0d2e314fa0c9d491a51c2387355fa5a0", '<b class="blue">DC v1</b> · Osterhase', "th-blue", 270, 255, 1, "DC Version 1 hüpft mit beiden Hinterbeinen")}
{thumb("67144597e0de8765cd9f89890929a0b0", '<b class="blue">DC v8</b> · Handstand', "th-blue", 950, 612, 1, "DC Version 8 im Handstand")}
{thumb("962307a1fdeb69cfd9c24fd429287fc6", '<b class="blue">DC v12 ★</b> · 61,6 %', "th-blue", 1570, 196, 1, "DC Version 12 geht ruhig im Schritt")}
{thumb("68fc5fde49675cf8556159270fb29b36", '<b class="amber">Myr. v1</b> · Trippeln', "th-amber", 230, 680, 2, "Myrranox Version 1 trippelt mit Vorderbeinen in der Luft")}
{thumb("a194fb81741832bd9afe6327f942d416", '<b class="amber">Myr. v9</b> · Schubkarre', "th-amber", 1215, 668, 2, "Myrranox Version 9 als Schubkarre")}
{thumb("833577cc4685e33b5bcc17184569006e", '<b class="amber">Myr. v10 ★</b> · 26,5 %', "th-amber", 1490, 668, 2, "Myrranox Version 10 läuft im Dreifuss-Gang")}
<aside>Weil sich die Belohnung zwischen den Versionen ständig änderte, habe ich alle 363 gespeicherten Gehirne im selben Test geprüft: gehen mit 0,6 Meter pro Sekunde. Gezeigt ist das beste Gehirn je Version. Klick: der DC. Version 1 lief schon ordentlich, hüpfte aber wie ein Osterhase. Mit neuen, genaueren Körpern brach er in Version 6 und 8 ein – der Handstand. Version 12 erreicht wieder 61,6 Prozent und läuft wie ein Raubtier. Klick: das Myrranox. Version 1 trippelte auf drei Beinen, Version 9 lief wie eine Schubkarre, Version 10 läuft wie ein Insekt – mit 26,5 Prozent, weil sein Takt unregelmäßig ist.</aside>
</section>
"""
open(os.path.join(DECK, "slides", "lernkurve.html"), "w", encoding="utf-8").write(lk)

# ------------------------------------------------------------------------------------------------ 17 zeiten
segs = json.load(open(os.path.join(SCR, "segments.json")))
DAYS = [datetime.date(2026, 9, d) for d in (25, 26, 27, 28, 29, 30)] + [datetime.date(2026, 10, 13), datetime.date(2026, 10, 14)]
LANES = [("Myrranox · Lauf", lambda sp, br: sp == "Myrranox" and br == "Lauf-Gehirn", "tl-amber"),
         ("DC · Lauf", lambda sp, br: sp == "DC" and br == "Lauf-Gehirn", "tl-blue"),
         ("Jagd-Gehirne", lambda sp, br: br == "Jagd-Gehirn", "tl-sage")]
COLW = 176                                       # px per day = 24 h
order = sorted(segs, key=lambda x: x[3])
rank = {id(sg): i for i, sg in enumerate(order)}
cells = []
for name, pred, cls in LANES:
    cells.append(f'<p class="tl-lane">{name}</p>')
    for day in DAYS:
        start = datetime.datetime.combine(day, datetime.time())
        blocks, vers = [], []
        for sg in segs:
            sp, br, v, a, b = sg
            if not pred(sp, br):
                continue
            a_dt, b_dt = datetime.datetime.fromtimestamp(a), datetime.datetime.fromtimestamp(b)
            lo, hi = max(a_dt, start), min(b_dt, start + datetime.timedelta(days=1))
            if hi <= lo:
                continue
            x = (lo - start).total_seconds() / 86400 * COLW
            w = max((hi - lo).total_seconds() / 86400 * COLW, 3)
            delay = rank[id(sg)] * 0.035
            blocks.append(f'<div class="tl-b {cls}" style="left:{x:.0f}px; width:{w:.0f}px; animation-delay:{delay:.2f}s"></div>')
            if v not in vers and v not in ("pilot",):
                vers.append(v)
        assert len(blocks) <= 24, (name, day, len(blocks))
        vers.sort(key=lambda v: int(v[1:]) if v[1:].isdigit() else 0)
        vtxt = ", ".join(vers[:3]) + (" …" if len(vers) > 3 else "")
        cells.append(f'<div class="tl-day"><div class="tl-track">{"".join(blocks)}</div><p class="tl-v">{vtxt}</p></div>')
heads = "".join(f'<p class="tl-head">{d.day}. {"Sept." if d.month == 9 else "Okt."}</p>' for d in DAYS)
zt = f"""<section id="zeiten" class="forest">
<p class="eyebrow r" style="--i:0">Trainingszeiten</p>
<h2 class="r" style="--i:1">36 Stunden Rechenzeit auf einem Laptop</h2>
<div class="tz-stats">
<div class="stat r" style="--i:2"><p class="n stat-n amber">36 h</p><p class="small">Rechenzeit, oft zwei Trainings gleichzeitig</p></div>
<div class="stat r" style="--i:3"><p class="n stat-n amber">114 Mio.</p><p class="small">Trainingsschritte aller Gehirne</p></div>
<div class="stat r" style="--i:4"><p class="n stat-n amber">66</p><p class="small">Trainingsläufe an 8 Tagen</p></div>
</div>
<div class="tl-grid">
<p class="tl-lane"></p>{heads}
{"".join(cells)}
</div>
<p class="small tl-note r" style="--i:6">Jeder Block = ein Training, jede Spalte = ein ganzer Tag (0–24 Uhr). Zwischen 30. Sept. und 13. Okt. ruhte das Training.</p>
<aside>Die Zeitleiste zeigt jeden Trainingslauf als Block, an den acht Tagen, an denen trainiert wurde – jede Spalte ist ein ganzer Tag von null bis vierundzwanzig Uhr. Man sieht, dass Myrranox und DC meistens gleichzeitig trainierten, deshalb waren es 56,8 Stunden Training in nur 36 Stunden Rechenzeit. Die Jagd-Gehirne entstanden am 25. und 26. September. Am 13. und 14. Oktober war der längste Endspurt: die neuen Körper, die neue Belohnung und die vielen Etappen des DC bis Version 12. Die Lücken zwischen den Blöcken sind Pausen – Auswertungen, Umbauten oder ein schlafender Laptop.</aside>
</section>
"""
open(os.path.join(DECK, "slides", "zeiten.html"), "w", encoding="utf-8").write(zt)

# ------------------------------------------------------------------------------------------------ styles
css = open(os.path.join(SERVED, "deck.css"), encoding="utf-8").read()
css += """
/* evaluation: click highlights */
.fragment.mark { opacity: 1; transform: none; }
.fragment.mark.visible { box-shadow: 0 0 0 4px #16241F; }
.fragment.callout { position: absolute; left: 128px; top: 892px; width: 1664px; font-size: 28px; font-weight: 700;
                    color: #A0620A; opacity: 0; transform: none; }
.fragment.callout.visible { opacity: 0; }
.fragment.callout.current-fragment { opacity: 1; }

/* learning curve: pictures at the curve */
.thumb { position: absolute; width: 190px; display: flex; flex-direction: column; gap: 4px; }
.thumb-img { width: 190px; height: 107px; object-fit: cover; border-radius: 10px; }
.th-blue { border: 3px solid #86AEE6; }
.th-amber { border: 3px solid #E59A1E; }
.thumb-cap { font-size: 24px; color: var(--ink); background: rgba(18, 32, 28, .85); border-radius: 6px; padding: 2px 8px;
             white-space: nowrap; }

/* training timeline */
.tl-grid { display: grid; grid-template-columns: 216px repeat(8, 176px); column-gap: 0; row-gap: 22px; margin-top: 48px; }
.tl-head { font-size: 24px; font-weight: 700; color: var(--soft); text-align: center; border-left: 2px solid var(--line); }
.tl-lane { font-size: 24px; font-weight: 700; color: var(--ink); padding-top: 14px; }
.tl-day { border-left: 2px solid var(--line); display: flex; flex-direction: column; gap: 4px; }
.tl-track { position: relative; width: 176px; height: 60px; background: rgba(236, 231, 217, .05); }
.tl-b { position: absolute; top: 6px; height: 48px; border-radius: 4px; animation: fadein .5s ease-out both; }
.tl-amber { background: var(--amber); }
.tl-blue { background: var(--blue); }
.tl-sage { background: #8FC4A8; }
.tl-v { font-size: 24px; color: var(--soft); text-align: center; white-space: nowrap; }
.tl-note { margin-top: 32px; }
"""
open(os.path.join(DECK, "deck.css"), "w", encoding="utf-8").write(css)
print("ok")
