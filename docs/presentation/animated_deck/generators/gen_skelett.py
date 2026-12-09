"""Appendix slide 'skelett': schematic skeletons of both physics bodies (filled dot = motor joint the brain drives,
hollow dot = spring joint moved by physics only) with the key numbers read from the MuJoCo models
(myrranox v10, dc v12)."""
import json
import os

SCR = os.path.dirname(os.path.abspath(__file__))
DECK = os.path.join(SCR, "deck", "project")
A, B, BONE, BODY, BG = "#E59A1E", "#86AEE6", "#ECE7D9", "#2A4038", "#1C302A"


def bones(pts, w=7):
    return f'<polyline points="{" ".join(f"{x},{y}" for x, y in pts)}" fill="none" stroke="{BONE}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"/>'


def motor(x, y, c, r=10):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="{BG}" stroke-width="3"/>'


def spring(x, y, c, r=10):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{BG}" stroke="{c}" stroke-width="4"/>'


# Myrranox from above: head, thorax, abdomen; 6 legs x 3 motor joints; head and abdomen on springs
m = []
m.append(f'<ellipse cx="290" cy="180" rx="115" ry="66" fill="{BODY}" stroke="{BONE}" stroke-width="3"/>')   # abdomen
m.append(f'<ellipse cx="480" cy="180" rx="90" ry="48" fill="{BODY}" stroke="{BONE}" stroke-width="3"/>')    # thorax
m.append(f'<circle cx="618" cy="180" r="30" fill="{BODY}" stroke="{BONE}" stroke-width="3"/>')              # head
legs = []
for hx, dx in ((540, 1), (480, 0), (420, -1)):
    for side in (-1, 1):
        hy = 180 + side * 40
        p1 = (hx + dx * 28, hy + side * 38)
        p2 = (hx + dx * 60, hy + side * 80)
        foot = (hx + dx * 85, hy + side * 125)
        legs.append(((hx, hy), p1, p2, foot))
for pts in legs:
    m.append(bones(pts))
m.append(bones([(390, 180), (570, 180)], 5))
for (h, p1, p2, f) in legs:
    m += [motor(*h, A), motor(*p1, A), motor(*p2, A)]
m += []
myr_svg = f'<svg width="760" height="360" viewBox="0 0 760 360">{"".join(m)}</svg>'

# DC from the side: chest + rear body on an actuated spine, neck (3 motors) + head, tail on springs,
# hind leg, front leg and T-rex arm with 4 motor joints each (near side drawn)
d = []
d.append(f'<rect x="380" y="120" width="190" height="95" rx="40" fill="{BODY}" stroke="{BONE}" stroke-width="3"/>')  # chest
d.append(f'<rect x="200" y="130" width="185" height="80" rx="36" fill="{BODY}" stroke="{BONE}" stroke-width="3"/>')  # rear
d.append(f'<ellipse cx="705" cy="82" rx="48" ry="26" fill="{BODY}" stroke="{BONE}" stroke-width="3"/>')               # head
d.append(bones([(565, 150), (620, 108), (665, 88)]))                     # neck
d.append(bones([(205, 160), (125, 185), (40, 220)]))                     # tail
d.append(bones([(230, 225), (210, 270), (255, 305), (290, 330)]))        # hind leg
d.append(bones([(520, 230), (525, 275), (505, 308), (540, 330)]))        # front leg
d.append(bones([(585, 215), (615, 250), (655, 238), (685, 258)], 6))     # arm
d.append(bones([(300, 170), (480, 170)], 5))                              # spine
d += [motor(565, 150, B), motor(620, 108, B), motor(385, 170, B, 12)]
d += []
d += [motor(230, 225, B, 12), motor(210, 270, B), motor(255, 305, B)]
d += [motor(520, 230, B, 12), motor(525, 275, B), motor(505, 308, B)]
d += [motor(585, 215, B, 12), motor(615, 250, B), motor(655, 238, B)]
d.append(f'<line x1="10" y1="336" x2="750" y2="336" stroke="#3A4F48" stroke-width="3"/>')
dc_svg = f'<svg width="760" height="360" viewBox="0 0 760 360">{"".join(d)}</svg>'

slide = f"""<section id="skelett" class="forest">
<p class="eyebrow r" style="--i:0">Anhang · Körper</p>
<h2 class="r" style="--i:1">Die Skelette der beiden Tiere</h2>
<div class="sk-wrap">
<div class="sk-col r" style="--i:2">
<p class="sk-title amber">Myrranox · von oben</p>
{myr_svg}
<p class="sk-big"><b>18 Motoren:</b> 6 Beine × 3 Gelenke</p>
<p class="sk-h r" style="--i:4"><b class="sk-a">Anfang:</b> grobe Formen statt des echten Körpers</p>
<p class="sk-h r" style="--i:5"><b class="red">Problem:</b> Hinterleib zu schwer (54 %) – lief wie eine Schubkarre</p>
<p class="sk-h r" style="--i:6"><b class="sk-g">Lösung:</b> Körper aus dem Modell, Hinterleib 23 % – Insektengang</p>
</div>
<div class="sk-col r" style="--i:3">
<p class="sk-title blue">DC · von der Seite</p>
{dc_svg}
<p class="sk-big"><b>29 Motoren:</b> 6 Gliedmassen × 4 Gelenke, Rücken, Hals</p>
<p class="sk-h r" style="--i:7"><b class="sk-a">Anfang:</b> 4 Beine, Arme starr, Gelenke von einem Seitenbild</p>
<p class="sk-h r" style="--i:8"><b class="red">Problem:</b> kopflastig (Handstand), Handgelenk 10 cm falsch</p>
<p class="sk-h r" style="--i:9"><b class="sk-g">Lösung:</b> 218 echte Teile, Arme mit Motoren, Hand öffnet sich</p>
</div>
</div>
<aside>So sind die beiden Tiere gebaut, und so hat sich ihr Skelett entwickelt. Jeder Punkt ist ein Gelenk mit Motor. Das Myrranox hat 18 Motoren. Am Anfang bestand sein Körper aus groben Formen, und der Hinterleib trug 54 Prozent des Gewichts – es kippte nach hinten und lief wie eine Schubkarre. Mit einem Körper aus dem echten Modell und nur noch 23 Prozent im Hinterleib lernte es den Insektengang. Der DC hat 29 Motoren. Am Anfang hatte er nur vier bewegliche Beine, die Arme waren starr, und die Gelenkpunkte stammten von einem einzigen Seitenbild. Er war kopflastig und machte einen Handstand, und sein Handgelenk sass 10 Zentimeter zu hoch – die Hand konnte sich nie öffnen. Heute besteht sein Körper aus 218 Teilen des echten Modells, die Arme haben Motoren, und die Hand öffnet sich.</aside>
</section>
"""
open(os.path.join(DECK, "slides", "skelett.html"), "w", encoding="utf-8", newline="\n").write(slide)

d_ = json.load(open(os.path.join(DECK, "deck.json"), encoding="utf-8"))
if "skelett" not in d_["order"]:
    d_["order"].append("skelett")
json.dump(d_, open(os.path.join(DECK, "deck.json"), "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=2)
css_p = os.path.join(DECK, "deck.css")
css = open(css_p, encoding="utf-8").read()
if ".sk-wrap" not in css:
    css += """
/* skeletons */
.sk-wrap { display: flex; gap: 64px; margin-top: 20px; }
.sk-col { flex: 1; display: flex; flex-direction: column; gap: 6px; }
.sk-title { font-family: 'Oswald', 'Arial Narrow', Arial, sans-serif; font-size: 36px; font-weight: 600; text-transform: uppercase; }
.sk-f { color: var(--ink); }
.sk-big { font-size: 30px; line-height: 1.35; color: var(--ink); }
.sk-h { font-size: 26px; line-height: 1.35; color: var(--soft); }
.sk-a { color: var(--ink); }
.sk-g { color: #8FC4A8; }
.sk-legend { display: flex; gap: 40px; margin-top: 18px; align-items: center; }
.sk-li { display: flex; gap: 12px; align-items: center; }
.sk-dot { width: 22px; height: 22px; border-radius: 50%; background: var(--ink); }
.sk-ring { width: 22px; height: 22px; border-radius: 50%; border: 4px solid var(--ink); box-sizing: border-box; }
"""
    open(css_p, "w", encoding="utf-8", newline="\n").write(css)
print(d_["order"][-4:])
