"""Slide 'Trainingszeiten' from docs/evaluations/training_times.csv (training_times.py), inserted after the learning
curve. Also appends its styles to the served deck.css and puts the id into the served deck.json."""
import csv
import json
import os

REPO = r"C:\Users\thoma\PycharmProjects\Reinforcement_Learning_Creature"
SCR = os.path.dirname(os.path.abspath(__file__))
SERVED = os.path.join(SCR, "artifact-files", "cadf7767-032c-423f-a3c5-ced5149f42f6", "project")
DECK = os.path.join(SCR, "deck", "project")
rows = list(csv.DictReader(open(os.path.join(REPO, "docs", "evaluations", "training_times.csv"))))


def de(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


per = {}
for r in rows:
    if r["brain"] != "Lauf-Gehirn" or r["version"] == "pilot":
        continue
    k = (r["species"], r["version"])
    h, s = per.get(k, (0.0, 0))
    per[k] = (h + float(r["active_hours"]), s + int(r["steps"]))
hmax = max(h for h, _ in per.values())
MAXW = 430


def col(species, cls, released):
    vs = sorted({v for sp, v in per if sp == species}, key=lambda v: int(v[1:]))
    out = [f'<div class="tz-col"><p class="hm-title {cls} r" style="--i:5">{species} · Lauf-Gehirn</p>']
    for i, v in enumerate(vs):
        h, s = per[(species, v)]
        star = " ★" if v == released else ""
        out.append(f'<div class="tz-row r" style="--i:{6 + i}"><p class="tz-v">{v}{star}</p>'
                   f'<div class="tz-bar tz-{cls}" style="width:{max(int(h / hmax * MAXW), 6)}px"></div>'
                   f'<p class="tz-n">{de(h)} h · {de(s / 1e6)} Mio.</p></div>')
    out.append("</div>")
    return "\n".join(out)


hunt = [r for r in rows if r["brain"] == "Jagd-Gehirn" and r["species"] == "DC"]
hunt_h = sum(float(r["active_hours"]) for r in hunt)
hunt_s = sum(int(r["steps"]) for r in hunt)
tot_steps = sum(int(r["steps"]) for r in rows)
slide = f"""<section id="zeiten" class="forest">
<p class="eyebrow r" style="--i:0">Trainingszeiten</p>
<h2 class="r" style="--i:1">36 Stunden Rechenzeit auf einem Laptop</h2>
<div class="tz-stats">
<div class="stat r" style="--i:2"><p class="n stat-n amber">36 h</p><p class="small">Rechenzeit, oft zwei Trainings gleichzeitig</p></div>
<div class="stat r" style="--i:3"><p class="n stat-n amber">114 Mio.</p><p class="small">Trainingsschritte aller Gehirne</p></div>
<div class="stat r" style="--i:4"><p class="n stat-n amber">66</p><p class="small">Trainingsläufe vom 25. Sept. bis 14. Okt.</p></div>
</div>
<div class="tz-cols">
{col("Myrranox", "amber", "v10")}
{col("DC", "blue", "v12")}
</div>
<p class="small tz-note r" style="--i:18">Jagd-Gehirne: je {len(hunt)} Läufe, {de(hunt_h)} h und {de(hunt_s / 1e6)} Mio. Schritte pro Art, beide gleichzeitig trainiert · ★ = freigegeben</p>
<aside>Alles lief auf einem normalen Laptop ohne KI-Grafikkarte. Zusammen 66 Trainingsläufe mit rund 114 Millionen Schritten; weil oft zwei Trainings gleichzeitig liefen, war der Laptop insgesamt 36 Stunden beschäftigt, verteilt auf knapp drei Wochen. Die Balken zeigen die Trainingszeit jeder Lauf-Gehirn-Version, gezählt nur, solange wirklich trainiert wurde – Pausen, etwa wenn der Laptop schlief, sind nicht mitgezählt. Am längsten trainiert hat der DC mit Version 12, fast zehn Stunden, mit den vielen Etappen für Wolf-Regeln, Arme, Hand und Glättung. Das Myrranox brauchte für die freigegebene Version 10 nur 2,6 Stunden – nachdem der Körper stimmte. Die Jagd-Gehirne waren mit je gut fünf Stunden vergleichsweise schnell.</aside>
</section>
"""
open(os.path.join(DECK, "slides", "zeiten.html"), "w", encoding="utf-8").write(slide)

d = json.load(open(os.path.join(SERVED, "deck.json"), encoding="utf-8"))
o = d["order"]
if "zeiten" not in o:
    o.insert(o.index("lernkurve") + 1, "zeiten")
json.dump(d, open(os.path.join(DECK, "deck.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

css = open(os.path.join(SERVED, "deck.css"), encoding="utf-8").read()
css += """
/* training times */
.tz-stats { display: flex; gap: 64px; margin-top: 28px; }
.tz-stats .stat { flex: 1; }
.tz-cols { display: flex; gap: 64px; margin-top: 32px; align-items: flex-start; }
.tz-col { flex: 1; display: flex; flex-direction: column; gap: 8px; }
.tz-row { display: flex; align-items: center; gap: 16px; }
.tz-v { width: 90px; font-size: 24px; font-weight: 700; color: var(--ink); }
.tz-bar { height: 22px; border-radius: 11px; }
.tz-amber { background: var(--amber); }
.tz-blue { background: var(--blue); }
.tz-n { font-size: 24px; color: var(--soft); white-space: nowrap; }
.tz-note { margin-top: 20px; }
"""
open(os.path.join(DECK, "deck.css"), "w", encoding="utf-8").write(css)
print(o[o.index("lernkurve"):o.index("lernkurve") + 3], "hunt", len(hunt), round(hunt_h, 1), "total steps", tot_steps)
