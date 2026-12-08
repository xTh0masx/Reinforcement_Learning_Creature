"""Slide 'So wurde jedes Gehirn bewertet' as a colour grid: one row per brain version (best brain of the version, plus
the released Myrranox brain), columns speed / steady trunk / even rhythm / result. Values from
docs/evaluations/best_per_version_factors.csv (eval_factors.py)."""
import csv
import os

REPO = r"C:\Users\thoma\PycharmProjects\Reinforcement_Learning_Creature"
SCR = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(REPO, "docs", "evaluations", "best_per_version_factors.csv"))))


def num(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def fcls(x):
    return "hg" if x >= 0.85 else ("hm" if x >= 0.6 else "hb")


def qcls(q):
    return "hg" if q >= 50 else ("hm" if q >= 30 else "hb")


def table(species, title, color_cls):
    own = [r for r in rows if r["species"] == species]
    vkey = lambda r: 99 if r["label"] == "freigegeben" else int(r["label"][1:])
    own.sort(key=vkey)
    released_run = "dc_legs_v12z" if species == "dc" else "myr_legs_v10"
    out = [f'<div class="hm-col">',
           f'<p class="hm-title {color_cls} r" style="--i:2">{title}</p>',
           '<div class="hm-grid">',
           '<p class="hm-h">Version</p><p class="hm-h">Tempo</p><p class="hm-h">Rumpf</p><p class="hm-h">Takt</p><p class="hm-h">Ergebnis</p>']
    i = 3
    for r in own:
        label = r["label"]
        if label == "freigegeben":
            if species == "dc":          # the DC's released brain is also the best of v12: marked there
                continue
            label = "v10 ★"
            name = "v10 ★"
        else:
            name = label
        star = label == "v12" and species == "dc"
        if star:
            name = "v12 ★"
        fs, ft, fr, q = (float(r[k]) for k in ("f_speed", "f_trunk", "f_rhythm", "quality"))
        style = f' style="--i:{i}"'
        out.append(f'<p class="hm-v r"{style}>{name}</p>'
                   f'<p class="hm-c {fcls(fs)} r"{style}>{num(fs)}</p>'
                   f'<p class="hm-c {fcls(ft)} r"{style}>{num(ft)}</p>'
                   f'<p class="hm-c {fcls(fr)} r"{style}>{num(fr)}</p>'
                   f'<p class="hm-c hm-q {qcls(q)} r"{style}>{num(q, 1)} %</p>')
        i += 1
    out += ["</div>", "</div>"]
    return "\n".join(out)


slide = f"""<section id="bewertung" class="paper">
<p class="eyebrow r" style="--i:0">Berechnung · Bewertung</p>
<h2 class="r" style="--i:1">So wurde jedes Gehirn bewertet</h2>
<p class="small hm-formula r" style="--i:1">Lauf-Qualität = Tempo × ruhiger Rumpf × gleichmäßiger Takt × 0,5 je Sturz · Test: gehen mit 0,6 m/s · bestes Gehirn je Version · ★ = freigegeben</p>
<div class="hm-wrap">
{table("myrranox", "Myrranox", "amber-dark")}
{table("dc", "DC", "blue")}
</div>
<aside>Jedes Gehirn musste denselben Test bestehen: gehen mit 0,6 Meter pro Sekunde. Drei Faktoren werden multipliziert – Tempo-Genauigkeit, ein ruhiger Rumpf und ein gleichmäßiger Takt; jeder Sturz halbiert das Ergebnis. Gezeigt ist das beste Gehirn jeder Version. Grün ist gut, gelb mittel, rot schwach. Beim DC sieht man den Einbruch in Version 6 und 8: Mit den neuen, genaueren Körpern kam er kaum noch vom Fleck und wackelte stark. Mit Version 12 ist er wieder bei 61,6 Prozent, mit fast perfektem Tempo und Takt. Beim Myrranox ist der Takt in jeder Version die Schwachstelle. Das freigegebene Gehirn, v10, ist nicht das beste seiner Version: Es ist der letzte Stand des Trainings und läuft sichtbar wie ein Insekt, trippelt aber unregelmäßig – 26,5 Prozent. Wichtig: Der Test misst Tempo, Ruhe und Takt, nicht ob alle Beine benutzt werden. Deshalb erreicht Version 1 41 Prozent, obwohl sie nur auf drei Beinen trippelt.</aside>
</section>
"""
open(os.path.join(SCR, "deck", "project", "slides", "bewertung.html"), "w", encoding="utf-8").write(slide)
print(slide.count('class="hm-v'), "rows")
