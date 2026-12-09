"""Slide 7 only about PPO (card + the learning round as four click steps) and a new slide 'zusaetze' with the four
training aids, each with a small drawing and an explanation."""
import json
import os

SCR = os.path.dirname(os.path.abspath(__file__))
DECK = os.path.join(SCR, "deck", "project")
A, B, S, R, G, BG = "#E59A1E", "#86AEE6", "#AFC2BA", "#E0624F", "#8FC4A8", "#12201C"

methoden = """<section id="methoden">
<p class="eyebrow r" style="--i:0">Die RL-Methode</p>
<h2 class="r" style="--i:1">PPO: Lernen in kleinen Schritten</h2>
<div class="meth">
<div class="ppo-card r" style="--i:2">
<p class="eyebrow">PPO · Proximal Policy Optimization</p>
<p class="eq">L(θ) = E[ min( r·Â , clip(r, 1−ε, 1+ε)·Â ) ]</p>
<p class="eq-def">r = π<i>neu</i>(a|s) / π<i>alt</i>(a|s)   ·   ε = 0,2</p>
<p class="eq-def">Â = Vorteil der Aktion, geschätzt mit GAE (λ = 0,95)</p>
<p class="small ppo-text">Actor-Critic: Der <b>Actor</b> wählt die Bewegung, der <b>Critic</b> schätzt, wie gut die Lage ist. Die Clip-Grenze hält jeden Lernschritt klein, damit ein gutes Gehirn nicht plötzlich alles vergisst.</p>
<div class="hyper">
<p class="small"><b>Lauf-Gehirn:</b> 2 × 256 Neuronen, 8 Welten parallel, Lernrate 0,0003, γ = 0,99</p>
<p class="small"><b>Jagd-Gehirn:</b> 2 × 128 Neuronen, Lernrate 0,0003, γ = 0,995</p>
</div>
</div>
<div class="pl-steps">
<p class="pl-title r" style="--i:3">Eine Lernrunde</p>
<div class="pl-step fragment"><p class="step-n">1</p><div><p class="pl-k">Ausprobieren</p><p class="small">8 Welten laufen gleichzeitig, je 512 Schritte: 4096 Versuche</p></div></div>
<div class="pl-step fragment"><p class="step-n">2</p><div><p class="pl-k">Bewerten</p><p class="small">Der Critic sagt, was zu erwarten war. Â = besser oder schlechter?</p></div></div>
<div class="pl-step fragment"><p class="step-n">3</p><div><p class="pl-k">Verbessern</p><p class="small">Gute Bewegungen wahrscheinlicher machen – höchstens ±20 %</p></div></div>
<div class="pl-step fragment"><p class="step-n">4</p><div><p class="pl-k">Wiederholen</p><p class="small">Tausende Runden: bis 20 Millionen Schritte je Gehirn</p></div></div>
</div>
</div>
<aside>Der Lernalgorithmus ist PPO, Proximal Policy Optimization, ein Actor-Critic-Verfahren. Der Actor wählt die Bewegung, der Critic schätzt, wie gut die Lage ist. r ist das Verhältnis von neuer zu alter Wahrscheinlichkeit einer Aktion, Â der Vorteil – wie viel besser die Aktion war als erwartet, geschätzt mit GAE. Die Clip-Grenze von 20 Prozent verhindert zu grosse Lernschritte. Rechts eine Lernrunde, Klick für Klick: Erstens ausprobieren – acht Welten laufen gleichzeitig, je 512 Schritte. Zweitens bewerten – der Critic sagt, was zu erwarten war, und daraus folgt der Vorteil. Drittens verbessern – gute Bewegungen werden wahrscheinlicher, aber höchstens um 20 Prozent. Viertens wiederholen – tausende Runden, beim DC bis 20 Millionen Schritte.</aside>
</section>
"""

# small drawings (inline svg, no text) ---------------------------------------------------------------
def svg(body):
    return f'<svg class="zs-svg" width="240" height="170" viewBox="0 0 240 170">{body}</svg>'


mirror = svg(
    f'<line x1="120" y1="8" x2="120" y2="162" stroke="{S}" stroke-width="3" stroke-dasharray="8 7"/>'
    f'<ellipse cx="120" cy="85" rx="34" ry="62" fill="#2A4038" stroke="{S}" stroke-width="3"/>'
    f'<path d="M90 55 L40 30 M90 85 L30 85 M90 115 L40 140" stroke="{A}" stroke-width="8" stroke-linecap="round" fill="none"/>'
    f'<path d="M150 55 L200 30 M150 85 L210 85 M150 115 L200 140" stroke="{B}" stroke-width="8" stroke-linecap="round" fill="none"/>'
    f'<circle cx="40" cy="30" r="9" fill="{A}"/><circle cx="200" cy="30" r="9" fill="{B}"/>')
stairs = svg(
    f'<path d="M20 150 L80 150 L80 110 L140 110 L140 70 L200 70 L200 30" stroke="{S}" stroke-width="4" fill="none"/>'
    f'<rect x="20" y="118" width="60" height="32" rx="4" fill="{G}" opacity=".55"/>'
    f'<rect x="80" y="78" width="60" height="72" rx="4" fill="{A}" opacity=".55"/>'
    f'<rect x="140" y="38" width="60" height="112" rx="4" fill="{R}" opacity=".55"/>'
    f'<circle cx="50" cy="104" r="11" fill="{G}"/><circle cx="110" cy="64" r="11" fill="{A}"/><circle cx="170" cy="24" r="11" fill="{R}"/>')
import math
base = " L".join(f"{10 + i * 2.2:.1f} {85 - 45 * math.sin(i / 100 * 4 * math.pi):.1f}" for i in range(101))
corr = " L".join(f"{10 + i * 2.2:.1f} {85 - 45 * math.sin(i / 100 * 4 * math.pi) - 14 * math.sin(i / 100 * 10 * math.pi + 0.6):.1f}" for i in range(101))
cpg = svg(f'<line x1="10" y1="85" x2="230" y2="85" stroke="#3A4F48" stroke-width="2"/>'
          f'<path d="M{base}" stroke="{S}" stroke-width="4" stroke-dasharray="9 7" fill="none"/>'
          f'<path d="M{corr}" stroke="{A}" stroke-width="5" fill="none"/>')
norm = svg(f'<line x1="10" y1="150" x2="230" y2="150" stroke="#3A4F48" stroke-width="2"/>'
           f'<rect x="18" y="20" width="22" height="130" fill="{R}" rx="3"/><rect x="48" y="138" width="22" height="12" fill="{B}" rx="3"/>'
           f'<rect x="78" y="95" width="22" height="55" fill="{G}" rx="3"/>'
           f'<path d="M110 85 L134 85" stroke="{S}" stroke-width="4"/><path d="M128 76 L140 85 L128 94 Z" fill="{S}"/>'
           f'<rect x="150" y="80" width="22" height="70" fill="{R}" rx="3"/><rect x="180" y="86" width="22" height="64" fill="{B}" rx="3"/>'
           f'<rect x="210" y="76" width="22" height="74" fill="{G}" rx="3"/>')

cards = [
    ("Spiegel-Symmetrie", mirror, "Links und rechts lernen gleich",
     "Eine gespiegelte Lage muss die gespiegelte Antwort bekommen. Sonst gibt es beim Lernen eine Zusatz-Strafe.",
     "Ergebnis: kein Hinken, beide Seiten bewegen sich gleich."),
    ("Curriculum", stairs, "Erst das Einfache, dann das Schwere",
     "Wie in der Schule: Strafen werden langsam eingeblendet, das Tempo steigt stufenweise – gehen, traben, sprinten.",
     "Ohne: Das Gehirn lernt am Anfang nur stillstehen."),
    ("Schrittgenerator + Korrektur", cpg, "Der Takt ist vorgegeben",
     "Ein fester Taktgeber erzeugt den Dreifuss-Gang (grau). Das Gehirn lernt nur kleine Korrekturen dazu (orange), bis ±26°.",
     "Myrranox v10: Insektengang in 3 Mio. Schritten."),
    ("Normierung", norm, "Alle Messwerte gleich gross",
     "Jeder Messwert wird umgerechnet: (Wert − Mittel) / Streuung. Belohnungen werden durch ihre Streuung geteilt.",
     "So übersieht das Netz kleine, wichtige Werte wie die Rumpfneigung nicht."),
]
cells = []
for k, (title, drawing, lead, text, result) in enumerate(cards, 1):
    cells.append(f'<div class="zs-card fragment" data-fragment-index="{k}">{drawing}<div class="zs-text">'
                 f'<p class="zs-k">{title}</p><p class="zs-lead">{lead}</p><p class="small">{text}</p>'
                 f'<p class="small zs-res">{result}</p></div></div>')
zusaetze = f"""<section id="zusaetze">
<p class="eyebrow r" style="--i:0">Die RL-Methode · Zusätze</p>
<h2 class="r" style="--i:1">Vier Trainingshilfen</h2>
<div class="zs-grid">
{chr(10).join(cells)}
</div>
<aside>PPO allein hat nicht gereicht. Vier Trainingshilfen, Klick für Klick. Erstens Spiegel-Symmetrie: Das Tier ist links und rechts gleich gebaut, also muss eine gespiegelte Lage auch gespiegelt beantwortet werden. Tut das Gehirn das nicht, gibt es beim Lernen eine Zusatz-Strafe. So hinkt kein Tier, und beide Seiten lernen gleich. Zweitens das Curriculum, wie in der Schule: Die Strafen werden langsam eingeblendet, und das Tempo steigt stufenweise von gehen über traben zu sprinten. Ohne das lernt ein Gehirn am Anfang nur eines: stillstehen. Drittens der Schrittgenerator beim Myrranox: Ein fester Taktgeber gibt den Dreifuss-Gang vor, das graue Signal. Das Gehirn lernt nur kleine Korrekturen dazu, das orange. Damit lief das Myrranox nach drei Millionen Schritten wie eine Ameise. Viertens die Normierung: Jeder Messwert wird auf dieselbe Grösse umgerechnet, Wert minus Mittelwert durch Streuung. Sonst achtet das Netz nur auf grosse Zahlen wie Gelenkgeschwindigkeiten und übersieht kleine, wichtige wie die Neigung des Rumpfs. Die Belohnungen werden durch ihre Streuung geteilt.</aside>
</section>
"""
open(os.path.join(DECK, "slides", "methoden.html"), "w", encoding="utf-8", newline="\n").write(methoden)
open(os.path.join(DECK, "slides", "zusaetze.html"), "w", encoding="utf-8", newline="\n").write(zusaetze)

d = json.load(open(os.path.join(DECK, "deck.json"), encoding="utf-8"))
o = d["order"]
if "zusaetze" not in o:
    o.insert(o.index("methoden") + 1, "zusaetze")
json.dump(d, open(os.path.join(DECK, "deck.json"), "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=2)

css_p = os.path.join(DECK, "deck.css")
css = open(css_p, encoding="utf-8").read()
if ".pl-steps" not in css:
    css += """
/* PPO: one learning round */
.pl-steps { flex: 1; display: flex; flex-direction: column; gap: 26px; }
.pl-title { font-size: 32px; font-weight: 700; color: var(--amber); }
.pl-step { display: flex; gap: 24px; align-items: flex-start; }
.pl-k { font-size: 30px; font-weight: 700; color: var(--ink); margin-bottom: 4px; }

/* four training aids */
.zs-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 28px; margin-top: 32px; }
.zs-card { display: flex; gap: 28px; align-items: flex-start; background: var(--forest); border-radius: 20px; padding: 26px 30px; }
.zs-svg { flex-shrink: 0; }
.zs-text { display: flex; flex-direction: column; gap: 6px; }
.zs-k { font-size: 32px; font-weight: 700; color: var(--amber); }
.zs-lead { font-size: 26px; font-weight: 700; color: var(--ink); }
.zs-res { color: var(--ink); }
"""
    open(css_p, "w", encoding="utf-8", newline="\n").write(css)
print(o[:10])
