"""Slide 'Zwei Gehirne pro Tier': the four boxes arrive one per click with their key numbers; the arrows carry moving
signal dots and the centre shows one second in slow motion (10 decisions vs 50 joint commands). All motion lives in
<x-embed>s (plain browser CSS / JS), because the deck does not play this drawing's SMIL."""
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deck", "project", "slides", "gehirne.html")
AMBER, BLUE, SOFT = "#E59A1E", "#86AEE6", "#AFC2BA"


def arrow(direction, length, color, dur):
    """A dashed arrow with two dots running along it; direction r (right), l (left), d (down), u (up)."""
    horiz = direction in "rl"
    w, h = (length, 40) if horiz else (40, length)
    if horiz:
        line = f'<line x1="4" y1="20" x2="{length - 24}" y2="20"/>'
        head = (f'<path d="M{length - 24} 8 L{length - 2} 20 L{length - 24} 32 Z"/>' if direction == "r"
                else '<path d="M24 8 L2 20 L24 32 Z"/>')
        if direction == "l":
            line = f'<line x1="24" y1="20" x2="{length - 4}" y2="20"/>'
        start, end = (f"translate(10px,20px)", f"translate({length - 30}px,20px)") if direction == "r" else \
                     (f"translate({length - 10}px,20px)", f"translate(30px,20px)")
    else:
        line = f'<line x1="20" y1="4" x2="20" y2="{length - 24}"/>' if direction == "d" else \
               f'<line x1="20" y1="24" x2="20" y2="{length - 4}"/>'
        head = (f'<path d="M8 {length - 24} L20 {length - 2} L32 {length - 24} Z"/>' if direction == "d"
                else '<path d="M8 24 L20 2 L32 24 Z"/>')
        start, end = (f"translate(20px,8px)", f"translate(20px,{length - 30}px)") if direction == "d" else \
                     (f"translate(20px,{length - 8}px)", f"translate(20px,30px)")
    css = (f"html,body{{margin:0;background:transparent;overflow:hidden}}"
           f"@keyframes run{{0%{{transform:{start};opacity:0}}10%{{opacity:1}}85%{{opacity:1}}100%{{transform:{end};opacity:0}}}}"
           f".dot{{animation:run {dur}s linear infinite}}")
    return (f'<!doctype html><html><head><meta charset="utf-8"><style>{css}</style></head><body>'
            f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<g stroke="{SOFT}" stroke-opacity="0.5" stroke-width="4" stroke-dasharray="10 12">{line}</g>'
            f'<g fill="{AMBER}">{head}</g>'
            f'<circle class="dot" r="10" fill="{color}"/>'
            f'<circle class="dot" r="10" fill="{color}" style="animation-delay:-{dur / 2:g}s"/>'
            f'</svg></body></html>'), w, h


TEMPO = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;background:transparent;overflow:hidden;font-family:'DM Sans',Arial,sans-serif;color:#ECE7D9}
.t{font-size:24px;font-weight:700;letter-spacing:2px;text-transform:uppercase;color:#E59A1E;margin:0 0 6px}
.c{font-size:24px;color:#AFC2BA;margin:0 0 14px}
.l{font-size:24px;margin:10px 0 8px}
.row{display:flex;gap:4px}
.a{width:42px;height:26px;border-radius:5px;background:#E59A1E;opacity:.15}
.b{width:5px;height:26px;border-radius:2px;background:#86AEE6;opacity:.15}
.on{opacity:1}
</style></head><body>
<p class="t">Eine Sekunde, 20× langsamer</p>
<p class="c" id="clk">0,00 s</p>
<p class="l">Jagd-Gehirn: <b id="na">0</b> / 10 Entscheidungen</p>
<div class="row" id="ra"></div>
<p class="l">Lauf-Gehirn: <b id="nb">0</b> / 50 Befehle</p>
<div class="row" id="rb"></div>
<script>
var ra=document.getElementById('ra'),rb=document.getElementById('rb'),A=[],B=[],i;
for(i=0;i<10;i++){var d=document.createElement('div');d.className='a';ra.appendChild(d);A.push(d);}
for(i=0;i<50;i++){var e=document.createElement('div');e.className='b';rb.appendChild(e);B.push(e);}
var t0=performance.now();
function tick(){var s=((performance.now()-t0)/20000)%1;
var na=Math.floor(s*10)+1,nb=Math.floor(s*50)+1;
for(var k=0;k<10;k++)A[k].className=k<na?'a on':'a';
for(var k=0;k<50;k++)B[k].className=k<nb?'b on':'b';
document.getElementById('na').textContent=na;document.getElementById('nb').textContent=nb;
document.getElementById('clk').textContent=s.toFixed(2).replace('.',',')+' s';
requestAnimationFrame(tick);}
tick();
</script></body></html>"""


def embed(label, x, y, w, h, html):
    return (f'<x-embed aria-label="{label}" style="position:absolute; left:{x}px; top:{y}px; width:{w}px; height:{h}px">'
            f'{html}</x-embed>\n')


e1, w1, h1 = arrow("r", 524, AMBER, 2.4)
e2, w2, h2 = arrow("d", 80, BLUE, 1.0)
e3, w3, h3 = arrow("l", 524, BLUE, 2.4)
e4, w4, h4 = arrow("u", 80, AMBER, 1.0)

slide = f"""<section id="gehirne">
<p class="eyebrow r" style="--i:0">Der Ansatz</p>
<h2 class="r" style="--i:1">Zwei Gehirne pro Tier</h2>
<div class="node2 fragment" data-fragment-index="1" style="left:128px; top:310px">
<p class="node-k amber">Jagd-Gehirn</p><p class="rate rate-a">10× pro Sekunde</p>
<p class="node-t">Sieht 27 (Myrranox) bzw. 29 Werte (DC), je 3 Momente lang: Hunger, Müdigkeit, Beute, Ruheplatz, Revier, Rivale, 8 Sicht-Strahlen</p>
<p class="node-t"><b>Entscheidet 2:</b> Tempo und Drehung</p>
</div>
<div class="node2 fragment" data-fragment-index="2" style="left:1232px; top:310px">
<p class="node-k blue">Lauf-Gehirn</p><p class="rate rate-b">50× pro Sekunde</p>
<p class="node-t">Sieht 79 (Myrranox) bzw. 112 Werte (DC): Lage und Tempo des Rumpfs, Gelenkwinkel und -tempo, Auftrag, Taktuhr</p>
<p class="node-t"><b>Steuert</b> 18 bzw. 29 Gelenk-Motoren</p>
</div>
<div class="node2 fragment" data-fragment-index="3" style="left:1232px; top:672px">
<p class="node-k">MuJoCo-Physik</p>
<p class="node-t">Rechnet Kräfte, Bodenkontakt und Gleichgewicht 200-mal pro Sekunde; jeder Gelenk-Befehl gilt 0,02 s.</p>
<p class="node-t"><b>Ergebnis:</b> wohin sich der Körper wirklich bewegt</p>
</div>
<div class="node2 fragment" data-fragment-index="4" style="left:128px; top:672px">
<p class="node-k">Sinne</p>
<p class="node-t">Aus der Bewegung werden neue Messwerte. Der Energieverbrauch der Beine treibt Hunger und Müdigkeit.</p>
<p class="node-t"><b>Zurück</b> an beide Gehirne</p>
</div>
<p class="edge fragment" data-fragment-index="1" style="left:698px; top:380px; width:524px">Tempo + Richtung</p>
<p class="edge fragment" data-fragment-index="2" style="left:1548px; top:604px; width:244px; text-align:left">Gelenk-Befehle</p>
<p class="edge fragment" data-fragment-index="3" style="left:698px; top:834px; width:524px">Messwerte</p>
<p class="edge fragment" data-fragment-index="4" style="left:128px; top:604px; width:244px; text-align:right">Beobachtung</p>
{embed("Signal vom Jagd-Gehirn zum Lauf-Gehirn", 698, 425, w1, h1, e1)}{embed("Signal vom Lauf-Gehirn zur Physik", 1492, 586, w2, h2, e2)}{embed("Signal von der Physik zu den Sinnen", 698, 787, w3, h3, e3)}{embed("Signal von den Sinnen zum Jagd-Gehirn", 388, 586, w4, h4, e4)}{embed("Eine Sekunde in Zeitlupe: Das Jagd-Gehirn entscheidet 10-mal, das Lauf-Gehirn gibt 50 Gelenk-Befehle", 718, 480, 484, 290, TEMPO)}<aside>Jedes Tier hat zwei getrennte Gehirne, weil ein einziges Netz „wohin jagen?“ und „welcher Muskel jetzt?“ gleichzeitig nie gelernt hätte. In der Mitte läuft eine Sekunde in Zeitlupe: In derselben Zeit trifft das Jagd-Gehirn 10 Entscheidungen, das Lauf-Gehirn gibt 50 Gelenk-Befehle. Klick: Das Jagd-Gehirn sieht 27 Werte beim Myrranox und 29 beim DC, jeweils über die letzten drei Momente – Hunger, Müdigkeit, wo die Beute ist, Ruheplatz, Revier, den Rivalen und acht Sicht-Strahlen zu Hindernissen. Es entscheidet nur zwei Dinge: Tempo und Drehung. Klick: Das Lauf-Gehirn bekommt diesen Auftrag und sieht seinen eigenen Körper – beim Myrranox 79, beim DC 112 Werte. Es steuert 18 beziehungsweise 29 Gelenk-Motoren. Klick: MuJoCo rechnet aus, was dabei wirklich passiert. Klick: Daraus werden neue Messwerte, und der Energieverbrauch der Beine macht hungrig und müde. Der Kreis schließt sich.</aside>
</section>
"""
open(OUT, "w", encoding="utf-8").write(slide)
print("written", len(slide.encode()), "bytes;", "tempo embed", len(TEMPO.encode()), "bytes")
