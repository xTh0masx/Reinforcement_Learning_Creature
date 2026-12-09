"""Appendix formula slides, version 2 (owner: 'not easy to understand and they change too fast'): one calm, still
drawing per slide (live embed, drawn once, no loop) and the explanation revealed step by step with clicks."""
import json
import os

SCR = os.path.dirname(os.path.abspath(__file__))
SERVED = os.path.join(SCR, "artifact-files", "cadf7767-032c-423f-a3c5-ced5149f42f6", "project")
DECK = os.path.join(SCR, "deck", "project")

PRE = r"""
const NS='http://www.w3.org/2000/svg';const S=document.getElementById('s');
function E(t,a,p){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);(p||S).appendChild(e);return e}
function T(x,y,s,sz,c,anc,w){const e=E('text',{x:x,y:y,'font-size':sz||26,fill:c||INK,'text-anchor':anc||'start','font-weight':w||400});e.textContent=s;return e}
const INK='#ECE7D9',SOFT='#AFC2BA',AMB='#E59A1E',BLU='#86AEE6',RED='#E0624F',GRN='#8FC4A8',GRID='rgba(236,231,217,.16)',BG='#1C302A';
const de=(v,d)=>(d===undefined?v.toFixed(2):v.toFixed(d)).replace('.',',').replace('-','−');
function curve(f,x0,x1,X,Y,c,w,dash){let d='';for(let i=0;i<=120;i++){const v=x0+(x1-x0)*i/120;d+=(d?'L':'M')+X(v).toFixed(1)+' '+Y(f(v)).toFixed(1)}
 const a={d:d,fill:'none',stroke:c,'stroke-width':w||6};if(dash)a['stroke-dasharray']=dash;return E('path',a)}
function dot(x,y,c,r){return E('circle',{cx:x,cy:y,r:r||14,fill:c,stroke:BG,'stroke-width':4})}
"""


def embed(label, js, w, h, left=128, top=300):
    page = ("<!doctype html><html><head><meta charset=\"utf-8\"><style>html,body{margin:0;background:transparent;"
            "overflow:hidden;font-family:'Segoe UI',Arial,sans-serif}svg{display:block}</style></head><body>"
            f"<svg id=\"s\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\"></svg><script>{PRE}{js}</script></body></html>")
    assert len(page.encode()) < 16000
    return (f'<x-embed aria-label="{label}" style="position:absolute; left:{left}px; top:{top}px; width:{w}px; '
            f'height:{h}px">{page}</x-embed>')


LAUF = r"""
const X0=90,X1=960,Y0=430,Y1=100,X=v=>X0+v/1.2*(X1-X0),Y=t=>Y0-(Y0-Y1)*t,Tf=v=>Math.exp(-Math.pow((v-.6)/.4,2));
T(20,36,'T · Tempo-Treue bei Soll 0,6 m/s',30,INK,'start',700);
[0,.5,1].forEach(t=>{E('line',{x1:X0,x2:X1,y1:Y(t),y2:Y(t),stroke:GRID,'stroke-width':2});T(X0-14,Y(t)+9,de(t,1),24,SOFT,'end')});
[0,.3,.6,.9,1.2].forEach(v=>T(X(v),468,de(v,1),24,SOFT,'middle'));T((X0+X1)/2,512,'Ist-Tempo in m/s',24,SOFT,'middle');
E('line',{x1:X(.6),x2:X(.6),y1:Y0,y2:Y1-6,stroke:SOFT,'stroke-width':2,'stroke-dasharray':'8 8'});
curve(Tf,0,1.2,X,Y,BLU,6);
dot(X(.6),Y(1),GRN);T(X(.6),Y(1)-24,'genau richtig: 1,00',26,GRN,'middle',700);
dot(X(.5),Y(Tf(.5)),AMB);T(X(.5)-20,Y(Tf(.5))+8,'0,5 m/s: 0,94',26,AMB,'end',700);
dot(X(1.0),Y(Tf(1.0)),SOFT);T(X(1.0)+22,Y(Tf(1.0))-6,'1,0 m/s: 0,37',26,SOFT,'start',700);
dot(X(0),Y(Tf(0)),RED);T(X(0)+10,Y(Tf(0))-40,'steht: 0,11',26,RED,'start',700);
"""

JAGD = r"""
const P=[900,290],S0=[150,290];
E('rect',{x:10,y:60,width:980,height:460,rx:14,fill:'rgba(236,231,217,.05)'});
const cp=E('clipPath',{id:'c'},E('defs',{}));E('rect',{x:10,y:60,width:980,height:460},cp);const g=E('g',{'clip-path':'url(#c)'});
for(let r=150;r<=900;r+=150)E('circle',{cx:P[0],cy:P[1],r:r,fill:'none',stroke:GRID,'stroke-width':2},g);
T(20,36,'Revier von oben · jeder Ring = 5 m näher an der Beute',26,SOFT);
E('polyline',{points:[S0,P].map(p=>p.join(',')).join(' '),fill:'none',stroke:AMB,'stroke-width':6});
const B=[S0,[50,470],[480,110],P];E('polyline',{points:B.map(p=>p.join(',')).join(' '),fill:'none',stroke:BLU,'stroke-width':6,'stroke-dasharray':'14 10'});
dot(S0[0],S0[1],INK,12);T(S0[0]+20,S0[1]-16,'Start',26,INK,'start',700);
dot(P[0],P[1],GRN,18);T(P[0],P[1]-32,'Beute',26,GRN,'middle',700);
T(560,280,'A · direkt',28,AMB,'middle',700);
T(150,445,'B weg: −',28,RED,'start',700);T(700,150,'B näher: +',28,GRN,'start',700);
T(500,505,'Am Ziel: A = B = +1,33',30,INK,'middle',700);
"""

PPO = r"""
const R0=.4,R1=1.8,X0=90,X1=960,Y0=420,Y1=110,lo=.3,hi=1.9,X=r=>X0+(r-R0)/(R1-R0)*(X1-X0),Y=v=>Y0-(v-lo)/(hi-lo)*(Y0-Y1);
T(20,36,'Gute Aktion (Â = +1): Was PPO zählt',30,INK,'start',700);
E('rect',{x:X(.8),y:Y1-10,width:X(1.2)-X(.8),height:Y0-Y1+10,fill:'rgba(143,196,168,.14)'});T((X(.8)+X(1.2))/2,Y1+26,'±20 %',26,GRN,'middle',700);
[.6,.8,1,1.2,1.4,1.6].forEach(r=>T(X(r),458,de(r,1),24,SOFT,'middle'));T((X0+X1)/2,500,'r = wie viel öfter das neue Gehirn die Aktion wählt',24,SOFT,'middle');
[.4,1.1,1.8].forEach(v=>{E('line',{x1:X0,x2:X1,y1:Y(v),y2:Y(v),stroke:GRID,'stroke-width':2});T(X0-12,Y(v)+9,de(v,1),24,SOFT,'end')});
curve(r=>r,R0,R1,X,Y,SOFT,3,'10 8');curve(r=>Math.min(r,1.2),R0,R1,X,Y,AMB,7);
T(X(1.62),Y(1.62)-20,'ohne Grenze',26,SOFT,'middle',700);T(X(1.5),Y(1.2)+44,'flach: mehr lohnt nicht',26,AMB,'middle',700);
E('circle',{cx:X(1.3),cy:Y(1.3),r:11,fill:'none',stroke:SOFT,'stroke-width':3});dot(X(1.3),Y(1.2),AMB);
"""

TEST = r"""
const P=[{x:20,t:'Tempo',mx:1.2,ax:'v in m/s',tk:[0,.3,.6,.9,1.2],g:v=>Math.exp(-Math.pow((v-.6)/.3,2)),dc:.63,my:.652,u:1},
 {x:570,t:'Rumpf',mx:8,ax:'Wippen in cm',tk:[0,2,4,6,8],g:b=>Math.exp(-b/4),dc:1.85,my:1.05,u:0},
 {x:1120,t:'Takt',mx:100,ax:'Schwankung der Schrittdauer in %',tk:[0,25,50,75,100],g:c=>Math.exp(-c/40),dc:.4,my:41,u:0}];
const PW=420,Y0=270,Y1=80;
P.forEach(p=>{const X=v=>p.x+60+v/p.mx*PW,Y=q=>Y0-(Y0-Y1)*q;
 T(p.x+60,32,p.t,30,INK,'start',700);
 [0,1].forEach(q=>{E('line',{x1:p.x+60,x2:p.x+60+PW,y1:Y(q),y2:Y(q),stroke:GRID,'stroke-width':2});T(p.x+48,Y(q)+9,String(q),24,SOFT,'end')});
 p.tk.forEach(v=>T(X(v),304,p.u?de(v,1):String(v),24,SOFT,'middle'));T(p.x+60+PW/2,342,p.ax,24,SOFT,'middle');
 curve(p.g,0,p.mx,X,Y,SOFT,5);
 dot(X(p.dc),Y(p.g(p.dc)),BLU);T(X(p.dc),Y(p.g(p.dc))-24,de(p.g(p.dc)),26,BLU,'middle',700);
 dot(X(p.my),Y(p.g(p.my)),AMB);T(X(p.my),Y(p.g(p.my))+46,de(p.g(p.my)),26,AMB,'middle',700)});
"""


def steps(items, left=1180, top=300, width=612, row=False):
    out = [f'<div class="fm-steps{" fm-row" if row else ""}" style="left:{left}px; top:{top}px; width:{width}px">']
    for i, (head, text, cls) in enumerate(items, 1):
        out.append(f'<div class="fm-step fragment {cls}" data-fragment-index="{i}"><p class="fm-k">{head}</p><p class="fm-t">{text}</p></div>')
    out.append("</div>")
    return "\n".join(out)


SLIDES = {
    "f-lauf": ("Anhang · Formel 1", "Lauf-Belohnung: alles muss stimmen",
               embed("Glockenkurve der Tempo-Treue bei Soll 0,6 Meter pro Sekunde: genau richtig 1,0, bei 0,5 Meter pro Sekunde 0,94, bei 1,0 Meter pro Sekunde 0,37, im Stillstand 0,11.", LAUF, 1000, 540),
               steps([("r = T × (0,2 + 0,8·Ä) × Q", "Drei Noten zwischen 0 und 1, multipliziert, 50-mal pro Sekunde.", ""),
                      ("Läuft gut", "0,94 × 0,84 × 0,74 = <b>0,58</b> Punkte", "fm-amb"),
                      ("Steht still", "0,11 × 0,44 × 1,00 = <b>0,05</b> Punkte. Addiert wären es 0,52 – Stillstehen würde sich lohnen.", "fm-red"),
                      ("Sturz", "Die Übung endet sofort: <b>−10</b> Punkte.", "fm-red")]),
               "Eine Folie, vier Klicks. Links die Tempo-Treue T: Läuft das Tier so schnell wie bestellt? Genau richtig gibt 1, bei 0,5 statt 0,6 Meter pro Sekunde 0,94, wer steht, nur 0,11. Drehungen werden genauso bewertet. Klick: Die Formel. Drei Noten zwischen null und eins werden multipliziert: Tempo-Treue, Tierähnlichkeit und Qualität. Klick: Läuft gut – 0,94 mal 0,84 mal 0,74 ergibt 0,58 Punkte. Klick: Steht still – die Tempo-Note ist klein, also ist das Produkt fast null. Hätte ich addiert, gäbe es über die Hälfte der Punkte fürs Nichtstun. Klick: Ein Sturz beendet die Übung und kostet zehn Punkte."),
    "f-jagd": ("Anhang · Formel 2", "Die Führung Φ zur Beute",
               embed("Revier von oben mit Ringen um die Beute. A läuft direkt vom Start zur Beute. B läuft zuerst weg und dann im Bogen zur Beute. Am Ziel haben beide gleich viel, plus 1,33.", JAGD, 1000, 540),
               steps([("Φ = −2 · Hunger · Abstand / 30 m", "Je näher und je hungriger, desto höher ist Φ.", ""),
                      ("Belohnt wird die Änderung", "1 m näher: <b>+0,05</b>. 1 m weg: <b>−0,05</b> (Hunger 0,8).", "fm-amb"),
                      ("Umwege bringen nichts", "A und B haben am Ziel gleich viel: <b>+1,33</b>. Nur Start und Ziel zählen.", "fm-blu"),
                      ("Die echte Belohnung: der Fang", "1,0 × Hunger = <b>+0,8</b>. Φ zeigt nur die Richtung.", "fm-grn")]),
               "Das Jagd-Gehirn bekommt eine Führung zur Beute, Phi. Klick: Phi ist umso höher, je näher und hungriger das Tier ist. Klick: Belohnt wird nur die Änderung: ein Meter näher bringt plus 0,05, ein Meter weg kostet genauso viel. Klick: A läuft direkt, B macht einen Umweg und verliert zuerst Punkte. Am Ziel haben beide genau gleich viel. Darum kann das Gehirn mit Hin-und-her-Laufen nichts gewinnen, und das beste Verhalten bleibt dasselbe. Klick: Die eigentliche Belohnung ist der Fang, eins mal Hunger. Weitere kleine Posten: Einen Eindringling anlaufen gibt 0,02, zu nah am Rivalen kostet 0,1."),
    "f-ppo": ("Anhang · Formel 3", "PPO: kleine, sichere Lernschritte",
              embed("Diagramm: Für eine gute Aktion steigt der Gewinn mit r nur bis 1,2 und bleibt danach flach. Gestrichelt der Gewinn ohne Grenze. Beispiel: Bei r gleich 1,3 zählt PPO nur 1,2.", PPO, 1000, 540),
              steps([("r: wie viel öfter?", "r = 1,3 heißt: Das neue Gehirn wählt diese Aktion 30 % öfter als das alte.", ""),
                     ("Â: war sie gut?", "Besser als erwartet → öfter wählen. Schlechter → seltener.", "fm-amb"),
                     ("Grenze ±20 %", "Mehr als 20 % öfter bringt keinen Gewinn: Bei r = 1,3 zählt nur 1,2. Die Linie wird flach.", "fm-grn"),
                     ("Warum?", "Ein zu großer Lernschritt könnte ein gut laufendes Gehirn zerstören.", "fm-red")]),
              "So lernt PPO in kleinen Schritten. Klick: r sagt, wie viel öfter das neue Gehirn eine Aktion wählt als das alte. Klick: Â, der Vorteil, sagt, ob die Aktion besser war als erwartet – dann soll sie öfter kommen. Klick: Aber höchstens 20 Prozent öfter pro Lernrunde. Gestrichelt wäre der Gewinn ohne Grenze, orange zählt PPO: ab 1,2 flach. Für schlechte Aktionen gilt dasselbe nach unten. Klick: Der Grund – ein zu großer Schritt kann ein schon gut laufendes Gehirn zerstören. Der Vorteil wird mit GAE geschätzt: wie viel besser es lief, als der Critic erwartet hat, über die nächsten Schritte gewichtet."),
    "f-test": ("Anhang · Formel 4", "So entsteht eine Lauf-Qualität",
               embed("Drei Kurven: Tempo, Rumpf und Takt. Blau der DC Version 12 mit 0,99, 0,63 und 0,99. Orange das Myrranox Version 10 mit 0,97, 0,77 und 0,36.", TEST, 1664, 360),
               steps([("Qualität = Tempo × Rumpf × Takt", "Gleicher Test für alle 363 Gehirne: gehen mit 0,6 m/s. Jeder Sturz halbiert.", ""),
                      ("DC v12 ★", "0,99 × 0,63 × 0,99 = <b>61,6 %</b> – Tempo und Takt fast perfekt", "fm-blu"),
                      ("Myrranox v10 ★", "0,97 × 0,77 × 0,36 = <b>26,5 %</b> – der Takt schwankt um 41 %", "fm-amb")],
                     left=128, top=700, width=1664, row=True),
               "Die Lauf-Qualität aus dem gemeinsamen Test. Drei Kurven: Tempo, ruhiger Rumpf und gleichmäßiger Takt, jede gibt eine Note zwischen null und eins. Klick: Die Noten werden multipliziert, jeder Sturz halbiert. Klick: Der DC, blau – Tempo 0,99, Rumpf 0,63, weil er 1,8 Zentimeter wippt, Takt 0,99. Zusammen 61,6 Prozent. Klick: Das Myrranox, orange – Tempo und Rumpf gut, aber seine Schrittdauer schwankt um 41 Prozent, Takt nur 0,36. Deshalb 26,5 Prozent."),
}

for sid, (eyebrow, title, emb, st, aside) in SLIDES.items():
    html = f"""<section id="{sid}" class="forest">
<p class="eyebrow r" style="--i:0">{eyebrow}</p>
<h2 class="r" style="--i:1">{title}</h2>
{emb}
{st}
<aside>{aside}</aside>
</section>
"""
    open(os.path.join(DECK, "slides", sid + ".html"), "w", encoding="utf-8").write(html)

css = open(os.path.join(SERVED, "deck.css"), encoding="utf-8").read()
css += """
/* appendix formula slides v2: explanation in click steps */
.fm-steps { position: absolute; display: flex; flex-direction: column; gap: 22px; }
.fm-row { flex-direction: row; gap: 40px; }
.fm-row .fm-step { flex: 1; }
.fm-step { border-left: 5px solid var(--line); padding-left: 22px; display: flex; flex-direction: column; gap: 4px; }
.fm-k { font-size: 30px; font-weight: 700; color: var(--ink); }
.fm-t { font-size: 26px; line-height: 1.35; color: var(--soft); }
.fm-t b { color: var(--ink); }
.fm-amb { border-left-color: var(--amber); }
.fm-blu { border-left-color: var(--blue); }
.fm-red { border-left-color: var(--red); }
.fm-grn { border-left-color: #8FC4A8; }
"""
open(os.path.join(DECK, "deck.css"), "w", encoding="utf-8").write(css)
print("ok")
