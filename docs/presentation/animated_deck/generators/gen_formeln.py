"""Appendix: four animated formula slides (live embeds with a small JS animation each, looping):
f-lauf (walk reward), f-jagd (potential shaping), f-ppo (PPO clip), f-test (evaluation). Inserted after 'anhang'."""
import json
import os

SCR = os.path.dirname(os.path.abspath(__file__))
SERVED = os.path.join(SCR, "artifact-files", "cadf7767-032c-423f-a3c5-ced5149f42f6", "project")
DECK = os.path.join(SCR, "deck", "project")
W, H = 1664, 540

PRE = r"""
const W=1664,NS='http://www.w3.org/2000/svg';const S=document.getElementById('s');
function E(t,a,p){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);(p||S).appendChild(e);return e}
function T(x,y,s,sz,c,anc,w){const e=E('text',{x:x,y:y,'font-size':sz||26,fill:c||INK,'text-anchor':anc||'start','font-weight':w||400});e.textContent=s;return e}
function A(e,a){for(const k in a)e.setAttribute(k,a[k])}
const INK='#ECE7D9',SOFT='#AFC2BA',AMB='#E59A1E',BLU='#86AEE6',RED='#E0624F',GRN='#8FC4A8',GRID='rgba(236,231,217,.16)';
const de=(v,d)=>(d===undefined?v.toFixed(2):v.toFixed(d)).replace('.',',').replace('-','−');
const sg=(v,d)=>(v>=0?'+':'')+de(v,d);
const ease=t=>t<=0?0:t>=1?1:(t<.5?2*t*t:1-Math.pow(-2*t+2,2)/2);
const cl=(x,a,b)=>Math.max(a,Math.min(b,x));
let t0=null;function loop(f){function k(ts){if(t0===null)t0=ts;f((ts-t0)/1000);requestAnimationFrame(k)}f(0);requestAnimationFrame(k)}
"""


def embed(label, js, top=300, height=H):
    page = ("<!doctype html><html><head><meta charset=\"utf-8\"><style>html,body{margin:0;background:transparent;"
            "overflow:hidden;font-family:'Segoe UI',Arial,sans-serif}svg{display:block}</style></head><body>"
            f"<svg id=\"s\" width=\"{W}\" height=\"{height}\" viewBox=\"0 0 {W} {height}\"></svg><script>{PRE}{js}</script></body></html>")
    assert len(page.encode()) < 16000, (label, len(page.encode()))
    return (f'<x-embed aria-label="{label}" style="position:absolute; left:128px; top:{top}px; width:{W}px; '
            f'height:{height}px">{page}</x-embed>')


# ------------------------------------------------------------------------------------------------ 1 walk reward
LAUF = r"""
const X0=110,X1=760,Y0=410,Y1=95,vx=v=>X0+(v/1.2)*(X1-X0),ty=t=>Y0-(Y0-Y1)*t,Tf=v=>Math.exp(-Math.pow((v-.6)/.4,2));
T(40,36,'T = exp(−(Δv/τ)²)  ·  τ = 0,5·|v_soll| + 0,1 = 0,4 m/s',26,INK,'start',700);
[0,.5,1].forEach(t=>{E('line',{x1:X0,x2:X1,y1:ty(t),y2:ty(t),stroke:GRID,'stroke-width':2});T(X0-14,ty(t)+9,de(t,1),24,SOFT,'end')});
[0,.3,.6,.9,1.2].forEach(v=>T(vx(v),446,de(v,1),24,SOFT,'middle'));
T((X0+X1)/2,488,'Ist-Tempo in m/s (Soll 0,6)',24,SOFT,'middle');
E('line',{x1:vx(.6),x2:vx(.6),y1:Y0,y2:Y1-10,stroke:SOFT,'stroke-width':2,'stroke-dasharray':'8 8'});
let d='';for(let v=0;v<=1.2001;v+=.01)d+=(d?'L':'M')+vx(v).toFixed(1)+' '+ty(Tf(v)).toFixed(1);
E('path',{d:d,fill:'none',stroke:BLU,'stroke-width':6});
const yt=ty(Math.exp(-1));E('line',{x1:vx(.6),x2:vx(1.0),y1:yt,y2:yt,stroke:SOFT,'stroke-width':2});T(vx(.8),yt-10,'τ',26,SOFT,'middle');
const dot=E('circle',{r:14,fill:AMB,stroke:'#1C302A','stroke-width':4});const dl=T(0,0,'',28,AMB,'middle',700);
const RX=900,BX=1190,BW=330;
const scen=T(RX,40,'',30,AMB,'start',700);
const rows=[['T · Tempo-Treue',112,BLU],['0,2 + 0,8 · Ä',182,AMB],['Q · Qualität',252,RED]];
const bars=rows.map(r=>{T(RX,r[1]+24,r[0],26,INK);E('rect',{x:BX,y:r[1],width:BW,height:34,rx:6,fill:GRID});
 return [E('rect',{x:BX,y:r[1],width:0,height:34,rx:6,fill:r[2]}),T(0,r[1]+27,'',26,INK)]});
E('line',{x1:RX,x2:W-30,y1:310,y2:310,stroke:SOFT,'stroke-width':2});
T(RX,360,'r = T × (0,2 + 0,8·Ä) × Q',28,INK,'start',700);E('rect',{x:BX,y:382,width:BW,height:40,rx:6,fill:GRID});
const rb=E('rect',{x:BX,y:382,width:0,height:40,rx:6,fill:INK}),rv=T(0,412,'',30,INK,'start',700);T(RX,412,'multipliziert',26,INK);
T(RX,474,'addiert (Mittel)',26,SOFT);E('rect',{x:BX,y:448,width:BW,height:34,rx:6,fill:GRID});
const ab=E('rect',{x:BX,y:448,width:0,height:34,rx:6,fill:SOFT}),av=T(0,474,'',26,SOFT);
const msg=T(RX,528,'',26,RED,'start',700);
const SC=[{n:'Fall 1: läuft gut (0,5 m/s)',v:.5,a:.8,q:.74,m:''},
 {n:'Fall 2: steht still',v:0,a:.3,q:1,m:'Addiert würde Stillstehen lohnen!'},
 {n:'Fall 3: viel zu schnell (1,0 m/s)',v:1.0,a:.8,q:.74,m:''},
 {n:'Fall 4: wackelt stark (Σ c·p = 1,5)',v:.6,a:.8,q:.22,m:''},
 {n:'Fall 5: Sturz',v:.35,a:.8,q:0,m:'Sturz: Übung endet, −10 Punkte',f:1}];
const DW=4.2,TR=1.0;
loop(s=>{const n=SC.length,k=Math.floor(s/DW)%n,p=ease((s%DW)/TR),A0=SC[(k+n-1)%n],B=SC[k];
 const v=A0.v+(B.v-A0.v)*p,a=A0.a+(B.a-A0.a)*p,q=A0.q+(B.q-A0.q)*p,Tv=Tf(v),F=.2+.8*a,r=Tv*F*q,ad=(Tv+F+q)/3;
 scen.textContent=B.n;A(dot,{cx:vx(v),cy:ty(Tv)});A(dl,{x:vx(v),y:ty(Tv)-26});dl.textContent='T = '+de(Tv);
 [Tv,F,q].forEach((x,i)=>{A(bars[i][0],{width:BW*x});A(bars[i][1],{x:BX+BW*x+12});bars[i][1].textContent=de(x)});
 A(rb,{width:BW*r});A(rv,{x:BX+BW*r+12});rv.textContent=(B.f&&p>.9)?'−10':de(r);A(rv,{fill:(B.f&&p>.9)?RED:INK});
 A(ab,{width:BW*ad});A(av,{x:BX+BW*ad+12});av.textContent=de(ad);msg.textContent=p>.9?B.m:''});
"""

# ------------------------------------------------------------------------------------------------ 2 hunting: potential
JAGD = r"""
const PX=[960,270],H_=.8,M=30,phi=d=>-2*H_*Math.min(d,30)/30;
E('rect',{x:30,y:60,width:960,height:440,rx:14,fill:'rgba(236,231,217,.05)'});
const cp=E('clipPath',{id:'c'},E('defs',{}));E('rect',{x:30,y:60,width:960,height:440},cp);const rg=E('g',{'clip-path':'url(#c)'});
for(let r=150;r<=900;r+=150)E('circle',{cx:PX[0],cy:PX[1],r:r,fill:'none',stroke:GRID,'stroke-width':2},rg);
T(60,40,'Revier von oben · Ringe = 5 m Abstand',24,SOFT);
E('circle',{cx:PX[0],cy:PX[1],r:18,fill:GRN});T(PX[0]-4,PX[1]-30,'Beute',26,GRN,'end',700);
const st=[190,270],WA=[st,PX],WB=[st,[70,440],[420,110],[330,460],[720,140],[600,430],PX];
function pl(w){const L=[0];for(let i=1;i<w.length;i++)L.push(L[i-1]+Math.hypot(w[i][0]-w[i-1][0],w[i][1]-w[i-1][1]));return L}
const LA=pl(WA),LB=pl(WB);
function at(w,L,f){const s=f*L[L.length-1];let i=1;while(i<L.length-1&&L[i]<s)i++;const u=(s-L[i-1])/(L[i]-L[i-1]||1);
 return [w[i-1][0]+(w[i][0]-w[i-1][0])*u,w[i-1][1]+(w[i][1]-w[i-1][1])*u]}
const tA=E('polyline',{fill:'none',stroke:AMB,'stroke-width':5,'stroke-opacity':.7}),tB=E('polyline',{fill:'none',stroke:BLU,'stroke-width':5,'stroke-opacity':.7});
const cA=E('circle',{r:16,fill:AMB}),cB=E('circle',{r:16,fill:BLU});
const RX=1040;T(RX,40,'Φ = −2 · Hunger · d / 30 m · Hunger 0,8',26,INK,'start',700);
T(RX,82,'Belohnung je Schritt: Φ neu − Φ alt',26,SOFT);
function panel(y,name,c){T(RX,y,name,28,c,'start',700);const sv=T(W-20,y,'',28,c,'end',700),dd=T(RX,y+40,'',26,SOFT);
 E('line',{x1:1180,x2:1180,y1:y+54,y2:y+94,stroke:SOFT,'stroke-width':2});const b=E('rect',{x:1180,y:y+60,width:0,height:28,rx:5,fill:c});return [sv,dd,b]}
const PA=panel(145,'A · direkt',AMB),PB=panel(265,'B · Umweg',BLU);
const m1=T(RX,420,'',26,INK,'start',700),m2=T(RX,462,'',26,GRN,'start',700),m3=T(RX,504,'',26,SOFT);
const SC=300/1.4,D=7,HOLD=3.5,ps=phi(Math.hypot(PX[0]-st[0],PX[1]-st[1])/M);
function upd(P,pos,trail,line,f,w,L){const d=Math.hypot(PX[0]-pos[0],PX[1]-pos[1])/M,s=phi(d)-ps;
 P[0].textContent='Σ = '+sg(s);P[1].textContent='d = '+de(d,1)+' m · Φ = '+de(phi(d));
 A(P[2],{x:s>=0?1180:1180+s*SC,width:Math.abs(s)*SC});
 const pts=[];for(let k=0;k<=60;k++){const q=at(w,L,f*k/60);pts.push(q[0].toFixed(0)+','+q[1].toFixed(0))}A(line,{points:pts.join(' ')})}
loop(s=>{const c=s%(D+HOLD),f=cl(c/D,0,1),pa=at(WA,LA,f),pb=at(WB,LB,f);
 A(cA,{cx:pa[0],cy:pa[1]});A(cB,{cx:pb[0],cy:pb[1]});upd(PA,pa,0,tA,f,WA,LA);upd(PB,pb,0,tB,f,WB,LB);
 const done=c>=D;m1.textContent=done?'Beide gleich: Σ = Φ Ende − Φ Start = '+sg(-ps):'Zickzack bringt nichts: weg = Minus';
 m2.textContent=done?'+ Fang: 1,0 × Hunger = +0,80':'';m3.textContent=done?'Der Weg zeigt die Richtung, ändert aber nicht das Ziel':''});
"""

# ------------------------------------------------------------------------------------------------ 3 PPO clip
PPO = r"""
const R0=.4,R1=1.8;
function plot(x0,adv,col,title,flatTxt,fx){const x1=x0+700,y0=430,y1=110,lo=adv>0?.3:-1.9,hi=adv>0?1.9:-.3;
 const X=r=>x0+(r-R0)/(R1-R0)*(x1-x0),Y=v=>y0-(v-lo)/(hi-lo)*(y0-y1);
 T(x0,34,title,28,col,'start',700);
 E('rect',{x:X(.8),y:y1-10,width:X(1.2)-X(.8),height:y0-y1+10,fill:'rgba(143,196,168,.14)'});
 T((X(.8)+X(1.2))/2,y1+24,'±20 %',24,GRN,'middle',700);
 [.6,.8,1,1.2,1.4,1.6].forEach(r=>T(X(r),466,de(r,1),24,SOFT,'middle'));T((x0+x1)/2,506,'r = π neu / π alt',24,SOFT,'middle');
 [lo+.1,(lo+hi)/2,hi-.1].forEach(v=>{E('line',{x1:x0,x2:x1,y1:Y(v),y2:Y(v),stroke:GRID,'stroke-width':2});T(x0-12,Y(v)+9,de(v,1),24,SOFT,'end')});
 const L=r=>Math.min(r*adv,cl(r,.8,1.2)*adv);let d1='',d2='';
 for(let r=R0;r<=R1+1e-6;r+=.02){d1+=(d1?'L':'M')+X(r).toFixed(1)+' '+Y(r*adv).toFixed(1);d2+=(d2?'L':'M')+X(r).toFixed(1)+' '+Y(L(r)).toFixed(1)}
 E('path',{d:d1,fill:'none',stroke:SOFT,'stroke-width':3,'stroke-dasharray':'10 8'});E('path',{d:d2,fill:'none',stroke:col,'stroke-width':7});
 T(X(fx),Y(L(fx))+40,flatTxt,24,col,'middle',700);
 const h=E('circle',{r:11,fill:'none',stroke:SOFT,'stroke-width':3}),p=E('circle',{r:14,fill:col,stroke:'#1C302A','stroke-width':4}),lab=T(x0,72,'',26,INK);
 return r=>{A(h,{cx:X(r),cy:Y(r*adv)});A(p,{cx:X(r),cy:Y(L(r))});lab.textContent='r = '+de(r)+' · ohne Grenze '+de(r*adv)+' · PPO nimmt '+de(L(r))}}
const fa=plot(110,1,AMB,'Gute Aktion: Â = +1','flach: lohnt nicht',1.5),fb=plot(940,-1,BLU,'Schlechte Aktion: Â = −1','flach: lohnt nicht',.58);
loop(s=>{const r=1.1+.62*Math.sin(s*2*Math.PI/9);fa(r);fb(r)});
"""

# ------------------------------------------------------------------------------------------------ 4 evaluation
TEST = r"""
const P=[{x:20,t:'Tempo',f:'exp(−((v−0,6)/0,3)²)',mx:1.2,ax:'v in m/s',tk:[0,.3,.6,.9,1.2],g:v=>Math.exp(-Math.pow((v-.6)/.3,2)),dc:.63,my:.652,u:1},
 {x:570,t:'Rumpf',f:'exp(−Wippen / 4 cm)',mx:8,ax:'Wippen in cm',tk:[0,2,4,6,8],g:b=>Math.exp(-b/4),dc:1.85,my:1.05,u:0},
 {x:1120,t:'Takt',f:'exp(−Streuung / 40 %)',mx:100,ax:'Streuung der Schrittdauer in %',tk:[0,25,50,75,100],g:c=>Math.exp(-c/40),dc:.4,my:41,u:0}];
const PW=420,Y0=290,Y1=95;
P.forEach(p=>{const X=v=>p.x+60+v/p.mx*PW,Y=q=>Y0-(Y0-Y1)*q;p.X=X;p.Y=Y;
 T(p.x+60,30,p.t+' = '+p.f,24,INK,'start',700);
 [0,1].forEach(q=>{E('line',{x1:p.x+60,x2:p.x+60+PW,y1:Y(q),y2:Y(q),stroke:GRID,'stroke-width':2});T(p.x+48,Y(q)+9,de(q,0),24,SOFT,'end')});
 p.tk.forEach(v=>T(X(v),324,p.u?de(v,1):String(v),24,SOFT,'middle'));T(p.x+60+PW/2,360,p.ax,24,SOFT,'middle');
 let d='';for(let i=0;i<=100;i++){const v=p.mx*i/100;d+=(d?'L':'M')+X(v).toFixed(1)+' '+Y(p.g(v)).toFixed(1)}
 E('path',{d:d,fill:'none',stroke:SOFT,'stroke-width':5});
 p.cd=E('circle',{r:13,fill:BLU,stroke:'#1C302A','stroke-width':4});p.cm=E('circle',{r:13,fill:AMB,stroke:'#1C302A','stroke-width':4});
 p.ld=T(0,0,'',26,BLU,'middle',700);p.lm=T(0,0,'',26,AMB,'middle',700)});
const rows=[{y:420,n:'DC v12 ★',c:BLU,k:'dc',q:.616},{y:492,n:'Myrranox v10 ★',c:AMB,k:'my',q:.265}];
rows.forEach(r=>{T(40,r.y+26,r.n,28,r.c,'start',700);r.eq=T(330,r.y+26,'',28,INK);E('rect',{x:1120,y:r.y,width:500,height:36,rx:6,fill:GRID});
 r.b=E('rect',{x:1120,y:r.y,width:0,height:36,rx:6,fill:r.c});r.v=T(0,r.y+28,'',28,INK,'start',700)});
const CY=11;
loop(s=>{const c=s%CY;
 P.forEach((p,i)=>{const f=ease((c-.4-i*.9)/1.6);[['dc',p.cd,p.ld,0],['my',p.cm,p.lm,0]].forEach(([k,ci,la,dx])=>{
  const v=p[k]*f,q=p.g(v);A(ci,{cx:p.X(v),cy:p.Y(q)});A(la,{x:p.X(v)+dx,y:p.Y(q)+(k==='dc'?-24:46)});la.textContent=f>0?de(q):''})});
 rows.forEach((r,j)=>{const fs=P.map(p=>p.g(p[r.k])),n=Math.floor(cl((c-4.2-j*.4)/.7,0,4));
  r.eq.textContent=fs.slice(0,Math.min(n,3)).map(x=>de(x)).join(' × ')+(n>=4?'  =':'');
  const g=ease((c-7-j*.5)/1.2);A(r.b,{width:500*r.q*g});A(r.v,{x:1120+500*r.q*g+12});r.v.textContent=g>0?de(100*r.q*g,1)+' %':''})});
"""

SLIDES = {
    "f-lauf": ("Anhang · Formel 1", "Lauf-Belohnung in Aktion",
               embed("Animation: Der Punkt läuft auf der Glockenkurve der Tempo-Treue. Rechts werden fünf Fälle durchgespielt: läuft gut, steht still, zu schnell, wackelt, Sturz. Balken zeigen T, den Ähnlichkeits-Faktor, Q, das Produkt und zum Vergleich den Mittelwert.", LAUF),
               "Drehung genauso: τ′ = 0,5·|ω soll| + 0,15 rad/s · Stillstehen bei Soll 0,6 m/s: T ≈ 0,11 · Sturz: −10 Punkte und Ende der Übung",
               "Die Lauf-Belohnung in fünf Fällen. Links die Tempo-Treue T als Glockenkurve: Bei genau 0,6 Meter pro Sekunde gibt es 1, bei 0,4 daneben – das ist Tau – noch 37 Prozent. Tau wächst mit dem Soll-Tempo, bei Drehungen gilt dasselbe mit Tau-Strich gleich 0,5 mal Soll-Drehung plus 0,15. Rechts die drei Faktoren und ihr Produkt. Fall 1, läuft gut: 0,94 mal 0,84 mal 0,74 gibt 0,58. Fall 2, steht still: T fällt auf 0,11, das Produkt auf fast null. Der graue Balken zeigt, was beim Addieren herauskäme: über die Hälfte der Punkte fürs Nichtstun – genau die Stillstand-Falle. Fall 3, zu schnell: T sinkt auf 0,37. Fall 4, wackelt: Q fällt auf 0,22. Fall 5, Sturz: Die Übung endet sofort und es gibt minus zehn Punkte."),
    "f-jagd": ("Anhang · Formel 2", "Die Führung Φ zur Beute",
               embed("Animation: Zwei Raubtiere laufen zur Beute, A direkt, B im Zickzack mit Umwegen. Rechts die laufende Summe der Belohnung aus der Änderung von Phi; beide kommen mit derselben Summe an.", JAGD),
               "Weitere Posten der Jagd-Belohnung: Eindringling im eigenen Revier anlaufen +0,02 · näher als 2 m am Rivalen −0,1 je Schritt",
               "Warum die Führung Phi das Ziel nicht verfälscht. Phi ist minus zwei mal Hunger mal Abstand durch 30 Meter: Je näher und je hungriger, desto höher. Belohnt wird nur die Änderung von Phi. A läuft direkt, B macht Umwege und läuft auch mal weg – dann wird seine Summe kleiner. Am Ziel haben beide genau gleich viel: Phi am Ende minus Phi am Start, plus 1,37. Die Summe hängt nur von Start und Ziel ab, nicht vom Weg. Man kann sie also nicht durch Hin-und-her-Laufen sammeln, und das beste Verhalten bleibt dasselbe. Die eigentliche Belohnung ist der Fang: eins mal Hunger, hier 0,8. Unten zwei Posten, die auf der Tabelle fehlen: Einen Eindringling im eigenen Revier anlaufen gibt 0,02 pro Schritt, näher als zwei Meter an einem Rivalen kostet 0,1."),
    "f-ppo": ("Anhang · Formel 3", "PPO: kleine, sichere Lernschritte",
              embed("Animation: Zwei Diagramme der PPO-Zielfunktion über dem Verhältnis r. Links eine gute Aktion, die Linie wird oberhalb von 1,2 flach. Rechts eine schlechte Aktion, die Linie wird unterhalb von 0,8 flach. Ein Punkt wandert über r.", PPO),
              "Â, der Vorteil, kommt aus GAE: δ = r + γ·V(s′) − V(s) und Â = δ + γλ·δ′ + (γλ)²·δ″ + … mit λ = 0,95",
              "So funktioniert die Clip-Formel von PPO. r sagt, um wie viel wahrscheinlicher das neue Gehirn eine Aktion wählt als das alte. Links eine gute Aktion, Vorteil plus eins: Je öfter das Gehirn sie wählt, desto besser – aber nur bis plus 20 Prozent. Danach ist die Linie flach, mehr bringt keinen Gewinn. Gestrichelt wäre es ohne Grenze. Rechts eine schlechte Aktion, Vorteil minus eins: Seltener wählen ist gut, aber nur bis minus 20 Prozent. Das Minimum nimmt immer die vorsichtigere Schätzung. So kann ein einzelner Lernschritt ein gut laufendes Gehirn nicht kaputt machen. Der Vorteil selbst kommt aus GAE: der Überraschung, wie viel besser es lief als der Critic erwartet hat, über die nächsten Schritte gewichtet."),
    "f-test": ("Anhang · Formel 4", "So entsteht eine Lauf-Qualität",
               embed("Animation: Drei Kurven für Tempo, Rumpf und Takt. Blau der DC Version 12, orange das Myrranox Version 10 wandern auf ihre Werte. Darunter werden die drei Faktoren multipliziert: DC 61,6 Prozent, Myrranox 26,5 Prozent.", TEST),
               "Fester Test für alle 363 Gehirne: gehen mit 0,6 m/s, gleiche Startbedingungen · jeder Sturz halbiert das Ergebnis",
               "Die Lauf-Qualität aus dem gemeinsamen Test, nachgerechnet an den beiden freigegebenen Gehirnen. Tempo: Der DC liegt nur 3 Zentimeter pro Sekunde daneben, 0,99. Rumpf: Er wippt 1,8 Zentimeter, 0,63. Takt: Seine Schrittdauer schwankt kaum, 0,99. Zusammen 61,6 Prozent. Das Myrranox: Tempo 0,97 und Rumpf 0,77 sind gut, aber seine Schrittdauer schwankt um 41 Prozent – Takt nur 0,36. Deshalb 26,5 Prozent. Der Test misst nicht, ob alle Beine benutzt werden; er ist bewusst einfach und für alle Versionen gleich."),
}

for sid, (eyebrow, title, emb, note, aside) in SLIDES.items():
    html = f"""<section id="{sid}" class="forest">
<p class="eyebrow r" style="--i:0">{eyebrow}</p>
<h2 class="r" style="--i:1">{title}</h2>
{emb}
<p class="small fm-note r" style="--i:3">{note}</p>
<aside>{aside}</aside>
</section>
"""
    open(os.path.join(DECK, "slides", sid + ".html"), "w", encoding="utf-8").write(html)
    print(sid, len(html.encode()))

d = json.load(open(os.path.join(SERVED, "deck.json"), encoding="utf-8"))
o = d["order"]
for sid in SLIDES:
    if sid in o:
        o.remove(sid)
i = o.index("anhang") + 1
o[i:i] = list(SLIDES)
json.dump(d, open(os.path.join(DECK, "deck.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
css = open(os.path.join(SERVED, "deck.css"), encoding="utf-8").read()
if ".fm-note" not in css:
    css += "\n/* appendix formula slides */\n.fm-note { position: absolute; left: 128px; top: 872px; width: 1664px; }\n"
open(os.path.join(DECK, "deck.css"), "w", encoding="utf-8").write(css)
print(o)
