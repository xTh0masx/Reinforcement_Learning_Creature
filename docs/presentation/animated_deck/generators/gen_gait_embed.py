"""Gait slides as live embeds: each drawing is a small page (inline SVG + CSS keyframes) in an <x-embed>, because the
deck did not play the SVG's own SMIL. Legs rotate about their hips (transform-origin), feet glow while on the ground.
The drawings keep their place: an empty 760 x 430 box in the flow, the embed pinned over it."""
import os
import re

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deck", "project", "slides")
AMBER, BLUE, LEG, DARK = "#E59A1E", "#86AEE6", "#5E726B", "#3E4F49"
POS = [(128, 346), (992, 346)]            # where the two 760 x 430 drawings sit on the slide

CSS = """
html,body{margin:0;background:transparent;overflow:hidden}
svg{display:block}
.leg{animation-timing-function:linear;animation-iteration-count:infinite}
.foot{animation-timing-function:linear;animation-iteration-count:infinite}
@keyframes topS{0%{transform:rotate(12deg)}50%{transform:rotate(-12deg)}100%{transform:rotate(12deg)}}
@keyframes botS{0%{transform:rotate(-12deg)}50%{transform:rotate(12deg)}100%{transform:rotate(-12deg)}}
@keyframes topW{0%{transform:rotate(-12deg)}50%{transform:rotate(12deg)}100%{transform:rotate(-12deg)}}
@keyframes botW{0%{transform:rotate(12deg)}50%{transform:rotate(-12deg)}100%{transform:rotate(12deg)}}
@keyframes jit{0%{transform:rotate(8deg)}50%{transform:rotate(-8deg)}100%{transform:rotate(8deg)}}
@keyframes air{0%{transform:rotate(-4deg)}50%{transform:rotate(4deg)}100%{transform:rotate(-4deg)}}
@keyframes glowS{0%,42%{opacity:1}52%,92%{opacity:.15}100%{opacity:1}}
@keyframes glowW{0%,42%{opacity:.15}52%,92%{opacity:1}100%{opacity:.15}}
@keyframes flick{0%{opacity:1}50%{opacity:.15}100%{opacity:1}}
@keyframes rare{0%,60%{opacity:.15}75%{opacity:1}90%,100%{opacity:.15}}
"""


def leg(hip, foot, color, dur, delay=0.0, swing="S", width=10, r=22, kind=None):
    """swing S: on the ground (glowing, pushing back) in the first half; W: swinging forward first."""
    hx, hy = hip
    fx, fy = foot
    top = fy < hy
    if kind == "jit":
        anim, glow = "jit", "flick"
    elif kind == "air":
        anim, glow = "air", None
    elif kind == "rare":
        anim, glow = "air", "rare"
    else:
        anim = ("top" if top else "bot") + swing
        glow = "glow" + swing
    g = (f'<g class="leg" style="transform-origin:{hx}px {hy}px;animation-name:{anim};animation-duration:{dur}s;'
         f'animation-delay:{delay:g}s">'
         f'<line x1="{hx}" y1="{hy}" x2="{fx}" y2="{fy}" stroke="{LEG}" stroke-width="{width}" stroke-linecap="round"/>')
    if glow:
        g += (f'<circle class="foot" cx="{fx}" cy="{fy}" r="{r}" fill="{color}" '
              f'style="animation-name:{glow};animation-duration:{dur}s;animation-delay:{delay:g}s"/>')
    else:
        g += f'<circle cx="{fx}" cy="{fy}" r="{r - 2}" fill="{DARK}"/>'
    return g + "</g>"


INSECT = ('<ellipse cx="230" cy="215" rx="140" ry="62" fill="#8FA39B"/>'
          '<ellipse cx="400" cy="215" rx="85" ry="48" fill="#AFC2BA"/>'
          '<ellipse cx="520" cy="215" rx="46" ry="38" fill="#AFC2BA"/>')
DC = ('<path d="M150 215 L20 200 L20 230 Z" fill="#8FA39B"/>'
      '<ellipse cx="385" cy="215" rx="240" ry="72" fill="#8FA39B"/>'
      '<ellipse cx="650" cy="215" rx="62" ry="46" fill="#AFC2BA"/>')


def page(legs, body):
    return (f"<!doctype html><html><head><meta charset=\"utf-8\"><style>{CSS}</style></head><body>"
            f'<svg width="760" height="430" viewBox="0 0 760 430">{"".join(legs)}{body}</svg></body></html>')


T = 1.8
myr_v1 = page([
    leg((450, 190), (505, 115), None, 2.4, kind="air"),
    leg((450, 240), (505, 315), None, 2.4, -1.2, kind="air"),
    leg((400, 190), (400, 35), BLUE, 0.7, kind="jit"),
    leg((400, 240), (400, 395), AMBER, 1.3, -0.4, kind="jit"),
    leg((350, 190), (250, 60), AMBER, 0.9, -0.2, kind="jit"),
    leg((350, 240), (250, 370), BLUE, 3.0, kind="rare"),
], INSECT)
myr_v10 = page([
    leg((450, 190), (560, 60), AMBER, T),
    leg((400, 240), (400, 395), AMBER, T),
    leg((350, 190), (250, 60), AMBER, T),
    leg((450, 240), (560, 370), BLUE, T, swing="W"),
    leg((400, 190), (400, 35), BLUE, T, swing="W"),
    leg((350, 240), (250, 370), BLUE, T, swing="W"),
], INSECT)


def dc_leg(hip, foot, color, phase):
    return leg(hip, foot, color, T, -((1 - phase) % 1) * T, width=14, r=26)


FL, FR, HL, HR = ((520, 170), (540, 70)), ((520, 260), (540, 360)), ((250, 170), (260, 70)), ((250, 260), (260, 360))
dc_v1 = page([dc_leg(*FL, BLUE, 0.0), dc_leg(*FR, BLUE, 0.12), dc_leg(*HL, AMBER, 0.41), dc_leg(*HR, AMBER, 0.53)], DC)
dc_v12 = page([dc_leg(*FL, BLUE, 0.0), dc_leg(*HL, AMBER, 0.22), dc_leg(*FR, BLUE, 0.48), dc_leg(*HR, AMBER, 0.93)], DC)


def rebuild(path, first, second, labels):
    s = open(path, encoding="utf-8").read()
    # the two drawings in the flow become empty boxes of the same size
    for _ in range(2):
        a = s.index("<svg")
        b = s.index("</svg>", a) + 6
        s = s[:a] + '<div class="gait-space"></div>' + s[b:]
    embeds = "".join(
        f'<x-embed aria-label="{lab}" style="position:absolute; left:{x}px; top:{y}px; width:760px; height:430px">{html}</x-embed>\n'
        for (x, y), html, lab in zip(POS, (first, second), labels))
    s = s.replace("<aside>", embeds + "<aside>", 1)
    open(path, "w", encoding="utf-8").write(s)
    sizes = [len(e.encode()) for e in (first, second)]
    print(os.path.basename(path), "embed bytes", sizes)


rebuild(os.path.join(D, "trittmuster.html"), myr_v1, myr_v10,
        ["Myrranox von oben, Version 1: Die Vorderbeine hängen in der Luft, drei Beine zappeln unregelmäßig",
         "Myrranox von oben, Version 10: Zwei Dreiergruppen von Beinen schwingen im Wechsel vor und zurück"])
rebuild(os.path.join(D, "dc-rhythmus.html"), dc_v1, dc_v12,
        ["DC von oben, Version 1: Vorder- und Hinterpfoten springen fast paarweise",
         "DC von oben, Version 12: Die vier Pfoten setzen nacheinander auf, diagonale Paare fast zusammen"])
