"""Seven presentation-ready figures of the intermediate results (German, 1920 x 1080, the decks' colours and fonts).

    python make_summary_figures.py            # docs/figures/summary/0N_<name>.png

1 footfall before / after (Myrranox v1 vs v10, recorded fresh)   2 DC physics body v11 vs v12
3 wolf reference and the rules taken from it                       4 the DC hand / skeleton problem
5 folded arms vs T-rex arms                                        6 learning curve of all 363 brains
7 the game today (screenshots: python -m game.play --shot ... --clean, see docs/figures/summary/src)
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from PIL import Image

OUT = "docs/figures/summary"
FIG = "docs/figures"
# deck theme (docs/presentation/src/build_10min.js)
DK, DK2, LT2 = "#1C2321", "#1F3A35", "#EDF2EF"
AMBER, TEAL, RED, SLATE, SAGE, GOLD = "#D98E04", "#2E7D6B", "#B23A48", "#5B6C8F", "#8FA89B", "#C9B27C"
GREY = "#5F6B68"
HEAD, BODY = "Cambria", "Calibri"
plt.rcParams.update({"font.family": BODY, "font.size": 15, "axes.edgecolor": "#B8C2BF", "axes.labelcolor": DK,
                     "xtick.color": GREY, "ytick.color": GREY})
N_FIGS = 7


def page(n, title, subtitle):
    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor("white")
    fig.text(0.045, 0.915, title, fontsize=34, fontweight="bold", family=HEAD, color=DK2, va="center")
    fig.text(0.045, 0.85, subtitle, fontsize=18, color=GREY, va="center")
    fig.add_artist(plt.Line2D([0.045, 0.12], [0.81, 0.81], color=AMBER, lw=4, transform=fig.transFigure))
    fig.text(0.045, 0.03, f"Endemic Creatures  ·  Zwischenergebnis {n} / {N_FIGS}", fontsize=12, color="#8A9592")
    return fig


def badge(fig, x, y, text, color, size=15):
    fig.text(x, y, text, fontsize=size, fontweight="bold", color="white", va="center", ha="left",
             bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.6", fc=color, ec="none"))


def image(fig, rect, path, crop=None):
    ax = fig.add_axes(rect)
    im = Image.open(path).convert("RGB")
    if crop:
        im = im.crop(crop)
    ax.imshow(im)
    ax.set_axis_off()
    ax.apply_aspect()
    return ax.get_position()


def above(fig, pos, text, color):
    badge(fig, pos.x0 + 0.008, pos.y1 + 0.035, text, color)


def below(fig, pos, text, size=15, color=DK, dy=0.025):
    fig.text(pos.x0 + 0.008, pos.y0 - dy, text, fontsize=size, color=color, va="top", linespacing=1.35)


def card(fig, x, y, w, h, head, text, color):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", fc=LT2, ec="none",
                                  transform=fig.transFigure))
    fig.add_artist(plt.Line2D([x + 0.004, x + 0.004], [y + 0.012, y + h - 0.012], color=color, lw=5,
                              transform=fig.transFigure))
    fig.text(x + 0.018, y + h - 0.035, head, fontsize=17, fontweight="bold", color=DK2, va="top")
    import textwrap
    fig.text(x + 0.018, y + h - 0.085, textwrap.fill(text, 30), fontsize=15, color=DK, va="top", linespacing=1.4)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------------------------------------------- 1 footfall
def footfall():
    from gait_analysis import record
    legs = ["vorne links", "vorne rechts", "Mitte links", "Mitte rechts", "hinten links", "hinten rechts"]
    group = [0, 1, 1, 0, 0, 1]                      # tripod A = L1 R2 L3, B = R1 L2 R3
    fig = page(1, "Trittmuster: vom Zappeln zum Insektengang",
               "Myrranox bei 0,6 m/s – jeder Balken ist ein Fuss am Boden, die Farbe zeigt seine Dreifuss-Gruppe")
    rows = [("models/myr_legs_v1", "VORHER  ·  Version 1", RED,
             "Vorderbeine bleiben in der Luft, drei Beine trippeln 9–12-mal pro Sekunde"),
            ("models/myr_legs_v10", "NACHHER  ·  Version 10", TEAL,
             "Zwei Dreiergruppen wechseln sich ab: immer drei Beine tragen, 87 % im Gegentakt")]
    for k, (path, tag, col, note) in enumerate(rows):
        _, contact, _, _ = record(path, "myrranox", 0.6, seconds=5.0)
        dt = 0.02
        c = contact[50:250]                         # 4 s after the start
        top = 0.71 - k * 0.36
        ax = fig.add_axes([0.16, top - 0.25, 0.79, 0.25])
        for j in range(6):
            on = np.flatnonzero(np.diff(np.r_[0, c[:, j].astype(int), 0]))
            for a, b in zip(on[::2], on[1::2]):
                ax.add_patch(plt.Rectangle((a * dt, 5 - j - 0.36), (b - a) * dt, 0.72,
                                           color=AMBER if group[j] == 0 else TEAL, lw=0))
        ax.set_xlim(0, 4)
        ax.set_ylim(-0.6, 5.6)
        ax.set_yticks(range(6))
        ax.set_yticklabels(legs[::-1], fontsize=13)
        ax.tick_params(length=0)
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_xticklabels(["0 s", "1 s", "2 s", "3 s", "4 s"] if k == 1 else [], fontsize=12)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="x", alpha=0.25)
        badge(fig, 0.045, top + 0.03, tag, col)
        fig.text(0.27, top + 0.03, note, fontsize=16, color=DK, va="center")
    badge(fig, 0.47, 0.035, "Gruppe A: links vorne · rechts Mitte · links hinten", AMBER, 12)
    badge(fig, 0.73, 0.035, "Gruppe B: rechts vorne · links Mitte · rechts hinten", TEAL, 12)
    save(fig, "01_trittmuster.png")


# ---------------------------------------------------------------------------------------------------- 2 body
def body():
    fig = page(2, "Der Physik-Körper des DC wird genau",
               "Was das Lauf-Gehirn spürt: aus 24 groben Blöcken werden 218 Teilstücke des echten Modells (CoACD)")
    src = os.path.join(FIG, "dc_physics_body_v11_vs_v12.jpg")
    a = image(fig, [0.035, 0.2, 0.46, 0.52], src, (20, 500, 690, 830))
    b = image(fig, [0.515, 0.2, 0.46, 0.52], src, (720, 490, 1390, 830))
    above(fig, a, "VORHER  ·  Version 11", RED)
    above(fig, b, "NACHHER  ·  Version 12", TEAL)
    below(fig, a, "24 Blöcke · Stacheln und Hörner fehlen\nbis 18 cm neben der echten Form", 16)
    below(fig, b, "218 Teile · Stacheln, Kiefer und Schulterbuckel dabei\nnur 1–4 cm Abweichung, "
          "Physik gleich schnell (1'235 statt 1'311 Schritte/s)", 16)
    save(fig, "02_physik_koerper.png")


# ---------------------------------------------------------------------------------------------------- 3 wolf
def wolf():
    fig = page(3, "Vorbild Wolf: Regeln aus einem echten Laufzyklus",
               "Aus der Vorlage (Sketchfab, Bildschirmaufnahme) wurden vier messbare Regeln für das Gehen abgeleitet")
    src = os.path.join(FIG, "wolf_reference_frames.png")
    cw, ch = 1840 / 4, 868 / 4
    for i, f in enumerate((0, 2, 4, 6)):
        r, c = divmod(f, 4)
        image(fig, [0.035 + i * 0.235, 0.47, 0.225, 0.3], src,
              (int(c * cw) + 30, int(r * ch) + 20, int((c + 1) * cw) - 4, int((r + 1) * ch) - 4))
    rules = [("Gleicher Takt", "Vorder- und Hinterbeine machen gleich viele Schritte", AMBER),
             ("Zwei Pfoten unten", "Im Gehen stehen immer mindestens zwei Pfoten am Boden", TEAL),
             ("Flache Schritte", "Pfoten heben höchstens 8 cm ab, das Handgelenk klappt im Schwung ein", SLATE),
             ("Kopf tief", "Der Hals sitzt in Ruhe 16° tiefer, der Kopf wird getragen statt geworfen", RED)]
    for i, (h, t, col) in enumerate(rules):
        card(fig, 0.035 + i * 0.235, 0.2, 0.225, 0.24, h, t, col)
    fig.text(0.045, 0.13, "Die Regeln gelten nur im Gehen bis 1,2 m/s – im Sprint hätten sie die Bewertung auf null gedrückt.",
             fontsize=14, color=GREY)
    save(fig, "03_wolf_vorbild.png")


# ---------------------------------------------------------------------------------------------------- 4 hand
def hand():
    fig = page(4, "Das Skelett-Problem der DC-Hand",
               "Keine Belohnung kann eine Hand öffnen, deren Gelenk an der falschen Stelle sitzt")
    src = os.path.join(FIG, "dc_hand_v12_rig_folded_open.png")
    a = image(fig, [0.035, 0.2, 0.455, 0.52], src, (60, 60, 700, 600))
    b = image(fig, [0.51, 0.2, 0.455, 0.52], src, (760, 60, 1400, 600))
    above(fig, a, "MODELL  ·  HAND WIE EIN HAKEN", SLATE)
    above(fig, b, "NEUES GELENK  ·  HAND GEÖFFNET", TEAL)
    below(fig, a, "Der Unterarm krümmt sich nach unten, die Hand hängt zurück.\nVorher sass das Physik-Handgelenk "
          "10 cm zu hoch in dieser\nKrümmung – die Hand konnte sich nie öffnen.", 16)
    below(fig, b, "Jetzt sitzt das Gelenk am Ende der Krümmung, in Physik\nund Blender-Skelett: die Hand öffnet bis 250°,"
          "\ndie Handfläche erreicht den Boden.", 16)
    save(fig, "04_hand_skelett.png")


# ---------------------------------------------------------------------------------------------------- 5 arms
def arms():
    fig = page(5, "T-Rex-Arme statt eingeklappter Arme",
               "Die Zusatzarme des DC: erst an den Körper gefaltet, jetzt vorgestreckt wie bei einem T-Rex")
    src = os.path.join(FIG, "dc_arms_folded_vs_trex.png")
    a = image(fig, [0.035, 0.2, 0.46, 0.52], src, (0, 30, 640, 480))
    b = image(fig, [0.515, 0.2, 0.46, 0.52], src, (0, 510, 640, 960))
    above(fig, a, "VORHER  ·  Version 11", RED)
    above(fig, b, "NACHHER  ·  Version 12", TEAL)
    below(fig, a, "Arme eingeklappt am Körper: sie drückten gegen\nihre Anschläge und störten das Gleichgewicht.", 16)
    below(fig, b, "Oberarm nach vorn, Hände vor der Brust, über dem Schwung\nder Vorderbeine – bei jedem Tempo; "
          "gesprintet wird auf vier Beinen.", 16)
    save(fig, "05_trex_arme.png")


# ---------------------------------------------------------------------------------------------------- 6 learning curve
def learning():
    import re
    per = {}
    final = {}
    with open("docs/evaluations/all_checkpoints_walk.csv") as f:
        for r in csv.DictReader(f):
            if r["error"]:
                continue
            m = re.search(r"_legs_(v\d+|pilot)", r["run"])
            v = m.group(1) if m else "?"
            per.setdefault((r["species"], v), []).append(float(r["quality"]))
            if r["run"] in ("myr_legs_v10", "dc_legs_v12z") and int(r["steps"]) >= final.get(r["species"], (0, 0))[0]:
                final[r["species"]] = (int(r["steps"]), float(r["quality"]))
    key = lambda v: -1 if v == "pilot" else int(v[1:])
    versions = sorted({v for _, v in per}, key=key)
    x = {v: i for i, v in enumerate(versions)}
    fig = page(6, "Lernkurve aller 363 Lauf-Gehirne",
               "Jedes gespeicherte Gehirn im selben Test: Gehen mit 0,6 m/s – Tempo, ruhiger Rumpf, gleichmässiger Takt, keine Stürze")
    ax = fig.add_axes([0.075, 0.14, 0.9, 0.62])
    rng = np.random.default_rng(0)
    style = {"myrranox": (TEAL, "Myrranox", -0.13, "v10"), "dc": (SLATE, "DC", 0.13, "v12")}
    for sp, (col, name, dx, fv) in style.items():
        vs = [v for v in versions if (sp, v) in per]
        for v in vs:
            q = per[(sp, v)]
            ax.scatter(x[v] + dx + rng.uniform(-0.06, 0.06, len(q)), q, s=14, color=col, alpha=0.25, lw=0)
        ax.plot([x[v] + dx for v in vs], [max(per[(sp, v)]) for v in vs], color=col, lw=3.2, marker="o", ms=8,
                label=f"{name}: bestes Gehirn je Version")
        q = final[sp][1]
        ax.scatter([x[fv] + dx], [q], marker="*", s=700, color=AMBER, edgecolor="white", lw=1.5, zorder=6)
        off = (-16, 16) if sp == "dc" else (22, -40)
        ax.annotate(f"{name} freigegeben: {q:.1f} %", (x[fv] + dx, q), xytext=off, textcoords="offset points",
                    fontsize=15, fontweight="bold", color=col, ha="right" if sp == "dc" else "left",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
    notes = [("dc", "v8", "Handstand", (0, 30)), ("dc", "v9", "neue Belohnung", (40, -80)),
             ("myrranox", "v9", "Schubkarre", (-70, 34))]
    for sp, v, txt, off in notes:
        if (sp, v) in per:
            y = max(per[(sp, v)])
            ax.annotate(txt, (x[v] + style[sp][2], y), xytext=off, textcoords="offset points", ha="center",
                        fontsize=13, color=GREY, arrowprops=dict(arrowstyle="-", color="#9AA5A2"),
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    ax.set_xticks(range(len(versions)))
    ax.set_xticklabels(["Pilot" if v == "pilot" else v for v in versions], fontsize=14)
    ax.set_xlabel("Gehirn-Version", fontsize=15)
    ax.set_ylabel("Lauf-Qualität [%]", fontsize=15)
    ax.set_ylim(-3, 100)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=13, frameon=False)
    save(fig, "06_lernkurve.png")


# ---------------------------------------------------------------------------------------------------- 7 game
def game():
    fig = page(7, "Heute: beide Arten leben im Spiel",
               "Live in Panda3D: 5 Myrranox und 2 DC, jedes Tier mit eigenem Jagd- und Lauf-Gehirn – frei begehbar")
    src = os.path.join(OUT, "src")
    a = image(fig, [0.035, 0.2, 0.46, 0.52], os.path.join(src, "game_dc.png"), (200, 330, 1460, 1040))
    b = image(fig, [0.515, 0.2, 0.46, 0.52], os.path.join(src, "game_overview.png"), (0, 250, 1260, 960))
    above(fig, a, "DC IM GRASLAND", SLATE)
    above(fig, b, "MYRRANOX-REVIER", TEAL)
    below(fig, a, "Die Knochen des Modells folgen 50-mal pro Sekunde\ndem Physik-Körper, den das Lauf-Gehirn bewegt.", 16)
    below(fig, b, "Hunger, Müdigkeit und Tätigkeit über jedem Tier;\nsteuerbar mit W A S D, Leertaste und Strg "
          "wie in Minecraft.", 16)
    save(fig, "07_spiel.png")


if __name__ == "__main__":
    import sys
    todo = sys.argv[1:] or ["footfall", "body", "wolf", "hand", "arms", "learning", "game"]
    for name in todo:
        globals()[name]()
