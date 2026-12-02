"""Bloopers: the funniest poses of old walking brains, found automatically and rendered offscreen in MuJoCo.

Every scenario runs a few saved checkpoints of one brain version, scores every control step (e.g. "how far does the
nose point down" for the DC's handstand) and renders the best moment from the side. Then one gallery figure in the
style of make_summary_figures.py.

    python funny_moments.py                  # docs/figures/bloopers/*.png + docs/figures/bloopers/galerie.png
"""
import glob
import math
import os
import re

import mujoco
import numpy as np

OUT = "docs/figures/bloopers"


def checkpoints(run, n=5):
    """n checkpoints of a run, spread over its training (plus the run's final model if it exists)."""
    found = sorted((int(m.group(1)), f[:-4]) for f in glob.glob(f"checkpoints/{run}_*_steps.zip")
                   if (m := re.search(r"_(\d+)_steps\.zip$", f)))
    if not found:
        return [f"models/{run}"] if os.path.exists(f"models/{run}.zip") else []
    idx = np.unique(np.linspace(0, len(found) - 1, n).round().astype(int))
    return [found[i][1] for i in idx]


def axes(env):
    """Torso forward axis (x) and up axis (z) in world frame, torso height."""
    q = env.data.qpos[env.q0 + 3:env.q0 + 7]
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    m = m.reshape(3, 3)
    return m[:, 0], m[:, 2], float(env.data.qpos[env.q0 + 2])


# score(env, info) -> higher = funnier
def handstand(env, info):
    fwd, up, z = axes(env)
    hind_air = not info["foot_contact"][2:4].any()
    return -fwd[2] * 2 + (0.6 if hind_air else 0)            # nose down, hind paws in the air


def wheelbarrow(env, info):
    fwd, up, z = axes(env)
    front_air = not info["foot_contact"][0:2].any()
    return fwd[2] * 2 + (0.8 if front_air else 0)             # nose up, front legs in the air


def bunny(env, info):
    c = info["foot_contact"]
    fwd, up, z = axes(env)
    return (1.0 if not c[2] and not c[3] else 0) + (0.5 if c[0] and c[1] else 0) + z  # both hind paws up together


def plank(env, info):
    fwd, up, z = axes(env)
    return -z + 0.3 * up[2]                                   # lowest belly, still upright


def rearing(env, info):
    fwd, up, z = axes(env)
    return fwd[2] * 2 + z                                     # nose up high


def flop(env, info):
    fwd, up, z = axes(env)
    return -up[2]                                             # on its side / back


SCENARIOS = [
    # name, species, run, command (speed, turn), score, title, caption
    ("handstand", "dc", ["dc_legs_v8"], [(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)], handstand, "Der Handstand",
     "DC v8: Vorderbeine und Arme am Boden, Hinterteil in der Luft – bis ein Kippwinkel von 25° als Sturz zählte."),
    ("schubkarre", "myrranox", ["myr_legs_v9_s1", "myr_legs_v9_s1b", "myr_legs_v9_s1c"], [(0.6, 0.0)], wheelbarrow, "Die Schubkarre",
     "Myrranox v9: Der Hinterleib trug 54 % des Gewichts – also gleich die Vorderbeine hoch und rückwärts kippen."),
    ("trippeln", "myrranox", ["myr_legs_v1"], [(0.6, 0.0)], wheelbarrow, "Drei Beine reichen doch",
     "Myrranox v1: Vorderbeine in der Luft, drei Beine trippeln 9–12-mal pro Sekunde."),
    ("hase", "dc", ["dc_legs_v1"], [(0.8, 0.0), (2.0, 0.0)], bunny, "Der Osterhase",
     "DC v1: beide Hinterbeine springen gleichzeitig – mehr Hase als Raubtier."),
    ("planke", "dc", ["dc_legs_v12u", "dc_legs_v12v"], [(0.0, 0.0), (0.3, 0.0)], plank, "Die Planke",
     "DC v12: nach dem Sprint-Training legt er sich zum Stehen flach hin, Rumpf 16–18 cm zu tief."),
    ("umfaller", "dc", ["checkpoints/dc_legs_v1_250000_steps", "checkpoints/dc_legs_v1_500000_steps", "checkpoints/dc_legs_v2_250000_steps", "checkpoints/dc_legs_v8_250000_steps", "checkpoints/dc_legs_v8_500000_steps"], [(2.5, 0.0), (2.5, 1.0)], flop, "Der Überschlag",
     "DC v1 nach 0,5 Mio. Trainingsschritten bei vollem Tempo: Überschlag, Bauch nach oben – jeder Sturz beendet die Übung."),
]


def run(name, species, run_names, cmds, score, seconds=8.0, n_ckpt=8):
    from play_locomotion import Brain
    from sim.locomotion_env import CONTROL_DT, LocomotionEnv
    best = (-1e9, None, None, None)
    paths = [p for rn in run_names for p in ([rn] if rn.startswith("checkpoints/") else checkpoints(rn, n_ckpt))]
    let_fall = score is flop                                  # the fall itself is the moment: no fresh start
    for path in paths:
        try:
            b = Brain(path, species)
            env = LocomotionEnv(species, version=b.version, episode_seconds=1e9)
        except Exception as e:                                # noqa: BLE001 (old body no longer exists)
            print(f"  {path}: {str(e)[:70]}")
            continue
        for seed, cmd in enumerate(cmds):
            obs, _ = env.reset(seed=seed, options={"command": cmd})
            for k in range(int(seconds / CONTROL_DT)):
                obs, _, term, _, info = env.step(b(obs))
                if k * CONTROL_DT < 1.0:
                    continue
                sc = score(env, info)
                if sc > best[0]:
                    best = (sc, path, env, (env.data.qpos.copy(), env.data.qvel.copy(), seed, k))
                    best_state = (env, env.data.qpos.copy(), env.data.qvel.copy())
                if term and not let_fall:                     # keep the moment of the fall, then a fresh start
                    obs, _ = env.reset(seed=seed + k, options={"command": cmd})
        if best[1] == path:
            keep = best_state
    sc, path, _, _ = best
    env, qpos, qvel = keep
    print(f"{name}: best score {sc:.2f} from {path}")
    return render(env, qpos, qvel, species, os.path.join(OUT, f"{name}.png"))


def render(env, qpos, qvel, species, path, w=1280, h=800):
    m, d = env.model, env.data
    d.qpos[:] = qpos
    d.qvel[:] = qvel
    mujoco.mj_forward(m, d)
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, w)
    m.vis.global_.offheight = max(m.vis.global_.offheight, h)
    m.vis.quality.shadowsize = 4096
    r = mujoco.Renderer(m, h, w)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    p = d.qpos[env.q0:env.q0 + 3]
    fwd, _, _ = axes(env)
    yaw = math.degrees(math.atan2(fwd[1], fwd[0]))
    cam.lookat[:] = [p[0], p[1], max(p[2] * 0.95, 0.15)]
    cam.distance = 3.3 if species == "dc" else 2.1
    cam.azimuth = yaw + 80                                    # from the side, a touch from the front
    cam.elevation = -22
    r.update_scene(d, cam)
    img = r.render()
    r.close()
    os.makedirs(OUT, exist_ok=True)
    from PIL import Image
    Image.fromarray(img).save(path)
    print("  wrote", path)
    return path


def gallery():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import make_summary_figures as S
    fig = S.page(0, "Pannen-Galerie: was die Gehirne zuerst erfanden",
                 "Echte Momente aus alten Trainingsständen – jede Panne führte zu einer neuen Regel oder einem neuen Körper")
    fig.texts[-1].set_text("Endemic Creatures  ·  Pannen-Galerie")
    cols, rows = 3, 2
    for i, (name, species, _, _, _, title, cap) in enumerate(SCENARIOS):
        r, c = divmod(i, cols)
        x0, y0 = 0.045 + c * 0.31, 0.5 - r * 0.37
        pos = S.image(fig, [x0, y0, 0.29, 0.25], os.path.join(OUT, f"{name}.png"), crop=(0, 120, 1280, 800))
        S.badge(fig, pos.x0 + 0.004, pos.y1 + 0.024, title, S.RED if species == "dc" else S.AMBER, 13)
        import textwrap
        fig.text(pos.x0 + 0.002, pos.y0 - 0.01, textwrap.fill(cap, 54), fontsize=11.5, color=S.DK, va="top",
                 linespacing=1.3)
    path = os.path.join(OUT, "galerie.png")
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    import sys
    only = sys.argv[1:]
    for sc in SCENARIOS:
        if (not only or sc[0] in only) and "gallery" not in only:
            run(*sc[:5])
    gallery()
