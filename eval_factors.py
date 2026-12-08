"""The three factors of the common walking test (eval_all_checkpoints.py) for the best brain of every version, plus the
released brains: speed accuracy, steady trunk, even rhythm (and falls). Same test, same seeds, so the product matches
the quality in docs/evaluations/all_checkpoints_walk.csv.

    python eval_factors.py            # docs/evaluations/best_per_version_factors.csv
"""
import csv
import math
import re
from multiprocessing import Pool

import numpy as np

CMD = 0.6
SRC = "docs/evaluations/all_checkpoints_walk.csv"
OUT = "docs/evaluations/best_per_version_factors.csv"


def factors(task):
    label, run, steps, species = task
    import torch
    torch.set_num_threads(1)
    from play_locomotion import Brain
    from sim.locomotion_env import CONTROL_DT, LocomotionEnv
    b = Brain(f"checkpoints/{run}_{steps}_steps", species)
    env = LocomotionEnv(species, version=b.version, episode_seconds=1e9)
    out = []
    for seed in (0, 1):
        obs, _ = env.reset(seed=seed, options={"command": (CMD, 0.0)})
        sp, z, cont, falls = [], [], [], 0
        for k in range(int(10 / CONTROL_DT)):
            obs, _, term, _, info = env.step(b(obs))
            if term:
                falls += 1
                obs, _ = env.reset(seed=seed + k, options={"command": (CMD, 0.0)})
            if k * CONTROL_DT >= 2:
                sp.append(info["speed"]); z.append(float(env.data.qpos[env.q0 + 2]))
                cont.append(info["foot_contact"][env.is_leg].copy())
        v = float(np.mean(sp)); z = np.array(z)
        bob = float(np.mean([np.ptp(z[i:i + 50]) for i in range(0, len(z) - 50, 50)]))
        c = np.array(cont); cvs = []
        for j in range(c.shape[1]):
            t = np.flatnonzero(c[1:, j] & ~c[:-1, j])
            if len(t) > 2:
                cvs.append(np.std(np.diff(t)) / np.mean(np.diff(t)))
        cv = float(np.mean(cvs)) if cvs else 1.0
        a, bb, r = math.exp(-((v - CMD) / 0.3) ** 2), math.exp(-bob / 0.04), math.exp(-cv / 0.4)
        out.append((v, bob, cv, falls, a, bb, r, 100 * a * bb * r * 0.5 ** falls))
    m = np.mean(np.array(out), axis=0)
    return (species, label, run, steps) + tuple(float(x) for x in m)


def main():
    rows = [r for r in csv.DictReader(open(SRC)) if not r["error"]]
    best = {}
    for r in rows:
        v = re.search(r"_legs_(v\d+|pilot)", r["run"]).group(1)
        key = (r["species"], v)
        if key not in best or float(r["quality"]) > float(best[key]["quality"]):
            best[key] = r
    tasks = [(v, r["run"], r["steps"], sp) for (sp, v), r in best.items()]
    for run, sp in (("myr_legs_v10", "myrranox"), ("dc_legs_v12z", "dc")):      # the released brains
        last = max((r for r in rows if r["run"] == run), key=lambda r: int(r["steps"]))
        tasks.append(("freigegeben", run, last["steps"], sp))
    with Pool(7) as pool:
        res = pool.map(factors, tasks)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["species", "label", "run", "steps", "speed", "bob_m", "timing_cv", "falls",
                    "f_speed", "f_trunk", "f_rhythm", "quality"])
        w.writerows(res)
    for r in sorted(res, key=lambda r: (r[0], r[1])):
        print(f"{r[0]:9s} {r[1]:12s} {r[2]:22s} Q={r[11]:5.1f}  speed {r[8]:.2f} trunk {r[9]:.2f} rhythm {r[10]:.2f} falls {r[7]:.1f}")


if __name__ == "__main__":
    main()
