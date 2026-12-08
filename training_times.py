"""Training time of every run from its TensorBoard event times: active time = sum of gaps between logged points that
are shorter than 10 min (longer gaps: the run was stopped or the laptop slept). Grouped by brain kind and version.

    python training_times.py            # docs/evaluations/training_times.csv + printed summary
"""
import csv
import glob
import os
import re

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

GAP = 600.0
OUT = "docs/evaluations/training_times.csv"


def run_info(d):
    ea = EventAccumulator(d, size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    tag = "time/fps" if "time/fps" in tags else (tags[0] if tags else None)
    if tag is None:
        return None
    ev = ea.Scalars(tag)
    if len(ev) < 2:
        return None
    t = [e.wall_time for e in ev]
    active = sum(b - a for a, b in zip(t, t[1:]) if b - a < GAP)
    return t[0], t[-1], active, ev[-1].step - ev[0].step     # new steps of this run (resumed runs start high)


def kind(name):
    if "_legs_" in name:
        sp = "Myrranox" if name.startswith("myr") else "DC"
        v = re.search(r"_legs_(v\d+|pilot)", name)
        return sp, "Lauf-Gehirn", (v.group(1) if v else "?")
    if "_game_" in name:                 # the scrapped hunting-game idea
        return None
    if "_brain_" in name or name.startswith("pilot_"):
        sp = "Myrranox" if "myr" in name else "DC"
        v = re.search(r"brain_(v\d+)", name)
        return sp, "Jagd-Gehirn", (v.group(1) if v else ("pilot" if "pilot" in name else "spiel"))
    return None


def main():
    rows = []
    for d in sorted(glob.glob("runs/*")):
        name = os.path.basename(d).rsplit("_", 1)[0]
        k = kind(name)
        if not k:
            continue
        info = run_info(d)
        if not info:
            continue
        t0, t1, active, steps = info
        rows.append((name,) + k + (round(active / 3600, 2), steps, t0))
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "species", "brain", "version", "active_hours", "steps", "start_unix"])
        w.writerows(rows)
    tot = {}
    for name, sp, brain, v, h, steps, _ in rows:
        key = (sp, brain)
        tot.setdefault(key, [0.0, 0, 0])
        tot[key][0] += h; tot[key][1] += steps; tot[key][2] += 1
    for (sp, brain), (h, s, n) in sorted(tot.items()):
        print(f"{sp:9s} {brain:12s} {n:3d} runs  {h:6.1f} h  {s / 1e6:6.1f} M steps")
    print("total", round(sum(r[4] for r in rows), 1), "h,", round(sum(r[5] for r in rows) / 1e6, 1), "M steps,", len(rows), "runs")
    per_v = {}
    for name, sp, brain, v, h, steps, _ in rows:
        if brain == "Lauf-Gehirn":
            per_v.setdefault((sp, v), [0.0, 0])
            per_v[(sp, v)][0] += h; per_v[(sp, v)][1] += steps
    for (sp, v), (h, s) in sorted(per_v.items(), key=lambda x: (x[0][0], -1 if x[0][1] == "pilot" else int(x[0][1][1:]))):
        print(f"  {sp:9s} {v:6s} {h:5.1f} h {s / 1e6:5.1f} M")


if __name__ == "__main__":
    main()
