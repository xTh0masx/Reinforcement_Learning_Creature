"""Short video clips of the bloopers (funny_moments.py): the same search for the funniest moment, then the run is
replayed exactly (same brain, seed and command - the brains act deterministically) and filmed from 3 s before to 1 s
after the moment, the camera following the body.

    python blooper_clips.py              # docs/videos/bloopers/<name>.mp4 + <name>_still.jpg
"""
import math
import os

import imageio.v2 as imageio
import mujoco
import numpy as np

from funny_moments import SCENARIOS, axes, checkpoints, flop

OUT = "docs/videos/bloopers"
W, H, FPS = 960, 600, 25
BEFORE, AFTER = 3.0, 1.0


def episodes(path, species, cmds, seconds, let_fall):
    """Yield (env, seed, cmd, k, info, term) for every control step - the exact loop of funny_moments.run."""
    from play_locomotion import Brain
    from sim.locomotion_env import CONTROL_DT, LocomotionEnv
    b = Brain(path, species)
    env = LocomotionEnv(species, version=b.version, episode_seconds=1e9)
    for seed, cmd in enumerate(cmds):
        obs, _ = env.reset(seed=seed, options={"command": cmd})
        for k in range(int(seconds / CONTROL_DT)):
            obs, _, term, _, info = env.step(b(obs))
            yield env, seed, cmd, k, info, term
            if term and not let_fall:
                obs, _ = env.reset(seed=seed + k, options={"command": cmd})


def find(species, runs, cmds, score, seconds=8.0, n_ckpt=8):
    from sim.locomotion_env import CONTROL_DT
    let_fall = score is flop
    paths = [p for rn in runs for p in ([rn] if rn.startswith("checkpoints/") else checkpoints(rn, n_ckpt))]
    best = (-1e9, None)
    for path in paths:
        try:
            for env, seed, cmd, k, info, term in episodes(path, species, cmds, seconds, let_fall):
                if k * CONTROL_DT >= 1.0:
                    sc = score(env, info)
                    if sc > best[0]:
                        best = (sc, (path, seed, k))
        except Exception as e:                                   # noqa: BLE001 (old body no longer exists)
            print("  skip", path, str(e)[:60])
    return best


def film(name, species, cmds, score, path, seed, k_best, seconds=8.0):
    from sim.locomotion_env import CONTROL_DT
    let_fall = score is flop
    k0, k1 = max(0, k_best - int(BEFORE / CONTROL_DT)), k_best + int(AFTER / CONTROL_DT)
    every = int(round(1 / (FPS * CONTROL_DT)))
    os.makedirs(OUT, exist_ok=True)
    writer = imageio.get_writer(os.path.join(OUT, f"{name}.mp4"), fps=FPS, codec="libx264", quality=7,
                                pixelformat="yuv420p", macro_block_size=8)
    r = cam = look = az = None
    still = None
    for env, s, cmd, k, info, term in episodes(path, species, cmds, seconds, let_fall):
        if s != seed or k < k0:
            continue
        if k > k1:
            break
        if r is None:
            m = env.model
            m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, W), max(m.vis.global_.offheight, H)
            m.vis.quality.shadowsize = 4096
            r = mujoco.Renderer(m, H, W)
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.distance, cam.elevation = (3.3 if species == "dc" else 2.1), -22
        if (k - k0) % every:
            continue
        p = env.data.qpos[env.q0:env.q0 + 3].copy()
        fwd, _, _ = axes(env)
        yaw = math.degrees(math.atan2(fwd[1], fwd[0])) + 80
        target = np.array([p[0], p[1], max(p[2] * 0.95, 0.15)])
        look = target if look is None else look + 0.25 * (target - look)
        az = yaw if az is None else az + 0.06 * ((yaw - az + 180) % 360 - 180)
        cam.lookat[:] = look
        cam.azimuth = az
        r.update_scene(env.data, cam)
        img = r.render()
        writer.append_data(img)
        if k >= k_best and still is None:
            still = img.copy()
    writer.close()
    r.close()
    imageio.imwrite(os.path.join(OUT, f"{name}_still.jpg"), still, quality=90)
    print(f"  wrote {OUT}/{name}.mp4  ({os.path.getsize(os.path.join(OUT, name + '.mp4')) / 1e6:.1f} MB)")


if __name__ == "__main__":
    import sys
    only = sys.argv[1:]
    for name, species, runs, cmds, score, *_ in SCENARIOS:
        if only and name not in only:
            continue
        sc, (path, seed, k) = find(species, runs, cmds, score)
        print(f"{name}: score {sc:.2f} at {path}, run {seed}, step {k}")
        film(name, species, cmds, score, path, seed, k)
