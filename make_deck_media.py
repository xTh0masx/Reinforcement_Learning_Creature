"""Video clips for the animated presentation: the released walking brains in MuJoCo, filmed from the side.

    python make_deck_media.py            # docs/videos/deck/<name>.mp4 + <name>_still.jpg

dc_walk   DC v12z: walks at 0.6 m/s, then sprints at 3.5 m/s (12 s)
myr_walk  Myrranox v10: walks at 0.6 m/s, then 1.2 m/s with a curve (12 s)
"""
import math
import os

import imageio.v2 as imageio
import mujoco
import numpy as np

OUT = "docs/videos/deck"
W, H, FPS = 1280, 720, 25


def clip(name, model, species, plan, dist, height):
    """plan: [(seconds, speed, turn), ...]"""
    from play_locomotion import Brain
    from sim.locomotion_env import CONTROL_DT, LocomotionEnv
    b = Brain(model, species)
    env = LocomotionEnv(species, version=b.version, episode_seconds=1e9)
    m, d = env.model, env.data
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, W), max(m.vis.global_.offheight, H)
    m.vis.quality.shadowsize = 4096
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = dist, -24
    obs, _ = env.reset(seed=0, options={"command": plan[0][1:]})
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.mp4")
    writer = imageio.get_writer(path, fps=FPS, codec="libx264", quality=8, pixelformat="yuv420p",
                                macro_block_size=8)
    look, az = None, None
    every = int(round(1 / (FPS * CONTROL_DT)))            # 50 Hz control -> 25 fps
    k = 0
    still = None
    for secs, v, w in plan:
        env.set_command(v, w)
        for _ in range(int(secs / CONTROL_DT)):
            obs, _, term, _, _ = env.step(b(obs))
            if term:
                print(f"  {name}: fall at step {k}")
            k += 1
            if k % every:
                continue
            p = d.qpos[env.q0:env.q0 + 3].copy()
            q = d.qpos[env.q0 + 3:env.q0 + 7]
            yaw = math.degrees(math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
            target = np.array([p[0], p[1], height])
            look = target if look is None else look + 0.35 * (target - look)
            want = yaw + 90
            az = want if az is None else az + 0.08 * ((want - az + 180) % 360 - 180)
            cam.lookat[:] = look
            cam.azimuth = az
            r.update_scene(d, cam)
            img = r.render()
            writer.append_data(img)
            if still is None and k * CONTROL_DT > 2.0:
                still = img.copy()
    writer.close()
    r.close()
    imageio.imwrite(os.path.join(OUT, f"{name}_still.jpg"), still, quality=90)
    print("wrote", path, f"{os.path.getsize(path) / 1e6:.1f} MB")


if __name__ == "__main__":
    clip("dc_walk", "models/dc_legs_v12z", "dc", [(6.0, 0.6, 0.0), (6.0, 3.5, 0.0)], 3.6, 0.45)
    clip("myr_walk", "models/myr_legs_v10", "myrranox", [(6.0, 0.6, 0.0), (6.0, 1.2, 0.5)], 2.4, 0.25)
