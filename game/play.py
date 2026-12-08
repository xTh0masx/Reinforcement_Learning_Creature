"""Endemic Creatures - walk (fly) through the habitat while the Myrranox and the DC live in it.

Both creatures are NPCs run by their trained brains, live: the predator brains decide where to go, the walking brains
move every leg in MuJoCo, the 3D models follow the physics bodies bone by bone.

    python -m game.play                    # window
    python -m game.play --shot out.png --at 5,-20,6 --look 0,0,1 --wait 8     # screenshot without a window (tests)

Controls: W A S D move, mouse look, Space up, Ctrl down, Shift fast, F follow a creature, T time x1/x2/x4, P pause,
H help on/off, Esc frees the mouse (click into the window to steer again).
"""
import argparse
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
import mujoco  # noqa: E402,F401  (must be loaded before panda3d: DLL conflict on Windows)
from panda3d.core import loadPrcFileData  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shot", default=None, help="render offscreen and save a screenshot")
    ap.add_argument("--at", default="-6,-14,4")
    ap.add_argument("--look", default="0,0,1")
    ap.add_argument("--wait", type=float, default=6.0, help="seconds of simulation before the screenshot")
    ap.add_argument("--follow", default=None, help="screenshot: follow this creature id")
    ap.add_argument("--size", default="1600x900")
    ap.add_argument("--orbit", default=None, help="screenshot with --follow: camera angle around the creature, deg,pitch,dist")
    ap.add_argument("--video", default=None, help="screenshot mode: record a clip (.mp4) instead of one picture")
    ap.add_argument("--seconds", type=float, default=10.0, help="length of the --video clip")
    ap.add_argument("--clean", action="store_true", help="screenshot: no help text, no click hint, no crosshair")
    ap.add_argument("--nohud", action="store_true", help="screenshot / video: no on-screen display at all")
    ap.add_argument("--grass", action="store_true", help="grass tufts on the green ground (off by default)")
    ap.add_argument("--quality", choices=["medium", "high"], default="medium",
                    help="medium: shadow map 2048, 2x anti-aliasing; high: 4096, 4x")
    ap.add_argument("--bench", type=int, default=0, help="screenshot mode: also time this many frames")
    ap.add_argument("--off", default="", help="tests: comma list of parts to leave out (shadows, grass, plants, sim, msaa)")
    args = ap.parse_args()
    w, h = args.size.split("x")
    loadPrcFileData("", f"""
        window-title Endemic Creatures
        win-size {w} {h}
        framebuffer-multisample {0 if "msaa" in args.off else 1}
        multisamples {0 if "msaa" in args.off else (4 if args.quality == "high" else 2)}
        sync-video true
        audio-library-name null
        gl-version 3 3
        textures-power-2 none
        {"window-type offscreen" if args.shot else ""}
    """)
    import gltf  # noqa: F401  (glTF loader plugin)
    from direct.showbase.ShowBase import ShowBase
    from panda3d.core import AntialiasAttrib, ClockObject, Vec3

    from game.creature_view import CreatureView
    from game.hud import Hud
    from game.player import Player
    from game.simulation import Simulation
    from game.world import World

    base = ShowBase()
    base.disableMouse()
    base.setBackgroundColor(0.6, 0.7, 0.8, 1)
    base.camLens.setFov(75)
    base.camLens.setNearFar(0.1, 1200)
    base.render.setAntialias(AntialiasAttrib.MMultisample)

    print("building the world ...", flush=True)
    sim = Simulation(seed=args.seed)
    sim.start(wait=False)               # separate process: loads the brains while the world is built
    world = World(base, sim.habitat, off=args.off.split(","), shadow_res=4096 if args.quality == "high" else 2048,
                  on=("grass",) if args.grass else ())
    while sim.info is None:
        sim.poll(block=True)
    print("loading the creatures ...", flush=True)
    views, spec_of = {}, {}
    info = sim.info
    for cid in info["ids"]:
        sp = info["species"][cid]
        v = CreatureView(sp, info["specs"][cid], info["body_ids"], f"{cid}_", base.render)
        v.actor.setShaderInput("mode", 2)
        if sp == "dc":
            v.actor.setShaderInput("back_color", Vec3(0.16, 0.19, 0.21))
            v.actor.setShaderInput("belly_color", Vec3(0.55, 0.5, 0.42))
        else:
            v.actor.setShaderInput("back_color", Vec3(0.36, 0.18, 0.08))
            v.actor.setShaderInput("belly_color", Vec3(0.86, 0.68, 0.42))
        views[cid] = v
        spec_of[cid] = sp
    torso = {cid: views[cid].body_id["torso"] for cid in views}

    rat = world.model("street_rat")
    rats = []

    player = Player(base, world.terrain, pos=tuple(float(v) for v in args.at.split(",")))
    look = [float(v) for v in args.look.split(",")]
    base.camera.setPos(player.pos)
    base.camera.lookAt(*look)
    player.yaw, player.pitch = base.camera.getH(), base.camera.getP()
    if args.follow:
        player.follow = args.follow
        player.orbit_dist = 4.0 if "myrranox" in args.follow else 6.0
        if args.orbit:
            player.orbit_yaw, player.orbit_pitch, player.orbit_dist = (float(v) for v in args.orbit.split(","))
    hud = Hud(base, world, sim)
    if args.nohud:
        base.aspect2d.hide()
    if args.clean:
        for n in (hud.help, hud.dot):
            n.hide()
        hud.hint.hide()
    show_help = [True]

    def toggle_follow():
        """F: the nearest creature first, then the next one each press, after the last back to free flight."""
        ids = list(views)
        if player.follow is None:
            st = sim.status["creatures"]
            player.follow = min(ids, key=lambda i: (st[i]["pos"][0] - player.pos.x) ** 2 + (st[i]["pos"][1] - player.pos.y) ** 2)
            first[0] = player.follow
        else:
            nxt = ids[(ids.index(player.follow) + 1) % len(ids)]
            player.follow = None if nxt == first[0] else nxt
        player.orbit_yaw = 0.0
        player.orbit_dist = 4.0 if player.follow and "myrranox" in player.follow else 6.0

    first = [None]

    def cycle_time():
        sim.speed = {1.0: 2.0, 2.0: 4.0}.get(sim.speed, 1.0)

    def toggle_help():
        show_help[0] = not show_help[0]
        hud.help.show() if show_help[0] else hud.help.hide()

    base.accept("f", toggle_follow)
    base.accept("t", cycle_time)
    base.accept("p", lambda: setattr(sim, "paused", not sim.paused))
    base.accept("h", toggle_help)
    base.accept("escape", lambda: player.capture(False))
    base.accept("mouse1", lambda: player.capture(True))
    base.accept("f3", base.setFrameRateMeter, [True])

    clock = ClockObject.getGlobalClock()
    elapsed = [0.0]
    fixed_dt = [None]                    # --video: every frame advances exactly 1/25 s of game time

    def frame(task):
        dt = fixed_dt[0] or min(clock.getDt(), 0.1)
        elapsed[0] += dt
        sim.advance(dt)
        pose = sim.pose_at(sim.clock)
        heads = {}
        if pose is not None:
            xpos, xquat = pose
            for cid, v in views.items():
                v.update(xpos, xquat)
                heads[cid] = xpos[torso[cid]]
        status = sim.status_at(sim.clock)
        # prey: one rat per prey slot
        while len(rats) < len(status["prey"]):
            r = rat.copyTo(base.render)
            r.setScale(4.0)
            rats.append(r)
        for r, (p, hd, alive) in zip(rats, status["prey"]):
            if alive:
                r.show()
                r.setPos(p[0], p[1], 0.02 + 0.03 * abs(math.sin(elapsed[0] * 11 + p[0])))
                r.setH(math.degrees(hd) - 90)
            else:
                r.hide()
        fc = status["creatures"].get(player.follow) if player.follow else None
        if fc is not None and player.follow in heads:
            player.update(dt, heads[player.follow], fc["heading"])
        else:
            player.update(dt)
        world.update(base.camera.getPos(base.render), base.camera.getQuat(base.render).getForward(), elapsed[0])
        hud.update(status, heads, player)
        return task.cont

    base.taskMgr.add(frame, "frame")

    if args.shot:
        import time
        t0 = time.time()
        while sim.clock < args.wait and time.time() - t0 < args.wait * 4 + 30:
            base.taskMgr.step()
        for _ in range(3):
            base.taskMgr.step()
        from panda3d.core import Filename
        base.win.saveScreenshot(Filename.fromOsSpecific(os.path.abspath(args.shot)))
        if args.video:
            import imageio.v2 as imageio
            import numpy as np
            fps = 25
            fixed_dt[0] = 1.0 / fps
            writer = imageio.get_writer(args.video, fps=fps, codec="libx264", quality=8, pixelformat="yuv420p",
                                        macro_block_size=8)
            for i in range(int(args.seconds * fps)):
                while sim.t < sim.clock + fixed_dt[0] + 0.05:     # let the simulation stay ahead of the picture
                    sim.poll()
                    time.sleep(0.002)
                base.taskMgr.step()
                tex = base.win.getScreenshot()
                img = np.frombuffer(tex.getRamImageAs("RGB").getData(), np.uint8)
                writer.append_data(img.reshape(tex.getYSize(), tex.getXSize(), 3)[::-1])
            writer.close()
            print("video", args.video)
        if args.bench:
            if "sim" in args.off:
                sim.paused = True
            t1 = time.time()
            for _ in range(args.bench):
                base.taskMgr.step()
            print(f"bench: {args.bench / (time.time() - t1):.1f} fps")
        print("saved", args.shot, "sim clock", round(sim.clock, 1), "fps", round(clock.getAverageFrameRate(), 1))
        sim.stop()
        return
    base.run()


if __name__ == "__main__":
    main()
