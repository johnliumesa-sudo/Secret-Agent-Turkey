"""Build shots of a film script, save each as a .blend, and render low-cost preview frames.

Run with a Python that has bpy (pip install "bpy==4.5.*") or with Blender itself:
    python preview_render.py FILM.py OUT_DIR [--shots 1,2,rain | all] [--blends DIR]
                             [--step 4] [--size 640x360] [--samples 8] [--no-render]
    blender --background --python preview_render.py -- FILM.py OUT_DIR ...

FILM.py must expose SHOTS, build_shot(which) -> (index, name) and save_shot(folder, index, name).
Frames go to OUT_DIR/NN/00000.png ... (one folder per shot, every --step'th frame).
A shot that fails is reported and skipped, so one bad shot does not lose a long run.
Prints "DONE name frames seconds" or "FAIL name" per shot; grep the log for FAIL.
"""
import argparse, os, runpy, sys, time, traceback

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
ap = argparse.ArgumentParser()
ap.add_argument("film"); ap.add_argument("out")
ap.add_argument("--shots", default="all"); ap.add_argument("--blends")
ap.add_argument("--step", type=int, default=4); ap.add_argument("--size", default="640x360")
ap.add_argument("--samples", type=int, default=8); ap.add_argument("--no-render", action="store_true")
ap.add_argument("--engine", default="CYCLES", help="CYCLES (default, CPU) or EEVEE (needs a GPU)")
a = ap.parse_args(argv)

import bpy
film = runpy.run_path(os.path.abspath(a.film), run_name="film")
names = [s[0] for s in film["SHOTS"]] if a.shots == "all" else a.shots.split(",")
w, h = (int(v) for v in a.size.split("x"))


def pick_engine(scene):
    """Cycles on CPU works everywhere. EEVEE is far faster but aborts the whole process on a machine
    with no GPU/display (missing libEGL), so it is only used when asked for."""
    if a.engine == "EEVEE":
        for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            try:
                scene.render.engine = engine
                return engine
            except TypeError:
                pass
    scene.render.engine = "CYCLES"
    scene.cycles.device, scene.cycles.samples = "CPU", a.samples
    scene.cycles.use_denoising, scene.cycles.max_bounces = True, 3
    scene.render.use_freestyle = False          # ink outlines roughly double CPU render time
    return "CYCLES"


os.makedirs(a.out, exist_ok=True)
for name in names:
    began = time.time()
    try:
        index, shot_name = film["build_shot"](name)
        if a.blends:
            film["save_shot"](a.blends, index, shot_name)
    except BaseException:
        print("FAIL", name, flush=True); traceback.print_exc(); continue
    if a.no_render:
        print("BUILT", shot_name, round(time.time() - began), "s", flush=True); continue
    scene = bpy.context.scene
    engine = pick_engine(scene)
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    folder = os.path.join(a.out, f"{index + 1:02d}")
    os.makedirs(folder, exist_ok=True)
    count = 0
    for frame in range(1, scene.frame_end + 1, a.step):
        path = os.path.join(folder, f"{count:05d}.png")
        if os.path.exists(path) and os.path.getsize(path) > 0:    # resume after a restart
            count += 1; continue
        scene.frame_set(frame)
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        count += 1
    print("DONE", shot_name, count, "frames", round(time.time() - began), "s", engine, flush=True)
