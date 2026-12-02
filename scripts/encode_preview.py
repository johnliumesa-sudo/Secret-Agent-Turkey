"""Turn preview frames (from preview_render.py) plus the soundtrack into mp4 files.

    python encode_preview.py FRAMES_DIR SOUNDTRACK.wav OUT.mp4 [--shots 5-6] [--step 4] [--fps 24] [--size 1280x720]

FRAMES_DIR holds one folder per shot (01, 02, ...). --shots picks an inclusive range for a
per-scene clip; the soundtrack is cut to match, by counting the frames of the shots before it.
Each call writes its own list file next to the output, so clips can never pick up each other's frames.
"""
import argparse, os, subprocess

ap = argparse.ArgumentParser()
ap.add_argument("frames"); ap.add_argument("audio"); ap.add_argument("out")
ap.add_argument("--shots"); ap.add_argument("--step", type=int, default=4)
ap.add_argument("--fps", type=int, default=24); ap.add_argument("--size", default="1280x720")
a = ap.parse_args()

shots = sorted(d for d in os.listdir(a.frames) if d.isdigit())
first, last = (a.shots.split("-") + [a.shots])[:2] if a.shots else (shots[0], shots[-1])
hold = a.step / a.fps
start = duration = 0.0
lines = []
for shot in shots:
    files = sorted(f for f in os.listdir(os.path.join(a.frames, shot)) if f.endswith(".png"))
    if int(shot) < int(first):
        start += len(files) * hold
    elif int(shot) <= int(last):
        duration += len(files) * hold
        for f in files:
            lines += [f"file '{os.path.abspath(os.path.join(a.frames, shot, f))}'", f"duration {hold:.7f}"]
assert lines, "no frames found for those shots"
listing = os.path.abspath(a.out) + ".list.txt"
open(listing, "w").write("\n".join(lines) + "\n")
cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing]
if os.path.isfile(a.audio):
    cmd += ["-ss", f"{start}", "-t", f"{duration}", "-i", a.audio, "-c:a", "aac", "-b:a", "128k"]
cmd += ["-vf", f"scale={a.size.replace('x', ':')}:flags=lanczos,fps={a.fps}", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-crf", "24", "-t", f"{duration}", a.out]
subprocess.run(cmd, check=True)
os.remove(listing)
print(f"{a.out}: shots {first}-{last}, starts at {start:.1f} s of the film, {duration:.1f} s")
