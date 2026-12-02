"""Lay out a few frames from every shot on one image, to review a whole film at a glance.

    python contact_sheet.py FRAMES_DIR OUT.png [--shots 15-28] [--per-shot 3] [--width 320]

One row per shot, labelled with its number. Needs Pillow. Look at the sheet before delivering:
it catches blocked cameras, over-lit sets, characters off screen and empty frames.
"""
import argparse, os
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("frames"); ap.add_argument("out"); ap.add_argument("--shots")
ap.add_argument("--per-shot", type=int, default=3); ap.add_argument("--width", type=int, default=320)
a = ap.parse_args()
shots = sorted(d for d in os.listdir(a.frames) if d.isdigit())
if a.shots:
    lo, hi = (a.shots.split("-") + [a.shots])[:2]
    shots = [s for s in shots if int(lo) <= int(s) <= int(hi)]
rows = []
for shot in shots:
    files = sorted(f for f in os.listdir(os.path.join(a.frames, shot)) if f.endswith(".png"))
    if not files:
        continue
    n = a.per_shot
    picks = [files[min(len(files) - 1, int((i + 0.5) * len(files) / n))] for i in range(n)]
    rows.append((shot, [Image.open(os.path.join(a.frames, shot, f)).convert("RGB") for f in picks]))
w = a.width
h = round(w * rows[0][1][0].height / rows[0][1][0].width)
sheet = Image.new("RGB", (w * a.per_shot, h * len(rows)), "black")
draw = ImageDraw.Draw(sheet)
for r, (shot, images) in enumerate(rows):
    for c, image in enumerate(images):
        sheet.paste(image.resize((w, h)), (c * w, r * h))
    draw.rectangle((0, r * h, 26, r * h + 14), fill="black")
    draw.text((3, r * h + 1), shot, fill="yellow")
sheet.save(a.out)
print(a.out, f"{len(rows)} shots x {a.per_shot} frames")
