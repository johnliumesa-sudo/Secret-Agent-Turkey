"""Join a film's shot .blend files into ONE .blend that renders the whole film with sound.
python make_full_blend.py SHOTS_DIR SOUNDTRACK.wav OUT.blend
Open OUT.blend, scene FILM, Render > Render Animation -> film.mp4 next to the .blend."""
import bpy, os, sys
shots_dir, wav, out = [os.path.abspath(p) for p in sys.argv[-3:]]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
blank = bpy.context.scene
files = sorted(f for f in os.listdir(shots_dir) if f.endswith(".blend"))
scenes = []
for f in files:
    with bpy.data.libraries.load(os.path.join(shots_dir, f), link=False) as (src, dst):
        dst.scenes = list(src.scenes)
    scenes += [s for s in dst.scenes if s]
for s in scenes:
    if s.sequence_editor: s.sequence_editor_clear()
for snd in list(bpy.data.sounds): bpy.data.sounds.remove(snd)
film = bpy.data.scenes.new("FILM")
bpy.context.window.scene = film
r = film.render; r.resolution_x, r.resolution_y, r.fps = 1920, 1080, 24
r.image_settings.file_format = "FFMPEG"; r.ffmpeg.format = "MPEG4"; r.ffmpeg.codec = "H264"
r.ffmpeg.constant_rate_factor = "HIGH"; r.ffmpeg.audio_codec = "AAC"; r.ffmpeg.audio_bitrate = 192
r.filepath = "//" + os.path.splitext(os.path.basename(out))[0] + ".mp4"
ed = film.sequence_editor_create(); start = 1
for s in scenes:
    s.render.engine = "BLENDER_EEVEE_NEXT"; s.render.resolution_x, s.render.resolution_y = 1920, 1080
    st = ed.strips.new_scene(s.name, s, 2, start); st.scene_input = "CAMERA"
    start += s.frame_end - s.frame_start + 1
film.frame_start, film.frame_end = 1, start - 1
snd = ed.strips.new_sound("soundtrack", wav, 1, 1)
bpy.data.scenes.remove(blank)
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
print("FULLBLEND", out, len(scenes), "shots", round((start - 1) / 24), "s")
