"""Cut the assembly steps out of the test videos: one GIF per step, a still of the loose parts, and the whole assembly
as an MP4, into <model>/assembly/.

Run the assembly tests with --video first (they write tests/videos/<model>.mp4 and the timeline in
tests/results/<model>.json).  A video frame is recorded every 33 simulation steps of 1 ms.

usage: python step_clips.py [airplane] [roadster]
"""
import os, sys, json, glob, subprocess, shutil

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FRAME_S = 0.033

# (file name, where the step starts, where it ends); a mark is (phase prefix, caption prefix or None)
STEPS = {
    "airplane": [
        ("step_1", ("1.", None), ("2.", None)),
        ("step_2", ("2.", None), ("3.", None)),
        ("step_3", ("3.", None), ("4.", None)),
    ],
    "roadster": [
        ("step_1", ("1.", None), ("1.", "seat onto")),
        ("step_2", ("1.", "seat onto"), ("1.", "trunk lid onto")),
        ("step_3", ("1.", "trunk lid onto"), ("1.", "bolt_1 into")),
        ("step_4", ("1.", "bolt_1 into"), ("2.", None)),
    ],
}
GIF_MAX_S = 12.0      # longer steps are sped up to fit


def when(timeline, mark):
    ph, cap = mark
    for t, phase, caption in timeline:
        if phase.startswith(ph) and (cap is None or caption.startswith(cap)):
            return t
    raise KeyError(mark)


def vt(t):
    """Video time of the frame recorded at simulation time t."""
    return max(0.0, (round(t / FRAME_S) - 1) / 30.0)


def ff(*a):
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", *a], check=True)


def gif(src, t0, t1, out, width=560, fps=12):
    speed = max(1.0, (t1 - t0) / GIF_MAX_S)
    vf = f"setpts=PTS/{speed:.3f},fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
    ff("-ss", f"{t0:.3f}", "-to", f"{t1:.3f}", "-i", src, "-vf", vf, "-loop", "0", out)
    return speed


def run(model):
    tests = os.path.join(REPO, model, "MuJoCo_asset", "tests")
    src = os.path.join(tests, "videos", model + ".mp4")
    tl = json.load(open(os.path.join(tests, "results", model + ".json")))["timeline"]
    out = os.path.join(REPO, model, "assembly"); os.makedirs(out, exist_ok=True)
    for f in glob.glob(os.path.join(out, "*")):
        os.remove(f)
    info = {}
    t_start = vt(when(tl, STEPS[model][0][1]))
    t_still = vt(when(tl, ("0.", None)) + 0.9)          # loose parts, before anything is lifted
    ff("-ss", f"{t_still:.3f}", "-i", src, "-frames:v", "1", "-vf", "scale=960:-1", "-q:v", "3",
       os.path.join(out, "step_0.jpg"))
    for name, a, b in STEPS[model]:
        t0, t1 = vt(when(tl, a)), vt(when(tl, b))
        speed = gif(src, t0, t1, os.path.join(out, name + ".gif"))
        info[name] = {"video_s": round(t1 - t0, 1), "gif_speed": round(speed, 1)}
    t_end = vt(when(tl, STEPS[model][-1][2]))
    ff("-ss", f"{t_start:.3f}", "-to", f"{t_end:.3f}", "-i", src, "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p",
       "-movflags", "+faststart", "-an", os.path.join(out, "assembly.mp4"))
    info["assembly.mp4_s"] = round(t_end - t_start, 1)
    print(model, json.dumps(info))


if __name__ == "__main__":
    for mdl in (sys.argv[1:] or ["airplane", "roadster"]):
        run(mdl)
