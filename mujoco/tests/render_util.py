"""Small helpers for rendering MuJoCo videos: ffmpeg writer, text overlay, smoothed free camera."""
import os, shutil, subprocess
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont

FFMPEG = shutil.which("ffmpeg") or "/usr/local/bin/ffmpeg"
FONTS = ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
         "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def _font(size):
    for f in FONTS:
        if os.path.exists(f):
            try:
                return ImageFont.truetype(f, size)
            except OSError:
                pass
    return ImageFont.load_default()


class VideoWriter:
    def __init__(self, path, fps=30, crf=23):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path, self.fps, self.crf, self.p = path, fps, crf, None

    def add(self, img):
        if self.p is None:
            h, w = img.shape[:2]
            self.p = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                       "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-", "-c:v", "libx264",
                                       "-preset", "medium", "-crf", str(self.crf), "-pix_fmt", "yuv420p",
                                       "-movflags", "+faststart", self.path], stdin=subprocess.PIPE)
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())

    def close(self):
        if self.p:
            self.p.stdin.close()
            self.p.wait()


class Overlay:
    def __init__(self):
        self.f1, self.f2, self.f3 = _font(30), _font(22), _font(18)

    def draw(self, img, title, lines, t):
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im, "RGBA")
        n = len([l for l in lines if l])
        dr.rectangle([0, 0, im.width, 52 + 30 * n], fill=(10, 14, 20, 150))
        dr.text((20, 10), title, font=self.f1, fill=(255, 255, 255, 255))
        y = 52
        for l in lines:
            if l:
                dr.text((22, y), l, font=self.f2, fill=(225, 235, 245, 255)); y += 30
        dr.text((im.width - 150, im.height - 34), f"t = {t:6.2f} s", font=self.f3, fill=(255, 255, 255, 230))
        return np.asarray(im)


class CamRig:
    """Free camera that eases toward a target (lookat, distance, azimuth, elevation)."""
    def __init__(self, lookat, distance, azimuth, elevation, rate=0.06):
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cur = np.r_[np.asarray(lookat, float), distance, azimuth, elevation]
        self.goal = self.cur.copy()
        self.rate = rate
        self._apply()

    def target(self, lookat=None, distance=None, azimuth=None, elevation=None, snap=False):
        g = self.goal
        if lookat is not None: g[:3] = lookat
        if distance is not None: g[3] = distance
        if azimuth is not None: g[4] = azimuth
        if elevation is not None: g[5] = elevation
        if snap:
            self.cur = g.copy(); self._apply()

    def update(self):
        self.cur += (self.goal - self.cur) * self.rate
        self._apply()

    def _apply(self):
        self.cam.lookat[:] = self.cur[:3]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = self.cur[3], self.cur[4], self.cur[5]
