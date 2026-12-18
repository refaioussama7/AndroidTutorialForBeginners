"""Frame engine for Edge of the Map video 03 (Wrangel Island).

Every visual is a Shot with a .frame(t, dur) -> PIL.Image (1920x1080, RGB).
The timeline renders frames, crossfades between shots, adds a film look
(grade, grain, vignette, optional snow, captions) and pipes raw frames to ffmpeg.
"""
import math, os, random, subprocess, json
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps, ImageEnhance

W, H, FPS = (1080, 1920, 30) if os.environ.get("VERT") else (1920, 1080, 30)
ROOT = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(ROOT, "assets")
FONT = os.path.join(A, "fonts")


def font(name, size):
    return ImageFont.truetype(os.path.join(FONT, name), size)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- look
_rng = np.random.default_rng(7)
_GRAIN = [(_rng.normal(0, 1, (H // 2, W // 2)) * 7).astype(np.int16) for _ in range(6)]
_GRAIN = [np.repeat(np.repeat(g, 2, 0), 2, 1)[:, :, None] for g in _GRAIN]
_yy, _xx = np.mgrid[0:H, 0:W]
_r = np.sqrt(((_xx - W / 2) / (W / 2)) ** 2 + ((_yy - H / 2) / (H / 2)) ** 2)
VIGNETTE = (1 - 0.42 * np.clip(_r - 0.35, 0, 1) ** 1.6)[:, :, None].astype(np.float32)


def film_look(img, idx, grain=1.0):
    a = np.asarray(img, dtype=np.float32) * VIGNETTE
    a = a.astype(np.int16)
    if grain:
        a += (_GRAIN[idx % len(_GRAIN)] * grain).astype(np.int16)
    return np.clip(a, 0, 255).astype(np.uint8)


def grade(im, mode):
    im = im.convert("RGB")
    if mode == "sepia":
        g = ImageOps.grayscale(im)
        g = ImageOps.autocontrast(g, cutoff=1)
        im = ImageOps.colorize(g, (22, 18, 14), (238, 226, 200), mid=(132, 118, 98))
    elif mode == "bw":
        g = ImageOps.autocontrast(ImageOps.grayscale(im), cutoff=1)
        im = ImageOps.colorize(g, (12, 14, 18), (236, 238, 240), mid=(118, 122, 128))
    elif mode == "cold":
        im = ImageEnhance.Color(im).enhance(0.8)
        r, g, b = im.split()
        r = r.point(lambda v: v * 0.93)
        b = b.point(lambda v: min(255, v * 1.06 + 4))
        im = Image.merge("RGB", (r, g, b))
    return im


# ---------------------------------------------------------------- shots
class Shot:
    snow = 0  # 0 none, 1 light, 2 heavy
    grain = 1.0

    def frame(self, t, dur):
        raise NotImplementedError


class Photo(Shot):
    """Ken Burns on a still. move: in, out, left, right, up, down."""
    cache = {}

    def __init__(self, path, move="in", mode="sepia", focus=(0.5, 0.45), zoom=1.18, snow=0, fit=None):
        self.path, self.move, self.mode, self.focus, self.zoom, self.snow = path, move, mode, focus, zoom, snow
        self.fit = fit  # None: auto, "cover", "contain"

    def canvas(self):
        key = (self.path, self.mode, self.fit)
        if key in Photo.cache:
            return Photo.cache[key]
        im = Image.open(self.path)
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (240, 236, 228, 255))
            im = Image.alpha_composite(bg, im)
        im = grade(im, self.mode)
        CW, CH = int(W * 1.3), int(H * 1.3)
        ar = im.width / im.height
        fit = self.fit or ("cover" if (ar >= 1.45 or H > W) else "contain")
        if fit == "cover":
            s = max(CW / im.width, CH / im.height)
            im2 = im.resize((max(CW, int(im.width * s)), max(CH, int(im.height * s))), Image.LANCZOS)
            x = int((im2.width - CW) * self.focus[0]); y = int((im2.height - CH) * self.focus[1])
            c = im2.crop((x, y, x + CW, y + CH))
        else:
            s = max(CW / im.width, CH / im.height)
            bg = im.resize((int(im.width * s) + 2, int(im.height * s) + 2), Image.BILINEAR)
            bg = bg.crop(((bg.width - CW) // 2, (bg.height - CH) // 2, (bg.width - CW) // 2 + CW, (bg.height - CH) // 2 + CH))
            bg = bg.filter(ImageFilter.GaussianBlur(40))
            bg = ImageEnhance.Brightness(bg).enhance(0.45)
            s2 = min(CW * 0.86 / im.width, CH * 0.86 / im.height)
            fg = im.resize((int(im.width * s2), int(im.height * s2)), Image.LANCZOS)
            sh = Image.new("L", (fg.width + 80, fg.height + 80), 0)
            ImageDraw.Draw(sh).rectangle((40, 40, 40 + fg.width, 40 + fg.height), fill=170)
            sh = sh.filter(ImageFilter.GaussianBlur(22))
            ox, oy = (CW - fg.width) // 2, (CH - fg.height) // 2
            bg.paste((0, 0, 0), (ox - 40 + 10, oy - 40 + 14), sh)
            bg.paste(fg, (ox, oy))
            c = bg
        Photo.cache[key] = c
        return c

    def frame(self, t, dur):
        c = self.canvas()
        p = ease(t / max(dur, 0.01)) * 0.85 + (t / max(dur, 0.01)) * 0.15
        CW, CH = c.size
        base = min(CW / W, CH / H)  # 1.3
        z0, z1 = 1.0, self.zoom
        if self.move == "out":
            z0, z1 = z1, z0
        dx = dy = 0.0
        if self.move in ("left", "right", "up", "down"):
            z0 = z1 = 1.12
        z = z0 + (z1 - z0) * p
        vw, vh = W * base / z, H * base / z
        fx, fy = self.focus if self.move in ("in", "out") else (0.5, 0.5)
        cx = CW * fx; cy = CH * fy
        if self.move == "left":
            cx = CW / 2 + (CW - vw) / 2 * (0.9 - 1.8 * p)
        elif self.move == "right":
            cx = CW / 2 - (CW - vw) / 2 * (0.9 - 1.8 * p)
        elif self.move == "up":
            cy = CH / 2 + (CH - vh) / 2 * (0.9 - 1.8 * p)
        elif self.move == "down":
            cy = CH / 2 - (CH - vh) / 2 * (0.9 - 1.8 * p)
        cx = min(max(cx, vw / 2), CW - vw / 2)
        cy = min(max(cy, vh / 2), CH - vh / 2)
        x0, y0 = cx - vw / 2, cy - vh / 2
        sx = vw / W
        return c.transform((W, H), Image.AFFINE, (sx, 0, x0, 0, sx, y0), resample=Image.BILINEAR)


class Video(Shot):
    """A clip from a free video. Frames decoded lazily with ffmpeg."""

    def __init__(self, path, ss=0.0, mode=None, speed=1.0, snow=0, crop=None):
        self.path, self.ss, self.mode, self.speed, self.snow, self.crop = path, ss, mode, speed, snow, crop
        self.proc = None; self.n = -1; self.last = None

    def _open(self, t0):
        vf = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
        if self.crop:
            vf = self.crop + "," + vf
        if self.speed != 1.0:
            vf = f"setpts=PTS/{self.speed}," + vf
        vf += f",fps={FPS}"
        self.proc = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", str(self.ss + t0 * self.speed), "-i", self.path,
                                      "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                     stdout=subprocess.PIPE)
        self.n = int(round(t0 * FPS)) - 1

    def frame(self, t, dur):
        want = int(round(t * FPS))
        if self.proc is None or want < self.n or want - self.n > 60:
            if self.proc:
                self.proc.kill()
            self._open(t)
        while self.n < want:
            buf = self.proc.stdout.read(W * H * 3)
            if len(buf) < W * H * 3:
                break
            self.last = Image.frombuffer("RGB", (W, H), buf, "raw", "RGB", 0, 1)
            self.n += 1
        im = self.last if self.last is not None else Image.new("RGB", (W, H))
        return grade(im, self.mode) if self.mode else im


class Card(Shot):
    """Title or text card on a dark, slowly moving background shot."""

    def __init__(self, bg, title, sub=None, title_font="Playfair.ttf", size=120, sub_size=40):
        self.bg, self.title, self.sub, self.tf, self.size, self.sub_size = bg, title, sub, title_font, size, sub_size
        self.snow = getattr(bg, "snow", 0)

    def frame(self, t, dur):
        im = self.bg.frame(t, dur)
        im = ImageEnhance.Brightness(im).enhance(0.55)
        d = ImageDraw.Draw(im)
        a = ease(t / 1.2) * (1 - ease((t - dur + 0.8) / 0.8))
        f = font(self.tf, self.size)
        col = tuple(int(c * a + 0 * (1 - a)) for c in (245, 240, 230))
        tw = d.textlength(self.title, font=f)
        spacing = 0
        d.text(((W - tw) / 2, H / 2 - self.size * 0.75), self.title, font=f, fill=col)
        if self.sub:
            fs = font("SpecialElite.ttf", self.sub_size)
            sw = d.textlength(self.sub, font=fs)
            d.text(((W - sw) / 2, H / 2 + self.size * 0.55), self.sub, font=fs, fill=tuple(int(c * a) for c in (200, 190, 170)))
        return im


# ---------------------------------------------------------------- maps
_LAND = {}


_MASK = {}


def land_mask():
    """Equirectangular land mask (all latitudes) for far-out globe views."""
    if "m" not in _MASK:
        MW, MH = 8192, 4096
        m = Image.new("L", (MW, MH), 0)
        dm = ImageDraw.Draw(m)
        g = json.load(open(os.path.join(A, "geo", "land50.geojson")))
        for f in g["features"]:
            geom = f["geometry"]
            parts = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
            for p in parts:
                r = np.array(p[0], dtype=np.float64)
                dm.polygon(list(zip((r[:, 0] + 180) / 360 * MW, (90 - r[:, 1]) / 180 * MH)), fill=255)
        _MASK["m"] = np.asarray(m, dtype=np.float32) / 255.0
    return _MASK["m"]


def land(res):
    if res not in _LAND:
        g = json.load(open(os.path.join(A, "geo", f"land{res}.geojson")))
        polys = []
        for f in g["features"]:
            geom = f["geometry"]
            parts = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
            for p in parts:
                ring = np.array(p[0], dtype=np.float64)
                if ring[:, 1].max() < 35:
                    continue
                polys.append(ring)
        _LAND[res] = polys
    return _LAND[res]


def ortho(lon, lat, lon0, lat0):
    lon, lat = np.radians(lon), np.radians(lat)
    lon0, lat0 = math.radians(lon0), math.radians(lat0)
    x = np.cos(lat) * np.sin(lon - lon0)
    y = math.cos(lat0) * np.sin(lat) - math.sin(lat0) * np.cos(lat) * np.cos(lon - lon0)
    vis = math.sin(lat0) * np.sin(lat) + math.cos(lat0) * np.cos(lat) * np.cos(lon - lon0)
    return x, y, vis


PLACES = {
    "wrangel": (-179.6, 71.25), "herald": (-175.7, 71.38), "nome": (-165.41, 64.5),
    "seattle": (-122.33, 47.61), "vladivostok": (131.9, 43.12), "bering": (-169.0, 65.8),
    "cape_north": (-178.5, 69.0),  # nearest Siberian coast south of Wrangel (approx.)
    "rodgers": (-178.5, 70.98),
}


class MapShot(Shot):
    """Animated map. cam0/cam1: (lon, lat, km across screen). layers: list of dicts."""

    def __init__(self, cam0, cam1, layers=(), labels=(), res=50, title=None):
        self.cam0, self.cam1, self.layers, self.labels, self.res, self.title = cam0, cam1, layers, labels, res, title
        self.snow = 0
        self.grain = 0.6

    def frame(self, t, dur):
        p = ease(t / dur)
        lon0 = self.cam0[0] + ((self.cam1[0] - self.cam0[0] + 540) % 360 - 180) * p
        lat0 = self.cam0[1] + (self.cam1[1] - self.cam0[1]) * p
        km = math.exp(math.log(self.cam0[2]) + (math.log(self.cam1[2]) - math.log(self.cam0[2])) * p)
        S = 2  # supersample
        scale = (W * S) / (km / 6371.0)
        im = Image.new("RGB", (W * S, H * S), (5, 8, 13))
        d = ImageDraw.Draw(im)
        cx, cy = W * S / 2, H * S / 2
        for k in range(14, 0, -1):  # faint atmosphere glow around the globe
            g = scale * (1 + 0.006 * k)
            c = int(26 - k * 1.5)
            d.ellipse((cx - g, cy - g, cx + g, cy + g), fill=(max(c - 6, 5), max(c, 8), max(c + 12, 13)))
        d.ellipse((cx - scale, cy - scale, cx + scale, cy + scale), fill=(16, 27, 38))

        def proj(lon, lat):
            x, y, v = ortho(np.asarray(lon), np.asarray(lat), lon0, lat0)
            return W * S / 2 + x * scale, H * S / 2 - y * scale, v

        # graticule
        for la in range(-80, 90, 10 if km > 4000 else 5):
            lo = np.linspace(-180, 180, 721)
            X, Y, V = proj(lo, np.full_like(lo, la))
            pts = [(a, b) for a, b, v in zip(X, Y, V) if v > 0]
            if len(pts) > 1:
                d.line(pts, fill=(28, 44, 58), width=S)
        for lo in range(-180, 180, 10):
            la = np.linspace(-80, 90, 400)
            X, Y, V = proj(np.full_like(la, lo), la)
            pts = [(a, b) for a, b, v in zip(X, Y, V) if v > 0]
            if len(pts) > 1:
                d.line(pts, fill=(28, 44, 58), width=S)
        FAR0, FAR1 = 5000.0, 7000.0  # vector land below FAR1 km, raster globe above FAR0 km
        base = im
        vec = ras = None
        if km < FAR1:
            vec = base.copy()
            dv = ImageDraw.Draw(vec)
            for ring in land(self.res):
                X, Y, V = proj(ring[:, 0], ring[:, 1])
                if V.max() <= 0:
                    continue
                if X.max() < -200 or X.min() > W * S + 200 or Y.max() < -200 or Y.min() > H * S + 200:
                    continue
                dv.polygon(list(zip(X[V > 0], Y[V > 0])), fill=(176, 162, 132))
            vec = vec.resize((W, H), Image.LANCZOS)
        if km > FAR0:
            ras = np.asarray(base.resize((W, H), Image.LANCZOS), dtype=np.float32)
            sc = scale / S
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            px = (xx + 0.5 - W / 2) / sc
            py = (H / 2 - yy - 0.5) / sc
            rho = np.hypot(px, py)
            inside = rho < 1.0
            c = np.arcsin(np.clip(rho, 0, 1))
            sl0, cl0 = math.sin(math.radians(lat0)), math.cos(math.radians(lat0))
            rr = np.where(rho < 1e-9, 1e-9, rho)
            lat = np.degrees(np.arcsin(np.clip(np.cos(c) * sl0 + py * np.sin(c) * cl0 / rr, -1, 1)))
            lon = lon0 + np.degrees(np.arctan2(px * np.sin(c), rr * np.cos(c) * cl0 - py * np.sin(c) * sl0))
            M = land_mask()
            MH_, MW_ = M.shape
            fx = ((lon + 180) % 360) / 360 * MW_ - 0.5
            fy = (90 - lat) / 180 * MH_ - 0.5
            x0 = np.floor(fx).astype(np.int64); y0 = np.clip(np.floor(fy).astype(np.int64), 0, MH_ - 2)
            ax = fx - x0; ay = np.clip(fy - y0, 0, 1)
            x0m, x1m = x0 % MW_, (x0 + 1) % MW_
            al = (M[y0, x0m] * (1 - ax) + M[y0, x1m] * ax) * (1 - ay) + (M[y0 + 1, x0m] * (1 - ax) + M[y0 + 1, x1m] * ax) * ay
            # soft globe edge
            edge = np.clip((1.0 - rho) * sc, 0, 1)
            al = (al * edge * inside)[..., None]
            ras = ras * (1 - al) + np.array([176, 162, 132], np.float32) * al
            ras = Image.fromarray(ras.clip(0, 255).astype(np.uint8))
        if vec is not None and ras is not None:
            w = (km - FAR0) / (FAR1 - FAR0)
            im = Image.blend(vec, ras, float(w))
        else:
            im = vec if vec is not None else ras
        d = ImageDraw.Draw(im)

        def P(name_or_ll):
            lon, lat = PLACES[name_or_ll] if isinstance(name_or_ll, str) else name_or_ll
            x, y, v = ortho(np.asarray(lon), np.asarray(lat), lon0, lat0)
            return W / 2 + float(x) * scale / S, H / 2 - float(y) * scale / S

        for L in self.layers:
            a0, a1 = L.get("t", (0.0, 1.0))
            q = ease((t / dur - a0) / max(a1 - a0, 1e-3))
            if q <= 0:
                continue
            pts = [P(x) for x in L["path"]]
            # densify along great-circle-ish straight lines in screen space
            seg = []
            for i in range(len(pts) - 1):
                for k in range(20):
                    u = k / 20
                    seg.append((pts[i][0] + (pts[i + 1][0] - pts[i][0]) * u, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * u))
            seg.append(pts[-1])
            n = max(2, int(len(seg) * q))
            part = seg[:n]
            col = L.get("color", (214, 64, 52))
            if L.get("fade"):
                for i in range(len(part) - 1):
                    f = 1 - i / len(seg) * 0.9
                    if (i // 3) % 2 == 0:
                        d.line([part[i], part[i + 1]], fill=tuple(int(c * f + 16 * (1 - f)) for c in col), width=5)
            elif L.get("dash"):
                for i in range(len(part) - 1):
                    if (i // 3) % 2 == 0:
                        d.line([part[i], part[i + 1]], fill=col, width=5)
            else:
                d.line(part, fill=col, width=5, joint="curve")
            if L.get("end_mark") and q >= 0.98:
                x, y = part[-1]
                d.text((x - 16, y - 34), L["end_mark"], font=font("Oswald.ttf", 56), fill=col)
        fl = font("Oswald.ttf", 34)
        for lab in self.labels:
            name, txt = lab[0], lab[1]
            kind = lab[2] if len(lab) > 2 else "pin"
            a0 = lab[3] if len(lab) > 3 else 0.0
            a = ease((t / dur - a0) / 0.15)
            if a <= 0:
                continue
            lon_, lat_ = PLACES[name] if isinstance(name, str) else name
            if float(ortho(np.asarray(lon_), np.asarray(lat_), lon0, lat0)[2]) <= 0.15:
                continue
            x, y = P(name)
            col = tuple(int(c * a + 16 * (1 - a)) for c in (240, 236, 226))
            if kind == "pin":
                r = 9
                d.ellipse((x - r, y - r, x + r, y + r), fill=(214, 64, 52), outline=col, width=3)
                d.text((x + 18, y - 24), txt, font=fl, fill=col)
            elif kind == "region":
                fr = font("Oswald.ttf", 44)
                tw = d.textlength(txt, font=fr)
                d.text((x - tw / 2, y - 26), txt, font=fr, fill=tuple(int(c * a + 16 * (1 - a)) for c in (90, 110, 128)) if lab[-1] == "sea" else tuple(int(c * 0.75 * a + 16 * (1 - a)) for c in (80, 66, 46)))
            elif kind == "big":
                fb = font("Oswald.ttf", 56)
                d.text((x + 24, y - 34), txt, font=fb, fill=col)
                r = 12
                d.ellipse((x - r, y - r, x + r, y + r), outline=(214, 64, 52), width=5)
        if self.title:
            fs = font("SpecialElite.ttf", 40)
            d.text((80, H - 120), self.title, font=fs, fill=(230, 222, 205))
        return im


# ---------------------------------------------------------------- timeline
class Snow:
    def __init__(self, n=220, seed=3):
        r = random.Random(seed)
        self.p = [(r.random() * W, r.random() * H, 1 + r.random() * 3.2, 30 + r.random() * 90, r.random() * 6.28) for _ in range(n)]

    def draw(self, im, t, heavy):
        d = ImageDraw.Draw(im)
        n = len(self.p) if heavy else len(self.p) // 3
        for (x, y, s, v, ph) in self.p[:n]:
            vv = v * (2.4 if heavy else 1.0)
            yy = (y + t * vv) % (H + 20) - 10
            xx = (x + t * vv * (0.9 if heavy else 0.25) + 14 * math.sin(t * 0.8 + ph)) % (W + 20) - 10
            c = 235 if s > 2.5 else 200
            d.ellipse((xx - s, yy - s, xx + s, yy + s), fill=(c, c, c))
        return im


SNOW = Snow()


def caption(im, text, t, dur):
    if not text:
        return im
    a = ease((t - 0.3) / 0.6) * (1 - ease((t - dur + 0.7) / 0.6))
    if a <= 0:
        return im
    d = ImageDraw.Draw(im)
    f = font("SpecialElite.ttf", 50 if H > W else 38)
    tw = d.textlength(text, font=f)
    x, y = ((W - tw) / 2, H * 0.70) if H > W else (90, H - 128)
    ov = Image.new("L", (W, H), 0)
    ImageDraw.Draw(ov).rectangle((x - 22, y - 16, x + tw + 22, y + 56), fill=int(150 * a))
    im.paste((10, 10, 12), (0, 0), ov)
    d.text((x, y), text, font=f, fill=tuple(int(c * a) for c in (236, 228, 210)))
    d.line((x, y + 50, x + tw * a, y + 50), fill=(214, 64, 52), width=3)
    return im


def render_range(items, f0, f1, out, xfade=0.45):
    """items: list of (start, end, shot, caption). Renders frames f0..f1-1 to out (mp4)."""
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                            "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out],
                           stdin=subprocess.PIPE)
    k = 0
    for fi in range(f0, f1):
        t = fi / FPS
        k = 0
        while k < len(items) - 1 and items[k + 1][0] <= t:
            k += 1
        s, e, shot, cap = items[k]
        im = shot.frame(t - s, e - s)
        if k > 0 and t - s < xfade:
            ps, pe, pshot, _ = items[k - 1]
            prev = pshot.frame(t - ps, pe - ps)
            im = Image.blend(prev, im, ease((t - s) / xfade))
        if shot.snow:
            im = SNOW.draw(im, t, shot.snow == 2)
        im = caption(im, cap, t - s, e - s)
        a = film_look(im, fi, shot.grain)
        enc.stdin.write(a.tobytes())
    enc.stdin.close(); enc.wait()


# ---------------------------------------------------------------- satellite globe (EOX s2cloudless 2016 + Sentinel-2)
_SAT = {}


def sat_levels():
    """Web-Mercator mosaics, coarse to fine: (z, x0, y0, image float32 HxWx3, valid mask float32 HxW)."""
    if "L" not in _SAT:
        import cv2
        L = []
        for name in ("world", "mid_fix", "region_fix", "island_s2"):
            p = os.path.join(A, "eox", name + ".jpg")
            if not os.path.exists(p):
                continue
            meta = json.load(open(os.path.join(A, "eox", name.replace("_fix", "").replace("_s2", "") + ".json")))
            im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32)
            valid = (im.max(2) > 6).astype(np.float32)
            mk2 = os.path.join(A, "eox", name + "mask.npy")
            if name != "island_s2" and os.path.exists(mk2):
                valid = valid * np.load(mk2)
            if name == "island_s2":
                mk = os.path.join(A, "eox", "island_s2mask.npy")
                valid = np.load(mk).astype(np.float32)
            valid = cv2.GaussianBlur(valid, (0, 0), 6)  # feather the edges
            L.append((meta["z"], meta["x0"], meta["y0"], im, valid))
        _SAT["L"] = L
    return _SAT["L"]


class SatGlobe(Shot):
    """Zoom from the whole Earth in space down to a place, on real satellite imagery.
    cam0/cam1: (lon, lat, km across the frame width)."""

    def __init__(self, cam0, cam1, labels=(), pulse=None, grade_mode=None):
        self.cam0, self.cam1, self.labels, self.pulse = cam0, cam1, labels, pulse
        self.snow = 0
        self.grain = 0.5
        self.grade_mode = grade_mode
        rng = np.random.default_rng(7)
        self.stars = [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0.2, 1.0)) for _ in range(380)]

    def frame(self, t, dur):
        import cv2
        p = ease(t / dur)
        lon0 = self.cam0[0] + ((self.cam1[0] - self.cam0[0] + 540) % 360 - 180) * p
        lat0 = self.cam0[1] + (self.cam1[1] - self.cam0[1]) * p
        km = math.exp(math.log(self.cam0[2]) + (math.log(self.cam1[2]) - math.log(self.cam0[2])) * p)
        sc = W / (km / 6371.0)  # px per earth radius
        # space background: stars + atmosphere glow
        bg = Image.new("RGB", (W, H), (2, 3, 7))
        d = ImageDraw.Draw(bg)
        for x, y, b in self.stars:
            v = int(60 + 150 * b)
            d.point((x, y), fill=(v, v, min(255, v + 15)))
        cx, cy = W / 2, H / 2
        if sc < 4 * max(W, H):
            glow = Image.new("L", (W, H), 0)
            ImageDraw.Draw(glow).ellipse((cx - sc * 1.035, cy - sc * 1.035, cx + sc * 1.035, cy + sc * 1.035), fill=255)
            glow = glow.filter(ImageFilter.GaussianBlur(max(2, sc * 0.03)))
            bg.paste((90, 150, 230), (0, 0), glow.point(lambda v: int(v * 0.55)))
        out = np.asarray(bg, dtype=np.float32).copy()
        # inverse orthographic projection
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        px = (xx + 0.5 - cx) / sc
        py = (cy - yy - 0.5) / sc
        rho = np.hypot(px, py)
        inside = rho < 1.0
        c = np.arcsin(np.clip(rho, 0, 1))
        sl0, cl0 = math.sin(math.radians(lat0)), math.cos(math.radians(lat0))
        rr = np.where(rho < 1e-9, 1e-9, rho)
        lat = np.degrees(np.arcsin(np.clip(np.cos(c) * sl0 + py * np.sin(c) * cl0 / rr, -1, 1)))
        lon = lon0 + np.degrees(np.arctan2(px * np.sin(c), rr * np.cos(c) * cl0 - py * np.sin(c) * sl0))
        latc = np.clip(lat, -85.0, 85.0)
        mx = ((lon + 180) % 360) / 360.0
        my = (1 - np.log(np.tan(np.pi / 4 + np.radians(latc) / 2)) / np.pi) / 2
        g = km * 1000 / W  # metres per screen pixel
        col = np.zeros((H, W, 3), np.float32) + np.array([18, 32, 60], np.float32)
        for i, (z, x0, y0, im, valid) in enumerate(sat_levels()):
            Lm = 40075016.0 * math.cos(math.radians(lat0)) / (256 * 2 ** z)  # level metres per pixel here
            w = 1.0 if i == 0 else float(np.clip((8.0 * Lm - g) / (4.0 * Lm), 0, 1))  # fade in as we get close
            if w <= 0:
                continue
            n = 256 * 2 ** z
            fx = (mx * n - x0 * 256).astype(np.float32)
            fx = np.where(fx < -n / 2, fx + n, fx)
            fx = np.where(fx > im.shape[1] + n / 2, fx - n, fx).astype(np.float32)
            fy = (my * n - y0 * 256).astype(np.float32)
            if i > 0 and (fx.max() < 0 or fx.min() > im.shape[1] or fy.max() < 0 or fy.min() > im.shape[0]):
                continue
            mode = cv2.INTER_AREA if False else cv2.INTER_LINEAR
            s = cv2.remap(im, fx, fy, mode, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            a = cv2.remap(valid, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)[..., None] * w
            if i == 0:
                a = np.ones_like(a)
            col = col * (1 - a) + s * a
        # polar cap beyond the mosaics
        cap = np.clip((np.abs(lat) - 84.0) / 1.5, 0, 1)[..., None]
        col = col * (1 - cap) + np.array([24, 44, 77], np.float32) * cap
        # limb darkening + soft globe edge
        mu = np.sqrt(np.clip(1 - rho ** 2, 0, 1))[..., None]
        col = col * (0.55 + 0.45 * mu ** 0.5)
        haze = np.clip(1 - mu, 0, 1) ** 3 * 0.55
        col = col * (1 - haze) + np.array([120, 170, 235], np.float32) * haze
        edge = np.clip((1.0 - rho) * sc, 0, 1)[..., None] * inside[..., None]
        out = out * (1 - edge) + col * edge
        im = Image.fromarray(out.clip(0, 255).astype(np.uint8))
        if self.grade_mode:
            im = grade(im, self.grade_mode)
        d = ImageDraw.Draw(im)

        def P(ll):
            lon_, lat_ = PLACES[ll] if isinstance(ll, str) else ll
            x, y, v = ortho(np.asarray(lon_), np.asarray(lat_), lon0, lat0)
            return W / 2 + float(x) * sc, H / 2 - float(y) * sc, float(v)

        for lab in self.labels:
            name, txt = lab[0], lab[1]
            a0 = lab[2] if len(lab) > 2 else 0.5
            a = ease((t / dur - a0) / 0.12)
            x, y, v = P(name)
            if a <= 0 or v <= 0.1:
                continue
            r = 13
            col_ = tuple(int(255 * a + 0 * (1 - a)) for _ in range(3))
            # pulse rings
            for k in range(2):
                ph = ((t * 0.8 + k * 0.5) % 1.0)
                rr_ = r + ph * 60
                al = int(200 * (1 - ph) * a)
                ov = Image.new("L", (W, H), 0)
                ImageDraw.Draw(ov).ellipse((x - rr_, y - rr_, x + rr_, y + rr_), outline=al, width=4)
                im.paste((235, 70, 55), (0, 0), ov)
            d.ellipse((x - r, y - r, x + r, y + r), fill=(235, 70, 55), outline=(255, 255, 255), width=4)
            fb = font("Oswald.ttf", 64 if W > H else 58)
            tw = d.textlength(txt, font=fb)
            tx = x - tw / 2 if H > W else x + 34
            ty = y + 40 if H > W else y - 42
            sh = Image.new("L", (W, H), 0)
            ImageDraw.Draw(sh).text((tx + 3, ty + 4), txt, font=fb, fill=int(220 * a))
            sh = sh.filter(ImageFilter.GaussianBlur(5))
            im.paste((0, 0, 0), (0, 0), sh)
            d.text((tx, ty), txt, font=fb, fill=(255, 255, 255) if a >= 1 else col_)
        return im
