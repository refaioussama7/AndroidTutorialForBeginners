"""Per-frame renderer. Holds all static layers and produces frame i of the seamless master loop."""
import numpy as np
import cv2
import scene as SC
from scene import build_scene, build_cat
from exterior import build_exterior, render_exterior
from droplets import DropSystem
from common import fft_noise, fbm, smoothstep, blur, fast_blur, hexlin, periodic, aces, TAU


class Renderer:
    def __init__(self, W=1920, H=1080, fps=30, loop_seconds=120, log=print):
        self.W, self.H, self.fps, self.L = W, H, fps, float(loop_seconds)
        self.LF = int(round(loop_seconds * fps))
        S = self.S = H / 1080.0
        log('building room...')
        sc = self.sc = build_scene(W, H, log=log)
        log('building cat...')
        cat = self.cat = build_cat(W, H, log=log)
        # cat shadows darken the fire light on the floor/rug
        sh = np.clip(1 - 0.85 * cat['contact'] - 0.55 * cat['cast'], 0, 1)[..., None]
        sc['fireL'] *= sh
        sc['fireR'] *= sh
        sc['base'] *= (1 - 0.5 * cat['contact'])[..., None]
        log('building exterior...')
        self.ext = build_exterior(W, H)
        # window bbox
        x0 = int(SC.WIN_X0 * W) - 2
        x1 = int(np.ceil(SC.WIN_X1 * W)) + 2
        y0 = int(SC.WIN_Y0 * H) - 2
        y1 = int(np.ceil(SC.FLOOR_Y * H)) + 2
        self.wb = (x0, y0, x1, y1)
        log('simulating droplets...')
        self.drops = DropSystem(sc['pane_mask'], self.wb, self.L, fps, S, log=log)
        self._glass_static()
        self._fire_setup()
        self._misc_setup()
        log('calibrating fire...')
        vals = [self._fire(f)[1] for f in range(0, self.LF, max(1, self.LF // 48))]
        self.fire_ref = float(np.mean([v[0] for v in vals]))

    # ------------------------------------------------------------------ glass
    def _glass_static(self):
        W, H, S = self.W, self.H, self.S
        x0, y0, x1, y1 = self.wb
        h, w = y1 - y0, x1 - x0
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        refl = np.zeros((h, w, 3), np.float32)
        warm = hexlin('#ffb46b')
        ldx = np.zeros((h, w), np.float32)
        ldy = np.zeros((h, w), np.float32)
        lw = np.zeros((h, w), np.float32)
        for (bulb, (bx0, by0, bx1, by1)) in self.sc['lamps']:
            cx, cy = bulb
            rw = (bx1 - bx0)
            # mirrored lamp in the glass: a soft, slightly offset, dimmer copy
            d2 = ((xx - (cx + 0.15 * rw)) / (rw * 0.9)) ** 2 + ((yy - (cy - 0.05 * rw)) / (rw * 0.75)) ** 2
            refl += warm * (np.exp(-d2) * 0.05)[..., None]
            d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) + 1
            wgt = 1.0 / (1 + (d / (220 * S)) ** 2)
            ldx += wgt * (cx - xx) / d
            ldy += wgt * (cy - yy) / d
            lw += wgt
        for c in self.sc['candles']:
            cx, cy = c['px']
            d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) + 1
            wgt = 0.25 / (1 + (d / (120 * S)) ** 2)
            ldx += wgt * (cx - xx) / d
            ldy += wgt * (cy - yy) / d
            lw += wgt
            refl += hexlin('#ff9a40') * (np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (40 * S) ** 2) * 0.03)[..., None]
        n = np.sqrt(ldx ** 2 + ldy ** 2) + 1e-6
        self.ldx, self.ldy = ldx / n, ldy / n
        self.lamp_w = np.clip(lw, 0, 1.2)
        # faint warm haze of the room on the glass, stronger low down
        refl += hexlin('#3a2414') * (smoothstep(0.3, 1.0, (yy - y0) / h) * 0.05)[..., None]
        self.refl_static = refl
        # fire reflection on the panes nearest the fireplace (scaled per frame by fire intensity)
        fx = self.sc['fb'][2]
        fyc = (self.sc['fb'][1] + self.sc['fb'][3]) / 2
        g = np.exp(-np.clip(xx - x0, 0, None) / (0.10 * W)) * np.exp(-((yy - fyc) / (0.22 * H)) ** 2)
        self.refl_fire = (hexlin('#ff7a30') * (g * 0.10)[..., None]).astype(np.float32)
        self.pane = self.sc['pane_mask'][y0:y1, x0:x1]
        self.ggx = xx
        self.ggy = yy

    # ------------------------------------------------------------------ fire
    def _fire_setup(self):
        S = self.S
        fx0, fy0, fx1, fy1 = [int(round(v)) for v in self.sc['fb']]
        fy1 += 1
        self.fbb = (fx0, fy0, fx1, fy1)
        h, w = fy1 - fy0, fx1 - fx0
        self.fh, self.fw = h, w
        P1 = int(round(256 * S)) // 2 * 2
        P2 = int(round(128 * S)) // 2 * 2
        self.fP1, self.fP2 = P1, P2
        self.fn1 = fft_noise(P1, w, beta=2.4, seed=101, fmax=0.25)
        self.fn2 = fft_noise(P2, w, beta=1.8, seed=102, fmax=0.4)
        self.fwarp = fft_noise(P1, w, beta=3.5, seed=103)
        self.fc1, self.fc2, self.fcw = 84, 230, 40   # integer cycles per loop -> seamless
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        self.fxn, self.fyn = xx / w, yy / h
        self.fxx, self.fyy = xx, yy
        # logs (albedo, alpha) + ember crack mask
        logs_a = np.zeros((h, w), np.float32)
        logs_c = np.zeros((h, w, 3), np.float32)
        ember = np.zeros((h, w), np.float32)
        bark = fbm(h, w, base=25, octaves=4, seed=104)
        cracks = 1 - smoothstep(0.0, 0.08, np.abs(fbm(h, w, base=14, octaves=3, seed=105)))
        for (cx, cy, rx, ry, ang, col) in [(0.42, 0.90, 0.40, 0.075, -3, '#2a1a10'), (0.60, 0.84, 0.34, 0.07, 7, '#33200f'),
                                           (0.47, 0.775, 0.30, 0.058, -16, '#2b1b12')]:
            m = np.zeros((h, w), np.uint8)
            cv2.ellipse(m, (int(cx * w * 16), int(cy * h * 16)), (int(rx * w * 16), int(ry * h * 16)), ang, 0, 360, 255, -1,
                        cv2.LINE_AA, 4)
            m = m.astype(np.float32) / 255
            # shading: lighter top edge (lit by flames), darker bottom
            sh = np.clip((cy * h - yy) / (ry * h) * 0.5 + 0.5, 0, 1)
            c = hexlin(col) * (0.6 + 0.8 * sh[..., None]) * (0.8 + 0.3 * bark[..., None])
            logs_c = logs_c * (1 - m[..., None]) + c * m[..., None]
            logs_a = np.maximum(logs_a, m)
            ember = np.maximum(ember, m * cracks * smoothstep(0.3, 0.9, sh))
        # glowing coal bed at the bottom
        coal = smoothstep(0.86, 0.98, self.fyn) * (0.5 + 0.5 * fbm(h, w, base=40, octaves=3, seed=106))
        self.logs_a, self.logs_c = logs_a, logs_c
        self.ember = np.maximum(ember, coal * 0.8)
        self.ember_n = fft_noise(P1, w, beta=2.0, seed=107)
        self.fire_mask = self.sc['alpha'][fy0:fy1, fx0:fx1] * (self.sc['sid'][fy0:fy1, fx0:fx1] == 18)
        self.fire_mask = blur(self.fire_mask.astype(np.float32), 0.8)

    def _sample(self, tex, P, ycoord, xcoord):
        my = np.mod(ycoord, P).astype(np.float32)
        mx = np.clip(xcoord, 0, tex.shape[1] - 1).astype(np.float32)
        return cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    def _fire(self, fidx):
        t = fidx / self.fps
        L = self.L
        ph = t / L
        xn, yn = self.fxn, self.fyn
        h, w = self.fh, self.fw
        P1, P2 = self.fP1, self.fP2
        warp = self._sample(self.fwarp, P1, self.fyy + ph * self.fcw * P1, self.fxx)
        root = 0.83
        hgt = (root - yn) / 0.66
        n1 = self._sample(self.fn1, P1, self.fyy * 1.0 + ph * self.fc1 * P1, self.fxx + warp * 10 * self.S * (0.3 + hgt))
        n2 = self._sample(self.fn2, P2, self.fyy * 1.0 + ph * self.fc2 * P2, self.fxx + warp * 6 * self.S)
        n = 0.62 * n1 + 0.38 * n2
        prof = np.zeros_like(xn)
        for i, (c, wd, hh) in enumerate([(0.30, 0.13, 0.75), (0.47, 0.17, 1.10), (0.64, 0.13, 0.85), (0.78, 0.08, 0.50)]):
            ci = c + 0.025 * periodic(t, L, [(11, 1.0), (23, 0.5)], seed=200 + i)
            hi = hh * (1 + 0.18 * periodic(t, L, [(13, 0.6), (29, 0.4), (47, 0.3)], seed=300 + i))
            width = wd * np.clip(1 - 0.55 * hgt / hi, 0.15, 1.2)
            col = np.exp(-((xn - ci - warp * 0.03 * hgt) / width) ** 2) * (1.15 - np.clip(hgt, 0, None) / hi)
            prof = np.maximum(prof, col)
        below = smoothstep(root + 0.12, root - 0.02, yn)
        T = 0.85 * prof * below + 0.36 * n * (0.25 + np.clip(hgt, 0, 1)) * (prof > 0.05)
        T = np.clip(T, 0, 1.4)
        k = smoothstep(0.18, 1.15, T)
        # black-body-ish ramp
        c1, c2, c3, c4 = (np.array(v, np.float32) for v in ([0.9, 0.08, 0.01], [1.0, 0.32, 0.04], [1.0, 0.55, 0.14], [1.0, 0.74, 0.36]))
        kk = k[..., None]
        col = np.where(kk < 0.33, c1 + (c2 - c1) * (kk / 0.33),
                       np.where(kk < 0.7, c2 + (c3 - c2) * ((kk - 0.33) / 0.37), c3 + (c4 - c3) * np.clip((kk - 0.7) / 0.3, 0, 1)))
        emis = col * (k ** 1.6 * 1.7)[..., None]
        intensity = float((k ** 1.7).mean())
        cx = float((k ** 1.7 * xn).sum() / ((k ** 1.7).sum() + 1e-6))
        return emis.astype(np.float32), (intensity, cx), k

    # ------------------------------------------------------------------ misc
    def _misc_setup(self):
        W, H, S = self.W, self.H, self.S
        # steam above the mug
        mx, my = self.sc['mug']['top']
        r = self.sc['mug']['r_px']
        sw, shh = int(14 * r), int(0.17 * H)
        self.sbb = (int(mx - sw / 2), int(my - shh), int(mx + sw / 2), int(my))
        Ps = int(round(256 * S)) // 2 * 2
        self.sP = Ps
        self.sn = fft_noise(Ps, sw, beta=2.6, seed=111, fmax=0.2)
        self.sw_n = fft_noise(Ps, sw, beta=3.5, seed=112)
        yy, xx = np.mgrid[0:shh, 0:sw].astype(np.float32)
        self.syy, self.sxx = yy, xx
        self.s_rel = 1 - yy / shh          # 0 at mug, 1 at top
        self.s_r = r
        # grain bank (period divides loop)
        rng = np.random.default_rng(9)
        self.grain = [(rng.standard_normal((H // 2, W // 2)).astype(np.float32)) for _ in range(12)]
        # vignette
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.sqrt(((xx / W - 0.52) * 1.2) ** 2 + ((yy / H - 0.5)) ** 2)
        self.vig = (1 - 0.55 * smoothstep(0.35, 0.95, d)).astype(np.float32)[..., None]
        # sRGB LUT
        x = np.linspace(0, 1, 4096)
        y = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)
        self.lut = np.clip(y * 255 + 0.5, 0, 255).astype(np.uint8)
        # floor reflection of the fire
        fx0, fy0, fx1, fy1 = self.fbb
        self.refl_gloss = (self.sc['gloss'] * self.sc['floor_mask']).astype(np.float32)

    # ------------------------------------------------------------------ frame
    def render(self, fidx, exposure=0.85):
        W, H, S, L, fps = self.W, self.H, self.S, self.L, self.fps
        fidx = fidx % self.LF
        t = fidx / fps
        sc = self.sc
        # fire first (drives the room lighting)
        femis, (fi, fcx), fk = self._fire(fidx)
        I = fi / self.fire_ref
        I = 0.75 + 0.25 * I          # light reaching walls is averaged over the whole flame volume
        dlt = np.clip((0.5 - fcx) * 4, -0.6, 0.6)
        interior = sc['base'] + sc['fireL'] * (0.5 * I * (1 + dlt)) + sc['fireR'] * (0.5 * I * (1 - dlt))
        # exterior + glass
        x0, y0, x1, y1 = self.wb
        ext = render_exterior(self.ext, t, L)
        extf = cv2.resize(ext, (W, H), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1]
        mask, nx, ny, nz, rad = self.drops.fields(fidx)
        k = 2.4
        mapx = (self.ggx - x0 + nx * rad * k).astype(np.float32)
        mapy = (self.ggy - y0 + ny * rad * k).astype(np.float32)
        refr = cv2.remap(extf, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        rr = np.sqrt(nx ** 2 + ny ** 2)
        rim = 1 - 0.7 * smoothstep(0.55, 1.0, rr)
        # specular glints of lamps / candles / fire in each bead
        hx, hy = 0.5 * self.ldx, 0.5 * self.ldy
        spec = np.exp(-((nx - hx) ** 2 + (ny - hy) ** 2) / 0.03)
        size = smoothstep(1.2 * S, 6.0 * S, rad)
        glint = hexlin('#ffc58a') * (spec * (0.04 + 1.3 * self.lamp_w ** 2) * (0.25 + 0.75 * size))[..., None]
        sky = np.exp(-((nx + 0.1) ** 2 + (ny + 0.55) ** 2) / 0.04)
        glint += hexlin('#9fb4d8') * (sky * 0.10)[..., None]
        edge = smoothstep(0.75, 0.95, rr) * smoothstep(1.01, 0.95, rr)
        glint += hexlin('#6a5a50') * (edge * 0.10 * (0.3 + self.lamp_w))[..., None]
        caustic = hexlin('#ff9a50') * (smoothstep(0.2, 0.9, ny) * smoothstep(1.0, 0.6, rr) * 0.06 * (0.3 + self.lamp_w))[..., None]
        drop_col = refr * (1.1 * rim)[..., None] + glint + caustic + hexlin('#2a2a30') * (0.02 * nz)[..., None]
        extf = extf * 1.5
        glass = extf * 0.86
        m3 = mask[..., None]
        glass = glass * (1 - m3) + drop_col * m3
        glass = glass + self.refl_static + self.refl_fire * I
        a = sc['alpha'][y0:y1, x0:x1][..., None]
        interior[y0:y1, x0:x1] = interior[y0:y1, x0:x1] * a + glass * (1 - a)
        img = interior
        # fire, logs, embers
        fx0, fy0, fx1, fy1 = self.fbb
        reg = img[fy0:fy1, fx0:fx1]
        fm = self.fire_mask[..., None]
        ember_n = self._sample(self.ember_n, self.fP1, self.fyy + (t / L) * 12 * self.fP1, self.fxx)
        eg = self.ember * (0.6 + 0.4 * np.clip(ember_n, -1, 2)) * (0.7 + 0.3 * I)
        logs = self.logs_c * (0.25 + 1.2 * I) * hexlin('#ff8a40') * 0.5
        logs = logs + hexlin('#ff4a10') * (eg * 2.2)[..., None]
        reg = reg + femis * fm
        la = self.logs_a[..., None] * fm
        reg = reg * (1 - la) + logs * la
        # a few small front flames licking over the logs
        img[fy0:fy1, fx0:fx1] = reg
        # glossy floor / hearth: blurred, stretched reflection of the fire
        fr = cv2.flip(femis, 0)
        fr = cv2.resize(fr, (fx1 - fx0, int((fy1 - fy0) * 0.9)))
        ry0 = int(SC.FLOOR_Y * H + 0.035 * H)
        ry1 = min(H, ry0 + fr.shape[0])
        canvas = np.zeros((ry1 - ry0, W, 3), np.float32)
        canvas[:, fx0:fx1] = fr[:ry1 - ry0]
        canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=7 * S, sigmaY=16 * S)
        img[ry0:ry1] += canvas * (self.refl_gloss[ry0:ry1, :, None] * 0.12)
        # cat (breathing)
        self._cat(img, t, I, dlt)
        # candles
        self._candles(img, t)
        # steam
        self._steam(img, t)
        # bloom
        small = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        br = np.clip(small - 0.9, 0, None)
        b1 = cv2.GaussianBlur(br, (0, 0), 3 * S)
        b2 = cv2.GaussianBlur(br, (0, 0), 14 * S)
        bloom = cv2.resize(b1 * 0.5 + b2 * 0.6, (W, H), interpolation=cv2.INTER_LINEAR)
        img = img + bloom * 0.35
        # grade
        img = img * self.vig * exposure
        img = aces(img)
        lum = img.mean(-1, keepdims=True)
        img = img + (hexlin('#0b1220') * 0.25) * (1 - smoothstep(0.0, 0.08, lum))  # cool shadows
        g = self.grain[fidx % len(self.grain)]
        g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
        img = img + g * 0.0035 * (0.4 + 2.0 * np.sqrt(np.clip(lum, 0, 1)))
        idx = np.clip(img * 4095, 0, 4095).astype(np.int32)
        return self.lut[idx]

    def _cat(self, img, t, I, dlt):
        c = self.cat
        bx0, by0, bx1, by1 = c['bbox']
        h, w = by1 - by0, bx1 - bx0
        b = np.sin(TAU * 44 * t / self.L)
        b = b + 0.25 * np.sin(2 * TAU * 44 * t / self.L + 0.8)
        sy = 1 + 0.010 * b
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        yb = c['ybase']
        mapy = (yb - (yb - yy) / sy).astype(np.float32)
        mapx = (w * 0.5 + (xx - w * 0.5) / (1 + 0.004 * b)).astype(np.float32)
        lit = c['base'] + c['fireL'] * (0.5 * I * (1 + dlt)) + c['fireR'] * (0.5 * I * (1 - dlt))
        rgb = cv2.remap(lit.astype(np.float32), mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        a = cv2.remap(c['alpha'], mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[..., None]
        reg = img[by0:by1, bx0:bx1]
        img[by0:by1, bx0:bx1] = reg * (1 - a) + rgb * a

    def _candles(self, img, t):
        H, W, S, L = self.H, self.W, self.S, self.L
        for i, c in enumerate(self.sc['candles']):
            cx, cy = c['px']
            hpx = c['h'] * 1.15
            f = periodic(t, L, [(61, 0.5), (97, 0.3), (151, 0.2), (233, 0.12)], seed=400 + i)
            sway = periodic(t, L, [(37, 0.6), (83, 0.4)], seed=500 + i)
            hh = hpx * (1 + 0.07 * f)
            wf = hpx * 0.30
            R = int(hpx * 7) + 4
            xa, xb, ya, yb = int(cx - R), int(cx + R), int(cy - R), int(cy + R)
            xa, ya = max(0, xa), max(0, ya)
            xb, yb = min(W, xb), min(H, yb)
            yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float32)
            v = (yy - cy) / hh                     # -0.5 tip ... +0.5 base
            s = np.clip(0.5 - v, 0, 1)             # 0 base .. 1 tip
            bend = sway * 0.22 * wf * s ** 2
            u = (xx - cx - bend) / wf
            prof = np.clip(np.sin(np.pi * np.clip(1 - s, 0, 1) ** 0.7), 0, 1) * (v < 0.5) * (v > -0.5)
            d = np.abs(u) / np.maximum(prof, 1e-3)
            flame = smoothstep(1.0, 0.6, d) * (prof > 0)
            core = smoothstep(0.7, 0.1, d) * smoothstep(0.0, 0.25, s) * smoothstep(0.85, 0.3, s)
            blue = smoothstep(0.6, 0.0, d) * smoothstep(0.25, 0.0, s) * (s > 0)
            col = (hexlin('#ff8f2e')[None, None] * flame[..., None] * 2.5 + hexlin('#fff1c8')[None, None] * core[..., None] * 5.0
                   + hexlin('#3050ff')[None, None] * blue[..., None] * 0.5)
            glow_r = hpx * 2.6
            dd = ((xx - cx) ** 2 + (yy - cy) ** 2) / glow_r ** 2
            glow = hexlin('#ff9a40') * (np.exp(-dd) * (0.10 + 0.012 * f) + np.exp(-dd / 10) * 0.018)[..., None]
            img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - 0.6 * flame[..., None]) + col + glow

    def _steam(self, img, t):
        x0, y0, x1, y1 = self.sbb
        L, P = self.L, self.sP
        ph = t / L
        h, w = y1 - y0, x1 - x0
        warp = self._sample(self.sw_n, P, self.syy + ph * 6 * P, self.sxx)
        rel = self.s_rel
        n = self._sample(self.sn, P, self.syy * 0.8 + ph * 14 * P, self.sxx + warp * 18 * self.S * rel)
        cxl = w / 2 + (warp * 0.35 + 0.15 * np.sin(TAU * (3 * ph) + rel * 4)) * self.s_r * 3.0 * rel
        width = self.s_r * (0.55 + 2.6 * rel)
        prof = np.exp(-((self.sxx - cxl) / width) ** 2)
        dens = prof * smoothstep(-0.2, 1.4, n) * smoothstep(0.0, 0.08, rel) * (1 - smoothstep(0.35, 1.0, rel))
        a = np.clip(dens * 0.30, 0, 0.32)[..., None]
        col = hexlin('#d8b08a') * 0.9
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + col * a
