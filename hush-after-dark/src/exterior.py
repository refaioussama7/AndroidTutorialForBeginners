"""Exterior plates seen through the glass: night sky, moon, mountains, pine forest layers, rain."""
import numpy as np
import cv2
from common import fft_noise, fbm, smoothstep, blur, hexlin, TAU


def ridge(w, seed, base, amp, octaves=6, rough=0.5):
    rng = np.random.default_rng(seed)
    x = np.zeros(w, np.float32)
    a = 1.0
    tot = 0
    for o in range(octaves):
        n = 3 * 2 ** o
        g = rng.uniform(-1, 1, n + 3)
        xs = np.linspace(0, n, w)
        x += a * np.interp(xs, np.arange(n + 3), g)
        tot += a
        a *= rough
    x /= tot
    # sharpen peaks (ridged look)
    x = 1 - np.abs(x) * 1.6
    return base - amp * x


def pine_layer(He, We, n_trees, base_y, h_rng, w_ratio, seed, xspan=(0, 1)):
    """Returns (alpha, rel_height) for a layer of pine silhouettes."""
    rng = np.random.default_rng(seed)
    alpha = np.zeros((He, We), np.float32)
    relh = np.zeros((He, We), np.float32)
    for i in range(n_trees):
        h = rng.uniform(*h_rng) * He
        w = h * w_ratio * rng.uniform(0.75, 1.25)
        xc = rng.uniform(*xspan) * We
        xf = xc / We
        yb = (base_y + 0.035 * np.sin(xf * 5.3 + seed) + 0.02 * np.sin(xf * 13.1 + 2 * seed) + rng.uniform(-0.01, 0.02)) * He
        yt = yb - h
        x0, x1 = int(max(0, xc - w)), int(min(We, xc + w + 1))
        y0, y1 = int(max(0, yt)), int(min(He, yb + 2))
        if x1 <= x0 or y1 <= y0:
            continue
        ys = np.arange(y0, y1, dtype=np.float32)[:, None]
        xs = np.arange(x0, x1, dtype=np.float32)[None, :]
        r = np.clip((ys - yt) / h, 0, 1)
        tiers = rng.uniform(9, 15)
        ph = rng.uniform(0, 1)
        saw = ((r * tiers + ph) % 1.0) ** 0.6
        jag = np.interp(ys[:, 0], np.linspace(y0, y1, 40), rng.uniform(-0.12, 0.12, 40))[:, None]
        hw = w * (r ** 0.95) * (0.45 + 0.55 * saw + jag)
        hw = np.maximum(hw, 0.0)
        trunk = (r > 0.9) * w * 0.05
        hw = np.maximum(hw, trunk)
        a = np.clip(hw - np.abs(xs - xc) + 0.5, 0, 1)
        sub = alpha[y0:y1, x0:x1]
        alpha[y0:y1, x0:x1] = np.maximum(sub, a)
        relh[y0:y1, x0:x1] = np.where(a > sub, r, relh[y0:y1, x0:x1])
    return alpha, relh


def rain_texture(He, We, n, length, width, slant, seed, blur_s):
    """Tileable rain streak texture (wraps in x and y)."""
    rng = np.random.default_rng(seed)
    tex = np.zeros((He, We), np.float32)
    big = np.zeros((He * 3, We * 3), np.float32)
    xs = rng.uniform(0, We, n)
    ys = rng.uniform(0, He, n)
    ints = rng.uniform(0.35, 1.0, n)
    ls = length * rng.uniform(0.6, 1.3, n)
    for x, y, it, l in zip(xs, ys, ints, ls):
        dx, dy = slant * l, l
        p0 = (int((x + We) * 16), int((y + He) * 16))
        p1 = (int((x + We + dx) * 16), int((y + He + dy) * 16))
        cv2.line(big, p0, p1, float(it), max(1, int(width)), cv2.LINE_AA, 4)
    # fold the 3x3 canvas back into one periodic tile
    for i in range(3):
        for j in range(3):
            tex += big[i * He:(i + 1) * He, j * We:(j + 1) * We]
    if blur_s > 0:
        p = int(blur_s * 4) + 2
        tex = cv2.GaussianBlur(np.pad(tex, p, mode='wrap'), (0, 0), blur_s)[p:-p, p:-p]
    return tex


def build_exterior(W, H, seed=3):
    He, We = H // 2, W // 2
    S = He / 540.0
    ys = (np.arange(He, dtype=np.float32)[:, None] + 0.5) / He
    xs = (np.arange(We, dtype=np.float32)[None, :] + 0.5) / We
    # sky ---------------------------------------------------------------
    top, hor = hexlin('#04060b'), hexlin('#1b2536')
    g = smoothstep(0.0, 0.62, ys)[..., None]
    sky = top * (1 - g) + hor * g
    clouds = fbm(He, We, base=3, octaves=6, seed=seed, stretch=(1.0, 0.45))
    clouds2 = fbm(He, We, base=6, octaves=5, seed=seed + 1, stretch=(1.0, 0.5))
    mx, my = 0.80, 0.15
    asp = We / He
    d = np.sqrt(((xs - mx) * asp) ** 2 + (ys - my) ** 2)
    halo = np.exp(-d / 0.10) * 0.9 + np.exp(-d / 0.32) * 0.35
    cl = smoothstep(-0.35, 0.6, clouds + 0.4 * clouds2)
    moon_col = hexlin('#9db3d6')
    sky = sky * (0.7 + 0.6 * cl[..., None]) + moon_col * (halo * (0.25 + 0.75 * cl))[..., None] * 0.22
    disk = smoothstep(0.026, 0.010, d)
    veil = 0.05 + 0.08 * (1 - cl)
    sky = sky + hexlin('#e6eefc')[None, None] * (disk * veil * 0.9)[..., None]
    # mountains -----------------------------------------------------------
    r1 = ridge(We, seed + 10, 0.47, 0.16, rough=0.55)
    r2 = ridge(We, seed + 11, 0.56, 0.10, rough=0.5)
    m1 = smoothstep(-1.5 / He, 1.5 / He, ys - r1[None, :])
    m2 = smoothstep(-1.5 / He, 1.5 / He, ys - r2[None, :])
    depth1 = np.clip((ys - r1[None, :]) / 0.12, 0, 1)
    rock = fbm(He, We, base=12, octaves=6, seed=seed + 12)
    snow = smoothstep(0.25, 0.6, rock * 0.5 + 0.5 - depth1 * 2.0) * (1 - depth1)
    mcol1 = hexlin('#27324a') * (0.8 + 0.3 * rock[..., None]) + hexlin('#8a9bb8') * snow[..., None] * 0.12
    mcol1 = mcol1 * (1 - 0.5 * depth1[..., None]) + hexlin('#1b2333') * 0.5 * depth1[..., None]
    img = sky * (1 - m1[..., None]) + mcol1 * m1[..., None]
    mist1 = np.exp(-((ys - (r1[None, :] + 0.06)) / 0.05) ** 2) * 0.35
    img = img + hexlin('#3a4558') * mist1[..., None] * 0.3
    mcol2 = hexlin('#131925') * (0.85 + 0.2 * rock[..., None])
    img = img * (1 - m2[..., None]) + mcol2 * m2[..., None]
    mist2 = smoothstep(0.50, 0.62, ys) * (1 - smoothstep(0.62, 0.75, ys))
    img = img + hexlin('#2e3848') * (mist2 * 0.7)[..., None]
    mist3 = np.exp(-((ys - 0.70) / 0.05) ** 2)
    img = img + hexlin('#2a3342') * (mist3 * 0.5)[..., None]
    # forest layers ----------------------------------------------------------
    layers = []
    specs = [  # n, base_y, h range, width ratio, colour, fog, sway amplitude (px @1080p)
        (170, 0.640, (0.06, 0.12), 0.24, '#0d131c', 0.45, 0.5),
        (120, 0.735, (0.11, 0.20), 0.25, '#05080c', 0.10, 1.3),
        (9, 0.98, (0.45, 0.75), 0.24, '#05070a', 0.05, 3.4),
    ]
    fog_col = hexlin('#1a2230')
    for li, (n, by, hr, wr, colh, fog, amp) in enumerate(specs):
        if li == 2:
            a1, h1 = pine_layer(He, We, 4, by, hr, wr, seed + 30 + li, xspan=(0.25, 0.42))
            a2, h2 = pine_layer(He, We, 4, by, hr, wr, seed + 40 + li, xspan=(0.86, 1.02))
            a = np.maximum(a1, a2)
            rh = np.where(a1 >= a2, h1, h2)
        else:
            a, rh = pine_layer(He, We, n, by, hr, wr, seed + 30 + li)
        gl = by + 0.035 * np.sin(xs * 5.3 + seed + 30 + li) + 0.02 * np.sin(xs * 13.1 + 2 * (seed + 30 + li))
        ground = smoothstep(gl - 0.004, gl + 0.004, ys) if li < 2 else smoothstep(by - 0.01, by + 0.01, ys) * np.ones_like(xs)
        a = np.maximum(a, ground)
        tex = fbm(He, We, base=50, octaves=3, seed=seed + 50 + li)
        col = hexlin(colh) * (0.85 + 0.3 * tex[..., None])
        # moon rim light on upper branches, warm window spill on the nearest trees
        rim = (1 - rh) * 0.25
        col = col + hexlin('#4a5d7c') * rim[..., None] * (0.12 if li < 2 else 0.05)
        if li == 2:
            spill = smoothstep(0.45, 0.95, ys) * np.ones_like(xs)
            col = col + hexlin('#6a3d1a') * (spill * 0.10)[..., None]
        col = col * (1 - fog) + fog_col * fog
        layers.append(dict(rgb=col.astype(np.float32), a=a.astype(np.float32), relh=rh.astype(np.float32),
                           amp=amp * S, li=li))
    # rain layers ---------------------------------------------------------
    rain = []
    rspecs = [  # n, length, width, blur, opacity, cycles(y), cycles(x)
        (2200, 18 * S, 1, 0.7 * S, 0.10, 330, 14),
        (1100, 30 * S, 1, 0.9 * S, 0.16, 460, 20),
        (380, 50 * S, 1, 1.2 * S, 0.24, 620, 26),
        (90, 85 * S, 2, 2.0 * S, 0.24, 800, 34),
    ]
    for i, (n, l, wdt, bl, op, cy, cx) in enumerate(rspecs):
        slant = (cx * We) / (cy * He)
        t = rain_texture(He, We, n, l, wdt, slant, seed + 70 + i, bl)
        t = t / (t.max() + 1e-6)
        rain.append(dict(tex=t.astype(np.float32), op=op, cy=cy, cx=cx))
    # rain lighting: sky backlight + warm spill from the room near the bottom of the glass
    spill = sum(np.exp(-((xs - lx) / 0.10) ** 2 - ((ys - 0.68) / 0.22) ** 2) for lx in (0.452, 0.842))
    spill = spill + 0.6 * np.exp(-((xs - 0.30) / 0.08) ** 2 - ((ys - 0.85) / 0.15) ** 2)
    rl = hexlin('#7d8aa3')[None, None] * (0.12 + 0.30 * halo[..., None]) + \
        hexlin('#ffb070')[None, None] * (spill * 0.35)[..., None]
    # drifting rain sheets / mist (period = exterior width, 1 cycle per loop)
    sheet = fft_noise(He, We, beta=3.0, seed=seed + 90, aniso=(1.0, 0.6))
    sheet = smoothstep(-0.5, 2.0, sheet)
    return dict(static=img.astype(np.float32), layers=layers, rain=rain, rain_light=rl.astype(np.float32),
                sheet=sheet.astype(np.float32), He=He, We=We)


def render_exterior(ext, t, L):
    """Exterior at half resolution for time t (seconds) in a loop of length L."""
    He, We = ext['He'], ext['We']
    img = ext['static'].copy()
    phase = t / L
    gx = np.arange(We, dtype=np.float32)[None, :]
    gy = np.arange(He, dtype=np.float32)[:, None]
    for lay in ext['layers']:
        # wind: slow swell + travelling gusts, integer cycles per loop
        w = (0.6 * np.sin(TAU * (3 * phase) + 0.4) + 0.4 * np.sin(TAU * (7 * phase) - gx / We * 2.0 + 1.3)
             + 0.25 * np.sin(TAU * (17 * phase) - gx / We * 5.0))
        dx = lay['amp'] * w * (1 - lay['relh']) ** 1.5
        mapx = (gx - dx).astype(np.float32)
        mapy = np.broadcast_to(gy, (He, We)).astype(np.float32)
        a = cv2.remap(lay['a'], mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rgb = cv2.remap(lay['rgb'], mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        img = img * (1 - a[..., None]) + rgb * a[..., None]
    # rain sheets drift
    sh = np.roll(ext['sheet'], int(round(phase * We)) % We, axis=1)
    sh = np.roll(sh, int(round(phase * 2 * He)) % He, axis=0)
    img = img * (1 - 0.18 * sh[..., None]) + hexlin('#2a3344') * (0.18 * sh)[..., None]
    rain_sum = np.zeros((He, We), np.float32)
    for r in ext['rain']:
        oy = int(round(phase * r['cy'] * He)) % He
        ox = int(round(phase * r['cx'] * We)) % We
        rain_sum += np.roll(np.roll(r['tex'], oy, axis=0), ox, axis=1) * r['op']
    img = img + ext['rain_light'] * rain_sum[..., None]
    return img
