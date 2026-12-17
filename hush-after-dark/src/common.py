"""Shared helpers: noise, colour, geometry, timing for the Hush After Dark renderer."""
import numpy as np
import cv2

TAU = 2.0 * np.pi


def srgb_to_lin(c):
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def hexlin(h):
    h = h.lstrip('#')
    return srgb_to_lin([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def fft_noise(h, w, beta=2.0, seed=0, fmin=0.0, fmax=0.5, aniso=(1.0, 1.0)):
    """Tileable (periodic in x and y) fractal noise, zero mean / unit std."""
    rng = np.random.default_rng(seed)
    wn = rng.standard_normal((h, w)).astype(np.float32)
    F = np.fft.rfft2(wn)
    fy = np.fft.fftfreq(h)[:, None] * aniso[0]
    fx = np.fft.rfftfreq(w)[None, :] * aniso[1]
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1.0
    amp = f ** (-beta / 2.0)
    amp[(f < fmin) | (f > fmax)] = 0.0
    amp[0, 0] = 0.0
    n = np.fft.irfft2(F * amp, s=(h, w)).astype(np.float32)
    n -= n.mean()
    n /= (n.std() + 1e-8)
    return n


def fbm(h, w, base=8, octaves=6, seed=0, persistence=0.5, stretch=(1.0, 1.0)):
    """Non periodic value-noise fBm built from bicubic-upsampled random grids. Range ~[-1,1]."""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        gy = max(2, int(base * (2 ** o) / stretch[0]))
        gx = max(2, int(base * (2 ** o) * w / h / stretch[1]))
        g = rng.uniform(-1, 1, (gy + 3, gx + 3)).astype(np.float32)
        up = cv2.resize(g, (w + int(w / gx * 3), h + int(h / gy * 3)), interpolation=cv2.INTER_CUBIC)
        oy = rng.integers(0, max(1, up.shape[0] - h))
        ox = rng.integers(0, max(1, up.shape[1] - w))
        out += amp * up[oy:oy + h, ox:ox + w]
        total += amp
        amp *= persistence
    return out / total


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def blur(img, sigma):
    if sigma <= 0:
        return img
    k = int(sigma * 3) * 2 + 1
    return cv2.GaussianBlur(img, (k, k), sigma, borderType=cv2.BORDER_REFLECT)


def fast_blur(img, sigma):
    """Large blur via down/up sampling (for glows and soft light)."""
    if sigma < 6:
        return blur(img, sigma)
    f = int(min(8, max(2, sigma // 4)))
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    small = blur(small, sigma / f)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def poly_mask(h, w, pts, aa=True):
    """pts in pixel coords (float). Anti-aliased filled polygon mask, float32 0..1."""
    m = np.zeros((h, w), np.uint8)
    p = np.round(np.asarray(pts, np.float64) * 16).astype(np.int32)
    cv2.fillPoly(m, [p], 255, lineType=cv2.LINE_AA if aa else cv2.LINE_8, shift=4)
    return m.astype(np.float32) / 255.0


def ellipse_mask(h, w, cx, cy, rx, ry, angle=0.0):
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (int(round(cx * 16)), int(round(cy * 16))), (int(round(rx * 16)), int(round(ry * 16))),
                angle, 0, 360, 255, -1, lineType=cv2.LINE_AA, shift=4)
    return m.astype(np.float32) / 255.0


def rect_mask(h, w, x0, y0, x1, y1, soft=0.0):
    ys = np.arange(h, dtype=np.float32)[:, None] + 0.5
    xs = np.arange(w, dtype=np.float32)[None, :] + 0.5
    s = max(soft, 0.5)
    mx = np.clip((xs - x0) / s + 0.5, 0, 1) * np.clip((x1 - xs) / s + 0.5, 0, 1)
    my = np.clip((ys - y0) / s + 0.5, 0, 1) * np.clip((y1 - ys) / s + 0.5, 0, 1)
    return (mx * my).astype(np.float32)


def rounded_rect_mask(h, w, x0, y0, x1, y1, r):
    ys = np.arange(h, dtype=np.float32)[:, None] + 0.5
    xs = np.arange(w, dtype=np.float32)[None, :] + 0.5
    cx = np.clip(xs, x0 + r, x1 - r)
    cy = np.clip(ys, y0 + r, y1 - r)
    d = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2) - r
    inside = (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
    d = np.where(inside, d, np.maximum(d, 0.5))
    return np.clip(0.5 - d, 0, 1).astype(np.float32)


def periodic(t, L, harmonics, seed):
    """Smooth random periodic signal of period L: sum of sines with integer cycle counts.
    harmonics: list of (cycles_per_loop, amplitude)."""
    rng = np.random.default_rng(seed)
    v = 0.0
    for k, a in harmonics:
        v = v + a * np.sin(TAU * k * t / L + rng.uniform(0, TAU))
    return v


def aces(x):
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0, 1)


def lin_to_srgb8(x):
    x = np.clip(x, 0, 1)
    y = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return (y * 255 + 0.5).astype(np.uint8)
