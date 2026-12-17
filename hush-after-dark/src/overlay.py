"""Branding overlays: title card (0-5 s) and a silent animated Subscribe + bell (15-20 s)."""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = os.path.join(HERE, '..', 'fonts', 'CormorantGaramond-VF.ttf')
FONT_I = os.path.join(HERE, '..', 'fonts', 'CormorantGaramond-Italic-VF.ttf')
SANS = os.path.join(HERE, '..', 'fonts', 'DejaVuSans-Bold.ttf')


def _font(path, size, weight=None):
    try:
        f = ImageFont.truetype(path, size)
        if weight:
            try:
                f.set_variation_by_name(weight)
            except Exception:
                pass
        return f
    except Exception:
        return ImageFont.load_default(size)


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def spaced_text(draw, xy, text, font, fill, spacing, anchor_center=True):
    widths = [draw.textlength(c, font=font) for c in text]
    total = sum(widths) + spacing * (len(text) - 1)
    x, y = xy
    if anchor_center:
        x -= total / 2
    for c, w in zip(text, widths):
        draw.text((x, y), c, font=font, fill=fill, anchor='ls')
        x += w + spacing
    return total


class Overlay:
    def __init__(self, W, H, title='Hush After Dark', subtitle='rain  ·  fireplace  ·  deep sleep'):
        self.W, self.H = W, H
        s = H / 1080.0
        self.s = s
        # title card (rendered once, faded per frame)
        img = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        f1 = _font(FONT, int(96 * s), 'Light')
        f2 = _font(FONT_I, int(34 * s), 'Regular')
        cy = int(H * 0.47)
        tw = spaced_text(d, (W / 2, cy), title, f1, (255, 255, 255, 255), 6 * s)
        lw = tw * 0.32
        d.line([(W / 2 - lw / 2, cy + 34 * s), (W / 2 + lw / 2, cy + 34 * s)], fill=(255, 255, 255, 170), width=max(1, int(1.2 * s)))
        spaced_text(d, (W / 2, cy + 86 * s), subtitle, f2, (235, 230, 222, 220), 3 * s)
        a = np.asarray(img).astype(np.float32) / 255.0
        sh = img.split()[3].filter(ImageFilter.GaussianBlur(14 * s))
        self.title_rgb = a[..., :3]
        self.title_a = a[..., 3]
        self.title_shadow = np.asarray(sh).astype(np.float32) / 255.0 * 0.55
        ys, xs = np.nonzero(self.title_shadow > 0.002)
        self.tb = (max(0, xs.min() - 4), max(0, ys.min() - 4), min(W, xs.max() + 5), min(H, ys.max() + 5))
        self.fbtn = _font(SANS, int(30 * s))

    # -------------------------------------------------------------- title 0..5 s
    def title_alpha(self, t):
        if t >= 5.0:
            return 0.0
        return float(ease(t / 1.4) * (1 - ease((t - 3.7) / 1.25)))

    # -------------------------------------------------------------- subscribe 15..20 s
    def _widget(self, t):
        """Draw the subscribe widget at time t (seconds since 15 s). Returns RGBA image of a local box."""
        s = self.s
        SS = 3  # supersampling for clean edges
        bw, bh = int(560 * s), int(200 * s)
        img = Image.new('RGBA', (bw * SS, bh * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        k = SS * s
        # timeline
        clicked_sub = t >= 1.6
        clicked_bell = t >= 2.6
        press_sub = 1.45 <= t < 1.65
        press_bell = 2.45 <= t < 2.65
        # button
        bx, by, bwid, bht = 20 * k, 92 * k, 300 * k, 76 * k
        if press_sub:
            bx += 6 * k; by += 3 * k; bwid -= 12 * k; bht -= 6 * k
        col = (204, 0, 0, 255) if not clicked_sub else (88, 88, 88, 255)
        d.rounded_rectangle([bx, by, bx + bwid, by + bht], radius=bht / 2, fill=col)
        label = 'SUBSCRIBE' if not clicked_sub else 'SUBSCRIBED'
        f = _font(SANS, int(30 * k))
        d.text((bx + bwid / 2, by + bht / 2 + 1 * k), label, font=f, fill=(255, 255, 255, 255), anchor='mm')
        # bell
        cx, cy = 400 * k, 130 * k
        if press_bell:
            cx += 1 * k
        ang = 0.0
        if clicked_bell:
            tt = t - 2.6
            ang = 22 * np.sin(tt * 26) * np.exp(-tt * 3.0)
        bell = Image.new('RGBA', (int(120 * k), int(120 * k)), (0, 0, 0, 0))
        bd = ImageDraw.Draw(bell)
        c0 = 60 * k
        fill = (255, 255, 255, 255) if clicked_bell else None
        wline = int(6 * k)
        body = [(c0 - 30 * k, c0 + 22 * k), (c0 - 26 * k, c0 + 14 * k), (c0 - 24 * k, c0 - 8 * k), (c0 - 18 * k, c0 - 24 * k),
                (c0, c0 - 32 * k), (c0 + 18 * k, c0 - 24 * k), (c0 + 24 * k, c0 - 8 * k), (c0 + 26 * k, c0 + 14 * k),
                (c0 + 30 * k, c0 + 22 * k)]
        if fill:
            bd.polygon(body, fill=fill)
        bd.line(body + [body[0]], fill=(255, 255, 255, 255), width=wline, joint='curve')
        bd.ellipse([c0 - 9 * k, c0 + 26 * k, c0 + 9 * k, c0 + 40 * k], fill=(255, 255, 255, 255))
        bd.ellipse([c0 - 5 * k, c0 - 42 * k, c0 + 5 * k, c0 - 32 * k], fill=(255, 255, 255, 255))
        bell = bell.rotate(ang, resample=Image.BICUBIC, center=(c0, c0 - 36 * k))
        img.alpha_composite(bell, (int(cx - c0), int(cy - c0)))
        if clicked_bell and t - 2.6 < 0.9:   # little "ring" strokes
            tt = t - 2.6
            a = int(255 * (1 - tt / 0.9))
            for sgn in (-1, 1):
                for r in (48, 62):
                    x0 = cx + sgn * r * k * 0.9
                    d.arc([cx - r * k, cy - r * k - 8 * k, cx + r * k, cy + r * k - 8 * k],
                          start=(-40 if sgn > 0 else 180 + 10), end=(-10 if sgn > 0 else 180 + 40),
                          fill=(255, 255, 255, a), width=int(4 * k))
        # cursor path: enters from the right, clicks Subscribe, then the bell, then leaves
        pts = [(0.4, (620, 260)), (1.4, (200, 140)), (1.8, (200, 140)), (2.4, (410, 150)), (2.9, (410, 150)), (3.6, (640, 260))]
        cp = None
        for (ta, pa), (tb, pb) in zip(pts[:-1], pts[1:]):
            if ta <= t <= tb:
                e = ease((t - ta) / (tb - ta))
                cp = (pa[0] + (pb[0] - pa[0]) * e, pa[1] + (pb[1] - pa[1]) * e)
        if cp is not None:
            px, py = cp[0] * k, cp[1] * k
            sc = 0.85 if (press_sub or press_bell) else 1.0
            arrow = [(0, 0), (0, 46), (11, 35), (19, 54), (27, 50), (19, 32), (34, 32)]
            arrow = [(px + x * k * sc, py + y * k * sc) for x, y in arrow]
            d.polygon(arrow, fill=(255, 255, 255, 255), outline=(20, 20, 20, 255))
            d.line(arrow + [arrow[0]], fill=(25, 25, 25, 255), width=int(2.2 * k))
        img = img.resize((bw, bh), Image.LANCZOS)
        return img

    def widget_alpha(self, t):
        if t < 15.0 or t >= 20.0:
            return 0.0
        return float(ease((t - 15.0) / 0.5) * (1 - ease((t - 19.2) / 0.8)))

    # -------------------------------------------------------------- apply
    def apply(self, frame, t):
        """frame: uint8 HxWx3 (modified copy returned)."""
        a_t = self.title_alpha(t)
        a_w = self.widget_alpha(t)
        if a_t <= 0 and a_w <= 0:
            return frame
        out = frame.astype(np.float32) / 255.0
        if a_t > 0:
            x0, y0, x1, y1 = self.tb
            reg = out[y0:y1, x0:x1]
            sh = self.title_shadow[y0:y1, x0:x1, None] * a_t
            reg = reg * (1 - sh)
            a = self.title_a[y0:y1, x0:x1, None] * a_t
            # slow rise while fading in
            reg = reg * (1 - a) + self.title_rgb[y0:y1, x0:x1] * a
            out[y0:y1, x0:x1] = reg
        if a_w > 0:
            w = self._widget(t - 15.0)
            arr = np.asarray(w).astype(np.float32) / 255.0
            s = self.s
            rise = (1 - ease((t - 15.0) / 0.5)) * 30 * s
            x0, y0 = int(48 * s), int(self.H - 48 * s - arr.shape[0] + rise)
            x1, y1 = x0 + arr.shape[1], min(self.H, y0 + arr.shape[0])
            arr = arr[:y1 - y0]
            a = arr[..., 3:4] * a_w
            # soft shadow for legibility
            out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - a) + arr[..., :3] * a
        return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
