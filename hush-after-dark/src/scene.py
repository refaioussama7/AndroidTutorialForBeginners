"""Builds every static layer of the scene once (geometry, materials, light maps, exterior plates).

The room is modelled as simple 3D primitives (planes and boxes) seen through a pinhole camera.
Each pixel gets world position, normal, albedo and roughness; lighting is then computed per light
(lamps, candles, moonlight, two fire lights) so the fire can re-light the room every frame.
"""
import numpy as np
import cv2
from scipy.spatial import cKDTree
from common import (fft_noise, fbm, smoothstep, blur, fast_blur, poly_mask, ellipse_mask,
                    rounded_rect_mask, hexlin)

# ---------------------------------------------------------------- camera / room constants
F = 0.9            # focal length in units of image height (~89 deg horizontal FOV, wide angle)
VPX, VPY = 0.56, 0.46   # principal point (fraction of width / height)
HC = 1.30          # camera height above floor (m)
FLOOR_Y = 0.80     # screen y of wall/floor junction
ZW = F * HC / (FLOOR_Y - VPY)          # distance to back wall
CEIL = (VPY - 0.065) * ZW / F           # ceiling height above camera
WIN_X0, WIN_X1, WIN_Y0, WIN_Y1 = 0.285, 0.99, 0.065, 0.80
N_PANES = 4
FB = dict(x0=0.065, x1=0.205, y0=0.585, y1=0.80)        # firebox opening (screen fractions)
FIRE_POS = np.array([-2.89, -1.07 + 0.05, ZW - 0.18])   # world position of fire light


class Cam:
    def __init__(self, W, H):
        self.W, self.H = W, H
        xs = (np.arange(W, dtype=np.float32) + 0.5 - VPX * W) / H
        ys = (np.arange(H, dtype=np.float32) + 0.5 - VPY * H) / H
        self.u, self.v = np.meshgrid(xs, ys)

    def proj(self, P):
        P = np.asarray(P, np.float64)
        x = VPX * self.W + F * P[..., 0] / P[..., 2] * self.H
        y = VPY * self.H - F * P[..., 1] / P[..., 2] * self.H
        return np.stack([x, y], -1)

    def sx(self, fx):
        return fx * self.W

    def sy(self, fy):
        return fy * self.H

    def plane_pos(self, n, c, sl=(slice(None), slice(None))):
        """World positions where camera rays hit plane n.P = c (for the pixels in slice)."""
        u, v = self.u[sl], self.v[sl]
        d = np.stack([u, -v, np.full_like(u, F)], -1)
        den = d @ np.asarray(n, np.float32)
        den = np.where(np.abs(den) < 1e-6, 1e-6, den)
        t = c / den
        return d * t[..., None]


class Canvas:
    """G-buffer the static geometry is painted into (painter's algorithm, back to front)."""

    def __init__(self, cam):
        H, W = cam.H, cam.W
        self.cam = cam
        self.alb = np.zeros((H, W, 3), np.float32)
        self.nrm = np.zeros((H, W, 3), np.float32)
        self.nrm[..., 2] = -1
        self.pos = np.zeros((H, W, 3), np.float32)
        self.pos[..., 2] = ZW
        self.alpha = np.zeros((H, W), np.float32)
        self.emis = np.zeros((H, W, 3), np.float32)
        self.gloss = np.zeros((H, W), np.float32)
        self.sid = np.zeros((H, W), np.uint8)
        self.ao_extra = np.ones((H, W), np.float32)

    def paint(self, mask, alb, nrm, pos, sid, gloss=0.0, emis=None):
        m = mask[..., None]
        self.alb = self.alb * (1 - m) + alb * m
        nn = np.broadcast_to(np.asarray(nrm, np.float32), self.nrm.shape)
        self.nrm = self.nrm * (1 - m) + nn * m
        self.pos = self.pos * (1 - m) + pos * m
        self.alpha = np.maximum(self.alpha * (1 - mask) + mask, self.alpha)
        g = np.broadcast_to(np.asarray(gloss, np.float32), mask.shape)
        self.gloss = self.gloss * (1 - mask) + g * mask
        if emis is not None:
            self.emis = self.emis * (1 - m) + emis * m
        else:
            self.emis = self.emis * (1 - m)
        self.sid = np.where(mask > 0.5, np.uint8(sid), self.sid)


def tex_sample(tex, U, V, scale_u, scale_v):
    """Sample a periodic texture with world coordinates (wraps)."""
    th, tw = tex.shape[:2]
    mx = (U * scale_u) % tw
    my = (V * scale_v) % th
    return cv2.remap(tex, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_WRAP)


def normalize(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)


def bump_normal(base_n, height, strength):
    """Perturb a normal field by the screen-space gradient of a height map."""
    gy, gx = np.gradient(height)
    n = base_n.copy()
    n[..., 0] = n[..., 0] - gx * strength
    n[..., 1] = n[..., 1] + gy * strength
    return normalize(n)


# ---------------------------------------------------------------- materials
def wood_tex(n=1024, seed=1, ring=40.0):
    """Periodic wood grain texture (rows = along grain)."""
    a = fft_noise(n // 4, n, beta=3.2, seed=seed, aniso=(1.0, 0.08))
    a = cv2.resize(a, (n, n), interpolation=cv2.INTER_CUBIC)
    b = fft_noise(n, n, beta=1.2, seed=seed + 1, aniso=(1.0, 0.03))
    g = 0.5 + 0.5 * np.sin(a * ring * 0.15 + b * 0.6)
    fine = fft_noise(n, n, beta=0.8, seed=seed + 2, aniso=(1.0, 0.02))
    return (0.65 * g + 0.2 * smoothstep(-1, 1, fine) + 0.15 * smoothstep(-2, 2, a)).astype(np.float32)


def build_scene(W, H, seed=7, log=print):
    cam = Cam(W, H)
    cv_ = Canvas(cam)
    u, v = cam.u, cam.v
    rng = np.random.default_rng(seed)
    S = H / 1080.0
    wtex = wood_tex(1024, seed=3)
    wtex2 = wood_tex(1024, seed=11)

    # ------------------------------------------------ ceiling (wood planks + beams)
    yc = int(np.ceil(cam.sy(WIN_Y0))) + 2
    m = np.zeros((H, W), np.float32)
    m[:yc] = 1
    P = cam.plane_pos((0, 1, 0), CEIL)
    P[..., 2] = np.clip(P[..., 2], 0.1, ZW)
    plank = np.floor(P[..., 0] / 0.16)
    g = tex_sample(wtex2, P[..., 2] + plank * 3.1, P[..., 0], 220, 1024 / 0.16 / 7)
    seam = smoothstep(0.0, 0.012, np.abs((P[..., 0] / 0.16) % 1 - 0.5) - 0.48)
    col = (hexlin('#6b4a32') * (0.75 + 0.35 * g[..., None])) * (1 - 0.5 * seam[..., None])
    nrm = np.array([0, -1, 0], np.float32)
    cv_.paint(m, col, nrm, P, sid=6)

    # ------------------------------------------------ back wall: wood panelling
    m = np.zeros((H, W), np.float32)
    m[yc - 2:int(cam.sy(FLOOR_Y)) + 2] = 1
    P = cam.plane_pos((0, 0, 1), ZW)
    board = np.floor(P[..., 0] / 0.14)
    g = tex_sample(wtex, P[..., 1] + board * 2.3, P[..., 0], 300, 1024 / 0.14 / 5)
    seam = 1 - smoothstep(0.0, 0.02, np.abs((P[..., 0] / 0.14) % 1 - 0.5) - 0.47) * 0.0
    groove = smoothstep(0.47, 0.5, np.abs((P[..., 0] / 0.14) % 1 - 0.5))
    col = hexlin('#5a3c27') * (0.7 + 0.45 * g[..., None]) * (1 - 0.55 * groove[..., None])
    cv_.paint(m, col, (0, 0, -1), P, sid=1)

    # ------------------------------------------------ window panes (holes) and frames
    wx0, wx1, wy0, wy1 = cam.sx(WIN_X0), cam.sx(WIN_X1), cam.sy(WIN_Y0), cam.sy(WIN_Y1)
    pane_mask = np.zeros((H, W), np.float32)
    bar = 7.0 * S
    xs_m = np.linspace(wx0, wx1, N_PANES + 1)
    for i in range(N_PANES):
        a = xs_m[i] + (bar if i == 0 else bar / 2)
        b = xs_m[i + 1] - (bar if i == N_PANES - 1 else bar / 2)
        pane_mask = np.maximum(pane_mask, rounded_rect_mask(H, W, a, wy0 + bar, b, wy1 - bar * 0.6, 1.0))
    frame_mask = np.clip(rounded_rect_mask(H, W, wx0 - 3 * S, wy0 - 2 * S, wx1 + 3 * S, wy1, 1) - pane_mask, 0, 1)
    P = cam.plane_pos((0, 0, 1), ZW - 0.03)
    fn = fbm(H, W, base=40, octaves=3, seed=5)
    col = hexlin('#1d1a18') * (1 + 0.15 * fn[..., None])
    cv_.paint(frame_mask, col, (0, 0, -1), P, sid=17, gloss=0.5)
    # cut the panes out of the opaque layer
    cv_.alpha = cv_.alpha * (1 - pane_mask)

    # ------------------------------------------------ chimney (fieldstone)
    cx0, cx1 = cam.sx(0.015), cam.sx(0.255)
    m = rounded_rect_mask(H, W, cx0, -10, cx1, cam.sy(FLOOR_Y) + 1, 1.0)
    P = cam.plane_pos((0, 0, 1), ZW - 0.02)
    bx0, bx1 = int(cx0) - 2, int(cx1) + 3
    sub = (slice(0, H), slice(bx0, bx1))
    # stones: jittered grid of seeds, Voronoi with horizontal bias -> stacked stones look
    pts = []
    sh, sw = 0.13, 0.26
    for yy in np.arange(-1.6, 1.8, sh):
        off = rng.uniform(0, sw)
        for xx in np.arange(-4.2, -1.6, sw):
            pts.append([xx + off + rng.uniform(-0.08, 0.08), yy + rng.uniform(-0.04, 0.04)])
    pts = np.array(pts)
    tree = cKDTree(pts * [1.0, 1.7])
    Pq = np.stack([P[sub][..., 0].ravel(), P[sub][..., 1].ravel() * 1.7], -1)
    d, idx = tree.query(Pq, k=2)
    d1 = d[:, 0].reshape(H, bx1 - bx0)
    d2 = d[:, 1].reshape(H, bx1 - bx0)
    cell = idx[:, 0].reshape(H, bx1 - bx0)
    edge = d2 - d1
    mortar = 1 - smoothstep(0.006, 0.018, edge)
    bevel = smoothstep(0.0, 0.09, edge)
    stone_tone = rng.uniform(0.6, 1.0, len(pts))[cell]
    stone_hue = rng.uniform(0, 1, len(pts))[cell]
    sn = fbm(H, bx1 - bx0, base=30, octaves=5, seed=9)
    base_a = hexlin('#7d7468')
    base_b = hexlin('#8a7058')
    scol = (base_a[None, None] * (1 - stone_hue[..., None]) + base_b[None, None] * stone_hue[..., None])
    scol = scol * (stone_tone[..., None] * (0.8 + 0.35 * sn[..., None]))
    scol = scol * (1 - mortar[..., None] * 0.6) * 0.8
    full = np.zeros((H, W, 3), np.float32)
    full[sub] = scol
    hgt = np.zeros((H, W), np.float32)
    hgt[sub] = bevel * 6.0 + sn * 1.5
    nrm = bump_normal(np.broadcast_to(np.array([0, 0, -1], np.float32), (H, W, 3)).copy(), hgt, 0.3)
    cv_.paint(m, full, nrm, P, sid=2)

    # firebox opening (soot interior, back bricks) ------------------------------------
    fx0, fx1, fy0, fy1 = cam.sx(FB['x0']), cam.sx(FB['x1']), cam.sy(FB['y0']), cam.sy(FB['y1'])
    fb_mask = rounded_rect_mask(H, W, fx0, fy0, fx1, fy1 + 2, 3 * S)
    P = cam.plane_pos((0, 0, 1), ZW + 0.45)
    brick = (np.abs(((P[..., 1] / 0.075) % 1) - 0.5) > 0.44) | \
            (np.abs(((P[..., 0] / 0.22 + 0.5 * (np.floor(P[..., 1] / 0.075) % 2)) % 1) - 0.5) > 0.46)
    soot = fbm(H, W, base=20, octaves=4, seed=21)
    col = hexlin('#2a1a14') * (0.55 + 0.25 * soot[..., None]) * (1 - 0.5 * brick[..., None])
    cv_.paint(fb_mask, col, (0, 0, -1), P, sid=18)
    # lintel shadow inside the opening (top darker)
    yy = (np.arange(H, dtype=np.float32)[:, None] - fy0) / (fy1 - fy0)
    cv_.ao_extra *= 1 - fb_mask * (0.6 * (1 - smoothstep(0.0, 0.55, yy)))

    # mantel (rough-hewn beam) --------------------------------------------------------
    mt = dict(x0=-3.86, x1=-1.93, y0=-0.155, y1=-0.075, z0=ZW - 0.24, z1=ZW)
    draw_box(cv_, mt, wtex, sid=3, color='#4b2f1e', grain_scale=(160, 30), gloss=0.15)

    # hearth slab ---------------------------------------------------------------------
    hs = dict(x0=-3.78, x1=-1.98, y0=-HC, y1=-HC + 0.09, z0=ZW - 0.52, z1=ZW)
    draw_box(cv_, hs, None, sid=4, color='#5e5850', stone=True, gloss=0.25)

    # ------------------------------------------------ floor (wide oak planks, glossy)
    fy = int(cam.sy(FLOOR_Y)) - 2
    m = np.zeros((H, W), np.float32)
    m[fy:] = 1
    m *= 1 - np.clip(cv_.alpha * (cv_.sid == 4), 0, 1)   # keep hearth
    P = cam.plane_pos((0, 1, 0), -HC)
    pw = 0.19
    pidx = np.floor(P[..., 0] / pw)
    joint_off = (np.sin(pidx * 12.9898) * 43758.5453) % 1.0 * 2.4
    zz = P[..., 2] + joint_off
    seg = np.floor(zz / 1.2)
    g = tex_sample(wtex, zz, P[..., 0] + 0.37 * seg, 260, 1024 / pw / 4.0)
    tone = 0.82 + 0.3 * (((np.sin((pidx * 7.0 + seg * 3.0) * 78.233) * 9437.1) % 1.0))
    seam_x = smoothstep(0.475, 0.5, np.abs((P[..., 0] / pw) % 1 - 0.5))
    seam_z = smoothstep(0.494, 0.5, np.abs((zz / 1.2) % 1 - 0.5))
    seam = np.maximum(seam_x, seam_z)
    col = hexlin('#6e4a2f') * tone[..., None] * (0.72 + 0.45 * g[..., None]) * (1 - 0.6 * seam[..., None])
    floor_mask = m.copy()
    cv_.paint(m, col, (0, 1, 0), P, sid=5, gloss=0.55 * (1 - seam))
    # repaint hearth on top (it sits on the floor)
    draw_box(cv_, hs, None, sid=4, color='#5e5850', stone=True, gloss=0.25)

    # ------------------------------------------------ rug in front of fire (sheepskin)
    rc = np.array([-2.00, -HC + 0.005, ZW - 1.05])
    ang = np.linspace(0, 2 * np.pi, 200)
    rr = 1 + 0.07 * np.sin(ang * 5 + 1) + 0.04 * np.sin(ang * 11)
    ring = np.stack([rc[0] + 0.80 * rr * np.cos(ang), np.full_like(ang, rc[1]), rc[2] + 0.55 * rr * np.sin(ang)], -1)
    pts2 = cam.proj(ring)
    m = poly_mask(H, W, pts2)
    fluff = fbm(H, W, base=60, octaves=4, seed=33)
    m = np.clip(m * (1 + 0.6 * fluff) - 0.05, 0, 1)
    m = blur(m, 1.2 * S)
    P = cam.plane_pos((0, 1, 0), rc[1])
    col = hexlin('#d8cdbb') * (0.75 + 0.3 * fluff[..., None])
    hgt = fluff * 4
    nrm = bump_normal(np.broadcast_to(np.array([0, 1, 0], np.float32), (H, W, 3)).copy(), hgt, 0.5)
    cv_.paint(m, col, nrm, P, sid=16)
    rug_mask = m

    # ------------------------------------------------ nightstands + lamps + mug
    NS_L = dict(x0=-1.12, x1=-0.46, y0=-HC, y1=-HC + 0.60, z0=ZW - 0.50, z1=ZW - 0.03)
    NS_R = dict(x0=1.70, x1=2.36, y0=-HC, y1=-HC + 0.60, z0=ZW - 0.50, z1=ZW - 0.03)
    for ns in (NS_L, NS_R):
        draw_box(cv_, ns, wtex2, sid=12, color='#3d2717', grain_scale=(200, 40), gloss=0.35, drawer=True)
    lamps = []
    for lx in (-0.80, 2.03):
        lz = ZW - 0.27
        lamp = draw_lamp(cv_, lx, -HC + 0.60, lz)
        lamps.append(lamp)
    mug = draw_mug(cv_, -0.58, -HC + 0.60, ZW - 0.20)

    # ------------------------------------------------ bed: headboard, base, duvet, pillows
    hb = dict(x0=-0.42, x1=1.64, y0=-HC, y1=-0.22, z0=ZW - 0.12, z1=ZW - 0.02)
    draw_headboard(cv_, hb)
    bed = dict(x0=-0.40, x1=1.62, ytop=-HC + 0.56, z0=ZW - 2.30, z1=ZW - 0.12)
    draw_bed(cv_, bed, rng)

    # ------------------------------------------------ candles (bodies; flames animate)
    candles = []
    for (cx, cy, cz, ch, cr) in [(-3.62, -0.075, ZW - 0.11, 0.16, 0.040), (-3.47, -0.075, ZW - 0.13, 0.11, 0.036),
                                 (-2.17, -0.075, ZW - 0.12, 0.20, 0.042),
                                 (-2.15, -HC + 0.09, ZW - 0.30, 0.24, 0.05), (-2.33, -HC + 0.09, ZW - 0.36, 0.15, 0.045),
                                 (-1.62, -HC, ZW - 0.42, 0.20, 0.05), (-1.43, -HC, ZW - 0.33, 0.13, 0.045)]:
        candles.append(draw_candle(cv_, cx, cy, cz, ch, cr))

    # ------------------------------------------------ lighting
    log('  lighting...')
    pos, nrm, alb = cv_.pos, normalize(cv_.nrm), cv_.alb
    amb = np.full((H, W, 3), 1.0, np.float32) * hexlin('#2b2420') * 0.06
    light = amb.copy()
    lamp_col = hexlin('#ffb466')
    for lp in lamps:
        light += point_light(pos, nrm, lp['bulb'], 1.1, lamp_col, shade=lp, gloss=cv_.gloss)
    cand_col = hexlin('#ff9a3c')
    for c in candles:
        light += point_light(pos, nrm, c['flame'], 0.03, cand_col)
    moon_dir = normalize(np.array([0.25, 0.55, 1.0], np.float32))
    moon = np.clip(nrm @ moon_dir, 0, 1) * window_view(pos)
    light += moon[..., None] * hexlin('#5b7aa8') * 0.07
    fire_col = hexlin('#ff7a2a')
    fL = point_light(pos, nrm, FIRE_POS + [-0.18, 0.0, 0.0], 2.2, fire_col, fire=True, gloss=cv_.gloss)
    fR = point_light(pos, nrm, FIRE_POS + [0.18, 0.06, 0.0], 2.2, fire_col, fire=True, gloss=cv_.gloss)
    # fire glow spilling onto the chimney face around the opening
    fpx = cam.proj(FIRE_POS)
    gl = np.exp(-(((cam.u - cam.u[0, int(fpx[0])]) / 0.16) ** 2 + ((cam.v - cam.v[int(fpx[1]), 0]) / 0.22) ** 2))
    gl = np.exp(-(((cam.u - cam.u[0, int(fpx[0])]) / 0.30) ** 2 + ((cam.v - cam.v[int(fpx[1]), 0]) / 0.40) ** 2))
    glow = (gl * ((cv_.sid == 2) | (cv_.sid == 3) | (cv_.sid == 1) | (cv_.sid == 6)))[..., None] * fire_col * 0.22
    fL = fL + glow
    fR = fR + glow

    # screen-space ambient occlusion from the depth buffer + extra contact shadows
    ao = ssao(pos[..., 2], cv_.sid, S) * cv_.ao_extra
    base = alb * light * ao[..., None] + cv_.emis
    fireL = alb * fL * ao[..., None]
    fireR = alb * fR * ao[..., None]

    scene = dict(
        W=W, H=H, base=base.astype(np.float32), fireL=fireL.astype(np.float32), fireR=fireR.astype(np.float32),
        alpha=np.clip(cv_.alpha, 0, 1).astype(np.float32), pane_mask=pane_mask, gloss=cv_.gloss,
        floor_mask=floor_mask * (cv_.sid == 5), rug_mask=rug_mask, sid=cv_.sid,
        lamps=[(cam.proj(l['bulb']), l['shade_px']) for l in lamps],
        candles=[dict(px=cam.proj(c['flame']), h=c['flame_h_px'], z=c['flame'][2]) for c in candles],
        mug=mug, fb=(fx0, fy0, fx1, fy1),
    )
    return scene


def cyl_normal(H, W, cx, r):
    nx = np.clip((np.arange(W, dtype=np.float32)[None, :] - cx) / r, -1, 1)
    nx = np.broadcast_to(nx, (H, W))
    return np.stack([nx, np.zeros((H, W), np.float32), -np.sqrt(np.clip(1 - nx ** 2, 0.05, 1))], -1)


# ---------------------------------------------------------------- geometry helpers
def face_paint(cv_, corners, normal, col_fn, sid, gloss=0.0, emis=None):
    cam = cv_.cam
    pts = cam.proj(np.array(corners))
    H, W = cam.H, cam.W
    m = poly_mask(H, W, pts)
    if m.max() == 0:
        return m
    n = np.asarray(normal, np.float32)
    c = float(np.dot(n, corners[0]))
    P = cam.plane_pos(n, c)
    col = col_fn(P) if callable(col_fn) else np.broadcast_to(col_fn, (H, W, 3))
    cv_.paint(m, col, n, P, sid=sid, gloss=gloss, emis=emis)
    return m


def draw_box(cv_, b, wtex, sid, color, grain_scale=(200, 40), gloss=0.2, stone=False, drawer=False):
    x0, x1, y0, y1, z0, z1 = b['x0'], b['x1'], b['y0'], b['y1'], b['z0'], b['z1']
    base = hexlin(color)
    H, W = cv_.cam.H, cv_.cam.W
    noise = fbm(H, W, base=24, octaves=5, seed=int(abs(x0 * 100)) + sid)

    def colf(axis_u, axis_v):
        def f(P):
            if wtex is not None:
                g = tex_sample(wtex, P[..., axis_u], P[..., axis_v], grain_scale[0], grain_scale[1])
                return base * (0.7 + 0.5 * g[..., None])
            if stone:
                return base * (0.85 + 0.25 * noise[..., None])
            return np.broadcast_to(base, P.shape)
        return f

    faces = []
    if y1 < 0:  # top visible (below eye)
        faces.append(([[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]], (0, 1, 0), colf(0, 2)))
    if y0 > 0:
        faces.append(([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], (0, -1, 0), colf(0, 2)))
    if x0 > 0:
        faces.append(([[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]], (-1, 0, 0), colf(2, 1)))
    if x1 < 0:
        faces.append(([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], (1, 0, 0), colf(2, 1)))
    faces.append(([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]], (0, 0, -1), colf(0, 1)))
    for corners, n, cf in faces:
        face_paint(cv_, corners, n, cf, sid, gloss)
    if drawer:
        # drawer gap line + small brass knob on the front face
        cam = cv_.cam
        ym = y0 + (y1 - y0) * 0.62
        p = cam.proj(np.array([[x0 + 0.03, ym, z0], [x1 - 0.03, ym, z0]]))
        m = np.zeros((H, W), np.uint8)
        cv2.line(m, tuple(np.int32(p[0] * 16)), tuple(np.int32(p[1] * 16)), 255, max(1, int(2 * H / 1080)), cv2.LINE_AA, 4)
        cv_.alb *= 1 - 0.7 * (m[..., None] / 255.0)
        k = cam.proj(np.array([(x0 + x1) / 2, ym + 0.08, z0]))
        km = ellipse_mask(H, W, k[0], k[1], 3.2 * H / 1080, 3.2 * H / 1080)
        cv_.alb = cv_.alb * (1 - km[..., None]) + hexlin('#b08a4a') * km[..., None]
        cv_.gloss = np.maximum(cv_.gloss, km)


def draw_lamp(cv_, x, ytop, z):
    """Ceramic base + linen drum shade. Shade is emissive (lit from inside)."""
    cam = cv_.cam
    H, W = cam.H, cam.W
    # base (ceramic gourd) – screen-space ellipses
    c = cam.proj(np.array([x, ytop + 0.12, z]))
    sc = F / z * H
    m = ellipse_mask(H, W, c[0], c[1], 0.085 * sc, 0.12 * sc)
    stem_top = cam.proj(np.array([x, ytop + 0.33, z]))
    m = np.maximum(m, poly_mask(H, W, [[c[0] - 0.012 * sc, c[1]], [c[0] + 0.012 * sc, c[1]],
                                        [stem_top[0] + 0.01 * sc, stem_top[1]], [stem_top[0] - 0.01 * sc, stem_top[1]]]))
    nrm = cyl_normal(H, W, c[0], 0.085 * sc)
    P = cam.plane_pos((0, 0, 1), z)
    cv_.paint(m, np.broadcast_to(hexlin('#c9b8a0'), (H, W, 3)), nrm, P, sid=14, gloss=0.6)
    # shade: truncated cone in screen space
    y_b, y_t = ytop + 0.30, ytop + 0.62
    rb, rt = 0.20, 0.15
    pb = cam.proj(np.array([x, y_b, z]))
    pt = cam.proj(np.array([x, y_t, z]))
    quad = [[pt[0] - rt * sc, pt[1]], [pt[0] + rt * sc, pt[1]], [pb[0] + rb * sc, pb[1]], [pb[0] - rb * sc, pb[1]]]
    sm = poly_mask(H, W, quad)
    # lower rim ellipse (we look slightly down on it)
    xx = (np.arange(W, dtype=np.float32)[None, :] - pb[0]) / (rb * sc)
    yy = (np.arange(H, dtype=np.float32)[:, None] - pb[1]) / (rb * sc * 0.18)
    rim = np.clip((1 - (xx ** 2 + yy ** 2)) * 6, 0, 1)
    sm = np.maximum(sm, rim)
    # emission: brighter at centre, linen texture, lighter bottom edge
    lin = fft_noise(256, 256, beta=0.4, seed=77)
    lin = cv2.resize(lin, (W, H))
    xc = np.abs(np.arange(W, dtype=np.float32)[None, :] - pt[0]) / (rb * sc)
    yl = np.clip((np.arange(H, dtype=np.float32)[:, None] - pt[1]) / max(1, pb[1] - pt[1]), 0, 1)
    e = (1.0 - 0.45 * xc ** 2) * (0.75 + 0.35 * yl) * (1 + 0.04 * lin)
    emis = hexlin('#ffc27a')[None, None] * (e[..., None] * 1.35)
    P = cam.plane_pos((0, 0, 1), z - rb)
    cv_.paint(sm, np.broadcast_to(hexlin('#e8dcc8'), (H, W, 3)) * 0.2, (0, 0, -1), P, sid=13,
              emis=emis.astype(np.float32))
    bx0, bx1 = int(pb[0] - rb * sc) - 2, int(pb[0] + rb * sc) + 2
    return dict(bulb=np.array([x, (y_b + y_t) / 2 - 0.03, z]), y_b=y_b, y_t=y_t, x=x, z=z,
                shade_px=(bx0, int(pt[1]), bx1, int(pb[1])))


def draw_mug(cv_, x, ytop, z):
    cam = cv_.cam
    H, W = cam.H, cam.W
    sc = F / z * H
    r, h = 0.05, 0.11
    pb = cam.proj(np.array([x, ytop, z]))
    pt = cam.proj(np.array([x, ytop + h, z]))
    m = rounded_rect_mask(H, W, pb[0] - r * sc, pt[1], pb[0] + r * sc, pb[1], 2.0 * H / 1080)
    # handle
    hm = ellipse_mask(H, W, pb[0] + r * sc * 1.15, (pt[1] + pb[1]) / 2, r * sc * 0.45, h * sc * 0.28)
    hi = ellipse_mask(H, W, pb[0] + r * sc * 1.15, (pt[1] + pb[1]) / 2, r * sc * 0.22, h * sc * 0.15)
    m = np.maximum(m, np.clip(hm - hi, 0, 1))
    nrm = cyl_normal(H, W, pb[0], r * sc)
    P = cam.plane_pos((0, 0, 1), z)
    cv_.paint(m, np.broadcast_to(hexlin('#e9e2d6'), (H, W, 3)), nrm, P, sid=15, gloss=0.7)
    # coffee surface ellipse at top
    tm = ellipse_mask(H, W, pt[0], pt[1] + 1.0 * H / 1080, r * sc * 0.92, r * sc * 0.16)
    cv_.alb = cv_.alb * (1 - tm[..., None]) + hexlin('#2a160b') * tm[..., None]
    return dict(top=(float(pt[0]), float(pt[1])), r_px=float(r * sc))


def draw_headboard(cv_, hb):
    cam = cv_.cam
    H, W = cam.H, cam.W
    x0, x1, y0, y1, z0 = hb['x0'], hb['x1'], hb['y0'], hb['y1'], hb['z0']
    p0 = cam.proj(np.array([x0, y1, z0]))
    p1 = cam.proj(np.array([x1, y0, z0]))
    m = rounded_rect_mask(H, W, p0[0], p0[1], p1[0], p1[1], 10 * H / 1080)
    P = cam.plane_pos((0, 0, 1), z0)
    # channel-tufted upholstery: vertical channels
    ch = 0.17
    t = (P[..., 0] - x0) / ch
    prof = np.sin(np.pi * (t % 1.0))
    fabric = fbm(H, W, base=90, octaves=3, seed=41)
    hgt = prof * 14 * H / 1080 + fabric * 1.5
    nrm = bump_normal(np.broadcast_to(np.array([0, 0, -1], np.float32), (H, W, 3)).copy(), hgt, 0.18)
    col = hexlin('#8c7b68') * (0.75 + 0.25 * prof[..., None]) * (0.95 + 0.08 * fabric[..., None])
    cv_.paint(m, col, nrm, P, sid=7)
    # top edge highlight band (the padded top catches light from above)
    yy = np.arange(H, dtype=np.float32)[:, None]
    top = np.clip(1 - (yy - p0[1]) / (10 * H / 1080), 0, 1) * m
    cv_.nrm[..., 1] += top * 0.8
    cv_.nrm = normalize(cv_.nrm)


def draw_bed(cv_, b, rng):
    cam = cv_.cam
    H, W = cam.H, cam.W
    x0, x1, yt, z0, z1 = b['x0'], b['x1'], b['ytop'], b['z0'], b['z1']
    # bed base (dark wood) – left side face and front face (front is off-screen mostly)
    draw_box(cv_, dict(x0=x0 + 0.03, x1=x1 - 0.03, y0=-HC + 0.06, y1=yt - 0.20, z0=z0 + 0.03, z1=z1),
             None, sid=10, color='#24170f')
    # duvet: a puffy slab slightly bigger than the mattress that drapes down the side
    yd = yt + 0.07
    top = [[x0 - 0.04, yd, z0 - 0.04], [x1 + 0.05, yd, z0 - 0.04], [x1 + 0.05, yd, z1 - 0.55], [x0 - 0.04, yd, z1 - 0.55]]
    side = [[x0 - 0.05, yd, z0 - 0.04], [x0 - 0.05, yd, z1 - 0.55], [x0 - 0.08, -HC + 0.10, z1 - 0.55],
            [x0 - 0.08, -HC + 0.10, z0 - 0.04]]
    folds = fbm(H, W, base=6, octaves=5, seed=51, stretch=(1.0, 3.0))
    folds2 = fbm(H, W, base=10, octaves=4, seed=52, stretch=(3.0, 1.0))
    quilt = fbm(H, W, base=120, octaves=2, seed=53)

    def duvet_col(P):
        return hexlin('#d9c7a8') * (0.92 + 0.08 * quilt[..., None])

    front = [[x0 - 0.05, yd, z0 - 0.05], [x1 + 0.06, yd, z0 - 0.05], [x1 + 0.06, -HC + 0.10, z0 - 0.07], [x0 - 0.06, -HC + 0.10, z0 - 0.07]]
    mf = face_paint(cv_, front, (0, 0, -1), duvet_col, sid=10)
    ms = face_paint(cv_, side, (-1, 0, 0), duvet_col, sid=10)
    ms = np.clip(ms + mf, 0, 1)
    # wavy hem on the draped side
    mt = face_paint(cv_, top, (0, 1, 0), duvet_col, sid=9)
    hgt = (folds * 55 + folds2 * 30) * H / 1080
    m_all = np.clip(ms + mt, 0, 1)
    # vertical drapery folds on the hanging parts + darkening toward the floor
    xx_ = np.arange(W, dtype=np.float32)[None, :] * np.ones((H, 1), np.float32)
    yy_ = np.arange(H, dtype=np.float32)[:, None] * np.ones((1, W), np.float32)
    drape = (np.sin(xx_ / (22 * H / 1080) + folds * 4) + 0.5 * np.sin(xx_ / (9 * H / 1080) + folds2 * 6)) * 6 * H / 1080
    edge_y = cam.proj(np.array([0.0, yd, z0 - 0.05]))[1]
    cv_.nrm = np.where(ms[..., None] > 0, bump_normal(cv_.nrm, drape, 0.35), cv_.nrm)
    hang = np.clip((yy_ - edge_y) / (0.25 * H), 0, 1) * ms
    cv_.ao_extra *= 1 - 0.55 * hang
    # rounded duvet edge: soft highlight just above the fold-over
    cv_.ao_extra *= 1 + 0.25 * np.exp(-((yy_ - edge_y + 4 * H / 1080) / (5 * H / 1080)) ** 2) * mt
    cv_.nrm = np.where(m_all[..., None] > 0, bump_normal(cv_.nrm, hgt, 0.16), cv_.nrm)
    # folded-back top sheet band near the pillows
    zb = z1 - 0.75
    band = [[x0 - 0.04, yd + 0.035, zb], [x1 + 0.05, yd + 0.035, zb], [x1 + 0.05, yd + 0.035, zb - 0.28],
            [x0 - 0.04, yd + 0.035, zb - 0.28]]
    mb = face_paint(cv_, band, (0, 1, 0), lambda P: hexlin('#ece3d3') * np.ones_like(P), sid=9)
    # fold crease shadow under the band
    pz = cam.proj(np.array([[x0, yd, zb - 0.30], [x1, yd, zb - 0.30]]))
    cv_.ao_extra *= 1 - 0.45 * np.clip(blur(poly_mask(H, W, [[pz[0][0], pz[0][1] - 2], [pz[1][0], pz[1][1] - 2],
                                                              [pz[1][0], pz[1][1] + 10 * H / 1080],
                                                              [pz[0][0], pz[0][1] + 10 * H / 1080]]), 6 * H / 1080), 0, 1)
    # knit throw across the foot of the bed
    zt0, zt1 = z0 + 0.12, z0 + 0.50
    throw_top = [[x0 - 0.08, yd + 0.02, zt0], [x1 + 0.06, yd + 0.02, zt0], [x1 + 0.06, yd + 0.02, zt1],
                 [x0 - 0.08, yd + 0.02, zt1]]
    throw_side = [[x0 - 0.08, yd + 0.02, zt0], [x0 - 0.08, yd + 0.02, zt1], [x0 - 0.10, -HC + 0.14, zt1 + 0.04],
                  [x0 - 0.10, -HC + 0.14, zt0 - 0.04]]
    knit = None

    def throw_col(P):
        k = 0.5 + 0.5 * np.sin(P[..., 0] * 160) * np.sin(P[..., 2] * 90 + np.sin(P[..., 0] * 160) * 1.5)
        return hexlin('#b49a78') * (0.75 + 0.3 * k[..., None])

    def throw_col_side(P):
        k = 0.5 + 0.5 * np.sin(P[..., 1] * 160) * np.sin(P[..., 2] * 90 + np.sin(P[..., 1] * 160) * 1.5)
        return hexlin('#b49a78') * (0.75 + 0.3 * k[..., None])

    m1 = face_paint(cv_, throw_side, (-1, 0, 0), throw_col_side, sid=11)
    m2 = face_paint(cv_, throw_top, (0, 1, 0), throw_col, sid=11)
    mm = np.clip(m1 + m2, 0, 1)
    cv_.nrm = np.where(mm[..., None] > 0, bump_normal(cv_.nrm, folds * 20 * H / 1080, 0.12), cv_.nrm)
    # tassel fringe shadow at edges
    # pillows: two euro pillows leaning on headboard + two standard + lumbar
    zp = z1 - 0.18
    specs = [(-0.32, 0.62, 0.66, '#cbbca6', 0.0), (0.66, 1.58, 0.66, '#cbbca6', 0.0),
             (-0.22, 0.62, 0.50, '#efe7da', 0.16), (0.70, 1.50, 0.50, '#efe7da', 0.16),
             (0.34, 0.92, 0.30, '#c9a27a', 0.30)]
    for (px0, px1, ph, colh, dz) in specs:
        draw_pillow(cv_, px0, px1, yd - 0.02, yd - 0.02 + ph, zp - dz, colh, seed=int(px0 * 100 + 300))


def draw_pillow(cv_, x0, x1, y0, y1, z, colh, seed):
    cam = cv_.cam
    H, W = cam.H, cam.W
    a = cam.proj(np.array([x0, y1, z]))
    b = cam.proj(np.array([x1, y0, z]))
    w, h = b[0] - a[0], b[1] - a[1]
    # pillow outline: rectangle with pinched corners and puffy sides
    t = np.linspace(0, 1, 40)
    top = np.stack([a[0] + w * t, a[1] + h * 0.06 * np.sin(np.pi * t) * -1 + h * 0.03], -1)
    right = np.stack([b[0] - w * 0.03 * np.sin(np.pi * t) * -1, a[1] + h * t], -1)
    bot = np.stack([b[0] - w * t, b[1] + h * 0.02 * np.sin(np.pi * t)], -1)
    left = np.stack([a[0] - w * 0.03 * np.sin(np.pi * t), b[1] - h * t], -1)
    pts = np.concatenate([top, right, bot, left])
    m = poly_mask(H, W, pts)
    dist = cv2.distanceTransform((m > 0.5).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    hgt = np.sqrt(np.clip(dist / (min(w, h) * 0.5), 0, 1)) * min(w, h) * 0.6
    wrinkle = fbm(H, W, base=30, octaves=4, seed=seed)
    hgt = blur(hgt, 2) + wrinkle * 4 * H / 1080
    nrm = bump_normal(np.broadcast_to(np.array([0, 0, -1], np.float32), (H, W, 3)).copy(), hgt, 0.12)
    nrm[..., 1] += 0.25
    nrm = normalize(nrm)
    P = cam.plane_pos((0, 0, 1), z)
    col = hexlin(colh) * (0.95 + 0.06 * wrinkle[..., None])
    cv_.paint(m, np.broadcast_to(col, (H, W, 3)), nrm, P, sid=8)
    # contact shadow beneath pillow
    sh = np.zeros((H, W), np.float32)
    sh[int(b[1]) - 2:int(b[1]) + int(6 * H / 1080), int(a[0]):int(b[0])] = 1
    cv_.ao_extra *= 1 - 0.35 * blur(sh, 5 * H / 1080) * (1 - m)


def draw_candle(cv_, x, ybase, z, h, r):
    cam = cv_.cam
    H, W = cam.H, cam.W
    sc = F / z * H
    pb = cam.proj(np.array([x, ybase, z]))
    pt = cam.proj(np.array([x, ybase + h, z]))
    m = rounded_rect_mask(H, W, pb[0] - r * sc, pt[1], pb[0] + r * sc, pb[1], 1.5 * H / 1080)
    nrm = cyl_normal(H, W, pb[0], r * sc)
    P = cam.plane_pos((0, 0, 1), z)
    # wax glows from within near the top (subsurface)
    yy = np.clip((np.arange(H, dtype=np.float32)[:, None] - pt[1]) / max(2.0, (pb[1] - pt[1])), 0, 1)
    emis = hexlin('#ff9e4a')[None, None] * (np.exp(-yy * 9.0)[..., None] * 0.35)
    cv_.paint(m, np.broadcast_to(hexlin('#efe4cf'), (H, W, 3)), nrm, P, sid=19,
              emis=np.broadcast_to(emis, (H, W, 3)).astype(np.float32))
    fh = 0.045
    return dict(flame=np.array([x, ybase + h + fh * 0.55, z]), flame_h_px=fh * sc)


# ---------------------------------------------------------------- lighting helpers
def point_light(pos, nrm, lp, power, col, shade=None, fire=False, gloss=None):
    d = lp[None, None, :] - pos
    dist2 = np.sum(d * d, -1)
    ldir = d / np.sqrt(dist2 + 1e-6)[..., None]
    lam = np.clip(np.sum(nrm * ldir, -1), 0, 1)
    lam = 0.15 + 0.85 * lam   # a little wrap for soft fabrics / bounce
    att = power / (dist2 + 0.08)
    if shade is not None:
        # drum shade: light escapes mostly up and down; linen lets ~35 % through sideways
        dy = -ldir[..., 1]
        open_ = smoothstep(0.35, 0.75, np.abs(dy))
        att = att * (0.33 + 0.67 * open_) * np.where(dy > 0, 1.0, 0.85)
    if fire:
        # fire sits inside the firebox: only points in front of the opening see it
        front = smoothstep(0.0, 0.5, (ZW - 0.05) - pos[..., 2]) + 0.05
        side = smoothstep(-0.9, 0.2, -ldir[..., 2])
        att = att * front * (0.35 + 0.65 * side)
        # opening top edge (lintel): blocks upward rays to the ceiling / upper wall
        up = ldir[..., 1]
        att = att * (1 - 0.75 * smoothstep(0.2, 0.7, -up))
    out = (lam * att)[..., None] * col[None, None, :]
    if gloss is not None:
        # Blinn-Phong highlight for varnished wood / stone / metal (not multiplied by albedo later:
        # divided out here so callers can keep doing albedo * light)
        vdir = -pos / (np.linalg.norm(pos, axis=-1, keepdims=True) + 1e-6)
        hv = ldir + vdir
        hv = hv / (np.linalg.norm(hv, axis=-1, keepdims=True) + 1e-6)
        nh = np.clip(np.sum(nrm * hv, -1), 0, 1)
        spec = gloss * (nh ** 80) * att * 0.6
        out = out + (spec / 0.25)[..., None] * col[None, None, :]
    return out


def window_view(pos):
    """How much of the big window a point can see (cheap solid-angle proxy)."""
    dz = np.clip(ZW - pos[..., 2], 0.0, 10)
    xin = smoothstep(-2.6, -1.6, pos[..., 0]) * (1 - smoothstep(2.6, 3.6, pos[..., 0]))
    return (xin * (0.25 + 0.75 / (1 + 0.35 * dz * dz))).astype(np.float32)


def ssao(depth, sid, S):
    d = depth.astype(np.float32)
    ao = np.ones_like(d)
    for sig, k in ((6, 0.6), (18, 0.5), (45, 0.35)):
        bd = fast_blur(d, sig * S)
        diff = d - bd
        occ = np.clip(diff / 0.25, 0, 1) * (diff < 1.2)
        ao *= 1 - k * occ
    return np.clip(ao, 0.25, 1)


# ---------------------------------------------------------------- sleeping cat (own layer: it breathes)
CAT_C = np.array([-1.98, -HC, ZW - 1.02])


def build_cat(W, H, log=print):
    cam = Cam(W, H)
    cv_ = Canvas(cam)
    sc = F / CAT_C[2] * H
    c = cam.proj(CAT_C)
    cx, cy = c[0], c[1] - 0.10 * sc
    bx0, by0 = int(cx - 0.45 * sc), int(cy - 0.30 * sc)
    bx1, by1 = int(cx + 0.40 * sc), int(c[1] + 0.12 * sc)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # body: curled loaf
    rxb, ryb = 0.30 * sc, 0.12 * sc
    eb = ((xx - cx) / rxb) ** 2 + ((yy - cy) / ryb) ** 2
    body = np.clip((1 - eb) * rxb * 0.15, 0, 1)
    hb = np.sqrt(np.clip(1 - eb, 0, 1)) * ryb
    # head resting on front paws, to the left
    hx, hy, hr = cx - 0.215 * sc, cy - 0.025 * sc, 0.092 * sc
    eh = ((xx - hx) / hr) ** 2 + ((yy - hy) / (hr * 0.88)) ** 2
    head = np.clip((1 - eh) * hr * 0.3, 0, 1)
    hh = np.sqrt(np.clip(1 - eh, 0, 1)) * hr + 0.25 * ryb
    ears = np.zeros_like(xx)
    for ex, sgn in ((hx - 0.050 * sc, -1), (hx + 0.030 * sc, 1)):
        tri = [[ex - 0.036 * sc, hy - 0.050 * sc], [ex + 0.036 * sc, hy - 0.062 * sc],
               [ex + sgn * 0.016 * sc, hy - 0.135 * sc]]
        ears = np.maximum(ears, poly_mask(H, W, tri))
    # tail wrapped around the front
    tail = np.zeros((H, W), np.uint8)
    ang = np.linspace(0.15, 2.3, 40)
    pts = np.stack([cx + (rxb * 1.0) * np.cos(ang), cy + (ryb * 1.05) * np.sin(ang)], -1)
    for i in range(len(pts) - 1):
        wdt = int(max(2, (0.05 - 0.02 * i / len(pts)) * sc))
        cv2.line(tail, tuple(np.int32(pts[i] * 16)), tuple(np.int32(pts[i + 1] * 16)), 255, wdt, cv2.LINE_AA, 4)
    tail = tail.astype(np.float32) / 255
    paws = ellipse_mask(H, W, hx + 0.03 * sc, hy + 0.085 * sc, 0.075 * sc, 0.028 * sc)
    alpha = np.clip(np.maximum.reduce([body, head, ears, tail, paws]), 0, 1)
    hgt = np.maximum.reduce([hb, hh * (head > 0), tail * 0.03 * sc + ryb * 0.6 * (tail > 0), paws * 0.02 * sc])
    hgt = blur(hgt, 1.0)
    nrm = bump_normal(np.broadcast_to(np.array([0, 0, -1], np.float32), (H, W, 3)).copy(), hgt, 1.0)
    # fur colour: ginger tabby with cream chest/paws
    angb = np.arctan2((yy - cy) / ryb, (xx - cx) / rxb)
    fur = fbm(H, W, base=160, octaves=3, seed=81)
    stripes = 0.5 + 0.5 * np.sin((xx - cx) / (0.022 * sc) + fur * 2.0 + 0.6 * np.sin((yy - cy) / (0.05 * sc)))
    hs = 0.5 + 0.5 * np.sin((xx - hx) / (0.012 * sc) + fur)
    stripes = np.where(eh < 1.0, hs * 0.6, stripes)
    gingerA, gingerB, cream = hexlin('#d08a4a'), hexlin('#6e3a18'), hexlin('#eadac0')
    col = gingerA * (1 - 0.45 * smoothstep(0.6, 0.95, stripes))[..., None]
    col = col * (0.85 + 0.2 * fur[..., None])
    cr = np.clip(paws + smoothstep(0.4, 1.0, (yy - hy) / hr) * (eh < 1.0), 0, 1)
    col = col * (1 - cr[..., None]) + cream * cr[..., None]
    P = cam.plane_pos((0, 0, 1), CAT_C[2])
    cv_.paint(alpha, col, nrm, P, sid=20)
    # closed eyes + nose
    for ex in (hx - 0.035 * sc, hx + 0.028 * sc):
        m = np.zeros((H, W), np.uint8)
        cv2.ellipse(m, (int(ex * 16), int((hy + 0.004 * sc) * 16)), (int(0.016 * sc * 16), int(0.007 * sc * 16)), 0, 10, 170,
                    255, max(1, int(1.2 * H / 1080)), cv2.LINE_AA, 4)
        cv_.alb *= 1 - 0.8 * (m[..., None] / 255.0)
    nose = ellipse_mask(H, W, hx - 0.004 * sc, hy + 0.03 * sc, 0.008 * sc, 0.005 * sc)
    cv_.alb = cv_.alb * (1 - nose[..., None]) + hexlin('#b56a62') * nose[..., None]
    pos, nrm, alb = cv_.pos, normalize(cv_.nrm), cv_.alb
    light = np.full((H, W, 3), 1.0, np.float32) * hexlin('#3a2e26') * 0.38
    light += np.clip(nrm @ normalize(np.array([0.3, 0.5, 1.0], np.float32)), 0, 1)[..., None] * hexlin('#5b7aa8') * 0.04
    fire_col = hexlin('#ff7a2a')
    fL = point_light(pos, nrm, FIRE_POS + [-0.18, 0.0, 0.0], 1.6, fire_col, fire=True)
    fR = point_light(pos, nrm, FIRE_POS + [0.18, 0.06, 0.0], 1.6, fire_col, fire=True)
    # warm bounce from the fire-lit floor in front of the cat
    bounce = (0.25 + 0.3 * np.clip(-nrm[..., 1], 0, 1))[..., None] * fire_col * 0.30
    # back/rim light from the fire behind the cat: thin glowing silhouette edge, strongest on top
    am = (alpha > 0.5).astype(np.uint8)
    er = cv2.erode(am, np.ones((5, 5), np.uint8), iterations=max(1, int(2 * H / 1080)))
    rimm = blur((am - er).astype(np.float32), 1.5 * H / 1080)
    up = np.clip((np.gradient(blur(alpha, 3))[0]) * 8, 0, 1)
    rim = (rimm * up)[..., None] * fire_col * 1.0
    bounce = bounce + rim / np.maximum(alb, 0.05)
    # crease between head and body
    hd = blur(np.clip(head * 3, 0, 1), 2)
    cv_.alb *= 1 - 0.4 * (np.clip(blur(hd, 4) - hd, 0, 1) * 3)[..., None].clip(0, 1)
    occl = 1 - 0.5 * smoothstep(0, 1, (hgt / (ryb + 1e-6)))[..., None] * 0
    sl = (slice(max(0, by0), min(H, by1)), slice(max(0, bx0), min(W, bx1)))
    cat = dict(bbox=(sl[1].start, sl[0].start, sl[1].stop, sl[0].stop),
               base=(alb * light)[sl], fireL=(alb * (fL + bounce))[sl], fireR=(alb * (fR + bounce))[sl],
               alpha=alpha[sl], ybase=float(c[1] + 0.02 * sc - sl[0].start))
    # floor shadow: contact shadow + long soft shadow cast toward the camera by the fire behind
    sh = ellipse_mask(H, W, cx, c[1] - 0.01 * sc, rxb * 1.05, 0.05 * sc)
    sh = blur(sh, 4 * H / 1080)
    far = poly_mask(H, W, [[cx - rxb, c[1] - 0.03 * sc], [cx + rxb, c[1] - 0.03 * sc],
                           [cx + rxb * 1.9, c[1] + 0.6 * sc], [cx - rxb * 1.5, c[1] + 0.6 * sc]])
    grad = np.clip(1 - (yy - c[1]) / (0.6 * sc), 0, 1)
    far = blur(far * grad, 14 * H / 1080)
    cat['contact'] = sh
    cat['cast'] = far
    return cat
