"""Water on the glass: static beads that form / get wiped / regrow, and drops that slide down,
leave trails of tiny beads and absorb what they hit. Everything is periodic in the loop length L,
so the master loop has no seam."""
import numpy as np
from scipy.spatial import cKDTree


class DropSystem:
    def __init__(self, pane_mask, bbox, L, fps, S, seed=5, log=print):
        x0, y0, x1, y1 = bbox
        self.bbox = bbox
        self.L, self.fps = L, fps
        self.LF = int(round(L * fps))
        h, w = y1 - y0, x1 - x0
        self.h, self.w = h, w
        rng = np.random.default_rng(seed)
        pm = pane_mask[y0:y1, x0:x1] > 0.5
        self.pm = pm

        # ------------------------------------------------ static beads
        def sample(n, rmin, rmax, power):
            u = rng.uniform(0, 1, n)
            r = rmin * (rmax / rmin) ** (u ** power)
            return rng.uniform(0, w, n), rng.uniform(0, h, n), r

        area = pm.sum() / (S * S * 1920 * 1080 * 0.5)
        n_small = int(11000 * area)
        n_med = int(1400 * area)
        n_big = int(110 * area)
        xs, ys, rs = [], [], []
        for (n, a, b, p) in ((n_small, 1.2 * S, 3.0 * S, 1.0), (n_med, 3.0 * S, 7.0 * S, 1.5), (n_big, 7.0 * S, 12.0 * S, 1.3)):
            X, Y, R = sample(n, a, b, p)
            xs.append(X); ys.append(Y); rs.append(R)
        X, Y, R = np.concatenate(xs), np.concatenate(ys), np.concatenate(rs)
        keep = pm[np.clip(Y.astype(int), 0, h - 1), np.clip(X.astype(int), 0, w - 1)]
        X, Y, R = X[keep], Y[keep], R[keep]
        order = np.argsort(-R)          # large first, small drawn over (less overlap artefacts)
        X, Y, R = X[order], Y[order], R[order]
        ns = len(X)
        # timing: always-on by default; some tiny ones are born/merge away (forming effect)
        t_on = np.zeros(ns); t_off = np.zeros(ns)
        r_in = np.full(ns, 0.3); r_out = np.full(ns, 0.4)
        always = np.ones(ns, bool)
        cyc = (R < 2.2 * S) & (rng.uniform(0, 1, ns) < 0.45)
        always[cyc] = False
        t_on[cyc] = rng.uniform(0, L, cyc.sum())
        t_off[cyc] = (t_on[cyc] + rng.uniform(15, 0.8 * L, cyc.sum())) % L
        r_in[cyc] = rng.uniform(0.05, 0.6, cyc.sum())

        # ------------------------------------------------ sliding drops
        tree = cKDTree(np.stack([X, Y], -1))
        wiped = np.full(ns, -1.0)
        n_slide = int(rng.integers(60, 75) * area * L / 120.0)
        slides = []
        bead = dict(x=[], y=[], r=[], on=[], off=[])
        for k in range(n_slide):
            r0 = rng.uniform(4.0, 7.5) * S
            t0 = rng.uniform(0, L)
            for _ in range(50):
                x = rng.uniform(4 * S, w - 4 * S)
                y = rng.uniform(0.0, 0.55) * h
                if pm[int(y), int(x)]:
                    break
            frames, px, py, pr, pmov = [], [], [], [], []
            v_move = rng.uniform(90, 260) * S / fps
            moving = rng.uniform() < 0.7
            travelled = 0.0
            next_bead = r0 * rng.uniform(1.5, 3.0)
            absorbed = 0
            f = 0
            while y < h - 6 * S and f < int(0.9 * self.LF):
                tcur = t0 + f / fps
                if moving and rng.uniform() < 0.012:
                    moving = False
                elif not moving and rng.uniform() < 0.06:
                    moving = True
                if moving:
                    sp = v_move * rng.uniform(0.6, 1.3) * (1 + 0.1 * np.sqrt(absorbed))
                    y += sp
                    x += rng.normal(0, 0.35 * S)
                    travelled += sp
                r = r0 * np.sqrt(1 + 0.06 * absorbed)
                # absorb static beads on the way
                for j in tree.query_ball_point([x, y], r * 1.15):
                    if wiped[j] < 0:
                        wiped[j] = tcur % L
                        absorbed += 1 if R[j] > 1.5 * S else 0
                if travelled > next_bead:
                    travelled = 0.0
                    next_bead = r0 * rng.uniform(1.2, 3.2)
                    bead['x'].append(x + rng.normal(0, 0.3 * S))
                    bead['y'].append(y - r * 1.1)
                    bead['r'].append(r * rng.uniform(0.22, 0.48))
                    bead['on'].append((tcur + 0.05) % L)
                    bead['off'].append((tcur + rng.uniform(6, 30)) % L)
                frames.append(f); px.append(x); py.append(y); pr.append(r); pmov.append(moving)
                f += 1
            slides.append(dict(t0=t0, f0=int(round(t0 * fps)), x=np.array(px), y=np.array(py), r=np.array(pr),
                               mov=np.array(pmov)))
        self.slides = slides
        # wiped static beads: vanish instantly, re-form slowly a while later
        wm = wiped >= 0
        always[wm] = False
        t_off[wm] = wiped[wm]
        t_on[wm] = (wiped[wm] + rng.uniform(4, 30, wm.sum())) % L
        r_in[wm] = rng.uniform(6, 25, wm.sum())
        r_out[wm] = 0.03
        # append beads
        nb = len(bead['x'])
        X = np.concatenate([X, np.array(bead['x'])]); Y = np.concatenate([Y, np.array(bead['y'])])
        R = np.concatenate([R, np.array(bead['r'])])
        t_on = np.concatenate([t_on, np.array(bead['on'])]); t_off = np.concatenate([t_off, np.array(bead['off'])])
        r_in = np.concatenate([r_in, np.full(nb, 0.05)]); r_out = np.concatenate([r_out, np.full(nb, 2.0)])
        always = np.concatenate([always, np.zeros(nb, bool)])
        self.X, self.Y, self.R = X, Y, R
        self.t_on, self.t_off, self.r_in, self.r_out, self.always = t_on, t_off, r_in, r_out, always
        # ------------------------------------------------ stamp id / local normal maps
        self.id = np.full((h, w), -1, np.int32)
        self.nxl = np.zeros((h, w), np.float32)
        self.nyl = np.zeros((h, w), np.float32)
        asp = rng.uniform(0.82, 1.12, len(X))
        for i in range(len(X)):
            rx = R[i] * asp[i]
            ry = R[i] / asp[i] * 1.05
            xa, xb = int(max(0, X[i] - rx - 1)), int(min(w, X[i] + rx + 2))
            ya, yb = int(max(0, Y[i] - ry - 1)), int(min(h, Y[i] + ry + 2))
            if xb <= xa or yb <= ya:
                continue
            gx = (np.arange(xa, xb) + 0.5 - X[i])[None, :] / rx
            gy = (np.arange(ya, yb) + 0.5 - Y[i])[:, None] / ry
            # gravity: drops sag, flatter top / rounder bottom
            gy = np.where(gy < 0, gy * 1.12, gy * 0.95)
            rr2 = gx ** 2 + gy ** 2
            inside = rr2 < 1.0
            sl = (slice(ya, yb), slice(xa, xb))
            self.id[sl] = np.where(inside, i, self.id[sl])
            self.nxl[sl] = np.where(inside, gx, self.nxl[sl])
            self.nyl[sl] = np.where(inside, gy, self.nyl[sl])
        self.id[~pm] = -1
        self.has = self.id >= 0
        self.idc = np.where(self.has, self.id, 0)
        log(f'  droplets: {len(X)} beads, {len(slides)} sliding drops')

    def scale(self, t):
        L = self.L
        s = np.ones(len(self.X))
        age = (t - self.t_on) % L
        dur = (self.t_off - self.t_on) % L
        on = age < dur
        sv = np.minimum(1.0, age / self.r_in) * np.minimum(1.0, (dur - age) / self.r_out)
        sv = np.where(on, np.clip(sv, 0, 1), 0.0)
        s = np.where(self.always, 1.0, sv)
        return s.astype(np.float32)

    def fields(self, fidx):
        """Per frame: mask, normal x/y, normal z, droplet radius (px) inside the window bbox."""
        t = fidx / self.fps
        s = self.scale(t)
        sp = s[self.idc]
        rr2 = self.nxl ** 2 + self.nyl ** 2
        spc = np.maximum(sp, 1e-3)
        vis = self.has & (rr2 < spc * spc) & (sp > 0.02)
        nx = np.where(vis, self.nxl / spc, 0).astype(np.float32)
        ny = np.where(vis, self.nyl / spc, 0).astype(np.float32)
        rad = np.where(vis, self.R[self.idc] * sp, 0).astype(np.float32)
        mask = vis.astype(np.float32)
        # sliding drops
        for d in self.slides:
            k = (fidx - d['f0']) % self.LF
            if k >= len(d['x']):
                continue
            x, y, r = d['x'][k], d['y'][k], d['r'][k]
            mv = d['mov'][k]
            rx, ry = r * 0.92, r * (1.18 if mv else 1.05)
            tail = r * (3.2 if mv else 1.2)
            xa, xb = int(max(0, x - rx - 2)), int(min(self.w, x + rx + 3))
            ya, yb = int(max(0, y - ry - tail - 2)), int(min(self.h, y + ry + 3))
            if xb <= xa or yb <= ya:
                continue
            gx = (np.arange(xa, xb) + 0.5 - x)[None, :]
            gy = (np.arange(ya, yb) + 0.5 - y)[:, None]
            ex, ey = gx / rx, np.where(gy < 0, gy / (ry * 1.1), gy / ry)
            rr2h = ex ** 2 + ey ** 2
            head = rr2h < 1
            # tapered tail above the head
            tt = np.clip(-gy / (tail + 1e-3), 0, 1)
            tw = rx * 0.55 * (1 - tt) ** 0.8
            tx = gx / np.maximum(tw, 0.3)
            tailm = (gy < 0) & (-gy < tail) & (np.abs(tx) < 1) & ~head
            sl = (slice(ya, yb), slice(xa, xb))
            pmk = self.pm[sl]
            hm = head & pmk
            tm = tailm & pmk
            nx[sl] = np.where(hm, ex, np.where(tm, tx * 0.8, nx[sl]))
            ny[sl] = np.where(hm, ey, np.where(tm, 0.1, ny[sl]))
            rad[sl] = np.where(hm, r, np.where(tm, tw * 0.7 + 0 * tx, rad[sl]))
            mask[sl] = np.where(hm | tm, 1.0, mask[sl])
        nz = np.sqrt(np.clip(1 - nx ** 2 - ny ** 2, 0, 1)).astype(np.float32)
        return mask, nx, ny, nz, rad
