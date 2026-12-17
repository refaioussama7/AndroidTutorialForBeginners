"""Procedural stereo soundscape: rain (75%), fireplace (15%), distant thunder (7%), forest wind (3%).

Shares are energy (mean-square) shares of the mix. Everything is synthesised from seeded noise,
so the 2-hour track never repeats and contains no third-party samples (no licensing issues).
Generated in 10-second blocks with continuous filter state, so there are no seams anywhere."""
import numpy as np
from scipy import signal

SR = 48000
SHARES = dict(rain=0.75, fire=0.15, thunder=0.07, wind=0.03)


def sos_bp(lo, hi, order=2):
    return signal.butter(order, [lo, hi], btype='band', fs=SR, output='sos')


def sos_lp(fc, order=2):
    return signal.butter(order, fc, btype='low', fs=SR, output='sos')


def sos_hp(fc, order=2):
    return signal.butter(order, fc, btype='high', fs=SR, output='sos')


class Filt:
    """Stateful multichannel SOS filter (keeps state across blocks)."""

    def __init__(self, sos, ch=2):
        self.sos = sos
        self.zi = np.zeros((sos.shape[0], 2, ch))

    def __call__(self, x):
        y, self.zi = signal.sosfilt(self.sos, x, axis=0, zi=self.zi)
        return y


class SmoothRand:
    """Continuous smooth random control signal (cubic-ish interpolation of random knots)."""

    def __init__(self, rng, period_s, lo, hi):
        self.rng, self.p, self.lo, self.hi = rng, period_s, lo, hi
        self.knots = [rng.uniform(lo, hi) for _ in range(4)]
        self.t0 = 0.0

    def block(self, t_start, n):
        t = t_start + np.arange(n) / SR
        out = np.empty(n)
        # evaluate at control rate (100 Hz) then upsample
        tc = t_start + np.arange(0, n + 480, 480) / SR
        vals = np.empty(len(tc))
        for i, tt in enumerate(tc):
            while tt >= self.t0 + self.p:
                self.t0 += self.p
                self.knots = self.knots[1:] + [self.rng.uniform(self.lo, self.hi)]
            u = (tt - self.t0) / self.p
            p0, p1, p2, p3 = self.knots
            vals[i] = 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                             + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)
        return np.interp(np.arange(n), np.arange(len(vals)) * 480, vals)


def burst_kernel(rng, n, f_lo, f_hi, decay_ms):
    t = np.arange(n) / SR
    f = rng.uniform(f_lo, f_hi)
    k = np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) * np.exp(-t / (decay_ms / 1000))
    k += 0.5 * rng.standard_normal(n) * np.exp(-t / (decay_ms / 2500))
    k *= np.hanning(2 * n)[n:] ** 0.2
    return k / (np.abs(k).max() + 1e-9)


class Soundscape:
    def __init__(self, seed=2024, duration=7200.0):
        self.rng = np.random.default_rng(seed)
        r = self.rng
        self.duration = duration
        # rain
        self.f_hiss = Filt(sos_bp(1800, 11000, 2))
        self.f_body = Filt(sos_bp(250, 2600, 2))
        self.f_low = Filt(sos_lp(180, 2))
        self.f_drop = Filt(sos_hp(900, 2))
        self.f_tap = Filt(sos_bp(700, 4200, 2))
        self.rain_level = SmoothRand(r, 23.0, 0.82, 1.12)
        self.rain_pan = SmoothRand(r, 31.0, -0.12, 0.12)
        self.drop_k = [burst_kernel(r, 240, 2500, 7000, 1.2) for _ in range(6)]
        self.tap_k = [burst_kernel(r, 900, 900, 2600, 5.0) for _ in range(6)]
        self.tail = np.zeros((4000, 2))
        self.tail2 = np.zeros((4000, 2))
        self.ptail = np.zeros((4000, 2))
        # fire
        self.f_roar = Filt(sos_lp(260, 2))
        self.f_crk = Filt(sos_bp(900, 7000, 1))
        self.fire_act = SmoothRand(r, 7.0, 0.3, 1.0)
        self.crk_k = [burst_kernel(r, 700, 1200, 5000, 2.5) for _ in range(8)]
        self.pop_k = [burst_kernel(r, 2400, 300, 900, 12.0) for _ in range(4)]
        self.ftail = np.zeros((4000, 2))
        # wind
        self.f_wind_a = Filt(sos_bp(180, 520, 2))
        self.f_wind_b = Filt(sos_bp(420, 1100, 2))
        self.wind_lvl = SmoothRand(r, 11.0, 0.0, 1.0)
        self.wind_mix = SmoothRand(r, 17.0, 0.0, 1.0)
        # thunder schedule: gentle, distant, every ~1.5-4 minutes
        t, ev = r.uniform(20, 60), []
        while t < duration + 30:
            ev.append((t, r.uniform(9, 20), r.uniform(0.55, 1.0), r.uniform(-0.5, 0.5), int(r.integers(1 << 30))))
            t += r.uniform(80, 240)
        self.thunder = ev
        self.gains = dict(rain=1.0, fire=1.0, thunder=1.0, wind=1.0)

    # ------------------------------------------------------------------ components
    def _noise(self, n, corr=0.35):
        r = self.rng
        c = r.standard_normal((n, 1))
        return np.sqrt(1 - corr) * r.standard_normal((n, 2)) + np.sqrt(corr) * c

    def _impulses(self, n, rate, kernels, amp_sigma, tail_attr, stereo_spread=1.0, rate_env=None):
        r = self.rng
        out = np.zeros((n + 4000, 2))
        lam = rate * n / SR
        cnt = r.poisson(lam)
        pos = np.sort(r.integers(0, n, cnt))
        if rate_env is not None and cnt:
            keep = r.uniform(0, 1, cnt) < rate_env[pos]
            pos = pos[keep]
            cnt = len(pos)
        amps = np.exp(r.normal(0, amp_sigma, cnt))
        amps = np.minimum(amps, np.exp(2.2 * amp_sigma)) / np.exp(2.2 * amp_sigma)   # soft cap: nothing jumps out
        pans = np.clip(r.normal(0, 0.45 * stereo_spread, cnt), -1, 1)
        kid = r.integers(0, len(kernels), cnt)
        for k in range(len(kernels)):
            sel = kid == k
            if not sel.any():
                continue
            imp = np.zeros((n, 2))
            gl = np.cos((pans[sel] + 1) * np.pi / 4)
            gr = np.sin((pans[sel] + 1) * np.pi / 4)
            np.add.at(imp[:, 0], pos[sel], amps[sel] * gl)
            np.add.at(imp[:, 1], pos[sel], amps[sel] * gr)
            kk = kernels[k]
            out[:n + len(kk) - 1] += signal.oaconvolve(imp, kk[:, None], axes=0)
        prev = getattr(self, tail_attr)
        out[:len(prev)] += prev
        setattr(self, tail_attr, out[n:n + 4000].copy())
        return out[:n]

    def rain(self, t0, n):
        lvl = self.rain_level.block(t0, n)[:, None]
        pan = self.rain_pan.block(t0, n)
        hiss = self.f_hiss(self._noise(n, 0.25)) * 0.55
        body = self.f_body(self._noise(n, 0.35)) * 0.75
        low = self.f_low(self._noise(n, 0.6)) * 0.9
        drops = self.f_drop(self._impulses(n, 1400, self.drop_k, 0.7, 'tail')) * 0.22
        taps = self.f_tap(self._impulses(n, 9, self.tap_k, 0.5, 'tail2',
                                          stereo_spread=1.4)) * 0.10
        x = (hiss + body + low + drops + taps) * lvl
        x[:, 0] *= 1 - pan
        x[:, 1] *= 1 + pan
        return x

    def fire(self, t0, n):
        act = np.clip(self.fire_act.block(t0, n), 0.2, 1.0)
        roar = self.f_roar(self._noise(n, 0.7)) * (0.5 + 0.5 * act[:, None]) * 1.4
        crk = self.f_crk(self._impulses(n, 26, self.crk_k, 0.9, 'ftail', stereo_spread=0.3, rate_env=act)) * 0.9
        pops = self._impulses(n, 0.6, self.pop_k, 0.4, 'ptail', 0.3) * 0.35
        x = roar + crk + pops
        # the fireplace is on the left of the picture
        x[:, 0] *= 1.25
        x[:, 1] *= 0.70
        return x

    def wind(self, t0, n):
        lvl = np.clip(self.wind_lvl.block(t0, n), 0, 1)[:, None] ** 1.5
        mix = self.wind_mix.block(t0, n)[:, None]
        a = self.f_wind_a(self._noise(n, 0.5))
        b = self.f_wind_b(self._noise(n, 0.5))
        return (a * (1 - mix) + b * mix) * (0.25 + lvl)

    def _thunder_event(self, dur, seed):
        r = np.random.default_rng(seed)
        n = int(dur * SR)
        x = r.standard_normal((n, 2))
        x[:, 1] = 0.6 * x[:, 0] + 0.8 * x[:, 1]
        x = signal.sosfilt(sos_lp(r.uniform(90, 170), 4), x, axis=0)
        x = signal.sosfilt(sos_hp(28, 2), x, axis=0)
        t = np.arange(n) / SR
        env = np.zeros(n)
        nb = r.integers(3, 7)
        c = r.uniform(1.8, 3.5)
        for i in range(nb):
            w = r.uniform(0.8, 2.6)
            env += r.uniform(0.4, 1.0) * np.exp(-0.5 * ((t - c) / w) ** 2)
            c += r.uniform(0.8, 3.0)
        env += 0.6 * np.exp(-np.clip(t - c, 0, None) / r.uniform(2.5, 5.0)) * (t > c - 1)
        env *= np.clip(t / 1.5, 0, 1) ** 2 * np.clip((dur - t) / 3.0, 0, 1)    # slow attack, long fade
        x *= env[:, None]
        return x / (np.sqrt(np.mean(x ** 2)) + 1e-9)

    def thunder_block(self, t0, n):
        out = np.zeros((n, 2))
        t1 = t0 + n / SR
        if not hasattr(self, '_tcache'):
            self._tcache = {}
        for (ts, dur, amp, pan, seed) in self.thunder:
            if ts + dur < t0 or ts > t1:
                continue
            if seed not in self._tcache:
                self._tcache[seed] = self._thunder_event(dur, seed) * amp
            ev = self._tcache[seed]
            a = int(round((max(ts, t0) - ts) * SR))
            b = int(round((min(ts + dur, t1) - ts) * SR))
            o = int(round((max(ts, t0) - t0) * SR))
            seg = ev[a:b].copy()
            seg[:, 0] *= 1 - 0.5 * pan
            seg[:, 1] *= 1 + 0.5 * pan
            out[o:o + len(seg)] += seg[:n - o]
        # free finished events
        for (ts, dur, amp, pan, seed) in self.thunder:
            if ts + dur < t0 and seed in self._tcache:
                del self._tcache[seed]
        return out

    # ------------------------------------------------------------------ mixing
    def calibrate(self, seconds=120):
        """Measure each component's power (on a throw-away copy) and set gains so energy shares match SHARES."""
        import copy
        probe = copy.deepcopy(self)
        blocks = {k: [] for k in SHARES}
        n = SR * 10
        for i in range(int(seconds // 10)):
            t0 = i * 10.0
            blocks['rain'].append(np.mean(probe.rain(t0, n) ** 2))
            blocks['fire'].append(np.mean(probe.fire(t0, n) ** 2))
            blocks['wind'].append(np.mean(probe.wind(t0, n) ** 2))
        rr = np.random.default_rng(99)
        evs = [(rr.uniform(9, 20), rr.uniform(0.55, 1.0), int(rr.integers(1 << 30))) for _ in range(6)]
        p_th = np.mean([np.mean(self._thunder_event(d, s) ** 2) * a * a * d for (d, a, s) in evs]) / 160.0
        powers = dict(rain=np.mean(blocks['rain']), fire=np.mean(blocks['fire']), wind=np.mean(blocks['wind']),
                      thunder=p_th)
        for k in SHARES:
            self.gains[k] = np.sqrt(SHARES[k] / powers[k])
        return powers

    def block(self, t0, n):
        g = self.gains
        x = (self.rain(t0, n) * g['rain'] + self.fire(t0, n) * g['fire'] + self.wind(t0, n) * g['wind']
             + self.thunder_block(t0, n) * g['thunder'])
        return x


def soft_limit(x, ceiling=0.85):
    """Gentle limiter: transparent below ~-4 dBFS, tanh knee above (no clicks, no pumping)."""
    a = np.abs(x)
    knee = ceiling * 0.75
    over = a > knee
    y = x.copy()
    y[over] = np.sign(x[over]) * (knee + (ceiling - knee) * np.tanh((a[over] - knee) / (ceiling - knee)))
    return y


def render_stream(write, duration, seed=2024, level=0.07, block_s=10.0, log=print):
    """Synthesise `duration` seconds and pass int16 interleaved blocks to write(bytes)."""
    sc = Soundscape(seed=seed, duration=duration)
    sc.calibrate()
    n = int(block_s * SR)
    t = 0.0
    total = int(round(duration * SR))
    done = 0
    while done < total:
        m = min(n, total - done)
        x = sc.block(t, m) * level
        if done == 0:  # 3 s fade-in at the very start
            k = min(m, 3 * SR)
            x[:k] *= (np.arange(k) / k)[:, None] ** 2
        if done + m >= total:  # 4 s fade-out at the very end
            k = min(m, 4 * SR)
            x[-k:] *= (1 - np.arange(k) / k)[:, None] ** 2
        x = soft_limit(x)
        write((np.clip(x, -1, 1) * 32767).astype('<i2').tobytes())
        done += m
        t += m / SR
        if int(t) % 600 == 0:
            log(f'  audio {t / 60:.0f} min')


def render_loop_audio(seconds, seed=77, level=0.07, xfade=8.0):
    """A seamless loop of `seconds`: synthesise extra, then equal-power crossfade the end into the start."""
    sc = Soundscape(seed=seed, duration=seconds + xfade + 5)
    sc.calibrate()
    # place one gentle thunder roll in the middle of the loop
    sc.thunder = [(seconds * 0.45, 14.0, 0.8, -0.2, 12345)]
    total = int((seconds + xfade) * SR)
    x = np.concatenate([sc.block(i * 10.0, min(10 * SR, total - i * 10 * SR)) for i in range(int(np.ceil(total / (10 * SR))))])
    n = int(seconds * SR)
    k = int(xfade * SR)
    w = np.linspace(0, np.pi / 2, k)[:, None]
    head = x[:k] * np.sin(w) + x[n:n + k] * np.cos(w)
    out = np.concatenate([head, x[k:n]]) * level
    return soft_limit(out)
