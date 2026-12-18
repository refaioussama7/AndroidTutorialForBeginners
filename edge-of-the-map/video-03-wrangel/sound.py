"""Synthesize wind + ambient pad + hits, then mix with the voiceover and mux onto out/video.mp4."""
import json, os, subprocess
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
SR = 44100
T = json.load(open(os.path.join(ROOT, "timing.json")))
DUR = T[-1]["end"] + 2.5
N = int(DUR * SR)
t = np.arange(N) / SR
rng = np.random.default_rng(1)


def smooth_noise(n, rate):
    k = int(n * rate / SR) + 3
    pts = rng.normal(0, 1, k)
    xs = np.linspace(0, k - 1, n)
    return np.interp(xs, np.arange(k), pts)


# ---- wind: filtered noise in FFT domain, with gusts
def wind():
    w = rng.normal(0, 1, N)
    F = np.fft.rfft(w)
    f = np.fft.rfftfreq(N, 1 / SR)
    shape = 1 / (1 + (f / 380) ** 2) * (f > 40)
    w = np.fft.irfft(F * shape, N)
    w /= np.abs(w).max()
    gust = 0.55 + 0.45 * np.clip(smooth_noise(N, 0.15), -1, 1)
    return w * gust


# ---- pad: slow chords from stacked detuned sines
NOTE = {"A1": 55.0, "E2": 82.41, "A2": 110.0, "C3": 130.81, "D3": 146.83, "E3": 164.81, "F3": 174.61,
        "G3": 196.0, "A3": 220.0, "B3": 246.94, "C4": 261.63, "D4": 293.66, "E4": 329.63, "G4": 392.0}
SECTIONS = [  # (start, chord, level)
    (0, ["A1", "E2", "A2", "E3", "C4"], 0.8), (26, ["A1", "A2", "E3", "A3", "C4"], 0.6),
    (61, ["E2", "B3", "E3", "G3"], 0.6), (98, ["D3", "A2", "F3", "A3"], 0.9), (143, ["A2", "E3", "A3", "C4"], 0.6),
    (183, ["C3", "G3", "C4", "E4"], 0.55), (222, ["A2", "E3", "A3", "C4"], 0.6), (249, ["D3", "A2", "F3", "A3"], 0.9),
    (289, ["A1", "E2", "A2", "E3"], 1.0), (315, ["A2", "E3", "C4", "E4"], 0.6), (339, ["C3", "G3", "C4", "E4", "G4"], 0.75),
    (378, ["A2", "E3", "A3", "C4"], 0.65), (413, ["F3", "C4", "A3", "E4"], 0.55), (446, ["C3", "G3", "E4", "G4"], 0.6),
    (482, ["A2", "E3", "A3", "C4", "E4"], 0.8),
]


def pad():
    out = np.zeros(N)
    starts = [s for s, _, _ in SECTIONS] + [DUR]
    for i, (s, chord, lvl) in enumerate(SECTIONS):
        e = starts[i + 1]
        a, b = int(max(0, s - 3) * SR), int(min(DUR, e + 3) * SR)
        tt = t[a:b]
        env = np.clip((tt - (s - 3)) / 4, 0, 1) * np.clip(((e + 3) - tt) / 4, 0, 1)
        sig = np.zeros(b - a)
        for nm in chord:
            fr = NOTE[nm]
            for det in (-0.6, 0.0, 0.7):
                ph = rng.random() * 6.28
                sig += np.sin(2 * np.pi * (fr + det) * tt + ph) * (1.0 if det == 0 else 0.5)
                sig += 0.18 * np.sin(2 * np.pi * 2 * (fr + det) * tt + ph)
        sig *= 1 + 0.25 * np.sin(2 * np.pi * 0.11 * tt)
        out[a:b] += sig * env * lvl
    return out / np.abs(out).max()


def hits():
    out = np.zeros(N)
    times = [T[4]["start"] - 0.2, T[13]["start"] - 0.2, T[45]["start"] - 0.1, T[61]["start"] - 0.2, T[73]["start"] - 0.2]
    for s in times:
        a = int(s * SR); L = int(4.5 * SR)
        tt = np.arange(L) / SR
        boom = np.sin(2 * np.pi * (48 * np.exp(-tt * 0.6)) * tt) * np.exp(-tt * 1.1)
        nz = rng.normal(0, 1, L) * np.exp(-tt * 3)
        nz = np.convolve(nz, np.ones(60) / 60, mode="same")
        seg = boom + 0.5 * nz
        out[a:a + L] += seg[:max(0, min(L, N - a))]
    return out / max(1e-9, np.abs(out).max())


def write(name, x):
    x = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    import wave
    with wave.open(os.path.join(ROOT, "out", name), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(x.tobytes())


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    write("wind.wav", wind() * 0.9)
    write("pad.wav", pad() * 0.9)
    write("hits.wav", hits() * 0.9)
    o = os.path.join(ROOT, "out")
    fc = ("[0:a]aresample=44100,pan=stereo|c0=c0|c1=c0,volume=1.0,asplit=2[vo][sc];"
          "[1:a]volume=0.13,aecho=0.8:0.7:180|420:0.35|0.25,pan=stereo|c0=c0|c1=c0[pad];"
          "[2:a]volume=0.07,pan=stereo|c0=c0|c1=c0[wind];"
          "[3:a]volume=0.35,pan=stereo|c0=c0|c1=c0[hit];"
          "[pad][wind]amix=inputs=2:normalize=0[bed];"
          "[bed][sc]sidechaincompress=threshold=0.03:ratio=4:attack=80:release=900[duck];"
          "[vo][duck][hit]amix=inputs=3:normalize=0,alimiter=limit=0.95[a]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(ROOT, "voiceover-sarah.mp3"), "-i", f"{o}/pad.wav",
                    "-i", f"{o}/wind.wav", "-i", f"{o}/hits.wav", "-filter_complex", fc, "-map", "[a]",
                    "-t", str(DUR), "-c:a", "aac", "-b:a", "256k", f"{o}/mix.m4a"], check=True)
    if os.path.exists(f"{o}/video.mp4"):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{o}/video.mp4", "-i", f"{o}/mix.m4a", "-map", "0:v", "-map", "1:a",
                        "-c:v", "copy", "-c:a", "copy", "-shortest", "-movflags", "+faststart", f"{o}/wrangel-final.mp4"], check=True)
    print("ok")
