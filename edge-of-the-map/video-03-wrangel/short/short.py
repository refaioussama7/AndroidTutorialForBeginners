"""Vertical Short (1080x1920) for Wrangel Island. VERT=1 python3 short/short.py [stills T..|render]"""
import json, os, sys
os.environ["VERT"] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFilter
import engine as E
from engine import Card, SatGlobe
from build import ph, vid, knight, sat, ADA, ADA_WINTER, ADA_SON, ADA_VIC, ADA_BLUB, ADA_LIT, TEAM, SUNSET_ICE, SHIP, MOUNT

HERE = os.path.join(ROOT, "short")
WORDS = json.load(open(os.path.join(HERE, "words.json")))
END = WORDS[-1]["end"] + 1.2
W, H, FPS = E.W, E.H, E.FPS
assert H > W

# (start, end, shot, caption)
SH = [
    (0.0, 8.0, SatGlobe((-170, 78, 17000), (-179.5, 71.15, 300), labels=[("wrangel", "WRANGEL ISLAND", 0.6)]), None),
    (8.0, 11.3, ph("Только_дикие*", "in", None, focus=(0.3, 0.35), zoom=1.3), None),
    (11.3, 15.2, ph(TEAM, "in", "sepia", focus=(0.5, 0.45)), None),
    (15.2, 17.3, ph(ADA, "in", "bw", focus=(0.5, 0.3), zoom=1.15), None),
    (17.3, 20.8, ph(ADA_SON, "in", "sepia", focus=(0.5, 0.35)), None),
    (20.8, 23.1, ph(ADA_BLUB, "in", "sepia", focus=(0.5, 0.4)), None),
    (23.1, 25.9, ph("Adventureofwrang00stef_0261.jpg", "in", "sepia", snow=1), None),
    (25.9, 29.6, vid("nome_1925*", ss=5.5, mode="sepia", snow=1, crop="crop=iw*0.95:ih*0.9:iw*0.01:0"), None),
    (29.6, 31.4, ph(MOUNT, "in", "cold", snow=2), None),
    (31.4, 34.4, knight(1.25, "bw"), None),
    (34.4, 39.0, ph(ADA_VIC, "in", "sepia", focus=(0.5, 0.45)), None),
    (39.0, 40.7, ph(ADA_LIT, "in", "sepia", focus=(0.5, 0.3)), None),
    (40.7, 42.4, vid("arctic_fox*", ss=1, mode="cold"), None),
    (42.4, 43.5, ph(SUNSET_ICE, "in", "cold"), None),
    (43.5, 47.3, ph(SHIP, "in", "cold"), None),
    (47.3, 49.3, ph(ADA, "in", "bw", focus=(0.5, 0.3), zoom=1.3), None),
    (49.3, 53.5, Card(ph(ADA_WINTER, "in", "sepia", focus=(0.5, 0.3)), "“Heroine.”", "Wrangel Island Expedition", title_font="PlayfairItalic.ttf", size=130, sub_size=56), None),
    (53.5, END, Card(ph(SUNSET_ICE, "in", "cold"), "EDGE OF THE MAP", "full story on the channel", title_font="Oswald.ttf", size=104, sub_size=52), None),
]

# subtitle groups: up to 3 words, break after punctuation
GROUPS = []
cur = []
for w in WORDS:
    cur.append(w)
    if len(cur) == 3 or w["text"][-1] in ".,:?!\"":
        GROUPS.append(cur); cur = []
if cur:
    GROUPS.append(cur)
SUBF = E.font("Oswald.ttf", 92)


def subtitles(im, t):
    g = None
    for i, gr in enumerate(GROUPS):
        s = gr[0]["start"]; e = GROUPS[i + 1][0]["start"] if i + 1 < len(GROUPS) else gr[-1]["end"] + 0.3
        if s - 0.05 <= t < e:
            g = gr; break
    if not g or t < 0.05:
        return im
    if t < 8.0 or t >= 50.6:  # keep the globe intro and the end cards clean
        return im
    words = [w["text"].strip('"').upper() for w in g]
    d = ImageDraw.Draw(im)
    sp = d.textlength(" ", font=SUBF)
    widths = [d.textlength(x, font=SUBF) for x in words]
    tot = sum(widths) + sp * (len(words) - 1)
    x = (W - tot) / 2; y = H * 0.60
    sh = Image.new("L", (W, H), 0); ds = ImageDraw.Draw(sh)
    xx = x
    for wd, wtxt in zip(widths, words):
        ds.text((xx, y), wtxt, font=SUBF, fill=255, stroke_width=10, stroke_fill=255)
        xx += wd + sp
    sh = sh.filter(ImageFilter.GaussianBlur(3))
    im.paste((0, 0, 0), (0, 0), sh)
    xx = x
    for w, wd, wtxt in zip(g, widths, words):
        on = w["start"] - 0.03 <= t
        col = (255, 214, 64) if (on and t < w["end"] + 0.15) else ((255, 255, 255) if on else (200, 200, 200))
        d.text((xx, y), wtxt, font=SUBF, fill=col, stroke_width=6, stroke_fill=(0, 0, 0))
        xx += wd + sp
    return im


def frame_at(fi, prev_cache={}):
    t = fi / FPS
    k = max(i for i, it in enumerate(SH) if it[0] <= t)
    s, e, shot, cap = SH[k]
    im = shot.frame(t - s, e - s)
    xf = 0.35
    if k > 0 and t - s < xf:
        ps, pe, pshot, _ = SH[k - 1]
        im = Image.blend(pshot.frame(t - ps, pe - ps), im, E.ease((t - s) / xf))
    if getattr(shot, "snow", 0):
        im = E.SNOW.draw(im, t, shot.snow == 2)
    im = E.caption(im, cap, t - s, e - s)
    im = subtitles(im, t)
    return Image.fromarray(E.film_look(im, fi, getattr(shot, "grain", 1.0) * 0.8))


def job(a):
    import subprocess
    f0, f1, out = a
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for fi in range(f0, f1):
        enc.stdin.write(np.asarray(frame_at(fi)).tobytes())
    enc.stdin.close(); enc.wait()
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "stills":
        ims = [frame_at(int(float(x) * FPS)).resize((360, 640)) for x in sys.argv[2:]]
        c = Image.new("RGB", (360 * len(ims), 640))
        for i, im in enumerate(ims):
            c.paste(im, (i * 360, 0))
        c.save(os.path.join(HERE, "stills.jpg"))
        sys.exit()
    N = int(END * FPS); P = 8
    cuts = [N * i // P for i in range(P + 1)]
    jobs = [(cuts[i], cuts[i + 1], os.path.join(HERE, f"p{i}.mp4")) for i in range(P)]
    with Pool(4) as p:
        outs = p.map(job, jobs, chunksize=1)
    open(os.path.join(HERE, "parts.txt"), "w").write("".join(f"file '{o}'\n" for o in outs))
    os.system(f"ffmpeg -v error -y -f concat -safe 0 -i {HERE}/parts.txt -c copy {HERE}/video.mp4")
    print("done", END)
