"""Four extra vertical Shorts for Wrangel Island.
python3 shorts4/make.py N [stills T T ...]   (N = 1..4)"""
import json, os, sys, subprocess
os.environ["VERT"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import numpy as np
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFilter
import engine as E
from engine import Card, SatGlobe
from build import ph, vid, knight, ADA, ADA_WINTER, ADA_SON, ADA_VIC, ADA_BLUB, ADA_LIT, TEAM, SUNSET_ICE, SHIP, MOUNT, PANO, CLIFFS, TUNDRA

N = int(sys.argv[1])
WORDS = json.load(open(os.path.join(HERE, f"w{N}.json")))
END = WORDS[-1]["end"] + 1.3
W, H, FPS = E.W, E.H, E.FPS
assert H > W

NOME = "crop=iw*0.95:ih*0.9:iw*0.01:0"
BEAR = ["Только_дикие*", TUNDRA]
GLOBE = lambda: SatGlobe((-170, 78, 17000), (-179.5, 71.15, 300), labels=[("wrangel", "WRANGEL ISLAND", 0.6)])
ENDCARD = lambda: Card(ph(SUNSET_ICE, "in", "cold"), "EDGE OF THE MAP", "full story on the channel", title_font="Oswald.ttf", size=104, sub_size=52)

SHORTS = {
    1: [  # the last mammoths
        (0.0, 4.2, ph("A_Herd_of_Mammoths*", "left", "sepia"), None),
        (4.2, 5.7, ph("Franz_Roubal*", "in", "sepia"), None),
        (5.7, 10.9, GLOBE(), None),
        (10.9, 13.6, ph("Mammuthus_by_J._Smit.jpg", "in", "sepia"), "GREAT PYRAMID · c. 2560 BC"),
        (13.6, 16.5, ph(TUNDRA, "in", "cold"), None),
        (16.5, 21.4, ph("Benjamin_Waterhouse_Hawkins*", "right", "sepia"), None),
        (21.4, 25.5, ph(SUNSET_ICE, "in", "cold"), "c. 2000 BC"),
        (25.5, 28.6, ph(PANO, "right", "cold", snow=1), None),
        (28.6, 34.9, ph(ADA_WINTER, "in", "sepia", focus=(0.5, 0.3)), None),
        (34.9, 37.5, ph(ADA, "in", "bw", focus=(0.5, 0.3), zoom=1.3), "ADA BLACKJACK"),
        (37.5, END, ENDCARD(), None),
    ],
    2: [  # three men walk into the ice
        (0.0, 2.6, vid("dogs_pulling_sled*", ss=36, mode="bw", snow=2), None),
        (2.6, 5.5, ph(MOUNT, "in", "cold", snow=2), None),
        (5.5, 7.3, ph("Adventureofwrang00stef_0261.jpg", "in", "sepia", snow=1), None),
        (7.3, 9.8, knight(1.25, "bw"), None),
        (9.8, 11.9, ph(TEAM, "in", "sepia", focus=(0.5, 0.45)), None),
        (11.9, 15.2, vid("seaice_max_2022*", ss=14, mode=None, crop="crop=iw*0.62:ih*0.62:iw*0.19:ih*0.2"), None),
        (15.2, 19.7, ph(PANO, "right", "cold", snow=2), "140 KM OF ICE"),
        (19.7, 24.9, ph("One_of_the_stout_team*", "in", "sepia", snow=1), "28 JANUARY 1923"),
        (24.9, 26.6, vid("dogs_pulling_sled*", ss=22, mode="sepia", snow=2), None),
        (26.6, 28.6, ph(SUNSET_ICE, "in", "cold", snow=1), None),
        (28.6, 33.3, ph(CLIFFS, "in", "bw", snow=2), None),
        (33.3, 36.5, ph("Adventureofwrang00stef_0209_1.jpg", "in", "sepia", snow=1), None),
        (36.5, 39.9, ph(ADA, "in", "bw", focus=(0.5, 0.3), zoom=1.2), "ADA BLACKJACK"),
        (39.9, END, ENDCARD(), None),
    ],
    3: [  # "I am alone here"
        (0.0, 6.3, ph(ADA, "in", "bw", focus=(0.5, 0.3), zoom=1.25), "JUNE 1923"),
        (6.3, 9.8, ph(ADA_VIC, "in", "sepia", focus=(0.5, 0.45)), "VICTORIA, THE CAT"),
        (9.8, 14.3, ph(ADA_BLUB, "in", "sepia", focus=(0.5, 0.4)), None),
        (14.3, 16.1, ph(ADA_WINTER, "in", "sepia", focus=(0.5, 0.3)), None),
        (16.1, 18.1, vid("arctic_fox*", ss=6, mode="cold"), None),
        (18.1, 19.4, ph("Adventureofwrang00stef_0242.jpg", "up", "sepia"), None),
        (19.4, 22.3, ph(BEAR, "in", None, focus=(0.25, 0.3), zoom=1.5, fit="cover"), None),
        (22.3, 24.9, ph(ADA_LIT, "in", "sepia", focus=(0.5, 0.3)), None),
        (24.9, 28.4, ph(SHIP, "in", "cold"), "AUGUST 1923"),
        (28.4, 32.0, ph(SUNSET_ICE, "in", "cold"), None),
        (32.0, 34.1, Card(ph(SUNSET_ICE, "in", "cold"), "“Are they not here?”", None, title_font="PlayfairItalic.ttf", size=84), None),
        (34.1, 36.7, Card(ph(ADA, "in", "bw", zoom=1.3, focus=(0.5, 0.35)), "“I am alone here.”", None, title_font="PlayfairItalic.ttf", size=96), None),
        (36.7, END, ENDCARD(), None),
    ],
    4: [  # Wrangel today
        (0.0, 5.2, GLOBE(), None),
        (5.2, 10.7, ph(MOUNT, "in", None), "UNESCO WORLD HERITAGE · 2004"),
        (10.7, 14.5, ph(BEAR, "in", None, focus=(0.25, 0.3), zoom=1.5, fit="cover"), None),
        (14.5, 17.7, vid("walrus_haulout*", ss=16, mode=None), None),
        (17.7, 19.9, ph("A_walrus_cow*", "in", None), None),
        (19.9, 23.2, ph(PANO, "right", "cold"), None),
        (23.2, 26.7, ph(TEAM, "in", "sepia", focus=(0.5, 0.45)), "1921"),
        (26.7, 31.6, ph(ADA, "in", "bw", focus=(0.5, 0.3), zoom=1.25), "ADA BLACKJACK"),
        (31.6, END, ENDCARD(), None),
    ],
}
SH = SHORTS[N]

GROUPS, cur = [], []
for w in WORDS:
    cur.append(w)
    if len(cur) == 3 or w["text"][-1] in ".,:?!\"":
        GROUPS.append(cur); cur = []
if cur:
    GROUPS.append(cur)
SUBF = E.font("Oswald.ttf", 92)


def subtitles(im, t, shot):
    if isinstance(shot, Card):
        return im
    g = None
    for i, gr in enumerate(GROUPS):
        s = gr[0]["start"]; e = GROUPS[i + 1][0]["start"] if i + 1 < len(GROUPS) else gr[-1]["end"] + 0.3
        if s - 0.05 <= t < e:
            g = gr; break
    if not g:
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


def frame_at(fi):
    t = fi / FPS
    k = max(i for i, it in enumerate(SH) if it[0] <= t)
    s, e, shot, cap = SH[k]
    im = shot.frame(t - s, e - s)
    xf = 0.3
    if k > 0 and t - s < xf:
        ps, pe, pshot, _ = SH[k - 1]
        im = Image.blend(pshot.frame(t - ps, pe - ps), im, E.ease((t - s) / xf))
    if getattr(shot, "snow", 0):
        im = E.SNOW.draw(im, t, shot.snow == 2)
    im = E.caption(im, cap, t - s, e - s)
    im = subtitles(im, t, shot)
    return Image.fromarray(E.film_look(im, fi, getattr(shot, "grain", 1.0) * 0.8))


def job(a):
    f0, f1, out = a
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for fi in range(f0, f1):
        enc.stdin.write(np.asarray(frame_at(fi)).tobytes())
    enc.stdin.close(); enc.wait()
    return out


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "stills":
        ims = [frame_at(int(float(x) * FPS)).resize((270, 480)) for x in sys.argv[3:]]
        c = Image.new("RGB", (270 * len(ims), 480))
        for i, im in enumerate(ims):
            c.paste(im, (i * 270, 0))
        c.save(os.path.join(HERE, f"stills{N}.jpg"))
        sys.exit()
    nf = int(END * FPS); P = 8
    cuts = [nf * i // P for i in range(P + 1)]
    tmp = os.path.join(HERE, "tmp"); os.makedirs(tmp, exist_ok=True)
    jobs = [(cuts[i], cuts[i + 1], os.path.join(tmp, f"s{N}_p{i}.mp4")) for i in range(P)]
    with Pool(4) as p:
        outs = p.map(job, jobs, chunksize=1)
    lst = os.path.join(tmp, f"s{N}.txt")
    open(lst, "w").write("".join(f"file '{o}'\n" for o in outs))
    video = os.path.join(tmp, f"s{N}_video.mp4")
    os.system(f"ffmpeg -v error -y -f concat -safe 0 -i {lst} -c copy {video}")
    D = f"{END:.2f}"
    fc = (f"[1:a]aresample=48000,apad,atrim=0:{D},asplit=2[v][sc];[2:a]volume=0.16,atrim=0:{D}[p];[3:a]volume=0.08,atrim=0:{D}[w];"
          f"[p][w]amix=inputs=2:normalize=0[bg];[bg][sc]sidechaincompress=threshold=0.05:ratio=6:attack=20:release=400[duck];"
          f"[v][duck]amix=inputs=2:normalize=0,afade=t=out:st={END - 1.2:.2f}:d=1.2,alimiter=limit=0.95[a]")
    out = os.path.join(HERE, f"wrangel-short-{N}.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-i", os.path.join(HERE, f"s{N}.mp3"),
                    "-ss", str(30 + 60 * N), "-i", os.path.join(ROOT, "out/pad.wav"), "-ss", str(60 + 40 * N), "-i", os.path.join(ROOT, "out/wind.wav"),
                    "-filter_complex", fc, "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", out], check=True)
    print("done", out, END)
