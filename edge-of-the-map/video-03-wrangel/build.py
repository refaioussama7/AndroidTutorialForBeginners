"""Shot list for Wrangel Island (video 03) and parallel render.

python3 build.py            -> renders out/video.mp4 (no audio)
python3 build.py stills T.. -> renders still frames at times T (seconds) to out/stills
"""
import glob, json, os, sys
from multiprocessing import Pool
import engine as E
from engine import Photo, Video, Card, MapShot, SatGlobe

ROOT = os.path.dirname(os.path.abspath(__file__))
PH = os.path.join(ROOT, "assets", "photos")
VID = os.path.join(ROOT, "assets", "videos")
SAT = os.path.join(ROOT, "assets", "sat")


def f(*pats):
    """First existing file matching any pattern (photos, videos or sat)."""
    for p in pats:
        for d in (PH, VID, SAT):
            m = sorted(glob.glob(os.path.join(d, p)))
            if m:
                return m[0]
    return None


def ph(pats, move="in", mode="sepia", **kw):
    pats = pats if isinstance(pats, (list, tuple)) else [pats]
    p = f(*pats)
    if not p:
        p = f("Wrangel_Island_tundra.jpg")
        mode = "cold"
    return Photo(p, move=move, mode=mode, **kw)


def vid(pat, ss=0, fallback=None, **kw):
    p = f(pat)
    if p:
        return Video(p, ss=ss, **kw)
    return fallback


# ---- reusable visuals
ADA = "AdaBlackjack.jpeg"
ADA_LIT = "Ada_Blackjack_by_the_North*"
ADA_WINTER = "Ada_Blackjack_in_winter_costume.jpg"
ADA_SON = "Ada_Blackjack_with_her_son_Bennett*"
ADA_VIC = "Ada_Blackjack_and_Vic_on_Donaldson.jpg"
ADA_BLUB = "Ada_Blackjack_removing_blubber*"
TEAM = "1921_Wrangel_Island_Expedition_team.jpg"
SUNSET_ICE = "Первый_закат*"
MOUNT = "Одиночество*"
SHIP = "Туристический*"
PANO = "20160103-DVL_0846-Pano.jpg"
CLIFFS = "Wrangel_Island,_Literary_Digest*"
TUNDRA = "Wrangel_Island_tundra.jpg"


def knight(zoom=1.18, mode="sepia"):
    if f("Lorne_Knight*"):
        return ph("Lorne_Knight*", "in", mode, focus=(0.5, 0.3), zoom=zoom)
    return ph("Adventureofwrang00stef_0143.jpg", "in", mode, focus=(0.8, 0.45), zoom=max(zoom, 1.45))


def sat(name, move="in", focus=(0.5, 0.5), zoom=1.25, snow=0, mode="cold"):
    return Photo(os.path.join(SAT, name), move=move, mode=mode, focus=focus, zoom=zoom, snow=snow, fit="cover")


ARCTIC_LABELS = [((150, 66.5), "SIBERIA", "region", 0.1, "land"), ((-153, 65.5), "ALASKA", "region", 0.1, "land"),
                 ((-170, 76), "ARCTIC OCEAN", "region", 0.1, "sea"), ((-172, 69.2), "CHUKCHI SEA", "region", 0.35, "sea"),
                 ((168, 73.6), "EAST SIBERIAN SEA", "region", 0.35, "sea")]

# shots[i] = list of (visual, caption) for narration line i, split evenly over the line
S = {}
S[0] = [(SatGlobe((-170, 78, 17000), (-179.5, 71.15, 300), labels=[("wrangel", "WRANGEL ISLAND", 0.62)]), None)]
S[1] = [(ph(SUNSET_ICE, "in", "cold"), None), (ph(ADA, "in", "bw", focus=(0.5, 0.35)), None)]
S[2] = [(ph(TEAM, "right", "sepia"), None)]
S[3] = [(ph(ADA_WINTER, "in", "sepia", focus=(0.5, 0.3), zoom=1.3), None)]
S[4] = [(Card(sat("interior.jpg", "out", zoom=1.35), "WRANGEL ISLAND", "71° N  ·  180°", size=130), None)]
S[5] = [(MapShot((-168, 64, 7000), (-179.5, 70.4, 1100), labels=ARCTIC_LABELS + [("wrangel", "WRANGEL ISLAND", "big", 0.55)],
                 layers=[{"path": ["wrangel", "cape_north"], "t": (0.75, 0.95), "color": (240, 236, 226), "end_mark": ""}], res=10), "140 KM FROM SIBERIA")]
S[6] = [(sat("interior.jpg", "in", focus=(0.25, 0.75), zoom=1.5, mode=None), None), (ph(MOUNT, "left", "cold"), None)]
S[7] = [(ph(PANO, "right", "cold", snow=2), "FEBRUARY  ·  −25 °C"), (ph(CLIFFS, "in", "bw", snow=2), None)]
S[8] = [(ph(["Только_дикие*", TUNDRA], "in", None, focus=(0.25, 0.3), zoom=1.7, fit="cover"), "UMKILIR  ·  “ISLAND OF POLAR BEARS”")]
S[9] = [(ph("Benjamin_Waterhouse_Hawkins*", "right", "sepia"), None), (ph(TUNDRA, "in", "cold"), None)]
S[10] = [(ph("A_Herd_of_Mammoths*", "left", "sepia"), None), (ph("Franz_Roubal*", "out", "sepia"), None)]
S[11] = [(ph(["EB1911_Mammoth*", TUNDRA], "in", "sepia"), "c. 2000 BC")]
S[12] = [(ph("Map_of_Wrangell_Vicinity.jpg", "in", "sepia", focus=(0.6, 0.45)), None), (ph(CLIFFS, "left", "bw"), None)]
S[13] = [(Card(ph("Karluk_in_the_Ice_Bartlett.PNG", "in", "bw"), "1914", "THE KARLUK", size=150), None)]
S[14] = [(ph("Karluk_in_the_Ice_Bartlett.PNG", "in", "bw"), None), (ph(["FMIB_41173*", "FMIB_41174*"], "right", "sepia"), None),
         (ph("FMIB_41182*", "up", "sepia"), "BARTLETT'S DIARY  ·  11 JAN 1914")]
S[15] = [(vid("dogs_pulling_sled*", ss=2, mode="bw", snow=1, fallback=sat("interior.jpg", "in", snow=1)), None)]
S[16] = [(MapShot((-179.5, 70.4, 1400), (-174, 67.5, 2600), labels=ARCTIC_LABELS[:3] + [("wrangel", "WRANGEL ISLAND", "pin", 0.0)],
                  layers=[{"path": ["wrangel", (-178.0, 68.9), (-172.0, 66.6)], "t": (0.15, 0.9), "color": (214, 64, 52)}], res=10),
          "BARTLETT & KATAKTOVIK  ·  1914")]
S[17] = [(ph(["FMIB_41197*", "FMIB_41193*", "Karluk_in_the_Ice_Bartlett.PNG"], "in", "sepia"), "SEPTEMBER 1914")]
S[18] = [(ph(["Frederick_Maurer*", "Adventureofwrang00stef_0143.jpg"], "in", "sepia", focus=(0.5, 0.3)), "FRED MAURER")]
S[19] = [(ph("Adventureofwrang00stef_0162.jpg", "in", "sepia", focus=(0.5, 0.4)), None)]
S[20] = [(ph("Picture_of_Vilhjalmur_Stefansson.jpg", "in", "bw", focus=(0.5, 0.35)), "VILHJALMUR STEFANSSON")]
S[21] = [(ph(["FMIB_41176*", "Vilhjalmur_Stefansson.jpg"], "in", "bw"), None), (ph("Vilhjalmur_Stefansson.jpg", "left", "bw"), None)]
S[22] = [(ph("Adventureofwrang00stef_0209_1.jpg", "right", "sepia"), None)]
S[23] = [(ph("Adventureofwrang00stef_0143.jpg", "in", "sepia", focus=(0.5, 0.4)), "1921")]
S[24] = [(ph(["Allan_Crawford_and*", "Adventureofwrang00stef_0219.jpg"], "in", "sepia", focus=(0.5, 0.3)), "ALLAN CRAWFORD")]
S[25] = [(knight(), "LORNE KNIGHT"), (ph("Adventureofwrang00stef_0210.jpg", "in", "sepia"), None)]
S[26] = [(ph(["Frederick_Maurer*", "Adventureofwrang00stef_0162.jpg"], "in", "sepia", focus=(0.5, 0.3)), "FRED MAURER")]
S[27] = [(ph(ADA_BLUB, "in", "sepia"), None)]
S[28] = [(vid("nome_1925*", ss=14.5, mode="sepia", crop="crop=iw*0.95:ih*0.9:iw*0.01:0", fallback=MapShot((-170, 66.5, 2400), (-165.4, 64.6, 900), labels=[("nome", "NOME, ALASKA", "big", 0.2)], res=10)), "NOME, ALASKA")]
S[29] = [(ph(ADA, "in", "bw", focus=(0.5, 0.35)), "ADA BLACKJACK"), (ph(ADA_LIT, "out", "sepia"), None)]
S[30] = [(vid("nome_1925*", ss=16.5, mode="sepia", crop="crop=iw*0.95:ih*0.9:iw*0.01:0"), None), (ph(ADA_SON, "in", "sepia", focus=(0.62, 0.45)), "ADA & BENNETT")]
S[31] = [(ph(ADA_WINTER, "up", "sepia"), None)]
S[32] = [(ph(TEAM, "in", "sepia", focus=(0.5, 0.55)), None)]
S[33] = [(ph(ADA_SON, "out", "sepia", focus=(0.55, 0.4)), None)]
S[34] = [(MapShot((-168, 66.5, 1900), (-173, 68.6, 1500), labels=[("nome", "NOME", "pin", 0.0), ("wrangel", "WRANGEL ISLAND", "pin", 0.0)],
                  layers=[{"path": ["nome", "bering", (-171.5, 68.6), "rodgers"], "t": (0.1, 0.9), "color": (214, 64, 52)}], res=10),
          "SEPTEMBER 1921"), (ph("Adventureofwrang00stef_0209_1.jpg", "in", "sepia"), None)]
S[35] = [(ph("Adventureofwrang00stef_0210.jpg", "right", "sepia"), None), (ph("Adventureofwrang00stef_0233.jpg", "in", "sepia"), None),
         (ph("Adventureofwrang00stef_0187.jpg", "up", "sepia"), None)]
S[36] = [(ph("Adventureofwrang00stef_0162.jpg", "in", "sepia", focus=(0.5, 0.35)), "SUMMER 1922"), (ph("Adventureofwrang00stef_0234_1.jpg", "left", "sepia"), None)]
S[37] = [(vid("seaice_max_2022*", ss=14, mode=None, crop="crop=iw*0.62:ih*0.62:iw*0.19:ih*0.2"), None)]
S[38] = [(ph("Adventureofwrang00stef_0261.jpg", "down", "sepia", snow=1), None)]
S[39] = [(ph("Adventureofwrang00stef_0233_1.jpg", "left", "sepia", snow=1), None), (ph("Adventureofwrang00stef_0209.jpg", "in", "sepia", snow=1), None)]
S[40] = [(knight(mode="bw"), "LORNE KNIGHT")]
S[41] = [(ph(MOUNT, "in", "cold", snow=2), None)]
S[42] = [(MapShot((-179.5, 70.6, 1200), (-178.5, 69.6, 900), labels=[("wrangel", "WRANGEL ISLAND", "pin", 0.0), ((-176, 68.4), "SIBERIA", "region", 0.1, "land")],
                  layers=[{"path": ["rodgers", "cape_north"], "t": (0.2, 0.95), "color": (214, 64, 52), "dash": 1}], res=10), "140 KM OF SEA ICE")]
S[43] = [(ph(ADA_WINTER, "in", "sepia", focus=(0.5, 0.3)), None)]
S[44] = [(ph("One_of_the_stout_team*", "in", "sepia", snow=1), "28 JANUARY 1923"), (vid("dogs_pulling_sled*", ss=22, mode="sepia", snow=2, fallback=sat("interior.jpg", "in", snow=1)), None)]
S[45] = [(vid("dogs_pulling_sled*", ss=36, mode="bw", snow=2, fallback=sat("interior.jpg", "in", snow=1)), None)]
S[46] = [(MapShot((-178.5, 69.8, 900), (-178.5, 69.8, 820), labels=[("wrangel", "WRANGEL ISLAND", "pin", 0.0)],
                  layers=[{"path": ["rodgers", (-178.6, 69.7)], "t": (0.0, 0.7), "color": (214, 64, 52), "fade": 1, "end_mark": "?"}], res=10), None)]
S[47] = [(ph("Adventureofwrang00stef_0209_1.jpg", "in", "sepia", snow=1), None), (ph("Sawing_Firewood*", "right", "sepia"), None)]
S[48] = [(ph(ADA_BLUB, "in", "sepia", focus=(0.5, 0.4)), None), (vid("arctic_fox*", ss=1, mode="cold", fallback=ph(TUNDRA, "in", "cold")), None)]
S[49] = [(knight(1.3, "bw"), "JUNE 1923")]
S[50] = [(ph(ADA_VIC, "in", "sepia", focus=(0.5, 0.45)), None), (ph(["Allan_Crawford_and*", "Adventureofwrang00stef_0219.jpg"], "in", "sepia", focus=(0.5, 0.25)), "VICTORIA, THE EXPEDITION CAT")]
S[51] = [(ph(ADA_LIT, "in", "sepia", focus=(0.5, 0.3)), None)]
S[52] = [(vid("arctic_fox*", ss=6, mode="cold"), None), (ph("Adventureofwrang00stef_0242.jpg", "up", "sepia"), None), (ph("Adventureofwrang00stef_0241.jpg", "down", "sepia"), None)]
S[53] = [(ph(ADA_WINTER, "in", "sepia", focus=(0.5, 0.3), zoom=1.35), None)]
S[54] = [(ph(SUNSET_ICE, "in", "cold"), None)]
S[55] = [(vid("seaice_min_2011*", ss=8, mode=None, crop="crop=iw*0.7:ih*0.7:iw*0.15:ih*0.15"), None)]
S[56] = [(ph(SHIP, "in", "cold"), "AUGUST 1923")]
S[57] = [(ph(ADA_VIC, "right", "sepia"), "THE DONALDSON")]
S[58] = [(ph(ADA, "in", "bw", focus=(0.5, 0.35), zoom=1.1), None)]
S[59] = [(Card(ph(SUNSET_ICE, "in", "cold"), "“Why is Mr. Galle, Mr. Crawford", "and Mr. Maurer not with you?”", title_font="PlayfairItalic.ttf", size=64, sub_size=52), None)]
S[60] = [(Card(ph(SUNSET_ICE, "in", "cold"), "“Are they not here?”", None, title_font="PlayfairItalic.ttf", size=72), None)]
S[61] = [(Card(ph(ADA, "in", "bw", zoom=1.3, focus=(0.5, 0.35)), "“I am alone here.”", None, title_font="PlayfairItalic.ttf", size=96), None)]
S[62] = [(ph(ADA_WINTER, "in", "sepia", focus=(0.5, 0.3)), None), (ph(ADA_VIC, "in", "sepia", focus=(0.5, 0.35)), None)]
S[63] = [(ph(ADA_LIT, "in", "sepia", zoom=1.3), "“THE FEMALE ROBINSON CRUSOE”")]
S[64] = [(sat("interior.jpg", "right", zoom=1.6, snow=2), None)]
S[65] = [(ph(CLIFFS, "in", "bw"), None)]
S[66] = [(MapShot((150, 55, 6000), (-178, 66, 3500), labels=[("vladivostok", "VLADIVOSTOK", "pin", 0.0), ("wrangel", "WRANGEL ISLAND", "pin", 0.4)],
                  layers=[{"path": ["vladivostok", (142, 47), (150, 53), (163, 57.5), (-176, 62), "bering", (-174, 68.5), "rodgers"], "t": (0.05, 0.85), "color": (214, 64, 52)}], res=50),
          "KRASNY OKTYABR  ·  1924")]
S[67] = [(ph("Zapovednik_Ostrov_Vrangelja_2012.jpg", "in", None), None)]
S[68] = [(ph(ADA, "in", "bw", focus=(0.5, 0.35)), None)]
S[69] = [(ph(ADA_LIT, "left", "sepia"), None)]
S[70] = [(ph(ADA_SON, "in", "sepia", focus=(0.6, 0.45)), "SEATTLE")]
S[71] = [(ph(ADA_WINTER, "out", "sepia"), None)]
S[72] = [(ph(ADA, "in", "bw", zoom=1.35, focus=(0.5, 0.35)), "ADA BLACKJACK  ·  1898 – 1983")]
S[73] = [(Card(ph(SUNSET_ICE, "out", "cold"), "HEROINE", "WRANGEL ISLAND EXPEDITION", size=140), None)]
S[74] = [(vid("walrus_haulout*", ss=16, mode=None), "UNESCO WORLD HERITAGE  ·  2004"), (ph(MOUNT, "in", None), None)]
S[75] = [(ph(["Только_дикие*", TUNDRA], "out", None, focus=(0.25, 0.3), zoom=1.5, fit="cover"), None), (vid("walrus_haulout*", ss=1, mode=None), None)]
S[76] = [(ph(["Только_дикие*", MOUNT], "in", None, focus=(0.75, 0.45), zoom=1.4, fit="cover"), None)]
S[77] = [(ph(["EB1911_Mammoth*", "Franz_Roubal*"], "in", "sepia"), None)]
S[78] = [(sat("interior.jpg", "in", focus=(0.6, 0.2), zoom=1.5, snow=1), None)]
S[79] = [(sat("summer.jpg", "out", focus=(0.3, 0.12), zoom=1.6, mode=None), None)]
S[80] = [(ph(ADA_SON, "in", "sepia", zoom=1.35, focus=(0.45, 0.35)), None)]
S[81] = [(Card(ph(SUNSET_ICE, "in", "cold"), "EDGE OF THE MAP", "SUBSCRIBE  ·  THE NEXT ISLAND IS WAITING", size=110), None)]

TAIL = 2.5  # seconds of picture after the narration ends


def timeline():
    T = json.load(open(os.path.join(ROOT, "timing.json")))
    end = T[-1]["end"] + TAIL
    items = []
    for i, line in enumerate(T):
        s = 0.0 if i == 0 else line["start"] - 0.25
        e = (T[i + 1]["start"] - 0.25) if i + 1 < len(T) else end
        vis = S[i]
        n = len(vis)
        for k, (shot, cap) in enumerate(vis):
            items.append((s + (e - s) * k / n, s + (e - s) * (k + 1) / n, shot, cap))
    return items, end


def _job(a):
    f0, f1, out = a
    items, _ = timeline()
    E.render_range(items, f0, f1, out)
    return out


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    items, end = timeline()
    if len(sys.argv) > 1 and sys.argv[1] == "stills":
        os.makedirs(os.path.join(ROOT, "out", "stills"), exist_ok=True)
        for ts in sys.argv[2:]:
            t = float(ts)
            k = max(i for i, it in enumerate(items) if it[0] <= t)
            s, e, shot, cap = items[k]
            im = shot.frame(t - s, e - s)
            if shot.snow:
                im = E.SNOW.draw(im, t, shot.snow == 2)
            im = E.caption(im, cap, t - s, e - s)
            from PIL import Image
            Image.fromarray(E.film_look(im, 0, shot.grain)).save(os.path.join(ROOT, "out", "stills", f"{t:07.2f}.jpg"), quality=85)
        sys.exit()
    N = int(end * E.FPS)
    parts = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    cuts = [N * i // parts for i in range(parts + 1)]
    jobs = [(cuts[i], cuts[i + 1], os.path.join(ROOT, "out", f"part{i:02d}.mp4")) for i in range(parts)]
    with Pool(4) as p:
        outs = p.map(_job, jobs, chunksize=1)
    with open(os.path.join(ROOT, "out", "parts.txt"), "w") as fh:
        for o in outs:
            fh.write(f"file '{o}'\n")
    os.system(f"ffmpeg -v error -y -f concat -safe 0 -i {ROOT}/out/parts.txt -c copy {ROOT}/out/video.mp4")
    print("done", end)
