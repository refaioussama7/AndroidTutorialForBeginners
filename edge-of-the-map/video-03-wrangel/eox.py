"""Download EOX Sentinel-2 cloudless 2016 (CC BY 4.0) mosaics: python3 eox.py name z lon0 lon1 lat0 lat1
lon0 > lon1 means the box crosses the antimeridian. Saves assets/eox/<name>.jpg and <name>.json (z, tile x0, y0)."""
import json, math, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "assets", "eox")
URL = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{z}/{y}/{x}.jpg"


def txy(lon, lat, z):
    n = 2 ** z
    lat = max(min(lat, 85.0), -85.0)
    return (lon + 180) / 360 * n, (1 - math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) / math.pi) / 2 * n


def get(z, x, y):
    n = 2 ** z
    for i in range(6):
        try:
            with urllib.request.urlopen(URL.format(z=z, x=x % n, y=y), timeout=30) as r:
                return Image.open(__import__("io").BytesIO(r.read())).convert("RGB")
        except Exception:
            time.sleep(3 * (i + 1))
    return Image.new("RGB", (256, 256), (20, 30, 45))


name, z = sys.argv[1], int(sys.argv[2])
lon0, lon1, lat0, lat1 = map(float, sys.argv[3:7])
if lon1 < lon0:
    lon1 += 360
x0, y1 = txy(lon0, lat0, z)
x1, y0 = txy(lon1, lat1, z)
X0, X1, Y0, Y1 = int(x0), int(x1), int(y0), int(y1)
cells = [(x, y) for y in range(Y0, Y1 + 1) for x in range(X0, X1 + 1)]
im = Image.new("RGB", ((X1 - X0 + 1) * 256, (Y1 - Y0 + 1) * 256))
with ThreadPoolExecutor(6) as ex:
    for (x, y), t in zip(cells, ex.map(lambda c: get(z, *c), cells)):
        im.paste(t, ((x - X0) * 256, (y - Y0) * 256))
os.makedirs(OUT, exist_ok=True)
im.save(os.path.join(OUT, name + ".jpg"), quality=92)
json.dump({"z": z, "x0": X0, "y0": Y0}, open(os.path.join(OUT, name + ".json"), "w"))
print(name, im.size, len(cells), "tiles")
