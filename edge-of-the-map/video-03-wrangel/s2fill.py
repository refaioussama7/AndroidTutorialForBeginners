"""Paint Sentinel-2 L2A scenes (Copernicus, free; via earth-search) over assets/eox/<name>.jpg (Web-Mercator tile grid).
python3 s2fill.py <name> <item-id> ...   (first scene listed wins where they overlap; 'c1:' prefix = sentinel-2-c1-l2a)"""
import json, math, os, sys, urllib.request
import numpy as np, rasterio, cv2
from rasterio.enums import Resampling
from pyproj import Transformer
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
name, ids = sys.argv[1], sys.argv[2:]
meta = json.load(open(f"{ROOT}/assets/eox/{name}.json"))
src_img = f"{ROOT}/assets/eox/{name}.jpg"
base = np.asarray(Image.open(src_img).convert("RGB")).astype(np.float32)
Hh, Ww, _ = base.shape
n = 256 * 2 ** meta["z"]
xs = (np.arange(Ww) + meta["x0"] * 256 + 0.5) / n          # 0..1 (can pass 1 across the antimeridian)
ys = (np.arange(Hh) + meta["y0"] * 256 + 0.5) / n
lon = xs * 360 - 180
lat = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * ys))))
LON, LAT = np.meshgrid(lon, lat)
LONw = (LON + 180) % 360 - 180
filled = np.zeros((Hh, Ww), bool)
out = base.copy()
for sid in ids:
    coll = "sentinel-2-l2a"
    if sid.startswith("c1:"):
        coll, sid = "sentinel-2-c1-l2a", sid[3:]
    href = json.load(urllib.request.urlopen(f"https://earth-search.aws.element84.com/v1/collections/{coll}/items/{sid}", timeout=60))["assets"]["visual"]["href"]
    if not href.startswith("https://"):
        print("skip", sid); continue
    with rasterio.open("/vsicurl/" + href) as src:
        f = 4
        data = src.read(out_shape=(3, src.height // f, src.width // f), resampling=Resampling.average)
        sx = src.width / data.shape[2]
        inv = ~(src.transform * rasterio.Affine.scale(sx, sx))
        tf = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        zone = int(str(src.crs.to_epsg())[-2:])
        cm = -183 + 6 * zone  # central meridian; unwrap longitudes around it
        lon_u = (LONw - cm + 180) % 360 - 180 + cm
        E, N = tf.transform(lon_u, LAT)
        c, r = inv * (E, N)
        img = np.ascontiguousarray(data.transpose(1, 2, 0))
        smp = cv2.remap(img, c.astype(np.float32), r.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ok = (smp.max(2) > 8) & ~filled
        # erode the valid mask a little to avoid dark scene edges
        ok = cv2.erode(ok.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        out[ok] = smp[ok]
        filled |= ok
        print(sid, int(ok.sum()))
Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(f"{ROOT}/assets/eox/{name}_s2.jpg", quality=92)
np.save(f"{ROOT}/assets/eox/{name}_s2mask.npy", filled)
