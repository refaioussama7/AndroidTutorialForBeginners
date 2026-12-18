"""Inpaint the white no-data strip EOX has along the antimeridian: python3 fixstrip.py name"""
import json, math, os, sys
import numpy as np, cv2
ROOT = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1]
m = json.load(open(f"{ROOT}/assets/eox/{name}.json"))
im = cv2.imread(f"{ROOT}/assets/eox/{name}.jpg")
H, W = im.shape[:2]
n = 256 * 2 ** m["z"]
lon = (np.arange(W) + m["x0"] * 256 + 0.5) / n * 360 - 180
d = np.abs(((lon + 180) % 360) - 180 - 0) if False else np.abs(((lon) % 360) - 180)  # distance to 180°
band = d < 2.2
white = (im.min(2) >= 238) & band[None, :]
white = cv2.dilate(white.astype(np.uint8), np.ones((5, 5), np.uint8))
out = cv2.inpaint(im, white, 9, cv2.INPAINT_TELEA)
cv2.imwrite(f"{ROOT}/assets/eox/{name}_fix.jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 92])
print(name, int(white.sum()))
