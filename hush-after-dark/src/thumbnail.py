"""1280x720 thumbnail: a brighter grade of a loop frame + minimal premium typography."""
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from overlay import _font, FONT, FONT_I, SANS, spaced_text  # noqa: E402


def make(path, W=1920, H=1080, frame=1350):
    from frames import Renderer
    r = Renderer(W, H, log=lambda *a: None)
    im = r.render(frame, exposure=1.35)
    img = Image.fromarray(im).resize((1280, 720), Image.LANCZOS)
    img = ImageEnhance.Contrast(img).enhance(1.08)
    img = ImageEnhance.Color(img).enhance(1.10)
    img = ImageEnhance.Sharpness(img).enhance(1.3)
    # darken top band slightly for text legibility
    grad = Image.linear_gradient('L').resize((1280, 720)).transpose(Image.FLIP_TOP_BOTTOM)
    shade = Image.new('RGB', (1280, 720), (0, 0, 0))
    mask = grad.point(lambda v: int(max(0, v - 150) * 0.9))
    img = Image.composite(shade, img, mask)
    txt = Image.new('RGBA', img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(txt)
    f1 = _font(FONT, 92, 'SemiBold')
    f2 = _font(FONT_I, 40, 'Medium')
    f3 = _font(SANS, 26)
    spaced_text(d, (640, 118), 'Rainy Night', f1, (255, 255, 255, 255), 4)
    spaced_text(d, (640, 172), 'by the fireplace', f2, (255, 236, 210, 255), 2)
    # small badge
    d.rounded_rectangle([1090, 640, 1250, 692], radius=10, fill=(0, 0, 0, 170))
    d.text((1170, 667), '2 HOURS', font=f3, fill=(255, 255, 255, 255), anchor='mm')
    sh = txt.split()[3].filter(ImageFilter.GaussianBlur(8))
    img = img.convert('RGBA')
    img.alpha_composite(Image.merge('RGBA', [Image.new('L', img.size, 0)] * 3 + [sh.point(lambda v: int(v * 0.7))]))
    img.alpha_composite(txt)
    img.convert('RGB').save(path, quality=92, optimize=True)
    return path


if __name__ == '__main__':
    make(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'output', 'thumbnail.jpg'))
