"""Redraw the national flags in the texture packs by code (deterministic, public-domain flag designs).

  python flags.py <orig dir> <upscaled dir>          (rewrites the flag textures inside <upscaled dir>)

The flag textures are tiny and dithered (VT1's flag sheet is 64x64 with six 28x17 flags). Each flag cell
listed in FLAG_SHEETS is redrawn at the upscaled resolution from its geometric definition, inside the same
rectangle, so the game's UVs still match; the dark frames around the cells are redrawn as clean rectangles. Details that
are drawn artwork rather than geometry (Spain's coat of arms) are taken from the upscale.
"""
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

SS = 4   # supersampling

# image name -> (frame texels, [(flag, x0, y0, x1, y1), ...]) in original texels (inclusive), upright PNG
# coordinates. Framed sheets get a clean black frame around each cell; frame 0 = the flag fills the texture.
FLAG_SHEETS = {
    'cd0cc51c331706a6.png': (1, [   # VT1 ranking / profile flags (64x64)
        ('usa', 2, 2, 29, 18), ('fra', 34, 2, 61, 18),
        ('gbr', 2, 23, 29, 39), ('ger', 34, 23, 61, 39),
        ('aus', 2, 44, 29, 60), ('esp', 34, 44, 61, 60)]),
    '24aa2c3cd032a399.png': (1, [('swe', 2, 2, 29, 18), ('rus', 34, 2, 61, 18)]),   # VT1
    # stadium flags, one per 128x128 texture (VT1 and VT2 share some)
    '5cf8e963e28400ee.png': (0, [('gbr', 0, 0, 127, 127)]),
    '6c5dbc1e03939cb5.png': (0, [('esp', 0, 0, 127, 127)]),
    '725d210cf4735d4c.png': (0, [('ger', 0, 0, 127, 127)]),
    '085629c19714a693.png': (0, [('usa', 0, 0, 127, 127)]),
    '3b34bfeb0a883f30.png': (0, [('usa', 0, 0, 127, 127)]),
    'b5ed1a72fa0952bd.png': (0, [('aus', 0, 0, 127, 127)]),
}

RED_US, BLUE_US, WHITE = (178, 34, 52), (60, 59, 110), (255, 255, 255)
BLUE_FR, RED_FR = (0, 85, 164), (239, 65, 53)
BLUE_UK, RED_UK = (1, 33, 105), (200, 16, 46)
GOLD_DE, RED_DE = (255, 206, 0), (221, 0, 0)
RED_ES, YEL_ES = (170, 21, 27), (241, 191, 0)
BLUE_SE, YEL_SE = (0, 106, 167), (254, 204, 0)
BLUE_RU, RED_RU = (0, 57, 166), (213, 43, 30)


def star(d, cx, cy, r, points=5, inner=0.382, fill=WHITE, rot=-math.pi / 2):
    pts = []
    for i in range(points * 2):
        rr = r if i % 2 == 0 else r * inner
        a = rot + i * math.pi / points
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    d.polygon(pts, fill=fill)


def union_jack(d, x, y, w, h):
    d.rectangle([x, y, x + w, y + h], fill=BLUE_UK)
    t = h / 30.0                                       # flag drawn on a 60x30 grid scaled to w x h
    sx, sy = w / 60.0, h / 30.0

    def band(p0, p1, half, col):
        dx, dy = (p1[0] - p0[0]), (p1[1] - p0[1])
        L = math.hypot(dx, dy); nx, ny = -dy / L * half, dx / L * half
        d.polygon([(p0[0] + nx, p0[1] + ny), (p1[0] + nx, p1[1] + ny), (p1[0] - nx, p1[1] - ny), (p0[0] - nx, p0[1] - ny)], fill=col)
    g = lambda gx, gy: (x + gx * sx, y + gy * sy)
    band(g(0, 0), g(60, 30), 3 * t, WHITE); band(g(0, 30), g(60, 0), 3 * t, WHITE)
    # red saltire, counterchanged (offset clockwise)
    off = 1 * t
    for (a, b, s) in ((g(0, 0), g(30, 15), 1), (g(30, 15), g(60, 30), -1), (g(0, 30), g(30, 15), -1), (g(30, 15), g(60, 0), 1)):
        dx, dy = b[0] - a[0], b[1] - a[1]; L = math.hypot(dx, dy); nx, ny = -dy / L * off * s, dx / L * off * s
        band((a[0] + nx, a[1] + ny), (b[0] + nx, b[1] + ny), 1 * t, RED_UK)
    d.rectangle([x + 25 * sx, y, x + 35 * sx, y + h], fill=WHITE); d.rectangle([x, y + 10 * sy, x + w, y + 20 * sy], fill=WHITE)
    d.rectangle([x + 27 * sx, y, x + 33 * sx, y + h], fill=RED_UK); d.rectangle([x, y + 12 * sy, x + w, y + 18 * sy], fill=RED_UK)


def draw_flag(name, w, h, upscaled_cell):
    img = Image.new('RGB', (w * SS, h * SS)); d = ImageDraw.Draw(img)
    W, H = w * SS, h * SS
    if name == 'fra':
        for i, c in enumerate((BLUE_FR, WHITE, RED_FR)):
            d.rectangle([i * W / 3, 0, (i + 1) * W / 3, H], fill=c)
    elif name == 'ger':
        for i, c in enumerate(((0, 0, 0), RED_DE, GOLD_DE)):
            d.rectangle([0, i * H / 3, W, (i + 1) * H / 3], fill=c)
    elif name == 'usa':
        for i in range(13):
            d.rectangle([0, i * H / 13, W, (i + 1) * H / 13], fill=RED_US if i % 2 == 0 else WHITE)
        cw, ch = W * 0.4, H * 7 / 13
        d.rectangle([0, 0, cw, ch], fill=BLUE_US)
        r = H * 0.0616 / 2 * 1.0
        for row in range(9):
            n = 6 if row % 2 == 0 else 5
            for col in range(n):
                cx = cw * ((col * 2 + (1 if row % 2 == 0 else 2)) / 12.0)
                cy = ch * ((row + 1) / 10.0)
                star(d, cx, cy, r)
    elif name == 'gbr':
        union_jack(d, 0, 0, W, H)
    elif name == 'aus':
        d.rectangle([0, 0, W, H], fill=BLUE_UK)
        union_jack(d, 0, 0, W / 2, H / 2)
        star(d, W / 4, H * 3 / 4, H * 0.15, points=7, inner=0.441)                  # Commonwealth star
        for (fx, fy, fr) in ((0.75, 5 / 6, 0.075), (0.625, 0.4, 0.075), (0.75, 1 / 6, 0.075), (0.867, 0.35, 0.075)):
            star(d, W * fx, H * fy, H * fr, points=7, inner=0.441)                 # Southern Cross
        star(d, W * 0.8, H * 0.55, H * 0.045, points=5)                            # Epsilon Crucis
    elif name == 'swe':
        d.rectangle([0, 0, W, H], fill=BLUE_SE)
        d.rectangle([W * 5 / 16, 0, W * 7 / 16, H], fill=YEL_SE); d.rectangle([0, H * 2 / 5, W, H * 3 / 5], fill=YEL_SE)
    elif name == 'rus':
        for i, c in enumerate((WHITE, BLUE_RU, RED_RU)):
            d.rectangle([0, i * H / 3, W, (i + 1) * H / 3], fill=c)
    elif name == 'esp':
        d.rectangle([0, 0, W, H], fill=RED_ES); d.rectangle([0, H / 4, W, H * 3 / 4], fill=YEL_ES)
    img = img.resize((w, h), Image.LANCZOS)
    if name == 'esp' and upscaled_cell is not None:
        # coat of arms: keep the upscaled artwork where it differs from the stripes (left of centre)
        # coat of arms: copy the upscaled artwork as a block, with the upscale's own yellow and red
        # shifted to the official colours so the block blends into the redrawn stripes
        u = np.asarray(upscaled_cell.convert('RGB')).astype(np.float32)
        f = np.asarray(img).astype(np.float32)
        yellow = np.median(u[int(h * 0.3):int(h * 0.7), int(w * 0.6):int(w * 0.95)].reshape(-1, 3), 0)
        red = np.median(u[int(h * 0.03):int(h * 0.2), int(w * 0.6):int(w * 0.95)].reshape(-1, 3), 0)
        ys, ye, xs, xe = int(h * 0.22), int(h * 0.80), int(w * 0.15), int(w * 0.55)
        art = (np.abs(u - yellow).sum(2) > 150) & (np.abs(u - red).sum(2) > 120)
        reg = np.zeros_like(art); reg[ys:ye, xs:xe] = art[ys:ye, xs:xe]
        if reg.any():
            yy, xx = np.nonzero(reg)
            m = max(2, w // 64)
            y0, y1, x0, x1 = max(h // 4 + 1, yy.min() - m), min(h * 3 // 4 - 1, yy.max() + m + 1), max(0, xx.min() - m), min(w, xx.max() + m + 1)
            wy = np.exp(-((u - yellow) ** 2).sum(2, keepdims=True) / (2 * 40.0 ** 2))
            wr = np.exp(-((u - red) ** 2).sum(2, keepdims=True) / (2 * 40.0 ** 2))
            u2 = u + wy * (np.array(YEL_ES) - yellow) + wr * (np.array(RED_ES) - red)
            f[y0:y1, x0:x1] = u2[y0:y1, x0:x1]
        img = Image.fromarray(f.clip(0, 255).astype(np.uint8))
    return img


def main():
    orig, up = sys.argv[1:3]
    n = 0
    for key, (FRAME, cells) in FLAG_SHEETS.items():
        p = os.path.join(up, key)
        if not os.path.exists(p):
            continue
        u = Image.open(p).convert('RGBA')
        s = u.width // Image.open(os.path.join(orig, key)).width
        # the sheet is rebuilt: transparent (black) background, a clean black frame of FRAME texels
        # around each flag, the flag inside. Keeps the game's layout exactly, without upscaler debris.
        out = Image.new('RGBA', u.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(out)
        for name, x0, y0, x1, y1 in cells:
            d.rectangle([(x0 - FRAME) * s, (y0 - FRAME) * s, (x1 + 1 + FRAME) * s - 1, (y1 + 1 + FRAME) * s - 1], fill=(0, 0, 0, 255))
        for name, x0, y0, x1, y1 in cells:
            box = (x0 * s, y0 * s, (x1 + 1) * s, (y1 + 1) * s)
            w, h = box[2] - box[0], box[3] - box[1]
            out.paste(draw_flag(name, w, h, u.crop(box)).convert('RGBA'), box[:2])
        u = out
        u.save(p); n += 1
    print(n, 'flag sheets redrawn in', up)


if __name__ == '__main__':
    main()
