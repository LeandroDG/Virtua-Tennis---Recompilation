"""Pixel-art textures the upscaler breaks: Scale4x (AdvMAME) + a light blur instead of the model.

  python pixelart.py <orig dir> <final dir>

pixel_art.json (next to this script) lists them by decoded image name, with the reason. Outlined text stored as
VQ has block noise inside the letters, and the model turns it into stripes and holes; Scale4x only rounds the
staircase edges, so the letters stay solid. Deterministic, no model.
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
BLUR = 0.6   # output pixels: softens the Scale4x steps


def scale2x(a):
    """AdvMAME2x / EPX on an HxWxC array (exact colour comparisons)"""
    h, w = a.shape[:2]
    p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode='edge')
    b, d, e, f, hh = p[0:h, 1:w + 1], p[1:h + 1, 0:w], p[1:h + 1, 1:w + 1], p[1:h + 1, 2:w + 2], p[2:h + 2, 1:w + 1]
    eq = lambda x, y: np.all(x == y, axis=-1)[..., None]
    c = ~eq(b, hh) & ~eq(d, f)
    out = np.empty((h * 2, w * 2, a.shape[2]), a.dtype)
    out[0::2, 0::2] = np.where(c & eq(d, b), d, e)
    out[0::2, 1::2] = np.where(c & eq(b, f), f, e)
    out[1::2, 0::2] = np.where(c & eq(d, hh), d, e)
    out[1::2, 1::2] = np.where(c & eq(hh, f), f, e)
    return out


def main():
    orig, final = sys.argv[1:3]
    keys = json.load(open(os.path.join(HERE, 'pixel_art.json'), encoding='utf-8'))['textures']
    n = 0
    for k in sorted(keys):
        src, dst = os.path.join(orig, k + '.png'), os.path.join(final, k + '.png')
        if not os.path.exists(src):
            continue
        a = scale2x(scale2x(np.asarray(Image.open(src).convert('RGBA')))).astype(np.float32)
        # blur premultiplied, so the colours hidden under transparent texels do not bleed into the edges
        pm = np.dstack([a[..., :3] * a[..., 3:] / 255, a[..., 3]])
        pm = np.dstack([cv2.GaussianBlur(pm[..., c], (0, 0), BLUR) for c in range(4)])
        al = pm[..., 3:]
        rgb = np.where(al > 0, pm[..., :3] * 255 / np.maximum(al, 1e-6), 0)
        out = Image.fromarray(np.dstack([rgb, al]).clip(0, 255).round().astype(np.uint8), 'RGBA')
        tmp = dst + '.tmp.png'
        out.save(tmp)
        os.replace(tmp, dst)
        n += 1
    print(n, 'pixel-art textures scaled with Scale4x into', final, flush=True)


if __name__ == '__main__':
    main()
