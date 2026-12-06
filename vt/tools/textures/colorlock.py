"""Lock the coarse colour of every upscaled texture to the original (deterministic).

  python colorlock.py <prep dir> <upscaled dir> <out dir> [--sigma 2.0]

The upscaler changes brightness and contrast a little, differently for each texture. Where two textures
meet on a model (face and neck, sleeve and arm) the seam then shows more than in the original. Each output
keeps only the fine detail of the upscale and takes everything coarser than SIGMA original pixels from the
original (bicubic-enlarged): out = up - blur(up) + blur(original). Alpha is kept from the upscale.
<prep dir> is alphaprep's output (colours bled under transparent pixels, so edges don't pull in key colour).
"""
import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pool import pmap  # noqa: E402


def lock(prep_path, up_path, out_path, sigma):
    cv2.setNumThreads(1)   # one file per worker process; no thread oversubscription
    o = np.asarray(Image.open(prep_path).convert('RGBA')).astype(np.float32)
    u = np.asarray(Image.open(up_path).convert('RGBA')).astype(np.float32)
    H, W = u.shape[:2]
    s = W / o.shape[1] * sigma
    big = cv2.resize(o[..., :3], (W, H), interpolation=cv2.INTER_CUBIC)
    rgb = u[..., :3] - cv2.GaussianBlur(u[..., :3], (0, 0), s, borderType=cv2.BORDER_REFLECT) \
        + cv2.GaussianBlur(big, (0, 0), s, borderType=cv2.BORDER_REFLECT)
    out = np.dstack([rgb, u[..., 3]]).clip(0, 255).round().astype(np.uint8)
    Image.fromarray(out, 'RGBA').save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('prep'); ap.add_argument('up'); ap.add_argument('out')
    ap.add_argument('--sigma', type=float, default=2.0, help='coarse scale, in original pixels')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fs = [f for f in sorted(os.listdir(a.up)) if f.endswith('.png') and os.path.exists(os.path.join(a.prep, f))]
    pmap(lock, [os.path.join(a.prep, f) for f in fs], [os.path.join(a.up, f) for f in fs],
         [os.path.join(a.out, f) for f in fs], [a.sigma] * len(fs))
    print(len(fs), 'textures colour-locked into', a.out)


if __name__ == '__main__':
    main()
