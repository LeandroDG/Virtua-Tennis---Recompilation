"""Blurred copies of the VQ-compressed player photos, for the upscaler (deterministic).

  python vqphoto.py <orig dir> <prep dir> <out dir>

VQ stores each 2x2 texel block as one codebook entry, so the photos show a grid of small squares. The
model keeps those squares as sharp edges (on shirts, arms and hair). The photos listed in faces.json
(photo_faces) whose format is VQ get a copy blurred by photo_vq_blur texels. The model upscales that copy,
which leaves no block edges for it to sharpen. Colorlock still takes the coarse colour from the unblurred
original. Other photos (1555 / 4444, no blocks) keep the plain upscale: blurred, they only lose detail.
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
VQ_LAYOUTS = (3, 4)   # record layout byte (fmt >> 8): 3 VQ, 4 VQ + mips (see pvrtex.py)


def main():
    orig, prep, out = sys.argv[1:4]
    data = json.load(open(os.path.join(HERE, 'faces.json'), encoding='utf-8'))
    sigma = data['photo_vq_blur']
    images = json.load(open(os.path.join(orig, 'manifest.json')))['images']
    os.makedirs(out, exist_ok=True)
    n = 0
    for k in sorted(data['photo_faces']):
        f = k + '.png'
        if f not in images or images[f]['fmt'] >> 8 not in VQ_LAYOUTS or not os.path.exists(os.path.join(prep, f)):
            continue
        im = np.asarray(Image.open(os.path.join(prep, f)).convert('RGBA')).astype(np.float32)
        im[..., :3] = cv2.GaussianBlur(im[..., :3], (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        Image.fromarray(im.round().clip(0, 255).astype(np.uint8), 'RGBA').save(os.path.join(out, f))
        n += 1
    print(n, 'VQ photos blurred into', out)


if __name__ == '__main__':
    main()
