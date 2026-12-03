"""Install a texture set as Flycast custom textures: one <hash>.png per hash (hardlinks when possible).

  python install.py <orig dir with manifest.json> <image dir> <Flycast data dir> [--erode-alpha kyaku]
                    [--keep-original SUBSTR]

Textures go to <data dir>/textures/<game id>/ (game id from the manifest). Sources whose name contains a
--keep-original substring get the original image. Sources matching --erode-alpha get the upscaled image
with its cut-out shrunk by 2 output pixels: VT2's crowd sprites (kyaku files) have a dark fringe just inside
their alpha edge, which the upscale turns into a visible halo; eroding the alpha removes it."""
import argparse
import json
import os
import shutil

from PIL import Image, ImageFilter

ap = argparse.ArgumentParser()
ap.add_argument('orig')
ap.add_argument('images')
ap.add_argument('data')
ap.add_argument('--keep-original', action='append', default=[])
ap.add_argument('--erode-alpha', action='append', default=[])
a = ap.parse_args()

man = json.load(open(os.path.join(a.orig, 'manifest.json')))
dst = os.path.join(a.data, 'textures', man['game_id'])
os.makedirs(dst, exist_ok=True)
n = 0
for img, v in man['images'].items():
    keep = any(s.lower() in v['source'].lower() for s in a.keep_original)
    p = os.path.join(a.orig if keep else a.images, img)
    if not os.path.exists(p):
        continue
    eroded = None
    if not keep and any(s.lower() in v['source'].lower() for s in a.erode_alpha):
        eroded = Image.open(p).convert('RGBA')
        eroded.putalpha(eroded.getchannel('A').filter(ImageFilter.MinFilter(5)))
    for h in v['hashes']:
        q = os.path.join(dst, h + '.png')
        if os.path.exists(q):
            os.remove(q)
        if eroded is not None:
            eroded.save(q)
        else:
            try:
                os.link(p, q)
            except OSError:
                shutil.copy(p, q)
        n += 1
print(n, 'textures installed into', dst)
