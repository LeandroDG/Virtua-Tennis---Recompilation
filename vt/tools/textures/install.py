"""Install a texture set as Flycast custom textures: one <hash>.png per hash (hardlinks when possible).
  python install.py <dir with manifest.json> <image dir> <Flycast data dir>
Textures go to <data dir>/textures/<game id>/ (game id from the manifest)."""
import json
import os
import shutil
import sys

man = json.load(open(os.path.join(sys.argv[1], 'manifest.json')))
src = sys.argv[2]
dst = os.path.join(sys.argv[3], 'textures', man['game_id'])
os.makedirs(dst, exist_ok=True)
n = 0
for img, v in man['images'].items():
    p = os.path.join(src, img)
    if not os.path.exists(p):
        continue
    for h in v['hashes']:
        q = os.path.join(dst, h + '.png')
        if os.path.exists(q):
            os.remove(q)
        try:
            os.link(p, q)
        except OSError:
            shutil.copy(p, q)
        n += 1
print(n, 'textures installed into', dst)
