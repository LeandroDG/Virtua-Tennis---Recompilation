# Normal maps (<hash>.nrm.png, see core/rend/texmaps.h) from a texture's own shading: its luminance
# as a height field (blurred, high-passed so that only the relief remains, not the painted light's
# large gradients), its slopes as tangent-space normals. For textures that paint relief: grass,
# bricks, plaster.
#
#   python bumpmaps.py <out root> <game: vt1|vt2> <strength> <image key or hash>...
#
# Images and hashes come from the ROM extraction's manifest (D:/vt-out/<game>-tex/orig).
import json, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage

GAME_IDS = {'vt1': 'vtennis', 'vt2': 'vtenis2c'}


def normal_map(a, strength, blur=0.8, highpass=6.0):
    L = a @ np.array([0.2126, 0.7152, 0.0722])
    h = ndimage.gaussian_filter(L, blur, mode='wrap')
    h = h - ndimage.gaussian_filter(L, highpass, mode='wrap')
    # (slopes in texels, the texture wraps)
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5
    n = np.dstack([-gx * strength, gy * strength, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return np.dstack([(n * 0.5 + 0.5) * 255, np.full(h.shape, 255.0)]).astype(np.uint8)


def main():
    root, game, strength = sys.argv[1], sys.argv[2], float(sys.argv[3])
    manifest = json.load(open(f'D:/vt-out/{game}-tex/orig/manifest.json'))
    byhash = {h: k for k, v in manifest.items() for h in v['hashes']}
    out = os.path.join(root, GAME_IDS[game])
    os.makedirs(out, exist_ok=True)
    for item in sys.argv[4:]:
        key = item if item in manifest else byhash[item]
        a = np.asarray(Image.open(f'D:/vt-out/{game}-tex/orig/{key}').convert('RGB'), float) / 255
        img = Image.fromarray(normal_map(a, strength), 'RGBA')
        for h in sorted(set(manifest[key]['hashes'])):
            img.save(os.path.join(out, f'{h}.nrm.png'), optimize=True)
        print(key, manifest[key]['hashes'][0])


if __name__ == '__main__':
    main()
