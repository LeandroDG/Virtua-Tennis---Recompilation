"""Upscale 3D model textures UV island by UV island (deterministic).

  python islands.py build <triangle log> <manifest dir> <out json>      (once: log -> island table)
  python islands.py apply <prep dir> <orig dir> <upscaled dir> --model 4x-UltraSharpV2.safetensors

Model textures pack several pieces (face, neck, shirt...) as UV islands that touch inside the texture.
Upscaling the whole texture blends each island's border with its neighbour, and the seam shows on the
model (Haas/Rafter neck). Each island is upscaled on its own: the texture is cropped around the island,
texels outside the island are filled with the nearest island colour (no neighbour content), upscaled,
and only the island's own pixels are pasted back.

Islands: triangles the game draws with each texture (logged at runtime over the attract of both games),
grouped by shared UV vertices, rasterized at texel resolution. islands.json holds the result.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
PAD = 3   # texels of context around each island crop


def build(log, mandir, out):
    import collections
    m = json.load(open(os.path.join(mandir, 'manifest.json')))['images']
    h2k = {h: k for k, v in m.items() for h in v['hashes']}
    tris = collections.defaultdict(list)
    for line in open(log):
        p = line.split()
        h = p[0]
        if h not in h2k:
            continue
        w, hh = int(p[1]), int(p[2])
        pts = [(int(p[3 + 2 * i]), int(p[4 + 2 * i])) for i in range(3)]
        if len(set(pts)) < 3:
            continue
        tris[(h2k[h], w, hh)].append(pts)
    table = {}
    for (key, w, hh), ts in tris.items():
        parent = {}

        def find(a):
            while parent.setdefault(a, a) != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for t in ts:
            for q in t[1:]:
                parent[find(q)] = find(t[0])
        groups = collections.defaultdict(list)
        for t in ts:
            groups[find(t[0])].append(t)
        isl = []
        for g in groups.values():
            mask = Image.new('L', (w, hh), 0)
            d = ImageDraw.Draw(mask)
            for t in g:
                # UV in 1/8 texels, PVR row order -> upright PNG rows
                d.polygon([(x / 8.0, hh - y / 8.0) for x, y in t], fill=255, outline=255)
            a = np.asarray(mask) > 0
            if a.sum() < 4:
                continue
            ys, xs = np.nonzero(a)
            isl.append({'bbox': [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                        'rle': rle(a)})
        cov = np.zeros((hh, w), bool)
        for i in isl:
            cov |= unrle(i['rle'], (hh, w))
        # worth doing when the texture has several islands, or one island with unused texels around it
        # (the upscaler would blend that unused content into the island's border)
        if len(isl) >= 2 or (isl and cov.mean() < 0.98):
            table[key] = {'w': w, 'h': hh, 'islands': isl}
    json.dump(table, open(out, 'w'))
    print(len(table), 'textures with islands to process ->', out)


def rle(a):
    f = a.flatten().astype(np.uint8)
    runs, cur, n = [], 0, 0
    for v in f:
        if v == cur:
            n += 1
        else:
            runs.append(n); cur, n = v, 1
    runs.append(n)
    return runs


def unrle(runs, shape):
    out = np.zeros(shape[0] * shape[1], bool)
    pos, val = 0, False
    for r in runs:
        out[pos:pos + r] = val; pos += r; val = not val
    return out.reshape(shape)


def apply(prep, orig, up, model_path, table_path):
    import upscale
    from scipy.ndimage import distance_transform_edt
    table = json.load(open(table_path))
    desc, model, half = upscale.load(model_path, False)
    s = desc.scale
    n = 0
    for key, t in table.items():
        pp, uu = os.path.join(prep, key), os.path.join(up, key)
        if not (os.path.exists(pp) and os.path.exists(uu)):
            continue
        src = np.asarray(Image.open(pp).convert('RGBA'))
        H, W = src.shape[:2]
        if (W, H) != (t['w'], t['h']):
            continue
        out = np.asarray(Image.open(uu).convert('RGBA')).copy()
        for isl in t['islands']:
            mask = unrle(isl['rle'], (H, W))
            x0, y0, x1, y1 = isl['bbox']
            x0, y0, x1, y1 = max(0, x0 - PAD), max(0, y0 - PAD), min(W, x1 + PAD), min(H, y1 + PAD)
            crop = src[y0:y1, x0:x1].copy()
            m = mask[y0:y1, x0:x1]
            if not m.any() or (m.all() and len(t['islands']) == 1):
                continue
            _, (iy, ix) = distance_transform_edt(~m, return_indices=True)
            crop = crop[iy, ix]                      # outside the island: nearest island texel
            res = np.asarray(upscale.upscale_image(model, s, Image.fromarray(crop, 'RGBA'), 0, 0, half))
            if res.shape[2] == 3:
                res = np.dstack([res, np.full(res.shape[:2], 255, np.uint8)])
            mh = np.repeat(np.repeat(m, s, 0), s, 1)
            region = out[y0 * s:y1 * s, x0 * s:x1 * s]
            region[mh] = res[mh]
        Image.fromarray(out, 'RGBA').save(uu)
        n += 1
    print(n, 'textures re-upscaled island by island in', up)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build'); b.add_argument('log'); b.add_argument('mandir'); b.add_argument('out')
    a = sub.add_parser('apply'); a.add_argument('prep'); a.add_argument('orig'); a.add_argument('up')
    a.add_argument('--model', required=True); a.add_argument('--table', default=os.path.join(HERE, 'islands.json'))
    x = ap.parse_args()
    if x.cmd == 'build':
        build(x.log, x.mandir, x.out)
    else:
        apply(x.prep, x.orig, x.up, x.model, x.table)


if __name__ == '__main__':
    main()
