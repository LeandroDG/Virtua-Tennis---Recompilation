"""Re-upscale font atlases cell by cell (deterministic).

  python atlascells.py <prep dir> <orig dir> <upscaled dir> --out <cells dir> --model 4x-UltraSharpV2.safetensors

Some UI fonts pack glyphs edge to edge in one texture and the game cuts each glyph with a point-sampled
rectangle. Upscaling the whole atlas lets each glyph's outline bleed a fraction of a texel across the cell
edge, which then shows as a thin line next to the neighbouring glyph (VT2 ranking: a line left of each
"0"). Here every cell is upscaled on its own, padded with its own edge texels, and pasted back in place, so
nothing crosses a cell boundary. Reads the raw upscale and writes the patched atlases to their own dir
(the upscale stays a pure cache); build_pack runs alphaprep post on them after the normal post.

Cell rectangles: VT2 sprite tables read from the program ROM by sprite_tables.py (--static), plus
atlas_cells.json for atlases only seen at runtime (logged UVs, VT1 fonts etc.).
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# image -> [[x0, y0, x1, y1], ...] cell rectangles in original texels, upright PNG coordinates. Taken from the
# axis-aligned UV rectangles the game draws with each texture (logged at runtime over the attract of both
# games; only textures cut on whole texels, nested rectangles dropped). Data, not guesses: atlas_cells.json.
CELLS = json.load(open(os.path.join(HERE, 'atlas_cells.json')))
PAD = 2
MARGIN_EMPTY = True


def margin_sides(cell):
    """Sides whose own edge texels are mostly transparent: only those get an empty (alpha 0) margin.
    A glyph on a transparent background is upscaled on its own; a tile of an opaque panel keeps its
    edge alpha, so no seam or faded border appears where two tiles meet."""
    a = cell[..., 3]
    return {k: (e < 128).mean() > 0.5 for k, e in
            (('t', a[0]), ('b', a[-1]), ('l', a[:, 0]), ('r', a[:, -1]))}


def save(im, path):
    tmp = path + '.tmp.png'
    Image.fromarray(im, 'RGBA').save(tmp)
    os.replace(tmp, path)   # never leave a truncated PNG behind


def write_cache(path, cache):
    with open(path + '.tmp', 'w') as f:
        json.dump(cache, f, indent=0, sort_keys=True)
    os.replace(path + '.tmp', path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('prep'); ap.add_argument('orig'); ap.add_argument('up')
    ap.add_argument('--out', required=True, help='patched atlases are written here (the upscale dir is not modified)')
    ap.add_argument('--model', required=True)
    ap.add_argument('--static', help='sprite_tables.py output: rects read from the program ROM (merged with atlas_cells.json)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # a patched atlas is redone only when one of its inputs changed (prep image, upscale, rects, model)
    cache_path = os.path.join(a.out, 'cache.json')
    try:
        cache = json.load(open(cache_path))
    except (OSError, ValueError):
        cache = {}
    model_id = '%s:%d' % (os.path.basename(a.model), os.path.getsize(a.model))
    code_id = hashlib.sha256(b''.join(open(os.path.join(HERE, f), 'rb').read() for f in ('atlascells.py', 'upscale.py'))).hexdigest()
    model = None
    cells_by_image = {k: [list(r) for r in v] for k, v in CELLS.items()}
    if a.static and os.path.exists(a.static):
        for k, rs in json.load(open(a.static))['images'].items():
            # table values are float texels (all whole); union with the logged rects: the nested filter below
            # keeps the widest rect when the game draws a wider sprite than the table entry
            lst = cells_by_image.setdefault(k, [])
            for r in rs:
                r = [int(round(v)) for v in r]
                if r not in lst:
                    lst.append(r)
    written = set()
    for key in sorted(cells_by_image):
        cells = cells_by_image[key]
        # nested rectangles (a sub-sprite inside a bigger one) are covered by the outer one
        cells = [c for c in cells if not any(o != c and o[0] <= c[0] and c[2] <= o[2] and o[1] <= c[1] and c[3] <= o[3] for o in cells)]
        p = os.path.join(a.prep, key)
        if not os.path.exists(p) or not os.path.exists(os.path.join(a.up, key)):
            continue
        key_in = hashlib.sha256()
        for f in (p, os.path.join(a.up, key)):
            key_in.update(open(f, 'rb').read())
        key_in.update(json.dumps([cells, model_id, code_id]).encode())   # list order: overlapping cells paste in it
        digest = key_in.hexdigest()
        written.add(key)
        if cache.get(key) == digest and os.path.exists(os.path.join(a.out, key)):
            continue
        if model is None:
            import upscale
            desc, model, half = upscale.load(a.model, False)
            scale = desc.scale
        src = np.asarray(Image.open(p).convert('RGBA'))
        out = np.asarray(Image.open(os.path.join(a.up, key)).convert('RGBA')).copy()
        H0, W0 = src.shape[:2]
        for x0, y0, x1, y1 in cells:
            x0, x1 = max(0, x0), min(W0, x1); y0, y1 = max(0, y0), min(H0, y1)
            if x1 - x0 > 0 and y1 - y0 > 0:
                own = src[y0:y1, x0:x1]
                # margin: colour continues from the edge (no dark fringe from the model); alpha 0 only on sides
                # where the cell is already transparent, so a glyph is upscaled on its own on an empty canvas
                cell = np.pad(own, ((PAD, PAD), (PAD, PAD), (0, 0)), mode='edge')
                if MARGIN_EMPTY:
                    sides = margin_sides(own)
                    if sides['t']: cell[:PAD, :, 3] = 0
                    if sides['b']: cell[-PAD:, :, 3] = 0
                    if sides['l']: cell[:, :PAD, 3] = 0
                    if sides['r']: cell[:, -PAD:, 3] = 0
                up = np.asarray(upscale.upscale_image(model, scale, Image.fromarray(cell, 'RGBA'), 0, 0, half))
                if up.shape[2] == 3:
                    up = np.dstack([up, np.full(up.shape[:2], 255, np.uint8)])
                up = up[PAD * scale:(PAD + y1 - y0) * scale, PAD * scale:(PAD + x1 - x0) * scale].copy()
                if own[..., 3].min() == 255:
                    up[..., 3] = 255   # opaque source cell stays opaque
                out[y0 * scale:y1 * scale, x0 * scale:x1 * scale] = up
        # forget the old entry before the PNG changes: a run killed in between must not pair them later
        cache.pop(key, None)
        write_cache(cache_path, cache)
        save(out, os.path.join(a.out, key))
        cache[key] = digest
        write_cache(cache_path, cache)
    for f in os.listdir(a.out):   # atlases no longer listed (tool update) must not linger
        if f.endswith('.png') and f not in written:
            os.remove(os.path.join(a.out, f))
            cache.pop(f, None)
    write_cache(cache_path, {k: v for k, v in cache.items() if k in written})
    print(len(written), 'atlases re-upscaled cell by cell into', a.out)


if __name__ == '__main__':
    main()
