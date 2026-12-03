"""Re-upscale font atlases cell by cell (deterministic).

  python atlascells.py <prep dir> <orig dir> <upscaled dir> --model 4x-UltraSharpV2.safetensors

Some UI fonts pack glyphs edge to edge in one texture and the game cuts each glyph with a point-sampled
rectangle. Upscaling the whole atlas lets each glyph's outline bleed a fraction of a texel across the cell
edge, which then shows as a thin line next to the neighbouring glyph (VT2 ranking: a line left of each
"0"). Here every cell is upscaled on its own, padded with its own edge texels, and pasted back in place, so
nothing crosses a cell boundary. Runs on the raw upscale, before alphaprep post / colorlock.

CELLS: image -> (x edges, y edges) in original texels, upright PNG coordinates. Measured from the UVs the
game uses (logged at runtime), not guessed.
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CELLS = {
    # VT2 ranking money digits ($0123 / 4567 / 89, ...): 12-texel cells, rows of 17
    '4a5d668d5c2b482a.png': ([0, 12, 24, 36, 42, 48], [0, 17, 34, 51]),
}
PAD = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('prep'); ap.add_argument('orig'); ap.add_argument('final')
    ap.add_argument('--model', required=True)
    a = ap.parse_args()
    import upscale
    desc, model, half = upscale.load(a.model, False)
    scale = desc.scale
    n = 0
    for key, (xs, ys) in CELLS.items():
        p = os.path.join(a.prep, key)
        if not os.path.exists(p) or not os.path.exists(os.path.join(a.final, key)):
            continue
        src = np.asarray(Image.open(p).convert('RGBA'))
        out = np.asarray(Image.open(os.path.join(a.final, key)).convert('RGBA')).copy()
        for y0, y1 in zip(ys, ys[1:]):
            for x0, x1 in zip(xs, xs[1:]):
                cell = np.pad(src[y0:y1, x0:x1], ((PAD, PAD), (PAD, PAD), (0, 0)), mode='edge')
                up = np.asarray(upscale.upscale_image(model, scale, Image.fromarray(cell, 'RGBA'), 0, 0, half))
                if up.shape[2] == 3:
                    up = np.dstack([up, np.full(up.shape[:2], 255, np.uint8)])
                up = up[PAD * scale:(PAD + y1 - y0) * scale, PAD * scale:(PAD + x1 - x0) * scale]
                out[y0 * scale:y1 * scale, x0 * scale:x1 * scale] = up
        Image.fromarray(out, 'RGBA').save(os.path.join(a.final, key))
        n += 1
    print(n, 'atlases re-upscaled cell by cell in', a.final)


if __name__ == '__main__':
    main()
