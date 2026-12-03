"""Re-upscale font atlases cell by cell (deterministic).

  python atlascells.py <prep dir> <orig dir> <upscaled dir> --model 4x-UltraSharpV2.safetensors

Some UI fonts pack glyphs edge to edge in one texture and the game cuts each glyph with a point-sampled
rectangle. Upscaling the whole atlas lets each glyph's outline bleed a fraction of a texel across the cell
edge, which then shows as a thin line next to the neighbouring glyph (VT2 ranking: a line left of each
"0"). Here every cell is upscaled on its own, padded with its own edge texels, and pasted back in place, so
nothing crosses a cell boundary. Runs on the raw upscale, before alphaprep post / colorlock.

Cell rectangles: VT2 sprite tables read from the program ROM by sprite_tables.py (--static), plus
atlas_cells.json for atlases only seen at runtime (logged UVs, VT1 fonts etc.).
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# image -> [[x0, y0, x1, y1], ...] cell rectangles in original texels, upright PNG coordinates. Taken from the
# axis-aligned UV rectangles the game draws with each texture (logged at runtime over the attract of both
# games; only textures cut on whole texels, nested rectangles dropped). Data, not guesses: atlas_cells.json.
CELLS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'atlas_cells.json')))
PAD = 2
MARGIN_EMPTY = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('prep'); ap.add_argument('orig'); ap.add_argument('final')
    ap.add_argument('--model', required=True)
    ap.add_argument('--static', help='sprite_tables.py output: rects read from the program ROM (take precedence)')
    a = ap.parse_args()
    import upscale
    desc, model, half = upscale.load(a.model, False)
    scale = desc.scale
    n = 0
    cells_by_image = dict(CELLS)
    if a.static and os.path.exists(a.static):
        for k, rs in json.load(open(a.static))['images'].items():
            cells_by_image[k] = [[int(round(v)) for v in r] for r in rs]   # table values are float texels
    for key, cells in cells_by_image.items():
        # nested rectangles (a sub-sprite inside a bigger one) are covered by the outer one
        cells = [c for c in cells if not any(o != c and o[0] <= c[0] and c[2] <= o[2] and o[1] <= c[1] and c[3] <= o[3] for o in cells)]
        p = os.path.join(a.prep, key)
        if not os.path.exists(p) or not os.path.exists(os.path.join(a.final, key)):
            continue
        src = np.asarray(Image.open(p).convert('RGBA'))
        out = np.asarray(Image.open(os.path.join(a.final, key)).convert('RGBA')).copy()
        H0, W0 = src.shape[:2]
        for x0, y0, x1, y1 in cells:
            x0, x1 = max(0, x0), min(W0, x1); y0, y1 = max(0, y0), min(H0, y1)
            if x1 - x0 > 0 and y1 - y0 > 0:
                # empty margin around the cell: colour continues from the edge (no dark fringe from the
                # model), alpha is 0, so each glyph is upscaled on its own on a transparent canvas
                cell = np.pad(src[y0:y1, x0:x1], ((PAD, PAD), (PAD, PAD), (0, 0)), mode='edge')
                if MARGIN_EMPTY:
                    cell = cell.copy(); cell[:PAD, :, 3] = 0; cell[-PAD:, :, 3] = 0; cell[:, :PAD, 3] = 0; cell[:, -PAD:, 3] = 0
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
