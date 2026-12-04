"""Extract every texture of Virtua Tennis / Virtua Tennis 2 straight from the original ROM zip.

Writes <image xxh64>.png (flipped vertically, as Flycast flips custom textures on load) and manifest.json
mapping each image to the Flycast texture hashes it replaces. Output depends only on the ROM.

  python extract.py vtenis2c.zip -o out/vt2/orig
  python extract.py vtennis.zip  -o out/vt1/orig

VT2: the program ROM holds a cart file table (0xE6B10: {u32 off, u32 size, char name[32]}) and texture
record arrays. Each texture_*/sprite_* file is matched to the array whose packed size + 0x20 equals the file
size (offsets are file-relative); when several arrays fit, the one whose textures decode smoothest wins.

VT1: no named file table. The record arrays use absolute addresses of fixed RAM load buffers, filled by DMA
from fixed 1 MB-aligned cart blocks; VT1_BLOCKS maps each array to its block.
"""
import argparse
import json
import os
import struct
import sys
import zipfile

import numpy as np
import xxhash
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pvrtex import align32, noise, record_arrays, tex_size, texture

GAME_IDS = {'vt2': '_POWER_SMASH_2_-----------', 'vt1': '_POWER_SMASH_--------------'}
VT1_BLOCKS = {0xc7ea0: 0x1000000, 0xc9630: 0x1a00000, 0xc9dd0: 0x1e00000, 0xca550: 0x2200000,
              0xcac50: 0x2600000, 0xcb2d0: 0x2a00000, 0x185ed0: 0x3000000, 0x1861f0: 0x3400000}


def load_cart(path):
    """-> (game, program ROM, cart address space image)"""
    z = zipfile.ZipFile(path)
    names = z.namelist()
    epr = z.read(next(n for n in names if n.startswith('epr')))
    mpr = sorted((n for n in names if n.startswith('mpr')), key=lambda n: int(n.rsplit('.ic', 1)[1].rstrip('s')))
    if any(n.endswith('s') for n in mpr):
        # VT2: chips are 16-bit interleaved pairs (ic17s + ic18, ...) mapped from cart 0x1000000
        def il16(a, b):
            return np.stack([np.frombuffer(a, np.uint16), np.frombuffer(b, np.uint16)], 1).tobytes()
        body = b''.join(il16(z.read(mpr[i]), z.read(mpr[i + 1])) for i in range(0, len(mpr) - 1, 2))
        return 'vt2', epr, epr + bytes(0x1000000 - len(epr)) + body
    return 'vt1', epr, epr + bytes(0x800000 - len(epr)) + b''.join(z.read(n) for n in mpr)


def vt2_sources(epr, rom):
    files = []
    for p in range(0xE6B10, 0xEDB18, 40):
        off, size = struct.unpack_from('<II', epr, p)
        name = epr[p + 8:p + 40].split(b'\0')[0].decode('latin1')
        if name.startswith(('texture', 'sprite')):
            files.append((off, size, name))
    layouts = {}
    for _, r in record_arrays(epr):
        b0 = r[0][3]
        if b0 != 0 and b0 < 0x0c000000:
            continue
        layouts.setdefault(tuple((w, h, f, o - b0) for w, h, f, o in r), None)
    for fo, fs, fn in files:
        fits = [r for r in layouts if align32(r[-1][3] + tex_size(*r[-1][:3])) + 0x20 == fs]
        if not fits:
            continue

        def score(r):
            ns = [noise(img) for img, _ in (texture(rom, fo + o, w, h, f) for w, h, f, o in r[:12]) if img is not None]
            return float(np.mean(ns)) if ns else 1e9
        best = min(fits, key=score)
        yield fn, [(fo + o, w, h, f) for w, h, f, o in best]


def vt1_sources(epr, rom):
    for addr, r in record_arrays(epr):
        if addr in VT1_BLOCKS:
            base = VT1_BLOCKS[addr] - r[0][3]
            yield 'array_%x' % addr, [(base + o, w, h, f) for w, h, f, o in r]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rom')
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    game, epr, rom = load_cart(a.rom)
    os.makedirs(a.out, exist_ok=True)
    manifest = {}
    for source, recs in (vt2_sources if game == 'vt2' else vt1_sources)(epr, rom):
        for i, (pos, w, h, f) in enumerate(recs):
            img, hashes = texture(rom, pos, w, h, f)
            if img is None:
                continue
            key = xxhash.xxh64(img.tobytes()).hexdigest() + '.png'
            if key not in manifest:
                Image.fromarray(np.ascontiguousarray(img[::-1]), 'RGBA').save(os.path.join(a.out, key))
                manifest[key] = dict(source=source, index=i, w=w, h=img.shape[0], fmt=f, hashes=[])
            manifest[key]['hashes'] += ['%08x' % x for x in hashes if '%08x' % x not in manifest[key]['hashes']]
    json.dump(dict(game=game, game_id=GAME_IDS[game], images=manifest), open(os.path.join(a.out, 'manifest.json'), 'w'), indent=0)
    if len(manifest) < 500:
        sys.exit(f'{a.rom}: only {len(manifest)} textures found; this does not look like the expected '
                 'Virtua Tennis (vtennis.zip) / Virtua Tennis 2 (vtenis2c.zip) MAME romset')
    print(f"{game}: {len(manifest)} images, {sum(len(v['hashes']) for v in manifest.values())} hashes")


if __name__ == '__main__':
    main()
