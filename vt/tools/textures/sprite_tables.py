"""Static extraction of 2D sprite rectangles from the Virtua Tennis 2 (vtenis2c) program ROM.

  python sprite_tables.py <vtenis2c.zip> <manifest.json from extract.py> -o sprite_rects_static_vt2.json

Output: {"images": {image.png: [[x0,y0,x1,y1],...]}, ...} in texels, UPRIGHT PNG coordinates (y down, as the
PNGs written by extract.py; PVR v = h - y).

Sources (all in the epr, RAM = epr offset + 0x0C020000):
 B  quad records, 0x6C bytes: {u32 texid, f32 texW, f32 texH, 4 x {f32 x,y,z,u,v; u32 argb}} (self describing)
 C  rect tables {f32 x,y,w,h} copied to the stack and passed to sprite_init 0x0C053B86 / 0x0C053A64(obj, texid, table, idx);
    texid is an immediate in the caller, recovered with a small constant-propagation sweep of the code
 A  one table {f32 x0,y0,x1,y1} at 0x19B180 (sprite_COMMON_spr_start)
texid = index into the global texture record table at epr 0x13B3C0 (16-byte records).
"""
import argparse, collections, json, math, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xxhash
from extract import load_cart
from pvrtex import record_arrays, align32, tex_size, texture

BASE, TEXTAB, CODE_END = 0x0C020000, 0x13B3C0, 0xE0000
SPRITE_INIT = {0x0C053B86, 0x0C053A64}
DLO, DHI = 0x0C0E0000, 0x0C1D0000


def sx(v, b):
    return v - (1 << b) if v & (1 << (b - 1)) else v


def scan_quads(epr):
    u = np.frombuffer(epr, np.uint32); f = np.frombuffer(epr, np.float32)
    p2 = [float(1 << k) for k in range(3, 11)]
    out = []
    for i in np.where((u[:-27] < 0x4000) & np.isin(f[1:-26], p2) & np.isin(f[2:-25], p2))[0]:
        v = []
        for k in range(4):
            b = i + 3 + k * 6
            t = [float(x) for x in f[b:b + 5]]
            if not all(math.isfinite(x) and abs(x) < 4096 and (x == 0 or abs(x) > 1e-3) for x in t):
                break
            v.append(t)
        else:
            out.append((int(i) * 4, int(u[i]), float(f[i + 1]), float(f[i + 2]), v))
    return out


def sweep(epr):
    """-> [(pc, texid, table epr offset, byte size or None)] for every sprite_init call with known args"""
    R = [None] * 16; out = []; stack = {}; R[15] = ('sp', 0)

    def add(v, d):
        if isinstance(v, int): return (v + d) & 0xffffffff
        if isinstance(v, tuple): return ('sp', v[1] + d)
        return None

    def step(pc, op):
        n = (op >> 8) & 15; m = (op >> 4) & 15; h = op >> 12; lo = op & 15
        if h == 0xE: R[n] = sx(op & 0xff, 8) & 0xffffffff
        elif h == 0x9:
            t = pc + 4 + (op & 0xff) * 2 - BASE
            R[n] = sx(struct.unpack_from('<H', epr, t)[0], 16) & 0xffffffff
        elif h == 0xD:
            t = (pc & ~3) + 4 + (op & 0xff) * 4 - BASE
            R[n] = struct.unpack_from('<I', epr, t)[0]
        elif h == 6 and lo == 3: R[n] = R[m]
        elif h == 6 and lo == 6:                       # mov.l @Rm+,Rn
            R[n] = None
            if m == 15 and n != 15: R[15] = add(R[15], 4)
        elif h == 7: R[n] = add(R[n], sx(op & 0xff, 8))
        elif h == 3 and lo == 8: R[n] = add(R[n], -sx(R[m], 32)) if isinstance(R[m], int) else None
        elif h == 3 and lo == 0xC: R[n] = add(R[n], sx(R[m], 32)) if isinstance(R[m], int) else None
        elif h == 2 and lo in (4, 5, 6):                                        # pre-decrement store
            if n == 15 and not isinstance(R[15], tuple): R[15] = ('sp', 0); stack.clear()
            R[n] = add(R[n], -(1 << (lo - 4)))
        elif op in (0x4F22, 0x4F02, 0x4F12, 0x4F52, 0x4F62):
            if not isinstance(R[15], tuple): R[15] = ('sp', 0); stack.clear()
            R[15] = add(R[15], -4)
        elif op in (0x4F26, 0x4F06, 0x4F16, 0x4F56, 0x4F66): R[15] = add(R[15], 4)
        elif (op & 0xff00) == 0xC700: R[0] = (pc & ~3) + 4 + (op & 0xff) * 4
        elif h in (6, 5, 3): R[n] = None
        elif h == 4 and (op & 0xff) not in (0x0B, 0x2B, 0x0E, 0x1E, 0x2E, 0x3E, 0x0A, 0x1A, 0x2A, 0x5A, 0x6A): R[n] = None
        elif h == 0 and lo in (2, 0xA, 0xC, 0xD, 0xE, 0xF, 9, 7): R[n] = None
        elif (op & 0xff00) in (0xC900, 0xCA00, 0xCB00, 0xC400, 0xC500, 0xC600, 0x8400, 0x8500): R[0] = None

    pc = BASE
    while pc < BASE + CODE_END:
        op, = struct.unpack_from('<H', epr, pc - BASE)
        call = None
        if (op & 0xf0ff) == 0x400B: call = R[(op >> 8) & 15]; iscall = True
        elif (op & 0xf000) == 0xB000: call = pc + 4 + sx(op & 0xfff, 12) * 2; iscall = True
        else: iscall = False
        if iscall:
            step(pc + 2, struct.unpack_from('<H', epr, pc + 2 - BASE)[0])
            if isinstance(R[2], int) and DLO <= R[2] < DHI and isinstance(R[1], tuple) \
                    and isinstance(R[0], int) and 0 < R[0] < 0x1000:
                stack[R[1][1]] = (R[2] - BASE, R[0])               # block copy(r2 src, r1 dst, r0 len)
            if call in SPRITE_INIT and isinstance(R[5], int) and R[5] < 0x4000:
                tab = None
                if isinstance(R[6], tuple): tab = stack.get(R[6][1])
                elif isinstance(R[6], int) and DLO <= R[6] < DHI: tab = (R[6] - BASE, None)
                out.append((pc, R[5], tab))
            for k in range(8): R[k] = None
            pc += 4; continue
        if op == 0x000B or (op & 0xf0ff) == 0x402B:              # rts / jmp: new function
            pc += 4; R = [None] * 16; R[15] = ('sp', 0); stack = {}; continue
        step(pc, op); pc += 2
    return out


def texid_images(epr, rom, manifest):
    """texid -> {'w','h','images': [(png, source file, index)]}; several files can share one slot layout"""
    ftab = []
    for p in range(0xE6B10, 0xEDB18, 40):
        off, size = struct.unpack_from('<II', epr, p)
        name = epr[p + 8:p + 40].split(b'\0')[0].decode('latin1')
        if name.startswith(('texture', 'sprite')): ftab.append((off, size, name))
    out = {}
    for addr, r in record_arrays(epr):
        if addr < TEXTAB or (addr - TEXTAB) % 16: continue
        b0 = r[0][3]
        size = align32(r[-1][3] - b0 + tex_size(*r[-1][:3])) + 0x20
        cands = [(fo, fn) for fo, fs, fn in ftab if fs == size] if b0 == 0 else []
        for k, (w, h, f, o) in enumerate(r):
            imgs = []
            for fo, fn in cands:
                img, _ = texture(rom, fo + o, w, h, f)
                if img is None: continue
                key = xxhash.xxh64(img.tobytes()).hexdigest() + '.png'
                if key in manifest: imgs.append((key, fn, k))
            out[(addr - TEXTAB) // 16 + k] = dict(w=w, h=h, images=imgs)
    return out


def main_vt1(a, epr, rom):
    """VT1: rect tables {f32 x,y,w,h} passed straight from ROM to sprite_init 0x0C0665E0(obj, texid, table, flags);
    texid = index into the contiguous record table at epr 0x185ED0 (extract.py arrays 185ed0 + 1861f0)."""
    global CODE_END, DLO, DHI, SPRITE_INIT
    CODE_END, DLO, DHI, SPRITE_INIT = 0xA0000, 0x0C0A0000, 0x0C1B0000, {0x0C0665E0}
    manifest = json.load(open(a.manifest))['images']
    rev = {(v['source'], v['index']): k for k, v in manifest.items()}
    f = np.frombuffer(epr, np.float32)
    calls = [(tid, tab[0]) for _, tid, tab in sweep(epr) if tab]
    starts = {t for _, t in calls}
    images = collections.defaultdict(set); detail = {}
    for tid, off in sorted(set(calls)):
        w, h = struct.unpack_from('<HH', epr, 0x185ED0 + 16 * tid)
        src = ('array_185ed0', tid) if tid < 50 else ('array_1861f0', tid - 50) if tid < 75 else None
        key = rev.get(src)                                # ids >= 75: arrays 186380/186440, cart block not known to extract.py
        if key is None and src:                                 # identical image stored under another source
            from extract import vt1_sources
            for name, recs in vt1_sources(epr, rom):
                if name == src[0]:
                    img, _ = texture(rom, *recs[src[1]])
                    key = xxhash.xxh64(img.tobytes()).hexdigest() + '.png' if img is not None else None
        rows = []; o = off
        while True:
            x, y, ww, hh = [float(t) for t in f[o // 4:o // 4 + 4]]
            if not (x == int(x) and y == int(y) and x >= 0 and y >= 0 and ww > 0 and hh > 0 and x + ww <= w and y + hh <= h): break
            rows.append((x, y, x + ww, y + hh)); o += 16
            if o in starts: break
        detail['%d@%x' % (tid, off)] = dict(w=w, h=h, image=key, rects=[list(r) for r in rows])
        if key: images[key] |= set(rows)
    json.dump(dict(coords='upright PNG texels [x0,y0,x1,y1]; PVR v = h - y',
                   images={k: [list(r) for r in sorted(v)] for k, v in sorted(images.items())}, tables=detail), open(a.o, 'w'), indent=0)
    print(f'vt1: tables {len(detail)}  images {len(images)}  rects {sum(len(v) for v in images.values())}')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('rom'); ap.add_argument('manifest'); ap.add_argument('-o', required=True)
    a = ap.parse_args()
    game, epr, rom = load_cart(a.rom)
    if game == 'vt1':
        return main_vt1(a, epr, rom)
    manifest = json.load(open(a.manifest))['images']
    ids = texid_images(epr, rom, manifest)
    f = np.frombuffer(epr, np.float32)
    byid = collections.defaultdict(list)          # texid -> [(rect, kind, epr offset)]
    for off, tid, tw, th, v in scan_quads(epr):
        e = ids.get(tid)
        if tid == 0 or not e: continue
        us = [q[3] for q in v]; vs = [q[4] for q in v]
        r = [min(us), min(vs), max(us), max(vs)]
        if r[0] < 0 or r[1] < 0 or r[2] > max(tw, e['w']) or r[3] > max(th, e['h']) or r[0] == r[2] or r[1] == r[3]: continue
        byid[tid].append((r, 'B', off))
    unbound = 0; seen = set()
    for pc, tid, tab in sweep(epr):
        if tab is None: unbound += 1; continue
        if (tid, tab) in seen: continue
        seen.add((tid, tab))
        off, size = tab
        e = ids.get(tid)
        n = size // 16 if size else 64
        for k in range(n):
            x, y, w, h = [float(t) for t in f[off // 4 + k * 4: off // 4 + k * 4 + 4]]
            good = all(math.isfinite(t) and t == int(t) for t in (x, y, w, h)) and x >= 0 and y >= 0 and w > 0 and h > 0 \
                and (not e or (x + w <= e['w'] and y + h <= e['h']))
            if not good:
                if size: continue
                break
            byid[tid].append(([x, y, x + w, y + h], 'C', off + k * 16))
    images = collections.defaultdict(list); detail = {}
    for tid, rs in sorted(byid.items()):
        e = ids.get(tid)
        uniq = sorted({tuple(r) for r, _, _ in rs})
        detail[tid] = dict(w=e['w'] if e else None, h=e['h'] if e else None, files=sorted({fn + ':%d' % k for _, fn, k in e['images']}) if e else [],
                           rects=[list(r) for r in uniq], kinds=sorted({k for _, k, _ in rs}))
        for key in sorted({i[0] for i in (e['images'] if e else [])}):
            images[key] = sorted({tuple(r) for r in images[key]} | set(uniq))
    # format A: the one {x0,y0,x1,y1} table (sprite_COMMON_spr_start, texture 0)
    a_rects = [[float(t) for t in f[(0x19B180 + 16 * k) // 4:(0x19B180 + 16 * k) // 4 + 4]] for k in range(9)]
    for key, v in manifest.items():
        if v['source'] == 'sprite_COMMON_spr_start.bin' and v['index'] == 0:
            images[key] = sorted({tuple(r) for r in images[key]} | {tuple(r) for r in a_rects})
    out = dict(coords='upright PNG texels [x0,y0,x1,y1]; PVR v = h - y', images={k: [list(r) for r in v] for k, v in sorted(images.items())},
               by_texid=detail)
    json.dump(out, open(a.o, 'w'), indent=0)
    nb = sum(1 for rs in byid.values() for r in rs if r[1] == 'B'); nc = sum(1 for rs in byid.values() for r in rs if r[1] == 'C')
    print(f'texids {len(byid)}  B quads {nb}  C rects {nc}  sprite_init calls without table {unbound}')
    print(f'images {len(images)}  rects {sum(len(v) for v in images.values())}  '
          f'texids with no image {sum(1 for t in byid if not ids.get(t) or not ids[t]["images"])}')


if __name__ == '__main__':
    main()
