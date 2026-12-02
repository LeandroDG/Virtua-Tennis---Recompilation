"""PowerVR2 texture helpers shared by the Virtua Tennis texture extractors.

Decodes twiddled / VQ textures (1555, 565, 4444) and computes the texture hash Flycast uses to look up
custom textures (XXH32 seed 7 over the top mip level, VQ: codebook + top-level indices, XOR the TCW
bits 26..31). Mirrors BaseTextureCacheData::ComputeHash in core/rend/TexCache.cpp.
"""
import struct
import numpy as np
import xxhash

VQ_CB = 2048
VQMIP = [VQ_CB + x for x in (0, 1, 2, 6, 0x16, 0x56, 0x156, 0x556, 0x1556, 0x5556, 0x15556)]
OTHERMIP = [3, 4, 8, 0x18, 0x58, 0x158, 0x558, 0x1558, 0x5558, 0x15558, 0x55558]

# Record layout byte (fmt >> 8): 1 twiddled, 2 twiddled + mips, 3 VQ, 4 VQ + mips, 13 twiddled.
# Pixel format byte (fmt & 0xff): 0 ARGB1555, 1 RGB565, 2 ARGB4444.


def align32(x):
    return (x + 31) & ~31


def log2(v):
    return v.bit_length() - 1


def mip_texels(w, h):
    s = 0
    while True:
        s += w * h
        if w == 1 and h == 1:
            return s
        w, h = max(1, w // 2), max(1, h // 2)


def tex_size(w, h, fmt):
    """Bytes a record occupies in its file (before 32-byte alignment)."""
    t = (fmt >> 8) & 0xff
    if t == 4:
        return VQ_CB + mip_texels(w // 2, h // 2) + 1 if w > 1 else VQ_CB + 1
    if t == 3:
        return VQ_CB + w * h // 4
    if t == 2:
        return mip_texels(w, h) * 2 + 6
    return w * h * 2


def untwiddle_index(w, h):
    """Index into twiddled (Morton) data for each (y, x); rectangles are square blocks along the long side."""
    n = min(w, h)
    ys, xs = np.mgrid[0:h, 0:w]

    def spread(v):
        r = np.zeros_like(v)
        for b in range(11):
            r |= ((v >> b) & 1) << (2 * b)
        return r

    xm, ym = xs % n, ys % n
    return (spread(ym) | (spread(xm) << 1)) + ((xs // n) + (ys // n)) * n * n


def to_rgba(v, pf):
    v = v.astype(np.uint32)
    if pf == 0:
        a = np.where(v & 0x8000, 255, 0)
        r, g, b = (v >> 10) & 31, (v >> 5) & 31, v & 31
        return np.stack([r * 255 // 31, g * 255 // 31, b * 255 // 31, a], -1).astype(np.uint8)
    if pf == 1:
        r, g, b = (v >> 11) & 31, (v >> 5) & 63, v & 31
        return np.stack([r * 255 // 31, g * 255 // 63, b * 255 // 31, np.full_like(v, 255)], -1).astype(np.uint8)
    a, r, g, b = (v >> 12) & 15, (v >> 8) & 15, (v >> 4) & 15, v & 15
    return np.stack([r * 17, g * 17, b * 17, a * 17], -1).astype(np.uint8)


def texture(rom, pos, w, h, fmt):
    """Texture record at rom[pos:] -> (RGBA image in PVR row order, [Flycast hashes]) or (None, [])."""
    t, pf = (fmt >> 8) & 0xff, fmt & 0xff
    if pf > 2:
        return None, []
    lg = log2(w)
    if t in (3, 4):
        if t == 4:
            h = w
        start = VQMIP[lg] if t == 4 else VQ_CB
        cbb, idxb = rom[pos:pos + VQ_CB], rom[pos + start:pos + start + w * h // 4]
        if len(idxb) < w * h // 4:
            return None, []
        hv = xxhash.xxh32(cbb + idxb, seed=7).intdigest()
        cb = np.frombuffer(cbb, '<u2').reshape(256, 4)
        blocks = cb[np.frombuffer(idxb, np.uint8)[untwiddle_index(w // 2, h // 2)]]
        img = np.zeros((h, w), np.uint16)
        img[0::2, 0::2], img[1::2, 0::2] = blocks[..., 0], blocks[..., 1]
        img[0::2, 1::2], img[1::2, 1::2] = blocks[..., 2], blocks[..., 3]
        tcw = ((t == 4) << 31) | (1 << 30) | (pf << 27)
        return to_rgba(img, pf), [hv ^ tcw]
    if t not in (1, 2, 13):
        return None, []
    if t == 2:
        h = w
        top = pos + OTHERMIP[lg] * 2 - 4   # mip chains are stored 4 bytes ahead of the VRAM layout
    else:
        top = pos
    data = rom[top:top + w * h * 2]
    if len(data) < w * h * 2:
        return None, []
    hv = xxhash.xxh32(data, seed=7).intdigest()
    img = to_rgba(np.frombuffer(data, '<u2')[untwiddle_index(w, h)], pf)
    hashes = [hv ^ (pf << 27)]
    if w == h:   # the game binds some twiddled textures with the mipmap bit set and some without
        hashes.append(hashes[0] ^ (1 << 31))
    return img, hashes


def noise(img):
    a = img[..., :3].astype(np.int16)
    return (np.abs(np.diff(a, axis=0)).mean() + np.abs(np.diff(a, axis=1)).mean()) / 2


def record_arrays(epr):
    """Texture record arrays {u16 w, u16 h, u32 fmt, u32 offset, u32 0} in the program ROM, split into
    segments wherever offsets stop being contiguous. -> [(epr offset, [(w, h, fmt, offset), ...])]"""
    sizes = {8, 16, 32, 64, 128, 256, 512, 1024}
    a = np.frombuffer(epr[:len(epr) // 4 * 4], dtype='<u4')
    ok = np.isin(a & 0xffff, list(sizes)) & np.isin(a >> 16, list(sizes))
    s = set(int(i) for i in np.nonzero(ok)[0]
            if i + 3 < len(a) and a[i + 1] < 0x1000 and a[i + 3] == 0 and ((a[i + 1] >> 8) & 0xff) in (1, 2, 3, 4, 13))
    out = []
    for i in sorted(s):
        if i - 4 in s:
            continue
        k = i
        while k + 4 in s:
            k += 4
        recs = [(i * 4 + 16 * j,) + struct.unpack_from('<HHII', epr, i * 4 + 16 * j) for j in range((k - i) // 4 + 1)]
        seg = [recs[0]]
        for prev, cur in zip(recs, recs[1:]):
            if cur[4] - prev[4] == align32(tex_size(*prev[1:4])):
                seg.append(cur)
            else:
                out.append(seg)
                seg = [cur]
        out.append(seg)
    return [(seg[0][0], [r[1:] for r in seg]) for seg in out]
