"""Restore the player face textures with a face model (CodeFormer / GFPGAN) on top of the 4x upscale.

  python facefix.py <orig dir> <upscaled dir> <out dir> --model codeformer.pth [--fidelity 1.0] [--strength 0.5] [--small-strength 0.8]

Only the textures listed in FACES, PHOTO_FACES and EXTRA_HEADS are touched; everything else (hands, bodies, clothes) keeps the general
upscale. Each face is mapped onto the FFHQ 512x512 layout with an affine transform from three points (eyes
and mouth centre, measured on the 256x256 original), restored, warped back onto the upscaled texture and
blended in with a feathered oval mask (stronger on the 64x64 faces: there the plain upscale has only smudges
for eyes, and an even mix shows a sharp eye over a blurred one; KEEP_HALF lists the exceptions). The face textures are front-facing photos
stretched to fit the head mesh UVs; the affine transform undoes that stretch for the model and puts it back afterwards.

The tables live in faces.json (head_faces = FACES, keep_half, photo_faces, extra_heads), keyed by the
decoded image name extract.py writes (xxh64 of the original texture), so they depend only on the ROM. Colour variants of the same face (texture_player_c_*, copies in stage files) are found by
image similarity and reuse the same points.

PHOTO_FACES and EXTRA_HEADS add faces that are not player head textures: the player photos in the menus and
the 64x64 heads of the other characters (several faces per texture, points in original pixels).
"""
import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image

# per-texture data (points measured on the originals, exceptions): faces.json next to this script
DATA = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'faces.json'), encoding='utf-8'))
FACES = {k: tuple(v) for k, v in DATA['head_faces'].items()}   # image -> points on the 256x256 original
KEEP_HALF = set(DATA['keep_half'])
PHOTO_FACES, EXTRA_HEADS = DATA['photo_faces'], DATA['extra_heads']   # image -> [points in original pixels]
PHOTO_DEDITHER, PHOTO_KEEP_COLOUR = DATA['photo_dedither'], DATA['photo_keep_colour']
FFHQ = np.float32([[192.98, 239.95], [318.90, 240.19], [257.2, 371.3]])
SIMILAR = 0.95


def gray64(img):
    a = np.asarray(img.convert('L').resize((64, 64), Image.BILINEAR), np.float32)
    a -= a.mean()
    n = np.linalg.norm(a)
    return a / n if n else a


def find_faces(orig):
    """-> {image file: points}, adding colour variants / copies of the listed faces."""
    refs = {}
    for k, p in FACES.items():
        f = os.path.join(orig, k + '.png')
        if os.path.exists(f):
            refs[k + '.png'] = (gray64(Image.open(f)), p)
    out = {k: p for k, (_, p) in refs.items()}
    for f in sorted(os.listdir(orig)):
        if not f.endswith('.png') or f in out:
            continue
        im = Image.open(os.path.join(orig, f))
        if im.size != (256, 256):
            continue
        g = gray64(im)
        best = max(((float((g * r).sum()), p) for r, p in refs.values()), default=(0, None), key=lambda t: t[0])
        if best[0] > SIMILAR:
            out[f] = best[1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('orig')
    ap.add_argument('up')
    ap.add_argument('out')
    ap.add_argument('--model', required=True, help='CodeFormer or GFPGAN weights (spandrel)')
    ap.add_argument('--fidelity', type=float, default=1.0, help='CodeFormer weight: 1 keeps the input face, 0 = most restored')
    ap.add_argument('--strength', type=float, default=0.5, help='blend of the restored face over the upscale (0..1)')
    ap.add_argument('--small-strength', type=float, default=0.8, help='same, for the 64x64 faces')
    ap.add_argument('--keep-colour', type=float, default=2.0,
                    help='keep colours below this scale (original texels) from the upscale; 0 = model colours')
    a = ap.parse_args()

    import torch
    import spandrel
    try:
        import spandrel_extra_arches
        spandrel_extra_arches.install()
    except ImportError:
        pass
    torch.use_deterministic_algorithms(True, warn_only=True)
    dev = 'cuda' if torch.cuda.is_available() else 'xpu' if hasattr(torch, 'xpu') and torch.xpu.is_available() else 'cpu'
    model = spandrel.ModelLoader().load_from_file(a.model).to(dev).eval()
    is_cf = 'CodeFormer' in type(model.model).__name__

    mask = np.zeros((512, 512), np.float32)
    cv2.ellipse(mask, (256, 290), (175, 225), 0, 0, 360, 1, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 25)
    # the oval reaches past the bottom of the 512 window (chin), and the mask is 0 outside the window when it
    # is warped back: fade it to 0 over the last 64 rows so the blend has no hard line under the chin
    t = np.clip((511 - np.arange(512, dtype=np.float32)) / 64, 0, 1)
    mask *= (t * t * (3 - 2 * t))[:, None]

    os.makedirs(a.out, exist_ok=True)
    def restore(src, upi, pts, strength, keep, dedither=0):
        """one face: pts = left eye, right eye, mouth centre in original texels (3x2); upi is changed in place"""
        s3 = src[..., :3].astype(np.float32)
        if dedither:
            s3 = cv2.GaussianBlur(s3, (0, 0), dedither)
        al = cv2.warpAffine(s3, cv2.getAffineTransform(pts, FFHQ), (512, 512),
                            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        x = torch.from_numpy(al / 255).permute(2, 0, 1)[None].float().to(dev)
        with torch.no_grad():
            y = model.model(x, weight=a.fidelity) if is_cf else model(x)
        y = y[0] if isinstance(y, (tuple, list)) else y
        r = y[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255
        S = upi.shape[0] / src.shape[0]
        inv = cv2.invertAffineTransform(cv2.getAffineTransform(pts * S, FFHQ))
        H, W = upi.shape[:2]
        back = cv2.warpAffine(r, inv, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        if keep:
            # take only the detail from the face model, keep the upscale's colours (skin tone, eye colour)
            s = keep * S
            back = back - cv2.GaussianBlur(back, (0, 0), s) + cv2.GaussianBlur(upi[..., :3], (0, 0), s)
        m = cv2.warpAffine(mask * strength, inv, (W, H), flags=cv2.INTER_LINEAR)[..., None]
        upi[..., :3] = upi[..., :3] * (1 - m) + back * m

    # the PNGs are stored upright (extract.py flips PVR row order, Flycast flips back on load)
    load = lambda d, f: np.asarray(Image.open(os.path.join(d, f)).convert('RGBA'))
    faces = find_faces(a.orig)
    for f, p in sorted(faces.items()):
        if not os.path.exists(os.path.join(a.up, f)):
            continue
        src, upi = load(a.orig, f), load(a.up, f).astype(np.float32)
        small = src.shape[0] <= 64 and f[:-4] not in KEEP_HALF
        restore(src, upi, np.float32(p).reshape(3, 2) * (src.shape[0] / 256), a.small_strength if small else a.strength,
                a.keep_colour)
        Image.fromarray(upi.clip(0, 255).round().astype(np.uint8), 'RGBA').save(os.path.join(a.out, f))
    photos = 0
    for table, keep, dedither in ((PHOTO_FACES, a.keep_colour and PHOTO_KEEP_COLOUR, PHOTO_DEDITHER),
                                  (EXTRA_HEADS, a.keep_colour, 0)):
        for k, pl in sorted(table.items()):
            f = k + '.png'
            if f in faces or not os.path.exists(os.path.join(a.up, f)) or not os.path.exists(os.path.join(a.orig, f)):
                continue
            src, upi = load(a.orig, f), load(a.up, f).astype(np.float32)
            for p in pl:
                restore(src, upi, np.float32(p).reshape(3, 2), a.small_strength, keep, dedither)
            Image.fromarray(upi.clip(0, 255).round().astype(np.uint8), 'RGBA').save(os.path.join(a.out, f))
            photos += 1
    print(len(faces), 'face textures and', photos, 'photo / extra head textures restored into', a.out)


if __name__ == '__main__':
    main()
