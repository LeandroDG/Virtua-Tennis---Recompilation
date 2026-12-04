"""Restore the player face textures with a face model (CodeFormer / GFPGAN) on top of the 4x upscale.

  python facefix.py <orig dir> <upscaled dir> <out dir> --model codeformer.pth [--fidelity 1.0] [--strength 0.5] [--small-strength 0.8]

Only the textures listed in FACES are touched; everything else (hands, bodies, clothes) keeps the general
upscale. Each face is mapped onto the FFHQ 512x512 layout with an affine transform from three points (eyes
and mouth centre, measured on the 256x256 original), restored, warped back onto the upscaled texture and
blended in with a feathered oval mask (stronger on the 64x64 faces: there the plain upscale has only smudges
for eyes, and an even mix shows a sharp eye over a blurred one; KEEP_HALF lists the exceptions). The face textures are front-facing photos
stretched to fit the head mesh UVs; the affine transform undoes that stretch for the model and puts it back afterwards.

FACES is keyed by the decoded image name extract.py writes (xxh64 of the original texture), so it depends
only on the ROM. Colour variants of the same face (texture_player_c_*, copies in stage files) are found by
image similarity and reuse the same points.
"""
import argparse
import os

import cv2
import numpy as np
from PIL import Image

# image -> (left eye, right eye, mouth centre) in pixels of the upright 256x256 original
FACES = {
    # Virtua Tennis 2 (comments: the cart file holding the face; file names don't always match the player)
    'c3c370b82b245d58': (97, 51, 159, 51, 128, 131),  # texture_player_DAVENPO.bin
    'f62bde0120d272d6': (96, 106, 160, 106, 128, 162),  # texture_player_DOKIC.bin
    'adaf5812925bbd95': (95, 102, 161, 102, 128, 154),  # texture_player_ENQ.bin
    'aec848537e03f3bd': (88, 57, 168, 57, 128, 134),  # texture_player_HAAS.bin
    'ed68b23f03184698': (96, 58, 160, 58, 128, 144),  # texture_player_HENMAN.bin
    '42d1bdf1abc49490': (101, 100, 156, 100, 128, 167),  # texture_player_KAFI.bin
    'c5f1018abe5e443e': (103, 99, 155, 99, 128, 166),  # texture_player_MBOSS.bin
    'e6816edbd79bab74': (88, 48, 168, 48, 128, 134),  # texture_player_MOYA.bin
    '6abbcbf985ad9a8f': (100, 99, 156, 99, 128, 172),  # texture_player_NORMAN.bin
    'e7897adabe1691f0': (92, 104, 158, 104, 128, 169),  # texture_player_PIERCE.bin
    'f02aac4d6ccdf5dc': (100, 94, 156, 94, 128, 153),  # texture_player_PIO.bin
    'f8b13ed95b0fd63a': (101, 94, 157, 94, 128, 152),  # texture_player_RAFTER.bin
    '61cdf4718ae80865': (102, 101, 157, 101, 128, 165),  # texture_player_SANCHEZ.bin
    '42bb839325eb4d9e': (98, 104, 158, 104, 128, 171),  # texture_player_SELES.bin
    'bf691852e2d6867f': (99, 56, 156, 56, 128, 140),  # texture_player_SERENA.bin
    '58b373c4c656b567': (94, 95, 162, 95, 128, 153),  # texture_player_STE.bin
    '817dcdcf485f2f74': (98, 48, 158, 48, 128, 127),  # texture_player_VENUS.bin
    'c593bab11ec35e7f': (99, 94, 157, 94, 128, 160),  # texture_player_WBOSS.bin
    # Virtua Tennis
    'e1119f5af5dd7213': (95, 69, 161, 69, 128, 147),
    '6e56b541b6832bef': (97, 104, 160, 104, 128, 165),
    'd4b37a7731a46031': (98, 111, 160, 111, 128, 169),
    'c62276f9c12e9623': (84, 59, 172, 59, 128, 121),
    '427adb162c23d1ba': (100, 109, 156, 109, 128, 169),
    'a60b7b640fed1a0c': (97, 95, 160, 95, 128, 165),
    '3958c584bb041534': (96, 119, 160, 119, 128, 177),
    '692144a4e842a46f': (92, 52, 164, 52, 128, 129),
    # Virtua Tennis, 64x64 faces (the ones the attract close-ups use)
    'c3cb95a273e922f0': (91, 108, 163, 109, 128, 190),
    'c073c692db0962b9': (99, 122, 171, 119, 137, 193),
    '739443cb7eb7aa28': (94, 126, 160, 127, 125, 190),
    '6a9a3a6a64031ae3': (100, 119, 174, 119, 136, 198),
    '2f05726eea596d1d': (87, 129, 170, 129, 128, 202),
    '861953d497920e00': (89, 119, 172, 116, 134, 203),
    'a6bc7fd14621f53a': (78, 91, 178, 91, 128, 187),
    'bc55ebde1c7ec0af': (85, 113, 170, 113, 129, 203),
    '6e0f73ea1a311750': (80, 91, 173, 91, 128, 179),
    # Virtua Tennis, 64x64 player faces in the stage files (the attract close-ups bind these)
    '0c82066e34fdec4b': (92, 127, 162, 130, 127, 203),
    '25c94039f8b6749c': (84, 117, 171, 117, 127, 197),
    'e79d407e4178632e': (84, 117, 171, 117, 127, 197),
    '333812763ce2deec': (102, 124, 172, 123, 133, 191),
    'e05fb303016954f7': (102, 123, 170, 122, 133, 189),
    'fb46b28ff39d2159': (93, 128, 163, 131, 128, 203),
}
# 64x64 faces that keep the 50% mix: at 80% the model turns the pale noise on the cheeks into white stubble
KEEP_HALF = {'25c94039f8b6749c', 'e79d407e4178632e'}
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

    os.makedirs(a.out, exist_ok=True)
    faces = find_faces(a.orig)
    for f, p in sorted(faces.items()):
        up = os.path.join(a.up, f)
        if not os.path.exists(up):
            continue
        # the PNGs are stored upright (extract.py flips PVR row order, Flycast flips back on load)
        src = np.asarray(Image.open(os.path.join(a.orig, f)).convert('RGBA'))
        upi = np.asarray(Image.open(up).convert('RGBA')).astype(np.float32)
        pts = np.float32(p).reshape(3, 2) * (src.shape[0] / 256)
        al = cv2.warpAffine(src[..., :3].astype(np.float32), cv2.getAffineTransform(pts, FFHQ), (512, 512),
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
        if a.keep_colour:
            # take only the detail from the face model, keep the upscale's colours (skin tone, eye colour)
            s = a.keep_colour * S
            back = back - cv2.GaussianBlur(back, (0, 0), s) + cv2.GaussianBlur(upi[..., :3], (0, 0), s)
        small = src.shape[0] <= 64 and f[:-4] not in KEEP_HALF
        m = cv2.warpAffine(mask * (a.small_strength if small else a.strength), inv, (W, H), flags=cv2.INTER_LINEAR)[..., None]
        upi[..., :3] = upi[..., :3] * (1 - m) + back * m
        Image.fromarray(upi.clip(0, 255).round().astype(np.uint8), 'RGBA').save(os.path.join(a.out, f))
    print(len(faces), 'face textures restored into', a.out)


if __name__ == '__main__':
    main()
