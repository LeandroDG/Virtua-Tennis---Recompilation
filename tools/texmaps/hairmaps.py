# Hair maps for the players' head textures: <hash>.mul.png (the painted sheen flattened) and
# <hash>.mat.png (matte, no highlight) over the hair, found automatically (not the face's skin
# tone, touching the top or the sides), plus a review sheet.
import json, sys, os, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
# the HD pack the maps are painted over (installed by tools-tex/install.py)
HD_PACK = {'vt1': 'C:/Users/leand/Documents/VirtuaTennis-Recomp-win64/sandbox/data/textures/_POWER_SMASH_--------------',
           'vt2': 'C:/Users/leand/Documents/VirtuaTennis-Recomp-win64/sandbox/data/textures/_POWER_SMASH_2_-----------'}
# (high foreheads: the hair stops higher)
FOREHEAD = {'5d9960f5': 0.06, '61208173': 0.05, 'f9c3130b': 0.12, '1f7f03ea': 0.3, 'bac47014': 0.3}
# (hair the colour can't tell from the skin, marked by eye: rectangles x0, y0, x1, y1 in the texture)
EXTRA = {'f049932e': [(0.0, 0.05, 0.17, 0.6), (0.83, 0.05, 1.0, 0.6), (0.0, 0.0, 0.3, 0.27), (0.7, 0.0, 1.0, 0.27)]}
MD = float(os.environ.get('HAIR_MD', '6'))

def hair_mask(a, pure, ears=False):
    h, w, _ = a.shape
    if pure:
        return np.ones((h, w), bool)
    lum = a.mean(2)
    # the skin: the face's middle (cheeks, nose, mouth) and its spread (Mahalanobis distance)
    c = a[int(h*.45):int(h*.72), int(w*.3):int(w*.7)].reshape(-1, 3)
    mu = np.median(c, 0)
    dd = np.abs(c - mu).sum(1); c = c[dd < np.percentile(dd, 70)]
    inv = np.linalg.inv(np.cov(c.T) + np.eye(3) * 2e-4)
    x = a.reshape(-1, 3) - c.mean(0)
    md = np.sqrt(np.einsum('ij,jk,ik->i', x, inv, x)).reshape(h, w)
    # (darker than the skin, or another hue: blond; not just the skin's own shading)
    sk = c.mean(0); skl = sk.mean()
    chroma = a - lum[..., None]; skc = sk - skl
    dc = np.sqrt(((chroma - skc) ** 2).sum(2))
    cand = (md > MD) & (lum < 0.72) & ((lum < skl * 0.78) | (dc > 0.07))
    # (thin bridges, eyebrows to the hairline, cut)
    cand = ndimage.binary_opening(cand, iterations=max(1, w // 128))
    lab, n = ndimage.label(cand)
    border = set(np.unique(lab[:2])) | set(np.unique(lab[:int(h*0.6), :2])) | set(np.unique(lab[:int(h*0.6), -2:]))
    border.discard(0)
    m = np.isin(lab, list(border))
    # only the upper 3/4 (neck and shoulders below)
    m[int(h * 0.8):] = False
    if ears:
        # (the back of the head: the hair is at the top, between the ears)
        keep = np.zeros_like(m); keep[:int(h * 0.45), int(w * 0.2):int(w * 0.8)] = True
        m &= keep
    m = ndimage.binary_closing(np.pad(m, 3, mode='edge'), iterations=2)[3:-3, 3:-3]
    m = ndimage.binary_fill_holes(m) & (lum < 0.72)
    # (gaps across the hair, a parting, a lighter seam column: closed sideways in the hair's rows)
    top = np.zeros_like(m); top[:int(h * 0.45)] = True
    closed = ndimage.binary_closing(np.pad(m, ((0, 0), (w // 16, w // 16)), mode='wrap'),
                                    structure=np.ones((1, max(3, w // 16)), bool))[:, w // 16:-(w // 16)]
    m = m | (closed & top)
    if m.mean() < 0.02:
        return np.zeros((h, w), bool)
    return m

def maps(a, m, hd=None, keep=None):
    soft = np.clip(ndimage.gaussian_filter(np.pad(m.astype(float), 3, mode='edge'), 1.0)[3:-3, 3:-3], 0, 1)
    if hd is not None:
        # The mask found on the original, refined on the HD pixels: definite hair inside it, definite
        # skin outside it, and along its edge (a band a few original texels wide) each HD pixel
        # classified against the skin (same model as hair_mask, on the HD image)
        H, W, _ = hd.shape
        up = lambda x: np.asarray(Image.fromarray((x * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), float) / 255
        k = max(1, a.shape[1] // 64)
        inner = up(ndimage.binary_erosion(m, iterations=k).astype(float)) > 0.5
        outer = up(ndimage.binary_dilation(m, iterations=k).astype(float)) > 0.5
        c = hd[int(H*.45):int(H*.72), int(W*.3):int(W*.7)].reshape(-1, 3)
        mu = np.median(c, 0); dd = np.abs(c - mu).sum(1); c = c[dd < np.percentile(dd, 70)]
        inv = np.linalg.inv(np.cov(c.T) + np.eye(3) * 2e-4)
        x = hd.reshape(-1, 3) - c.mean(0)
        md = np.sqrt(np.einsum('ij,jk,ik->i', x, inv, x)).reshape(H, W)
        keep_hd = up(keep.astype(float)) > 0.5 if keep is not None else np.zeros((H, W), bool)
        lumh = hd.mean(2)
        hairish = (md > MD) & (lumh < 0.72)
        hairish = ndimage.binary_opening(hairish, iterations=2)
        m = inner | (outer & (hairish | keep_hd))
        m = ndimage.binary_fill_holes(m)
        soft = np.clip(ndimage.gaussian_filter(m.astype(float), 1.5), 0, 1)
        a = hd
    L = a @ np.array([0.2126, 0.7152, 0.0722])
    lit = m & (L > 0.06)
    base = np.percentile(L[lit], 25) if lit.any() else 0.1
    dark = base < 0.15
    k, s = (0.55, 0.95) if dark else (0.75, 1.0)
    target = np.minimum(base + np.maximum(L - base, 0) * k, L) * s
    mul = np.where(L > 1e-3, target / np.maximum(L, 1e-3), 1.0)
    enc = np.clip(mul * 128, 0, 255)
    A = (soft * 255).astype(np.uint8)
    mulimg = np.dstack([enc, enc, enc, A]).astype(np.uint8)
    one = np.ones_like(A)
    matimg = np.dstack([one * 240, one * 16, one * 200, A]).astype(np.uint8)
    res = np.clip(a * (1 + (mul - 1) * soft)[..., None], 0, 1)
    return mulimg, matimg, res

def run(game, gameid, picks, pure, outdir, sheet, ears=()):
    m = json.load(open(f'D:/vt-out/{game}-tex/orig/manifest.json'))
    faces = dict(json.load(open(os.path.join(os.path.dirname(__file__), 'faces.json')))[game]) if picks and isinstance(picks[0], int) else None
    flist = json.load(open(os.path.join(os.path.dirname(__file__), 'faces.json')))[game]
    keys = [flist[i][0] for i in picks] + list(pure)
    earkeys = {flist[i][0] for i in ears}
    os.makedirs(outdir, exist_ok=True)
    tiles = []
    for key in keys:
        v = m[key]
        # (the ROM images are written flipped, like the dumps: our loader flips them back alike)
        a = np.asarray(Image.open(f'D:/vt-out/{game}-tex/orig/{key}').convert('RGB'), float) / 255
        mk = hair_mask(a, key in pure, key in earkeys)
        cut = FOREHEAD.get(v['hashes'][0])
        if cut is not None:
            mk[int(mk.shape[0] * cut):, int(mk.shape[1] * 0.15):int(mk.shape[1] * 0.85)] = False
        for x0, y0, x1, y1 in EXTRA.get(v['hashes'][0], []):
            mk[int(mk.shape[0] * y0):int(mk.shape[0] * y1), int(mk.shape[1] * x0):int(mk.shape[1] * x1)] = True
        if not mk.any():
            continue
        hdpath = os.path.join(HD_PACK[game], v['hashes'][0] + '.png')
        hd = np.asarray(Image.open(hdpath).convert('RGB'), float) / 255 if os.path.exists(hdpath) else None
        if hd is None:
            print('no HD texture for', v['hashes'][0])
        keep = np.zeros_like(mk)
        for x0, y0, x1, y1 in EXTRA.get(v['hashes'][0], []):
            keep[int(mk.shape[0] * y0):int(mk.shape[0] * y1), int(mk.shape[1] * x0):int(mk.shape[1] * x1)] = True
        mulimg, matimg, res = maps(a, mk, hd, keep)
        if hd is not None:
            a = hd
        for hsh in sorted(set(v['hashes'])):
            Image.fromarray(mulimg, 'RGBA').save(f'{outdir}/{hsh}.mul.png', optimize=True)
            Image.fromarray(matimg, 'RGBA').save(f'{outdir}/{hsh}.mat.png', optimize=True)
        mk = np.asarray(Image.fromarray(mk.astype(np.uint8) * 255).resize(a.shape[1::-1]), bool)
        vis = (a * 255).astype(np.uint8).copy()
        vis[mk] = (vis[mk] * 0.45 + np.array([255, 0, 0]) * 0.55).astype(np.uint8)
        tiles.append((v['hashes'][0], [(a*255).astype(np.uint8), vis, (res*255).astype(np.uint8)]))
    S = 96; cols = 4
    rows = (len(tiles) + cols - 1) // cols
    sh = Image.new('RGB', (cols * S * 3 + cols * 6, rows * (S + 12)), (30, 30, 30)); d = ImageDraw.Draw(sh)
    for i, (hsh, ims) in enumerate(tiles):
        x0 = (i % cols) * (S * 3 + 6); y0 = (i // cols) * (S + 12)
        d.text((x0 + 2, y0), f'{i} {hsh}', fill='yellow')
        for j, im in enumerate(ims):
            sh.paste(Image.fromarray(im).resize((S, S)), (x0 + j * S, y0 + 12))
    sh.save(sheet)
    print(game, len(tiles), 'textures')

if __name__ == '__main__':
    root = sys.argv[1]
    vt1_faces = [24,27,28,32,35,36,37,41,47,48,50,51,52,53,56,57,59,61,62,63,64,65,71,75,77]
    vt1_pure = ['8c444b9604ef0544.png']
    run('vt1', 'vtennis', vt1_faces, vt1_pure, f'{root}/vtennis', 'D:/vt-rt-dumps/report/hair_vt1_'+os.environ.get('HAIR_TAG','x')+'.png')
    flist = json.load(open(os.path.join(os.path.dirname(__file__), 'faces.json')))['vt2']
    vt2_heads = [31,33,40,44,50,59,63,64,66,69,70,71,72,73,75,76,77,78,80,81,82,83,84,86,87,89,90,91,92,93,95,97,99,100,101,102,103,104,106,108,109,110,111,112,113,114,115,116,117,119,121,122,128,129,130,136,137,140,141,142]
    vt2_pure = [flist[i][0] for i in (43,57,105,107,120)]
    vt2_ears = [31,33,40,44,50,59,63,69,70,71,72,73,75,76,81,84,86,90,92,93,95,97,99,100,101,103,106,108,109,110,140]
    run('vt2', 'vtenis2c', vt2_heads, vt2_pure, f'{root}/vtenis2c', 'D:/vt-rt-dumps/report/hair_vt2_'+os.environ.get('HAIR_TAG','x')+'.png', vt2_ears)
