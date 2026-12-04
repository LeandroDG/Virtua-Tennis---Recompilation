"""Pre/post steps around the upscaler for textures with transparency (deterministic).
prep <src> <dst>: copy every PNG; transparent pixels take the colour of the nearest opaque pixel so the
                  model does not smear the key colour into edges.
post <orig> <up> <dst>: textures whose source alpha is only 0/255 get the upscaled alpha thresholded at
                  128 (keeps 1-bit cut-outs crisp); others keep the smooth alpha."""
import sys, os, numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pool import pmap  # noqa: E402

def prep_one(s, d):
    im = np.asarray(Image.open(s).convert('RGBA')).copy()
    a = im[..., 3]
    if a.min() < 255 and a.max() > 0:
        _, (iy, ix) = distance_transform_edt(a == 0, return_indices=True)
        im[..., :3] = im[iy, ix, :3]
    Image.fromarray(im, 'RGBA').save(d)

def prep(src, dst):
    os.makedirs(dst, exist_ok=True)
    fs = [f for f in sorted(os.listdir(src)) if f.endswith('.png')]
    pmap(prep_one, [os.path.join(src, f) for f in fs], [os.path.join(dst, f) for f in fs])

def post_one(o, up, d):
    o = np.asarray(Image.open(o).convert('RGBA'))[..., 3]
    u = Image.open(up)
    if u.mode == 'RGBA' and set(np.unique(o)) <= {0, 255}:
        x = np.asarray(u).copy(); x[..., 3] = np.where(x[..., 3] >= 128, 255, 0)
        u = Image.fromarray(x, 'RGBA')
    u.save(d)

def post(orig, up, dst):
    os.makedirs(dst, exist_ok=True)
    # files missing in orig are stale leftovers of an older run
    fs = [f for f in sorted(os.listdir(up)) if f.endswith('.png') and os.path.exists(os.path.join(orig, f))]
    pmap(post_one, [os.path.join(orig, f) for f in fs], [os.path.join(up, f) for f in fs], [os.path.join(dst, f) for f in fs])

if __name__ == '__main__':
    {'prep': prep, 'post': post}[sys.argv[1]](*sys.argv[2:])
