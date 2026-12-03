"""Pre/post steps around the upscaler for textures with transparency (deterministic).
prep <src> <dst>: copy every PNG; transparent pixels take the colour of the nearest opaque pixel so the
                  model does not smear the key colour into edges.
post <orig> <up> <dst>: textures whose source alpha is only 0/255 get the upscaled alpha thresholded at
                  128 (keeps 1-bit cut-outs crisp); others keep the smooth alpha."""
import sys, os, numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

def prep(src, dst):
    os.makedirs(dst, exist_ok=True)
    for f in sorted(os.listdir(src)):
        if not f.endswith('.png'): continue
        im = np.asarray(Image.open(os.path.join(src, f)).convert('RGBA')).copy()
        a = im[..., 3]
        if a.min() < 255 and a.max() > 0:
            _, (iy, ix) = distance_transform_edt(a == 0, return_indices=True)
            im[..., :3] = im[iy, ix, :3]
        Image.fromarray(im, 'RGBA').save(os.path.join(dst, f))

def post(orig, up, dst):
    os.makedirs(dst, exist_ok=True)
    for f in sorted(os.listdir(up)):
        if not f.endswith('.png') or not os.path.exists(os.path.join(orig, f)): continue   # stale file
        o = np.asarray(Image.open(os.path.join(orig, f)).convert('RGBA'))[..., 3]
        u = Image.open(os.path.join(up, f))
        if u.mode == 'RGBA' and set(np.unique(o)) <= {0, 255}:
            x = np.asarray(u).copy(); x[..., 3] = np.where(x[..., 3] >= 128, 255, 0)
            u = Image.fromarray(x, 'RGBA')
        u.save(os.path.join(dst, f))

if __name__ == '__main__':
    {'prep': prep, 'post': post}[sys.argv[1]](*sys.argv[2:])
