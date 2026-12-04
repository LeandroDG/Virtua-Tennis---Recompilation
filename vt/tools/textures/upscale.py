#!/usr/bin/env python3
"""Upscale PNGs with any super-resolution model spandrel can load (ESRGAN, DAT, ATD, ...) on CUDA.

Usage (needs torch with CUDA, spandrel, pillow, numpy):
  python upscale.py --model 4x-UltraSharpV2.safetensors IN [IN ...] -o OUT_DIR
      IN may be files or folders (searched recursively; the folder layout is kept under OUT_DIR)
  options: --tile 256 (tile size in input pixels, 0 = whole image), --overlap 16, --fp32, --skip-existing

Alpha: the transparency mask is upscaled by the same model (as a grey image), so sprite edges get the
same treatment as the colours. Fully transparent pixels should already carry neighbour colours
(alphaprep.py prep bleeds them) so no key colour leaks into the edges.
Images smaller than the tile are processed whole; tiny images are edge-padded to 32 px first.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from spandrel import ModelLoader

# NVIDIA (CUDA) and AMD (ROCm builds also answer to 'cuda'), Intel Arc ('xpu'); CPU works, much slower
DEV = 'cuda' if torch.cuda.is_available() else 'xpu' if hasattr(torch, 'xpu') and torch.xpu.is_available() else 'cpu'


def load(path, fp16):
    desc = ModelLoader().load_from_file(path)
    model = desc.model.eval().to(DEV)
    half = fp16 and desc.supports_half and DEV == 'cuda'   # fp16 is GPU-only
    if half:
        model = model.half()
    return desc, model, half


@torch.inference_mode()
def run_tiles(model, scale, img, tile, overlap, half):
    """img: float32 HxWx3 in 0..1 -> float32 (H*s)x(W*s)x3"""
    h, w, _ = img.shape
    t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(DEV)
    t = t.half() if half else t
    if tile <= 0 or (h <= tile and w <= tile):
        out = model(t)
        return out.squeeze(0).permute(1, 2, 0).float().clamp(0, 1).cpu().numpy()
    out = torch.zeros((1, 3, h * scale, w * scale), dtype=torch.float32, device=DEV)
    weight = torch.zeros_like(out)
    step = tile - overlap
    ys = list(range(0, max(1, h - overlap), step))
    xs = list(range(0, max(1, w - overlap), step))
    for y in ys:
        for x in xs:
            y0, x0 = min(y, max(0, h - tile)), min(x, max(0, w - tile))
            y1, x1 = min(h, y0 + tile), min(w, x0 + tile)
            piece = model(t[:, :, y0:y1, x0:x1]).float()
            # feathered weights so tile seams blend
            ph, pw = piece.shape[2], piece.shape[3]
            ramp = overlap * scale
            wy = torch.ones(ph, device=DEV)
            wx = torch.ones(pw, device=DEV)
            if ramp > 0:
                r = torch.linspace(0.05, 1, ramp, device=DEV)
                if y0 > 0: wy[:ramp] = r
                if y1 < h: wy[-ramp:] = r.flip(0)
                if x0 > 0: wx[:ramp] = r
                if x1 < w: wx[-ramp:] = r.flip(0)
            wgt = (wy[:, None] * wx[None, :])[None, None]
            out[:, :, y0 * scale:y1 * scale, x0 * scale:x1 * scale] += piece * wgt
            weight[:, :, y0 * scale:y1 * scale, x0 * scale:x1 * scale] += wgt
    out = out / weight.clamp_min(1e-6)
    return out.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()


def upscale_image(model, scale, im, tile, overlap, half, min_size=32):
    rgba = np.asarray(im.convert("RGBA")).astype(np.float32) / 255.0
    h, w = rgba.shape[:2]
    ph, pw = max(0, min_size - h), max(0, min_size - w)
    if ph or pw:
        rgba = np.pad(rgba, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)), mode="edge")
    rgb = run_tiles(model, scale, rgba[..., :3], tile, overlap, half)
    has_alpha = rgba[..., 3].min() < 1.0
    if has_alpha:
        a = run_tiles(model, scale, np.repeat(rgba[..., 3:4], 3, axis=2), tile, overlap, half).mean(axis=2, keepdims=True)
        out = np.concatenate([rgb, a], axis=2)
    else:
        out = rgb
    if ph or pw:
        t, l = (ph // 2) * scale, (pw // 2) * scale
        out = out[t:t + h * scale, l:l + w * scale]
    mode = "RGBA" if has_alpha else "RGB"
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8), mode)


def collect(inputs):
    for p in inputs:
        if os.path.isdir(p):
            for d, _, files in os.walk(p):
                for f in sorted(files):
                    if f.lower().endswith(".png"):
                        yield os.path.join(d, f), os.path.relpath(os.path.join(d, f), p)
        else:
            yield p, os.path.basename(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--model", required=True)
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=16)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    desc, model, half = load(a.model, not a.fp32)
    print(f"{os.path.basename(a.model)}: {desc.architecture.name}, x{desc.scale}, {'fp16' if half else 'fp32'}", flush=True)
    t0 = time.time()
    n = 0
    todo = [(src, rel) for src, rel in collect(a.inputs)
            if not (a.skip_existing and os.path.exists(os.path.join(a.out, rel)))]
    shown = t0
    for src, rel in todo:
        if time.time() - shown >= 5:   # progress line every few seconds: the upscale is the long step
            shown = time.time()
            print(f"  {n}/{len(todo)} images, {shown - t0:.0f} s", flush=True)
        dst = os.path.join(a.out, rel)
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        tmp = dst + '.tmp.png'   # write then rename: an interrupted run leaves no truncated PNG behind
        upscale_image(model, desc.scale, Image.open(src), a.tile, a.overlap, half).save(tmp)
        os.replace(tmp, dst)
        n += 1
    print(f"{n} images in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
