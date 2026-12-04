"""One-shot HD texture pack builder for Virtua Tennis / Virtua Tennis 2 (Flycast custom textures).

  python build_pack.py <rom zip> --data <Flycast data dir> [--model 4x-UltraSharpV2.safetensors]
                       [--face-model codeformer.pth] [--work DIR]

Steps (all deterministic for a given ROM, model and GPU):
  1. extract.py   ROM zip -> original textures + manifest (hash list per image)
  2. alphaprep    bleed colours under transparent pixels
  3. upscale.py   4x super-resolution (skipped without --model: installs the 1x originals)
  3b. atlascells  atlases re-upscaled sprite cell by cell into cells_<model> (no bleed between glyphs)
  3c. vqphoto     VQ player photos re-upscaled from a blurred copy (no 2x2 block grid)
  4. alphaprep    re-threshold 1-bit alpha cut-outs
     colorlock    coarse colour from the original, detail from the upscale (no seams between textures)
  5. flags.py     national flags redrawn by code (public-domain designs) in the same cells
     facefix.py   player faces: face model blended over the upscale (with --face-model)
     pixelart.py  the few textures the model breaks (pixel_art.json): Scale4x instead
  6. install.py   <data>/textures/<game id>/<hash>.png (crowd "kyaku" sprites get their alpha edge eroded)
Then enable Settings > Video > Custom Textures (rend.CustomTextures = yes).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(*args):
    print('>', ' '.join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rom')
    ap.add_argument('--data', required=True, help='Flycast data directory (contains textures/)')
    ap.add_argument('--model', help='spandrel-compatible 4x model; omit to install the original textures')
    ap.add_argument('--face-model', help='CodeFormer/GFPGAN weights for the player face textures (needs --model)')
    ap.add_argument('--work', help='work directory (default: next to the ROM)')
    a = ap.parse_args()
    if a.face_model and not a.model:
        ap.error('--face-model needs --model')
    work = a.work or os.path.splitext(os.path.abspath(a.rom))[0] + '-textures'
    orig, prep, final = (os.path.join(work, d) for d in ('orig', 'prep', 'final'))
    # one upscale cache per model, so --skip-existing never reuses another model's results
    up = os.path.join(work, 'up_' + os.path.splitext(os.path.basename(a.model))[0]) if a.model else None
    run(os.path.join(HERE, 'extract.py'), a.rom, '-o', orig)
    images = orig
    if a.model:
        run(os.path.join(HERE, 'alphaprep.py'), 'prep', orig, prep)
        run(os.path.join(HERE, 'upscale.py'), '--model', a.model, '--fp32', '--skip-existing', prep, '-o', up)
        static = os.path.join(work, 'sprite_tables.json')
        if json.load(open(os.path.join(orig, 'manifest.json')))['game'] == 'vt2':
            run(os.path.join(HERE, 'sprite_tables.py'), a.rom, os.path.join(orig, 'manifest.json'), '-o', static)
        cells = os.path.join(work, 'cells_' + os.path.splitext(os.path.basename(a.model))[0])
        run(os.path.join(HERE, 'atlascells.py'), prep, orig, up, '--out', cells, '--model', a.model, '--static', static)
        run(os.path.join(HERE, 'alphaprep.py'), 'post', orig, up, final)
        run(os.path.join(HERE, 'alphaprep.py'), 'post', orig, cells, final)   # cell-by-cell atlases over the whole ones
        # VQ photos: upscaled from a blurred copy; the cache name carries the blur, so a change re-runs them
        blur = json.load(open(os.path.join(HERE, 'faces.json'), encoding='utf-8'))['photo_vq_blur']
        vqin = os.path.join(work, 'vqphoto')
        vqup = '%s_vq%g' % (up, blur)
        run(os.path.join(HERE, 'vqphoto.py'), orig, prep, vqin)
        run(os.path.join(HERE, 'upscale.py'), '--model', a.model, '--fp32', '--skip-existing', vqin, '-o', vqup)
        run(os.path.join(HERE, 'alphaprep.py'), 'post', orig, vqup, final)
        run(os.path.join(HERE, 'colorlock.py'), prep, final, final)
        images = final
        if a.face_model:
            try:
                run(os.path.join(HERE, 'facefix.py'), orig, final, final, '--model', a.face_model)
            except subprocess.CalledProcessError:
                # optional step (needs spandrel_extra_arches): the pack is still installed without it
                print('facefix failed: faces keep the plain upscale (pip install spandrel_extra_arches?)', flush=True)
        run(os.path.join(HERE, 'flags.py'), orig, final)
        run(os.path.join(HERE, 'pixelart.py'), orig, final)   # pixel_art.json: Scale4x where the model breaks text
    # the crowd alpha erosion is sized for 4x output; the 1x check pack installs the originals untouched
    extra = ['--erode-alpha', 'kyaku'] if a.model else []
    run(os.path.join(HERE, 'install.py'), orig, images, a.data, *extra)
    # the installed pack is all that is needed; keep only the upscale caches (up_*, cells_*) for re-runs
    for d in (orig, prep, final, os.path.join(work, 'vqphoto')):
        shutil.rmtree(d, ignore_errors=True)


if __name__ == '__main__':
    main()
