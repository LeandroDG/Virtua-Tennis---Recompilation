# HD texture packs from the original ROMs

Builds Flycast custom-texture packs for Virtua Tennis (`vtennis.zip`) and Virtua Tennis 2 (`vtenis2c.zip`)
from the user's own ROM. No texture is downloaded or shipped: the textures are decoded from the ROM, upscaled
locally, and named by the hash Flycast computes for them at runtime.

```
pip install numpy pillow xxhash scipy opencv-python   # extraction, colour lock, install
pip install torch spandrel spandrel_extra_arches       # upscaling (GPU recommended); extra_arches for CodeFormer
python build_pack.py vtenis2c.zip --data <emulator data dir> --model 4x-UltraSharpV2.safetensors     --face-model codeformer.pth      # optional: face model on the player faces only
```

Then turn on **Custom Textures** in Video settings (`rend.CustomTextures = yes`). Leave **Preload Custom
Textures** off (the default): textures load on demand. Preloading the whole pack takes about 10 s and 3 GB
of RAM for VT2 (1.3 GB for VT1). Without `--model` the original textures are installed 1:1, which is a quick
way to check that every texture is replaced and the game still looks identical.

**From the recompile builder.** The release package ships these scripts in `builder/textures`, and
`build_game.ps1` / `build_game.sh` build the packs at the end of the recompile with nothing to install by hand:

- Python with torch: a Python that already has torch and can use the GPU is used (`VT_PYTHON` = its python
  or folder; else the one on PATH, or any the Windows `py` launcher lists). When it lacks only the small
  packages (spandrel, numpy, ...), only those are installed into `builder/tools/pyextra-<id>` and put on
  `PYTHONPATH`; that Python is not touched. When there is none, `hdprobe.py` and `uv` set up a private Python 3.12 in `builder/tools` with
  the torch build for the graphics card: NVIDIA -> CUDA 12.8 (~3 GB), AMD RX 9000 / RX 7900 / Ryzen AI ->
  ROCm (Windows: AMD's wheels, Windows 11 and Adrenalin 26.2.2+; Linux: RX 7000 / 9000), Intel Arc -> XPU,
  anything else (Steam Deck included) -> CPU (~300 MB). The builder says what it downloads and how big it is.
- Models, into `builder/models`: 4x-UltraSharpV2 on a GPU, 4x-UltraSharpV2_Lite on the CPU, CodeFormer for
  the faces. Files already there are used as they are.
- uv, torch, the Python packages and the models have fixed versions (single files also a SHA-256). Any failure skips the step and the
  game works the same; run the builder again to retry. `VT_NO_HD=1` skips it.

The packs go into `data/textures`, and when at least one succeeds `rend.CustomTextures = yes` is set in
`emu.cfg` (preload is left as it is). Measured on an RTX GPU: about 40 minutes for both games from scratch.
The upscale is cached in `builder/textures_work/<game>` (`up_*`, `cells_*`), so a rebuild only redoes the
quick steps.

## How textures are found

| | VT2 | VT1 |
|---|---|---|
| Cart layout | `epr` padded to 0x1000000, then mpr chips as 16-bit interleaved pairs | `epr` padded to 0x800000, then mpr chips back to back |
| Where the texture lists are | record arrays `{u16 w, u16 h, u32 fmt, u32 off, u32 0}` in `epr` | same records, but offsets are absolute RAM addresses |
| How a list finds its data | named cart file table at `epr` 0xE6B10. A file matches the list whose packed size + 0x20 equals its size; ties go to the smoothest decode | each list's load buffer is filled from a fixed 1 MB cart block (`VT1_BLOCKS`) |

`fmt` byte 1 = layout (1 twiddled, 2 twiddled + mipmaps, 3 VQ, 4 VQ + mipmaps, 13 twiddled), byte 0 = pixel
format (1555 / 565 / 4444). Mipmap chains are stored 4 bytes ahead of their VRAM layout. Twiddled textures
can be bound with or without the mipmap bit, so both hashes are installed. The hash is XXH32 (seed 7) over
the top mip level (VQ: codebook + indices) XOR the TCW bits 26..31, the same as `TexCache.cpp`.

Upscaler: 4x-UltraSharpV2 gave the cleanest faces, clothes and text of the models tried (Nomos2 ATD/OTF,
RealWebPhoto v4, FSDedither). 4x-UltraSharpV2_Lite (RealPLKSR, same author) is the fast alternative: about
6x faster on the upscale step (15 s instead of 90 s for 229 VT2 textures on an RTX GPU); it invents a bit more skin and hair texture and leaves text edges a little rougher,
and the best of the fast models tried (Nomos2 ESRGAN came out noisy, RealESRGAN x4plus waxy). Each model
keeps its own upscale cache (`up_<model>`, `cells_<model>`). VT2's crowd cut-outs (`*kyaku*` sources) have a dark fringe just inside their alpha edge that the upscale
turns into a halo, so their upscaled alpha is shrunk by 2 output pixels (`install.py --erode-alpha kyaku`).

## Seams between textures

The upscaler shifts brightness and contrast a little, differently for each texture, so where two textures
meet on a model (face and neck, sleeve and arm) the seam showed more than in the original. `colorlock.py`
keeps only the upscale's detail finer than 2 original texels and takes the coarser colour from the original,
so neighbouring textures match again as they do in the original.

## Font atlases

Some fonts pack glyphs edge to edge and the game cuts each glyph with a point-sampled rectangle. Upscaling
the whole atlas bled each glyph's outline across the cell edge, which showed as a thin line next to the
neighbouring glyph (VT2 ranking money digits). `atlascells.py` upscales those atlases cell by cell, each
cell with a 2-texel margin, transparent on the sides where the cell itself is transparent (a glyph is
upscaled on its own; tiles of an opaque panel keep their edge). The cell-by-cell atlases go to
`cells_<model>/` and are laid over the whole-atlas result, so the upscale cache is never modified. VT2's sprite rectangles are read from the program ROM by
`sprite_tables.py` (quad records, {x,y,w,h} tables passed to the sprite setup routine, and one
{x0,y0,x1,y1} table: 183 images, 1245 rectangles); atlases only seen at runtime (VT1 fonts and others)
come from logged UVs in `atlas_cells.json`; both lists are merged.

## Player faces

With `--face-model`, `facefix.py` runs a face restoration model (CodeFormer, or GFPGAN) on the player face
textures only; hands, bodies and everything else keep the general upscale. The faces are front-facing
photos stretched to the head mesh UVs, so each one is mapped onto the model's 512x512 face layout with an
affine transform from three points (eyes and mouth centre, measured on the original 256x256 texture),
restored, and mapped back. Colour variants and copies of a listed face are found by image similarity and
reuse its points (VT2: 18 faces -> 40 textures; VT1: 8).

The same step also runs on faces outside the head textures:
- the player photos in the menus and player select (VT2: 84 textures, including the two halves of the title photo; VT1: 10);
- the 64x64 heads of the other characters (25).

Their eyes and mouth were found with OpenCV's YuNet face detector. The eye centres were corrected by hand
where the detector was off, and every face was checked one by one. The two Williams sisters photos of the VT2
title are included (their blue tint is kept). Left out: ears, the other tinted title
illustrations, faces cut by an atlas edge, the crowd and camera crew (at 12-17 px the model invents odd
faces), and `7b71c170` (the model paints glasses on it, whatever the points). Many photos are VQ-compressed,
so the model sees a lightly blurred copy (0.7 texel), which gives cleaner eyes.

The VQ photos as a whole (VT2: 12, VT1: 1) are also upscaled from a blurred copy (`vqphoto.py`, 1.4 texels,
`photo_vq_blur` in `faces.json`). VQ stores each 2x2 texel block as one codebook entry, and the model kept
those blocks as a grid of sharp squares on shirts, arms and hair. At 0.7 and 1.0 texel the blocks still
showed; at 1.4 they are gone and the name labels stay sharp. The 1555 / 4444 photos have no blocks and keep
the plain upscale.

All the per-texture data lives in `faces.json`: head points, the 50% exceptions, photo faces and extra heads.

Defaults:
- CodeFormer fidelity 1.0.
- Blended at 50% inside an oval mask that fades to 0 before the bottom of the face window (it used to stop
  there with a hard line under the chin, and could smear whatever lay below in the atlas). VT1's 64x64 faces, the photos and the extra heads use 80%, because
  the plain upscale has only smudges for eyes there; `keep_half` lists the two that stay at 50%.
- Only the detail is taken from the model: colours below 2 original texels come from the upscale (1 texel
  for photos), so skin tone and eye colour do not change. At full strength the models make the faces generic
  (green eyes turn blue, faces get airbrushed).

One VT1 face (`71ab7f7becf8a55e`) is left out: the model painted glasses on it.

## Flags

The flag textures are tiny and dithered (VT1's ranking flags are 28x17 texels), so `flags.py` redraws
them from their geometric definitions (stripes, crosses, stars) at the upscaled resolution, inside the
same cells so the game's texture coordinates still match, with clean black frames. Spain's coat of arms
is artwork, not geometry: it is taken from the upscale and recoloured to the redrawn stripes.

## Validation (attract mode, runtime texture dumps)

- VT2: 2282 images. 224 of 240 dumped hashes are reproduced. The rest are 2 generated 8x8 textures,
  1 render target, 1 `tg_*` shape, and 12 garbage VQ binds that are never visible. A tinted test pack
  recolours every visible texture.
- VT1: 937 images. Every dumped texture is reproduced except 1024x512 render targets, two 8x1024 font
  strips in the program ROM, and two uniform fills.
- Installing the 1x pack renders identically to no pack (mean difference below 0.5/255 per channel).

## Files

- `extract.py`: ROM zip -> `orig/*.png` + `manifest.json`
- `pvrtex.py`: PVR decode, record sizes, Flycast hash
- `alphaprep.py`: colour bleed under transparent pixels before upscaling; 1-bit alpha re-threshold after
- `upscale.py`: spandrel super-resolution with tiling and alpha
- `atlascells.py`: sprite/font atlases upscaled cell by cell
- `vqphoto.py`: blurred copies of the VQ player photos for the upscaler (no 2x2 block grid)
- `sprite_tables.py`: VT2 sprite rectangles read from the program ROM
- `colorlock.py`: coarse colour from the original texture, fine detail from the upscale
- `facefix.py`: face model on the player faces (head textures, menu photos, other characters); data in `faces.json`
- `flags.py`: national flags redrawn by code (public-domain designs) inside the same texture cells
- `pixelart.py`: Scale4x + light blur for the textures listed in `pixel_art.json` (outlined VQ text the model breaks)
- `install.py`: copies one `<hash>.png` per hash into `textures/<game id>/`
- `build_pack.py`: all of the above
- `hdprobe.py`: whether a Python can build the packs (device torch would use, missing packages); for the builder
