# HD texture packs from the original ROMs

Builds Flycast custom-texture packs for Virtua Tennis (`vtennis.zip`) and Virtua Tennis 2 (`vtenis2c.zip`)
from the user's own ROM. Nothing is downloaded or shipped: the textures are decoded from the ROM, upscaled
locally, and named by the hash Flycast computes for them at runtime.

```
pip install numpy pillow xxhash scipy opencv-python   # extraction, colour lock, install
pip install torch spandrel spandrel_extra_arches       # upscaling (CUDA GPU recommended); extra_arches for CodeFormer
python build_pack.py vtenis2c.zip --data <emulator data dir> --model 4x-UltraSharpV2.safetensors     --face-model codeformer.pth                     # optional: face model on the player faces only
```

Then turn on **Custom Textures** in Video settings (`rend.CustomTextures = yes`). Leave **Preload Custom
Textures** off (the default): textures load on demand. Preloading the whole pack takes about 10 s and 3 GB
of RAM for VT2 (1.3 GB for VT1). Without `--model` the
original textures are installed 1:1, which is a quick way to check that every texture is replaced and the
game still looks identical.

**From the recompile builder.** The release package ships these scripts in `builder/textures`. When
`builder/models/4x-UltraSharpV2.safetensors` is present (and `codeformer.pth` for the faces) and a Python 3
with torch and spandrel is found, `build_game.ps1` / `build_game.sh` run `build_pack.py` for each game at
the end of the recompile, install into `data/textures` and, when at least one pack succeeds, set
`rend.CustomTextures = yes` in `emu.cfg` (preload is left as it is). Otherwise the step is skipped with a hint; the
game works the same. Measured on an RTX GPU: about 40 minutes for both games from scratch. The upscale is
cached in `builder/textures_work/<game>` (`up_*`, `cells_*`), so a rebuild only redoes the quick steps.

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
RealWebPhoto v4, FSDedither). VT2's crowd cut-outs (`*kyaku*` sources) have a dark fringe just inside their alpha edge that the upscale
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

All the per-texture data lives in `faces.json`: head points, the 50% exceptions, photo faces and extra heads.

Defaults:
- CodeFormer fidelity 1.0.
- Blended at 50% inside an oval mask. VT1's 64x64 faces, the photos and the extra heads use 80%, because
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
- `sprite_tables.py`: VT2 sprite rectangles read from the program ROM
- `colorlock.py`: coarse colour from the original texture, fine detail from the upscale
- `facefix.py`: face model on the player faces (head textures, menu photos, other characters); data in `faces.json`
- `flags.py`: national flags redrawn by code (public-domain designs) inside the same texture cells
- `pixelart.py`: Scale4x + light blur for the textures listed in `pixel_art.json` (outlined VQ text the model breaks)
- `install.py`: copies one `<hash>.png` per hash into `textures/<game id>/`
- `build_pack.py`: all of the above
