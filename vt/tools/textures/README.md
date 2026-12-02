# HD texture packs from the original ROMs

Builds Flycast custom-texture packs for Virtua Tennis (`vtennis.zip`) and Virtua Tennis 2 (`vtenis2c.zip`)
from the user's own ROM. Nothing is downloaded or shipped: the textures are decoded from the ROM, upscaled
locally, and named by the hash Flycast computes for them at runtime.

```
pip install numpy pillow xxhash scipy            # extraction + install
pip install torch spandrel                        # only for upscaling (CUDA GPU recommended)
python build_pack.py vtenis2c.zip --data <emulator data dir> --model 4x-UltraSharpV2.safetensors
```

Then turn on **Custom Textures** in Video settings (`rend.CustomTextures = yes`). Without `--model` the
original textures are installed 1:1, which is a quick way to check that every texture is replaced and the
game still looks identical.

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
RealWebPhoto v4, FSDedither). VT2's crowd cut-outs (`*kyaku*` sources) keep their original texture: they are
tiny with dark edges, and upscaling them only sharpened the halos.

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
- `install.py`: hardlinks one `<hash>.png` per hash into `textures/<game id>/`
- `build_pack.py`: all of the above
