# Ray-traced lighting: architecture

Status: proposal (2026-12-02). Applies to the Vulkan ray-query path (`core/rend/vulkan/rt_shadows.cpp`,
`core/hw/sh4/aot/aot_rt_capture.cpp`, `core/rend/rt/`).

## Where we are

The game is rasterized as always (its own vertex lighting and baked shadows). A ray-query pass at
~1080p then computes two screen layers that are applied over the game's image:

- `mul` (multiplied): sun shadows, floodlight shadows, AO, contact shadows, the net's shadow;
- `add` (added): bounce light from screen colours, floodlight beams in the air, neon/lamp light.

Each effect grew its own code: its own light representation (push constants for the sun, a fixed
array for floodlights, another for beams, a triangle list for emitters), its own sampling (Bayer
cone rotation, hash RNG + reservoir), its own visibility query and its own per-game constants in C++
(`FloodlitCourts[]`, `aot_rt_emitter()`'s table, the baked-shadow signature lists, the light-pool
drop). This does not scale to more stages, to materials, nor to a relighting or path-traced mode.

## Goals

1. Everything stage-specific is **data** (a scene config), not code.
2. One light model, one sampling path, one visibility function, one denoiser, shared by every effect
   and by the future modes.
3. The current look is preserved by the refactor (pixel diff ~0 on the reference captures).
4. Modes are integrators over the same scene: **overlay** (today), **relight** (G-buffer + materials,
   direct light + reflections), **path** (multi-bounce). Only the integrator and its inputs change.

## 1. Scene config (data)

A JSON file per game, compiled in as a resource and overridable from the data folder
(`data/rt/<game>.json`, read at game start; `VNBA_RT_SCENE=<file>` for tests). Keys are polygon
signatures (TSP, TCW, list, optional colour/size filters), matching what `rtPolyHook` already sees.

```json
{
  "game": "vtenis2c",
  "stageAddr": "0x0C172FB4",             // u32 stage/court id
  "polygons": {                           // roles by signature, for all stages
    "net":       { "tsp": "9400225b", "tcw": "d0101d5c" },
    "netTape":   { "tsp": "2008a45b", "tcw": "c8101f08", "list": "opaque" },
    "bakedShadow": [ { "tsp": "941324e4" }, { "tsp": "941804c0", "darkPacked": true }, ... ]
  },
  "stages": {
    "default": { "sun": "game" },
    "4": {
      "name": "Tokyo final (night)",
      "frame": "net",                     // the court frame: net centre on the ground, x along the net
      "sun": "bodies",                    // game light kept only for self-shadowing bodies (or "off")
      "lights": [
        { "type": "spot", "pos": [152, 175, 165], "mirror": "xy", "baked": true, "share": 0.25,
          "radius": 7.5 }
      ],
      "emitters": [
        { "tsp": "200ca45b", "tcw": "c81a4d00", "list": "opaque", "color": [0.35, 1, 0.35],
          "intensity": 3, "reach": 60 },
        { "tsp": "8409a464", "tcw": "c8159800", "color": [1, 0.92, 0.78], "intensity": 3, "reach": 70 }
      ],
      "drop": [ { "tsp": "9401a45b", "tcw": "d0150300", "why": "painted light pools" } ],
      "media": { "density": 0.01, "beams": [
        { "from": [350, 417, 132], "mirror": "xy", "halfAngle": 5,
          "aim": [[-30, -60, 0], [30, -50, 0], [30, 60, 0]] } ] },
      "materials": [                       // used by relight/path only
        { "tsp": "2008a45b", "tcw": "c8188a00", "name": "umpire chair", "roughness": 0.4, "metal": 0.8 },
        { "tsp": "200ca45b", "tcw": "c81a4d00", "name": "neon", "emission": [0.35, 1, 0.35] }
      ]
    }
  }
}
```

`baked: true` means the light is already in the game's image (sun, floodlights the game baked
shadows for): in overlay mode its occlusion *removes* its share (`mul`). `baked: false` lights (neon,
lamps, beams) are not in the image: their unoccluded contribution is *added* (`add`, times the
pixel's colour as albedo proxy). In relight/path modes every light simply adds, over the unlit
albedo.

## 2. Runtime scene (CPU, per frame)

`RtScene` (new, `core/rend/rt/rt_scene.{h,cpp}`, renderer-agnostic):

- loads/caches the config, resolves the stage from RAM each frame;
- resolves the frame (`"net"`, later others) and places the lights in view space;
- classifies polygons once per frame by signature: casters, net, drop, emitters, material id;
- emits one GPU light buffer:

```
struct GpuLight {            // 64 bytes
  vec4 posType;              // xyz position (or direction), w: type (DIRECTIONAL, POINT, SPOT, TRIANGLE)
  vec4 dirAngle;             // spot axis, w: cos outer angle (triangle: edge 1)
  vec4 colorFlags;           // rgb intensity, w: flags (BAKED, SHADES_BODIES, ...)
  vec4 params;               // x radius/size, y reach, z share (baked), w cos inner angle (triangle: edge 2 in a 2nd vec4)
};
```

Area emitters are one `TRIANGLE` light per triangle (same buffer). The game's directional light is
light 0 when the stage keeps it. `aot_rt_capture` keeps only what needs the emulation thread
(camera, game light, the poly hook's drop/classify decisions driven by `RtScene`).

## 3. GPU library (shared GLSL, one include)

- `rng`: blue-noise sequences (a small spatio-temporal blue-noise texture, per-pixel offset by frame),
  replacing the Bayer rotation and the hash RNG.
- `LightSample sampleLight(int i, vec3 P, vec3 n, vec2 u)`: direction, distance, unshadowed
  contribution and pdf for any light type (cone jitter for directional/spot = soft shadows, point on
  triangle for area lights).
- `int pickLight(vec3 P, vec3 n, float u, out float pdf)`: weighted selection over all lights
  (reservoir sampling by unshadowed contribution); small counts can loop all lights instead.
- `float visibility(vec3 o, vec3 d, float tMin, float tMax, uint flags)`: one ray query, opaque
  casters plus the net's alpha transmission (today's `blockedFraction` + `netTransmission` merged).
- Integrators, one per mode, built only from the above:
  - `overlay`: for each pixel N light samples; baked lights accumulate lost share into `mul`,
    unbaked lights accumulate radiance into `add`; AO/contact stay as today;
  - `media`: ray-marched single scattering through spot cones, using `sampleLight` + `visibility`;
  - `relight` (later): G-buffer albedo/normal/material, BRDF evaluation, reflections via one
    `traceClosest` + a hit-shading call;
  - `path` (later): the same per bounce, with Russian roulette.

## 4. Denoiser (one pipeline, every layer)

Signal = the layers before applying them (shadow/irradiance, not albedo).

1. Low-res noisy layers from the integrator (1-4 samples per light type).
2. Spatial edge-aware filter (à-trous, 3-4 iterations, weights on depth, normal and the
   ground/horizontal class, the same rules the upsample already uses).
3. Temporal accumulation (step 2 of this plan): reproject with the frame-to-frame camera motion,
   derived from the static world's draw-call matrices (the court is rigid), reject on depth/normal
   mismatch, ~10-30 frame history. Required by `path`.
4. The existing depth-aware upsample to full resolution, then `color * mul + add`.

## 5. Levels and modes

`rend.RayTracingLevel` stays cumulative: 5 = scene lights (stage floodlights, emitters), 6 = media
(beams). Relight and path are separate modes later (`rend.RayTracingMode`), reusing the same scene,
library and denoiser.

## Review (Fable, 2026-12-02) and the changes it brings

- **World space, not view space only.** The draw hook already sees the model pointer (r4) and the
  model-to-screen matrix per draw call, and finds the static world group for `up`. Latch per draw
  call (model pointer, matrix, TA range) with the camera: a real court frame from the static
  group's matrix (no net-PCA sign ambiguity, lights stay when the net leaves view), rigid motion
  vectors (temporal denoise), a static/dynamic split, and identification by model pointer.
- **Only submitted geometry exists** (off-screen models are culled): static emitters and lights
  are declared in the court frame in the config, not built from on-screen triangles; camera-facing
  glow sprites are not light sources.
- **Light x receiver class.** What a baked light removes and how it is traced (share or
  `ambient/(ambient+n.l)`, tMin/tMax, cone, terminator fade) depends on the receiver (ground,
  bodies): per light and class parameters in the config/light buffer.
- **Two light arrays**: analytic lights (directional, point, spot, rect/tube: few, loop all) and,
  only if needed later, emitter primitives. Neon bars become tube/rect lights fitted on the CPU:
  analytic unshadowed irradiance times a stratified visibility ratio (noise only in visibility).
  No generic `pickLight` / ReSTIR for now.
- **Merged visibility**: one ray query with the net as non-opaque candidates (today two).
- **HDR layers** (RGBA16F) and a separate guide buffer (horizontal class, net strength) instead of
  packing them into alpha.
- **Thread split**: the stage and its lights are resolved on the emulation thread at latch and
  travel with the frame's snapshot.
- **Matcher**: masks, list/PCW, colour and size predicates, later model pointer or texture hash
  (TCW holds a VRAM address that may move). JSON without comments.
- **Denoiser**: temporal accumulation first (short history, neighbourhood clamp, reset on cuts,
  per-frame seeds), then a recurrent blur (radius by history length) instead of multi-pass à-trous;
  plane-distance weights. Beams, the colour multiply and the full-res net pass stay out of it.
  Beams at quarter resolution.
- **Relight albedo**: force the library's ambient to 1 (no directional light) so the game itself
  rasterizes material x texture, and capture model normals at the draw hook. Materials need a
  `lit: baked` flag for textures with painted lighting (stadiums). Translucents, glows and HUD
  composite after lighting; linear colour, HDR, tonemap.
- **Performance**: 16 contact rays and the beams are the big costs; pool the per-frame buffers and
  keep a persistent static BLAS once world space exists.

## Step 0 result (world frame)

Done: every 3D draw call's model-to-view matrix is rebuilt from XMTRX and the captured projection;
at latch the largest group of identical matrices is the static world (`RtCamera::world`). On the
Tokyo final the world is the court model's space: the net's centre is at (0, 4.7, 0) in every shot,
scale 1, world up = +y, x along the net, z down the court (the court frame of the configs is world
(x, z, y)). The building fly-in and the player close-ups have their own worlds (a city model, the
close-up set); a world counts as the court's when its origin lies on the detected ground.
Frame-to-frame camera motion (`viewToPrevView`) comes from consecutive world matrices; a jump over
~5 m or a turn over ~25 degrees is a cut.

## Plan

0. Draw-call capture: per-draw model pointer + matrix latched with the frame; court frame from the
   static world; motion vectors.
1. Scene config + `RtScene` (rich matcher, light x receiver classes), HDR layers + guide buffer,
   one visibility function; port sun, floodlights, beams, drops and baked-shadow lists. Same look,
   same RNG (reference captures).
2. Analytic emitters (tube/rect neon) declared in the court frame.
3. Temporal accumulation, then recurrent blur (fixes the grain).
4. Relight mode (ambient forced to 1, model normals, materials).
5. Path mode (later).

Budget (RTX class GPU, ~1080p internal): overlay today ~1-2 ms; target with 4 floodlights + area
lights + media + denoise <= 4 ms; relight ~4-6 ms; path needs accumulation and is a quality mode.

## Relight and path tracing (design, 2026-12-03)

Goal: light the scene ourselves (sun, sky, the stage's floodlights, neon, screens as real sources,
indirect light from several bounces) instead of correcting the game's image with shadows.

### The key constraint: the game's colour is already lit

Every pixel is `albedo x E_game`, with the game's irradiance `E_game = min(1, ambient +
max(0, n.l)) x lightColor` for the models drawn through the NAOMI library (measured by the
smoothing session: the TA vertex intensity correlates 0.90 with it, using the light block at VT2
0x0C1CD700 / VT1 0x0C233338), while the scenery chunks (stands, chairs, much of the court) are
prelit: their colours were baked offline with a similar light.

### Relight by ratio (chosen for the prototype)

No albedo extraction and no RAM patching: per pixel

    E_game  = clamp(ambient + max(0, n.l_game), eps, 1)          (the game's own model)
    albedo  = colour / E_game
    result  = albedo x (E_direct + E_indirect) + emission

i.e. the multiply layer becomes `(E_direct + E_indirect) / E_game` and the add layer the emission.
It treats lit models and prelit scenery the same way (both look like "albedo under the game's
light"), needs only the pixel's normal (smooth corner normals from RTPrepShader on models, the
court's up on the ground) and keeps the whole existing pipeline (pass 1 low-res, temporal, pass 2
upsample/multiply). Rejected for now: forcing the light block's ambient to 1 so the game draws
albedo (correct for lit models only, prelit scenery would still be lit, and it needs a per-pixel
lit/prelit classification the TA does not carry).

- `E_direct`: sky (`ambient` of the game, times the hemisphere visibility: the AO rays) + every
  light of the stage list (the game's sun with its colour; floodlights and lines as unbaked lights:
  in relight they ADD, nothing is "baked" any more) x visibility (the same `visibility()`).
- `E_indirect` (path tracing level): one or two bounces. A cosine ray from the pixel; at its hit,
  radiance = `albedo_hit x E_direct(hit)` with one shadow ray per light sample (next event
  estimation). `albedo_hit` comes from the screen when the hit is visible (colorAt / E_game at the
  hit), else a scene average (0.35). The second bounce is approximated by the sky term at the hit.
  1 path per low-res pixel per frame; the temporal pass accumulates 8-16 frames; then the upsample.
- Translucents (crowd sprites, glows, HUD, the net) are drawn after the RT pass and are not
  relit (as today). Off-screen geometry is missing from the BLAS (indirect light from behind the
  camera is under-estimated): acceptable for a prototype.

### Levels (F3)

5 = relight (direct light with shadows, sky with AO), 6 = path traced (+ indirect). The overlay
levels 1-4 are unchanged.

### Cost (estimate, RTX 3080, ~1080p low-res pass)

Relight: one shadow ray per light per pixel plus the 4 AO rays (today's cost, ~1-2 ms) plus the
floodlights/lines (Tokyo ~1 ms). Path traced: + 1 bounce ray + ~2 shadow rays at the hit
(~1.5-3 ms). Measured with GPU timestamps around the RT pass (VNBA_RT_TIMING=1).

### Status after calibration (2026-12-03)

- Mode 2 estimates the difference from the game's ambient: a miss adds nothing, a hit within the
  bounce radius adds `w(t) (L_hit - amb)`. Day courts now match mode 1 (no more -1.6 luma).
- Gain is limited by each pixel's headroom (and none on the far backdrop) instead of a fixed cap.
- Floodlights in relight: the game's lighting times the visible fraction of their light, towers
  weighted by how much they light the surface (ground-measured shares as absolute light left
  players at half brightness).
- Alpha-tested casters (`polygons.alphaCasters`) share the net's geometry, textures in slots 1-7.
- RT pass GPU time (1080p internal, `VNBA_RT_TIMING`), levels 4 / 5 / 6: VT1 day 5.8 / 6.1 / 5.9 ms,
  VT2 clay+hard 4.1 / 4.9 / 4.7 ms, Tokyo night 7.8 / 8.3 / 8.1 ms.

### Beams and stage detection (2026-12-03)

- Config beams (`media.beams`) take `intensity` and `color` like the painted ones (they were lit at
  1, twenty times dimmer than the painted cones). Tokyo: density 0.025, intensity 5, 3 deg cones.
- The medium fades out within 1.5-7 m of the court: where twelve beams meet the court they summed
  into a bright veil over it; shafts now show in the air between the towers and the court.
- `stageDetect`: a stage recognised by its own polygons (tsp/tcw, list), held for 60 frames after
  the last one is drawn; it takes precedence over `stageAddr`. VT1's indoor court (stage 100) uses
  three opaque polygons found in all 11 indoor shots checked and in none of 8 shots of the other
  courts (attract clay/grass/hard, savestates 6, 7, 9).

### Relight with our own lights (2026-12-03, levels 5 and 6)

Levels 5/6 no longer rebuild the game's lighting: every receiver the RT pass sees is lit by our
lights, in linear, and the pixel becomes `albedo x E + S` (albedo = colour / E_game, linear).

- **E**: sky (`lighting.sky`, `skyLevel` of the court's level; default 0.4x the game's ambient,
  linear) times what the hemisphere rays find open; the sun (day stages, `lighting.sunColor`);
  the stage's lights as spots (`color`, `intensity`, per-mirror `intensities`, `aim`, `inner`,
  `outer`, inverse square with `lighting.minDistance` as the near limit, soft shadows from anything
  at any distance); glowing lines and emitters (`lineScale`); bounce: the hit's albedo times our
  light there (level 6: 40 m, one light sampled with a shadow ray).
- **Exposure**: on the CPU, the stage's lights are scaled so that the court's centre, unshadowed,
  gets the game's own level (`exposure` x E_game(ground)); everything else follows from distances,
  cones and shadows.
- **S**: GGX highlights (Smith masking) on glossy materials only, ray-traced reflections with their
  own roughness (`reflectRoughness`), hits relit by our light, misses the sky.
- **Materials** (`ground`, `materials` per stage, TSP/TCW): roughness, specular (F0), reflect,
  reflectRoughness, emissive. A primary ray finds the pixel's triangle; the opaque polygon ranges
  (binding 15) give its material.
- **Composition**: mul = Rl^(1/2.2) (<= 1), add = the gain and `pow(lin x Rl + S, 1/2.2)` minus it,
  with a shoulder above 0.7 linear. Rl capped at 1.8.
- **What the RT pass can't see** (punch-through and translucent: the crowd, the stands' sprites)
  is relit per vertex in the TA poly hook (`lighting.relightVertices`) with the same spots and
  falloff, no shadows; additive glows, 2D overlays and the city backdrop (beyond
  `vertexMaxDistance`) keep the game's colours.
- **Tokyo**: dark sky (0.025), four towers aimed at the court (28/42 deg, key 1.3 behind the usual
  camera, fill 0.7), semi-gloss acrylic court with a subtle clear-coat reflection, emissive neon
  rail whose line light spills green on the floor.
- **Debug**: `VNBA_RT_RELIGHTDBG` = 1 (E/E_game, grey 0.5 = 1), 2 (S), 3 (material ids), 4 (sun);
  `VNBA_RT_LOGRELIGHT=<file>` (exposure and lights); `VNBA_RT_FARBODY=0`.

Known limits: four equal floodlights make faint multiple shadows (physically right, weaker than the
game's painted blobs); the crowd is relit without shadows; reflections only see what is on screen.

### Exposure over the court, key light, haze, level 5 vs 6 (2026-12-03)

- **Why the shadows were faint**: the exposure was set at the court's centre, the point furthest
  from every tower. Near the baselines the towers brought 1.5-2x the game's level, past the gain
  cap (1.8, and the cap on bright pixels): lit and shadowed ground both clipped to the same value,
  the shadows went flat and the court looked burnt from above. The exposure now looks at a 3 x 5
  grid over the court and blends its mean to its brightest point (`VNBA_RT_CALIB`, default 0.7):
  nothing on the court goes far over the game's level, the falloff stays (darker towards the far
  end), and each tower's shadow keeps its share.
- **Key light**: with two equal near towers each one fills the other's shadow (a 22% dip). Tokyo
  now has a key tower (1.8, 0.9, 0.45, 0.35 per mirrored copy): one clear shadow, a second one
  lighter, the far ones faint. Indoor arenas stay more even (VT1 1.3/1.3/1.0/1.0, VT2
  1.6/1.0/0.7/0.6), with more light off the roof and walls (`skyLevel` 0.15/0.12): close-ups facing
  away from the key light went dark otherwise.
- **Haze** (`lighting.fog`: `density` per world unit, `scatter`, `g`, `maxDistance`;
  `VNBA_RT_FOG=<density>`): the stage's lights scattered towards the eye along each view ray (6
  jittered samples, their cones and falloff, unshadowed, Henyey-Greenstein lobe), the surface behind
  dimmed by the transmittance; none in the first 3-15 m (no veil on the lens, no glare blob next
  to a near tower). Tokyo 0.0006 / 6, indoor 0.0003 / 4. The composition now also darkens where the
  result is below colour x gain (haze, shoulder): colour x mul + add equals it exactly.
- **Level 5 vs 6**: level 5 is direct light (sky, sun, spots, lines, emitters) plus the light the
  ground bounces up, analytic, one colour (`groundAlbedo` times our light on the ground below the
  point, over the lower hemisphere's share); nearby hits only take the sky away. Level 6 traces it:
  what each hemisphere ray finds up to 40 m brings its albedo times our light there (one light
  sampled with a shadow ray), and an emissive material's hit brings its own colour as light (the
  neon rail tints players, boards and boxes green). Differences: colour bleeding (a red shirt on
  the chin, the green floor on legs and boards), glow from emissive things, shadowed bounce.

### Close-ups without the court's frame, haze near the source (2026-12-03)

- When the stage's lights cannot be placed (no court frame: the attract's player profiles, some
  close-ups), relight falls back to the game's light as the sun, with our shadows. Before, only
  the sky (~15%) was left and those shots went nearly black.
- The haze ignores the air within ~40-160 units of each light (its housing): next to a near
  tower it only washed the floor out. Tokyo's cone stays at 42 degrees: a narrower one left
  in-bounds floor dark, which read as a missing light. Tokyo's sky level is 0.05 and its haze
  density 0.0004.

### Matte hair (2026-12-03)

Players and objects without a material of their own: dark texels lose our specular, and the sheen
painted into dark, unsaturated, busy textures (hair: strands vary ~4% between neighbouring pixels,
cloth in its painted shade <1%) is absorbed, its mid tones pulled towards the darks. Hair and face
share one polygon and texture, and texture addresses (tcw) depend on which players a match loaded,
so a per-texture material could not single out hair.

## Texture maps of our own (2026-12-03)

`core/rend/texmaps.h`: maps laid over the game's textures, found by the texture's content hash
(the custom textures' one), the game's texture untouched: `<hash>.mul.png` (colour multiplier,
128 = x1), `<hash>.add.png`, `<hash>.mat.png` (roughness, specular 128 = x1, sheen absorbed) and
`<hash>.nrm.png` (tangent-space normals), each with alpha = how much. From `VNBA_TEXMAPS`,
`data/texmaps/<game>/` or the built-in `resources/texmaps/<game>/`.

Vulkan (any level, ray tracing or not): the game's fragment shader multiplies and adds the colour
maps to the texture and scales the game's own highlight (the offset colour) by the material's
specular. Bound per polygon at set 1, bindings 4-6.

First maps: the players' hair (`tools/texmaps/hairmaps.py`, from the ROM textures' manifests): hair
found as what is not the face's skin tone touching the top or the sides (the back of the head on
the ear textures), its painted sheen flattened (mul) and the game's highlight cut to 1/8 (mat).
21 textures in VT1, 63 + their hash variants in VT2.

Relight (levels 5 and 6): `rt_materials.cpp` draws the opaque and punch-through polygons whose
texture has a mat or nrm map again, with the game's positions and depth (depth test, equal
passes), into two full-resolution targets read by the relight: the mat map (roughness, specular
scale, sheen absorbed, coverage) and the nrm map's normal in view space (its tangent frame from
the screen derivatives of the position and the texture coordinates). The mat map replaces the
default material and the hair heuristic where it covers; the normal is used by our lights only
(E), while E_game keeps the game's normal, so unshadowed the relief is our light's, not a gain.
`VNBA_RT_RELIGHTDBG=5` shows the mat map, `6` the normal our lights use.

Normal maps from a texture's own shading: `tools/texmaps/bumpmaps.py` (luminance as height,
high-passed). First ones: VT1's brick walls.

Over the HD textures only (2026-12-03): the maps are painted over the HD pack's images (same hash)
and used only while a texture is replaced by its HD image (`is_custom_replaced`); without the HD
pack they do nothing. `hairmaps.py` finds the hair on the original texture (robust at its size),
then refines its edge on the HD pixels (the skin model again, per HD pixel, in a band along the
original mask's edge) and computes the flattening from the HD pixels: maps at the HD size.
Exceptions marked by eye: `FOREHEAD` (high foreheads) and `EXTRA` (hair the colour can't tell
from the skin, e.g. Courier's curls).
