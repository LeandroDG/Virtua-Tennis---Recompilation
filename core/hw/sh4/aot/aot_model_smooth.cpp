// Smooth Characters (rend.SmoothCharacters), game side: a pre-block hook in the AOT executor
// (aot_hook_pc / aot_hook_pc2 in aot_executor.cpp) on the NAOMI library's two draw-model wrappers.
// It hands each call's model, tessellated once (hw/pvr/ta_model_smooth.cpp), and matrix to the TA
// list being built. It only reads the game's registers and memory: nothing is changed.
#include "aot_game.h"
#include "cfg/option.h"
#include "hw/sh4/sh4_if.h"
#include "hw/sh4/sh4_mem.h"
#include "hw/pvr/ta_ctx.h"
#include "hw/pvr/ta_model_smooth.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <string>
#include <unordered_map>
#include <utility>

extern u32 aot_hook_pc, aot_hook_pc2;

namespace
{
// The library's two draw-model wrappers (r4 = model, XMTRX = matrix), same code in both games
struct GameAddresses
{
	const char *game;
	u32 drawModelA, drawModelB;
};
constexpr GameAddresses Games[] {
	{ "vtenis2c", 0x0C0D3EC0, 0x0C0D3F30 },
	{ "vtennis",  0x0C0A2F30, 0x0C0A2FA0 },
};
constexpr u8 DrawModelASig[32] { 0x0F, 0xC7, 0xE6, 0x2F, 0x03, 0x6E, 0x42, 0x60, 0x22, 0x4F, 0x00, 0x88, 0xE5, 0x55, 0x08, 0x8F,
		0x01, 0x88, 0xE6, 0x53, 0x0B, 0x43, 0xE8, 0x5E, 0x0B, 0x4E, 0x01, 0xE4, 0x26, 0x4F, 0x0B, 0x00 };
constexpr u8 DrawModelBSig[32] { 0x0F, 0xC7, 0xE6, 0x2F, 0x22, 0x4F, 0x03, 0x6E, 0x42, 0x60, 0x00, 0x88, 0xE5, 0x55, 0x08, 0x8F,
		0x01, 0x88, 0xE6, 0x53, 0x0B, 0x43, 0xE8, 0x5E, 0x0B, 0x4E, 0x01, 0xE4, 0x26, 0x4F, 0x0B, 0x00 };

constexpr int MaxLevel = 5;
// one more subdivision step per this many pixels of on-screen radius (at the output resolution)
constexpr float PixelsPerLevel = 50.f;
// smaller models count as this big: the parts of a player (radius 0.4 to 3.3 in VT2) then get the
// same level, and their curved surfaces meet without T-junctions
constexpr float MinLevelRadius = 4.f;

struct CacheEntry
{
	u64 hash = 0;
	std::shared_ptr<const ModelSmoothCache> model;	// nullptr: not a supported model
	u64 lastUse = 0;
};
// per model address and level
std::unordered_map<u64, CacheEntry> cache;
u64 useClock;
// entries not drawn for this many draw calls (roughly a minute of play) are dropped
constexpr u64 EvictAfterCalls = 200000;

float guestFloat(u32 addr)
{
	float f;
	memcpy(&f, &mem_b[addr & RAM_MASK], 4);
	return f;
}

// Subdivision level from the model's bounding sphere (header +8: centre, +20: radius) on screen
int drawLevel(u32 model, const float *m)
{
	if ((model & 3) != 0 || (model & RAM_MASK) + 24 > RAM_SIZE)
		return 1;
	const float cx = guestFloat(model + 8), cy = guestFloat(model + 12), cz = guestFloat(model + 16);
	const float r = guestFloat(model + 20);
	const float w = m[0] * cx + m[4] * cy + m[8] * cz + m[12];
	if (!(w > 1e-3f) || !(r > 0.f) || r > 1e5f)
		return 1;
	// XMTRX rows: w, x*w, y*w. The y row minus its share of w is the vertical scale (fy * model scale).
	const float r0[3] { m[0], m[4], m[8] }, r2[3] { m[2], m[6], m[10] };
	const float n0 = r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2];
	const float k = n0 > 0.f ? (r2[0] * r0[0] + r2[1] * r0[1] + r2[2] * r0[2]) / n0 : 0.f;
	float ys = 0.f;
	for (int i = 0; i < 3; i++)
		ys += (r2[i] - k * r0[i]) * (r2[i] - k * r0[i]);
	// In pixels of the picture shown: supersampling's extra pixels are averaged away and need no finer
	// curve (at 3x they made ~2-3 times more vertices: ~5 ms more on the render thread, the frame rate's limit)
	const float radiusPx = std::max(r, MinLevelRadius) * std::sqrt(ys) / w * config::shownPictureHeight() / 480.f;
	if (!std::isfinite(radiusPx))
		return 1;
	return 1 + (int)std::clamp(radiusPx / PixelsPerLevel, 0.f, MaxLevel - 1.f);
}

CacheEntry& cacheEntry(u32 model, int level)
{
	// drop the models not drawn for a while (before taking a reference into the map)
	useClock++;
	if ((useClock & 4095) == 0 && cache.size() > 256)
		for (auto it = cache.begin(); it != cache.end(); )
			it = useClock - it->second.lastUse > EvictAfterCalls ? cache.erase(it) : std::next(it);
	CacheEntry& entry = cache[(u64)model << 3 | level];
	entry.lastUse = useClock;
	return entry;
}
}

// Called by the executor before a draw-model block runs
void aot_model_smooth_draw(Sh4Context *ctx)
{
	if (ta_ctx == nullptr || !config::SmoothCharacters)
		return;
	const u32 model = ctx->r[4];
	const int level = drawLevel(model, ctx->xf);
	if (level < 2)
		return;
	const u64 hash = modelSmoothHash(model);
	if (hash == 0)
		return;
	CacheEntry& entry = cacheEntry(model, level);
	if (entry.hash != hash)
	{
		entry.hash = hash;
		entry.model = modelSmoothBuild(model, level, entry.model.get());
	}
	if (entry.model == nullptr || entry.model->tooCurved)
		return;
	ModelSmoothDraw draw;
	draw.model = entry.model;
	memcpy(draw.m, ctx->xf, sizeof(draw.m));
	ta_ctx->rend.modelDraws.push_back(std::move(draw));
}

// Hooks the draw-model blocks of a supported game (both wrappers or none: half the models smoothed
// would crack against the rest)
void aot_model_smooth_init()
{
	cache.clear();
	aot_hook_pc = aot_hook_pc2 = 0xFFFFFFFF;
	const std::string id = aot_game_id();
	for (const GameAddresses& g : Games)
		if (id == g.game
				&& memcmp(&mem_b[g.drawModelA & RAM_MASK], DrawModelASig, sizeof(DrawModelASig)) == 0
				&& memcmp(&mem_b[g.drawModelB & RAM_MASK], DrawModelBSig, sizeof(DrawModelBSig)) == 0)
		{
			aot_hook_pc = g.drawModelA;
			aot_hook_pc2 = g.drawModelB;
		}
}
