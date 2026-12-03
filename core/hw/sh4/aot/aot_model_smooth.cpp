/*
	This file is part of Flycast.

    Flycast is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 2 of the License, or
    (at your option) any later version.

    Flycast is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Flycast.  If not, see <https://www.gnu.org/licenses/>.
*/
// Smoother 3D models: follows the NAOMI library's draw-model calls (AOT executor only) and hands
// each call's model, tessellated once (hw/pvr/ta_model_smooth.cpp), and matrix to the TA list being
// built. Nothing in the game's code or memory is changed.
// Video > "Smooth Characters" (rend.SmoothCharacters). VNBA_MODEL_SMOOTH=<level> forces a fixed
// level (0: off), VNBA_MODEL_SMOOTH_STATS=1 logs timings.
#include "aot_game.h"
#include "aot_hooks.h"
#include "cfg/option.h"
#include "hw/sh4/sh4_if.h"
#include "hw/sh4/sh4_mem.h"
#include "hw/pvr/ta_ctx.h"
#include "hw/pvr/ta_model_smooth.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>
#include <unordered_map>

namespace
{
// The library's two draw-model wrappers (r4 = model, XMTRX = matrix), same code in both games
// and the light vector of its light block (view space: x right, y up, z towards the viewer;
// ambient level at -8, 1 = no directional light)
struct GameAddresses
{
	const char *game;
	u32 drawModelA, drawModelB;
	u32 lightDir;
};
constexpr GameAddresses Games[] {
	{ "vtenis2c", 0x0C0D3EC0, 0x0C0D3F30, 0x0C1CD700 },
	{ "vtennis",  0x0C0A2F30, 0x0C0A2FA0, 0x0C233338 },
};
const GameAddresses *game;
constexpr u8 DrawModelASig[32] { 0x0F, 0xC7, 0xE6, 0x2F, 0x03, 0x6E, 0x42, 0x60, 0x22, 0x4F, 0x00, 0x88, 0xE5, 0x55, 0x08, 0x8F,
		0x01, 0x88, 0xE6, 0x53, 0x0B, 0x43, 0xE8, 0x5E, 0x0B, 0x4E, 0x01, 0xE4, 0x26, 0x4F, 0x0B, 0x00 };
constexpr u8 DrawModelBSig[32] { 0x0F, 0xC7, 0xE6, 0x2F, 0x22, 0x4F, 0x03, 0x6E, 0x42, 0x60, 0x00, 0x88, 0xE5, 0x55, 0x08, 0x8F,
		0x01, 0x88, 0xE6, 0x53, 0x0B, 0x43, 0xE8, 0x5E, 0x0B, 0x4E, 0x01, 0xE4, 0x26, 0x4F, 0x0B, 0x00 };

constexpr int MaxLevel = 5;
// one more subdivision step per this many pixels of on-screen radius (at the output resolution)
constexpr float PixelsPerLevel = 50.f;
// smaller models count as this big: the parts of a player (radius 0.4 to 3.3 in VT2) then get the
// same level, and their curved surfaces meet without T-junctions (pinholes where a sleeve meets the
// torso when they were tessellated 4 and 5 times)
constexpr float MinLevelRadius = 4.f;

int fixedLevel = -1;	// VNBA_MODEL_SMOOTH
bool relight;	// VNBA_MODEL_SMOOTH_RELIGHT=1: experimental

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
bool stats;
double buildMs, hashMs;
u32 builds, calls;

bool enabled()
{
	return fixedLevel >= 0 ? fixedLevel >= 2 : (bool)config::SmoothCharacters;
}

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
	if (fixedLevel >= 0)
		return fixedLevel;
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
	const float radiusPx = std::max(r, MinLevelRadius) * std::sqrt(ys) / w * config::RenderResolution / 480.f;
	return std::clamp(1 + (int)(radiusPx / PixelsPerLevel), 1, MaxLevel);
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

void drawModelHook(u32 pc, Sh4Context *ctx)
{
	if (ta_ctx == nullptr || !enabled())
		return;
	const u32 model = ctx->r[4];
	const int level = drawLevel(model, ctx->xf);
	if (level < 2)
		return;
	auto t0 = std::chrono::steady_clock::now();
	const u64 hash = modelSmoothHash(model);
	auto t1 = std::chrono::steady_clock::now();
	if (hash == 0)
		return;
	CacheEntry& entry = cacheEntry(model, level);
	if (entry.hash != hash)
	{
		entry.hash = hash;
		const bool fresh = entry.model == nullptr;
		entry.model = modelSmoothBuild(model, level, entry.model.get());
		if (stats && fresh && entry.model != nullptr)
			NOTICE_LOG(BOOT, "Smooth models: built %08x pr %08x level %d bulge %.3f thickness %.3f ratio %.3f", model, ctx->pr, level,
					entry.model->bulge, entry.model->thickness, entry.model->thickness > 0.f ? entry.model->bulge / entry.model->thickness : 0.f);
		builds++;
		buildMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
	}
	hashMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
	calls++;
	if (stats && calls % 5000 == 0)
		NOTICE_LOG(BOOT, "Smooth models: %u calls, hash %.3f ms total, %u builds %.2f ms total, %zu cached",
				calls, hashMs, builds, buildMs, cache.size());
	if (entry.model == nullptr || entry.model->tooCurved)
		return;
	ModelSmoothDraw draw;
	draw.model = entry.model;
	memcpy(draw.m, ctx->xf, sizeof(draw.m));
	draw.addr = model;
	if (relight && game != nullptr)
	{
		// light in the renderer's view space (x right, y down, depth forward), then into model space
		// with the model's rotation (the rows of XMTRX without the projection)
		const float lv[3] { guestFloat(game->lightDir), -guestFloat(game->lightDir + 4), -guestFloat(game->lightDir + 8) };
		const float ambient = guestFloat(game->lightDir - 8);
		const float *m = draw.m;
		const float r0[3] { m[0], m[4], m[8] }, r1[3] { m[1], m[5], m[9] }, r2[3] { m[2], m[6], m[10] };
		const float n0 = r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2];
		if (n0 > 0.f && ambient >= 0.f && ambient < 0.999f)
		{
			const float kx = (r1[0] * r0[0] + r1[1] * r0[1] + r1[2] * r0[2]) / n0;
			const float ky = (r2[0] * r0[0] + r2[1] * r0[1] + r2[2] * r0[2]) / n0;
			float X[3], Y[3], Z[3];
			for (int i = 0; i < 3; i++)
			{
				X[i] = r1[i] - kx * r0[i];
				Y[i] = r2[i] - ky * r0[i];
				Z[i] = r0[i];
			}
			auto unit = [](float *v) {
				const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
				for (int i = 0; i < 3; i++)
					v[i] = l > 0.f ? v[i] / l : 0.f;
			};
			unit(X); unit(Y); unit(Z);
			for (int i = 0; i < 3; i++)
				draw.light[i] = X[i] * lv[0] + Y[i] * lv[1] + Z[i] * lv[2];
			unit(draw.light);
			draw.ambient = ambient;
			draw.lit = true;
		}
	}
	ta_ctx->rend.modelDraws.push_back(std::move(draw));
}
}

void aot_model_smooth_init()
{
	const char *env = getenv("VNBA_MODEL_SMOOTH");
	fixedLevel = env != nullptr ? std::clamp(atoi(env), 0, 6) : -1;
	stats = getenv("VNBA_MODEL_SMOOTH_STATS") != nullptr;
	relight = getenv("VNBA_MODEL_SMOOTH_RELIGHT") != nullptr && atoi(getenv("VNBA_MODEL_SMOOTH_RELIGHT")) != 0;
	game = nullptr;
	cache.clear();
	aot_remove_pre_hooks(drawModelHook);
	if (fixedLevel == 0)
		return;
	const std::string id = aot_game_id();
	for (const GameAddresses& g : Games)
		if (id == g.game
				&& memcmp(&mem_b[g.drawModelA & RAM_MASK], DrawModelASig, sizeof(DrawModelASig)) == 0
				&& memcmp(&mem_b[g.drawModelB & RAM_MASK], DrawModelBSig, sizeof(DrawModelBSig)) == 0)
		{
			if (!aot_add_pre_hook(g.drawModelA, drawModelHook) || !aot_add_pre_hook(g.drawModelB, drawModelHook))
			{
				// both wrappers or none: half the models smoothed would crack against the rest
				aot_remove_pre_hooks(drawModelHook);
				WARN_LOG(BOOT, "Smooth models: no free hook");
				return;
			}
			game = &g;
			return;
		}
}
