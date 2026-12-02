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
// Prototype: VNBA_MODEL_SMOOTH=<level> (2..6) turns it on.
#include "aot_game.h"
#include "hw/sh4/sh4_if.h"
#include "hw/sh4/sh4_mem.h"
#include "hw/pvr/ta_ctx.h"
#include "hw/pvr/ta_model_smooth.h"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <algorithm>
#include <vector>

extern u32 aot_hook_pc, aot_hook_pc2;
// debug tools may follow the hooked calls too
void (*aot_pre_hook_debug)(u32 pc, Sh4Context *ctx);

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

int level;
u32 hookA = 0xFFFFFFFF, hookB = 0xFFFFFFFF;

struct CacheEntry
{
	u64 hash;
	std::shared_ptr<const ModelSmoothCache> model;	// nullptr: not a supported model
};
std::unordered_map<u32, CacheEntry> cache;
// VNBA_MODEL_SMOOTH_STATS=1: build and per-call times
bool stats;
double buildMs, hashMs;
u32 builds, calls;
std::unordered_map<u32, u32> rebuilds;
}

void aot_model_smooth_init()
{
	const char *env = getenv("VNBA_MODEL_SMOOTH");
	level = env != nullptr ? std::clamp(atoi(env), 0, 6) : 0;
	stats = getenv("VNBA_MODEL_SMOOTH_STATS") != nullptr;
	cache.clear();
	hookA = hookB = 0xFFFFFFFF;
	if (level < 2)
		return;
	const std::string id = aot_game_id();
	for (const GameAddresses& g : Games)
		if (id == g.game
				&& memcmp(&mem_b[g.drawModelA & RAM_MASK], DrawModelASig, sizeof(DrawModelASig)) == 0
				&& memcmp(&mem_b[g.drawModelB & RAM_MASK], DrawModelBSig, sizeof(DrawModelBSig)) == 0)
		{
			hookA = aot_hook_pc = g.drawModelA;
			hookB = aot_hook_pc2 = g.drawModelB;
			NOTICE_LOG(BOOT, "Smooth models: level %d", level);
			return;
		}
	WARN_LOG(BOOT, "Smooth models: game %s not supported", id.c_str());
}

// Called before the hooked block runs
void aot_run_pre_hook(u32 pc, Sh4Context *ctx)
{
	if (aot_pre_hook_debug != nullptr)
		aot_pre_hook_debug(pc, ctx);
	if ((pc != hookA && pc != hookB) || ta_ctx == nullptr)
		return;
	const u32 model = ctx->r[4];
	auto t0 = std::chrono::steady_clock::now();
	const u64 hash = modelSmoothHash(model);
	auto t1 = std::chrono::steady_clock::now();
	if (hash == 0)
		return;
	CacheEntry& entry = cache[model];
	if (entry.hash != hash || (entry.model == nullptr && entry.hash == 0))
	{
		entry.hash = hash;
		entry.model = modelSmoothBuild(model, level, entry.model.get());
		builds++;
		if (stats)
			rebuilds[model]++;
		buildMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
	}
	hashMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
	calls++;
	if (stats && calls % 5000 == 0)
		NOTICE_LOG(BOOT, "Smooth models: %u calls, hash %.3f ms total, %u builds %.2f ms total, %zu cached",
				calls, hashMs, builds, buildMs, cache.size());
	if (stats && calls % 5000 == 0)
	{
		std::vector<std::pair<u32, u32>> top(rebuilds.begin(), rebuilds.end());
		std::sort(top.begin(), top.end(), [](auto& a, auto& b) { return a.second > b.second; });
		for (size_t i = 0; i < top.size() && i < 8; i++)
			NOTICE_LOG(BOOT, "  rebuilt %08X x%u", top[i].first, top[i].second);
	}
	if (entry.model == nullptr)
		return;
	ModelSmoothDraw draw;
	draw.model = entry.model;
	memcpy(draw.m, ctx->xf, sizeof(draw.m));
	ta_ctx->rend.modelDraws.push_back(std::move(draw));
}
