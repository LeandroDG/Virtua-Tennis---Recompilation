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
// Ray tracing support: follow the game's draw-model calls.
// The NAOMI 3D library draws a model with r4 = model pointer and XMTRX = the current matrix,
// which maps model space to (w, x*w, y*w) of the 640x480 frame. Its rows give the projection the
// game really uses (centre and scales), which the renderer needs to rebuild view-space positions.
//
// VNBA_RT_CAPTURE=<frame>[,<frame>...] also logs every draw call of those frames to
// VNBA_RT_DUMP_DIR/rt_draws_<frame>.txt (AOT executor only). Virtua Tennis 2 addresses.
#include "aot_rt_capture.h"
#include "aot_game.h"
#include "hw/sh4/sh4_if.h"
#include "hw/sh4/sh4_mem.h"
#include "hw/pvr/Renderer_if.h"
#include "hw/pvr/ta_ctx.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

extern u32 aot_hook_pc, aot_hook_pc2;
extern void (*vnba_poly_hook)(Vertex *v, u32 count, u32 listType, PolyParam *pp);

namespace
{
// Draw-model wrappers of the NAOMI library in Virtua Tennis 2 (reached through its jump table)
constexpr u32 VT2_DRAW_MODEL_A = 0x0C0D3EC0;
constexpr u32 VT2_DRAW_MODEL_B = 0x0C0D3F30;
// Light direction set by the library's set-light function (view space, towards the light)
constexpr u32 VT2_LIGHT_DIR = 0x0C1CD700;

std::vector<u32> frames;
std::string dir;
FILE *out = nullptr;
u32 outFrame = 0;

bool rtEnabled = false;
u32 lastCameraFrame = ~0u;
std::mutex cameraMutex;
RtCamera camera;

struct Init
{
	Init()
	{
		const char *list = getenv("VNBA_RT_CAPTURE");
		if (list == nullptr)
			return;
		for (const char *p = list; *p; )
		{
			char *end;
			frames.push_back((u32)strtoul(p, &end, 10));
			p = *end ? end + 1 : end;
		}
		dir = getenv("VNBA_RT_DUMP_DIR") ? getenv("VNBA_RT_DUMP_DIR") : ".";
		aot_hook_pc = VT2_DRAW_MODEL_A;
		aot_hook_pc2 = VT2_DRAW_MODEL_B;
	}
} init;

float guestFloat(u32 addr)
{
	float f;
	memcpy(&f, &mem_b[addr & RAM_MASK], sizeof(f));
	return f;
}

// XMTRX rows: w = r0.p, x*w = r1.p, y*w = r2.p with r1 = fx*X + cx*r0, r2 = fy*Y + cy*r0
// (X, Y, r0 orthogonal with the same length, the model's scale)
void updateCamera(const Sh4Context *ctx)
{
	float r[3][3];
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++)
			r[i][j] = ctx->xf[4 * j + i];
	auto dot = [](const float *a, const float *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
	const float n0sq = dot(r[0], r[0]);
	if (!(n0sq > 1e-6f))
		return;
	const float cx = dot(r[1], r[0]) / n0sq;
	const float cy = dot(r[2], r[0]) / n0sq;
	float X[3], Y[3];
	for (int k = 0; k < 3; k++)
	{
		X[k] = r[1][k] - cx * r[0][k];
		Y[k] = r[2][k] - cy * r[0][k];
	}
	const float fx = std::sqrt(dot(X, X) / n0sq);
	const float fy = std::sqrt(dot(Y, Y) / n0sq);
	// keep the 3D camera only (not 2D or flattened objects)
	if (fy < 300.f || fy > 10000.f || fx < 300.f || fx > 10000.f || std::abs(dot(X, Y)) > 1e-3f * fx * fy * n0sq)
		return;
	std::lock_guard<std::mutex> _(cameraMutex);
	camera.fx = fx;
	camera.fy = fy;
	camera.cx = cx;
	camera.cy = cy;
	// the library's light vector is (x, y up, z forward): convert to (x, y down, w forward)
	camera.light[0] = guestFloat(VT2_LIGHT_DIR);
	camera.light[1] = -guestFloat(VT2_LIGHT_DIR + 4);
	camera.light[2] = guestFloat(VT2_LIGHT_DIR + 8);
	camera.valid = true;
	lastCameraFrame = FrameCount;
}
}

// Baked shadows: the game draws its own shadows as textured translucent polygons on the ground.
// With ray-traced shadows they would darken twice, so those strips are dropped from the TA
// stream. Signatures are TSP:TCW pairs (hex); VNBA_RT_DROP=tsp:tcw,... overrides the list.
namespace
{
struct PolySignature { u32 tsp, tcw; };
std::vector<PolySignature> dropSignatures;
bool dropBakedShadows = false;
void (*prevPolyHook)(Vertex *v, u32 count, u32 listType, PolyParam *pp);

void rtPolyHook(Vertex *v, u32 count, u32 listType, PolyParam *pp)
{
	if (prevPolyHook != nullptr)
		prevPolyHook(v, count, listType, pp);
	if (!dropBakedShadows || listType != ListType_Translucent || pp->count == 0)
		return;
	for (const PolySignature& sig : dropSignatures)
		if (pp->tsp.full == sig.tsp && (sig.tcw == 0 || pp->tcw.full == sig.tcw))
		{
			// skip the strip's vertices too
			pp->first += pp->count;
			pp->count = 0;
			return;
		}
}

void parseSignatures(const char *list)
{
	dropSignatures.clear();
	for (const char *p = list; p != nullptr && *p; )
	{
		char *end;
		PolySignature sig {};
		sig.tsp = (u32)strtoul(p, &end, 16);
		if (*end == ':')
			sig.tcw = (u32)strtoul(end + 1, &end, 16);
		dropSignatures.push_back(sig);
		p = *end ? end + 1 : end;
	}
}
}

void aot_rt_frame(bool rayTracing)
{
	static bool init;
	static const char *envList = getenv("VNBA_RT_DROP");
	if (!init)
	{
		init = true;
		// Virtua Tennis 2 match: star shadows of the chairs, umpire chair and ball boys (941324e4),
		// net and ball boy shadows (941804c0), player shadows (38080440, 6c1804c0, 381804c0)
		parseSignatures(envList != nullptr ? envList : "941324e4,941804c0,38080440,6c1804c0,381804c0");
	}
	dropBakedShadows = (rayTracing ? aot_rt_camera().valid : envList != nullptr) && !dropSignatures.empty();
	// keep the hook chained, the widescreen patches may reinstall theirs
	if (dropBakedShadows && vnba_poly_hook != rtPolyHook)
	{
		prevPolyHook = vnba_poly_hook;
		vnba_poly_hook = rtPolyHook;
	}
}

bool aot_rt_enable(bool enable)
{
	if (enable && aot_game_id() != "vtenis2c")
		enable = false;
	rtEnabled = enable;
	if (enable)
	{
		aot_hook_pc = VT2_DRAW_MODEL_A;
		aot_hook_pc2 = VT2_DRAW_MODEL_B;
	}
	else if (frames.empty())
	{
		aot_hook_pc = aot_hook_pc2 = 0xFFFFFFFF;
		std::lock_guard<std::mutex> _(cameraMutex);
		camera.valid = false;
	}
	return enable;
}

RtCamera aot_rt_camera()
{
	std::lock_guard<std::mutex> _(cameraMutex);
	return camera;
}

// Called before the hooked block runs
void aot_run_pre_hook(u32 pc, Sh4Context *ctx)
{
	if (rtEnabled && lastCameraFrame != FrameCount)
		updateCamera(ctx);
	if (frames.empty())
		return;
	if (out != nullptr && outFrame != FrameCount)
	{
		fclose(out);
		out = nullptr;
	}
	if (out == nullptr)
	{
		if (std::find(frames.begin(), frames.end(), FrameCount) == frames.end())
			return;
		outFrame = FrameCount;
		std::string path = dir + "/rt_draws_" + std::to_string(FrameCount) + ".txt";
		out = fopen(path.c_str(), "w");
		if (out == nullptr)
			return;
		fprintf(out, "# pc model xf0..xf15 (XMTRX as stored in Sh4Context::xf)\n");
	}
	fprintf(out, "%08X %08X", pc, ctx->r[4]);
	for (int i = 0; i < 16; i++)
		fprintf(out, " %.7g", ctx->xf[i]);
	fprintf(out, "\n");
}
