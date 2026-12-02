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
// Ray tracing spike, phase 0 step 2: capture the game's draw-model calls.
// The NAOMI 3D library draws a model with r4 = model pointer and XMTRX = the current matrix,
// which maps model space to (w, x*w, y*w) of the 640x480 frame. Logging it per draw call gives
// the projection the game really uses, and (later) world-space geometry for off-screen casters.
//
// VNBA_RT_CAPTURE=<frame>[,<frame>...] logs every draw call of those frames to
// VNBA_RT_DUMP_DIR/rt_draws_<frame>.txt (AOT executor only). Virtua Tennis 2 addresses.
#include "types.h"
#include "hw/sh4/sh4_if.h"
#include "hw/pvr/Renderer_if.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern u32 aot_hook_pc, aot_hook_pc2;

namespace
{
// Draw-model wrappers of the NAOMI library in Virtua Tennis 2 (reached through its jump table)
constexpr u32 VT2_DRAW_MODEL_A = 0x0C0D3EC0;
constexpr u32 VT2_DRAW_MODEL_B = 0x0C0D3F30;

std::vector<u32> frames;
std::string dir;
FILE *out = nullptr;
u32 outFrame = 0;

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
}

// Called before the hooked block runs
void aot_run_pre_hook(u32 pc, Sh4Context *ctx)
{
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
