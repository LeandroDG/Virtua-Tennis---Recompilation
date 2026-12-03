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
#include "rt_debug.h"
#include "hw/pvr/ta_ctx.h"
#include "cfg/option.h"
#include "hw/pvr/Renderer_if.h"
#include "hw/sh4/sh4_mem.h"
#include "hw/sh4/aot/aot_rt_capture.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace rt
{

// Virtua Tennis 2 projection scale globals (written by the game's perspective setup at 0x0C0D1CF0)
constexpr u32 VT2_FX_ADDR = 0x0C2D67F8;
constexpr u32 VT2_FY_ADDR = 0x0C2D67FC;

static float readGuestFloat(u32 addr)
{
	float f;
	memcpy(&f, &mem_b[addr & RAM_MASK], sizeof(f));
	return f;
}

static float envFloat(const char *name, float def)
{
	const char *v = getenv(name);
	return v != nullptr ? (float)atof(v) : def;
}

void debugCapture(const rend_context& ctx)
{
	static std::vector<u32> frames;
	static std::string dir;
	static bool init = false;
	if (!init)
	{
		init = true;
		if (const char *list = getenv("VNBA_RT_DUMP_OBJ"))
			for (const char *p = list; *p; )
			{
				char *end;
				frames.push_back((u32)strtoul(p, &end, 10));
				p = *end ? end + 1 : end;
			}
		dir = getenv("VNBA_RT_DUMP_DIR") ? getenv("VNBA_RT_DUMP_DIR") : ".";
	}
	if (frames.empty() || ctx.isRTT || std::find(frames.begin(), frames.end(), FrameCount) == frames.end())
		return;

	// the projection captured from the game's draw calls when ray tracing follows them
	const RtCamera cam = aot_rt_camera(&ctx);
	const float fx = envFloat("VNBA_RT_FX", cam.valid ? cam.fx : readGuestFloat(VT2_FX_ADDR));
	const float fy = envFloat("VNBA_RT_FY", cam.valid ? cam.fy : readGuestFloat(VT2_FY_ADDR));
	const float cx = envFloat("VNBA_RT_CX", cam.valid ? cam.cx : 320.f);
	const float cy = envFloat("VNBA_RT_CY", cam.valid ? cam.cy : 240.f);
	if (!(fx > 1.f && fx < 100000.f && fy > 1.f && fy < 100000.f))
	{
		WARN_LOG(RENDERER, "RT dump: implausible projection scales fx %f fy %f", fx, fy);
		return;
	}

	std::string path = dir + "/rt_frame_" + std::to_string(FrameCount) + ".obj";
	FILE *f = fopen(path.c_str(), "w");
	if (f == nullptr)
		return;
	fprintf(f, "# TA geometry unprojected to view space, frame %u\n", FrameCount);
	fprintf(f, "# fx %f fy %f cx %f cy %f, %zu vertices\n", fx, fy, cx, cy, ctx.verts.size());
	// the world frame (RtCamera::world): view = R p + t, R row-major then t (in view space, before the
	// OBJ's y and w flips)
	if (cam.worldValid)
	{
		fprintf(f, "# world");
		for (int k = 0; k < 12; k++)
			fprintf(f, " %f", cam.world[k]);
		fprintf(f, "\n");
	}

	// All vertices, in TA order. OBJ indices are 1-based.
	for (const Vertex& v : ctx.verts)
	{
		const float w = v.z != 0.f ? 1.f / v.z : 0.f;
		// col is BGRA
		fprintf(f, "v %f %f %f %.3f %.3f %.3f\n", (v.x - cx) * w / fx, -(v.y - cy) * w / fy, -w,
				v.col[2] / 255.f, v.col[1] / 255.f, v.col[0] / 255.f);
	}

	auto writeList = [&](const char *name, const std::vector<PolyParam>& polys) {
		fprintf(f, "g %s\n", name);
		for (size_t i = 0; i < polys.size(); i++)
		{
			const PolyParam& pp = polys[i];
			if (pp.count < 3)
				continue;
			fprintf(f, "# %s %zu isp %08x tsp %08x tcw %08x pcw %08x tex %d\n", name, i,
					pp.isp.full, pp.tsp.full, pp.tcw.full, pp.pcw.full, pp.texture != nullptr);
			// strips separated by primitive restart indices
			u32 stripPos = 0;
			u32 prev[2] {};
			for (u32 j = 0; j < pp.count; j++)
			{
				const u32 v = ctx.idx[pp.first + j];
				if (v >= ctx.verts.size())
				{
					stripPos = 0;
					continue;
				}
				if (stripPos >= 2)
				{
					u32 a = prev[0], b = prev[1];
					if (stripPos & 1)
						std::swap(a, b);
					if (a != b && b != v && a != v)
						fprintf(f, "f %u %u %u\n", a + 1, b + 1, v + 1);
				}
				prev[0] = prev[1];
				prev[1] = v;
				stripPos++;
			}
		}
	};
	writeList("opaque", ctx.global_param_op);
	writeList("punchthrough", ctx.global_param_pt);
	// translucent: with per-triangle sorting the triangles are listed in ctx.sortedTriangles
	if (!ctx.sortedTriangles.empty() && !config::PerStripSorting)
	{
		fprintf(f, "g translucent\n");
		for (const SortedTriangle& t : ctx.sortedTriangles)
		{
			if (t.count == 0 || t.polyIndex >= ctx.global_param_tr.size() || (size_t)t.first + t.count > ctx.idx.size())
				continue;
			const PolyParam& pp = ctx.global_param_tr[t.polyIndex];
			fprintf(f, "# translucent %u isp %08x tsp %08x tcw %08x pcw %08x tex %d\n", t.polyIndex,
					pp.isp.full, pp.tsp.full, pp.tcw.full, pp.pcw.full, pp.texture != nullptr);
			for (u32 j = 0; j + 2 < t.count; j += 3)
				fprintf(f, "f %u %u %u\n", ctx.idx[t.first + j] + 1, ctx.idx[t.first + j + 1] + 1, ctx.idx[t.first + j + 2] + 1);
		}
	}
	else
		writeList("translucent", ctx.global_param_tr);
	fclose(f);
	NOTICE_LOG(RENDERER, "RT dump: %s", path.c_str());
}

} // namespace rt
