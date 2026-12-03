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
// VNBA_RT_DUMP_DIR/rt_draws_<frame>.txt (AOT executor only, Virtua Tennis 2 addresses).
#include "aot_rt_capture.h"
#include "aot_game.h"
#include "hw/sh4/sh4_if.h"
#include "hw/sh4/sh4_mem.h"
#include "hw/pvr/Renderer_if.h"
#include "hw/pvr/ta_ctx.h"
#include "oslib/oslib.h"
#include "cfg/option.h"
#include <algorithm>
#include <array>
#include <atomic>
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
// Per game: the NAOMI library's two draw-model wrappers (reached through its jump table) and the
// light direction written by its set-light function (view space, towards the light).
// The library's light block around it: ambient level at -8 (0..1, 1 = no directional light),
// light colour (RGB, multiplies the material colours) at +0x30.
// Found in Virtua Tennis 2, then in Virtua Tennis by byte signature (same library code).
struct GameAddresses
{
	const char *game;
	u32 drawModelA, drawModelB;
	u32 lightDir;
	// the court net: translucent, alpha-textured mesh (TSP and TCW, the texture's address)
	u32 netTsp, netTcw;
	// its tape (white band along the top): opaque, TSP and TCW
	u32 tapeTsp, tapeTcw;
	// the current court (u32, 0: none known)
	u32 courtId;
};
constexpr GameAddresses Games[] {
	{ "vtenis2c", 0x0C0D3EC0, 0x0C0D3F30, 0x0C1CD700, 0x9400225b, 0xd0101d5c, 0x2008a45b, 0xc8101f08, 0x0C172FB4 },
	{ "vtennis",  0x0C0A2F30, 0x0C0A2FA0, 0x0C233338, 0x9400225b, 0xd011d800, 0x2008a45b, 0xc81d1e00, 0 },
};
// Floodlit courts: four light towers at the corners, (+-x, +-y, height) in the court's frame
// (view-space units, ~10 per metre). Fitted to the game's own baked shadows (four per player,
// their directions and lengths: median direction error 2.5 deg over 74 shadows of a rally).
// Virtua Tennis 2 courts: 0 clay, 1 hard, 2 hard (OPEL), 3 grass, 4 the final, on a Tokyo rooftop
// at night.
struct FloodlitCourt
{
	const char *game;
	u32 court;
	float x, y, height;
	float share;	// of the ground's light, per tower
};
constexpr FloodlitCourt FloodlitCourts[] {
	{ "vtenis2c", 4, 152.f, 175.f, 165.f, 0.25f },
};
// First 32 bytes of both wrappers (position-independent code, identical in both games)
constexpr u8 DrawModelASig[32] { 0x0F, 0xC7, 0xE6, 0x2F, 0x03, 0x6E, 0x42, 0x60, 0x22, 0x4F, 0x00, 0x88, 0xE5, 0x55, 0x08, 0x8F,
		0x01, 0x88, 0xE6, 0x53, 0x0B, 0x43, 0xE8, 0x5E, 0x0B, 0x4E, 0x01, 0xE4, 0x26, 0x4F, 0x0B, 0x00 };
constexpr u8 DrawModelBSig[32] { 0x0F, 0xC7, 0xE6, 0x2F, 0x22, 0x4F, 0x03, 0x6E, 0x42, 0x60, 0x00, 0x88, 0xE5, 0x55, 0x08, 0x8F,
		0x01, 0x88, 0xE6, 0x53, 0x0B, 0x43, 0xE8, 0x5E, 0x0B, 0x4E, 0x01, 0xE4, 0x26, 0x4F, 0x0B, 0x00 };
const GameAddresses *gameAddr = &Games[0];

std::vector<u32> frames;
std::string dir;
FILE *out = nullptr;
u32 outFrame = 0;

bool rtEnabled = false;
// Emulation thread: the camera of the TA list being built, from its draw calls
RtCamera live;
bool liveCaptured = false;
// Latched when the list is handed to the renderer (aot_rt_latch), per rend_context: with threaded
// rendering the emulation is already building the next list (another camera) while one renders
std::mutex cameraMutex;
RtCamera camera;	// latest latched
struct LatchedCamera
{
	const void *key = nullptr;
	RtCamera camera;
};
LatchedCamera latched[4];
u32 latchedNext = 0;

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
		aot_hook_pc = Games[0].drawModelA;
		aot_hook_pc2 = Games[0].drawModelB;
	}
} init;

float guestFloat(u32 addr)
{
	float f;
	memcpy(&f, &mem_b[addr & RAM_MASK], sizeof(f));
	return f;
}

// World up direction in view space: the models' vertical axis. The largest group of draw calls
// that agree (within ~2.5 deg) is the static world (court, stands, chairs); players' limbs are
// rotated. Without such a group (e.g. close-ups) the previous direction is kept.
std::vector<std::array<float, 3>> upSamples;
// Each 3D draw call's model-to-view matrix (3x4, rows view x, y, w, then the translation), for
// the world frame (aot_rt_latch)
std::vector<std::array<float, 12>> drawMatrices;

// The largest group of draw calls with the same model-to-view matrix: the static world (court,
// stands, ground, all modelled in world space). Players, chairs, ball boys each have their own.
u32 estimateWorld(std::array<float, 12>& world)
{
	size_t best = 0, bestCount = 0;
	auto same = [](const std::array<float, 12>& a, const std::array<float, 12>& b) {
		// rotation within ~0.1%, translation within 1% of its size or 0.5 unit
		float scale = std::abs(a[0]) + std::abs(a[4]) + std::abs(a[8]) + 1e-6f;
		for (int k = 0; k < 9; k++)
			if (std::abs(a[k] - b[k]) > 1e-3f * scale)
				return false;
		float tl = std::sqrt(a[9] * a[9] + a[10] * a[10] + a[11] * a[11]);
		for (int k = 9; k < 12; k++)
			if (std::abs(a[k] - b[k]) > std::max(0.5f, 0.01f * tl))
				return false;
		return true;
	};
	for (size_t i = 0; i < drawMatrices.size(); i++)
	{
		size_t count = 0;
		for (const auto& m : drawMatrices)
			if (same(drawMatrices[i], m))
				count++;
		if (count > bestCount)
		{
			bestCount = count;
			best = i;
		}
	}
	if (bestCount < 3)
		return 0;
	world = drawMatrices[best];
	return (u32)bestCount;
}
std::array<float, 3> lastUp {};
bool lastUpValid = false;

u32 estimateUp(std::array<float, 3>& up)
{
	size_t best = 0, bestCount = 0;
	for (size_t i = 0; i < upSamples.size(); i++)
	{
		size_t count = 0;
		for (const auto& b : upSamples)
			if (upSamples[i][0] * b[0] + upSamples[i][1] * b[1] + upSamples[i][2] * b[2] > 0.999f)
				count++;
		if (count > bestCount)
		{
			bestCount = count;
			best = i;
		}
	}
	if (bestCount < 3)
		return 0;
	up = {};
	for (const auto& b : upSamples)
		if (upSamples[best][0] * b[0] + upSamples[best][1] * b[1] + upSamples[best][2] * b[2] > 0.999f)
			for (int k = 0; k < 3; k++)
				up[k] += b[k];
	const float len = std::sqrt(up[0] * up[0] + up[1] * up[1] + up[2] * up[2]);
	for (int k = 0; k < 3; k++)
		up[k] /= len;
	return (u32)bestCount;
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

	// model-to-view: view x = (sx - cx) w / fx = (r1.p + t1 - cx (r0.p + t0)) / fx, likewise y; w
	{
		std::array<float, 12> m;
		const float t[3] = { ctx->xf[12], ctx->xf[13], ctx->xf[14] };
		for (int k = 0; k < 3; k++)
		{
			m[k] = X[k] / fx;
			m[3 + k] = Y[k] / fy;
			m[6 + k] = r[0][k];
		}
		m[9] = (t[1] - cx * t[0]) / fx;
		m[10] = (t[2] - cy * t[0]) / fy;
		m[11] = t[0];
		drawMatrices.push_back(m);
	}
	// model y axis in view space (x right, y down, w forward)
	{
		float ax[3] = { X[1] / fx, Y[1] / fy, r[0][1] };
		const float len = std::sqrt(dot(ax, ax));
		if (len > 1e-6f)
		{
			const float sign = ax[1] > 0.f ? -1.f : 1.f;	// up is towards the top of the screen
			upSamples.push_back({ sign * ax[0] / len, sign * ax[1] / len, sign * ax[2] / len });
		}
	}
	if (liveCaptured)
		return;
	// projection and light: from the list's first 3D draw call
	live.fx = fx;
	live.fy = fy;
	live.cx = cx;
	live.cy = cy;
	// the library's light vector is in its view space (x right, y up, z towards the viewer):
	// rotated 180 deg about x into (x right, y down, w forward). (Measured: with this, the light
	// stays fixed in the world while the camera moves, 0.0 deg drift over the VT2 attract shots.)
	live.light[0] = guestFloat(gameAddr->lightDir);
	live.light[1] = -guestFloat(gameAddr->lightDir + 4);
	live.light[2] = -guestFloat(gameAddr->lightDir + 8);
	live.ambient = guestFloat(gameAddr->lightDir - 8);
	for (int k = 0; k < 3; k++)
		live.lightColor[k] = guestFloat(gameAddr->lightDir + 0x30 + k * 4);
	live.floodlights = 0;
	static const bool floodOff = getenv("VNBA_RT_FLOOD") != nullptr && atoi(getenv("VNBA_RT_FLOOD")) == 0;
	if (gameAddr->courtId != 0 && !floodOff)
	{
		u32 court;
		memcpy(&court, &mem_b[gameAddr->courtId & RAM_MASK], sizeof(court));
		for (const FloodlitCourt& f : FloodlitCourts)
			if (f.court == court && strcmp(f.game, gameAddr->game) == 0)
			{
				static const float share = getenv("VNBA_RT_FLOOD_SHARE") ? (float)atof(getenv("VNBA_RT_FLOOD_SHARE")) : -1.f;
				for (int i = 0; i < 4; i++)
				{
					live.flood[i][0] = (i & 1) ? -f.x : f.x;
					live.flood[i][1] = (i & 2) ? -f.y : f.y;
					live.flood[i][2] = f.height;
					live.flood[i][3] = share >= 0.f ? share : f.share;
				}
				live.floodlights = 4;
			}
	}
	live.valid = true;
	liveCaptured = true;
}
}

// Baked shadows: the game draws its own shadows as textured translucent polygons on the ground.
// With ray-traced shadows they would darken twice, so those strips are dropped from the TA
// stream. Signatures are TSP:TCW pairs (hex); VNBA_RT_DROP=tsp:tcw,... overrides the list.
namespace
{
struct PolySignature
{
	u32 tsp;
	u32 tcw = 0;			// 0: any texture
	bool darkPacked = false;	// packed colours (PCW col type 0) that are dark only
	bool dark = false;			// dark vertex colours only (any colour type)
	// small strips (under ~25 cm): the ball's shadow, a dark disc right under it. Dropped too (the
	// ray-traced ones show, faint); VNBA_RT_KEEP_BALL=1 keeps the game's.
	bool keepSmall = false;
};
std::vector<PolySignature> dropSignatures;
bool dropBakedShadows = false;
// the camera of the list being parsed (render thread)
RtCamera dropCamera;
bool requireUserClip = false;
void (*prevPolyHook)(Vertex *v, u32 count, u32 listType, PolyParam *pp);

void rtPolyHook(Vertex *v, u32 count, u32 listType, PolyParam *pp)
{
	if (prevPolyHook != nullptr)
		prevPolyHook(v, count, listType, pp);
	if (!dropBakedShadows || listType != ListType_Translucent || pp->count == 0)
		return;
	// Virtua Tennis 2: 3D scene only, its polygons use user tile clipping (inside), 2D logos with
	// the same blending don't
	if (requireUserClip && ((pp->pcw.full >> 16) & 3) != 2)
		return;
	// Floodlit courts (Virtua Tennis 2, Tokyo): the light pools the game paints on the ground in
	// front of the neon bars; the bars' real light replaces them (see aot_rt_emitter)
	if (dropCamera.floodlights > 0 && pp->tsp.full == 0x9401a45b && pp->tcw.full == 0xd0150300)
	{
		pp->first += pp->count;
		pp->count = 0;
		return;
	}
	for (const PolySignature& sig : dropSignatures)
		if (pp->tsp.full == sig.tsp && (sig.tcw == 0 || pp->tcw.full == sig.tcw))
		{
			if (sig.darkPacked)
			{
				// the same blending is used by logos (intensity colours) and light glows (bright)
				if (pp->pcw.Col_Type != 0)
					return;
				u32 sum = 0;
				for (u32 i = 0; i < count; i++)
					sum += v[i].col[0] + v[i].col[1] + v[i].col[2];
				if (sum >= 64 * 3 * count)
					return;
			}
			static const bool keepBall = getenv("VNBA_RT_KEEP_BALL") != nullptr && atoi(getenv("VNBA_RT_KEEP_BALL")) != 0;
			if (sig.keepSmall && keepBall && dropCamera.valid && count > 0)
			{
				// size in view space: screen extent * w / focal length
				float x0 = v[0].x, x1 = v[0].x, y0 = v[0].y, y1 = v[0].y, z = 0.f;
				for (u32 i = 0; i < count; i++)
				{
					x0 = std::min(x0, v[i].x);
					x1 = std::max(x1, v[i].x);
					y0 = std::min(y0, v[i].y);
					y1 = std::max(y1, v[i].y);
					z = std::max(z, v[i].z);
				}
				const float w = z > 0.f ? 1.f / z : 0.f;
				if (std::max((x1 - x0) / dropCamera.fx, (y1 - y0) / dropCamera.fy) * w < 2.5f)
					return;
			}
			if (sig.dark)
			{
				u32 sum = 0;
				for (u32 i = 0; i < count; i++)
					sum += v[i].col[0] + v[i].col[1] + v[i].col[2];
				if (sum >= 32 * 3 * count)
					return;
			}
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

void aot_rt_frame(bool rayTracing, const void *key)
{
	// Virtua Tennis 2: star shadows of the chairs, umpire chair and ball boys, net and ball boy
	// shadows (that blending is also used by logos and light glows), player shadows; the ball's
	// shadow (same blendings as the ball boys', small) can be kept (VNBA_RT_KEEP_BALL)
	static const std::vector<PolySignature> vt2Shadows {
		{ 0x941324e4 },
		{ 0x941804c0, 0, true },
		{ 0x38080440 }, { 0x6c1804c0, 0, false, false, true }, { 0x381804c0, 0, false, false, true },
	};
	// Virtua Tennis: player shadows; projected shadows of the net posts, umpire chair, chairs and
	// ball boys (black textured polygons on the ground; the same blendings with bright colours are
	// other things)
	static const std::vector<PolySignature> vt1Shadows {
		{ 0x38880440 },
		{ 0x3819a4db, 0, false, true }, { 0x3819a4e3, 0, false, true },
		{ 0x381ca4db, 0, false, true }, { 0x381da4e3, 0, false, true },
		{ 0x941804c0, 0, false, true }, { 0x6c9804c0, 0, false, true },
		{ 0x9411a4db, 0, false, true }, { 0x9411a4e4, 0, false, true }, { 0x9419a4e4, 0, false, true },
	};
	static bool init;
	static const char *envList = getenv("VNBA_RT_DROP");
	static const bool envOverride = envList != nullptr && strcmp(envList, "default") != 0;
	if (!init)
	{
		init = true;
		if (envOverride)
			parseSignatures(envList);
	}
	static std::string lastGame;
	const std::string game = aot_game_id();
	if (game != lastGame)
	{
		lastGame = game;
		requireUserClip = game == "vtenis2c";
		if (!envOverride)
			dropSignatures = game == "vtenis2c" ? vt2Shadows : game == "vtennis" ? vt1Shadows : std::vector<PolySignature>();
	}
	// (not when the game has no directional light: ray tracing draws no shadows then, keep its own)
	const RtCamera cam = aot_rt_camera(key);
	dropCamera = cam;
	dropBakedShadows = (rayTracing ? cam.valid && cam.ambient < 0.99f : envList != nullptr) && !dropSignatures.empty();
	// keep the hook chained, the widescreen patches may reinstall theirs
	if (dropBakedShadows && vnba_poly_hook != rtPolyHook)
	{
		prevPolyHook = vnba_poly_hook;
		vnba_poly_hook = rtPolyHook;
	}
}

namespace {
// Ray tracing levels (rend.RayTracingLevel), each adds an effect to the previous one
struct RtLevel
{
	const char *name;
	u32 effects;
};
constexpr RtLevel RtLevels[] {
	{ "off (game shadows)", 0 },
	{ "sun shadows on the ground", 0x01 },
	{ "sun shadows on the ground and bodies", 0x03 },
	{ "sun shadows and ambient occlusion", 0x07 },
	{ "all (shadows, occlusion, bounce light)", 0x0f },
};
constexpr int TopLevel = (int)std::size(RtLevels) - 1;

int rtLevel()
{
	// (VNBA_RT_LEVEL: the initial one)
	static bool init;
	if (!init)
	{
		init = true;
		if (const char *v = getenv("VNBA_RT_LEVEL"))
			config::RayTracingLevel.override(std::clamp(atoi(v), 0, TopLevel));
	}
	return std::clamp((int)config::RayTracingLevel, 0, TopLevel);
}
}

int aot_rt_level_count()
{
	return TopLevel + 1;
}

const char *aot_rt_level_name(int level)
{
	return RtLevels[std::clamp(level, 0, TopLevel)].name;
}

void aot_rt_cycle_mode()
{
	const int level = (rtLevel() + 1) % (TopLevel + 1);
	config::RayTracingLevel = level;
	const std::string msg = "Ray tracing " + std::to_string(level) + ": " + RtLevels[level].name;
	NOTICE_LOG(RENDERER, "%s", msg.c_str());
	os_notify(msg.c_str(), 2000);
}

bool aot_rt_mode_on()
{
	return rtLevel() > 0;
}

u32 aot_rt_effects()
{
	// (VNBA_RT_FX: the top level's effects, for comparisons)
	static const char *env = getenv("VNBA_RT_FX");
	const int level = rtLevel();
	if (level == TopLevel && env != nullptr)
		return (u32)strtoul(env, nullptr, 0);
	return RtLevels[level].effects;
}

bool aot_rt_is_net(u32 tsp, u32 tcw)
{
	return rtEnabled && tsp == gameAddr->netTsp && tcw == gameAddr->netTcw;
}

bool aot_rt_is_net_tape(u32 tsp, u32 tcw)
{
	return rtEnabled && tsp == gameAddr->tapeTsp && tcw == gameAddr->tapeTcw;
}

bool aot_rt_emitter(u32 tsp, u32 tcw, bool opaque, float color[3], float& reach)
{
	// Virtua Tennis 2, the Tokyo final: the green neon bars around the court (opaque) and the
	// lamps along the advertising boards behind both baselines (glow sprites, ~2 m up)
	struct Emitter { u32 tsp, tcw; bool opaque; float r, g, b, reach; };
	static const Emitter vt2[] {
		{ 0x200ca45b, 0xc81a4d00, true, 0.35f, 1.f, 0.35f, 60.f },
		{ 0x8409a464, 0xc8159800, false, 1.f, 0.92f, 0.78f, 70.f },
	};
	if (!rtEnabled || strcmp(gameAddr->game, "vtenis2c") != 0)
		return false;
	for (const Emitter& e : vt2)
		if (e.tsp == tsp && e.tcw == tcw && e.opaque == opaque)
		{
			color[0] = e.r;
			color[1] = e.g;
			color[2] = e.b;
			reach = e.reach;
			return true;
		}
	return false;
}

bool aot_rt_enable(bool enable)
{
	if (enable)
	{
		const std::string id = aot_game_id();
		const GameAddresses *found = nullptr;
		for (const GameAddresses& g : Games)
			if (id == g.game)
				found = &g;
		// the code must be the expected one (other revisions may move it)
		if (found == nullptr
				|| memcmp(&mem_b[found->drawModelA & RAM_MASK], DrawModelASig, sizeof(DrawModelASig)) != 0
				|| memcmp(&mem_b[found->drawModelB & RAM_MASK], DrawModelBSig, sizeof(DrawModelBSig)) != 0)
		{
			WARN_LOG(BOOT, "Ray tracing: game %s not supported", id.c_str());
			enable = false;
		}
		else
			gameAddr = found;
	}
	rtEnabled = enable;
	{
		std::lock_guard<std::mutex> _(cameraMutex);
		camera = RtCamera();
		for (LatchedCamera& l : latched)
			l = LatchedCamera();
	}
	if (enable)
	{
		aot_hook_pc = gameAddr->drawModelA;
		aot_hook_pc2 = gameAddr->drawModelB;
	}
	else if (frames.empty())
	{
		aot_hook_pc = aot_hook_pc2 = 0xFFFFFFFF;
		std::lock_guard<std::mutex> _(cameraMutex);
		camera.valid = false;
	}
	return enable;
}

void aot_rt_latch(const void *key)
{
	if (!rtEnabled)
		return;
	RtCamera cam = live;
	cam.valid = liveCaptured;
	std::array<float, 3> up;
	cam.upAgreeing = estimateUp(up);
	if (cam.upAgreeing != 0)
	{
		lastUp = up;
		lastUpValid = true;
	}
	for (int k = 0; k < 3; k++)
		cam.up[k] = lastUp[k];
	cam.upValid = lastUpValid;
	upSamples.clear();
	{
		std::array<float, 12> world;
		cam.worldAgreeing = estimateWorld(world);
		cam.worldValid = cam.worldAgreeing != 0;
		if (cam.worldValid)
			std::copy(world.begin(), world.end(), cam.world);
		drawMatrices.clear();
	}
	liveCaptured = false;

	std::lock_guard<std::mutex> _(cameraMutex);
	camera = cam;
	latched[latchedNext] = { key, cam };
	latchedNext = (latchedNext + 1) % std::size(latched);
}

RtCamera aot_rt_camera(const void *key)
{
	std::lock_guard<std::mutex> _(cameraMutex);
	// newest first: the renderer's contexts are reused
	if (key != nullptr)
		for (u32 i = 1; i <= std::size(latched); i++)
		{
			const LatchedCamera& l = latched[(latchedNext + std::size(latched) - i) % std::size(latched)];
			if (l.key == key)
				return l.camera;
		}
	return camera;
}

// Called before the hooked block runs
void aot_run_pre_hook(u32 pc, Sh4Context *ctx)
{
	if (rtEnabled)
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
