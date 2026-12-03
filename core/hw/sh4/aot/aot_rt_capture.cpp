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
#include "rend/rt/rt_scene.h"
#include <atomic>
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
};
// (everything else game specific, polygons and stages, is in the scene config: rt_scene.h)
constexpr GameAddresses Games[] {
	{ "vtenis2c", 0x0C0D3EC0, 0x0C0D3F30, 0x0C1CD700 },
	{ "vtennis",  0x0C0A2F30, 0x0C0A2FA0, 0x0C233338 },
};
// First 32 bytes of both wrappers (position-independent code, identical in both games)
constexpr u8 DrawModelASig[32] { 0x0F, 0xC7, 0xE6, 0x2F, 0x03, 0x6E, 0x42, 0x60, 0x22, 0x4F, 0x00, 0x88, 0xE5, 0x55, 0x08, 0x8F,
		0x01, 0x88, 0xE6, 0x53, 0x0B, 0x43, 0xE8, 0x5E, 0x0B, 0x4E, 0x01, 0xE4, 0x26, 0x4F, 0x0B, 0x00 };
constexpr u8 DrawModelBSig[32] { 0x0F, 0xC7, 0xE6, 0x2F, 0x22, 0x4F, 0x03, 0x6E, 0x42, 0x60, 0x00, 0x88, 0xE5, 0x55, 0x08, 0x8F,
		0x01, 0x88, 0xE6, 0x53, 0x0B, 0x43, 0xE8, 0x5E, 0x0B, 0x4E, 0x01, 0xE4, 0x26, 0x4F, 0x0B, 0x00 };
const GameAddresses *gameAddr = &Games[0];
// the running game's scene (set when ray tracing attaches to it, read by both threads)
std::atomic<const RtSceneDef *> scene { nullptr };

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
// the stage recognised by its polygons (RtSceneDef::stageDetect) and when it was last seen
std::atomic<int> detectedStage { -1 };
std::atomic<u32> detectedFrame { 0 };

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
	// the stage being played (VNBA_RT_FLOOD=0: always the default stage, for comparisons)
	live.stage = -1;
	static const bool stageOff = getenv("VNBA_RT_FLOOD") != nullptr && atoi(getenv("VNBA_RT_FLOOD")) == 0;
	const RtSceneDef *sc = scene.load();
	if (sc != nullptr && sc->stageAddr != 0 && !stageOff)
	{
		u32 stage;
		memcpy(&stage, &mem_b[sc->stageAddr & RAM_MASK], sizeof(stage));
		live.stage = (int)stage;
	}
	// (a stage recognised by its polygons, seen in the last second)
	if (sc != nullptr && !stageOff && detectedStage >= 0 && FrameCount - detectedFrame < 60)
		live.stage = detectedStage;
	live.valid = true;
	liveCaptured = true;
}
}

// Baked shadows: the game draws its own shadows as textured translucent polygons on the ground.
// With ray-traced shadows they would darken twice, so those strips are dropped from the TA
// stream, as are the stage's other dropped polygons (painted light pools...). The signatures come
// from the scene config; VNBA_RT_DROP=tsp[:tcw],... (hex) overrides the baked shadow list.
namespace
{
std::vector<RtPolyMatch> envDrop;
bool dropBakedShadows = false;
// the camera of the list being parsed (render thread)
RtCamera dropCamera;
// FrameCount of the last frame the renderer drew ray-traced shadows on (aot_rt_drawn)
std::atomic<u32> rtDrawnFrame { 0 };
std::atomic<bool> rtDrawnOnce { false };
std::atomic<int> rtHardware { -1 };
void (*prevPolyHook)(Vertex *v, u32 count, u32 listType, PolyParam *pp);
std::vector<std::vector<float>> paintedBeams;

// Relight per vertex (RtLightingDef::relightVertices): this frame's stage lights in view space and
// the court's light from them, for what the ray-traced pass can't relight
struct VertexLight { float pos[3], axis[3], cosOuter, cosInner, intensity; bool spot; };
std::vector<VertexLight> vertexLights;
float vertexCentreLight = 0.f, vertexSkyLevel = 0.f, vertexFacing = 0.6f, vertexFarStart = 0.f;
bool vertexRelight = false, vertexNeedUserClip = false;
float vertexMaxDistance = 3000.f, vertexMinDist2 = 50.f;

float vertexLightAt(const float p[3], bool centre, const float up[3])
{
	float sum = 0.f;
	for (const VertexLight& l : vertexLights)
	{
		const float d[3] = { l.pos[0] - p[0], l.pos[1] - p[1], l.pos[2] - p[2] };
		const float d2 = std::max(d[0] * d[0] + d[1] * d[1] + d[2] * d[2], vertexMinDist2);
		const float inv = 1.f / std::sqrt(d2);
		float cone = 1.f;
		if (l.spot)
		{
			const float c = -(d[0] * l.axis[0] + d[1] * l.axis[1] + d[2] * l.axis[2]) * inv;
			float t = std::clamp((c - l.cosOuter) / std::max(l.cosInner - l.cosOuter, 1e-4f), 0.f, 1.f);
			cone = t * t * (3.f - 2.f * t);
		}
		const float ndl = centre ? std::max((d[0] * up[0] + d[1] * up[1] + d[2] * up[2]) * inv, 0.f) : vertexFacing;
		sum += l.intensity * cone * ndl / d2;
	}
	return sum;
}

void relightVertices(Vertex *v, u32 count, u32 listType, const PolyParam *pp)
{
	// (not the glows: additive; nor the 2D overlays, where the 3D scene's polygons use user clipping)
	if (listType == ListType_Translucent && pp->tsp.DstInstr == 1)
		return;
	if (vertexNeedUserClip && ((pp->pcw.full >> 16) & 3) != 2)
		return;
	for (u32 i = 0; i < count; i++)
	{
		if (!(v[i].z > 0.f))
			continue;
		const float w = 1.f / v[i].z;
		// (the far backdrop, the city, keeps its own light; opaque ones only where the ray-traced
		// pass doesn't reach)
		if (w > vertexMaxDistance || (listType == ListType_Opaque && w < vertexFarStart))
			continue;
		const float p[3] = { (v[i].x - dropCamera.cx) * w / dropCamera.fx, (v[i].y - dropCamera.cy) * w / dropCamera.fy, w };
		const float rl = vertexSkyLevel + (1.f - vertexSkyLevel) * vertexLightAt(p, false, nullptr) / vertexCentreLight;
		const float m = std::pow(std::clamp(rl, 0.1f, 1.8f), 1.f / 2.2f);
		for (int k = 0; k < 3; k++)
			v[i].col[k] = (u8)std::min(255.f, v[i].col[k] * m + 0.5f);
	}
}

// A painted beam (the stage's media.beamPolys): a long bright strip. Its vertices are kept in view
// space for the renderer, which turns them into a beam of light.
bool takePaintedBeam(const RtMediaDef::BeamPolys& def, u32 defIndex, const Vertex *v, u32 count)
{
	if (!dropCamera.valid || count < 3)
		return false;
	u32 sum = 0;
	for (u32 i = 0; i < count; i++)
		sum += v[i].col[0] + v[i].col[1] + v[i].col[2];
	if (sum < 64 * 3 * count)
		return false;
	std::vector<float> pts { (float)defIndex };
	float lo[3] = { 1e30f, 1e30f, 1e30f }, hi[3] = { -1e30f, -1e30f, -1e30f };
	for (u32 i = 0; i < count; i++)
	{
		if (!(v[i].z > 0.f))
			return false;
		const float w = 1.f / v[i].z;
		const float p[3] = { (v[i].x - dropCamera.cx) * w / dropCamera.fx, (v[i].y - dropCamera.cy) * w / dropCamera.fy, w };
		for (int k = 0; k < 3; k++)
		{
			pts.push_back(p[k]);
			lo[k] = std::min(lo[k], p[k]);
			hi[k] = std::max(hi[k], p[k]);
		}
	}
	const float extent = std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]) + (hi[2] - lo[2]) * (hi[2] - lo[2]));
	if (extent < def.minLength || hi[2] > 5000.f)
		return false;
	paintedBeams.push_back(std::move(pts));
	return true;
}

bool dropStrip(const RtPolyMatch& sig, const RtSceneDef *sc, const Vertex *v, u32 count, const PolyParam *pp)
{
	auto colourSum = [&] {
		u32 sum = 0;
		for (u32 i = 0; i < count; i++)
			sum += v[i].col[0] + v[i].col[1] + v[i].col[2];
		return sum;
	};
	// the same blending is used by logos (intensity colours) and light glows (bright)
	if (sig.darkPacked && (pp->pcw.Col_Type != 0 || colourSum() >= 64 * 3 * count))
		return false;
	if (sig.dark && colourSum() >= 32 * 3 * count)
		return false;
	// the ball's shadow (a small dark disc under it, under ~25 cm), kept if the config says so
	if (sig.ball && sc != nullptr && sc->render.keepBallShadow && dropCamera.valid && count > 0)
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
			return false;
	}
	return true;
}

void rtPolyHook(Vertex *v, u32 count, u32 listType, PolyParam *pp)
{
	if (prevPolyHook != nullptr)
		prevPolyHook(v, count, listType, pp);
	if (vertexRelight && pp->count != 0 && (listType == ListType_Punch_Through || listType == ListType_Translucent || listType == ListType_Opaque))
		relightVertices(v, count, listType, pp);
	const RtSceneDef *sc = scene.load();
	if (sc != nullptr && pp->count != 0 && (listType == ListType_Opaque || listType == ListType_Translucent))
		for (const RtSceneDef::StageDetect& d : sc->stageDetect)
			if (d.match.matches(pp->tsp.full, pp->tcw.full, listType == ListType_Opaque ? RtPolyMatch::Opaque : RtPolyMatch::Translucent))
			{
				detectedStage = d.stage;
				detectedFrame = FrameCount;
				break;
			}
	if (!dropBakedShadows || listType != ListType_Translucent || pp->count == 0 || sc == nullptr)
		return;
	// Virtua Tennis 2: 3D scene only, its polygons use user tile clipping (inside), 2D logos with
	// the same blending don't
	if (sc->bakedShadowsNeedUserClip && ((pp->pcw.full >> 16) & 3) != 2)
		return;
	const int list = RtPolyMatch::Translucent;
	bool drop = false;
	const RtStageDef& stage = sc->stage(dropCamera.stage);
	for (u32 i = 0; i < stage.media.beamPolys.size() && !drop; i++)
		if (stage.media.beamPolys[i].match.matches(pp->tsp.full, pp->tcw.full, list) && takePaintedBeam(stage.media.beamPolys[i], i, v, count))
			drop = true;
	for (const RtPolyMatch& sig : stage.drop)
		if (sig.matches(pp->tsp.full, pp->tcw.full, list))
			drop = true;
	if (!drop)
		for (const RtPolyMatch& sig : envDrop.empty() ? sc->bakedShadows : envDrop)
			if (sig.matches(pp->tsp.full, pp->tcw.full, list))
			{
				drop = dropStrip(sig, sc, v, count, pp);
				break;
			}
	if (drop)
	{
		// skip the strip's vertices too
		pp->first += pp->count;
		pp->count = 0;
	}
}
}

void aot_rt_frame(bool rayTracing, const void *key)
{
	static const char *envList = getenv("VNBA_RT_DROP");
	static bool init;
	if (!init)
	{
		init = true;
		if (envList != nullptr && strcmp(envList, "default") != 0)
			for (const char *p = envList; *p; )
			{
				char *end;
				RtPolyMatch sig;
				sig.tsp = (u32)strtoul(p, &end, 16);
				sig.tspMask = 0xffffffff;
				if (*end == ':')
				{
					sig.tcw = (u32)strtoul(end + 1, &end, 16);
					sig.tcwMask = 0xffffffff;
				}
				envDrop.push_back(sig);
				p = *end ? end + 1 : end;
			}
	}
	// the scene: also without ray tracing (VNBA_RT_DROP=default checks the drop list alone)
	static std::string lastGame;
	const std::string game = aot_game_id();
	if (game != lastGame)
	{
		lastGame = game;
		scene = rt_scene(game);
	}
	// (not when the game has no directional light: ray tracing draws no shadows then, keep its own)
	// nor when the renderer hasn't drawn them lately (another renderer, Per Pixel sorting, no
	// ray query support, a failure): the game would be left without shadows
	const bool rtDrawing = rtDrawnOnce && FrameCount - rtDrawnFrame < 30;
	const RtCamera cam = aot_rt_camera(key);
	dropCamera = cam;
	paintedBeams.clear();
	// relight per vertex: the stage's lights in view space (the court's world frame, as the renderer)
	vertexRelight = false;
	vertexLights.clear();
	if (rayTracing && (aot_rt_effects() & 0x10) && cam.valid && cam.worldValid && scene.load() != nullptr)
	{
		const RtStageDef& st = scene.load()->stage(cam.stage);
		const float *W = cam.world;
		const float s = std::sqrt(W[1] * W[1] + W[4] * W[4] + W[7] * W[7]);
		const float up[3] = { W[1] / s, W[4] / s, W[7] / s };
		const float t[3] = { W[9], W[10], W[11] };
		if (st.lighting.relightVertices && s > 1e-4f && t[0] * up[0] + t[1] * up[1] + t[2] * up[2] < -3.f)
		{
			auto toView = [&](const std::array<float, 3>& p, float sx, float sz, float out[3]) {
				for (int k = 0; k < 3; k++)
					out[k] = t[k] + (W[k * 3] * p[0] * sx + W[k * 3 + 1] * p[1] + W[k * 3 + 2] * p[2] * sz) / s;
			};
			for (const RtLightDef& def : st.lights)
				for (int m = 0; m < 4; m++)
				{
					if ((m & ~def.mirror) != 0)
						continue;
					const float sx = (m & 1) ? -1.f : 1.f, sz = (m & 2) ? -1.f : 1.f;
					VertexLight l {};
					toView(def.pos, sx, sz, l.pos);
					l.spot = def.hasAim;
					if (def.hasAim)
					{
						float a[3];
						toView(def.aim, sx, sz, a);
						const float d[3] = { a[0] - l.pos[0], a[1] - l.pos[1], a[2] - l.pos[2] };
						const float n = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
						for (int k = 0; k < 3; k++)
							l.axis[k] = d[k] / n;
						l.cosOuter = std::cos(def.outer * 3.14159265f / 180.f);
						l.cosInner = std::cos(def.inner * 3.14159265f / 180.f);
					}
					l.intensity = (0.2126f * def.color[0] + 0.7152f * def.color[1] + 0.0722f * def.color[2]) * def.intensity * def.intensities[m];
					vertexLights.push_back(l);
				}
			vertexFacing = st.lighting.vertexFacing;
			vertexCentreLight = vertexLightAt(t, true, up);
			vertexSkyLevel = st.lighting.skyLevel >= 0.f ? st.lighting.skyLevel : 0.2f;
			vertexFarStart = st.lighting.farFade[1];
			vertexMaxDistance = st.lighting.vertexMaxDistance;
			vertexMinDist2 = std::max(st.lighting.minDistance * st.lighting.minDistance, 50.f);
			vertexNeedUserClip = scene.load()->bakedShadowsNeedUserClip;
			vertexRelight = vertexCentreLight > 0.f;
		}
	}
	dropBakedShadows = (rayTracing ? rtDrawing && cam.valid && cam.ambient < 0.99f : envList != nullptr) && scene.load() != nullptr;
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
	// relight: the scene lit by our lights (the game's light divided out), see docs/RT Lighting
	// Architecture.md; path traced: plus indirect light (bounces)
	{ "relight (experimental)", 0x1f },
	{ "path traced (experimental)", 0x3f },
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

void aot_rt_drawn()
{
	rtDrawnFrame = FrameCount;
	rtDrawnOnce = true;
}

void aot_rt_set_hardware(bool supported)
{
	rtHardware = supported ? 1 : 0;
}

int aot_rt_hardware()
{
	return rtHardware;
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
	const RtSceneDef *sc = scene.load();
	return rtEnabled && sc != nullptr && sc->net.valid() && sc->net.matches(tsp, tcw, RtPolyMatch::Translucent);
}

bool aot_rt_is_net_tape(u32 tsp, u32 tcw)
{
	const RtSceneDef *sc = scene.load();
	return rtEnabled && sc != nullptr && sc->netTape.valid() && sc->netTape.matches(tsp, tcw, RtPolyMatch::Opaque);
}

bool aot_rt_is_alpha_caster(u32 tsp, u32 tcw)
{
	const RtSceneDef *sc = scene.load();
	if (!rtEnabled || sc == nullptr)
		return false;
	for (const RtPolyMatch& m : sc->alphaCasters)
		if (m.matches(tsp, tcw, RtPolyMatch::Translucent))
			return true;
	return false;
}

const RtSceneDef *aot_rt_scene()
{
	return scene.load();
}

const std::vector<std::vector<float>>& aot_rt_painted_beams()
{
	return paintedBeams;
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
		{
			gameAddr = found;
			scene = rt_scene(id);
		}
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
