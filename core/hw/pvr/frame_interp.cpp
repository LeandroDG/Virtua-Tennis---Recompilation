// 120 fps mode, see frame_interp.h
//
// The game submits its geometry already transformed to screen space, in the same
// order every frame. Each TA strip of the new frame is matched with the strip of the
// previous frame that has the same render state and vertex count (searching forward,
// in submission order), and the in-between frame uses the average of both vertex
// positions (x, y and 1/w). Colors, UVs, textures, index and draw order are the ones
// of the new frame. Strips without a match, or that jump too far, are drawn where the
// new frame has them. If too little of the frame matches (scene cut, menu change...)
// no in-between frame is made and the new frame is simply shown for both refreshes.
#include "frame_interp.h"
#include "Renderer_if.h"
#include "cfg/option.h"

#include <chrono>
#include <cmath>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#endif

extern u32 FrameCount;

namespace frameinterp
{

struct Strip
{
	u32 first;
	u32 count;
	u32 tsp;
	u32 tcw;
	u32 pcw;
	u32 isp;
	u32 tileclip;

	bool sameAs(const Strip& o) const {
		return count == o.count && tsp == o.tsp && tcw == o.tcw && pcw == o.pcw
				&& isp == o.isp && tileclip == o.tileclip;
	}
};

struct Frame
{
	std::vector<Strip> strips[3];	// opaque, punch-through, translucent
	std::vector<Vertex> verts;
	std::vector<ModTriangle> modtrig;
	u32 mvoCount = 0;
	u32 mvoTrCount = 0;
	u32 frameNumber = 0;
	u32 width = 0;
	u32 height = 0;
	bool valid = false;
};

static Frame cur;		// strips captured while parsing the current context
static Frame prev;		// last to-screen frame
static std::vector<Vertex> midVerts;
static std::vector<ModTriangle> midModtrig;
static bool midFrame;

// Max per-frame movement (in native 640x480 pixels) still considered the same object
constexpr float MaxJump = 96.f;
// Search window when looking for a strip of the new frame in the previous one
constexpr size_t SearchWindow = 48;
// Min fraction of the vertices that must match to make an in-between frame
constexpr float MinMatchedRatio = 0.4f;

static bool isInvalid(const Vertex& v) {
	return std::isnan(v.x) || std::fabs(v.x) > 1e25f || std::isnan(v.y) || std::fabs(v.y) > 1e25f
			|| std::isnan(v.z) || v.z > 3.4e37f;
}

static bool supported()
{
	if (!config::FrameInterpolation || config::EmulateFramebuffer || settings.input.fastForwardMode)
		return false;
	if (config::RendererType != RenderType::DirectX11 && config::RendererType != RenderType::DirectX11_OIT)
		return false;
	// With vsync the extra frame takes one refresh: needs at least a 120 Hz display
	if (config::VSync && settings.display.refreshRate < 100.f)
		return false;
	return true;
}

void captureStrips(const rend_context& ctx, const RenderPass& previousPass, const RenderPass& pass)
{
	if (!config::FrameInterpolation)
		return;
	if (previousPass.op_count == 0 && previousPass.pt_count == 0 && previousPass.tr_count == 0)
		for (auto& list : cur.strips)
			list.clear();
	const std::vector<PolyParam> *lists[3] { &ctx.global_param_op, &ctx.global_param_pt, &ctx.global_param_tr };
	const u32 from[3] { previousPass.op_count, previousPass.pt_count, previousPass.tr_count };
	const u32 to[3] { pass.op_count, pass.pt_count, pass.tr_count };
	for (int l = 0; l < 3; l++)
		for (u32 i = from[l]; i < to[l]; i++)
		{
			const PolyParam& pp = (*lists[l])[i];
			if (pp.count == 0)
				continue;
			cur.strips[l].push_back({ pp.first, pp.count, pp.tsp.full, pp.tcw.full, pp.pcw.full, pp.isp.full, pp.tileclip });
		}
}

// Averages the matching strips of prev and the new frame into midVerts.
// Returns the number of vertices that were interpolated.
static size_t interpolateStrips(const rend_context& ctx, size_t& total)
{
	size_t matched = 0;
	total = 0;
	for (int l = 0; l < 3; l++)
	{
		const std::vector<Strip>& prevStrips = prev.strips[l];
		size_t next = 0;
		for (const Strip& s : cur.strips[l])
		{
			total += s.count;
			const size_t end = std::min(prevStrips.size(), next + SearchWindow);
			size_t found = end;
			for (size_t k = next; k < end; k++)
				if (prevStrips[k].sameAs(s)) {
					found = k;
					break;
				}
			if (found == end)
				continue;
			next = found + 1;
			const Vertex *pv = &prev.verts[prevStrips[found].first];
			const Vertex *nv = &ctx.verts[s.first];
			bool tooFar = false;
			for (u32 i = 0; i < s.count && !tooFar; i++)
				if (!isInvalid(pv[i]) && !isInvalid(nv[i]))
					tooFar = std::fabs(pv[i].x - nv[i].x) > MaxJump || std::fabs(pv[i].y - nv[i].y) > MaxJump;
			if (tooFar)
				continue;
			Vertex *mv = &midVerts[s.first];
			for (u32 i = 0; i < s.count; i++)
			{
				if (isInvalid(pv[i]) || isInvalid(nv[i]))
					continue;
				mv[i].x = (pv[i].x + nv[i].x) * 0.5f;
				mv[i].y = (pv[i].y + nv[i].y) * 0.5f;
				mv[i].z = (pv[i].z + nv[i].z) * 0.5f;
			}
			matched += s.count;
		}
	}
	return matched;
}

static void interpolateModVolumes(const rend_context& ctx)
{
	midModtrig = ctx.modtrig;
	if (prev.modtrig.size() != ctx.modtrig.size() || prev.mvoCount != ctx.global_param_mvo.size()
			|| prev.mvoTrCount != ctx.global_param_mvo_tr.size())
		return;
	for (size_t i = 0; i < midModtrig.size(); i++)
	{
		const float *p = &prev.modtrig[i].x0;
		const float *n = &ctx.modtrig[i].x0;
		bool tooFar = false;
		for (int c = 0; c < 9 && !tooFar; c++)
			tooFar = c % 3 != 2 && std::fabs(p[c] - n[c]) > MaxJump;
		if (tooFar)
			continue;
		float *m = &midModtrig[i].x0;
		for (int c = 0; c < 9; c++)
			m[c] = (p[c] + n[c]) * 0.5f;
	}
}

// Duration of a game frame, to space the in-between frame without vsync
static double frameInterval = 1.0 / 60.0;

bool prepare(rend_context& ctx)
{
	midFrame = false;
	if (!supported() || ctx.isRTT || !ctx.matrices.empty())
	{
		prev.valid = false;
		return false;
	}
	// Not measured: the extra waiting would itself slow the frames down
	frameInterval = std::max(ctx.swapInterval, 1) / 60.0;

	if (prev.valid && FrameCount - prev.frameNumber <= 4
			&& prev.width == ctx.framebufferWidth && prev.height == ctx.framebufferHeight)
	{
		midVerts = ctx.verts;
		size_t total;
		size_t matched = interpolateStrips(ctx, total);
		if (total > 0 && matched >= total * MinMatchedRatio)
		{
			interpolateModVolumes(ctx);
			midFrame = true;
		}
	}
	// Keep this frame as the reference for the next one
	for (int l = 0; l < 3; l++)
		prev.strips[l].swap(cur.strips[l]);
	prev.verts = ctx.verts;
	prev.modtrig = ctx.modtrig;
	prev.mvoCount = ctx.global_param_mvo.size();
	prev.mvoTrCount = ctx.global_param_mvo_tr.size();
	prev.frameNumber = FrameCount;
	prev.width = ctx.framebufferWidth;
	prev.height = ctx.framebufferHeight;
	prev.valid = true;

	return midFrame;
}

void swapVertices(rend_context& ctx)
{
	ctx.verts.swap(midVerts);
	ctx.modtrig.swap(midModtrig);
}

int presentDivisor() {
	return midFrame ? 2 : 1;
}

// Waits with sub-millisecond precision (a plain sleep can last a whole 15.6 ms timer tick on Windows)
static void preciseWait(double seconds)
{
#ifdef _WIN32
	static HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
	if (timer != nullptr)
	{
		LARGE_INTEGER due;
		due.QuadPart = -(LONGLONG)(seconds * 10'000'000.0);	// relative, in 100 ns units
		if (SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE))
		{
			WaitForSingleObject(timer, INFINITE);
			return;
		}
	}
#endif
	std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
}

static u32 inBetweenCount;

u32 inBetweenFrames() {
	return inBetweenCount;
}

void inBetweenPresented(double renderSeconds)
{
	inBetweenCount++;
	if (config::VSync)
		return;
	// Show the real frame half a game frame after the in-between one
	double wait = frameInterval / 2.0 - renderSeconds;
	if (wait > 0.0005)
		preciseWait(wait);
}

}
