// High FPS mode, see frame_interp.h
//
// The game submits its geometry already transformed to screen space, in the same
// order every frame. Each TA strip of the new frame is matched with the strip of the
// previous frame that has the same render state and vertex count (searching forward,
// in submission order). The in-between frames move the matched vertex positions
// (x, y and 1/w) linearly from the previous frame to the new one. Colors, UVs,
// textures, index and draw order are the ones of the new frame. Strips without a match,
// or that jump too far, are drawn where the new frame has them. If too little of the
// frame matches (scene cut, menu change...) no in-between frame is made.
//
// With k frames shown per game frame (the real one being the last), latency grows by
// (k - 1) / k of a game frame. k follows the GPU speed: as many frames as the display
// refresh allows with vsync (2 at 120 Hz, 4 at 240 Hz), or as many as fit in a game
// frame without vsync, up to MaxFrames.
#include "frame_interp.h"
#include "Renderer_if.h"
#include "cfg/option.h"

#include <algorithm>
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
static std::vector<Vertex> baseVerts;		// previous frame vertices, start of the interpolation
static std::vector<ModTriangle> baseModtrig;
static std::vector<std::pair<u32, u32>> pairs;	// (new frame vertex, previous frame vertex) to interpolate
static bool modVolumesMatch;
static std::vector<Vertex> midVerts;
static std::vector<ModTriangle> midModtrig;

// Max per-frame movement (in native 640x480 pixels) still considered the same object
constexpr float MaxJump = 96.f;
// Search window when looking for a strip of the new frame in the previous one
constexpr size_t SearchWindow = 48;
// Min fraction of the vertices that must match to make in-between frames
constexpr float MinMatchedRatio = 0.4f;
// Max frames shown per game frame without vsync
constexpr int MaxFrames = 8;
// Fraction of a game frame the renders may take
constexpr double RenderBudget = 0.85;

using Clock = std::chrono::steady_clock;

static bool active;				// enabled and in use for the current frame
static int frames = 1;			// frames shown for the current game frame (k)
static int targetFrames = 1;	// k the GPU speed allows
static double frameInterval = 1.0 / 60.0;
static double renderTime = 1.0 / 60.0;	// average time to render one frame
static Clock::time_point arrival;		// when the current game frame was received
static Clock::time_point lastSlowdown;
static Clock::time_point lastChange;
static u32 inBetweenCount;

static bool isInvalid(const Vertex& v) {
	return std::isnan(v.x) || std::fabs(v.x) > 1e25f || std::isnan(v.y) || std::fabs(v.y) > 1e25f
			|| std::isnan(v.z) || v.z > 3.4e37f;
}

// Frames that can be shown per game frame on this display (0 if none)
static int maxFrames(int swapInterval)
{
	if (!config::VSync)
		return MaxFrames;
	// One frame per refresh, with the game frame lasting a whole number of refreshes
	return std::min((int)(settings.display.refreshRate / 60.f * swapInterval), MaxFrames);
}

static bool supported()
{
	if (!config::FrameInterpolation || config::EmulateFramebuffer || settings.input.fastForwardMode)
		return false;
	return config::RendererType == RenderType::DirectX11 || config::RendererType == RenderType::DirectX11_OIT;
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

// Fills pairs with the vertices of the new frame that have a match in the previous one.
// Returns the total number of vertices of the new frame.
static size_t matchStrips(const rend_context& ctx)
{
	pairs.clear();
	size_t total = 0;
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
			const u32 pfirst = prevStrips[found].first;
			const Vertex *pv = &prev.verts[pfirst];
			const Vertex *nv = &ctx.verts[s.first];
			bool tooFar = false;
			for (u32 i = 0; i < s.count && !tooFar; i++)
				if (!isInvalid(pv[i]) && !isInvalid(nv[i]))
					tooFar = std::fabs(pv[i].x - nv[i].x) > MaxJump || std::fabs(pv[i].y - nv[i].y) > MaxJump;
			if (tooFar)
				continue;
			for (u32 i = 0; i < s.count; i++)
				if (!isInvalid(pv[i]) && !isInvalid(nv[i]))
					pairs.emplace_back(s.first + i, pfirst + i);
		}
	}
	return total;
}

static bool matchModVolumes(const rend_context& ctx)
{
	if (prev.modtrig.size() != ctx.modtrig.size() || prev.mvoCount != ctx.global_param_mvo.size()
			|| prev.mvoTrCount != ctx.global_param_mvo_tr.size())
		return false;
	for (size_t i = 0; i < ctx.modtrig.size(); i++)
	{
		const float *p = &prev.modtrig[i].x0;
		const float *n = &ctx.modtrig[i].x0;
		for (int c = 0; c < 9; c++)
			if (c % 3 != 2 && std::fabs(p[c] - n[c]) > MaxJump)
				return false;
	}
	return true;
}

// Closest valid number of frames per game frame at or below k
static int validFrames(int k, int maxK)
{
	k = std::clamp(k, 1, std::max(maxK, 1));
	// With vsync, the game frame must last a whole number of refreshes for each frame
	if (config::VSync)
		while (k > 1 && maxK % k != 0)
			k--;
	return k;
}

// Adjusts how many frames to show per game frame to the measured render time:
// one less as soon as they don't fit, one more (at most every second) when there is room.
static void updateTargetFrames(int swapInterval, Clock::time_point now)
{
	const int maxK = maxFrames(swapInterval);
	const double budget = frameInterval * RenderBudget;
	targetFrames = validFrames(targetFrames, maxK);
	if (targetFrames > 1 && targetFrames * renderTime > budget)
	{
		targetFrames = validFrames(targetFrames - 1, maxK);
		lastChange = now;
	}
	else if (now - lastChange >= std::chrono::seconds(1) && now - lastSlowdown >= std::chrono::seconds(3))
	{
		int k = targetFrames + 1;
		while (k <= maxK && validFrames(k, maxK) != k)
			k++;
		if (k <= maxK && k * renderTime <= budget)
		{
			targetFrames = k;
			lastChange = now;
		}
	}
}

int prepare(rend_context& ctx)
{
	frames = 1;
	active = supported() && !ctx.isRTT && ctx.matrices.empty();
	if (!active)
	{
		prev.valid = false;
		return 0;
	}
	const Clock::time_point now = Clock::now();
	arrival = now;
	frameInterval = std::max(ctx.swapInterval, 1) / 60.0;
	updateTargetFrames(std::max(ctx.swapInterval, 1), now);

	bool interpolate = false;
	if (targetFrames > 1 && prev.valid && FrameCount - prev.frameNumber <= 4
			&& prev.width == ctx.framebufferWidth && prev.height == ctx.framebufferHeight)
	{
		size_t total = matchStrips(ctx);
		interpolate = total > 0 && pairs.size() >= total * MinMatchedRatio;
		modVolumesMatch = interpolate && matchModVolumes(ctx);
	}
	// Keep this frame as the reference for the next one, and the previous one as the start of the interpolation
	for (int l = 0; l < 3; l++)
		prev.strips[l].swap(cur.strips[l]);
	baseVerts.swap(prev.verts);
	baseModtrig.swap(prev.modtrig);
	prev.verts = ctx.verts;
	prev.modtrig = ctx.modtrig;
	prev.mvoCount = ctx.global_param_mvo.size();
	prev.mvoTrCount = ctx.global_param_mvo_tr.size();
	prev.frameNumber = FrameCount;
	prev.width = ctx.framebufferWidth;
	prev.height = ctx.framebufferHeight;
	prev.valid = true;

	if (interpolate)
		frames = targetFrames;
	return frames - 1;
}

void buildFrame(const rend_context& ctx, int index)
{
	const float t = (float)(index + 1) / frames;
	midVerts = ctx.verts;
	for (const auto& [n, p] : pairs)
	{
		const Vertex& a = baseVerts[p];
		const Vertex& b = ctx.verts[n];
		Vertex& m = midVerts[n];
		m.x = a.x + (b.x - a.x) * t;
		m.y = a.y + (b.y - a.y) * t;
		m.z = a.z + (b.z - a.z) * t;
	}
	midModtrig = ctx.modtrig;
	if (modVolumesMatch)
		for (size_t i = 0; i < midModtrig.size(); i++)
		{
			const float *a = &baseModtrig[i].x0;
			const float *b = &ctx.modtrig[i].x0;
			float *m = &midModtrig[i].x0;
			for (int c = 0; c < 9; c++)
				m[c] = a[c] + (b[c] - a[c]) * t;
		}
}

void swapVertices(rend_context& ctx)
{
	ctx.verts.swap(midVerts);
	ctx.modtrig.swap(midModtrig);
}

int presentDivisor() {
	return frames;
}

u32 inBetweenFrames() {
	return inBetweenCount;
}

// Waits with sub-millisecond precision (a plain sleep can last a whole 15.6 ms timer tick on Windows)
static void waitUntil(Clock::time_point when)
{
	const double seconds = std::chrono::duration<double>(when - Clock::now()).count();
	if (seconds < 0.0005)
		return;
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

static void addRenderTime(double seconds) {
	renderTime = renderTime * 0.9 + std::clamp(seconds, 0.0, 0.1) * 0.1;
}

void inBetweenPresented(int index, double renderSeconds, double totalSeconds)
{
	inBetweenCount++;
	// Without vsync, presenting only waits for the GPU so it is part of the cost
	addRenderTime(config::VSync ? renderSeconds : totalSeconds);
	if (config::VSync)
		return;
	// Space the frames evenly over the game frame
	const double next = frameInterval * (index + 1) / frames - renderTime;
	waitUntil(arrival + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(next)));
}

void realFrameRendered(double renderSeconds)
{
	if (!active)
		return;
	// The in-between frames give a better measure (with the presentation) when there are some
	if (frames == 1)
		addRenderTime(renderSeconds);
	// Too slow to show all the frames within the game frame: show fewer from now on
	const Clock::time_point now = Clock::now();
	if (frames > 1 && std::chrono::duration<double>(now - arrival).count() > frameInterval)
	{
		lastSlowdown = now;
		lastChange = now;
		targetFrames = validFrames(frames - 1, maxFrames(std::max((int)std::lround(frameInterval * 60.0), 1)));
	}
}

}
