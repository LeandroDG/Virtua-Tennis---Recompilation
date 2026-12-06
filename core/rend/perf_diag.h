/*
	Performance diagnostics overlay (F7)

	Shows the frame time and where it goes, averaged over the last second, the last 5 seconds and
	the last minute, plus the worst frame of the last 5 seconds: the render thread's CPU time
	(display lists parsed, textures, model smoothing, commands recorded, present), the CPU waiting
	for the GPU, renders to a texture and, with Vulkan, the GPU time of the frame. The renderers
	report with perfdiag::add() / accum() / Scope, which cost nothing while it is hidden; the OSD
	draws it (gui.cpp). VT_DIAG=1 shows it from the start.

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
#pragma once
#include "types.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iterator>
#include <mutex>

namespace perfdiag
{
enum Metric {
	Frame,		// wall time between two frames shown
	GpuScreen,	// Vulkan: GPU time of the screen's command buffer, from its start to its end
	// summed over each frame (accum()), one sample per frame shown:
	CpuProcess,	// render thread: the frame's display lists parsed (textures included)
	CpuTex,		//   of which textures: decoded, uploaded, HD replacements (Vulkan)
	CpuSmooth,	//   of which Smooth Characters / Round Ball
	CpuRender,	// render thread: commands recorded
	CpuPresent,	// render thread: frame presented
	WaitFrame,	// CPU waiting for the GPU before reusing a frame's command buffers (Vulkan)
	WaitRtt,	// CPU waiting for the GPU: a render to a texture needed in VRAM before it was done
	RttCopy,	// CPU: renders to a texture converted and written to VRAM
	RttPasses,	// renders to a texture (count)
	RttWritten,	// renders to a texture written to VRAM (count)
	TexUpload,	// textures uploaded (KB, Vulkan)
	Count
};
constexpr int FirstAccum = CpuProcess;

inline std::atomic<bool> shown { std::getenv("VT_DIAG") != nullptr };

struct Window {
	double avg = 0;
	double worst = 0;
	u32 n = 0;
};

namespace detail
{
constexpr int Secs = 61;
struct Store {
	std::mutex mutex;
	long long sec[Secs];
	double sum[Secs][Count];
	double worst[Secs][Count];
	u32 n[Secs][Count];
	Store() { std::fill(std::begin(sec), std::end(sec), -1LL); }
};
inline Store store;
inline std::atomic<double> pending[Count] {};

inline long long nowSec() {
	return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}

// One sample of m (ms, or the unit of the metric)
inline void add(Metric m, double v)
{
	using namespace detail;
	if (!shown)
		return;
	const long long s = nowSec();
	const int b = (int)(s % Secs);
	std::lock_guard<std::mutex> _(store.mutex);
	if (store.sec[b] != s)
	{
		store.sec[b] = s;
		for (int i = 0; i < Count; i++) {
			store.sum[b][i] = 0;
			store.worst[b][i] = 0;
			store.n[b][i] = 0;
		}
	}
	store.sum[b][m] += v;
	store.worst[b][m] = std::max(store.worst[b][m], v);
	store.n[b][m]++;
}

// Adds to this frame's sum of m (the metrics from FirstAccum on)
inline void accum(Metric m, double v)
{
	if (!shown)
		return;
	std::atomic<double>& p = detail::pending[m];
	double cur = p.load();
	while (!p.compare_exchange_weak(cur, cur + v))
		;
}

// A frame was shown: one sample of each per-frame sum
inline void flushFrame()
{
	for (int m = FirstAccum; m < Count; m++)
		add((Metric)m, detail::pending[m].exchange(0.0));
}

// Times a CPU section into accum(m)
class Scope
{
public:
	explicit Scope(Metric m) : m(m), on(shown) {
		if (on)
			t0 = std::chrono::steady_clock::now();
	}
	~Scope() { end(); }
	void end() {
		if (on)
			accum(m, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
		on = false;
	}

private:
	Metric m;
	bool on;
	std::chrono::steady_clock::time_point t0;
};

// The last secs seconds (the current one included)
inline Window window(Metric m, int secs)
{
	using namespace detail;
	const long long s = nowSec();
	Window w;
	double sum = 0;
	std::lock_guard<std::mutex> _(store.mutex);
	for (int k = 0; k < secs && k < Secs; k++)
	{
		const long long t = s - k;
		const int b = (int)(t % Secs);
		if (store.sec[b] != t)
			continue;
		sum += store.sum[b][m];
		w.n += store.n[b][m];
		w.worst = std::max(w.worst, store.worst[b][m]);
	}
	w.avg = w.n != 0 ? sum / w.n : 0;
	return w;
}
}
