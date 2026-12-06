/*
	High-resolution render-to-texture bookkeeping shared by the OpenGL and Vulkan renderers
	(same design as the DirectX 11 HiresRtt registry; the mip level and resampling helpers are shared by all three).

	With RenderToTextureBuffer and rend_context::rttScale > 1, a pass is rendered at rttScale x the
	native size, a box-filtered native copy is written to VRAM (for the CPU and for any texture lookup
	that doesn't match) and the renderer keeps the big image so that texture lookups of the same VRAM
	area in the same format sample it instead. A hash of the VRAM copy drops the entry once the game
	overwrites it.
*/
#pragma once
#include "types.h"
#include "hw/pvr/Renderer_if.h"
#include "hw/pvr/pvr_mem.h"
#include "hw/pvr/pvr_regs.h"
#include "hw/pvr/ta_ctx.h"
#include "rtt_deferred.h"

#include <xxhash.h>
#include <algorithm>
#include <memory>
#include <vector>

// Mip level the GPU box-filters a pass down to: the smallest one still at least the native size
// (the native size itself when the scale is a power of two)
inline int hiresRttMipLevel(int scale)
{
	int level = 0;
	while ((2 << level) <= scale)
		level++;
	return level;
}

// Rest of the box filter when the scale isn't a power of two: averages the RGBA8 mip level (sw x sh)
// down to the native size (dw x dh), each destination pixel weighting the source pixels it covers.
// Separable: horizontal pass then vertical pass, with the weights computed once per row/column.
inline void hiresRttResample(const u8 *src, u32 sw, u32 sh, u8 *dst, u32 dw, u32 dh)
{
	struct Tap { u32 first; u32 count; float weight[4]; };	// a destination pixel covers at most 4 source pixels (ratio < 2)
	auto taps = [](u32 srcSize, u32 dstSize) {
		std::vector<Tap> t(dstSize);
		const float f = (float)srcSize / dstSize;
		for (u32 d = 0; d < dstSize; d++)
		{
			const float a = d * f;
			const float b = a + f;
			Tap& tap = t[d];
			tap.first = (u32)a;
			tap.count = 0;
			for (u32 s = tap.first; s < srcSize && s < b && tap.count < 4; s++)
				tap.weight[tap.count++] = (std::min(b, s + 1.f) - std::max(a, (float)s)) / f;
		}
		return t;
	};
	const std::vector<Tap> tx = taps(sw, dw);
	const std::vector<Tap> ty = taps(sh, dh);
	std::vector<float> rows(dw * sh * 4);
	for (u32 y = 0; y < sh; y++)
	{
		const u8 *srow = &src[y * sw * 4];
		float *drow = &rows[y * dw * 4];
		for (u32 x = 0; x < dw; x++)
		{
			const Tap& t = tx[x];
			float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
			for (u32 k = 0; k < t.count; k++)
			{
				const u8 *p = &srow[(t.first + k) * 4];
				const float w = t.weight[k];
				c0 += p[0] * w; c1 += p[1] * w; c2 += p[2] * w; c3 += p[3] * w;
			}
			drow[x * 4] = c0; drow[x * 4 + 1] = c1; drow[x * 4 + 2] = c2; drow[x * 4 + 3] = c3;
		}
	}
	for (u32 y = 0; y < dh; y++)
	{
		const Tap& t = ty[y];
		u8 *drow = &dst[y * dw * 4];
		for (u32 x = 0; x < dw * 4; x++)
		{
			float c = 0;
			for (u32 k = 0; k < t.count; k++)
				c += rows[((t.first + k) * dw) * 4 + x] * t.weight[k];
			drow[x] = (u8)std::min(255.f, c + 0.5f);
		}
	}
}

// Data: the renderer's GPU resources for one pass, released by its destructor
template<typename Data>
class HiresRttRegistry
{
public:
	struct Entry
	{
		u32 address = 0;
		u32 packmode = 0;
		u32 stride = 0;			// in pixels
		u32 width = 0;			// native size
		u32 height = 0;
		int scale = 1;
		u64 vramHash = 0;		// what was written to VRAM
		u32 checkedFrame = ~0u;
		bool valid = false;
		rttdefer::StatePtr deferred;	// VRAM copy not written yet (rtt_deferred.h)
		std::unique_ptr<Data> data;
	};

	bool empty() const {
		return entries.empty();
	}

	void clear() {
		entries.clear();
	}

	// Registers the pass of ctx just written to VRAM at texAddress (native size width x height).
	// The returned entry has no data: the caller sets it. deferred: the VRAM copy is written later.
	Entry& store(const rend_context& ctx, u32 texAddress, u32 width, u32 height, int scale, rttdefer::StatePtr deferred = nullptr)
	{
		const u32 stride = ctx.fb_W_LINESTRIDE * 4;	// in 16-bit pixels
		auto it = std::find_if(entries.begin(), entries.end(), [texAddress](const Entry& e) { return e.address == texAddress; });
		if (it == entries.end())
		{
			// A pass overlapping an older one replaces it
			const u32 end = texAddress + stride * 2 * height;
			entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const Entry& e) {
				return e.address < end && texAddress < e.address + e.stride * 2 * e.height;
			}), entries.end());
			if (entries.size() >= MaxEntries)
				entries.erase(entries.begin());
			entries.emplace_back();
			it = entries.end() - 1;
		}
		Entry& e = *it;
		e.data.reset();
		e.address = texAddress;
		e.packmode = ctx.fb_W_CTRL.fb_packmode;
		e.stride = stride;
		e.width = width;
		e.height = height;
		e.scale = scale;
		e.deferred = std::move(deferred);
		e.vramHash = e.deferred ? 0 : hashVram(texAddress, width, height, stride);
		e.checkedFrame = FrameCount;
		e.valid = true;
		return e;
	}

	// Forgets the entries overlapping [address, address + size)
	void erase(u32 address, u32 size)
	{
		entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const Entry& e) {
			return e.address < address + size && address < e.address + e.stride * 2 * e.height;
		}), entries.end());
	}

	// Entry to sample for this texture lookup, or nullptr to use the VRAM copy
	Entry *find(TSP tsp, TCW tcw)
	{
		const u32 address = (tcw.TexAddr << 3) & VRAM_MASK;
		for (Entry& e : entries)
		{
			if (e.address != address)
				continue;
			const u32 texW = 8 << tsp.TexU;
			const u32 stride = tcw.StrideSel ? (TEXT_CONTROL & 31) * 32 : texW;
			// Only a lookup in the format the pass was written in gets the big copy: games also read
			// the same bits back in another format (VT reads its RGB565 pass as ARGB4444 for an effect),
			// which only the VRAM copy can reproduce.
			const u32 rttFormat = e.packmode == 1 ? Pixel565 : e.packmode == 2 ? Pixel4444 : Pixel1555;
			if (!tcw.ScanOrder || tcw.VQ_Comp || tcw.PixelFmt != rttFormat || stride != e.stride)
				return nullptr;
			// A small pass sampled as a big texture: not worth a huge copy
			const u32 viewW = texW * e.scale;
			const u32 viewH = (8u << tsp.TexV) * e.scale;
			if (viewW > MaxViewSize || viewH > MaxViewSize || viewW * viewH > MaxViewPixels)
				return nullptr;
			if (e.deferred)
			{
				const rttdefer::State state = e.deferred->state.load();
				if (state == rttdefer::State::Pending)
					return e.data ? &e : nullptr;
				// Now in VRAM: from here on the hash taken when it was written tells when the game overwrites it
				e.valid = state == rttdefer::State::Written;
				if (e.valid)
					e.vramHash = e.deferred->vramHash;
				e.checkedFrame = ~0u;
				e.deferred.reset();
			}
			if (e.checkedFrame != FrameCount)
			{
				e.valid = hashVram(e.address, e.width, e.height, e.stride) == e.vramHash;
				e.checkedFrame = FrameCount;
			}
			return e.valid && e.data ? &e : nullptr;
		}
		return nullptr;
	}

	// Key of the sampled texture size, for the per-size copies with the rendered area at the top left
	static u64 viewKey(TSP tsp, TCW tcw) {
		return (8u << tsp.TexU) | ((u64)(8u << tsp.TexV) << 16) | ((u64)tcw.PixelFmt << 32);
	}

private:
	static u64 hashVram(u32 address, u32 width, u32 height, u32 stride) {
		return rttdefer::hashVram(address, width, height, stride);
	}

	static constexpr size_t MaxEntries = 8;
	static constexpr u32 MaxViewSize = 8192;
	static constexpr u32 MaxViewPixels = 32 * 1024 * 1024;	// 128 MB in RGBA8
	std::vector<Entry> entries;
};
