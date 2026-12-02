/*
	High-resolution render-to-texture bookkeeping shared by the OpenGL and Vulkan renderers
	(same design as the DirectX 11 HiresRtt registry).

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

#include <xxhash.h>
#include <algorithm>
#include <memory>
#include <vector>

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
		std::unique_ptr<Data> data;
	};

	bool empty() const {
		return entries.empty();
	}

	void clear() {
		entries.clear();
	}

	// Registers the pass of ctx just written to VRAM at texAddress (native size width x height).
	// The returned entry has no data: the caller sets it.
	Entry& store(const rend_context& ctx, u32 texAddress, u32 width, u32 height, int scale)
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
		e.vramHash = hashVram(texAddress, width, height, stride);
		e.checkedFrame = FrameCount;
		e.valid = true;
		return e;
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
			if (texW * e.scale > MaxViewSize || (8u << tsp.TexV) * e.scale > MaxViewSize)
				return nullptr;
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
	static u64 hashVram(u32 address, u32 width, u32 height, u32 stride)
	{
		u64 hash = 0;
		for (u32 y = 0; y < height; y++)
		{
			u32 rowAddr = (address + y * stride * 2) & VRAM_MASK;
			u32 len = std::min(width * 2, VRAM_SIZE - rowAddr);
			hash = XXH64(&vram[rowAddr], len, hash);
		}
		return hash;
	}

	static constexpr size_t MaxEntries = 8;
	static constexpr u32 MaxViewSize = 4096;
	std::vector<Entry> entries;
};
