/*
	Render-to-texture passes copied to VRAM later ("Copy rendered textures to VRAM")

	Writing a pass back to VRAM used to mean waiting for the GPU right after the pass, which keeps the
	CPU and the GPU from working in parallel (Virtua Tennis 2 replays dropped to ~45 fps). Instead the
	renderer records the read-back and registers the pass here; its 16-bit copy is written to VRAM once
	the GPU is done (polled every vblank, without waiting), or right away, waiting for the GPU, when
	something needs the VRAM contents earlier:
	- the game reads that area with the CPU or PVR-DMA,
	- a texture lookup that the renderer can't serve from the GPU image (another pixel format),
	- a savestate is written.
	VRAM written by the game in the meantime is kept: the pass only replaces the pixels that still hold
	what VRAM held when the pass was rendered.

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
#include "hw/pvr/pvr_regs.h"
#include "hw/pvr/ta_ctx.h"

#include <atomic>
#include <memory>

namespace rttdefer
{

// The renderer's side of a pending pass. Its methods run on any thread; it is only destroyed by
// collect(), on the renderer thread, so that it can hold renderer resources.
class Source
{
public:
	virtual ~Source() = default;
	// True once the GPU work is done. wait: block until it is.
	virtual bool ready(bool wait) = 0;
	// The pass at the native size, RGBA8 (width x height). Only called once ready.
	virtual void read(u8 *rgba) = 0;
};

enum class State
{
	Pending,		// not in VRAM yet
	Written,		// in VRAM
	Overwritten,	// the game wrote over (part of) it before it reached VRAM
	Dropped,		// never written: replaced by a later pass, or a savestate was loaded
};
struct Status
{
	std::atomic<State> state { State::Pending };
	u64 vramHash = 0;	// hashVram of the pass area right after it was written (set before state becomes Written)
};
using StatePtr = std::shared_ptr<Status>;

// Hash of the rows of a pass in VRAM (width x height 16-bit pixels, stride in pixels)
u64 hashVram(u32 address, u32 width, u32 height, u32 stride);

extern std::atomic<int> pendingCount;

static inline bool any() {
	return pendingCount.load(std::memory_order_relaxed) != 0;
}

// Renderer thread, while the emulator waits for the pass: registers a pass rendered at VRAM address
// (native size width x height, written like WriteTextureToVRam would). Returns its state.
StatePtr add(u32 address, u32 width, u32 height, FB_W_CTRL_type fbWCtrl, u32 linestride, const Rect& clip,
		std::unique_ptr<Source> source);
// Writes the pending passes overlapping [address, address + size) (VRAM offsets), waiting for the GPU
void resolve(u32 address, u32 size);
// Writes all the pending passes, waiting for the GPU
void resolveAll();
// Writes the pending passes whose GPU work is done, without waiting
void poll();
// Forgets the pending passes (savestate loaded, reset)
void drop();
// Renderer thread: destroys the sources of the passes no longer pending once their GPU work is done.
// all: the GPU is idle, destroy them all.
void collect(bool all);

// The game reads SH4 address addr (size bytes) outside system RAM
static inline void cpuRead(u32 addr, u32 size)
{
	if (!any() || (addr & 0x1C000000) != 0x04000000)	// area 1: VRAM
		return;
	if (addr & 0x01000000)
		resolveAll();	// 32-bit path: interleaved banks, not worth mapping
	else
		resolve(addr & VRAM_MASK, size);
}

}
