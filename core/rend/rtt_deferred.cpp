/*
	Render-to-texture passes copied to VRAM later (see rtt_deferred.h)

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
#include "rtt_deferred.h"
#include "TexCache.h"
#include "hw/pvr/pvr_mem.h"
#include "perf_diag.h"

#include <xxhash.h>
#include <algorithm>
#include <iterator>
#include <cstring>
#include <mutex>
#include <vector>

namespace rttdefer
{

std::atomic<int> pendingCount;

namespace {

struct Pass
{
	u32 address;
	u32 size;			// bytes of VRAM covered
	u32 pitch;			// bytes per line
	u32 width;
	u32 height;
	FB_W_CTRL_type fbWCtrl;
	u32 linestride;
	Rect clip;
	std::vector<u16> before;	// VRAM when the pass was rendered
	std::unique_ptr<Source> source;
	StatePtr state;

	bool overlaps(u32 start, u32 len) const {
		return start < address + size && address < start + len;
	}
	bool sameArea(const Pass& o) const {
		return address == o.address && size == o.size && width == o.width && height == o.height
				&& linestride == o.linestride && clip.origin.x == o.clip.origin.x && clip.origin.y == o.clip.origin.y
				&& clip.size.x == o.clip.size.x && clip.size.y == o.clip.size.y;
	}
};

std::recursive_mutex mutex;
std::vector<Pass> passes;	// oldest first
std::vector<std::unique_ptr<Source>> retired;	// no longer pending, destroyed by collect()

void updateCount() {
	pendingCount.store((int)passes.size(), std::memory_order_relaxed);
}

void retire(Pass& pass, State state)
{
	pass.state->state.store(state);
	retired.push_back(std::move(pass.source));
}

// Writes the pass to VRAM, keeping the pixels the game changed since it was rendered
void write(Pass& pass)
{
	{
		perfdiag::Scope diag(perfdiag::WaitRtt);
		pass.source->ready(true);
	}
	perfdiag::Scope diag(perfdiag::RttCopy);
	perfdiag::accum(perfdiag::RttWritten, 1);
	std::vector<u32> rgba(pass.width * pass.height);
	pass.source->read((u8 *)rgba.data());
	// WriteTextureToVRam steps through pitch x height bytes (width x height pixels when the line stride is
	// smaller than the width), which can be more than the covered size when that was cut at the end of VRAM
	const u32 count = pass.size / 2;
	std::vector<u16> pixels(std::max((size_t)pass.pitch / 2 * pass.height, (size_t)pass.width * pass.height));
	std::copy(pass.before.begin(), pass.before.end(), pixels.begin());
	WriteTextureToVRam(pass.width, pass.height, (const u8 *)rgba.data(), pixels.data(), pass.fbWCtrl, pass.linestride, pass.clip);

	// Only the first width pixels of each line belong to the pass, the rest of the line stride is other data
	const u32 linePixels = pass.pitch / 2;
	const u32 passPixels = std::min(pass.width, linePixels);
	u16 *dst = (u16 *)&vram[pass.address];
	bool overwritten = false;
	for (u32 i = 0; i < count; i++)
	{
		if (dst[i] != pass.before[i])
		{
			if (i % linePixels < passPixels)
				overwritten = true;
		}
		else if (dst[i] != pixels[i])
			dst[i] = pixels[i];
	}
	// Same rows and stride as the hi-res registry checks (rend/hires_rtt.h)
	if (!overwritten)
		pass.state->vramHash = hashVram(pass.address, pass.width, pass.height, pass.linestride / 2);
	retire(pass, overwritten ? State::Overwritten : State::Written);
}

template<typename Pred>
void writeIf(Pred pred)
{
	std::lock_guard<std::recursive_mutex> lock(mutex);
	// In order: a later pass may cover part of an earlier one
	size_t last = passes.size();
	while (last > 0 && !pred(passes[last - 1]))
		last--;
	if (last == 0)
		return;
	for (size_t i = 0; i < last; i++)
		write(passes[i]);
	passes.erase(passes.begin(), passes.begin() + last);
	updateCount();
}

}

u64 hashVram(u32 address, u32 width, u32 height, u32 stride)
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

StatePtr add(u32 address, u32 width, u32 height, FB_W_CTRL_type fbWCtrl, u32 linestride, const Rect& clip,
		std::unique_ptr<Source> source)
{
	Pass pass;
	pass.address = address & VRAM_MASK & ~1u;
	pass.pitch = linestride != 0 ? linestride : width * 2;
	pass.size = std::min(pass.pitch * height, VRAM_SIZE - pass.address) & ~1u;
	pass.width = width;
	pass.height = height;
	pass.fbWCtrl = fbWCtrl;
	pass.linestride = linestride;
	pass.clip = clip;
	pass.source = std::move(source);
	pass.state = std::make_shared<Status>();
	StatePtr state = pass.state;

	std::lock_guard<std::recursive_mutex> lock(mutex);
	// The same area rendered again before the previous pass reached VRAM: that one would be overwritten anyway
	for (auto it = passes.begin(); it != passes.end(); )
	{
		if (it->sameArea(pass))
		{
			retire(*it, State::Dropped);
			it = passes.erase(it);
		}
		else
			++it;
	}
	// Any other overlap: the older pass goes first
	writeIf([&pass](const Pass& p) { return p.overlaps(pass.address, pass.size); });
	// Only now, with the older passes in VRAM: what the game writes from here on is kept
	pass.before.resize(pass.size / 2);
	memcpy(pass.before.data(), &vram[pass.address], pass.size);
	passes.push_back(std::move(pass));
	updateCount();
	return state;
}

void resolve(u32 address, u32 size)
{
	if (!any())
		return;
	writeIf([address, size](const Pass& p) { return p.overlaps(address, size); });
}

void resolveAll()
{
	if (!any())
		return;
	writeIf([](const Pass&) { return true; });
}

void poll()
{
	if (!any())
		return;
	std::lock_guard<std::recursive_mutex> lock(mutex);
	size_t done = 0;
	while (done < passes.size() && passes[done].source->ready(false))
		done++;
	if (done == 0)
		return;
	for (size_t i = 0; i < done; i++)
		write(passes[i]);
	passes.erase(passes.begin(), passes.begin() + done);
	updateCount();
}

void drop()
{
	std::lock_guard<std::recursive_mutex> lock(mutex);
	for (Pass& pass : passes)
		retire(pass, State::Dropped);
	passes.clear();
	updateCount();
}

void collect(bool all)
{
	std::vector<std::unique_ptr<Source>> done;
	{
		std::lock_guard<std::recursive_mutex> lock(mutex);
		auto it = std::partition(retired.begin(), retired.end(), [all](const std::unique_ptr<Source>& s) {
			return !all && !s->ready(false);
		});
		std::move(it, retired.end(), std::back_inserter(done));
		retired.erase(it, retired.end());
	}
	// Destroyed here, on the renderer thread, outside the lock
}

}
