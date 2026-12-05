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

#include <algorithm>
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

void updateCount() {
	pendingCount.store((int)passes.size(), std::memory_order_relaxed);
}

// Writes the pass to VRAM, keeping the pixels the game changed since it was rendered
void write(Pass& pass)
{
	pass.source->ready(true);
	std::vector<u32> rgba(pass.width * pass.height);
	pass.source->read((u8 *)rgba.data());
	// WriteTextureToVRam may step past the covered size when the line stride is smaller than the width
	const u32 count = pass.size / 2;
	std::vector<u16> pixels(std::max<size_t>(count, (size_t)pass.width * pass.height));
	std::copy(pass.before.begin(), pass.before.end(), pixels.begin());
	WriteTextureToVRam(pass.width, pass.height, (const u8 *)rgba.data(), pixels.data(), pass.fbWCtrl, pass.linestride, pass.clip);

	u16 *dst = (u16 *)&vram[pass.address];
	bool overwritten = false;
	for (u32 i = 0; i < count; i++)
	{
		if (dst[i] != pass.before[i])
			overwritten = true;
		else if (dst[i] != pixels[i])
			dst[i] = pixels[i];
	}
	pass.state->store(overwritten ? State::Overwritten : State::Written);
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

StatePtr add(u32 address, u32 width, u32 height, FB_W_CTRL_type fbWCtrl, u32 linestride, const Rect& clip,
		std::unique_ptr<Source> source)
{
	Pass pass;
	pass.address = address & VRAM_MASK & ~1u;
	const u32 pitch = linestride != 0 ? linestride : width * 2;
	pass.size = std::min(pitch * height, VRAM_SIZE - pass.address) & ~1u;
	pass.width = width;
	pass.height = height;
	pass.fbWCtrl = fbWCtrl;
	pass.linestride = linestride;
	pass.clip = clip;
	pass.before.resize(pass.size / 2);
	memcpy(pass.before.data(), &vram[pass.address], pass.size);
	pass.source = std::move(source);
	pass.state = std::make_shared<std::atomic<State>>(State::Pending);
	StatePtr state = pass.state;

	std::lock_guard<std::recursive_mutex> lock(mutex);
	// The same area rendered again before the previous pass reached VRAM: that one would be overwritten anyway
	for (auto it = passes.begin(); it != passes.end(); )
	{
		if (it->sameArea(pass))
		{
			it->state->store(State::Dropped);
			it = passes.erase(it);
		}
		else
			++it;
	}
	// Any other overlap: the older pass goes first
	writeIf([&pass](const Pass& p) { return p.overlaps(pass.address, pass.size); });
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
		pass.state->store(State::Dropped);
	passes.clear();
	updateCount();
}

}
