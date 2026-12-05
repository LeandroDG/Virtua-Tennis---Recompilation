/*
	High-resolution render-to-texture for the Vulkan renderers (see rend/hires_rtt.h)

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
#include "texture.h"
#include "buffer.h"
#include "rend/hires_rtt.h"

#include <memory>
#include <unordered_map>

class HiresRttCache
{
public:
	// Records in commandBuffer, after a render pass at rend_context::rttScale x the native size:
	// copies the pass (colorImage in TransferSrcOptimal, width x height) to a new image, box-filters it
	// down with its mipmap chain and copies the native size to buffer for the VRAM write.
	void downsample(vk::CommandBuffer commandBuffer, vk::Image colorImage, vk::Buffer buffer, u32 width, u32 height, int scale);
	// Once the native copy is in VRAM: keeps the high-resolution image for texture lookups of this area
	void store(const rend_context& ctx, u32 texAddress, u32 width, u32 height, int scale, FlightManager *flightManager,
			rttdefer::StatePtr deferred = nullptr);

	// "Copy rendered textures to VRAM" without waiting for the GPU (rend/rtt_deferred.h), for both Vulkan drawers.
	// recordReadback: in commandBuffer, after the render pass of ctx (colorImage in TransferSrcOptimal):
	// records the copy of the pass at the native size to a host buffer (box-filtered when rendered bigger).
	// deferVramCopy: once commandBuffer is submitted, registers the pass, written to VRAM when the GPU is done
	// or when something needs that VRAM area, and keeps its image for texture lookups in the same format.
	struct Readback
	{
		std::unique_ptr<BufferData> buffer;
		u32 width = 0;		// size read back: a mip level, bigger than native when the scale isn't a power of two
		u32 height = 0;
	};
	Readback recordReadback(vk::CommandBuffer commandBuffer, vk::Image colorImage, const rend_context& ctx);
	void deferVramCopy(const rend_context& ctx, u32 texAddress, Readback readback, FlightManager *flightManager);
	// Texture to sample instead of the VRAM copy, or nullptr. Copies are recorded in commandBuffer.
	Texture *get(TSP tsp, TCW tcw, vk::CommandBuffer commandBuffer);

	bool empty() const {
		return registry.empty();
	}
	// Releases everything once the frames in flight are done
	void clear() {
		registry.clear();
		pending.reset();
		pool.clear();
	}
	// Renderer termination, with the device idle: destroys everything now
	// (the command pools may already be terminated)
	void term() {
		terminating = true;
		clear();
		terminating = false;
	}
	// Internal: an image no longer used by any frame in flight
	void recycle(std::unique_ptr<Texture> texture);

private:
	struct Data
	{
		std::unique_ptr<Texture> image;		// the pass and its mipmaps, in TransferSrcOptimal
		std::unordered_map<u64, std::unique_ptr<Texture>> views;	// one per sampled texture size
		FlightManager *flightManager = nullptr;

		~Data();
	};

	std::unique_ptr<Texture> newImage(TSP tsp, TCW tcw, vk::Extent2D extent, u32 levels, vk::ImageUsageFlags usage);

	HiresRttRegistry<Data> registry;
	std::unique_ptr<Texture> pending;
	std::vector<std::unique_ptr<Texture>> pool;		// images to reuse, not used by any frame in flight
	bool terminating = false;
	static constexpr size_t MaxPoolSize = 8;
};

extern HiresRttCache hiresRttCache;
