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
#include "hires_rtt_vk.h"
#include "vulkan_context.h"

HiresRttCache hiresRttCache;

static constexpr vk::Format RttFormat = vk::Format::eR8G8B8A8Unorm;

static vk::ImageSubresourceLayers colorLayer(u32 level) {
	return vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, level, 0, 1);
}

namespace {

// A pass read back to a host buffer, done when its fence is signaled. Mapped and destroyed on the renderer
// thread (the allocator isn't thread-safe); ready() and read() may run on the emulator thread.
class ReadbackSource : public rttdefer::Source
{
public:
	ReadbackSource(HiresRttCache::Readback readback, vk::UniqueFence fence, u32 width, u32 height)
		: readback(std::move(readback)), fence(std::move(fence)), width(width), height(height)
	{
		mapped = (const u8 *)this->readback.buffer->MapMemory();
	}
	~ReadbackSource() override
	{
		// collect() only destroys it once the fence is signaled or the device is idle
		readback.buffer->UnmapMemory();
	}

	bool ready(bool wait) override
	{
		vk::Device device = VulkanContext::Instance()->GetDevice();
		try {
			if (wait)
			{
				vk::Result res = device.waitForFences(*fence, true, UINT64_MAX);
				if (res != vk::Result::eSuccess)
					WARN_LOG(RENDERER, "RTT read-back: waitForFences failed %d", (int)res);
				return true;
			}
			return device.getFenceStatus(*fence) == vk::Result::eSuccess;
		} catch (const vk::SystemError& e) {
			// Device lost: nothing more will come, don't wait for it
			WARN_LOG(RENDERER, "RTT read-back: %s", e.what());
			return true;
		}
	}

	void read(u8 *rgba) override
	{
		readback.buffer->allocation.InvalidateMemory();
		if (readback.width == width && readback.height == height)
			memcpy(rgba, mapped, width * height * 4);
		else
			hiresRttResample(mapped, readback.width, readback.height, rgba, width, height);
	}

private:
	HiresRttCache::Readback readback;
	vk::UniqueFence fence;
	const u8 *mapped = nullptr;
	u32 width;
	u32 height;
};

// Gives an image back to the pool once the frames that use it are done
class Recycler : public Deletable
{
public:
	Recycler(std::unique_ptr<Texture> texture) : texture(std::move(texture)) {}
	~Recycler() override {
		hiresRttCache.recycle(std::move(texture));
	}

private:
	std::unique_ptr<Texture> texture;
};

}

HiresRttCache::Data::~Data()
{
	// Still used by the frames in flight
	if (flightManager == nullptr || hiresRttCache.terminating)
		return;
	if (image)
		flightManager->addToFlight(new Recycler(std::move(image)));
	for (auto& it : views)
		flightManager->addToFlight(new Recycler(std::move(it.second)));
}

void HiresRttCache::recycle(std::unique_ptr<Texture> texture)
{
	// Full: drop the oldest, it may be of a size no longer used (resolution change)
	if (pool.size() >= MaxPoolSize)
		pool.erase(pool.begin());
	pool.push_back(std::move(texture));
}

std::unique_ptr<Texture> HiresRttCache::newImage(TSP tsp, TCW tcw, vk::Extent2D extent, u32 levels, vk::ImageUsageFlags usage)
{
	auto tex = std::make_unique<Texture>(tsp, tcw);
	tex->extent = extent;
	tex->format = RttFormat;
	tex->mipmapLevels = levels;
	tex->needsStaging = true;	// device local
	auto it = std::find_if(pool.begin(), pool.end(), [&](const std::unique_ptr<Texture>& t) {
		return t->extent == extent && t->mipmapLevels == levels && t->usageFlags == usage;
	});
	if (it != pool.end())
	{
		std::swap(tex->image, (*it)->image);
		std::swap(tex->imageView, (*it)->imageView);
		std::swap(tex->allocation, (*it)->allocation);
		tex->usageFlags = usage;
		pool.erase(it);
	}
	else
	{
		tex->CreateImage(vk::ImageTiling::eOptimal, usage, vk::ImageLayout::eUndefined, vk::ImageAspectFlagBits::eColor);
	}
	return tex;
}

void HiresRttCache::downsample(vk::CommandBuffer commandBuffer, vk::Image colorImage, vk::Buffer buffer, u32 width, u32 height, int scale)
{
	const u32 levels = hiresRttMipLevel(scale) + 1;
	pending = newImage({}, {}, vk::Extent2D(width, height), levels,
			vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled);
	vk::Image image = pending->GetImage();

	setImageLayout(commandBuffer, image, RttFormat, levels, vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal);
	commandBuffer.copyImage(colorImage, vk::ImageLayout::eTransferSrcOptimal, image, vk::ImageLayout::eTransferDstOptimal,
			vk::ImageCopy(colorLayer(0), vk::Offset3D(), colorLayer(0), vk::Offset3D(), vk::Extent3D(width, height, 1)));

	vk::ImageMemoryBarrier barrier(vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eTransferRead,
			vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eTransferSrcOptimal, vk::QueueFamilyIgnored, vk::QueueFamilyIgnored,
			image, vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
	u32 w = width;
	u32 h = height;
	for (u32 level = 1; level < levels; level++)
	{
		barrier.subresourceRange.baseMipLevel = level - 1;
		commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eTransfer, {}, nullptr, nullptr, barrier);
		// Exact halving with linear filtering: a 2x2 box filter
		vk::ImageBlit blit(colorLayer(level - 1), { vk::Offset3D(0, 0, 0), vk::Offset3D(w, h, 1) },
				colorLayer(level), { vk::Offset3D(0, 0, 0), vk::Offset3D(w / 2, h / 2, 1) });
		commandBuffer.blitImage(image, vk::ImageLayout::eTransferSrcOptimal, image, vk::ImageLayout::eTransferDstOptimal, blit, vk::Filter::eLinear);
		w /= 2;
		h /= 2;
	}
	barrier.subresourceRange.baseMipLevel = levels - 1;
	commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eTransfer, {}, nullptr, nullptr, barrier);

	commandBuffer.copyImageToBuffer(image, vk::ImageLayout::eTransferSrcOptimal, buffer,
			vk::BufferImageCopy(0, w, h, colorLayer(levels - 1), vk::Offset3D(), vk::Extent3D(w, h, 1)));
}

void HiresRttCache::store(const rend_context& ctx, u32 texAddress, u32 width, u32 height, int scale, FlightManager *flightManager,
		rttdefer::StatePtr deferred)
{
	if (!pending)
	{
		// 1555 pass: older entries in its area are stale from now on, lookups go through VRAM
		registry.erase(texAddress, ctx.fb_W_LINESTRIDE * 8 * height);
		return;
	}
	auto& e = registry.store(ctx, texAddress, width, height, scale, std::move(deferred));
	e.data = std::make_unique<Data>();
	e.data->image = std::move(pending);
	e.data->flightManager = flightManager;
}

Texture *HiresRttCache::get(TSP tsp, TCW tcw, vk::CommandBuffer commandBuffer)
{
	auto *e = registry.find(tsp, tcw);
	if (e == nullptr)
		return nullptr;
	std::unique_ptr<Texture>& view = e->data->views[registry.viewKey(tsp, tcw)];
	if (!view)
	{
		// Texture of the sampled size with the rendered area at the top left, as in VRAM
		const Texture& src = *e->data->image;
		auto tex = newImage(tsp, tcw, vk::Extent2D((8 << tsp.TexU) * e->scale, (8 << tsp.TexV) * e->scale), 1,
				vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled);
		const vk::ImageSubresourceRange range(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1);
		// RGB565 has no alpha: the VRAM copy reads back opaque, so make the big one opaque too
		const vk::ComponentSwizzle alpha = e->packmode == 1 ? vk::ComponentSwizzle::eOne : vk::ComponentSwizzle::eIdentity;
		tex->imageView = tex->device.createImageViewUnique(vk::ImageViewCreateInfo(vk::ImageViewCreateFlags(), tex->GetImage(),
				vk::ImageViewType::e2D, RttFormat,
				vk::ComponentMapping(vk::ComponentSwizzle::eIdentity, vk::ComponentSwizzle::eIdentity, vk::ComponentSwizzle::eIdentity, alpha),
				range));
		vk::Image image = tex->GetImage();
		setImageLayout(commandBuffer, image, RttFormat, 1, vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal);
		commandBuffer.clearColorImage(image, vk::ImageLayout::eTransferDstOptimal, vk::ClearColorValue(std::array<float, 4>{ 0.f, 0.f, 0.f, 0.f }), range);
		const vk::MemoryBarrier clearDone(vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eTransferWrite);
		commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eTransfer, {}, clearDone, nullptr, nullptr);
		commandBuffer.copyImage(src.GetImage(), vk::ImageLayout::eTransferSrcOptimal, image, vk::ImageLayout::eTransferDstOptimal,
				vk::ImageCopy(colorLayer(0), vk::Offset3D(), colorLayer(0), vk::Offset3D(),
						vk::Extent3D(std::min(tex->extent.width, src.extent.width), std::min(tex->extent.height, src.extent.height), 1)));
		setImageLayout(commandBuffer, image, RttFormat, 1, vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eShaderReadOnlyOptimal);
		tex->dirty = 0;
		view = std::move(tex);
	}
	return view.get();
}

HiresRttCache::Readback HiresRttCache::recordReadback(vk::CommandBuffer commandBuffer, vk::Image colorImage, const rend_context& ctx)
{
	const int scale = std::max(1, ctx.rttScale);
	const u32 width = ctx.framebufferWidth;
	const u32 height = ctx.framebufferHeight;
	const u32 level = hiresRttMipLevel(scale);
	Readback readback;
	readback.width = width >> level;
	readback.height = height >> level;
	readback.buffer = std::make_unique<BufferData>(readback.width * readback.height * 4, vk::BufferUsageFlagBits::eTransferDst,
			vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCached | vk::MemoryPropertyFlagBits::eHostCoherent);
	pending.reset();
	const u32 packmode = ctx.fb_W_CTRL.fb_packmode;
	if (packmode == 1 || packmode == 2)
	{
		// Also keeps the image for texture lookups in the same format, so that they don't need the VRAM copy
		downsample(commandBuffer, colorImage, *readback.buffer->buffer, width, height, scale);
	}
	else
	{
		// 1555 formats: the alpha bit comes from a constant or a threshold, only the VRAM copy has it (never upscaled)
		commandBuffer.copyImageToBuffer(colorImage, vk::ImageLayout::eTransferSrcOptimal, *readback.buffer->buffer,
				vk::BufferImageCopy(0, readback.width, readback.height, colorLayer(0), vk::Offset3D(), vk::Extent3D(readback.width, readback.height, 1)));
	}
	const vk::BufferMemoryBarrier toHost(vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eHostRead,
			vk::QueueFamilyIgnored, vk::QueueFamilyIgnored, *readback.buffer->buffer, 0, vk::WholeSize);
	commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost, {}, nullptr, toHost, nullptr);
	return readback;
}

void HiresRttCache::deferVramCopy(const rend_context& ctx, u32 texAddress, Readback readback, FlightManager *flightManager)
{
	const int scale = std::max(1, ctx.rttScale);
	const u32 width = ctx.framebufferWidth / scale;
	const u32 height = ctx.framebufferHeight / scale;
	// Signaled once everything submitted so far, the pass included, is done
	rttdefer::collect(false);
	VulkanContext *context = VulkanContext::Instance();
	vk::UniqueFence fence = context->GetDevice().createFenceUnique(vk::FenceCreateInfo());
	context->SubmitCommandBuffers({}, *fence);
	rttdefer::StatePtr state = rttdefer::add(texAddress, width, height, ctx.fb_W_CTRL, ctx.fb_W_LINESTRIDE * 8, ctx.fbClip,
			std::make_unique<ReadbackSource>(std::move(readback), std::move(fence), width, height));
	store(ctx, texAddress, width, height, scale, flightManager, std::move(state));
}
