/*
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
#include "vulkan.h"
#include "texture.h"
#include <memory>
#include <vector>

// Screen-space ambient occlusion (rend.SSAO) for the Vulkan renderer, same algorithm as the
// DX11 one (see dx11_ssao.cpp). The drawer's color+depth render pass is split in two around it:
// the first half stores the depth and leaves it readable, the second half loads color and depth
// and finishes like the original render pass.
class VulkanSSAO
{
public:
	struct SplitRenderPasses {
		vk::UniqueRenderPass before;
		vk::UniqueRenderPass after;
	};
	// Builds the two halves of a single-subpass RGBA8 color + depth render pass.
	// The original's color load op, initial and final layouts, and outgoing dependencies are kept.
	static SplitRenderPasses makeSplitRenderPasses(vk::AttachmentLoadOp colorLoadOp, vk::ImageLayout colorInitialLayout,
			vk::ImageLayout colorFinalLayout, const std::vector<vk::SubpassDependency>& finalDependencies);
	// The "before" render pass with another color load op, compatible with the same "after" pass
	static vk::UniqueRenderPass makeBeforeRenderPass(vk::AttachmentLoadOp colorLoadOp, vk::ImageLayout colorInitialLayout);

	void term();
	// To be called between the two halves (outside a render pass): color in eColorAttachmentOptimal,
	// depth in eDepthStencilReadOnlyOptimal. Multiplies the occlusion onto the color image.
	void apply(vk::CommandBuffer cmdBuffer, vk::ImageView colorView, vk::ImageView depthView, const vk::Extent2D& extent, FlightManager *flightManager);

private:
	bool init();
	bool createAOImage(u32 width, u32 height);

	bool initDone = false;
	bool failed = false;
	vk::UniqueRenderPass aoRenderPass;
	vk::UniqueRenderPass multiplyRenderPass;
	vk::UniqueDescriptorSetLayout descSetLayout;
	vk::UniquePipelineLayout pipelineLayout;
	vk::UniquePipeline aoPipeline;
	vk::UniquePipeline multiplyPipeline;
	vk::UniqueSampler sampler;
	vk::UniqueDescriptorPool descPool;
	std::vector<vk::DescriptorSet> descSets;
	u32 descIndex = 0;
	std::unique_ptr<FramebufferAttachment> aoImage;
	vk::UniqueFramebuffer aoFramebuffer;
};
