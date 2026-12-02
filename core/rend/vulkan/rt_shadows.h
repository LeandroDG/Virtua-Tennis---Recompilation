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
#include <glm/glm.hpp>
#include <vector>

struct rend_context;

// Ray-traced shadows (rend.RayTracing), Vulkan ray queries.
// The PVR only receives screen x/y and 1/w per vertex. With the game's projection (taken from its
// draw calls, see aot_rt_capture.cpp) the frame's opaque triangles are rebuilt in view space and
// put in an acceleration structure; then, for every pixel, the view-space position is rebuilt from
// the depth buffer and a ray is cast towards the game's light.
// Runs between the two halves of the split render pass (see VulkanSSAO).
class VulkanRTShadows
{
public:
	// The option is on and the device and the game support it
	static bool active();

	void term();
	// Outside a render pass: color in eColorAttachmentOptimal, depth in eDepthStencilReadOnlyOptimal.
	// viewportMatrix maps PVR screen coordinates to the render target's pixels.
	void apply(vk::CommandBuffer cmdBuffer, vk::ImageView colorView, vk::ImageView depthView, const vk::Extent2D& extent,
			const rend_context& ctx, const glm::mat4& viewportMatrix, FlightManager *flightManager);

private:
	bool init();
	void createShadowImage(u32 width, u32 height);

	bool initDone = false;
	bool failed = false;
	vk::UniqueRenderPass renderPass;		// color *= shadow
	vk::UniqueRenderPass shadowRenderPass;	// R8 shadow factor
	vk::UniqueDescriptorSetLayout descSetLayout;
	vk::UniquePipelineLayout pipelineLayout;
	vk::UniquePipeline pipeline;			// upsample + multiply
	vk::UniquePipeline shadowPipeline;		// ray queries
	std::unique_ptr<FramebufferAttachment> shadowImage;
	vk::UniqueFramebuffer shadowFramebuffer;
	vk::UniqueSampler sampler;
	vk::UniqueDescriptorPool descPool;
	std::vector<vk::DescriptorSet> descSets;
	u32 descIndex = 0;
	std::vector<float> positions;
	std::vector<u32> indices;
};
