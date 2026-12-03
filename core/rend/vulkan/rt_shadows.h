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
struct PolyParam;

// Ray-traced shadows (rend.RayTracing), Vulkan ray queries.
// The PVR only receives screen x/y and 1/w per vertex. With the game's projection (taken from its
// draw calls, see aot_rt_capture.cpp) the frame's opaque triangles are rebuilt in view space and
// put in an acceleration structure; then, for every pixel, the view-space position is rebuilt from
// the depth buffer and a ray is cast towards the game's light.
// The same acceleration structure also gives ambient occlusion and one bounce of light: pass 1
// (about 1080p) writes a multiplier (shadow, AO) and an additive colour (bounce), pass 2 upsamples
// them onto the frame.
// Runs between the two halves of the split render pass (see VulkanSSAO).
class VulkanRTShadows
{
public:
	// The option is on and the device and the game support it
	static bool active();

	// The translucent list's triangles. With per-triangle sorting (the default) a PolyParam's
	// first/count are its vertex range and its triangles are listed in ctx.sortedTriangles
	// (strip = false: first/count index triangles in ctx.idx); otherwise first/count are an index
	// strip (strip = true).
	struct TranslucentRange
	{
		u32 poly;
		u32 first;
		u32 count;
		bool strip;
	};
	// pass: index in ctx.render_passes, -1 for all
	static void translucentRanges(const rend_context& ctx, int pass, std::vector<TranslucentRange>& ranges);
	// Translucent polygons lying flat on a horizontal surface below the camera (court lines,
	// logos, marks), indexed like ctx.global_param_tr. The drawer draws them before the ray
	// tracing pass so that shadows darken them too.
	static std::vector<bool> groundDecals(const rend_context& ctx, const std::vector<TranslucentRange>& ranges);

	void term();
	// Outside a render pass: color in eColorAttachmentOptimal, depth in eDepthStencilReadOnlyOptimal.
	// viewportMatrix maps PVR screen coordinates to the render target's pixels.
	// colorImage (sampled usage) is read for the bounce light; without it the bounce is off.
	// mainBuffer: the drawer's buffer holding this frame's ctx.verts (offset 0) and ctx.idx (indexOffset),
	// read by the compute shaders that build the triangles
	void apply(vk::CommandBuffer cmdBuffer, vk::Image colorImage, vk::ImageView colorView, vk::ImageView depthView,
			const vk::Extent2D& extent, const rend_context& ctx, const glm::mat4& viewportMatrix, const glm::mat4& ndcMatrix,
			FlightManager *flightManager, vk::Buffer mainBuffer, vk::DeviceSize indexOffset);

private:
	// Our material maps (texmaps.h) under each pixel, for the relight: the opaque and punch-through
	// polygons whose texture has a mat or nrm map drawn again over the depth buffer into matImage
	// (roughness, specular, sheen absorbed, coverage) and nrmImage (view-space normal, coverage).
	// See rt_materials.cpp.
	bool initMaterialPass();
	void materialPass(vk::CommandBuffer cmdBuffer, vk::ImageView depthView, const vk::Extent2D& extent, const rend_context& ctx,
			const glm::mat4& ndcMatrix, const float proj[4], vk::Buffer mainBuffer, vk::DeviceSize indexOffset);
	void termMaterialPass();
	bool matFailed = false;
	vk::UniqueRenderPass matRenderPass;
	vk::UniqueDescriptorSetLayout matDescSetLayout;
	vk::UniquePipelineLayout matPipelineLayout;
	vk::UniquePipeline matPipeline, matPipelineAlpha;
	std::unique_ptr<FramebufferAttachment> matImage, nrmImage;
	vk::UniqueFramebuffer matFramebuffer;
	vk::ImageView matFramebufferDepth;
	vk::UniqueSampler matSampler;
	vk::UniqueDescriptorPool matDescPool;
	std::vector<std::vector<vk::DescriptorSet>> matDescSets;	// per frame in flight
	u32 matFrame = 0;

	bool init();
	bool initPrep();
	void createShadowImages(u32 width, u32 height);

	bool initDone = false;
	bool failed = false;
	vk::UniqueRenderPass renderPass;		// color = color * mul + add
	vk::UniqueRenderPass shadowRenderPass;	// mul and add at reduced resolution
	vk::UniqueDescriptorSetLayout descSetLayout;
	vk::UniquePipelineLayout pipelineLayout;
	vk::UniquePipeline pipeline;			// upsample, multiply
	vk::UniquePipeline addPipeline;			// upsample, add
	vk::UniquePipeline shadowPipeline;		// ray queries
	std::unique_ptr<FramebufferAttachment> mulImage;
	std::unique_ptr<FramebufferAttachment> addImage;
	vk::UniqueFramebuffer shadowFramebuffer;
	// Temporal accumulation (low resolution): history of the mul and add layers and an aux target
	// (history length, view depth), ping-pong: the pass reads [histIndex ^ 1] and writes [histIndex]
	vk::UniqueRenderPass temporalRenderPass;
	vk::UniquePipeline temporalPipeline;
	std::unique_ptr<FramebufferAttachment> histMul[2], histAdd[2], histAux[2];
	vk::UniqueFramebuffer temporalFramebuffer[2];
	u32 histIndex = 0;
	bool histValid = false;		// the previous history holds a frame
	bool histFresh = false;		// just created: undefined layout
	u32 frameIndex = 0;
	vk::UniqueSampler sampler;
	vk::UniqueSampler netSampler;	// repeat, linear
	vk::UniqueDescriptorPool descPool;
	std::vector<vk::DescriptorSet> descSets;
	u32 descIndex = 0;
	// Compute shaders building the opaque triangles, their smooth normals and the court's layers on
	// the GPU (see RTPrepShader)
	bool prepFailed = false;
	vk::UniqueDescriptorSetLayout prepDescSetLayout;
	vk::UniquePipelineLayout prepPipelineLayout;
	std::vector<vk::UniquePipeline> prepPipelines;
	vk::UniqueDescriptorPool prepDescPool;
	std::vector<vk::DescriptorSet> prepDescSets;
	struct CasterRange
	{
		u32 first;		// in ctx.idx
		u32 count;
		u32 idxPrefix;	// sum of the previous ranges' counts
		u32 triPrefix;	// first triangle slot: sum of the previous ranges' count - 2
		u32 flags;		// 1: untextured (may be a tutorial prop)
		u32 pad[3];
	};
	std::vector<CasterRange> casterRanges;
	std::vector<u32> netIndices;
	std::vector<float> netUVs;
	std::vector<TranslucentRange> trRanges;
	// alpha-tested casters' textures (slots 1..7; slot 0 is the net's)
	static constexpr u32 CasterTexSlots = 8;
	std::vector<Texture *> casterTextures;
	// Camera motion for temporal reuse: the previous frame's world-to-view matrix (world frame, see
	// RtCamera::world) and viewToPrevView = previous world-to-view * inverse(current), identity and
	// invalid across a camera cut or a frame without the world
	glm::mat4 prevWorldToView { 1.f };
	bool prevWorldValid = false;
	glm::mat4 viewToPrevView { 1.f };
	bool viewToPrevValid = false;
	// GPU timing of the RT pass (VNBA_RT_TIMING)
	vk::UniqueQueryPool timingPool;
	u32 timingFrame = 0;
	u32 timingCount = 0;
	double timingSum = 0;
};
