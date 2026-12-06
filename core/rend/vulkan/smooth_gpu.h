// Smooth Characters on the GPU: the curved triangles recorded by ta_model_smooth.cpp
// (rend_context::smoothGpu) evaluated by a compute shader straight into the main buffer, after the
// game's vertices. The CPU only builds the records, the seams and the index.
#pragma once
#include "vulkan.h"
#include "hw/pvr/ta_ctx.h"
#include <vector>

class VulkanSmoothGpu
{
public:
	// Where the drawer packed the inputs in the main buffer
	struct Inputs
	{
		vk::DeviceSize tris, data, matrices, copies;
		vk::DeviceSize vertBytes;	// the game's vertices and the GPU's (binding 0)
		u32 outBase;				// first GPU vertex (verts.size())
	};
	// Creates the pipeline the first time: false if it can't be (the drawer then keeps the frame's
	// curved triangles out and the CPU path takes over)
	bool init();
	// Records the compute passes into cmdBuffer (submitted before the frame's drawing), after init()
	bool record(vk::CommandBuffer cmdBuffer, vk::Buffer mainBuffer, const rend_context::SmoothGpuFrame& frame, const Inputs& in);
	void term();

private:

	vk::UniqueDescriptorSetLayout descSetLayout;
	vk::UniquePipelineLayout pipelineLayout;
	vk::UniquePipeline pipeline;
	vk::UniqueDescriptorPool descPool;
	std::vector<vk::DescriptorSet> descSets;
	u32 descIndex = 0;
	bool failed = false;
};
