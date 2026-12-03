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
// The relight's material pass: our mat and nrm maps (rend/texmaps.h) under each pixel. The
// polygons whose texture has one are drawn again, with the game's own positions and depth
// (depth test against the frame's depth buffer, equal passes), into two full-resolution targets:
//   matImage: the mat map (roughness, specular, sheen absorbed, coverage)
//   nrmImage: the nrm map's normal in view space (x right, y down, w forward) * 0.5 + 0.5, coverage
// The tangent frame comes from the screen derivatives of the view-space position and the texture
// coordinates (no tangents in the game's vertices).
#include "rt_shadows.h"
#include "compiler.h"
#include "vulkan_context.h"
#include "hw/pvr/ta_ctx.h"
#include "hw/pvr/pvr_regs.h"
#include "log/Log.h"

static const char MatVertexShader[] = R"(#version 450
layout (push_constant) uniform pushBlock { mat4 ndcMat; vec4 proj; vec4 alphaRef; } pc;
layout (location = 0) in vec4 in_pos;
layout (location = 1) in vec2 in_uv;
// (perspective by hand like the game's shader: attributes x z, divided per fragment)
layout (location = 0) out highp vec3 vtx_uvz;
layout (location = 1) out highp vec3 vtx_pz;
void main()
{
	vec4 vpos = pc.ndcMat * in_pos;
	float z = vpos.z;
	vtx_uvz = vec3(in_uv * z, z);
	// view space from the PVR screen position and its 1/w
	float w = 1.0 / in_pos.z;
	vtx_pz = vec3((in_pos.xy - pc.proj.zw) * w / pc.proj.xy, w) * z;
	vpos.w = 1.0;
	vpos.z = 0.0;
	gl_Position = vpos;
}
)";

static const char MatFragmentShader[] = R"(#version 450
layout (push_constant) uniform pushBlock { mat4 ndcMat; vec4 proj; vec4 alphaRef; } pc;
layout (set = 0, binding = 0) uniform sampler2D matMap;
layout (set = 0, binding = 1) uniform sampler2D nrmMap;
layout (set = 0, binding = 2) uniform sampler2D gameTex;
layout (location = 0) in highp vec3 vtx_uvz;
layout (location = 1) in highp vec3 vtx_pz;
layout (location = 0) out vec4 outMat;
layout (location = 1) out vec4 outNrm;
void main()
{
	float z = vtx_uvz.z;
	vec2 uv = vtx_uvz.xy / z;
	vec3 P = vtx_pz / z;
#if ALPHA_TEST == 1
	if (texture(gameTex, uv).a < pc.alphaRef.x)
		discard;
#endif
	// (the game's depth, the same value for the same polygon)
	float w = 100000.0 * z;
	gl_FragDepth = log2(1.0 + max(w, -0.999999)) / 34.0;
	outMat = texture(matMap, uv);
	vec4 nm = texture(nrmMap, uv);
	// cotangent frame from the derivatives
	vec3 dp1 = dFdx(P), dp2 = dFdy(P);
	vec2 duv1 = dFdx(uv), duv2 = dFdy(uv);
	vec3 N = cross(dp1, dp2);
	N = dot(N, N) > 1e-20 ? normalize(N) : vec3(0.0, 0.0, -1.0);
	if (dot(N, P) > 0.0)
		N = -N;
	vec3 dp2perp = cross(dp2, N), dp1perp = cross(N, dp1);
	vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
	vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
	float inv = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-30));
	vec3 tn = nm.rgb * 2.0 - 1.0;
	vec3 nv = normalize(mat3(T * inv, B * inv, N) * tn);
	outNrm = vec4(nv * 0.5 + 0.5, nm.a);
}
)";

namespace
{
struct MatPushConstants
{
	float ndcMat[16];
	float proj[4];
	float alphaRef[4];
};
constexpr u32 MatSetsPerFrame = 512;
constexpr u32 MatFrames = 4;	// (frames in flight: a set is rewritten 4 frames later)
}

bool VulkanRTShadows::initMaterialPass()
{
	if (matPipeline)
		return true;
	if (matFailed)
		return false;
	vk::Device device = VulkanContext::Instance()->GetDevice();
	try {
		// targets cleared to 0 (no material), the depth buffer read only
		vk::AttachmentDescription colorAttachment(vk::AttachmentDescriptionFlags(), vk::Format::eR8G8B8A8Unorm, vk::SampleCountFlagBits::e1,
				vk::AttachmentLoadOp::eClear, vk::AttachmentStoreOp::eStore, vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
				vk::ImageLayout::eUndefined, vk::ImageLayout::eShaderReadOnlyOptimal);
		vk::AttachmentDescription depthAttachment(vk::AttachmentDescriptionFlags(), VulkanContext::Instance()->GetDepthFormat(), vk::SampleCountFlagBits::e1,
				vk::AttachmentLoadOp::eLoad, vk::AttachmentStoreOp::eStore, vk::AttachmentLoadOp::eLoad, vk::AttachmentStoreOp::eStore,
				vk::ImageLayout::eDepthStencilReadOnlyOptimal, vk::ImageLayout::eDepthStencilReadOnlyOptimal);
		std::array<vk::AttachmentDescription, 3> attachments = { colorAttachment, colorAttachment, depthAttachment };
		std::array<vk::AttachmentReference, 2> colorRefs = {
			vk::AttachmentReference(0, vk::ImageLayout::eColorAttachmentOptimal),
			vk::AttachmentReference(1, vk::ImageLayout::eColorAttachmentOptimal),
		};
		vk::AttachmentReference depthRef(2, vk::ImageLayout::eDepthStencilReadOnlyOptimal);
		vk::SubpassDescription subpass(vk::SubpassDescriptionFlags(), vk::PipelineBindPoint::eGraphics, nullptr, colorRefs, nullptr, &depthRef);
		std::array<vk::SubpassDependency, 2> dependencies = {
			vk::SubpassDependency(vk::SubpassExternal, 0,
					vk::PipelineStageFlagBits::eFragmentShader | vk::PipelineStageFlagBits::eLateFragmentTests | vk::PipelineStageFlagBits::eColorAttachmentOutput,
					vk::PipelineStageFlagBits::eEarlyFragmentTests | vk::PipelineStageFlagBits::eColorAttachmentOutput,
					vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eDepthStencilAttachmentWrite,
					vk::AccessFlagBits::eDepthStencilAttachmentRead | vk::AccessFlagBits::eColorAttachmentWrite),
			vk::SubpassDependency(0, vk::SubpassExternal,
					vk::PipelineStageFlagBits::eColorAttachmentOutput, vk::PipelineStageFlagBits::eFragmentShader,
					vk::AccessFlagBits::eColorAttachmentWrite, vk::AccessFlagBits::eShaderRead),
		};
		matRenderPass = device.createRenderPassUnique(vk::RenderPassCreateInfo(vk::RenderPassCreateFlags(), attachments, subpass, dependencies));

		std::array<vk::DescriptorSetLayoutBinding, 3> bindings = {
			vk::DescriptorSetLayoutBinding(0, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(1, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(2, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
		};
		matDescSetLayout = device.createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo(vk::DescriptorSetLayoutCreateFlags(), bindings));
		vk::PushConstantRange pushRange(vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment, 0, sizeof(MatPushConstants));
		matPipelineLayout = device.createPipelineLayoutUnique(vk::PipelineLayoutCreateInfo(vk::PipelineLayoutCreateFlags(), *matDescSetLayout, pushRange));

		vk::UniqueShaderModule vs = ShaderCompiler::Compile(vk::ShaderStageFlagBits::eVertex, MatVertexShader);
		const std::string fsSource = MatFragmentShader;
		const size_t afterVersion = fsSource.find('\n') + 1;
		vk::UniqueShaderModule fs = ShaderCompiler::Compile(vk::ShaderStageFlagBits::eFragment,
				fsSource.substr(0, afterVersion) + "#define ALPHA_TEST 0\n" + fsSource.substr(afterVersion));
		vk::UniqueShaderModule fsAlpha = ShaderCompiler::Compile(vk::ShaderStageFlagBits::eFragment,
				fsSource.substr(0, afterVersion) + "#define ALPHA_TEST 1\n" + fsSource.substr(afterVersion));
		if (!vs || !fs || !fsAlpha)
		{
			WARN_LOG(RENDERER, "RT material pass: shader compilation failed");
			matFailed = true;
			return false;
		}
		// the game's vertices: position, texture coordinates
		vk::VertexInputBindingDescription binding(0, sizeof(Vertex));
		std::array<vk::VertexInputAttributeDescription, 2> attributes = {
			vk::VertexInputAttributeDescription(0, 0, vk::Format::eR32G32B32Sfloat, offsetof(Vertex, x)),
			vk::VertexInputAttributeDescription(1, 0, vk::Format::eR32G32Sfloat, offsetof(Vertex, u)),
		};
		vk::PipelineVertexInputStateCreateInfo vertexInput(vk::PipelineVertexInputStateCreateFlags(), binding, attributes);
		vk::PipelineInputAssemblyStateCreateInfo inputAssembly(vk::PipelineInputAssemblyStateCreateFlags(), vk::PrimitiveTopology::eTriangleStrip, true);
		vk::PipelineViewportStateCreateInfo viewportState(vk::PipelineViewportStateCreateFlags(), 1, nullptr, 1, nullptr);
		vk::PipelineRasterizationStateCreateInfo rasterization;
		rasterization.cullMode = vk::CullModeFlagBits::eNone;
		rasterization.lineWidth = 1.f;
		vk::PipelineMultisampleStateCreateInfo multisample;
		// (closer is greater; the same polygon writes the same depth)
		vk::PipelineDepthStencilStateCreateInfo depthStencil(vk::PipelineDepthStencilStateCreateFlags(), true, false, vk::CompareOp::eGreaterOrEqual);
		vk::PipelineColorBlendAttachmentState noBlend;
		noBlend.colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eB
				| vk::ColorComponentFlagBits::eA;
		std::array<vk::PipelineColorBlendAttachmentState, 2> blends = { noBlend, noBlend };
		vk::PipelineColorBlendStateCreateInfo colorBlend(vk::PipelineColorBlendStateCreateFlags(), false, vk::LogicOp::eNoOp, blends);
		std::array<vk::DynamicState, 2> dynamicStates = { vk::DynamicState::eViewport, vk::DynamicState::eScissor };
		vk::PipelineDynamicStateCreateInfo dynamicState(vk::PipelineDynamicStateCreateFlags(), dynamicStates);
		std::array<vk::PipelineShaderStageCreateInfo, 2> stages = {
			vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(), vk::ShaderStageFlagBits::eVertex, *vs, "main"),
			vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(), vk::ShaderStageFlagBits::eFragment, *fs, "main"),
		};
		vk::GraphicsPipelineCreateInfo createInfo(vk::PipelineCreateFlags(), stages, &vertexInput, &inputAssembly, nullptr, &viewportState,
				&rasterization, &multisample, &depthStencil, &colorBlend, &dynamicState, *matPipelineLayout, *matRenderPass);
		matPipeline = device.createGraphicsPipelineUnique(VulkanContext::Instance()->GetPipelineCache(), createInfo).value;
		stages[1].module = *fsAlpha;
		matPipelineAlpha = device.createGraphicsPipelineUnique(VulkanContext::Instance()->GetPipelineCache(), createInfo).value;

		matSampler = device.createSamplerUnique(vk::SamplerCreateInfo(vk::SamplerCreateFlags(), vk::Filter::eLinear, vk::Filter::eLinear,
				vk::SamplerMipmapMode::eLinear, vk::SamplerAddressMode::eRepeat, vk::SamplerAddressMode::eRepeat,
				vk::SamplerAddressMode::eRepeat, 0.f, false, 1.f, false, vk::CompareOp::eNever, 0.f, vk::LodClampNone));
		vk::DescriptorPoolSize poolSize(vk::DescriptorType::eCombinedImageSampler, MatSetsPerFrame * MatFrames * 3);
		matDescPool = device.createDescriptorPoolUnique(vk::DescriptorPoolCreateInfo(vk::DescriptorPoolCreateFlags(), MatSetsPerFrame * MatFrames, poolSize));
		matDescSets.resize(MatFrames);
		for (auto& sets : matDescSets)
		{
			std::vector<vk::DescriptorSetLayout> layouts(MatSetsPerFrame, *matDescSetLayout);
			sets = device.allocateDescriptorSets(vk::DescriptorSetAllocateInfo(*matDescPool, layouts));
		}
	} catch (const vk::SystemError& e) {
		WARN_LOG(RENDERER, "RT material pass: %s", e.what());
		matFailed = true;
		return false;
	}
	return true;
}

void VulkanRTShadows::termMaterialPass()
{
	matFramebuffer.reset();
	matImage.reset();
	nrmImage.reset();
	matDescSets.clear();
	matDescPool.reset();
	matPipeline.reset();
	matPipelineAlpha.reset();
	matPipelineLayout.reset();
	matDescSetLayout.reset();
	matRenderPass.reset();
	matSampler.reset();
}

void VulkanRTShadows::materialPass(vk::CommandBuffer cmdBuffer, vk::ImageView depthView, const vk::Extent2D& extent, const rend_context& ctx,
		const glm::mat4& ndcMatrix, const float proj[4], vk::Buffer mainBuffer, vk::DeviceSize indexOffset)
{
	vk::Device device = VulkanContext::Instance()->GetDevice();
	// targets at the frame's size (recreated when it grows), the framebuffer with this frame's depth
	if (!matImage || matImage->getExtent().width != extent.width || matImage->getExtent().height != extent.height)
	{
		if (matImage)
			VulkanContext::Instance()->WaitIdle();
		matFramebuffer.reset();
		const vk::ImageUsageFlags usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled;
		matImage = std::make_unique<FramebufferAttachment>(VulkanContext::Instance()->GetPhysicalDevice(), device);
		matImage->Init(extent.width, extent.height, vk::Format::eR8G8B8A8Unorm, usage, "RT MATERIAL");
		nrmImage = std::make_unique<FramebufferAttachment>(VulkanContext::Instance()->GetPhysicalDevice(), device);
		nrmImage->Init(extent.width, extent.height, vk::Format::eR8G8B8A8Unorm, usage, "RT NORMAL");
	}
	if (!matFramebuffer || matFramebufferDepth != depthView)
	{
		if (matFramebuffer)
			VulkanContext::Instance()->WaitIdle();
		std::array<vk::ImageView, 3> views = { matImage->GetImageView(), nrmImage->GetImageView(), depthView };
		matFramebuffer = device.createFramebufferUnique(vk::FramebufferCreateInfo(vk::FramebufferCreateFlags(), *matRenderPass, views,
				extent.width, extent.height, 1));
		matFramebufferDepth = depthView;
	}
	std::array<vk::ClearValue, 3> clear = { vk::ClearColorValue(std::array<float, 4>{ 0.f, 0.f, 0.f, 0.f }),
			vk::ClearColorValue(std::array<float, 4>{ 0.f, 0.f, 0.f, 0.f }), vk::ClearDepthStencilValue() };
	cmdBuffer.beginRenderPass(vk::RenderPassBeginInfo(*matRenderPass, *matFramebuffer, vk::Rect2D({ 0, 0 }, extent), clear),
			vk::SubpassContents::eInline);
	cmdBuffer.setViewport(0, vk::Viewport(0.f, 0.f, (float)extent.width, (float)extent.height, 1.f, 0.f));
	cmdBuffer.setScissor(0, vk::Rect2D({ 0, 0 }, extent));

	MatPushConstants pc;
	memcpy(pc.ndcMat, &ndcMatrix[0][0], sizeof(pc.ndcMat));
	memcpy(pc.proj, proj, sizeof(pc.proj));
	pc.alphaRef[0] = (PT_ALPHA_REF & 0xFF) / 255.f;
	pc.alphaRef[1] = pc.alphaRef[2] = pc.alphaRef[3] = 0.f;

	std::vector<vk::DescriptorSet>& sets = matDescSets[matFrame];
	matFrame = (matFrame + 1) % MatFrames;
	u32 used = 0;
	bool bound = false;
	int lastPipeline = -1;
	auto drawList = [&](const std::vector<PolyParam>& polys, bool alpha) {
		for (const PolyParam& pp : polys)
		{
			if (pp.count < 3 || !pp.pcw.Texture || pp.texture == nullptr)
				continue;
			const TexMapTextures *maps = ((const Texture *)pp.texture)->maps;
			// (over the HD textures only, see texmaps.h)
			if (maps == nullptr || !maps->forRT() || !pp.texture->is_custom_replaced || used >= MatSetsPerFrame)
				continue;
			if (!bound)
			{
				cmdBuffer.bindVertexBuffers(0, mainBuffer, { 0 });
				cmdBuffer.bindIndexBuffer(mainBuffer, indexOffset, vk::IndexType::eUint32);
				bound = true;
			}
			if (lastPipeline != (int)alpha)
			{
				cmdBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, alpha ? *matPipelineAlpha : *matPipeline);
				cmdBuffer.pushConstants(*matPipelineLayout, vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
						0, sizeof(pc), &pc);
				lastPipeline = (int)alpha;
			}
			vk::DescriptorSet set = sets[used++];
			vk::DescriptorImageInfo matInfo(*matSampler, maps->mat->GetImageView(), vk::ImageLayout::eShaderReadOnlyOptimal);
			vk::DescriptorImageInfo nrmInfo(*matSampler, maps->nrm->GetImageView(), vk::ImageLayout::eShaderReadOnlyOptimal);
			vk::DescriptorImageInfo texInfo(*matSampler, ((const Texture *)pp.texture)->GetReadOnlyImageView(), vk::ImageLayout::eShaderReadOnlyOptimal);
			std::array<vk::WriteDescriptorSet, 3> writes = {
				vk::WriteDescriptorSet(set, 0, 0, vk::DescriptorType::eCombinedImageSampler, matInfo),
				vk::WriteDescriptorSet(set, 1, 0, vk::DescriptorType::eCombinedImageSampler, nrmInfo),
				vk::WriteDescriptorSet(set, 2, 0, vk::DescriptorType::eCombinedImageSampler, texInfo),
			};
			device.updateDescriptorSets(writes, nullptr);
			cmdBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *matPipelineLayout, 0, set, nullptr);
			cmdBuffer.drawIndexed(pp.count, 1, pp.first, 0, 0);
		}
	};
	drawList(ctx.global_param_op, false);
	drawList(ctx.global_param_pt, true);
	cmdBuffer.endRenderPass();
}
