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
#include "ssao.h"
#include "vulkan_context.h"
#include "compiler.h"
#include <algorithm>
#include <array>
#include <cmath>

static const char SSAOVertexShader[] = R"(#version 450
void main()
{
	gl_Position = vec4((gl_VertexIndex & 1) != 0 ? 1.0 : -1.0, (gl_VertexIndex & 2) != 0 ? 1.0 : -1.0, 0.0, 1.0);
}
)";

// See dx11_ssao.cpp for the HLSL version
static const char SSAOFragmentShaderHeader[] = R"(#version 450
layout (set = 0, binding = 0) uniform sampler2D depthTex;
layout (set = 0, binding = 1) uniform sampler2D aoTex;

layout (push_constant) uniform pushBlock
{
	vec2 invViewport;	// 1 / render size in pixels
	vec2 projScale;		// view-space x/y per unit of depth at NDC +/-1
	float radius;		// world units
	float intensity;
	float focalPx;		// pixels per world unit at depth 1
	float bias;
	float scale;		// full-res pixels per AO pixel
} pc;

layout (location = 0) out vec4 FragColor;

#define SAMPLES 16

float viewDepth(vec2 p)
{
	ivec2 ip = ivec2(p);
	if (any(lessThan(ip, ivec2(0))) || any(greaterThanEqual(ip, textureSize(depthTex, 0))))
		return 0.0;
	float d = texelFetch(depthTex, ip, 0).r;
	if (d <= 0.0)
		return 0.0;	// background (cleared depth)
	return 100000.0 / (exp2(d * 34.0) - 1.0);
}

vec3 viewPos(vec2 p, float z)
{
	return vec3((p * pc.invViewport * 2.0 - 1.0) * pc.projScale * z, z);
}

// Full-res pixel centre sampled by AO pixel q
vec2 aoToFull(vec2 q)
{
	return floor((q + 0.5) * pc.scale) + 0.5;
}
)";

static const char SSAOFragmentShader[] = R"(
// Pass 1: raw occlusion at reduced resolution, noisy (4x4 interleaved rotation pattern)
float ssao()
{
	vec2 lc = floor(gl_FragCoord.xy);
	vec2 c = aoToFull(lc);
	float z = viewDepth(c);
	if (z == 0.0)
		return 1.0;
	vec3 P = viewPos(c, z);

	// Normal from the neighbours on the same surface (smallest depth step on each axis)
	float zr = viewDepth(c + vec2(1, 0)), zl = viewDepth(c - vec2(1, 0));
	float zd = viewDepth(c + vec2(0, 1)), zu = viewDepth(c - vec2(0, 1));
	vec3 dx = (zl == 0.0 || (zr != 0.0 && abs(zr - z) < abs(zl - z))) ? viewPos(c + vec2(1, 0), zr) - P : P - viewPos(c - vec2(1, 0), zl);
	vec3 dy = (zu == 0.0 || (zd != 0.0 && abs(zd - z) < abs(zu - z))) ? viewPos(c + vec2(0, 1), zd) - P : P - viewPos(c - vec2(0, 1), zu);
	vec3 n = normalize(cross(dx, dy));
	if (dot(n, P) > 0.0)
		n = -n;

	float rPx = pc.radius * pc.focalPx / z;
	if (rPx < 2.0)
		return 1.0;
	rPx = min(rPx, 0.15 / pc.invViewport.y);

	// Rotate the sample spiral with a 4x4 Bayer pattern: every 4x4 block holds all 16 rotations
	const float bayer[16] = float[16](0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5);
	uvec2 ic = uvec2(lc) & 3u;
	float rot = 6.2831853 * (bayer[ic.y * 4u + ic.x] + 0.5) / 16.0;
	float occlusion = 0.0;
	for (int i = 0; i < SAMPLES; i++)
	{
		float t = (float(i) + 0.5) / float(SAMPLES);
		float a = rot + float(i) * 2.3999632;
		vec2 q = floor(c + rPx * t * vec2(cos(a), sin(a))) + 0.5;
		float zq = viewDepth(q);
		if (zq == 0.0)
			continue;
		vec3 v = viewPos(q, zq) - P;
		float vv = dot(v, v);
		float falloff = clamp(1.0 - vv / (pc.radius * pc.radius), 0.0, 1.0);
		occlusion += clamp(dot(v, n) * inversesqrt(vv + 1e-6) - pc.bias, 0.0, 1.0) * falloff;
	}
	return clamp(1.0 - pc.intensity * occlusion / float(SAMPLES), 0.0, 1.0);
}

// Pass 2: full-res depth-aware blur and upsample (tent over 5x5 AO pixels)
float blur()
{
	vec2 c = floor(gl_FragCoord.xy) + 0.5;
	float z = viewDepth(c);
	if (z == 0.0)
		return 1.0;
	vec2 b = floor(c / pc.scale);
	float sum = 0.0;
	float weights = 0.0;
	for (int y = -2; y <= 2; y++)
		for (int x = -2; x <= 2; x++)
		{
			vec2 q = b + vec2(x, y);
			vec2 fq = aoToFull(q);
			float zq = viewDepth(fq);
			vec2 tent = max(2.5 - abs(fq - c) / pc.scale, 0.0);
			float w = zq == 0.0 ? 0.0 : tent.x * tent.y * clamp(1.0 - abs(zq - z) / (0.02 * z), 0.0, 1.0);
			sum += texelFetch(aoTex, ivec2(q), 0).r * w;
			weights += w;
		}
	return weights > 0.0 ? sum / weights : 1.0;
}

void main()
{
#if BLUR_PASS == 1
	float ao = blur();
#else
	float ao = ssao();
#endif
	FragColor = vec4(ao, ao, ao, 1.0);
}
)";

struct SSAOPushConstants
{
	float invViewport[2];
	float projScale[2];
	float radius;
	float intensity;
	float focalPx;
	float bias;
	float scale;
};

static constexpr u32 DescSetCount = 32;	// ring of descriptor sets, 2 per apply

static vk::Device getDevice() {
	return VulkanContext::Instance()->GetDevice();
}

static const vk::PipelineStageFlags AttachmentStages = vk::PipelineStageFlagBits::eColorAttachmentOutput
		| vk::PipelineStageFlagBits::eEarlyFragmentTests | vk::PipelineStageFlagBits::eLateFragmentTests;
static const vk::AccessFlags AttachmentWrites = vk::AccessFlagBits::eColorAttachmentWrite | vk::AccessFlagBits::eDepthStencilAttachmentWrite;
static const vk::AccessFlags AttachmentAccesses = AttachmentWrites | vk::AccessFlagBits::eColorAttachmentRead | vk::AccessFlagBits::eDepthStencilAttachmentRead;

vk::UniqueRenderPass VulkanSSAO::makeBeforeRenderPass(vk::AttachmentLoadOp colorLoadOp, vk::ImageLayout colorInitialLayout)
{
	std::array<vk::AttachmentDescription, 2> attachments = {
		vk::AttachmentDescription(vk::AttachmentDescriptionFlags(), vk::Format::eR8G8B8A8Unorm, vk::SampleCountFlagBits::e1,
				colorLoadOp, vk::AttachmentStoreOp::eStore,
				vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
				colorInitialLayout, vk::ImageLayout::eColorAttachmentOptimal),
		// The depth is kept for the occlusion pass and the second half
		vk::AttachmentDescription(vk::AttachmentDescriptionFlags(), VulkanContext::Instance()->GetDepthFormat(), vk::SampleCountFlagBits::e1,
				vk::AttachmentLoadOp::eClear, vk::AttachmentStoreOp::eStore,
				vk::AttachmentLoadOp::eClear, vk::AttachmentStoreOp::eStore,
				vk::ImageLayout::eUndefined, vk::ImageLayout::eDepthStencilReadOnlyOptimal),
	};
	vk::AttachmentReference colorReference(0, vk::ImageLayout::eColorAttachmentOptimal);
	vk::AttachmentReference depthReference(1, vk::ImageLayout::eDepthStencilAttachmentOptimal);
	vk::SubpassDescription subpass(vk::SubpassDescriptionFlags(), vk::PipelineBindPoint::eGraphics, nullptr, colorReference, nullptr, &depthReference);
	std::array<vk::SubpassDependency, 2> dependencies = {
		vk::SubpassDependency(vk::SubpassExternal, 0,
				vk::PipelineStageFlagBits::eFragmentShader | vk::PipelineStageFlagBits::eColorAttachmentOutput, AttachmentStages,
				vk::AccessFlags(), AttachmentAccesses),
		vk::SubpassDependency(0, vk::SubpassExternal,
				AttachmentStages, vk::PipelineStageFlagBits::eFragmentShader | vk::PipelineStageFlagBits::eColorAttachmentOutput,
				AttachmentWrites, vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eColorAttachmentRead | vk::AccessFlagBits::eColorAttachmentWrite),
	};
	return getDevice().createRenderPassUnique(vk::RenderPassCreateInfo(vk::RenderPassCreateFlags(), attachments, subpass, dependencies));
}

VulkanSSAO::SplitRenderPasses VulkanSSAO::makeSplitRenderPasses(vk::AttachmentLoadOp colorLoadOp, vk::ImageLayout colorInitialLayout,
		vk::ImageLayout colorFinalLayout, const std::vector<vk::SubpassDependency>& finalDependencies)
{
	SplitRenderPasses passes;
	passes.before = makeBeforeRenderPass(colorLoadOp, colorInitialLayout);

	std::array<vk::AttachmentDescription, 2> attachments = {
		vk::AttachmentDescription(vk::AttachmentDescriptionFlags(), vk::Format::eR8G8B8A8Unorm, vk::SampleCountFlagBits::e1,
				vk::AttachmentLoadOp::eLoad, vk::AttachmentStoreOp::eStore,
				vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
				vk::ImageLayout::eColorAttachmentOptimal, colorFinalLayout),
		vk::AttachmentDescription(vk::AttachmentDescriptionFlags(), VulkanContext::Instance()->GetDepthFormat(), vk::SampleCountFlagBits::e1,
				vk::AttachmentLoadOp::eLoad, vk::AttachmentStoreOp::eDontCare,
				vk::AttachmentLoadOp::eLoad, vk::AttachmentStoreOp::eDontCare,
				vk::ImageLayout::eDepthStencilReadOnlyOptimal, vk::ImageLayout::eDepthStencilAttachmentOptimal),
	};
	vk::AttachmentReference colorReference(0, vk::ImageLayout::eColorAttachmentOptimal);
	vk::AttachmentReference depthReference(1, vk::ImageLayout::eDepthStencilAttachmentOptimal);
	vk::SubpassDescription subpass(vk::SubpassDescriptionFlags(), vk::PipelineBindPoint::eGraphics, nullptr, colorReference, nullptr, &depthReference);
	std::vector<vk::SubpassDependency> dependencies {
		// Wait for the occlusion pass (depth reads, color writes)
		vk::SubpassDependency(vk::SubpassExternal, 0,
				vk::PipelineStageFlagBits::eFragmentShader | vk::PipelineStageFlagBits::eColorAttachmentOutput, AttachmentStages,
				vk::AccessFlagBits::eColorAttachmentWrite, AttachmentAccesses),
	};
	dependencies.insert(dependencies.end(), finalDependencies.begin(), finalDependencies.end());
	passes.after = getDevice().createRenderPassUnique(vk::RenderPassCreateInfo(vk::RenderPassCreateFlags(), attachments, subpass, dependencies));

	return passes;
}

void VulkanSSAO::term()
{
	aoFramebuffer.reset();
	aoImage.reset();
	descSets.clear();
	descPool.reset();
	sampler.reset();
	multiplyPipeline.reset();
	aoPipeline.reset();
	pipelineLayout.reset();
	descSetLayout.reset();
	multiplyRenderPass.reset();
	aoRenderPass.reset();
	initDone = false;
	failed = false;
}

static vk::UniquePipeline createPipeline(vk::PipelineLayout layout, vk::RenderPass renderPass, vk::ShaderModule vs, vk::ShaderModule fs, bool multiply)
{
	vk::PipelineVertexInputStateCreateInfo vertexInput;
	vk::PipelineInputAssemblyStateCreateInfo inputAssembly(vk::PipelineInputAssemblyStateCreateFlags(), vk::PrimitiveTopology::eTriangleStrip);
	vk::PipelineViewportStateCreateInfo viewportState(vk::PipelineViewportStateCreateFlags(), 1, nullptr, 1, nullptr);
	vk::PipelineRasterizationStateCreateInfo rasterization;
	rasterization.cullMode = vk::CullModeFlagBits::eNone;
	rasterization.lineWidth = 1.f;
	vk::PipelineMultisampleStateCreateInfo multisample;
	vk::PipelineDepthStencilStateCreateInfo depthStencil;
	vk::PipelineColorBlendAttachmentState blendAttachment;
	if (multiply)
	{
		// color *= ao, alpha untouched
		blendAttachment = vk::PipelineColorBlendAttachmentState(true,
				vk::BlendFactor::eZero, vk::BlendFactor::eSrcColor, vk::BlendOp::eAdd,
				vk::BlendFactor::eZero, vk::BlendFactor::eOne, vk::BlendOp::eAdd,
				vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eB);
	}
	else
	{
		blendAttachment.colorWriteMask = vk::ColorComponentFlagBits::eR;
	}
	vk::PipelineColorBlendStateCreateInfo colorBlend(vk::PipelineColorBlendStateCreateFlags(), false, vk::LogicOp::eNoOp, blendAttachment);
	std::array<vk::DynamicState, 2> dynamicStates = { vk::DynamicState::eViewport, vk::DynamicState::eScissor };
	vk::PipelineDynamicStateCreateInfo dynamicState(vk::PipelineDynamicStateCreateFlags(), dynamicStates);
	std::array<vk::PipelineShaderStageCreateInfo, 2> stages = {
		vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(), vk::ShaderStageFlagBits::eVertex, vs, "main"),
		vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(), vk::ShaderStageFlagBits::eFragment, fs, "main"),
	};
	vk::GraphicsPipelineCreateInfo createInfo(vk::PipelineCreateFlags(), stages, &vertexInput, &inputAssembly, nullptr, &viewportState,
			&rasterization, &multisample, &depthStencil, &colorBlend, &dynamicState, layout, renderPass);
	return getDevice().createGraphicsPipelineUnique(VulkanContext::Instance()->GetPipelineCache(), createInfo).value;
}

bool VulkanSSAO::init()
{
	if (initDone)
		return true;
	if (failed)
		return false;
	vk::Device device = getDevice();
	try {
		// Pass 1 target: R8 occlusion
		vk::AttachmentDescription aoAttachment(vk::AttachmentDescriptionFlags(), vk::Format::eR8Unorm, vk::SampleCountFlagBits::e1,
				vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eStore,
				vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
				vk::ImageLayout::eUndefined, vk::ImageLayout::eShaderReadOnlyOptimal);
		vk::AttachmentReference colorReference(0, vk::ImageLayout::eColorAttachmentOptimal);
		vk::SubpassDescription subpass(vk::SubpassDescriptionFlags(), vk::PipelineBindPoint::eGraphics, nullptr, colorReference);
		vk::SubpassDependency aoDependency(0, vk::SubpassExternal,
				vk::PipelineStageFlagBits::eColorAttachmentOutput, vk::PipelineStageFlagBits::eFragmentShader,
				vk::AccessFlagBits::eColorAttachmentWrite, vk::AccessFlagBits::eShaderRead);
		aoRenderPass = device.createRenderPassUnique(vk::RenderPassCreateInfo(vk::RenderPassCreateFlags(), aoAttachment, subpass, aoDependency));

		// Pass 2 target: the drawer's color image
		vk::AttachmentDescription colorAttachment(vk::AttachmentDescriptionFlags(), vk::Format::eR8G8B8A8Unorm, vk::SampleCountFlagBits::e1,
				vk::AttachmentLoadOp::eLoad, vk::AttachmentStoreOp::eStore,
				vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
				vk::ImageLayout::eColorAttachmentOptimal, vk::ImageLayout::eColorAttachmentOptimal);
		vk::SubpassDependency mulDependency(vk::SubpassExternal, 0,
				vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eFragmentShader, vk::PipelineStageFlagBits::eColorAttachmentOutput,
				vk::AccessFlagBits::eColorAttachmentWrite, vk::AccessFlagBits::eColorAttachmentRead | vk::AccessFlagBits::eColorAttachmentWrite);
		multiplyRenderPass = device.createRenderPassUnique(vk::RenderPassCreateInfo(vk::RenderPassCreateFlags(), colorAttachment, subpass, mulDependency));

		std::array<vk::DescriptorSetLayoutBinding, 2> bindings = {
			vk::DescriptorSetLayoutBinding(0, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(1, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
		};
		descSetLayout = device.createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo(vk::DescriptorSetLayoutCreateFlags(), bindings));
		vk::PushConstantRange pushConstantRange(vk::ShaderStageFlagBits::eFragment, 0, sizeof(SSAOPushConstants));
		pipelineLayout = device.createPipelineLayoutUnique(vk::PipelineLayoutCreateInfo(vk::PipelineLayoutCreateFlags(), *descSetLayout, pushConstantRange));

		vk::UniqueShaderModule vs = ShaderCompiler::Compile(vk::ShaderStageFlagBits::eVertex, SSAOVertexShader);
		std::string source = SSAOFragmentShaderHeader;
		vk::UniqueShaderModule aoFs = ShaderCompiler::Compile(vk::ShaderStageFlagBits::eFragment, source + "#define BLUR_PASS 0\n" + SSAOFragmentShader);
		vk::UniqueShaderModule blurFs = ShaderCompiler::Compile(vk::ShaderStageFlagBits::eFragment, source + "#define BLUR_PASS 1\n" + SSAOFragmentShader);
		if (!vs || !aoFs || !blurFs)
		{
			WARN_LOG(RENDERER, "SSAO shader compilation failed");
			failed = true;
			return false;
		}
		aoPipeline = createPipeline(*pipelineLayout, *aoRenderPass, *vs, *aoFs, false);
		multiplyPipeline = createPipeline(*pipelineLayout, *multiplyRenderPass, *vs, *blurFs, true);

		sampler = device.createSamplerUnique(vk::SamplerCreateInfo(vk::SamplerCreateFlags(), vk::Filter::eNearest, vk::Filter::eNearest,
				vk::SamplerMipmapMode::eNearest, vk::SamplerAddressMode::eClampToEdge, vk::SamplerAddressMode::eClampToEdge,
				vk::SamplerAddressMode::eClampToEdge, 0.f, false, 1.f, false, vk::CompareOp::eNever, 0.f, 0.f,
				vk::BorderColor::eFloatOpaqueBlack));

		vk::DescriptorPoolSize poolSize(vk::DescriptorType::eCombinedImageSampler, DescSetCount * 2);
		descPool = device.createDescriptorPoolUnique(vk::DescriptorPoolCreateInfo(vk::DescriptorPoolCreateFlags(), DescSetCount, poolSize));
		std::vector<vk::DescriptorSetLayout> layouts(DescSetCount, *descSetLayout);
		descSets = device.allocateDescriptorSets(vk::DescriptorSetAllocateInfo(*descPool, layouts));
	} catch (const vk::SystemError& e) {
		WARN_LOG(RENDERER, "SSAO initialization failed: %s", e.what());
		term();
		failed = true;
		return false;
	}
	initDone = true;
	return true;
}

bool VulkanSSAO::createAOImage(u32 width, u32 height)
{
	if (aoImage && aoImage->getExtent().width >= width && aoImage->getExtent().height >= height)
		return true;
	if (aoImage)
		VulkanContext::Instance()->WaitIdle();
	aoFramebuffer.reset();
	width = std::max(width, aoImage ? aoImage->getExtent().width : 0u);
	height = std::max(height, aoImage ? aoImage->getExtent().height : 0u);
	aoImage = std::make_unique<FramebufferAttachment>(VulkanContext::Instance()->GetPhysicalDevice(), getDevice());
	aoImage->Init(width, height, vk::Format::eR8Unorm, vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled, "SSAO");
	vk::ImageView view = aoImage->GetImageView();
	aoFramebuffer = getDevice().createFramebufferUnique(vk::FramebufferCreateInfo(vk::FramebufferCreateFlags(), *aoRenderPass, view, width, height, 1));
	return true;
}

void VulkanSSAO::apply(vk::CommandBuffer cmdBuffer, vk::ImageView colorView, vk::ImageView depthView, const vk::Extent2D& extent, FlightManager *flightManager)
{
	if (extent.width == 0 || extent.height == 0 || !init())
		return;
	// Tuned empirically on Virtua Tennis match and close-up scenes (radius in game world units).
	// The fov only skews the reconstructed normals slightly, so a fixed guess is used.
	constexpr float tanHalfFov = 0.45f;
	// The occlusion pass runs at about 1080p whatever the output resolution
	const float scale = std::max(1.f, std::floor(extent.height / 1080.f + 0.5f));
	const u32 aoW = (u32)std::ceil(extent.width / scale);
	const u32 aoH = (u32)std::ceil(extent.height / scale);
	try {
		createAOImage(aoW, aoH);
	} catch (const vk::SystemError& e) {
		WARN_LOG(RENDERER, "SSAO image creation failed: %s", e.what());
		failed = true;
		return;
	}

	SSAOPushConstants pc;
	pc.invViewport[0] = 1.f / extent.width;
	pc.invViewport[1] = 1.f / extent.height;
	pc.projScale[0] = tanHalfFov * extent.width / extent.height;
	pc.projScale[1] = tanHalfFov;
	pc.radius = 30.f;
	pc.intensity = 2.f;
	pc.focalPx = 0.5f * extent.height / tanHalfFov;
	pc.bias = 0.2f;
	pc.scale = scale;

	vk::DescriptorSet aoSet = descSets[descIndex];
	vk::DescriptorSet blurSet = descSets[descIndex + 1];
	descIndex = (descIndex + 2) % DescSetCount;
	vk::DescriptorImageInfo depthInfo(*sampler, depthView, vk::ImageLayout::eDepthStencilReadOnlyOptimal);
	vk::DescriptorImageInfo aoInfo(*sampler, aoImage->GetImageView(), vk::ImageLayout::eShaderReadOnlyOptimal);
	std::array<vk::WriteDescriptorSet, 4> writes = {
		vk::WriteDescriptorSet(aoSet, 0, 0, vk::DescriptorType::eCombinedImageSampler, depthInfo),
		vk::WriteDescriptorSet(aoSet, 1, 0, vk::DescriptorType::eCombinedImageSampler, depthInfo),	// unused
		vk::WriteDescriptorSet(blurSet, 0, 0, vk::DescriptorType::eCombinedImageSampler, depthInfo),
		vk::WriteDescriptorSet(blurSet, 1, 0, vk::DescriptorType::eCombinedImageSampler, aoInfo),
	};
	getDevice().updateDescriptorSets(writes, nullptr);

	// Pass 1: raw occlusion at reduced resolution
	cmdBuffer.beginRenderPass(vk::RenderPassBeginInfo(*aoRenderPass, *aoFramebuffer, vk::Rect2D({ 0, 0 }, { aoW, aoH })), vk::SubpassContents::eInline);
	cmdBuffer.setViewport(0, vk::Viewport(0.f, 0.f, (float)aoW, (float)aoH, 0.f, 1.f));
	cmdBuffer.setScissor(0, vk::Rect2D({ 0, 0 }, { aoW, aoH }));
	cmdBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *aoPipeline);
	cmdBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0, aoSet, nullptr);
	cmdBuffer.pushConstants(*pipelineLayout, vk::ShaderStageFlagBits::eFragment, 0, sizeof(pc), &pc);
	cmdBuffer.draw(4, 1, 0, 0);
	cmdBuffer.endRenderPass();

	// Pass 2: depth-aware blur and upsample, color *= ao
	vk::UniqueFramebuffer colorFramebuffer = getDevice().createFramebufferUnique(vk::FramebufferCreateInfo(vk::FramebufferCreateFlags(),
			*multiplyRenderPass, colorView, extent.width, extent.height, 1));
	cmdBuffer.beginRenderPass(vk::RenderPassBeginInfo(*multiplyRenderPass, *colorFramebuffer, vk::Rect2D({ 0, 0 }, extent)), vk::SubpassContents::eInline);
	cmdBuffer.setViewport(0, vk::Viewport(0.f, 0.f, (float)extent.width, (float)extent.height, 0.f, 1.f));
	cmdBuffer.setScissor(0, vk::Rect2D({ 0, 0 }, extent));
	cmdBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *multiplyPipeline);
	cmdBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0, blurSet, nullptr);
	cmdBuffer.pushConstants(*pipelineLayout, vk::ShaderStageFlagBits::eFragment, 0, sizeof(pc), &pc);
	cmdBuffer.draw(4, 1, 0, 0);
	cmdBuffer.endRenderPass();
	flightManager->addToFlight(new Deleter(std::move(colorFramebuffer)));
}
