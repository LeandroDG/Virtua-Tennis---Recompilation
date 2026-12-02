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
#include "rt_shadows.h"
#include "vulkan_context.h"
#include "buffer.h"
#include "compiler.h"
#include "hw/pvr/ta_ctx.h"
#include "hw/sh4/aot/aot_rt_capture.h"
#include "hw/sh4/aot/aot_game.h"
#include <string>
#include "cfg/option.h"
#include <array>
#include <cmath>
#include <memory>

static const char RTVertexShader[] = R"(#version 450
void main()
{
	gl_Position = vec4((gl_VertexIndex & 1) != 0 ? 1.0 : -1.0, (gl_VertexIndex & 2) != 0 ? 1.0 : -1.0, 0.0, 1.0);
}
)";

// View space: x right, y down, z = w forward (same as the PVR screen with depth)
static const char RTShadowShader[] = R"(#version 460
#extension GL_EXT_ray_query : require

layout (set = 0, binding = 0) uniform sampler2D depthTex;
layout (set = 0, binding = 1) uniform accelerationStructureEXT tlas;
layout (set = 0, binding = 2) uniform sampler2D shadowTex;

layout (push_constant) uniform pushBlock
{
	vec4 pixToPvrX;		// pvr.x = dot(xyz, (pixel.x, pixel.y, 1))
	vec4 pixToPvrY;
	vec4 proj;			// fx, fy, cx, cy
	vec4 light;			// direction towards the light, w = shadow intensity
	vec4 up;			// world up direction, w = 1 if known
	vec4 misc;			// x: full-res pixels per shadow pixel, w: shadow ray length
	vec4 proj2;			// x/y: receiver smoothstep on dot(normal, up)
} pc;

layout (location = 0) out vec4 FragColor;

float wAt(vec2 p)
{
	ivec2 ip = ivec2(p);
	if (any(lessThan(ip, ivec2(0))) || any(greaterThanEqual(ip, textureSize(depthTex, 0))))
		return 0.0;
	float d = texelFetch(depthTex, ip, 0).r;
	if (d <= 0.0)
		return 0.0;
	return 100000.0 / (exp2(d * 34.0) - 1.0);
}

vec3 viewAt(vec2 pix, float w)
{
	vec3 h = vec3(pix, 1.0);
	vec2 pvr = vec2(dot(pc.pixToPvrX.xyz, h), dot(pc.pixToPvrY.xyz, h));
	return vec3((pvr - pc.proj.zw) * w / pc.proj.xy, w);
}

// Full-res pixel centre sampled by shadow pixel q
vec2 lowToFull(vec2 q)
{
	return floor((q + 0.5) * pc.misc.x) + 0.5;
}

#if BLUR_PASS == 0
// Pass 1: shadow factor at reduced resolution (about 1080p)
void main()
{
	vec2 lc = floor(gl_FragCoord.xy);
	vec2 c = lowToFull(lc);
	float w = wAt(c);
	FragColor = vec4(1.0);
	if (w == 0.0 || w > 3000.0)
		return;
	vec3 P = viewAt(c, w);
	// Normal from the neighbours on the same surface
	float wr = wAt(c + vec2(1, 0)), wl = wAt(c - vec2(1, 0));
	float wd = wAt(c + vec2(0, 1)), wu = wAt(c - vec2(0, 1));
	vec3 dx = (wl == 0.0 || (wr != 0.0 && abs(wr - w) < abs(wl - w))) ? viewAt(c + vec2(1, 0), wr) - P : P - viewAt(c - vec2(1, 0), wl);
	vec3 dy = (wu == 0.0 || (wd != 0.0 && abs(wd - w) < abs(wu - w))) ? viewAt(c + vec2(0, 1), wd) - P : P - viewAt(c - vec2(0, 1), wu);
	vec3 n = normalize(cross(dx, dy));
	if (dot(n, P) > 0.0)
		n = -n;
	vec3 origin = P + n * (0.3 + 0.002 * w);
	const float bayer[16] = float[16](0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5);
	uvec2 ic = uvec2(lc) & 3u;
	float rot = 6.2831853 * (bayer[ic.y * 4u + ic.x] + 0.5) / 16.0;
	float result = 1.0;

	vec3 L = normalize(pc.light.xyz);
	// Receivers: horizontal surfaces (court, ground, seats) facing the light. Characters and
	// objects are already lit by the game (vertex lighting), and their flat triangles would show
	// as facets.
	// (none until the up direction is known, e.g. right after a scene change)
	float receiver = pc.up.w > 0.0 ? smoothstep(pc.proj2.x, pc.proj2.y, dot(n, pc.up.xyz)) : 0.0;
	if (dot(n, L) > 0.05 && receiver > 0.0)
	{
		// Soft shadows: rays spread over a cone the size of a light source (~0.7 deg), the pattern
		// rotated per pixel (4x4 Bayer) so that neighbouring pixels sample different directions
		vec3 t1 = normalize(abs(L.x) < 0.9 ? cross(L, vec3(1, 0, 0)) : cross(L, vec3(0, 1, 0)));
		vec3 t2 = cross(L, t1);
		const int RAYS = 4;
		const float coneRadius = 0.012;
		float blocked = 0.0;
		for (int i = 0; i < RAYS; i++)
		{
			float r = coneRadius * sqrt((float(i) + 0.5) / float(RAYS));
			float a = rot + float(i) * 2.3999632;
			vec3 dir = normalize(L + (t1 * cos(a) + t2 * sin(a)) * r);
			rayQueryEXT rq;
			rayQueryInitializeEXT(rq, tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT, 0xFF, origin, 0.2, dir, pc.misc.w);
			while (rayQueryProceedEXT(rq))
				;
			if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT)
				blocked += 1.0;
		}
		result -= pc.light.w * receiver * blocked / float(RAYS);
	}

	FragColor = vec4(vec3(result), 1.0);
}
#else
// Pass 2: full-res depth-aware upsample (tent over 5x5 shadow pixels, which also averages the
// rotated ray patterns), multiplied onto the color
void main()
{
	vec2 c = floor(gl_FragCoord.xy) + 0.5;
	float w = wAt(c);
	FragColor = vec4(1.0);
	if (w == 0.0)
		return;
	vec2 b = floor(c / pc.misc.x);
	float sum = 0.0;
	float weights = 0.0;
	for (int y = -2; y <= 2; y++)
		for (int x = -2; x <= 2; x++)
		{
			vec2 q = b + vec2(x, y);
			vec2 fq = lowToFull(q);
			float wq = wAt(fq);
			vec2 tent = max(2.5 - abs(fq - c) / pc.misc.x, 0.0);
			float k = wq == 0.0 ? 0.0 : tent.x * tent.y * clamp(1.0 - abs(wq - w) / (0.02 * w), 0.0, 1.0);
			sum += texelFetch(shadowTex, ivec2(q), 0).r * k;
			weights += k;
		}
	float s = weights > 0.0 ? sum / weights : 1.0;
	FragColor = vec4(s, s, s, 1.0);
}
#endif
)";

struct RTPushConstants
{
	float pixToPvrX[4];
	float pixToPvrY[4];
	float proj[4];
	float light[4];
	float up[4];
	float misc[4];
	float proj2[4];
};

static constexpr u32 DescSetCount = 16;

static vk::Device getDevice() {
	return VulkanContext::Instance()->GetDevice();
}

bool VulkanRTShadows::active()
{
	if (!config::RayTracing || !VulkanContext::Instance()->SupportsRayQuery())
		return false;
	// (re)attach to the running game
	static std::string gameId;
	if (aot_game_id() != gameId)
	{
		gameId = aot_game_id();
		aot_rt_enable(true);
	}
	return aot_rt_camera().valid;
}

void VulkanRTShadows::term()
{
	shadowFramebuffer.reset();
	shadowImage.reset();
	shadowPipeline.reset();
	shadowRenderPass.reset();
	descSets.clear();
	descPool.reset();
	sampler.reset();
	pipeline.reset();
	pipelineLayout.reset();
	descSetLayout.reset();
	renderPass.reset();
	initDone = false;
	failed = false;
}

bool VulkanRTShadows::init()
{
	if (initDone)
		return true;
	if (failed)
		return false;
	vk::Device device = getDevice();
	try {
		// color *= shadow
		vk::AttachmentDescription colorAttachment(vk::AttachmentDescriptionFlags(), vk::Format::eR8G8B8A8Unorm, vk::SampleCountFlagBits::e1,
				vk::AttachmentLoadOp::eLoad, vk::AttachmentStoreOp::eStore,
				vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
				vk::ImageLayout::eColorAttachmentOptimal, vk::ImageLayout::eColorAttachmentOptimal);
		vk::AttachmentReference colorReference(0, vk::ImageLayout::eColorAttachmentOptimal);
		vk::SubpassDescription subpass(vk::SubpassDescriptionFlags(), vk::PipelineBindPoint::eGraphics, nullptr, colorReference);
		vk::SubpassDependency dependency(vk::SubpassExternal, 0,
				vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eFragmentShader, vk::PipelineStageFlagBits::eColorAttachmentOutput,
				vk::AccessFlagBits::eColorAttachmentWrite, vk::AccessFlagBits::eColorAttachmentRead | vk::AccessFlagBits::eColorAttachmentWrite);
		renderPass = device.createRenderPassUnique(vk::RenderPassCreateInfo(vk::RenderPassCreateFlags(), colorAttachment, subpass, dependency));

		vk::AttachmentDescription shadowAttachment(vk::AttachmentDescriptionFlags(), vk::Format::eR8Unorm, vk::SampleCountFlagBits::e1,
				vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eStore,
				vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
				vk::ImageLayout::eUndefined, vk::ImageLayout::eShaderReadOnlyOptimal);
		vk::SubpassDependency shadowDependency(0, vk::SubpassExternal,
				vk::PipelineStageFlagBits::eColorAttachmentOutput, vk::PipelineStageFlagBits::eFragmentShader,
				vk::AccessFlagBits::eColorAttachmentWrite, vk::AccessFlagBits::eShaderRead);
		shadowRenderPass = device.createRenderPassUnique(vk::RenderPassCreateInfo(vk::RenderPassCreateFlags(), shadowAttachment, subpass, shadowDependency));

		std::array<vk::DescriptorSetLayoutBinding, 3> bindings = {
			vk::DescriptorSetLayoutBinding(0, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(1, vk::DescriptorType::eAccelerationStructureKHR, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(2, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
		};
		descSetLayout = device.createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo(vk::DescriptorSetLayoutCreateFlags(), bindings));
		vk::PushConstantRange pushConstantRange(vk::ShaderStageFlagBits::eFragment, 0, sizeof(RTPushConstants));
		pipelineLayout = device.createPipelineLayoutUnique(vk::PipelineLayoutCreateInfo(vk::PipelineLayoutCreateFlags(), *descSetLayout, pushConstantRange));

		vk::UniqueShaderModule vs = ShaderCompiler::Compile(vk::ShaderStageFlagBits::eVertex, RTVertexShader);
		const std::string source = RTShadowShader;
		const size_t afterVersion = source.find('\n') + 1;
		vk::UniqueShaderModule shadowFs = ShaderCompiler::CompileSpirv14(vk::ShaderStageFlagBits::eFragment,
				source.substr(0, afterVersion) + "#define BLUR_PASS 0\n" + source.substr(afterVersion));
		vk::UniqueShaderModule fs = ShaderCompiler::CompileSpirv14(vk::ShaderStageFlagBits::eFragment,
				source.substr(0, afterVersion) + "#define BLUR_PASS 1\n" + source.substr(afterVersion));
		if (!vs || !fs || !shadowFs)
		{
			WARN_LOG(RENDERER, "RT shadow shader compilation failed");
			failed = true;
			return false;
		}
		vk::PipelineVertexInputStateCreateInfo vertexInput;
		vk::PipelineInputAssemblyStateCreateInfo inputAssembly(vk::PipelineInputAssemblyStateCreateFlags(), vk::PrimitiveTopology::eTriangleStrip);
		vk::PipelineViewportStateCreateInfo viewportState(vk::PipelineViewportStateCreateFlags(), 1, nullptr, 1, nullptr);
		vk::PipelineRasterizationStateCreateInfo rasterization;
		rasterization.cullMode = vk::CullModeFlagBits::eNone;
		rasterization.lineWidth = 1.f;
		vk::PipelineMultisampleStateCreateInfo multisample;
		vk::PipelineDepthStencilStateCreateInfo depthStencil;
		vk::PipelineColorBlendAttachmentState blendAttachment(true,
				vk::BlendFactor::eZero, vk::BlendFactor::eSrcColor, vk::BlendOp::eAdd,
				vk::BlendFactor::eZero, vk::BlendFactor::eOne, vk::BlendOp::eAdd,
				vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eB);
		vk::PipelineColorBlendStateCreateInfo colorBlend(vk::PipelineColorBlendStateCreateFlags(), false, vk::LogicOp::eNoOp, blendAttachment);
		std::array<vk::DynamicState, 2> dynamicStates = { vk::DynamicState::eViewport, vk::DynamicState::eScissor };
		vk::PipelineDynamicStateCreateInfo dynamicState(vk::PipelineDynamicStateCreateFlags(), dynamicStates);
		std::array<vk::PipelineShaderStageCreateInfo, 2> stages = {
			vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(), vk::ShaderStageFlagBits::eVertex, *vs, "main"),
			vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(), vk::ShaderStageFlagBits::eFragment, *fs, "main"),
		};
		vk::GraphicsPipelineCreateInfo createInfo(vk::PipelineCreateFlags(), stages, &vertexInput, &inputAssembly, nullptr, &viewportState,
				&rasterization, &multisample, &depthStencil, &colorBlend, &dynamicState, *pipelineLayout, *renderPass);
		pipeline = device.createGraphicsPipelineUnique(VulkanContext::Instance()->GetPipelineCache(), createInfo).value;
		// ray queries into the R8 target
		vk::PipelineColorBlendAttachmentState noBlend;
		noBlend.colorWriteMask = vk::ColorComponentFlagBits::eR;
		vk::PipelineColorBlendStateCreateInfo shadowBlend(vk::PipelineColorBlendStateCreateFlags(), false, vk::LogicOp::eNoOp, noBlend);
		stages[1].module = *shadowFs;
		createInfo.pColorBlendState = &shadowBlend;
		createInfo.renderPass = *shadowRenderPass;
		shadowPipeline = device.createGraphicsPipelineUnique(VulkanContext::Instance()->GetPipelineCache(), createInfo).value;

		sampler = device.createSamplerUnique(vk::SamplerCreateInfo(vk::SamplerCreateFlags(), vk::Filter::eNearest, vk::Filter::eNearest,
				vk::SamplerMipmapMode::eNearest, vk::SamplerAddressMode::eClampToEdge, vk::SamplerAddressMode::eClampToEdge,
				vk::SamplerAddressMode::eClampToEdge, 0.f, false, 1.f, false, vk::CompareOp::eNever, 0.f, 0.f,
				vk::BorderColor::eFloatOpaqueBlack));

		std::array<vk::DescriptorPoolSize, 2> poolSizes = {
			vk::DescriptorPoolSize(vk::DescriptorType::eCombinedImageSampler, DescSetCount * 2),
			vk::DescriptorPoolSize(vk::DescriptorType::eAccelerationStructureKHR, DescSetCount),
		};
		descPool = device.createDescriptorPoolUnique(vk::DescriptorPoolCreateInfo(vk::DescriptorPoolCreateFlags(), DescSetCount, poolSizes));
		std::vector<vk::DescriptorSetLayout> layouts(DescSetCount, *descSetLayout);
		descSets = device.allocateDescriptorSets(vk::DescriptorSetAllocateInfo(*descPool, layouts));
	} catch (const vk::SystemError& e) {
		WARN_LOG(RENDERER, "RT shadows initialization failed: %s", e.what());
		term();
		failed = true;
		return false;
	}
	initDone = true;
	return true;
}

void VulkanRTShadows::createShadowImage(u32 width, u32 height)
{
	if (shadowImage && shadowImage->getExtent().width >= width && shadowImage->getExtent().height >= height)
		return;
	if (shadowImage)
		VulkanContext::Instance()->WaitIdle();
	shadowFramebuffer.reset();
	width = std::max(width, shadowImage ? shadowImage->getExtent().width : 0u);
	height = std::max(height, shadowImage ? shadowImage->getExtent().height : 0u);
	shadowImage = std::make_unique<FramebufferAttachment>(VulkanContext::Instance()->GetPhysicalDevice(), getDevice());
	shadowImage->Init(width, height, vk::Format::eR8Unorm, vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled, "RT SHADOWS");
	vk::ImageView view = shadowImage->GetImageView();
	shadowFramebuffer = getDevice().createFramebufferUnique(vk::FramebufferCreateInfo(vk::FramebufferCreateFlags(), *shadowRenderPass, view, width, height, 1));
}

namespace {
// Everything a frame's acceleration structures use, released when the frame is done
struct RTFrameResources : public Deletable
{
	std::unique_ptr<BufferData> vertices, indices, instances;
	std::unique_ptr<BufferData> blasBuffer, tlasBuffer, scratch;
	vk::UniqueAccelerationStructureKHR blas, tlas;
	vk::UniqueFramebuffer framebuffer;
};

vk::DeviceAddress bufferAddress(const BufferData& buffer) {
	return getDevice().getBufferAddressKHR(vk::BufferDeviceAddressInfo(*buffer.buffer));
}

vk::DeviceSize scratchAlignment()
{
	static vk::DeviceSize alignment = 0;
	if (alignment == 0)
	{
		auto props = VulkanContext::Instance()->GetPhysicalDevice().getProperties2<vk::PhysicalDeviceProperties2,
				vk::PhysicalDeviceAccelerationStructurePropertiesKHR>();
		alignment = std::max<vk::DeviceSize>(props.get<vk::PhysicalDeviceAccelerationStructurePropertiesKHR>().minAccelerationStructureScratchOffsetAlignment, 256);
	}
	return alignment;
}
}

void VulkanRTShadows::apply(vk::CommandBuffer cmdBuffer, vk::ImageView colorView, vk::ImageView depthView, const vk::Extent2D& extent,
		const rend_context& ctx, const glm::mat4& viewportMatrix, FlightManager *flightManager)
{
	if (extent.width == 0 || extent.height == 0 || !init())
		return;
	const RtCamera cam = aot_rt_camera();
	if (!cam.valid)
		return;
	// View-space vertices: w = 1/z, x = (sx - cx) w / fx, y = (sy - cy) w / fy.
	// Far background and 2D overlays (w out of range) are left out.
	constexpr float minW = 2.f, maxW = 5000.f;
	positions.resize(ctx.verts.size() * 3);
	std::vector<u8> validVertex(ctx.verts.size());
	for (size_t i = 0; i < ctx.verts.size(); i++)
	{
		const Vertex& v = ctx.verts[i];
		const float w = v.z > 0.f ? 1.f / v.z : 0.f;
		validVertex[i] = w >= minW && w <= maxW;
		positions[i * 3 + 0] = (v.x - cam.cx) * w / cam.fx;
		positions[i * 3 + 1] = (v.y - cam.cy) * w / cam.fy;
		positions[i * 3 + 2] = w;
	}
	// Casters: opaque strips only (punch-through is mostly crowd and fences: blocky shadows)
	indices.clear();
	// Strips, separated by primitive restart indices
	const u32 vertCount = (u32)ctx.verts.size();
	for (const PolyParam& pp : ctx.global_param_op)
	{
		if ((size_t)pp.first + pp.count > ctx.idx.size())
			continue;
		u32 stripPos = 0;
		u32 prev[2] {};
		for (u32 j = 0; j < pp.count; j++)
		{
			const u32 v = ctx.idx[pp.first + j];
			if (v >= vertCount)
			{
				stripPos = 0;	// restart
				continue;
			}
			if (stripPos >= 2)
			{
				u32 a = prev[0], b = prev[1];
				if (stripPos & 1)
					std::swap(a, b);
				if (a != b && b != v && a != v && validVertex[a] && validVertex[b] && validVertex[v])
				{
					indices.push_back(a);
					indices.push_back(b);
					indices.push_back(v);
				}
			}
			prev[0] = prev[1];
			prev[1] = v;
			stripPos++;
		}
	}
	if (indices.empty())
		return;

	vk::Device device = getDevice();
	auto res = std::make_unique<RTFrameResources>();
	try {
		const vk::BufferUsageFlags inputUsage = vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR
				| vk::BufferUsageFlagBits::eShaderDeviceAddress;
		res->vertices = std::make_unique<BufferData>(positions.size() * sizeof(float), inputUsage);
		res->vertices->upload((u32)(positions.size() * sizeof(float)), positions.data());
		res->indices = std::make_unique<BufferData>(indices.size() * sizeof(u32), inputUsage);
		res->indices->upload((u32)(indices.size() * sizeof(u32)), indices.data());

		// Bottom level: the frame's triangles
		vk::AccelerationStructureGeometryTrianglesDataKHR triangles(vk::Format::eR32G32B32Sfloat,
				bufferAddress(*res->vertices), sizeof(float) * 3, (u32)(ctx.verts.size() - 1),
				vk::IndexType::eUint32, bufferAddress(*res->indices));
		vk::AccelerationStructureGeometryKHR blasGeometry(vk::GeometryTypeKHR::eTriangles, triangles, vk::GeometryFlagBitsKHR::eOpaque);
		vk::AccelerationStructureBuildGeometryInfoKHR blasInfo(vk::AccelerationStructureTypeKHR::eBottomLevel,
				vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastBuild, vk::BuildAccelerationStructureModeKHR::eBuild,
				nullptr, nullptr, blasGeometry);
		const u32 triCount = (u32)(indices.size() / 3);
		vk::AccelerationStructureBuildSizesInfoKHR blasSizes = device.getAccelerationStructureBuildSizesKHR(
				vk::AccelerationStructureBuildTypeKHR::eDevice, blasInfo, triCount);

		// Top level: a single instance
		vk::AccelerationStructureInstanceKHR instance;
		instance.transform.matrix = std::array<std::array<float, 4>, 3> {{ {1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0} }};
		instance.mask = 0xff;
		instance.flags = (VkGeometryInstanceFlagsKHR)vk::GeometryInstanceFlagBitsKHR::eTriangleFacingCullDisable;
		vk::AccelerationStructureGeometryInstancesDataKHR instancesData;
		vk::AccelerationStructureGeometryKHR tlasGeometry(vk::GeometryTypeKHR::eInstances, instancesData, vk::GeometryFlagBitsKHR::eOpaque);
		vk::AccelerationStructureBuildGeometryInfoKHR tlasInfo(vk::AccelerationStructureTypeKHR::eTopLevel,
				vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastBuild, vk::BuildAccelerationStructureModeKHR::eBuild,
				nullptr, nullptr, tlasGeometry);
		vk::AccelerationStructureBuildSizesInfoKHR tlasSizes = device.getAccelerationStructureBuildSizesKHR(
				vk::AccelerationStructureBuildTypeKHR::eDevice, tlasInfo, 1u);

		const vk::BufferUsageFlags asUsage = vk::BufferUsageFlagBits::eAccelerationStructureStorageKHR | vk::BufferUsageFlagBits::eShaderDeviceAddress;
		res->blasBuffer = std::make_unique<BufferData>(blasSizes.accelerationStructureSize, asUsage, vk::MemoryPropertyFlagBits::eDeviceLocal);
		res->tlasBuffer = std::make_unique<BufferData>(tlasSizes.accelerationStructureSize, asUsage, vk::MemoryPropertyFlagBits::eDeviceLocal);
		res->blas = device.createAccelerationStructureKHRUnique(vk::AccelerationStructureCreateInfoKHR(vk::AccelerationStructureCreateFlagsKHR(),
				*res->blasBuffer->buffer, 0, blasSizes.accelerationStructureSize, vk::AccelerationStructureTypeKHR::eBottomLevel));
		res->tlas = device.createAccelerationStructureKHRUnique(vk::AccelerationStructureCreateInfoKHR(vk::AccelerationStructureCreateFlagsKHR(),
				*res->tlasBuffer->buffer, 0, tlasSizes.accelerationStructureSize, vk::AccelerationStructureTypeKHR::eTopLevel));

		// One scratch buffer for both builds (they are serialized by a barrier)
		const vk::DeviceSize align = scratchAlignment();
		const vk::DeviceSize scratchSize = std::max(blasSizes.buildScratchSize, tlasSizes.buildScratchSize) + align;
		res->scratch = std::make_unique<BufferData>(scratchSize, vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress,
				vk::MemoryPropertyFlagBits::eDeviceLocal);
		const vk::DeviceAddress scratchAddr = (bufferAddress(*res->scratch) + align - 1) & ~(align - 1);

		instance.accelerationStructureReference = device.getAccelerationStructureAddressKHR(vk::AccelerationStructureDeviceAddressInfoKHR(*res->blas));
		res->instances = std::make_unique<BufferData>(sizeof(instance), inputUsage);
		res->instances->upload(sizeof(instance), &instance);
		tlasGeometry.geometry.instances.data = bufferAddress(*res->instances);

		blasInfo.dstAccelerationStructure = *res->blas;
		blasInfo.scratchData.deviceAddress = scratchAddr;
		vk::AccelerationStructureBuildRangeInfoKHR blasRange(triCount, 0, 0, 0);
		const vk::AccelerationStructureBuildRangeInfoKHR *blasRanges = &blasRange;
		cmdBuffer.buildAccelerationStructuresKHR(blasInfo, blasRanges);

		vk::MemoryBarrier asBarrier(vk::AccessFlagBits::eAccelerationStructureWriteKHR,
				vk::AccessFlagBits::eAccelerationStructureReadKHR | vk::AccessFlagBits::eAccelerationStructureWriteKHR);
		cmdBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR, vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR,
				vk::DependencyFlags(), asBarrier, nullptr, nullptr);

		tlasInfo.dstAccelerationStructure = *res->tlas;
		tlasInfo.scratchData.deviceAddress = scratchAddr;
		vk::AccelerationStructureBuildRangeInfoKHR tlasRange(1, 0, 0, 0);
		const vk::AccelerationStructureBuildRangeInfoKHR *tlasRanges = &tlasRange;
		cmdBuffer.buildAccelerationStructuresKHR(tlasInfo, tlasRanges);

		vk::MemoryBarrier readBarrier(vk::AccessFlagBits::eAccelerationStructureWriteKHR, vk::AccessFlagBits::eAccelerationStructureReadKHR);
		cmdBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR, vk::PipelineStageFlagBits::eFragmentShader,
				vk::DependencyFlags(), readBarrier, nullptr, nullptr);
	} catch (const vk::SystemError& e) {
		WARN_LOG(RENDERER, "RT acceleration structure build failed: %s", e.what());
		failed = true;
		return;
	}

	// The shadow factor is computed at about 1080p whatever the output resolution
	const float scale = std::max(1.f, std::floor(extent.height / 1080.f + 0.5f));
	const u32 lowW = (u32)std::ceil(extent.width / scale);
	const u32 lowH = (u32)std::ceil(extent.height / scale);
	try {
		createShadowImage(lowW, lowH);
	} catch (const vk::SystemError& e) {
		WARN_LOG(RENDERER, "RT shadow image creation failed: %s", e.what());
		failed = true;
		return;
	}

	vk::DescriptorSet descSet = descSets[descIndex];
	descIndex = (descIndex + 1) % DescSetCount;
	vk::DescriptorImageInfo depthInfo(*sampler, depthView, vk::ImageLayout::eDepthStencilReadOnlyOptimal);
	vk::DescriptorImageInfo shadowInfo(*sampler, shadowImage->GetImageView(), vk::ImageLayout::eShaderReadOnlyOptimal);
	vk::WriteDescriptorSetAccelerationStructureKHR asInfo(*res->tlas);
	std::array<vk::WriteDescriptorSet, 3> writes = {
		vk::WriteDescriptorSet(descSet, 0, 0, vk::DescriptorType::eCombinedImageSampler, depthInfo),
		vk::WriteDescriptorSet(descSet, 1, 0, 1, vk::DescriptorType::eAccelerationStructureKHR, nullptr, nullptr, nullptr, &asInfo),
		vk::WriteDescriptorSet(descSet, 2, 0, vk::DescriptorType::eCombinedImageSampler, shadowInfo),
	};
	device.updateDescriptorSets(writes, nullptr);

	// pixel -> PVR screen coordinates
	const glm::mat4 inv = glm::inverse(viewportMatrix);
	RTPushConstants pc;
	pc.pixToPvrX[0] = inv[0][0]; pc.pixToPvrX[1] = inv[1][0]; pc.pixToPvrX[2] = inv[3][0]; pc.pixToPvrX[3] = 0.f;
	pc.pixToPvrY[0] = inv[0][1]; pc.pixToPvrY[1] = inv[1][1]; pc.pixToPvrY[2] = inv[3][1]; pc.pixToPvrY[3] = 0.f;
	pc.proj[0] = cam.fx; pc.proj[1] = cam.fy; pc.proj[2] = cam.cx; pc.proj[3] = cam.cy;
	pc.light[0] = cam.light[0]; pc.light[1] = cam.light[1]; pc.light[2] = cam.light[2];
	pc.light[3] = 0.45f;	// shadow intensity
	pc.up[0] = cam.up[0]; pc.up[1] = cam.up[1]; pc.up[2] = cam.up[2]; pc.up[3] = cam.upValid ? 1.f : 0.f;
	pc.misc[0] = scale;
	pc.misc[1] = pc.misc[2] = 0.f;
	// Shadow rays stop after ~15 m: players, chairs, the net and the umpire chair cast shadows, the
	// stands don't (the game's light isn't the one its stadium textures were lit with)
	pc.misc[3] = 150.f;
	// Receivers: (nearly) horizontal surfaces only
	pc.proj2[0] = 0.95f; pc.proj2[1] = 0.99f; pc.proj2[2] = pc.proj2[3] = 0.f;

	// Pass 1: ray queries at reduced resolution
	cmdBuffer.beginRenderPass(vk::RenderPassBeginInfo(*shadowRenderPass, *shadowFramebuffer, vk::Rect2D({ 0, 0 }, { lowW, lowH })), vk::SubpassContents::eInline);
	cmdBuffer.setViewport(0, vk::Viewport(0.f, 0.f, (float)lowW, (float)lowH, 0.f, 1.f));
	cmdBuffer.setScissor(0, vk::Rect2D({ 0, 0 }, { lowW, lowH }));
	cmdBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *shadowPipeline);
	cmdBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0, descSet, nullptr);
	cmdBuffer.pushConstants(*pipelineLayout, vk::ShaderStageFlagBits::eFragment, 0, sizeof(pc), &pc);
	cmdBuffer.draw(4, 1, 0, 0);
	cmdBuffer.endRenderPass();

	// Pass 2: upsample, color *= shadow
	res->framebuffer = device.createFramebufferUnique(vk::FramebufferCreateInfo(vk::FramebufferCreateFlags(),
			*renderPass, colorView, extent.width, extent.height, 1));
	cmdBuffer.beginRenderPass(vk::RenderPassBeginInfo(*renderPass, *res->framebuffer, vk::Rect2D({ 0, 0 }, extent)), vk::SubpassContents::eInline);
	cmdBuffer.setViewport(0, vk::Viewport(0.f, 0.f, (float)extent.width, (float)extent.height, 0.f, 1.f));
	cmdBuffer.setScissor(0, vk::Rect2D({ 0, 0 }, extent));
	cmdBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipeline);
	cmdBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0, descSet, nullptr);
	cmdBuffer.pushConstants(*pipelineLayout, vk::ShaderStageFlagBits::eFragment, 0, sizeof(pc), &pc);
	cmdBuffer.draw(4, 1, 0, 0);
	cmdBuffer.endRenderPass();

	flightManager->addToFlight(res.release());
}
