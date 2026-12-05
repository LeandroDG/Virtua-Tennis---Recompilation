// Smooth Characters on the GPU (see smooth_gpu.h). The arithmetic mirrors ta_model_smooth.cpp's
// CPU path (project, projNormal, lerpVertex, sealEdges, the fallback for points behind the camera).
#include "smooth_gpu.h"
#include "vulkan_context.h"
#include "compiler.h"
#include <array>

static const char SmoothGpuShader[] = R"(#version 450
layout (local_size_x = 64) in;

// the main buffer's vertices (Vertex, 14 words): the game's, then the ones written here
layout (std430, set = 0, binding = 0) buffer Verts { uint vw[]; };
// per curved triangle, 17 words: grid (float offset of its model-space points in data), normals
// (float offset of its 3 corner normals), a, b, c (its game vertices), out (its first GPU vertex),
// draw << 4 | n (matrix, grid side), flags (open edges drawn straight along the screen line), the 3
// corners on screen (merged at seams)
layout (std430, set = 0, binding = 1) readonly buffer Tris { uint tris[]; };
layout (std430, set = 0, binding = 2) readonly buffer Data { float data[]; };
layout (std430, set = 0, binding = 3) readonly buffer Mats { float mats[]; };
// (destination, source) GPU vertices: seam points shared with an earlier triangle
layout (std430, set = 0, binding = 4) readonly buffer Copies { uint copies[]; };

layout (push_constant) uniform PushConstants
{
	uint count;
	uint outBase;
	uint mode;	// 0: the triangles, 1: the seam copies
} pc;

const uint VW = 14u;
const uint TW = 17u;

int gridIndex(int n, int r, int c) {
	return r * (n + 1) - r * (r - 1) / 2 + c;
}
vec3 vpos(uint v) {
	return vec3(uintBitsToFloat(vw[v * VW]), uintBitsToFloat(vw[v * VW + 1u]), uintBitsToFloat(vw[v * VW + 2u]));
}
vec3 corner(uint t, int i) {
	const uint o = t * TW + 8u + uint(i) * 3u;
	return vec3(uintBitsToFloat(tris[o]), uintBitsToFloat(tris[o + 1u]), uintBitsToFloat(tris[o + 2u]));
}
bool screenLess(vec3 a, vec3 b) {
	return a.x != b.x ? a.x < b.x : a.y != b.y ? a.y < b.y : a.z < b.z;
}
vec4 bytes(uint c) {
	return vec4(float(c & 0xffu), float((c >> 8) & 0xffu), float((c >> 16) & 0xffu), float(c >> 24));
}
// Bit for bit the CPU path's arithmetic (ta_model_smooth.cpp): no fused multiply-adds (precise), and
// correctly rounded divisions and square roots (the GPU's own are approximations), else a colour
// rounds the other way here and there (+-1 on the court's curved patches)
float divx(float a, float b)
{
	precise float q = a / b;
	precise float r = fma(-q, b, a);
	precise float res = fma(r, 1.0 / b, q);
	return res;
}
float sqrtx(float x)
{
	if (!(x > 0.0) || isinf(x))
		return sqrt(x);
	precise float s = sqrt(x);
	precise float r = fma(-s, s, x);
	precise float res = fma(r, divx(0.5, s), s);
	return res;
}
vec3 crossx(vec3 a, vec3 b)
{
	precise vec3 r = vec3(a.y * b.z - b.y * a.z, a.z * b.x - b.z * a.x, a.x * b.y - b.x * a.y);
	return r;
}
float dotx(vec3 a, vec3 b)
{
	precise float r = a.x * b.x + a.y * b.y + a.z * b.z;
	return r;
}
uint mixBytes(uint ca, uint cb, uint cc, float wa, float wb, float wc)
{
	precise vec4 f = bytes(ca) * wa + bytes(cb) * wb + bytes(cc) * wc + 0.5;
	const uvec4 m = uvec4(f);
	return m.x | (m.y << 8) | (m.z << 16) | (m.w << 24);
}
float lerpF(uint va, uint vb, uint vc, uint word, float wa, float wb, float wc) {
	precise float r = uintBitsToFloat(vw[va * VW + word]) * wa + uintBitsToFloat(vw[vb * VW + word]) * wb + uintBitsToFloat(vw[vc * VW + word]) * wc;
	return r;
}

void main()
{
	const uint id = gl_GlobalInvocationID.x;
	if (id >= pc.count)
		return;
	if (pc.mode == 1u)
	{
		const uint dst = pc.outBase + copies[id * 2u], src = pc.outBase + copies[id * 2u + 1u];
		for (uint k = 0u; k < 3u; k++)
			vw[dst * VW + k] = vw[src * VW + k];
		return;
	}
	const uint t = id;
	const uint grid = tris[t * TW], nrm = tris[t * TW + 1u];
	const uint va = tris[t * TW + 2u], vb = tris[t * TW + 3u], vc = tris[t * TW + 4u];
	const uint first = pc.outBase + tris[t * TW + 5u];
	const int n = int(tris[t * TW + 6u] & 15u);
	const uint mo = (tris[t * TW + 6u] >> 4) * 16u;
	const uint flags = tris[t * TW + 7u];
	const vec3 r0 = vec3(mats[mo], mats[mo + 4u], mats[mo + 8u]);
	const vec3 r1 = vec3(mats[mo + 1u], mats[mo + 5u], mats[mo + 9u]);
	const vec3 r2 = vec3(mats[mo + 2u], mats[mo + 6u], mats[mo + 10u]);
	const vec3 tr = vec3(mats[mo + 12u], mats[mo + 13u], mats[mo + 14u]);
	const int gridSize = (n + 1) * (n + 2) / 2;

	// every point in front of the camera, else the original triangle (as the CPU path)
	bool ok = true;
	for (int i = 0; i < gridSize; i++)
	{
		const vec3 g = vec3(data[grid + uint(i) * 3u], data[grid + uint(i) * 3u + 1u], data[grid + uint(i) * 3u + 2u]);
		precise float w = r0.x * g.x + r0.y * g.y + r0.z * g.z + tr.x;
		if (!(w > 1e-4))
			ok = false;
	}
	const vec3 N0 = vec3(data[nrm], data[nrm + 1u], data[nrm + 2u]);
	const vec3 N1 = vec3(data[nrm + 3u], data[nrm + 4u], data[nrm + 5u]);
	const vec3 N2 = vec3(data[nrm + 6u], data[nrm + 7u], data[nrm + 8u]);
	const vec3 c0 = crossx(r1, r2), c1 = crossx(r2, r0), c2 = crossx(r0, r1);
	const vec3 cp[3] = vec3[3](corner(t, 0), corner(t, 1), corner(t, 2));
	const vec3 pa = vpos(va), pb = vpos(vb), pc3 = vpos(vc);

	int i = 0;
	for (int r = 0; r <= n; r++)
		for (int c = 0; c <= n - r; c++, i++)
		{
			const float w = divx(float(r), float(n)), v = divx(float(c), float(n));
			precise float u = 1.0 - v - w;
			const uint o = (first + uint(i)) * VW;
			// lerpVertex: the game's vertex a, colours and texture coordinates blended
			for (uint k = 0u; k < VW; k++)
				vw[o + k] = vw[va * VW + k];
			vw[o + 3u] = mixBytes(vw[va * VW + 3u], vw[vb * VW + 3u], vw[vc * VW + 3u], u, v, w);
			vw[o + 4u] = mixBytes(vw[va * VW + 4u], vw[vb * VW + 4u], vw[vc * VW + 4u], u, v, w);
			vw[o + 7u] = mixBytes(vw[va * VW + 7u], vw[vb * VW + 7u], vw[vc * VW + 7u], u, v, w);
			vw[o + 8u] = mixBytes(vw[va * VW + 8u], vw[vb * VW + 8u], vw[vc * VW + 8u], u, v, w);
			vw[o + 5u] = floatBitsToUint(lerpF(va, vb, vc, 5u, u, v, w));
			vw[o + 6u] = floatBitsToUint(lerpF(va, vb, vc, 6u, u, v, w));
			vw[o + 9u] = floatBitsToUint(lerpF(va, vb, vc, 9u, u, v, w));
			vw[o + 10u] = floatBitsToUint(lerpF(va, vb, vc, 10u, u, v, w));
			vec3 p, h;
			if (ok)
			{
				const vec3 g = vec3(data[grid + uint(i) * 3u], data[grid + uint(i) * 3u + 1u], data[grid + uint(i) * 3u + 2u]);
				precise float pw = r0.x * g.x + r0.y * g.y + r0.z * g.z + tr.x;
				const float iw = divx(1.0, pw);
				precise float px = (r1.x * g.x + r1.y * g.y + r1.z * g.z + tr.y) * iw;
				precise float py = (r2.x * g.x + r2.y * g.y + r2.z * g.z + tr.z) * iw;
				p = vec3(px, py, iw);
				// projNormal
				precise vec3 nm = N0 * u + N1 * v + N2 * w;
				h = vec3(dotx(c0, nm), dotx(c1, nm), dotx(c2, nm));
				const float len = sqrtx(dotx(h, h));
				h = len > 1e-12 && !isinf(len) && !isnan(len) ? vec3(divx(h.x, len), divx(h.y, len), divx(h.z, len)) : vec3(0.0);
				// sealEdges: the corners merged at seams, the straight open edges along the screen line
				if (r == 0 && c == 0)
					p = cp[0];
				else if (r == 0 && c == n)
					p = cp[1];
				else if (r == n && c == 0)
					p = cp[2];
				else
				{
					int e = -1, k = 0;
					if ((flags & 1u) != 0u && r == 0)
						{ e = 0; k = c; }
					else if ((flags & 2u) != 0u && c == n - r)
						{ e = 1; k = r; }
					else if ((flags & 4u) != 0u && c == 0)
						{ e = 2; k = n - r; }
					if (e >= 0)
					{
						const vec3 p0 = cp[e], pn = cp[(e + 1) % 3];
						const bool fwd = !screenLess(pn, p0);
						const vec3 a = fwd ? p0 : pn, b = fwd ? pn : p0;
						const float s = divx(float(fwd ? k : n - k), float(n));
						precise vec3 pe = a + (b - a) * s;
						p = pe;
					}
				}
			}
			else
			{
				// behind the camera: the flat triangle (x, y and 1/w are linear on screen)
				precise vec3 pf = pa * u + pb * v + pc3 * w;
				p = pf;
				h = vec3(lerpF(va, vb, vc, 11u, u, v, w), lerpF(va, vb, vc, 12u, u, v, w), lerpF(va, vb, vc, 13u, u, v, w));
			}
			vw[o] = floatBitsToUint(p.x);
			vw[o + 1u] = floatBitsToUint(p.y);
			vw[o + 2u] = floatBitsToUint(p.z);
			vw[o + 11u] = floatBitsToUint(h.x);
			vw[o + 12u] = floatBitsToUint(h.y);
			vw[o + 13u] = floatBitsToUint(h.z);
		}
}
)";

struct SmoothGpuPushConstants
{
	u32 count;
	u32 outBase;
	u32 mode;
};

static constexpr u32 BindingCount = 5;
// draws a frame may smooth (the screen, renders to a texture) times the frames in flight
static constexpr u32 DescSetCount = 64;

bool VulkanSmoothGpu::available()
{
	return VulkanContext::Instance() != nullptr;
}

bool VulkanSmoothGpu::init()
{
	if (pipeline)
		return true;
	if (failed)
		return false;
	vk::Device device = VulkanContext::Instance()->GetDevice();
	try {
		std::array<vk::DescriptorSetLayoutBinding, BindingCount> bindings;
		for (u32 i = 0; i < BindingCount; i++)
			bindings[i] = vk::DescriptorSetLayoutBinding(i, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute);
		descSetLayout = device.createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo(vk::DescriptorSetLayoutCreateFlags(), bindings));
		vk::PushConstantRange pushConstantRange(vk::ShaderStageFlagBits::eCompute, 0, sizeof(SmoothGpuPushConstants));
		pipelineLayout = device.createPipelineLayoutUnique(vk::PipelineLayoutCreateInfo(vk::PipelineLayoutCreateFlags(), *descSetLayout, pushConstantRange));
		vk::UniqueShaderModule cs = ShaderCompiler::Compile(vk::ShaderStageFlagBits::eCompute, SmoothGpuShader);
		if (!cs)
		{
			WARN_LOG(RENDERER, "Smooth Characters GPU shader compilation failed");
			failed = true;
			return false;
		}
		vk::ComputePipelineCreateInfo createInfo(vk::PipelineCreateFlags(),
				vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(), vk::ShaderStageFlagBits::eCompute, *cs, "main"),
				*pipelineLayout);
		pipeline = device.createComputePipelineUnique(VulkanContext::Instance()->GetPipelineCache(), createInfo).value;
		vk::DescriptorPoolSize poolSize(vk::DescriptorType::eStorageBuffer, DescSetCount * BindingCount);
		descPool = device.createDescriptorPoolUnique(vk::DescriptorPoolCreateInfo(vk::DescriptorPoolCreateFlags(), DescSetCount, poolSize));
		std::vector<vk::DescriptorSetLayout> layouts(DescSetCount, *descSetLayout);
		descSets = device.allocateDescriptorSets(vk::DescriptorSetAllocateInfo(*descPool, layouts));
	} catch (const vk::SystemError& e) {
		WARN_LOG(RENDERER, "Smooth Characters GPU initialization failed: %s", e.what());
		term();
		failed = true;
		return false;
	}
	return true;
}

void VulkanSmoothGpu::term()
{
	descSets.clear();
	descPool.reset();
	pipeline.reset();
	pipelineLayout.reset();
	descSetLayout.reset();
	descIndex = 0;
	failed = false;
}

bool VulkanSmoothGpu::record(vk::CommandBuffer cmdBuffer, vk::Buffer mainBuffer, const rend_context::SmoothGpuFrame& frame, const Inputs& in)
{
	if (!init())
		return false;
	const u32 triCount = (u32)(frame.tris.size() / rend_context::SmoothGpuFrame::TriWords);
	const u32 copyCount = (u32)(frame.copies.size() / 2);
	vk::DescriptorSet set = descSets[descIndex];
	descIndex = (descIndex + 1) % DescSetCount;
	const std::array<vk::DescriptorBufferInfo, BindingCount> infos {
		vk::DescriptorBufferInfo(mainBuffer, 0, in.vertBytes),
		vk::DescriptorBufferInfo(mainBuffer, in.tris, frame.tris.size() * sizeof(u32)),
		vk::DescriptorBufferInfo(mainBuffer, in.data, frame.data.size() * sizeof(float)),
		vk::DescriptorBufferInfo(mainBuffer, in.matrices, frame.matrices.size() * sizeof(float)),
		// (never empty: the drawer packs a word when there are no copies)
		vk::DescriptorBufferInfo(mainBuffer, in.copies, std::max<size_t>(frame.copies.size(), 1) * sizeof(u32)),
	};
	std::array<vk::WriteDescriptorSet, BindingCount> writes;
	for (u32 i = 0; i < BindingCount; i++)
		writes[i] = vk::WriteDescriptorSet(set, i, 0, vk::DescriptorType::eStorageBuffer, nullptr, infos[i]);
	VulkanContext::Instance()->GetDevice().updateDescriptorSets(writes, nullptr);

	cmdBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
	cmdBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipelineLayout, 0, set, nullptr);
	SmoothGpuPushConstants pc { triCount, in.outBase, 0 };
	cmdBuffer.pushConstants(*pipelineLayout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);
	cmdBuffer.dispatch((triCount + 63) / 64, 1, 1);
	if (copyCount != 0)
	{
		cmdBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eComputeShader, vk::DependencyFlags(),
				vk::MemoryBarrier(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite), nullptr, nullptr);
		pc = { copyCount, in.outBase, 1 };
		cmdBuffer.pushConstants(*pipelineLayout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);
		cmdBuffer.dispatch((copyCount + 63) / 64, 1, 1);
	}
	// for the drawing (vertex input) and the ray tracing's prep (compute), later in the submission
	cmdBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
			vk::PipelineStageFlagBits::eVertexInput | vk::PipelineStageFlagBits::eVertexShader | vk::PipelineStageFlagBits::eComputeShader,
			vk::DependencyFlags(),
			vk::MemoryBarrier(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eVertexAttributeRead | vk::AccessFlagBits::eShaderRead),
			nullptr, nullptr);
	return true;
}
