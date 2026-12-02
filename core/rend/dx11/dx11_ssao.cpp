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
#include "dx11_ssao.h"
#include <algorithm>
#include <cmath>
#include <cstring>

static const char SSAOVertexShaderSource[] = R"(
float4 main(uint vertexId : SV_VertexID) : SV_Position
{
	return float4((vertexId & 1) ? 1.f : -1.f, (vertexId & 2) ? -1.f : 1.f, 0.f, 1.f);
}
)";

static const char SSAOShaderSource[] = R"(
Texture2D<float> depthTex : register(t0);
Texture2D<float> aoTex : register(t1);

cbuffer ssaoConstants : register(b3)
{
	float2 invViewport;	// 1 / render size in pixels
	float2 projScale;	// view-space x/y per unit of depth at NDC +/-1
	float radius;		// world units
	float intensity;
	float focalPx;		// pixels per world unit at depth 1
	float bias;
	float scale;		// full-res pixels per AO pixel
};

#define SAMPLES 16

float viewDepth(float2 p)
{
	float d = depthTex.Load(int3(p, 0));
	if (d <= 0.f)
		return 0.f;	// background (cleared depth)
	return 100000.f / (exp2(d * 34.f) - 1.f);
}

float3 viewPos(float2 p, float z)
{
	return float3((p * invViewport * 2.f - 1.f) * projScale * z, z);
}

// Full-res pixel centre sampled by AO pixel q
float2 aoToFull(float2 q)
{
	return floor((q + 0.5f) * scale) + 0.5f;
}

// Pass 1: raw occlusion at reduced resolution, noisy (4x4 interleaved rotation pattern)
float ssao(float4 pos : SV_Position) : SV_Target
{
	float2 lc = floor(pos.xy);
	float2 c = aoToFull(lc);
	float z = viewDepth(c);
	if (z == 0.f)
		return 1.f;
	float3 P = viewPos(c, z);

	// Normal from the neighbours on the same surface (smallest depth step on each axis)
	float zr = viewDepth(c + float2(1, 0)), zl = viewDepth(c - float2(1, 0));
	float zd = viewDepth(c + float2(0, 1)), zu = viewDepth(c - float2(0, 1));
	float3 dx = (zl == 0.f || (zr != 0.f && abs(zr - z) < abs(zl - z))) ? viewPos(c + float2(1, 0), zr) - P : P - viewPos(c - float2(1, 0), zl);
	float3 dy = (zu == 0.f || (zd != 0.f && abs(zd - z) < abs(zu - z))) ? viewPos(c + float2(0, 1), zd) - P : P - viewPos(c - float2(0, 1), zu);
	float3 n = normalize(cross(dx, dy));
	if (dot(n, P) > 0.f)
		n = -n;

	float rPx = radius * focalPx / z;
	if (rPx < 2.f)
		return 1.f;
	rPx = min(rPx, 0.15f / invViewport.y);

	// Rotate the sample spiral with a 4x4 Bayer pattern: every 4x4 block holds all 16 rotations,
	// so the 4x4 blur pass averages the noise out completely
	static const float bayer[16] = { 0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5 };
	uint2 ic = uint2(lc) & 3u;
	float rot = 6.2831853f * (bayer[ic.y * 4u + ic.x] + 0.5f) / 16.f;
	float occlusion = 0.f;
	[unroll]
	for (int i = 0; i < SAMPLES; i++)
	{
		float t = (i + 0.5f) / SAMPLES;
		float a = rot + i * 2.3999632f;
		float2 q = floor(c + rPx * t * float2(cos(a), sin(a))) + 0.5f;
		float zq = viewDepth(q);
		if (zq == 0.f)
			continue;
		float3 v = viewPos(q, zq) - P;
		float vv = dot(v, v);
		float falloff = saturate(1.f - vv / (radius * radius));
		occlusion += saturate(dot(v, n) * rsqrt(vv + 1e-6f) - bias) * falloff;
	}
	return saturate(1.f - intensity * occlusion / SAMPLES);
}

// Pass 2: full-res depth-aware blur and upsample (tent over 5x5 AO pixels, which averages out
// the 4x4 rotation pattern), output multiplied onto the opaque layer
float4 blur(float4 pos : SV_Position) : SV_Target
{
	float2 c = floor(pos.xy) + 0.5f;
	float z = viewDepth(c);
	if (z == 0.f)
		return 1.f;
	float2 b = floor(c / scale);
	float sum = 0.f;
	float weights = 0.f;
	[unroll]
	for (int y = -2; y <= 2; y++)
		[unroll]
		for (int x = -2; x <= 2; x++)
		{
			float2 q = b + float2(x, y);
			float2 fq = aoToFull(q);
			float zq = viewDepth(fq);
			float2 tent = max(2.5f - abs(fq - c) / scale, 0.f);
			float w = zq == 0.f ? 0.f : tent.x * tent.y * saturate(1.f - abs(zq - z) / (0.02f * z));
			sum += aoTex.Load(int3(q, 0)) * w;
			weights += w;
		}
	float ao = weights > 0.f ? sum / weights : 1.f;
	return float4(ao, ao, ao, 1.f);
}
)";

struct SSAOConstants
{
	float invViewport[2];
	float projScale[2];
	float radius;
	float intensity;
	float focalPx;
	float bias;
	float scale;
};

void DX11SSAO::init(const ComPtr<ID3D11Device>& device, const ComPtr<ID3D11DeviceContext>& deviceContext, pD3DCompile compiler)
{
	this->device = device;
	this->deviceContext = deviceContext;
	this->compiler = compiler;
	shadersFailed = false;
}

void DX11SSAO::term()
{
	depthView.reset();
	lastDepthTexture = nullptr;
	aoView.reset();
	aoRenderTarget.reset();
	aoTex.reset();
	aoWidth = aoHeight = 0;
	rasterizer.reset();
	noDepth.reset();
	multiplyBlend.reset();
	noBlend.reset();
	constants.reset();
	blurShader.reset();
	ssaoShader.reset();
	vertexShader.reset();
	deviceContext.reset();
	device.reset();
}

static ComPtr<ID3DBlob> compileShader(pD3DCompile compiler, const char *source, const char *function, const char *profile)
{
	ComPtr<ID3DBlob> blob;
	ComPtr<ID3DBlob> errors;
	if (FAILED(compiler(source, strlen(source), nullptr, nullptr, nullptr, function, profile, D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &blob.get(), &errors.get())))
	{
		ERROR_LOG(RENDERER, "SSAO shader compilation failed: %s", errors ? (const char *)errors->GetBufferPointer() : "");
		blob.reset();
	}
	return blob;
}

bool DX11SSAO::createResources(UINT width, UINT height)
{
	if (!vertexShader)
	{
		if (shadersFailed || compiler == nullptr)
			return false;
		ComPtr<ID3DBlob> vs = compileShader(compiler, SSAOVertexShaderSource, "main", "vs_5_0");
		ComPtr<ID3DBlob> ps = compileShader(compiler, SSAOShaderSource, "ssao", "ps_5_0");
		ComPtr<ID3DBlob> blur = compileShader(compiler, SSAOShaderSource, "blur", "ps_5_0");
		bool ok = vs && ps && blur
				&& SUCCEEDED(device->CreateVertexShader(vs->GetBufferPointer(), vs->GetBufferSize(), nullptr, &vertexShader.get()))
				&& SUCCEEDED(device->CreatePixelShader(ps->GetBufferPointer(), ps->GetBufferSize(), nullptr, &ssaoShader.get()))
				&& SUCCEEDED(device->CreatePixelShader(blur->GetBufferPointer(), blur->GetBufferSize(), nullptr, &blurShader.get()));

		D3D11_BUFFER_DESC bufDesc{};
		bufDesc.ByteWidth = (sizeof(SSAOConstants) + 15) & ~15;
		bufDesc.Usage = D3D11_USAGE_DYNAMIC;
		bufDesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
		bufDesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
		ok = ok && SUCCEEDED(device->CreateBuffer(&bufDesc, nullptr, &constants.get()));

		D3D11_BLEND_DESC blendDesc{};
		blendDesc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
		ok = ok && SUCCEEDED(device->CreateBlendState(&blendDesc, &noBlend.get()));
		// color *= ao, alpha untouched
		blendDesc.RenderTarget[0].BlendEnable = TRUE;
		blendDesc.RenderTarget[0].SrcBlend = D3D11_BLEND_ZERO;
		blendDesc.RenderTarget[0].DestBlend = D3D11_BLEND_SRC_COLOR;
		blendDesc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
		blendDesc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ZERO;
		blendDesc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ONE;
		blendDesc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
		blendDesc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_RED | D3D11_COLOR_WRITE_ENABLE_GREEN | D3D11_COLOR_WRITE_ENABLE_BLUE;
		ok = ok && SUCCEEDED(device->CreateBlendState(&blendDesc, &multiplyBlend.get()));

		D3D11_DEPTH_STENCIL_DESC dsDesc{};
		dsDesc.DepthFunc = D3D11_COMPARISON_ALWAYS;
		ok = ok && SUCCEEDED(device->CreateDepthStencilState(&dsDesc, &noDepth.get()));

		D3D11_RASTERIZER_DESC rsDesc{};
		rsDesc.FillMode = D3D11_FILL_SOLID;
		rsDesc.CullMode = D3D11_CULL_NONE;
		rsDesc.DepthClipEnable = TRUE;
		ok = ok && SUCCEEDED(device->CreateRasterizerState(&rsDesc, &rasterizer.get()));
		if (!ok)
		{
			WARN_LOG(RENDERER, "SSAO initialization failed");
			vertexShader.reset();
			shadersFailed = true;
			return false;
		}
	}
	if (aoTex && aoWidth >= width && aoHeight >= height)
		return true;
	aoView.reset();
	aoRenderTarget.reset();
	aoTex.reset();
	aoWidth = std::max(aoWidth, width);
	aoHeight = std::max(aoHeight, height);
	D3D11_TEXTURE2D_DESC desc{};
	desc.Width = aoWidth;
	desc.Height = aoHeight;
	desc.ArraySize = 1;
	desc.SampleDesc.Count = 1;
	desc.Usage = D3D11_USAGE_DEFAULT;
	desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
	desc.Format = DXGI_FORMAT_R8_UNORM;
	desc.MipLevels = 1;
	if (FAILED(device->CreateTexture2D(&desc, nullptr, &aoTex.get()))
			|| FAILED(device->CreateRenderTargetView(aoTex, nullptr, &aoRenderTarget.get()))
			|| FAILED(device->CreateShaderResourceView(aoTex, nullptr, &aoView.get())))
	{
		WARN_LOG(RENDERER, "SSAO texture creation failed");
		aoView.reset();
		aoRenderTarget.reset();
		aoTex.reset();
		aoWidth = aoHeight = 0;
		return false;
	}
	return true;
}

ID3D11ShaderResourceView *DX11SSAO::getDepthView(ID3D11Texture2D *depthTexture)
{
	if (depthTexture == lastDepthTexture && depthView)
		return depthView;
	depthView.reset();
	lastDepthTexture = depthTexture;
	D3D11_TEXTURE2D_DESC texDesc;
	depthTexture->GetDesc(&texDesc);
	if (!(texDesc.BindFlags & D3D11_BIND_SHADER_RESOURCE))
		return nullptr;
	D3D11_SHADER_RESOURCE_VIEW_DESC viewDesc{};
	viewDesc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
	viewDesc.Texture2D.MipLevels = 1;
	switch (texDesc.Format)
	{
	case DXGI_FORMAT_R32G8X24_TYPELESS:
		viewDesc.Format = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
		break;
	case DXGI_FORMAT_R24G8_TYPELESS:
		viewDesc.Format = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
		break;
	default:
		return nullptr;
	}
	device->CreateShaderResourceView(depthTexture, &viewDesc, &depthView.get());
	return depthView;
}

void DX11SSAO::apply(ID3D11Texture2D *depthTexture)
{
	// Keep the UAVs bound (per-pixel renderer a-buffers)
	auto setTargets = [this](ID3D11RenderTargetView *rtv, ID3D11DepthStencilView *dsv) {
		deviceContext->OMSetRenderTargetsAndUnorderedAccessViews(1, &rtv, dsv, 0, D3D11_KEEP_UNORDERED_ACCESS_VIEWS, nullptr, nullptr);
	};
	ComPtr<ID3D11RenderTargetView> rtv;
	ComPtr<ID3D11DepthStencilView> dsv;
	deviceContext->OMGetRenderTargets(1, &rtv.get(), &dsv.get());
	if (!rtv)
		return;
	ComPtr<ID3D11Texture2D> boundDepth;
	if (depthTexture == nullptr)
	{
		if (!dsv)
			return;
		ComPtr<ID3D11Resource> res;
		dsv->GetResource(&res.get());
		if (!res || FAILED(res->QueryInterface(IID_PPV_ARGS(&boundDepth.get()))))
			return;
		depthTexture = boundDepth;
	}
	D3D11_VIEWPORT vp;
	UINT vpCount = 1;
	deviceContext->RSGetViewports(&vpCount, &vp);
	if (vpCount != 1 || vp.Width < 1.f || vp.Height < 1.f)
		return;

	// Tuned empirically on Virtua Tennis match and close-up scenes (radius in game world units).
	// The fov only skews the reconstructed normals slightly, so a fixed guess is used.
	constexpr float tanHalfFov = 0.45f;
	constexpr float radius = 30.f;
	constexpr float intensity = 2.f;
	constexpr float bias = 0.2f;
	// The occlusion pass runs at about 1080p whatever the output resolution: the sample radius
	// grows with the resolution and at 4K+ the scattered depth reads get very expensive
	const float scale = std::max(1.f, std::floor(vp.Height / 1080.f + 0.5f));
	const UINT aoW = (UINT)std::ceil(vp.Width / scale);
	const UINT aoH = (UINT)std::ceil(vp.Height / scale);
	if (!createResources(aoW, aoH))
		return;
	ID3D11ShaderResourceView *depthSrv = getDepthView(depthTexture);
	if (depthSrv == nullptr)
		return;

	// Save the state that is changed
	ComPtr<ID3D11BlendState> savedBlend;
	float savedBlendFactor[4];
	UINT savedSampleMask;
	deviceContext->OMGetBlendState(&savedBlend.get(), savedBlendFactor, &savedSampleMask);
	ComPtr<ID3D11DepthStencilState> savedDepth;
	UINT savedStencilRef;
	deviceContext->OMGetDepthStencilState(&savedDepth.get(), &savedStencilRef);
	ComPtr<ID3D11RasterizerState> savedRaster;
	deviceContext->RSGetState(&savedRaster.get());
	ComPtr<ID3D11InputLayout> savedLayout;
	deviceContext->IAGetInputLayout(&savedLayout.get());
	D3D11_PRIMITIVE_TOPOLOGY savedTopology;
	deviceContext->IAGetPrimitiveTopology(&savedTopology);
	ComPtr<ID3D11VertexShader> savedVS;
	deviceContext->VSGetShader(&savedVS.get(), nullptr, nullptr);
	ComPtr<ID3D11PixelShader> savedPS;
	deviceContext->PSGetShader(&savedPS.get(), nullptr, nullptr);
	ComPtr<ID3D11ShaderResourceView> savedSrv0, savedSrv1;
	deviceContext->PSGetShaderResources(0, 1, &savedSrv0.get());
	deviceContext->PSGetShaderResources(1, 1, &savedSrv1.get());
	ComPtr<ID3D11Buffer> savedCB;
	deviceContext->PSGetConstantBuffers(3, 1, &savedCB.get());

	SSAOConstants c;
	c.invViewport[0] = 1.f / vp.Width;
	c.invViewport[1] = 1.f / vp.Height;
	c.projScale[0] = tanHalfFov * vp.Width / vp.Height;
	c.projScale[1] = tanHalfFov;
	c.radius = radius;
	c.intensity = intensity;
	c.focalPx = 0.5f * vp.Height / tanHalfFov;
	c.bias = bias;
	c.scale = scale;
	D3D11_MAPPED_SUBRESOURCE mapped;
	if (SUCCEEDED(deviceContext->Map(constants, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)))
	{
		memcpy(mapped.pData, &c, sizeof(c));
		deviceContext->Unmap(constants, 0);
	}

	ID3D11ShaderResourceView * const nullViews[2] {};
	deviceContext->PSSetShaderResources(0, 2, nullViews);
	deviceContext->OMSetDepthStencilState(noDepth, 0);
	deviceContext->RSSetState(rasterizer);
	deviceContext->IASetInputLayout(nullptr);
	deviceContext->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
	deviceContext->VSSetShader(vertexShader, nullptr, 0);
	deviceContext->PSSetConstantBuffers(3, 1, &constants.get());

	// Pass 1: raw occlusion at reduced resolution. The depth buffer can't be bound while sampled.
	D3D11_VIEWPORT aoVp = vp;
	aoVp.TopLeftX = aoVp.TopLeftY = 0.f;
	aoVp.Width = (float)aoW;
	aoVp.Height = (float)aoH;
	deviceContext->RSSetViewports(1, &aoVp);
	setTargets(aoRenderTarget, nullptr);
	deviceContext->OMSetBlendState(noBlend, nullptr, 0xffffffff);
	deviceContext->PSSetShaderResources(0, 1, &depthSrv);
	deviceContext->PSSetShader(ssaoShader, nullptr, 0);
	deviceContext->Draw(4, 0);

	// Pass 2: depth-aware blur and upsample, color *= ao
	deviceContext->RSSetViewports(1, &vp);
	setTargets(rtv, nullptr);
	deviceContext->OMSetBlendState(multiplyBlend, nullptr, 0xffffffff);
	ID3D11ShaderResourceView *srvs[2] { depthSrv, aoView.get() };
	deviceContext->PSSetShaderResources(0, 2, srvs);
	deviceContext->PSSetShader(blurShader, nullptr, 0);
	deviceContext->Draw(4, 0);

	// Restore
	deviceContext->PSSetShaderResources(0, 2, nullViews);
	setTargets(rtv, dsv);
	deviceContext->PSSetShaderResources(0, 1, &savedSrv0.get());
	deviceContext->PSSetShaderResources(1, 1, &savedSrv1.get());
	deviceContext->PSSetConstantBuffers(3, 1, &savedCB.get());
	deviceContext->PSSetShader(savedPS, nullptr, 0);
	deviceContext->VSSetShader(savedVS, nullptr, 0);
	deviceContext->IASetPrimitiveTopology(savedTopology);
	deviceContext->IASetInputLayout(savedLayout);
	deviceContext->RSSetState(savedRaster);
	deviceContext->OMSetDepthStencilState(savedDepth, savedStencilRef);
	deviceContext->OMSetBlendState(savedBlend, savedBlendFactor, savedSampleMask);
}
