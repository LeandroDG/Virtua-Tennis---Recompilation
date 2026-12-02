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
#include "types.h"
#include <d3d11.h>
#include <d3dcompiler.h>
#include "windows/comptr.h"

// Screen-space ambient occlusion (rend.SSAO), shared by the DX11 renderers.
// The PVR only gives screen x/y and 1/w per vertex, so view-space positions are rebuilt from the
// depth buffer (log2-encoded 1/w, as written by all the renderers) and an assumed fov.
class DX11SSAO
{
public:
	void init(const ComPtr<ID3D11Device>& device, const ComPtr<ID3D11DeviceContext>& deviceContext, pD3DCompile compiler);
	void term();

	// Multiplies the occlusion onto the bound render target, computed from the given depth texture
	// (or from the bound depth-stencil buffer if null). The current viewport is the render area.
	// To be called after the opaque geometry and before the translucent one. Restores all the
	// pipeline state it changes.
	void apply(ID3D11Texture2D *depthTexture = nullptr);

private:
	bool createResources(UINT width, UINT height);
	ID3D11ShaderResourceView *getDepthView(ID3D11Texture2D *depthTexture);

	ComPtr<ID3D11Device> device;
	ComPtr<ID3D11DeviceContext> deviceContext;
	pD3DCompile compiler = nullptr;
	bool shadersFailed = false;
	ComPtr<ID3D11VertexShader> vertexShader;
	ComPtr<ID3D11PixelShader> ssaoShader;
	ComPtr<ID3D11PixelShader> blurShader;
	ComPtr<ID3D11Buffer> constants;
	ComPtr<ID3D11BlendState> noBlend;
	ComPtr<ID3D11BlendState> multiplyBlend;
	ComPtr<ID3D11DepthStencilState> noDepth;
	ComPtr<ID3D11RasterizerState> rasterizer;
	ComPtr<ID3D11Texture2D> aoTex;
	ComPtr<ID3D11RenderTargetView> aoRenderTarget;
	ComPtr<ID3D11ShaderResourceView> aoView;
	UINT aoWidth = 0;
	UINT aoHeight = 0;
	ID3D11Texture2D *lastDepthTexture = nullptr;
	ComPtr<ID3D11ShaderResourceView> depthView;
};
