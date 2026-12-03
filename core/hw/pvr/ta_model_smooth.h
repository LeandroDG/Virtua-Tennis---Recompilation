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
// Smoother 3D models built once per model (see ta_model_smooth.cpp)
#pragma once
#include "types.h"
#include <memory>
#include <vector>

struct rend_context;
struct PolyParam;
struct Vertex;

// One model of the game's 3D library, tessellated once in model space
struct ModelSmoothCache
{
	// where a decal grid point sits on the opaque surface: triangle tri of strip strip, barycentrics
	struct Attach
	{
		u32 strip, tri;
		float u, v, w;
	};
	struct Strip
	{
		u32 count = 0;				// vertices of the original strip
		bool translucent = false;
		bool overlay = false;		// translucent or punch-through
		bool decal = false;			// an overlay lying on the opaque surface: follows it
		bool keepFlat = false;		// no usable normals (a pre-lit part): left as it is
		std::vector<Attach> attach;	// decals: per grid point
		std::vector<u32> cluster;	// per vertex: its normal cluster (averaged normals)
		std::vector<float> corners;	// original positions (count x 3)
		std::vector<float> normals;	// original normals (count x 3)
		std::vector<float> grid;	// grid points (x3) of the valid triangles
		std::vector<s32> triGrid;	// per triangle: its first grid float, -1 for degenerate triangles
		std::vector<u8> triSmooth;	// per triangle: curved edges (bit e: corner e to e + 1)
		std::vector<u8> triOpen;	// per triangle: open edges (not shared within the model)
		std::vector<s32> triPartner;	// per triangle and curved edge: the strip of the other triangle
	};
	std::vector<Strip> strips;		// all strips of all meshes, in drawing order
	int level = 1;
	u32 clusterCount = 0;
	bool tooCurved = false;		// curves too much for its thickness: drawn as it is
};

// One draw call of a model: the model and the game's matrix (XMTRX: model space to (w, x*w, y*w))
struct ModelSmoothDraw
{
	std::shared_ptr<const ModelSmoothCache> model;
	float m[16];
};

// colours and UVs of a point of triangle abc with barycentric weights wa + wb + wc = 1
Vertex lerpVertex(const Vertex& a, const Vertex& b, const Vertex& c, float wa, float wb, float wc);

// Index of point (row r, column c; r + c <= n) in the grid of a triangle split n times
inline int gridIndex(int n, int r, int c) {
	return r * (n + 1) - r * (r - 1) / 2 + c;
}

// Builds the cache of the NAOMI library model at guest address addr, nullptr if not a supported model.
// previous: the cache built for the same address, updated if only vertices moved.
std::shared_ptr<const ModelSmoothCache> modelSmoothBuild(u32 addr, int level, const ModelSmoothCache *previous = nullptr);
// Hash of the model's data, to detect a different model loaded at the same address
u64 modelSmoothHash(u32 addr);

// Render thread, once per TA list: the list's draw calls
void modelSmoothBegin(const std::vector<ModelSmoothDraw>& draws);
// Render thread, before the index is built: replaces the strips drawn by these calls with the
// tessellated models, in the given poly lists (ranges [firsts, ends)) of one render pass
void modelSmoothApply(rend_context& ctx, const std::vector<ModelSmoothDraw>& draws,
		std::vector<PolyParam> *const lists[], const int firsts[], const int ends[], int listCount);
