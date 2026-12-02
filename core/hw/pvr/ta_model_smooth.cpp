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
//
// Smoother 3D models, tessellated once per model with the model's own normals.
//
// Virtua Tennis 1 and 2 draw their models (players, rackets, props) with the Sega NAOMI 3D library:
// a model is a 24-byte header followed by meshes (PCW/ISP/TSP/TCW, bounding sphere, texture,
// colours, byte size at +0x4C) whose triangle strips hold 32-byte vertices (position, unit normal,
// UV; the lowest bit of x is set) or 8-byte references to an earlier vertex (x even, then a byte
// offset). The library transforms them with XMTRX, which maps model space to (w, x*w, y*w) of the
// 640x480 frame, lights them and sends one TA strip per model strip.
//
// The first time a model is drawn, its strips are turned into curved PN triangles (Vlachos et al.)
// built from the real normals: vertices are welded by position across all meshes, an edge is
// curved when it joins two triangles that have the same normals at both its ends (else it is a
// crease or an open edge and stays straight), and an n x n grid of points is evaluated per triangle, in model space. That
// cache is kept for the model's address (rebuilt if the data there changes).
// Every frame, each TA strip of a cached draw call is recognised by its first and last vertices
// (the model's own vertices projected with that call's XMTRX) and replaced by the grid, projected
// with the same matrix. Colours and texture coordinates are interpolated from the game's own
// vertices, so lighting and textures are unchanged; only the shape gets rounder.
//
#include "ta_model_smooth.h"
#include "ta_ctx.h"
#include "hw/sh4/sh4_mem.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace
{
struct V3
{
	float x, y, z;
	V3 operator+(const V3& o) const { return { x + o.x, y + o.y, z + o.z }; }
	V3 operator-(const V3& o) const { return { x - o.x, y - o.y, z - o.z }; }
	V3 operator*(float s) const { return { x * s, y * s, z * s }; }
	float dot(const V3& o) const { return x * o.x + y * o.y + z * o.z; }
};

u32 rd32(u32 addr)
{
	u32 v;
	memcpy(&v, &mem_b[addr & RAM_MASK], 4);
	return v;
}

struct RawVertex
{
	V3 p, n;
};

struct RawStrip
{
	std::vector<RawVertex> v;
};

// Walks the model's meshes and strips. Returns false if the data doesn't look like a model.
bool parseModel(u32 addr, std::vector<RawStrip> *strips, u32 *endAddr)
{
	if ((addr & RAM_MASK) + 24 >= RAM_SIZE)
		return false;
	const u32 flags = rd32(addr);
	if (flags > 1)
		return false;
	u32 a = addr + 24;
	int meshes = 0;
	while (meshes < 256)
	{
		const u32 pcw = rd32(a);
		if ((pcw >> 29) != 4)	// end of the model (or a special library entry)
			break;
		const u32 size = rd32(a + 0x4C);
		if (size > 0x100000 || (a & RAM_MASK) + 0x50 + size >= RAM_SIZE)
			return false;
		u32 s = a + 0x50;
		const u32 end = s + size;
		while (s < end)
		{
			const u32 count = rd32(s + 4);
			if (count == 0 || count > 4096)
				return false;
			s += 8;
			RawStrip strip;
			for (u32 i = 0; i < count; i++)
			{
				u32 rec = s;
				if (rd32(s) & 1)
					s += 32;
				else
				{
					rec = s + 8 + rd32(s + 4);
					s += 8;
					if (rec >= s || !(rd32(rec) & 1))
						return false;
				}
				if (strips != nullptr)
				{
					float f[6];
					memcpy(f, &mem_b[rec & RAM_MASK], sizeof(f));
					strip.v.push_back({ { f[0], f[1], f[2] }, { f[3], f[4], f[5] } });
				}
			}
			if (strips != nullptr)
				strips->push_back(std::move(strip));
		}
		a = end;
		meshes++;
	}
	if (endAddr != nullptr)
		*endAddr = a;
	return meshes > 0;
}

struct PosKey
{
	u32 x, y, z;
	bool operator==(const PosKey& o) const { return x == o.x && y == o.y && z == o.z; }
};
struct PosKeyHash
{
	size_t operator()(const PosKey& k) const { return (size_t)k.x * 73856093u ^ (size_t)k.y * 19349663u ^ (size_t)k.z * 83492791u; }
};

inline int gridIndex(int n, int r, int c) {
	return r * (n + 1) - r * (r - 1) / 2 + c;
}
}

u64 modelSmoothHash(u32 addr)
{
	// geometry only (strip structure, positions and normals): the game rewrites other parts of its
	// models (mesh parameters, colours, texture coordinates) while they are in use
	if ((addr & RAM_MASK) + 24 >= RAM_SIZE || rd32(addr) > 1)
		return 0;
	u64 h = 1469598103934665603ull;
	auto mix = [&h](u32 v) { h = (h ^ v) * 1099511628211ull; };
	u32 a = addr + 24;
	int meshes = 0;
	for (; meshes < 256 && (rd32(a) >> 29) == 4; meshes++)
	{
		const u32 size = rd32(a + 0x4C);
		if (size > 0x100000 || (a & RAM_MASK) + 0x50 + size >= RAM_SIZE)
			return 0;
		u32 s = a + 0x50;
		const u32 end = s + size;
		while (s < end)
		{
			const u32 count = rd32(s + 4);
			if (count == 0 || count > 4096)
				return 0;
			mix(count);
			s += 8;
			for (u32 i = 0; i < count; i++)
			{
				if (rd32(s) & 1)
				{
					for (int k = 0; k < 6; k++)
						mix(rd32(s + 4 * k));
					s += 32;
				}
				else
				{
					mix(rd32(s + 4));
					s += 8;
				}
			}
		}
		a = end;
	}
	return meshes > 0 ? h : 0;
}

namespace
{
// PN triangle grid of one triangle (corners in drawing orientation). smooth: bit e set if the edge
// from corner e to corner e + 1 is curved
void evalTriangle(const V3 P[3], const V3 N[3], u32 smooth, int n, float *out)
{
	auto ctrl = [&](int i, int j, bool curved) {
		const V3 lin = (P[i] * 2.f + P[j]) * (1.f / 3.f);
		const V3 e = P[j] - P[i];
		const float len = std::sqrt(e.dot(e));
		// (the steepness test only depends on the edge and its end normals, so both triangles of
		// a curved edge agree on it)
		if (!curved || len <= 0.f || std::fabs(e.dot(N[i])) > 0.75f * len)
			return lin;
		return lin - N[i] * (e.dot(N[i]) / 3.f);
	};
	const V3 b210 = ctrl(0, 1, smooth & 1), b120 = ctrl(1, 0, smooth & 1);
	const V3 b021 = ctrl(1, 2, smooth & 2), b012 = ctrl(2, 1, smooth & 2);
	const V3 b102 = ctrl(2, 0, smooth & 4), b201 = ctrl(0, 2, smooth & 4);
	const V3 E = (b210 + b120 + b021 + b012 + b102 + b201) * (1.f / 6.f);
	const V3 Vc = (P[0] + P[1] + P[2]) * (1.f / 3.f);
	const V3 b111 = E + (E - Vc) * 0.5f;
	for (int r = 0; r <= n; r++)
		for (int c = 0; c <= n - r; c++)
		{
			const float w = (float)r / n, v = (float)c / n, u = 1.f - v - w;	// weights of P0, P1, P2
			const V3 p = P[0] * (u * u * u) + P[1] * (v * v * v) + P[2] * (w * w * w)
					+ b210 * (3 * u * u * v) + b120 * (3 * u * v * v)
					+ b201 * (3 * u * u * w) + b021 * (3 * v * v * w)
					+ b102 * (3 * u * w * w) + b012 * (3 * v * w * w)
					+ b111 * (6 * u * v * w);
			*out++ = p.x;
			*out++ = p.y;
			*out++ = p.z;
		}
}

// corners of strip triangle k in drawing orientation (odd triangles are reversed)
inline void triCorners(u32 k, u32& i0, u32& i1, u32& i2)
{
	i0 = (k & 1) ? k + 1 : k;
	i1 = (k & 1) ? k : k + 1;
	i2 = k + 2;
}

V3 at(const std::vector<float>& v, u32 i) {
	return { v[i * 3], v[i * 3 + 1], v[i * 3 + 2] };
}
}

std::shared_ptr<const ModelSmoothCache> modelSmoothBuild(u32 addr, int level, const ModelSmoothCache *previous)
{
	std::vector<RawStrip> raw;
	if (!parseModel(addr, &raw, nullptr))
		return nullptr;
	const int n = level;
	const int gridFloats = (n + 1) * (n + 2) / 2 * 3;

	// Same model with some vertices moved (every frame the game rewrites the vertices where a body
	// part meets the next one): keep the welding and the curved edges, re-evaluate the triangles
	// that use a moved vertex
	bool same = previous != nullptr && previous->level == level && previous->strips.size() == raw.size();
	for (size_t s = 0; same && s < raw.size(); s++)
		same = previous->strips[s].count == raw[s].v.size();
	if (same)
	{
		auto cache = std::make_shared<ModelSmoothCache>(*previous);
		std::vector<u8> moved;
		for (size_t s = 0; s < raw.size(); s++)
		{
			ModelSmoothCache::Strip& strip = cache->strips[s];
			moved.assign(strip.count, 0);
			bool any = false;
			for (u32 i = 0; i < strip.count; i++)
			{
				const RawVertex& rv = raw[s].v[i];
				const float f[6] { rv.p.x, rv.p.y, rv.p.z, rv.n.x, rv.n.y, rv.n.z };
				if (memcmp(f, &strip.corners[i * 3], 12) != 0 || memcmp(f + 3, &strip.normals[i * 3], 12) != 0)
				{
					memcpy(&strip.corners[i * 3], f, 12);
					memcpy(&strip.normals[i * 3], f + 3, 12);
					moved[i] = 1;
					any = true;
				}
			}
			if (!any)
				continue;
			for (u32 k = 0; k + 2 < strip.count; k++)
			{
				if (strip.triGrid[k] < 0 || !(moved[k] || moved[k + 1] || moved[k + 2]))
					continue;
				u32 i[3];
				triCorners(k, i[0], i[1], i[2]);
				const V3 P[3] { at(strip.corners, i[0]), at(strip.corners, i[1]), at(strip.corners, i[2]) };
				const V3 N[3] { at(strip.normals, i[0]), at(strip.normals, i[1]), at(strip.normals, i[2]) };
				evalTriangle(P, N, strip.triSmooth[k], n, &strip.grid[strip.triGrid[k]]);
				cache->refreshedTriangles++;
			}
		}
		cache->refreshes++;
		return cache;
	}

	auto cache = std::make_shared<ModelSmoothCache>();
	cache->level = level;
	// weld by position, over all the model's meshes
	std::unordered_map<PosKey, u32, PosKeyHash> ids;
	auto idOf = [&](const V3& p) {
		PosKey k;
		memcpy(&k.x, &p.x, 4); memcpy(&k.y, &p.y, 4); memcpy(&k.z, &p.z, 4);
		return ids.emplace(k, (u32)ids.size()).first->second;
	};
	struct Tri { u32 id[3]; const RawVertex *v[3]; bool valid; };
	std::vector<std::vector<Tri>> tris(raw.size());
	struct EdgeUse { const V3 *na, *nb; };	// normals at the lower and higher id
	std::unordered_map<u64, std::vector<EdgeUse>> edges;
	auto edgeKey = [](u32 a, u32 b) { return a < b ? ((u64)a << 32 | b) : ((u64)b << 32 | a); };
	for (size_t s = 0; s < raw.size(); s++)
	{
		const auto& v = raw[s].v;
		for (u32 k = 0; k + 2 < v.size(); k++)
		{
			u32 i0, i1, i2;
			triCorners(k, i0, i1, i2);
			Tri t { { idOf(v[i0].p), idOf(v[i1].p), idOf(v[i2].p) }, { &v[i0], &v[i1], &v[i2] }, true };
			t.valid = t.id[0] != t.id[1] && t.id[1] != t.id[2] && t.id[0] != t.id[2];
			if (t.valid)
				for (int e = 0; e < 3; e++)
				{
					const int a = e, b = (e + 1) % 3;
					const bool swap = t.id[a] > t.id[b];
					edges[edgeKey(t.id[a], t.id[b])].push_back(swap ? EdgeUse { &t.v[b]->n, &t.v[a]->n } : EdgeUse { &t.v[a]->n, &t.v[b]->n });
				}
			tris[s].push_back(t);
		}
	}
	// an edge is curved if it joins two triangles that agree on the normals at both its ends.
	// Open edges stay straight: they meet other body parts, drawn as separate models.
	std::unordered_map<u64, bool> smooth;
	for (const auto& [key, uses] : edges)
	{
		bool ok = uses.size() == 2;
		for (const EdgeUse& u : uses)
			ok = ok && u.na->dot(*uses[0].na) > 0.9995f && u.nb->dot(*uses[0].nb) > 0.9995f;
		smooth[key] = ok;
		if (ok)
			cache->smoothEdges++;
		else
			cache->creaseEdges++;
	}

	for (size_t s = 0; s < raw.size(); s++)
	{
		ModelSmoothCache::Strip strip;
		strip.count = (u32)raw[s].v.size();
		for (const RawVertex& rv : raw[s].v)
		{
			strip.corners.insert(strip.corners.end(), { rv.p.x, rv.p.y, rv.p.z });
			strip.normals.insert(strip.normals.end(), { rv.n.x, rv.n.y, rv.n.z });
		}
		for (const Tri& t : tris[s])
		{
			if (!t.valid)
			{
				strip.triGrid.push_back(-1);
				strip.triSmooth.push_back(0);
				continue;
			}
			u32 bits = 0;
			for (int e = 0; e < 3; e++)
				if (smooth[edgeKey(t.id[e], t.id[(e + 1) % 3])])
					bits |= 1 << e;
			strip.triSmooth.push_back(bits);
			strip.triGrid.push_back((s32)strip.grid.size());
			strip.grid.resize(strip.grid.size() + gridFloats);
			const V3 P[3] { t.v[0]->p, t.v[1]->p, t.v[2]->p };
			const V3 N[3] { t.v[0]->n, t.v[1]->n, t.v[2]->n };
			evalTriangle(P, N, bits, n, &strip.grid[strip.triGrid.back()]);
		}
		cache->strips.push_back(std::move(strip));
	}
	return cache;
}

namespace
{
struct Projected
{
	float x, y, z;
	bool ok;
};
inline Projected project(const float *m, float x, float y, float z)
{
	const float w = m[0] * x + m[4] * y + m[8] * z + m[12];
	if (!(w > 1e-4f))
		return { 0, 0, 0, false };
	const float iw = 1.f / w;
	return { (m[1] * x + m[5] * y + m[9] * z + m[13]) * iw, (m[2] * x + m[6] * y + m[10] * z + m[14]) * iw, iw, true };
}

inline u64 cellKey(float x, float y)
{
	return (u64)(u32)(s32)std::floor(x * 2.f) << 32 | (u32)(s32)std::floor(y * 2.f);
}

bool close(const Vertex& v, const Projected& p)
{
	return p.ok && std::fabs(v.x - p.x) < 0.05f && std::fabs(v.y - p.y) < 0.05f && std::fabs(v.z - p.z) <= 1e-3f * std::fabs(v.z);
}

Vertex lerp3(const Vertex& a, const Vertex& b, const Vertex& c, float wa, float wb, float wc)
{
	// (weights are in [0, 1] and sum to 1: no clamping needed)
	Vertex o = a;
	for (int i = 0; i < 4; i++)
	{
		o.col[i] = (u8)(a.col[i] * wa + b.col[i] * wb + c.col[i] * wc + 0.5f);
		o.spc[i] = (u8)(a.spc[i] * wa + b.spc[i] * wb + c.spc[i] * wc + 0.5f);
	}
	o.u = a.u * wa + b.u * wb + c.u * wc;
	o.v = a.v * wa + b.v * wb + c.v * wc;
	return o;
}

// Appends a triangle grid (rows of strips, see gridIndex) keeping every sub-triangle's orientation
void emitGrid(std::vector<Vertex>& out, const Vertex *grid, int n, u32 stripStart)
{
	for (int r = 0; r < n; r++)
	{
		const int m = n - r;
		// row: b0 b0 t0 b1 t1 ... t(m-1) b(m), starting at an even position of the strip
		if (out.size() > stripStart)
		{
			const Vertex last = out.back();
			out.push_back(last);
			out.push_back(grid[gridIndex(n, r, 0)]);
			if ((out.size() - stripStart) & 1)
				out.push_back(grid[gridIndex(n, r, 0)]);
		}
		out.push_back(grid[gridIndex(n, r, 0)]);
		out.push_back(grid[gridIndex(n, r, 0)]);
		for (int k = 0; k < m; k++)
		{
			out.push_back(grid[gridIndex(n, r + 1, k)]);
			out.push_back(grid[gridIndex(n, r, k + 1)]);
		}
	}
}
}

namespace
{
// first vertex of every strip of every draw call of the list, on screen
struct Candidate { u32 draw, strip; };
std::unordered_map<u64, std::vector<Candidate>> byCell;
}

void modelSmoothBegin(const std::vector<ModelSmoothDraw>& draws)
{
	for (auto& [key, list] : byCell)
		list.clear();
	for (u32 d = 0; d < draws.size(); d++)
	{
		const ModelSmoothCache& model = *draws[d].model;
		for (u32 s = 0; s < model.strips.size(); s++)
		{
			const float *c = model.strips[s].corners.data();
			const Projected p = project(draws[d].m, c[0], c[1], c[2]);
			if (p.ok)
				byCell[cellKey(p.x, p.y)].push_back({ d, s });
		}
	}
	if (byCell.size() > 65536)
		byCell.clear();
}

void modelSmoothApply(rend_context& ctx, const std::vector<ModelSmoothDraw>& draws,
		std::vector<PolyParam>& polys, int first, int end)
{
	if (draws.empty() || first >= end)
		return;
	// VNBA_MODEL_SMOOTH_STATS=1: time and matched strips, logged every 120 calls
	static const bool stats = getenv("VNBA_MODEL_SMOOTH_STATS") != nullptr;
	static double totalMs;
	static u64 totalStrips, matchedStrips, addedVerts, applyCalls, missCount, missCorner;
	const auto t0 = std::chrono::steady_clock::now();
	const size_t vertsBefore = ctx.verts.size();
	u32 matched = 0;
	std::vector<Vertex> grid;
	std::vector<Vertex> out;
	for (int i = first; i < end; i++)
	{
		PolyParam& pp = polys[i];
		if (pp.count < 3)
			continue;
		const Vertex v0 = ctx.verts[pp.first];
		const Vertex vl = ctx.verts[pp.first + pp.count - 1];
		const Candidate *found = nullptr;
		const u64 cell = cellKey(v0.x, v0.y);
		for (int dx = -1; dx <= 1 && found == nullptr; dx++)
			for (int dy = -1; dy <= 1 && found == nullptr; dy++)
			{
				const u64 key = (u64)(u32)((s32)(cell >> 32) + dx) << 32 | (u32)((s32)(u32)cell + dy);
				auto it = byCell.find(key);
				if (it == byCell.end() || it->second.empty())
					continue;
				for (const Candidate& cand : it->second)
				{
					const ModelSmoothCache::Strip& s = draws[cand.draw].model->strips[cand.strip];
					if (s.count != pp.count)
					{
						missCount++;
						continue;
					}
					const float *c = s.corners.data();
					const float *cl = c + 3 * (s.count - 1);
					if (close(v0, project(draws[cand.draw].m, c[0], c[1], c[2]))
							&& close(vl, project(draws[cand.draw].m, cl[0], cl[1], cl[2])))
					{
						found = &cand;
						break;
					}
					missCorner++;
				}
			}
		if (found == nullptr)
			continue;
		const ModelSmoothCache& model = *draws[found->draw].model;
		const ModelSmoothCache::Strip& s = model.strips[found->strip];
		const float *m = draws[found->draw].m;
		const int n = model.level;
		const int gridSize = (n + 1) * (n + 2) / 2;
		out.clear();
		for (u32 k = 0; k + 2 < s.count; k++)
		{
			if (s.triGrid[k] < 0)
				continue;
			const float *g = &s.grid[s.triGrid[k]];
			u32 i0, i1, i2;
			triCorners(k, i0, i1, i2);
			const Vertex& A = ctx.verts[pp.first + i0];
			const Vertex& B = ctx.verts[pp.first + i1];
			const Vertex& C = ctx.verts[pp.first + i2];
			grid.resize(gridSize);
			bool ok = true;
			for (int r = 0; r <= n && ok; r++)
				for (int c = 0; c <= n - r; c++)
				{
					const int gi = gridIndex(n, r, c);
					const float w = (float)r / n, v = (float)c / n, u = 1.f - v - w;
					const Projected p = project(m, g[gi * 3], g[gi * 3 + 1], g[gi * 3 + 2]);
					if (!p.ok)
					{
						ok = false;
						break;
					}
					grid[gi] = lerp3(A, B, C, u, v, w);
					grid[gi].x = p.x;
					grid[gi].y = p.y;
					grid[gi].z = p.z;
				}
			if (ok)
				emitGrid(out, grid.data(), n, 0);
			else
			{
				// behind the camera: the original triangle
				Vertex tri[3] { A, B, C };
				emitGrid(out, tri, 1, 0);
			}
		}
		if (out.empty())
			continue;
		pp.first = (u32)ctx.verts.size();
		pp.count = (u32)out.size();
		ctx.verts.insert(ctx.verts.end(), out.begin(), out.end());
		matched++;
	}
	if (stats)
	{
		totalMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		totalStrips += end - first;
		matchedStrips += matched;
		addedVerts += ctx.verts.size() - vertsBefore;
		if (++applyCalls % 120 == 0)
		{
			NOTICE_LOG(RENDERER, "Smooth models: %.3f ms per call, strips %.0f, matched %.0f, verts added %.0f, draws %zu, misses: count %.0f corner %.0f",
					totalMs / 120, totalStrips / 120.0, matchedStrips / 120.0, addedVerts / 120.0, draws.size(), missCount / 120.0, missCorner / 120.0);
			missCount = missCorner = 0;
			totalMs = 0;
			totalStrips = matchedStrips = addedVerts = 0;
		}
	}
}
