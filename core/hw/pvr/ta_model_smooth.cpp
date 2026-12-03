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
// colours, byte size at +0x4C) whose triangle strips (or triangle lists: strip header bit 3) hold
// 32-byte vertices (position, unit normal,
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
#include <unordered_set>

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
	bool translucent = false;
	bool overlay = false;	// translucent or punch-through: may be a decal
	bool noNormals = false;	// some vertex has no usable normal (see parseModel)
};

// at most this many vertices per model (the biggest stadium models have ~10000)
constexpr u32 MaxModelVertices = 1 << 17;

// A vertex record (32 bytes) that lies inside RAM, at or after the model's start
inline bool recordOk(u32 rec, u32 model) {
	return (rec & 3) == 0 && rec >= model && (rec & RAM_MASK) + 32 <= RAM_SIZE;
}

// Walks the model's meshes and strips. Returns false if the data doesn't look like a model.
bool parseModel(u32 addr, std::vector<RawStrip> *strips, u32 *endAddr)
{
	if ((addr & 3) != 0 || (addr & RAM_MASK) + 24 >= RAM_SIZE)
		return false;
	const u32 flags = rd32(addr);
	if (flags > 1)
		return false;
	u32 a = addr + 24;
	int meshes = 0;
	u32 vertices = 0;
	while (meshes < 256)
	{
		if ((a & RAM_MASK) + 0x50 >= RAM_SIZE)
			return false;
		const u32 pcw = rd32(a);
		if ((pcw >> 29) != 4)	// end of the model (or a special library entry)
			break;
		const u32 size = rd32(a + 0x4C);
		if (size > 0x100000 || (size & 3) != 0 || (a & RAM_MASK) + 0x50 + size >= RAM_SIZE)
			return false;
		u32 s = a + 0x50;
		const u32 end = s + size;
		while (s < end)
		{
			// header bit 3: a list of separate triangles (count = triangles), each sent to the TA
			// as its own 3-vertex strip; otherwise one strip of count vertices
			if (s + 8 > end)
				return false;
			const bool triList = rd32(s) & 8;
			const u32 count = rd32(s + 4) * (triList ? 3 : 1);
			if (count == 0 || count > 3 * 4096 || (vertices += count) > MaxModelVertices)
				return false;
			s += 8;
			RawStrip strip;
			strip.translucent = ((pcw >> 24) & 7) == ListType_Translucent;
			strip.overlay = strip.translucent || ((pcw >> 24) & 7) == ListType_Punch_Through;
			// the mesh's colour type says how the library draws it: intensity (2, 3) is lit from the
			// vertex normals; packed or floating colour (0, 1) is pre-lit, and the record keeps the
			// vertex colour where the normal would be (VT2's mouth insides, most VT1 scenery)
			strip.noNormals = ((pcw >> 4) & 3) < 2;
			for (u32 i = 0; i < count; i++)
			{
				if (triList && i > 0 && i % 3 == 0 && strips != nullptr)
				{
					RawStrip next;
					next.translucent = strip.translucent;
					next.overlay = strip.overlay;
					next.noNormals = ((pcw >> 4) & 3) < 2;
					strips->push_back(std::move(strip));
					strip = std::move(next);
				}
				if (s + 8 > end)
					return false;
				u32 rec = s;
				if (rd32(s) & 1)
				{
					s += 32;
					if (s > end)
						return false;
				}
				else
				{
					rec = s + 8 + rd32(s + 4);
					s += 8;
					if (rec >= s || !recordOk(rec, addr) || !(rd32(rec) & 1))
						return false;
				}
				if (strips != nullptr)
				{
					float f[6];
					memcpy(f, &mem_b[rec & RAM_MASK], sizeof(f));
					// (and a lit mesh may still have a few unusable normals: one VT1 mesh has zeros)
					V3 n { f[3], f[4], f[5] };
					const float len2 = n.dot(n);
					if (strip.noNormals || !(len2 > 0.25f && len2 < 4.f))
					{
						n = { 0.f, 0.f, 0.f };
						strip.noNormals = true;
					}
					strip.v.push_back({ { f[0], f[1], f[2] }, n });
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
	// (same walk and checks as parseModel)
	if ((addr & 3) != 0 || (addr & RAM_MASK) + 24 >= RAM_SIZE || rd32(addr) > 1)
		return 0;
	u64 h = 1469598103934665603ull;
	auto mix = [&h](u32 v) { h = (h ^ v) * 1099511628211ull; };
	u32 a = addr + 24;
	int meshes = 0;
	u32 vertices = 0;
	for (; meshes < 256 && (a & RAM_MASK) + 0x50 < RAM_SIZE && (rd32(a) >> 29) == 4; meshes++)
	{
		const u32 size = rd32(a + 0x4C);
		if (size > 0x100000 || (size & 3) != 0 || (a & RAM_MASK) + 0x50 + size >= RAM_SIZE)
			return 0;
		u32 s = a + 0x50;
		const u32 end = s + size;
		while (s < end)
		{
			if (s + 8 > end)
				return 0;
			const u32 count = rd32(s + 4) * ((rd32(s) & 8) ? 3 : 1);
			if (count == 0 || count > 3 * 4096 || (vertices += count) > MaxModelVertices)
				return 0;
			mix(rd32(s) & 8);
			mix(count);
			s += 8;
			for (u32 i = 0; i < count; i++)
			{
				if (s + 8 > end)
					return 0;
				if (rd32(s) & 1)
				{
					if (s + 32 > end)
						return 0;
					for (int k = 0; k < 6; k++)
						mix(rd32(s + 4 * k));
					s += 32;
				}
				else
				{
					const u32 rec = s + 8 + rd32(s + 4);
					if (rec >= s + 8 || !recordOk(rec, addr))
						return 0;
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
// PN triangle (cubic Bezier patch) of one triangle, corners in drawing orientation.
// smooth: bit e set if the edge from corner e to corner e + 1 is curved
struct PnPatch
{
	V3 P[3], b210, b120, b021, b012, b102, b201, b111;

	PnPatch(const V3 p[3], const V3 N[3], u32 smooth)
	{
		P[0] = p[0]; P[1] = p[1]; P[2] = p[2];
		auto ctrl = [&](int i, int j, bool curved) {
			const V3 lin = (P[i] * 2.f + P[j]) * (1.f / 3.f);
			const V3 e = P[j] - P[i];
			const float len = std::sqrt(e.dot(e));
			// (the steepness test only depends on the edge and its end normals, so both triangles
			// of a curved edge agree on it)
			if (!curved || len <= 0.f || std::fabs(e.dot(N[i])) > 0.75f * len)
				return lin;
			return lin - N[i] * (e.dot(N[i]) / 3.f);
		};
		b210 = ctrl(0, 1, smooth & 1); b120 = ctrl(1, 0, smooth & 1);
		b021 = ctrl(1, 2, smooth & 2); b012 = ctrl(2, 1, smooth & 2);
		b102 = ctrl(2, 0, smooth & 4); b201 = ctrl(0, 2, smooth & 4);
		const V3 E = (b210 + b120 + b021 + b012 + b102 + b201) * (1.f / 6.f);
		const V3 Vc = (P[0] + P[1] + P[2]) * (1.f / 3.f);
		b111 = E + (E - Vc) * 0.5f;
	}
	// u, v, w: weights of P0, P1, P2
	V3 eval(float u, float v, float w) const
	{
		return P[0] * (u * u * u) + P[1] * (v * v * v) + P[2] * (w * w * w)
				+ b210 * (3 * u * u * v) + b120 * (3 * u * v * v)
				+ b201 * (3 * u * u * w) + b021 * (3 * v * v * w)
				+ b102 * (3 * u * w * w) + b012 * (3 * v * w * w)
				+ b111 * (6 * u * v * w);
	}
	// how far the curved surface is from the flat triangle there
	V3 offset(float u, float v, float w) const {
		return eval(u, v, w) - (P[0] * u + P[1] * v + P[2] * w);
	}
};

void evalTriangle(const V3 P[3], const V3 N[3], u32 smooth, int n, float *out)
{
	const PnPatch patch(P, N, smooth);
	for (int r = 0; r <= n; r++)
		for (int c = 0; c <= n - r; c++)
		{
			const float w = (float)r / n, v = (float)c / n, u = 1.f - v - w;
			const V3 p = patch.eval(u, v, w);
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

PnPatch stripPatch(const ModelSmoothCache::Strip& strip, u32 k)
{
	u32 i[3];
	triCorners(k, i[0], i[1], i[2]);
	const V3 P[3] { at(strip.corners, i[0]), at(strip.corners, i[1]), at(strip.corners, i[2]) };
	const V3 N[3] { at(strip.normals, i[0]), at(strip.normals, i[1]), at(strip.normals, i[2]) };
	return PnPatch(P, N, strip.triSmooth[k]);
}

// Decals (shirt logos, logos on bins...) are translucent or punch-through strips of the same model
// floating just above the surface. They follow the curved surface under them, else the bulge swallows them.
constexpr float DecalMaxDistance = 1.5f;	// model units (the logos float ~0.35 above the shirt)
// faces meeting at a sharper angle keep their edge (VNBA_MODEL_SMOOTH_CREASE). Off by default: the
// model's own normals mark its hard edges, and a crease angle kept racket frames polygonal
constexpr float DefaultCreaseAngle = 180.f;
// a model whose curved surface moves further than this share of its thickness is drawn as it is
constexpr float MaxBulgeRatio = 0.4f;
// an edge curves only if its control points move less than this share of the width of its triangles
constexpr float MaxSwingPerWidth = 0.5f;

// Nearest opaque triangle under point q: plane distance and barycentrics (clamped to the triangle)
bool findAttach(const ModelSmoothCache& cache, const V3& q, ModelSmoothCache::Attach& best, bool strict)
{
	float bestScore = 1e30f;
	for (u32 s = 0; s < cache.strips.size(); s++)
	{
		const ModelSmoothCache::Strip& strip = cache.strips[s];
		if (strip.overlay)
			continue;
		for (u32 k = 0; k + 2 < strip.count; k++)
		{
			if (strip.triGrid[k] < 0)
				continue;
			u32 i0, i1, i2;
			triCorners(k, i0, i1, i2);
			const V3 A = at(strip.corners, i0), B = at(strip.corners, i1), C = at(strip.corners, i2);
			const V3 e1 = B - A, e2 = C - A, d = q - A;
			const float d11 = e1.dot(e1), d12 = e1.dot(e2), d22 = e2.dot(e2);
			const float den = d11 * d22 - d12 * d12;
			if (!(den > 1e-12f))
				continue;
			const float d1 = d.dot(e1), d2 = d.dot(e2);
			float v = (d22 * d1 - d12 * d2) / den;
			float w = (d11 * d2 - d12 * d1) / den;
			float u = 1.f - v - w;
			const float outside = std::max({ 0.f, -u, -v, -w });
			u = std::max(u, 0.f); v = std::max(v, 0.f); w = std::max(w, 0.f);
			const float sum = u + v + w;
			u /= sum; v /= sum; w /= sum;
			const V3 foot = A * u + B * v + C * w;
			const V3 gap = q - foot;
			const float dist = std::sqrt(gap.dot(gap));
			if (strict && (dist > DecalMaxDistance || outside > 0.25f))
				continue;
			const float score = dist + outside * std::sqrt(d11 + d22);
			if (score < bestScore)
			{
				bestScore = score;
				best = { s, k, u, v, w };
			}
		}
	}
	return bestScore < 1e30f;
}

// Grid points of a decal strip: its own flat triangles moved by the surface's offset
void evalDecal(ModelSmoothCache& cache, ModelSmoothCache::Strip& strip, int n)
{
	size_t a = 0;
	for (u32 k = 0; k + 2 < strip.count; k++)
	{
		if (strip.triGrid[k] < 0)
			continue;
		u32 i0, i1, i2;
		triCorners(k, i0, i1, i2);
		const V3 A = at(strip.corners, i0), B = at(strip.corners, i1), C = at(strip.corners, i2);
		float *out = &strip.grid[strip.triGrid[k]];
		for (int r = 0; r <= n; r++)
			for (int c = 0; c <= n - r; c++, a++)
			{
				const float w = (float)r / n, v = (float)c / n, u = 1.f - v - w;
				const ModelSmoothCache::Attach& at = strip.attach[a];
				const V3 p = A * u + B * v + C * w
						+ stripPatch(cache.strips[at.strip], at.tri).offset(at.u, at.v, at.w);
				*out++ = p.x;
				*out++ = p.y;
				*out++ = p.z;
			}
	}
}

// Decides which translucent or punch-through strips are decals and where each of their grid points sits
void attachDecals(ModelSmoothCache& cache, int n)
{
	for (ModelSmoothCache::Strip& strip : cache.strips)
	{
		if (!strip.overlay)
			continue;
		// a decal: every vertex lies just above an opaque triangle of the model
		bool decal = true;
		ModelSmoothCache::Attach att;
		for (u32 i = 0; i < strip.count && decal; i++)
			decal = findAttach(cache, at(strip.corners, i), att, true);
		if (!decal)
			continue;
		strip.decal = true;
		for (u32 k = 0; k + 2 < strip.count; k++)
		{
			if (strip.triGrid[k] < 0)
				continue;
			u32 i0, i1, i2;
			triCorners(k, i0, i1, i2);
			const V3 A = at(strip.corners, i0), B = at(strip.corners, i1), C = at(strip.corners, i2);
			for (int r = 0; r <= n; r++)
				for (int c = 0; c <= n - r; c++)
				{
					const float w = (float)r / n, v = (float)c / n, u = 1.f - v - w;
					const V3 q = A * u + B * v + C * w;
					if (!findAttach(cache, q, att, true))
						findAttach(cache, q, att, false);
					strip.attach.push_back(att);
				}
		}
		evalDecal(cache, strip, n);
		cache.decalStrips++;
	}
}
}

namespace
{
// How far the curved surface moves from the flat triangles, and the model's thickness (its smallest
// bounding box side): a thin slab with large faces (a folded towel) would swell like a cushion
void measureBulge(ModelSmoothCache& cache, int n)
{
	V3 lo { 1e30f, 1e30f, 1e30f }, hi { -1e30f, -1e30f, -1e30f };
	float bulge = 0.f;
	for (const ModelSmoothCache::Strip& strip : cache.strips)
	{
		if (strip.overlay)
			continue;
		for (u32 i = 0; i < strip.count; i++)
		{
			const V3 p = at(strip.corners, i);
			lo = { std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z) };
			hi = { std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z) };
		}
		for (u32 k = 0; k + 2 < strip.count; k++)
		{
			if (strip.triGrid[k] < 0)
				continue;
			u32 i0, i1, i2;
			triCorners(k, i0, i1, i2);
			const V3 A = at(strip.corners, i0), B = at(strip.corners, i1), C = at(strip.corners, i2);
			const float *g = &strip.grid[strip.triGrid[k]];
			for (int r = 0; r <= n; r++)
				for (int c = 0; c <= n - r; c++, g += 3)
				{
					const float w = (float)r / n, v = (float)c / n, u = 1.f - v - w;
					const V3 d = V3 { g[0], g[1], g[2] } - (A * u + B * v + C * w);
					bulge = std::max(bulge, std::sqrt(d.dot(d)));
				}
		}
	}
	cache.bulge = bulge;
	if (!(hi.x >= lo.x))
		return;
	float side[3] { hi.x - lo.x, hi.y - lo.y, hi.z - lo.z };
	std::sort(side, side + 3);
	cache.thickness = side[0];
	// Bodies curve by up to ~30 % of their thickness. A wide slab curving more swells like a cushion
	// (the folded towel on the VT1 bench: 0.9 x 4.3 x 4.4, ~45 %); a long thin object only becomes
	// a rounder tube (a racket frame: 0.4 x 3 x 7.1, ~75 %), which is kept.
	const bool slab = side[2] < 2.f * side[1];
	cache.tooCurved = slab && cache.thickness > 0.f && bulge > MaxBulgeRatio * cache.thickness;
}
}

namespace
{
// VNBA_MODEL_SMOOTH_ANGLE=<degrees>: normals at the same position that differ by less than this
// are averaged, so those creases get rounded too (0: the model's own normals, creases where the
// model splits them)
float mergeCos()
{
	static const float angle = getenv("VNBA_MODEL_SMOOTH_ANGLE") ? (float)atof(getenv("VNBA_MODEL_SMOOTH_ANGLE")) : 0.f;
	return angle > 0.f ? std::cos(angle * 3.14159265f / 180.f) : 0.9995f;
}

// replaces each vertex normal by the average of its cluster (strip.cluster)
void clusterNormals(std::vector<RawStrip>& raw, const ModelSmoothCache& cache)
{
	std::vector<V3> sum(cache.clusterCount, V3 { 0, 0, 0 });
	for (size_t s = 0; s < raw.size(); s++)
		for (u32 i = 0; i < raw[s].v.size(); i++)
			sum[cache.strips[s].cluster[i]] = sum[cache.strips[s].cluster[i]] + raw[s].v[i].n;
	for (V3& n : sum)
	{
		const float len = std::sqrt(n.dot(n));
		if (len > 0.f)
			n = n * (1.f / len);
	}
	for (size_t s = 0; s < raw.size(); s++)
		for (u32 i = 0; i < raw[s].v.size(); i++)
			raw[s].v[i].n = sum[cache.strips[s].cluster[i]];
}
}


namespace
{
// VT1 draws its sleeve logos as opaque strips a little above the cloth, with the same ends and
// middle as the cloth strip under them: they are layers like the translucent decals, and follow
// the cloth instead of curving on their own (the cloth would bulge through them)
constexpr float LayerEndDistance = 0.05f;

void markLayers(std::vector<RawStrip>& raw)
{
	auto near = [](const V3& a, const V3& b, float d) {
		const V3 e = a - b;
		return e.dot(e) <= d * d;
	};
	for (size_t b = 0; b < raw.size(); b++)
	{
		RawStrip& top = raw[b];
		const size_t count = top.v.size();
		if (top.overlay || count < 3)
			continue;
		// (in the same vertex order, or reversed: a mirrored arm)
		for (size_t a = 0; a < b && !top.overlay; a++)
			for (int reversed = 0; reversed < 2 && !top.overlay; reversed++)
			{
				const RawStrip& base = raw[a];
				if (base.overlay || base.v.size() != count)
					continue;
				auto other = [&](size_t i) -> const V3& { return base.v[reversed ? count - 1 - i : i].p; };
				if (!near(top.v[0].p, other(0), LayerEndDistance) || !near(top.v[count / 2].p, other(count / 2), LayerEndDistance)
						|| !near(top.v[count - 1].p, other(count - 1), LayerEndDistance))
					continue;
				bool close = true, apart = false;
				for (size_t i = 0; i < count && close; i++)
				{
					close = near(top.v[i].p, other(i), DecalMaxDistance);
					apart = apart || !near(top.v[i].p, other(i), LayerEndDistance);
				}
				top.overlay = close && apart;
			}
	}
}
}

std::shared_ptr<const ModelSmoothCache> modelSmoothBuild(u32 addr, int level, const ModelSmoothCache *previous)
{
	std::vector<RawStrip> raw;
	if (!parseModel(addr, &raw, nullptr))
		return nullptr;
	markLayers(raw);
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
		clusterNormals(raw, *cache);
		// the welding must still hold (vertices of one cluster at one position), and not most of the
		// model may have moved; else it is another model with the same layout: built anew below
		std::vector<V3> clusterPos(cache->clusterCount);
		std::vector<u8> clusterSeen(cache->clusterCount, 0);
		u32 total = 0, movedCount = 0;
		bool sameTopology = true;
		for (size_t s = 0; s < raw.size() && sameTopology; s++)
			for (u32 i = 0; i < raw[s].v.size(); i++)
			{
				const u32 c = cache->strips[s].cluster[i];
				const V3& p = raw[s].v[i].p;
				if (!clusterSeen[c])
				{
					clusterSeen[c] = 1;
					clusterPos[c] = p;
				}
				else if (memcmp(&clusterPos[c], &p, sizeof(V3)) != 0)
				{
					sameTopology = false;
					break;
				}
				total++;
				if (memcmp(&p, &cache->strips[s].corners[i * 3], sizeof(V3)) != 0)
					movedCount++;
			}
		same = sameTopology && movedCount * 2 <= total;
	}
	if (same)
	{
		auto cache = std::make_shared<ModelSmoothCache>(*previous);
		clusterNormals(raw, *cache);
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
			if (!any || strip.decal)
				continue;
			for (u32 k = 0; k + 2 < strip.count; k++)
			{
				if (!(moved[k] || moved[k + 1] || moved[k + 2]))
					continue;
				u32 i[3];
				triCorners(k, i[0], i[1], i[2]);
				const V3 P[3] { at(strip.corners, i[0]), at(strip.corners, i[1]), at(strip.corners, i[2]) };
				// a triangle that became degenerate or stopped being one changes the topology
				const V3 e1 = P[1] - P[0], e2 = P[2] - P[0];
				const V3 cr { e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x };
				const bool valid = cr.dot(cr) > 0.f;
				if (valid != (strip.triGrid[k] >= 0))
					return modelSmoothBuild(addr, level, nullptr);
				if (!valid)
					continue;
				const V3 N[3] { at(strip.normals, i[0]), at(strip.normals, i[1]), at(strip.normals, i[2]) };
				evalTriangle(P, N, strip.triSmooth[k], n, &strip.grid[strip.triGrid[k]]);
				cache->refreshedTriangles++;
			}
		}
		// (once too curved, it stays so: no flicker while a body part animates around the limit)
		measureBulge(*cache, n);
		cache->tooCurved = cache->tooCurved || previous->tooCurved;
		// decals follow the surface under them (cheap: a few points)
		for (ModelSmoothCache::Strip& strip : cache->strips)
			if (strip.decal)
				evalDecal(*cache, strip, n);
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
	// normal clusters: per position, normals closer than the merge angle
	{
		const float cosMerge = mergeCos();
		std::vector<std::vector<u32>> clustersAt;	// per position id: cluster indices
		std::vector<V3> seed;
		cache->strips.resize(raw.size());
		for (size_t s = 0; s < raw.size(); s++)
			for (const RawVertex& rv : raw[s].v)
			{
				const u32 id = idOf(rv.p);
				if (id >= clustersAt.size())
					clustersAt.resize(id + 1);
				u32 found = ~0u;
				for (u32 c : clustersAt[id])
					if (seed[c].dot(rv.n) > cosMerge)
					{
						found = c;
						break;
					}
				if (found == ~0u)
				{
					found = (u32)seed.size();
					seed.push_back(rv.n);
					clustersAt[id].push_back(found);
				}
				cache->strips[s].cluster.push_back(found);
			}
		cache->clusterCount = (u32)seed.size();
		clusterNormals(raw, *cache);
	}
	struct Tri { u32 id[3]; const RawVertex *v[3]; bool valid; V3 face; float area2; };
	std::vector<std::vector<Tri>> tris(raw.size());
	// normals at the lower and higher id, face normal, edge (lower to higher id) and the triangle's
	// width across it
	struct EdgeUse { const V3 *na, *nb; V3 face; V3 e; float width; u32 strip, tri, edge; };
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
			{
				const V3 e1 = t.v[1]->p - t.v[0]->p, e2 = t.v[2]->p - t.v[0]->p;
				V3 f { e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x };
				const float len = std::sqrt(f.dot(f));
				t.face = len > 0.f ? f * (1.f / len) : V3 { 0, 0, 0 };
				// strips don't all start with the same winding: orient the face like its normals
				if (t.face.dot(t.v[0]->n + t.v[1]->n + t.v[2]->n) < 0.f)
					t.face = t.face * -1.f;
				t.valid = t.valid && len > 0.f;
				t.area2 = len;
			}
			// (translucent and punch-through strips are not part of the surface: decals follow it,
			// other translucent parts stay as they are)
			if (t.valid && !raw[s].overlay)
				for (int e = 0; e < 3; e++)
				{
					const int a = e, b = (e + 1) % 3;
					const bool swap = t.id[a] > t.id[b];
					const V3 ev = swap ? t.v[a]->p - t.v[b]->p : t.v[b]->p - t.v[a]->p;
					const float elen = std::sqrt(ev.dot(ev));
					const float width = elen > 0.f ? t.area2 / elen : 0.f;
					edges[edgeKey(t.id[a], t.id[b])].push_back(swap ? EdgeUse { &t.v[b]->n, &t.v[a]->n, t.face, ev, width, (u32)s, k, (u32)e }
							: EdgeUse { &t.v[a]->n, &t.v[b]->n, t.face, ev, width, (u32)s, k, (u32)e });
				}
			tris[s].push_back(t);
		}
	}
	// an edge is curved if it joins two triangles that agree on the normals at both its ends.
	// Open edges stay straight (they touch other body parts, drawn as separate models), except
	// where one lies exactly on an open edge of another body part with the same normals: that seam
	// is curved on both sides every frame (see modelSmoothBegin).
	// VNBA_MODEL_SMOOTH_CREASE=<degrees>: faces meeting at a sharper angle keep their edge
	static const float cosCrease = std::cos((getenv("VNBA_MODEL_SMOOTH_CREASE") ? (float)atof(getenv("VNBA_MODEL_SMOOTH_CREASE")) : DefaultCreaseAngle) * 3.14159265f / 180.f);
	// a flat model (a card, a sign) stays flat: its normals may lean for shading
	bool flat = true;
	{
		const Tri *ref = nullptr;
		float size = 0.f;
		for (const auto& st : tris)
			for (const Tri& t : st)
				if (t.valid)
				{
					if (ref == nullptr)
						ref = &t;
					const V3 d = t.v[0]->p - ref->v[0]->p;
					size = std::max(size, std::sqrt(d.dot(d)));
				}
		for (const auto& st : tris)
			for (const Tri& t : st)
				if (t.valid && flat)
					for (int i = 0; i < 3 && flat; i++)
						flat = std::fabs((t.v[i]->p - ref->v[0]->p).dot(ref->face)) <= 1e-3f * std::max(size, 1e-3f);
		flat = flat && ref != nullptr;
	}
	cache->flat = flat;
	std::unordered_map<u64, bool> smooth;
	std::unordered_map<u64, bool> open;
	struct Partner { u32 strip, tri, edge, other; };
	std::vector<Partner> partners;
	for (const auto& [key, uses] : edges)
	{
		open[key] = uses.size() == 1 && !flat;
		bool ok = uses.size() == 2 && !flat;
		for (const EdgeUse& u : uses)
			ok = ok && u.na->dot(*uses[0].na) > 0.9995f && u.nb->dot(*uses[0].nb) > 0.9995f;
		// and, with a crease angle set, the faces meet at a shallow enough angle
		if (ok && cosCrease > -1.f)
			ok = uses[0].face.dot(uses[1].face) > cosCrease;
		// and the curve stays small next to the triangles it bends: a long edge of a thin tube (chair
		// frames) with tilted normals would otherwise swing out far beyond the tube, as a fin
		if (ok)
		{
			const EdgeUse& u = uses[0];
			const float swing = std::max(std::fabs(u.e.dot(*u.na)), std::fabs(u.e.dot(*u.nb))) / 3.f;
			for (const EdgeUse& w : uses)
				ok = ok && swing <= MaxSwingPerWidth * w.width;
		}
		smooth[key] = ok;
		if (ok)
		{
			cache->smoothEdges++;
			// each side remembers the strip of the other: if that strip is not replaced in a frame,
			// the edge is drawn straight on both sides
			partners.push_back({ uses[0].strip, uses[0].tri, uses[0].edge, uses[1].strip });
			partners.push_back({ uses[1].strip, uses[1].tri, uses[1].edge, uses[0].strip });
		}
		else
			cache->creaseEdges++;
	}

	for (size_t s = 0; s < raw.size(); s++)
	{
		ModelSmoothCache::Strip& strip = cache->strips[s];
		strip.count = (u32)raw[s].v.size();
		strip.translucent = raw[s].translucent;
		strip.overlay = raw[s].overlay;
		strip.keepFlat = raw[s].noNormals;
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
				strip.triOpen.push_back(0);
				continue;
			}
			u32 bits = 0, openBits = 0;
			for (int e = 0; e < 3; e++)
			{
				const u64 key = edgeKey(t.id[e], t.id[(e + 1) % 3]);
				if (smooth[key])
					bits |= 1 << e;
				if (open[key])
					openBits |= 1 << e;
			}
			strip.triSmooth.push_back(bits);
			strip.triOpen.push_back(openBits);
			strip.triGrid.push_back((s32)strip.grid.size());
			strip.grid.resize(strip.grid.size() + gridFloats);
			const V3 P[3] { t.v[0]->p, t.v[1]->p, t.v[2]->p };
			const V3 N[3] { t.v[0]->n, t.v[1]->n, t.v[2]->n };
			evalTriangle(P, N, bits, n, &strip.grid[strip.triGrid.back()]);
		}
	}
	for (ModelSmoothCache::Strip& strip : cache->strips)
		strip.triPartner.assign(strip.triGrid.size() * 3, -1);
	for (const Partner& p : partners)
		cache->strips[p.strip].triPartner[p.tri * 3 + p.edge] = (s32)p.other;
	measureBulge(*cache, n);
	attachDecals(*cache, n);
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

// Seams: an open edge of one body part lying exactly on an open edge of another (the game moves
// those vertices every frame so the parts meet). If their normals agree there, both sides curve it
// the same way (keyed by draw, strip, triangle, edge); other open edges stay straight.
std::unordered_set<u64> curvedSeams;
// per draw call and strip: replaced by the curved surface in this list (decals follow only those)
std::vector<std::vector<u8>> smoothedStrips;
// per draw call and strip: already matched to a TA strip of this list
std::vector<std::vector<u8>> consumedStrips;
u32 seamEdges, curvedCount;
inline u64 edgeId(u32 draw, u32 strip, u32 tri, u32 e) {
	return (u64)draw << 44 | (u64)strip << 26 | (u64)tri << 2 | e;
}

struct OpenEdge
{
	u32 draw, strip, tri, e;
	Projected a, b;
	V3 na, nb;	// view space
};

// model normal -> view space normal (XMTRX rows: w, x*w, y*w; see aot_rt_capture.cpp)
struct NormalXform
{
	V3 X, Y, Z;
	explicit NormalXform(const float *m)
	{
		const V3 r0 { m[0], m[4], m[8] }, r1 { m[1], m[5], m[9] }, r2 { m[2], m[6], m[10] };
		const float n0 = r0.dot(r0);
		const float cx = n0 > 0.f ? r1.dot(r0) / n0 : 0.f;
		const float cy = n0 > 0.f ? r2.dot(r0) / n0 : 0.f;
		X = r1 - r0 * cx;
		Y = r2 - r0 * cy;
		Z = r0;
		auto unit = [](V3 v) { const float l = std::sqrt(v.dot(v)); return l > 0.f ? v * (1.f / l) : v; };
		X = unit(X); Y = unit(Y); Z = unit(Z);
	}
	V3 operator()(const V3& n) const
	{
		V3 v { X.dot(n), Y.dot(n), Z.dot(n) };
		const float l = std::sqrt(v.dot(v));
		return l > 0.f ? v * (1.f / l) : v;
	}
};

inline u64 pointKey(const Projected& p) {
	return (u64)(u32)(s32)std::lround(p.x * 16.f) << 32 | (u32)(s32)std::lround(p.y * 16.f);
}
inline bool samePoint(const Projected& a, const Projected& b) {
	return std::fabs(a.x - b.x) < 0.02f && std::fabs(a.y - b.y) < 0.02f && std::fabs(a.z - b.z) <= 1e-3f * std::fabs(a.z);
}

void findSeams(const std::vector<ModelSmoothDraw>& draws)
{
	curvedSeams.clear();
	seamEdges = curvedCount = 0;
	std::vector<OpenEdge> openEdges;
	for (u32 d = 0; d < draws.size(); d++)
	{
		const ModelSmoothCache& model = *draws[d].model;
		const NormalXform toView(draws[d].m);
		for (u32 s = 0; s < model.strips.size(); s++)
		{
			const ModelSmoothCache::Strip& strip = model.strips[s];
			if (strip.overlay)
				continue;
			for (u32 k = 0; k + 2 < strip.count; k++)
			{
				if (strip.triGrid[k] < 0 || strip.triOpen[k] == 0)
					continue;
				u32 c[3];
				triCorners(k, c[0], c[1], c[2]);
				for (u32 e = 0; e < 3; e++)
					if (strip.triOpen[k] & (1 << e))
					{
						const u32 ia = c[e], ib = c[(e + 1) % 3];
						const V3 pa = at(strip.corners, ia), pb = at(strip.corners, ib);
						OpenEdge oe { d, s, k, e, project(draws[d].m, pa.x, pa.y, pa.z), project(draws[d].m, pb.x, pb.y, pb.z),
							toView(at(strip.normals, ia)), toView(at(strip.normals, ib)) };
						if (oe.a.ok && oe.b.ok)
							openEdges.push_back(oe);
					}
			}
		}
	}
	// group by the edge's two end points on screen
	std::unordered_map<u64, std::vector<u32>> byKey;
	for (u32 i = 0; i < openEdges.size(); i++)
	{
		const u64 ka = pointKey(openEdges[i].a), kb = pointKey(openEdges[i].b);
		byKey[std::min(ka, kb) * 0x9E3779B97F4A7C15ull ^ std::max(ka, kb)].push_back(i);
	}
	for (const auto& [key, list] : byKey)
	{
		// only where exactly two open edges meet: with more, curving some would crack against the others
		if (list.size() != 2)
			continue;
		for (size_t i = 0; i < list.size(); i++)
			for (size_t j = i + 1; j < list.size(); j++)
			{
				const OpenEdge& p = openEdges[list[i]];
				const OpenEdge& q = openEdges[list[j]];
				// (different subdivision levels would not meet along a curved edge)
				if (p.draw == q.draw || draws[p.draw].model->level != draws[q.draw].model->level)
					continue;
				bool agree;
				if (samePoint(p.a, q.a) && samePoint(p.b, q.b))
					agree = p.na.dot(q.na) > 0.999f && p.nb.dot(q.nb) > 0.999f;
				else if (samePoint(p.a, q.b) && samePoint(p.b, q.a))
					agree = p.na.dot(q.nb) > 0.999f && p.nb.dot(q.na) > 0.999f;
				else
					continue;
				seamEdges++;
				if (agree)
				{
					curvedSeams.insert(edgeId(p.draw, p.strip, p.tri, p.e));
					curvedSeams.insert(edgeId(q.draw, q.strip, q.tri, q.e));
					curvedCount++;
				}
			}
	}
}
}

namespace
{
// open edges of a triangle that are curved seams this frame
u32 seamBits(u32 draw, u32 strip, u32 tri, const ModelSmoothCache::Strip& s)
{
	u32 bits = 0;
	for (u32 e = 0; e < 3; e++)
		if ((s.triOpen[tri] & (1 << e)) && curvedSeams.count(edgeId(draw, strip, tri, e)))
			bits |= 1 << e;
	return bits;
}
}


void modelSmoothBegin(const std::vector<ModelSmoothDraw>& draws)
{
	// (cells are kept between lists to reuse their storage; start over before the map grows large,
	// never after filling it, or that list would find no strips)
	if (byCell.size() > 65536)
		byCell.clear();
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
	smoothedStrips.resize(draws.size());
	consumedStrips.resize(draws.size());
	for (u32 d = 0; d < draws.size(); d++)
	{
		smoothedStrips[d].assign(draws[d].model->strips.size(), 0);
		consumedStrips[d].assign(draws[d].model->strips.size(), 0);
	}
	findSeams(draws);
}

namespace
{
// Curved edges of a strip triangle as drawn in this list: the model's curved edges, except those
// whose other triangle is in a strip that is not replaced this time (it would stay straight there
// and a crack would open), plus the seams with other body parts curved this frame
u32 triBits(u32 draw, u32 stripIndex, u32 k, const ModelSmoothCache::Strip& s)
{
	u32 bits = s.triSmooth[k];
	const std::vector<u8>& smoothed = smoothedStrips[draw];
	for (u32 e = 0; e < 3; e++)
		if (bits & (1 << e))
		{
			const s32 partner = s.triPartner[k * 3 + e];
			if (partner >= 0 && ((u32)partner >= smoothed.size() || !smoothed[partner]))
				bits &= ~(1u << e);
		}
	if (s.triOpen[k] != 0)
		bits |= seamBits(draw, stripIndex, k, s);
	return bits;
}

struct Match
{
	std::vector<PolyParam> *polys;
	int index;
	u32 draw, strip;
	bool flatShaded;
};
}

void modelSmoothApply(rend_context& ctx, const std::vector<ModelSmoothDraw>& draws,
		std::vector<PolyParam> *const lists[], const int firsts[], const int ends[], int listCount)
{
	if (draws.empty())
		return;
	// VNBA_MODEL_SMOOTH_STATS=1: time and matched strips, logged every 120 calls
	static const bool stats = getenv("VNBA_MODEL_SMOOTH_STATS") != nullptr;
	static double totalMs;
	static u64 totalStrips, matchedStrips, addedVerts, applyCalls, missCount, missCorner;
	const auto t0 = std::chrono::steady_clock::now();
	const size_t vertsBefore = ctx.verts.size();

	// Phase 1: recognise the strips of every list first, so that each triangle knows which of its
	// neighbours will be replaced (they may be in another list)
	static std::vector<Match> matches;
	matches.clear();
	for (int l = 0; l < listCount; l++)
	{
		std::vector<PolyParam>& polys = *lists[l];
		for (int i = firsts[l]; i < ends[l]; i++)
		{
			totalStrips++;
			const PolyParam& pp = polys[i];
			if (pp.count < 3)
				continue;
			const Vertex& v0 = ctx.verts[pp.first];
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
						if (s.count != pp.count || consumedStrips[cand.draw][cand.strip])
						{
							missCount++;
							continue;
						}
						// every vertex: strips may share their ends, and VT1 draws its sleeve logos as
						// strips with the same ends and middle as the cloth under them
						const float *c = s.corners.data();
						const float *m = draws[cand.draw].m;
						bool same = true;
						for (u32 v = 0; v < s.count && same; v++)
							same = close(ctx.verts[pp.first + v], project(m, c[3 * v], c[3 * v + 1], c[3 * v + 2]));
						if (same)
						{
							found = &cand;
							break;
						}
						missCorner++;
					}
				}
			if (found == nullptr)
				continue;
			consumedStrips[found->draw][found->strip] = 1;
			const ModelSmoothCache::Strip& s = draws[found->draw].model->strips[found->strip];
			// other translucent parts (a water bottle around its label...) stay as they are: curving
			// them makes them cut through what they wrap
			if (s.translucent && !s.decal)
				continue;
			// flat-shaded strips are hard-surface scenery meant to look faceted (the planters along the
			// VT1 courts): left as they are, unless they are decals on a curved surface
			const bool flatShaded = !pp.pcw.Gouraud;
			if (flatShaded && !s.decal)
				continue;
			// no normals to curve it with (and its neighbours keep the edges they share with it straight)
			if (s.keepFlat)
				continue;
			matches.push_back({ &polys, i, found->draw, found->strip, flatShaded });
			smoothedStrips[found->draw][found->strip] = 1;
		}
	}

	// Phase 2: replace them
	std::vector<Vertex> grid;
	std::vector<Vertex> out;
	std::vector<float> triGrid;
	std::vector<float> decalGrid;
	for (const Match& match : matches)
	{
		PolyParam& pp = (*match.polys)[match.index];
		const ModelSmoothDraw& dr = draws[match.draw];
		const ModelSmoothCache& model = *dr.model;
		const ModelSmoothCache::Strip& s = model.strips[match.strip];
		const float *m = dr.m;
		const int n = model.level;
		const int gridSize = (n + 1) * (n + 2) / 2;
		const bool relightOn = dr.lit;
		const V3 lightDir { dr.light[0], dr.light[1], dr.light[2] };
		auto intensity = [&](const V3& nrm) { return std::min(1.f, dr.ambient + std::max(0.f, nrm.dot(lightDir))); };
		// a decal follows the surface under it, as that surface is drawn this time: curved where its
		// strip is replaced (with this frame's curved seams), flat where it is left alone
		if (s.decal)
		{
			const std::vector<u8>& smoothed = smoothedStrips[match.draw];
			decalGrid.assign(s.grid.size(), 0.f);
			size_t a = 0;
			for (u32 k = 0; k + 2 < s.count; k++)
			{
				if (s.triGrid[k] < 0)
					continue;
				u32 i0, i1, i2;
				triCorners(k, i0, i1, i2);
				const V3 A = at(s.corners, i0), B = at(s.corners, i1), C = at(s.corners, i2);
				float *o = &decalGrid[s.triGrid[k]];
				for (int r = 0; r <= n; r++)
					for (int c = 0; c <= n - r; c++, a++)
					{
						const float w = (float)r / n, v = (float)c / n, u = 1.f - v - w;
						const ModelSmoothCache::Attach& att = s.attach[a];
						V3 q = A * u + B * v + C * w;
						if (att.strip < smoothed.size() && smoothed[att.strip])
						{
							const ModelSmoothCache::Strip& base = model.strips[att.strip];
							u32 bi[3];
							triCorners(att.tri, bi[0], bi[1], bi[2]);
							const V3 P[3] { at(base.corners, bi[0]), at(base.corners, bi[1]), at(base.corners, bi[2]) };
							const V3 N[3] { at(base.normals, bi[0]), at(base.normals, bi[1]), at(base.normals, bi[2]) };
							q = q + PnPatch(P, N, triBits(match.draw, att.strip, att.tri, base)).offset(att.u, att.v, att.w);
						}
						*o++ = q.x; *o++ = q.y; *o++ = q.z;
					}
			}
		}
		out.clear();
		for (u32 k = 0; k + 2 < s.count; k++)
		{
			if (s.triGrid[k] < 0)
				continue;
			const float *g;
			if (s.decal)
				g = &decalGrid[s.triGrid[k]];
			else
			{
				const u32 bits = triBits(match.draw, match.strip, k, s);
				if (bits == s.triSmooth[k])
					g = &s.grid[s.triGrid[k]];
				else
				{
					// a neighbour left alone, or a curved seam: this triangle's own curve
					u32 c[3];
					triCorners(k, c[0], c[1], c[2]);
					const V3 P[3] { at(s.corners, c[0]), at(s.corners, c[1]), at(s.corners, c[2]) };
					const V3 N[3] { at(s.normals, c[0]), at(s.normals, c[1]), at(s.normals, c[2]) };
					triGrid.resize(gridSize * 3);
					evalTriangle(P, N, bits, n, triGrid.data());
					g = triGrid.data();
				}
			}
			u32 i0, i1, i2;
			triCorners(k, i0, i1, i2);
			const Vertex& A = ctx.verts[pp.first + i0];
			const Vertex& B = ctx.verts[pp.first + i1];
			const Vertex& C = ctx.verts[pp.first + i2];
			const Vertex& last = ctx.verts[pp.first + k + 2];	// gives a flat-shaded triangle its colour
			// relighting: the game's intensity at the corners, from their normals
			const bool doLight = relightOn && !s.overlay;
			V3 NA {}, NB {}, NC {};
			float IA = 1.f, IB = 1.f, IC = 1.f;
			if (doLight)
			{
				NA = at(s.normals, i0); NB = at(s.normals, i1); NC = at(s.normals, i2);
				IA = intensity(NA); IB = intensity(NB); IC = intensity(NC);
			}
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
					if (match.flatShaded)
					{
						memcpy(grid[gi].col, last.col, 4);
						memcpy(grid[gi].spc, last.spc, 4);
					}
					else if (doLight)
					{
						// the colour interpolated from the corners carries their lighting: rescale it
						// to the intensity of the smoothly interpolated normal at this point
						V3 nrm = NA * u + NB * v + NC * w;
						const float len = std::sqrt(nrm.dot(nrm));
						const float linear = IA * u + IB * v + IC * w;
						if (len > 0.f && linear > 0.05f)
						{
							const float scale = std::clamp(intensity(nrm * (1.f / len)) / linear, 0.5f, 2.f);
							for (int ch = 0; ch < 3; ch++)
								grid[gi].col[ch] = (u8)std::min(255.f, grid[gi].col[ch] * scale + 0.5f);
						}
					}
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
		// the curved surface may come nearer than the original vertices (see update_fz)
		for (const Vertex& v : out)
		{
			s32 zi, zmax;
			memcpy(&zi, &v.z, 4);
			memcpy(&zmax, &ctx.fZ_max, 4);
			if (zmax < zi && zi < 0x49800000)
				ctx.fZ_max = v.z;
		}
		pp.first = (u32)ctx.verts.size();
		pp.count = (u32)out.size();
		ctx.verts.insert(ctx.verts.end(), out.begin(), out.end());
		matchedStrips++;
	}
	if (stats)
	{
		totalMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		addedVerts += ctx.verts.size() - vertsBefore;
		if (++applyCalls % 120 == 0)
		{
			NOTICE_LOG(RENDERER, "Smooth models: %.3f ms per pass, strips %.0f, matched %.0f, verts added %.0f, draws %zu, misses: count %.0f corner %.0f, seams %u curved %u",
					totalMs / 120, totalStrips / 120.0, matchedStrips / 120.0, addedVerts / 120.0, draws.size(), missCount / 120.0, missCorner / 120.0, seamEdges, curvedCount);
			totalMs = 0;
			totalStrips = matchedStrips = addedVerts = missCount = missCorner = 0;
		}
	}
}
