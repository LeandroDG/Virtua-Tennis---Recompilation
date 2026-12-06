// Smooth Characters (rend.SmoothCharacters), render side: 3D models tessellated once per model with
// the model's own normals. A pass over Flycast's TA display lists, called from ta_vtx.cpp when a
// list is parsed, before any renderer sees it; the draw calls it needs are recorded by the AOT
// executor hook in hw/sh4/aot/aot_model_smooth.cpp.
//
// Virtua Tennis 1 and 2 draw their models with the Sega NAOMI 3D library: a 24-byte header, then
// meshes (TA parameters, byte size at +0x4C) whose triangle strips or lists hold 32-byte vertices
// (position, unit normal, UV; lowest bit of x set) or 8-byte references to an earlier vertex. The
// library transforms them with XMTRX (model space to (w, x*w, y*w) of the 640x480 frame), lights
// them and sends one TA strip per model strip.
// A model's triangles become curved PN triangles (Vlachos et al.): vertices are welded by position,
// an edge is curved when its two triangles agree on the normals at both its ends, and an n x n grid
// of points is evaluated per triangle in model space. Every frame, each TA strip of a recorded draw
// call is recognised by its vertices (the model's, projected with that call's XMTRX) and replaced
// by the grid projected the same way. Colours and texture coordinates are interpolated from the
// game's vertices, so lighting and textures are unchanged.
//
#include "ta_model_smooth.h"
#include <cstdlib>
#include "ta_ctx.h"
#include "cfg/option.h"
#include "hw/sh4/sh4_mem.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <unordered_map>

bool modelSmoothGpu;

namespace
{
using V3 = glm::vec3;
using Tri3 = std::array<V3, 3>;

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
// normals closer than this count as the same
constexpr float SameNormalCos = 0.9995f;
// Decals (shirt logos, logos on bins...) are translucent or punch-through strips of the same model
// floating just above the surface. They follow the curved surface under them, else the bulge swallows them.
constexpr float DecalMaxDistance = 1.5f;	// model units (the logos float ~0.35 above the shirt)
// a model whose curved surface moves further than this share of its thickness is drawn as it is
constexpr float MaxBulgeRatio = 0.4f;
// an edge curves only if its control points move less than this share of the width of its triangles
constexpr float MaxSwingPerWidth = 0.5f;
// VT1 draws its sleeve logos as opaque strips a little above the cloth, with the same ends and
// middle as the cloth strip under them: they are layers like the translucent decals, and follow
// the cloth instead of curving on their own (the cloth would bulge through them)
constexpr float LayerEndDistance = 0.05f;
// and a loose strip (see markLoose) lies at most this far from the cloth, inside one of its triangles
// (barycentric slack LooseInside)
constexpr float LooseMaxGap = 0.1f;
constexpr float LooseInside = 0.05f;

// A vertex record (32 bytes) that lies inside RAM, at or after the model's start
inline bool recordOk(u32 rec, u32 model) {
	return (rec & 3) == 0 && rec >= model && (rec & RAM_MASK) + 32 <= RAM_SIZE;
}

// Walks the model's meshes and strips: onStrip(pcw, triList, count) for each strip, then
// onVertex(i, entry, rec) for each of its vertices (entry: its place in the strip, rec: its record,
// the entry itself or an earlier one). Returns false if the data doesn't look like a model.
template<typename StripFn, typename VertexFn>
bool walkModel(u32 addr, StripFn&& onStrip, VertexFn&& onVertex)
{
	if ((addr & 3) != 0 || (addr & RAM_MASK) + 24 >= RAM_SIZE || rd32(addr) > 1)
		return false;
	u32 a = addr + 24;
	int meshes = 0;
	u32 vertices = 0;
	for (; meshes < 256; meshes++)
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
			onStrip(pcw, triList, count);
			s += 8;
			for (u32 i = 0; i < count; i++)
			{
				if (s + 8 > end)
					return false;
				u32 rec = s, next = s + 32;
				if (!(rd32(s) & 1))
				{
					rec = s + 8 + rd32(s + 4);
					next = s + 8;
					if (rec >= next || !recordOk(rec, addr) || !(rd32(rec) & 1))
						return false;
				}
				else if (next > end)
					return false;
				onVertex(i, s, rec);
				s = next;
			}
		}
		a = end;
	}
	return meshes > 0;
}

bool parseModel(u32 addr, std::vector<RawStrip>& strips)
{
	RawStrip proto;
	bool triangles = false;
	return walkModel(addr,
		[&](u32 pcw, bool triList, u32) {
			const u32 list = (pcw >> 24) & 7;
			proto.translucent = list == ListType_Translucent;
			proto.overlay = proto.translucent || list == ListType_Punch_Through;
			// the mesh's colour type says how the library draws it: intensity (2, 3) is lit from the
			// vertex normals; packed or floating colour (0, 1) is pre-lit, and the record keeps the
			// vertex colour where the normal would be (VT2's mouth insides, most VT1 scenery)
			proto.noNormals = ((pcw >> 4) & 3) < 2;
			triangles = triList;
		},
		[&](u32 i, u32, u32 rec) {
			if (i == 0 || (triangles && i % 3 == 0))
				strips.push_back(proto);
			RawStrip& strip = strips.back();
			float f[6];
			memcpy(f, &mem_b[rec & RAM_MASK], sizeof(f));
			// (and a lit mesh may still have a few unusable normals: one VT1 mesh has zeros)
			V3 n { f[3], f[4], f[5] };
			const float len2 = glm::dot(n, n);
			if (strip.noNormals || !(len2 > 0.25f && len2 < 4.f))
			{
				n = { 0.f, 0.f, 0.f };
				strip.noNormals = true;
			}
			strip.v.push_back({ { f[0], f[1], f[2] }, n });
		});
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

// Calls fn(u, v, w) for every point of the grid of a triangle split n times, in gridIndex order
// (u, v, w: weights of corners 0, 1, 2)
template<typename Fn>
void forGrid(int n, Fn&& fn)
{
	for (int r = 0; r <= n; r++)
		for (int c = 0; c <= n - r; c++)
		{
			const float w = (float)r / n, v = (float)c / n, u = 1.f - v - w;
			fn(u, v, w);
		}
}

inline V3 bary(const Tri3& P, float u, float v, float w) {
	return P[0] * u + P[1] * v + P[2] * w;
}

// PN triangle (cubic Bezier patch) of one triangle, corners in drawing orientation.
// smooth: bit e set if the edge from corner e to corner e + 1 is curved
struct PnPatch
{
	Tri3 P;
	V3 b210, b120, b021, b012, b102, b201, b111;

	PnPatch(const Tri3& p, const Tri3& N, u32 smooth) : P(p)
	{
		auto ctrl = [&](int i, int j, bool curved) {
			const V3 lin = (P[i] * 2.f + P[j]) * (1.f / 3.f);
			const V3 e = P[j] - P[i];
			const float len = glm::length(e);
			// (the steepness test only depends on the edge and its end normals, so both triangles
			// of a curved edge agree on it)
			if (!curved || len <= 0.f || std::fabs(glm::dot(e, N[i])) > 0.75f * len)
				return lin;
			return lin - N[i] * (glm::dot(e, N[i]) / 3.f);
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
		return eval(u, v, w) - bary(P, u, v, w);
	}
};

void evalTriangle(const Tri3& P, const Tri3& N, u32 smooth, int n, float *out)
{
	const PnPatch patch(P, N, smooth);
	forGrid(n, [&](float u, float v, float w) {
		const V3 p = patch.eval(u, v, w);
		*out++ = p.x;
		*out++ = p.y;
		*out++ = p.z;
	});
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

// a strip's per-vertex values (positions or normals) at the corners of its triangle k
Tri3 corners(const std::vector<float>& v, u32 k)
{
	u32 i0, i1, i2;
	triCorners(k, i0, i1, i2);
	return { { at(v, i0), at(v, i1), at(v, i2) } };
}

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
			const Tri3 P = corners(strip.corners, k);
			const V3 e1 = P[1] - P[0], e2 = P[2] - P[0], d = q - P[0];
			const float d11 = glm::dot(e1, e1), d12 = glm::dot(e1, e2), d22 = glm::dot(e2, e2);
			const float den = d11 * d22 - d12 * d12;
			if (!(den > 1e-12f))
				continue;
			const float d1 = glm::dot(d, e1), d2 = glm::dot(d, e2);
			float v = (d22 * d1 - d12 * d2) / den;
			float w = (d11 * d2 - d12 * d1) / den;
			float u = 1.f - v - w;
			const float outside = std::max({ 0.f, -u, -v, -w });
			u = std::max(u, 0.f); v = std::max(v, 0.f); w = std::max(w, 0.f);
			const float sum = u + v + w;
			u /= sum; v /= sum; w /= sum;
			const V3 gap = q - bary(P, u, v, w);
			const float dist = glm::length(gap);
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
			const Tri3 P = corners(strip.corners, k);
			forGrid(n, [&](float u, float v, float w) {
				const V3 q = bary(P, u, v, w);
				if (!findAttach(cache, q, att, true))
					findAttach(cache, q, att, false);
				strip.attach.push_back(att);
			});
		}
	}
}

// Whether the curved surface moves too far from the flat triangles for the model's thickness (its
// smallest bounding box side): a thin slab with large faces (a folded towel) would swell like a cushion
bool tooCurved(const ModelSmoothCache& cache, int n)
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
			const Tri3 P = corners(strip.corners, k);
			const float *g = &strip.grid[strip.triGrid[k]];
			forGrid(n, [&](float u, float v, float w) {
				const V3 d = V3 { g[0], g[1], g[2] } - bary(P, u, v, w);
				bulge = std::max(bulge, glm::length(d));
				g += 3;
			});
		}
	}
	if (!(hi.x >= lo.x))
		return false;
	float side[3] { hi.x - lo.x, hi.y - lo.y, hi.z - lo.z };
	std::sort(side, side + 3);
	// Bodies curve by up to ~30 % of their thickness. A wide slab curving more swells like a cushion
	// (the folded towel on the VT1 bench: 0.9 x 4.3 x 4.4, ~45 %); a long thin object only becomes
	// a rounder tube (a racket frame: 0.4 x 3 x 7.1, ~75 %), which is kept.
	const bool slab = side[2] < 2.f * side[1];
	return slab && side[0] > 0.f && bulge > MaxBulgeRatio * side[0];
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
		const float len = glm::length(n);
		if (len > 0.f)
			n = n * (1.f / len);
	}
	for (size_t s = 0; s < raw.size(); s++)
		for (u32 i = 0; i < raw[s].v.size(); i++)
			raw[s].v[i].n = sum[cache.strips[s].cluster[i]];
}

// Marks the opaque strips that are layers on another strip (see LayerEndDistance) as overlays
void markLayers(std::vector<RawStrip>& raw)
{
	auto near = [](const V3& a, const V3& b, float d) {
		const V3 e = a - b;
		return glm::dot(e, e) <= d * d;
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

// Marks the small opaque strips laid on the cloth as overlays: VT1 also draws sleeve logos as a loose
// quad (no corner shared with any other strip) lying on the sleeve, flush with it or a hair above.
// Left alone, the curved cloth swallows it but for the edges; as a decal it follows the cloth.
void markLoose(std::vector<RawStrip>& raw)
{
	auto shared = [&](const V3& q, size_t self) {
		for (size_t a = 0; a < raw.size(); a++)
			if (a != self)
				for (const RawVertex& rv : raw[a].v)
				{
					const V3 e = rv.p - q;
					if (glm::dot(e, e) < 1e-6f)
						return true;
				}
		return false;
	};
	// on (or just above) an opaque triangle of another strip, inside it
	auto lying = [&](const V3& q, size_t self) {
		for (size_t a = 0; a < raw.size(); a++)
		{
			const RawStrip& base = raw[a];
			if (a == self || base.overlay)
				continue;
			for (size_t k = 0; k + 2 < base.v.size(); k++)
			{
				const V3 P0 = base.v[k].p, e1 = base.v[k + 1].p - P0, e2 = base.v[k + 2].p - P0, d = q - P0;
				const float d11 = glm::dot(e1, e1), d12 = glm::dot(e1, e2), d22 = glm::dot(e2, e2);
				const float den = d11 * d22 - d12 * d12;
				if (!(den > 1e-12f))
					continue;
				const float d1 = glm::dot(d, e1), d2 = glm::dot(d, e2);
				const float v = (d22 * d1 - d12 * d2) / den, w = (d11 * d2 - d12 * d1) / den;
				if (v < -LooseInside || w < -LooseInside || v + w > 1.f + LooseInside)
					continue;
				if (glm::length(d - e1 * v - e2 * w) <= LooseMaxGap)
					return true;
			}
		}
		return false;
	};
	for (size_t b = 0; b < raw.size(); b++)
	{
		RawStrip& top = raw[b];
		if (top.overlay || top.v.size() < 3 || top.v.size() > 6)
			continue;
		bool loose = true;
		for (const RawVertex& rv : top.v)
			loose = loose && !shared(rv.p, b) && lying(rv.p, b);
		top.overlay = loose;
	}
}
} // namespace

Vertex lerpVertex(const Vertex& a, const Vertex& b, const Vertex& c, float wa, float wb, float wc)
{
	// (weights are in [0, 1] and sum to 1: no clamping needed)
	Vertex o = a;
	auto mix = [&](u8 *dst, const u8 *ca, const u8 *cb, const u8 *cc) {
		for (int i = 0; i < 4; i++)
			dst[i] = (u8)(ca[i] * wa + cb[i] * wb + cc[i] * wc + 0.5f);
	};
	mix(o.col, a.col, b.col, c.col);
	mix(o.spc, a.spc, b.spc, c.spc);
	mix(o.col1, a.col1, b.col1, c.col1);
	mix(o.spc1, a.spc1, b.spc1, c.spc1);
	o.u = a.u * wa + b.u * wb + c.u * wc;
	o.v = a.v * wa + b.v * wb + c.v * wc;
	o.u1 = a.u1 * wa + b.u1 * wb + c.u1 * wc;
	o.v1 = a.v1 * wa + b.v1 * wb + c.v1 * wc;
	return o;
}

u64 modelSmoothHash(u32 addr)
{
	// geometry only (strip structure, positions and normals): the game rewrites other parts of its
	// models (mesh parameters, colours, texture coordinates) while they are in use
	u64 h = 1469598103934665603ull;
	auto mix = [&h](u32 v) { h = (h ^ v) * 1099511628211ull; };
	const bool ok = walkModel(addr,
		[&](u32, bool triList, u32 count) {
			mix(triList ? 8 : 0);
			mix(count);
		},
		[&](u32, u32 entry, u32 rec) {
			if (rec == entry)
				for (int k = 0; k < 6; k++)
					mix(rd32(rec + 4 * k));
			else
				mix(rd32(entry + 4));
		});
	return ok ? h : 0;
}

std::shared_ptr<const ModelSmoothCache> modelSmoothBuild(u32 addr, int level, const ModelSmoothCache *previous)
{
	std::vector<RawStrip> raw;
	if (!parseModel(addr, raw))
		return nullptr;
	markLayers(raw);
	markLoose(raw);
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
		// the welding must still hold (vertices of one cluster at one position), and not most of the
		// model may have moved; else it is another model with the same layout: built anew below
		std::vector<V3> clusterPos(previous->clusterCount);
		std::vector<u8> clusterSeen(previous->clusterCount, 0);
		u32 total = 0, movedCount = 0;
		for (size_t s = 0; s < raw.size() && same; s++)
			for (u32 i = 0; i < raw[s].v.size(); i++)
			{
				const u32 c = previous->strips[s].cluster[i];
				const V3& p = raw[s].v[i].p;
				if (!clusterSeen[c])
				{
					clusterSeen[c] = 1;
					clusterPos[c] = p;
				}
				else if (memcmp(&clusterPos[c], &p, sizeof(V3)) != 0)
				{
					same = false;
					break;
				}
				total++;
				if (memcmp(&p, &previous->strips[s].corners[i * 3], sizeof(V3)) != 0)
					movedCount++;
			}
		same = same && movedCount * 2 <= total;
	}
	if (same)
	{
		clusterNormals(raw, *previous);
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
			// (a decal's points are placed on the surface under it when it is drawn)
			if (!any || strip.decal)
				continue;
			for (u32 k = 0; k + 2 < strip.count; k++)
			{
				if (!(moved[k] || moved[k + 1] || moved[k + 2]))
					continue;
				const Tri3 P = corners(strip.corners, k);
				// a triangle that became degenerate or stopped being one changes the topology
				const V3 cr = glm::cross(P[1] - P[0], P[2] - P[0]);
				const bool valid = glm::dot(cr, cr) > 0.f;
				if (valid != (strip.triGrid[k] >= 0))
					return modelSmoothBuild(addr, level, nullptr);
				if (valid)
					evalTriangle(P, corners(strip.normals, k), strip.triSmooth[k], n, &strip.grid[strip.triGrid[k]]);
			}
		}
		// (once too curved, it stays so: no flicker while a body part animates around the limit)
		cache->tooCurved = tooCurved(*cache, n) || previous->tooCurved;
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
	// normal clusters: per position, the normals that are the same
	{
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
					if (glm::dot(seed[c], rv.n) > SameNormalCos)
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
	// normals at the lower and higher id, edge (lower to higher id) and the triangle's width across it
	struct EdgeUse { const V3 *na, *nb; V3 e; float width; u32 strip, tri, edge; };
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
			const V3 f = glm::cross(t.v[1]->p - t.v[0]->p, t.v[2]->p - t.v[0]->p);
			const float len = glm::length(f);
			t.face = len > 0.f ? f * (1.f / len) : V3 { 0, 0, 0 };
			// strips don't all start with the same winding: orient the face like its normals
			if (glm::dot(t.face, t.v[0]->n + t.v[1]->n + t.v[2]->n) < 0.f)
				t.face = t.face * -1.f;
			t.valid = t.id[0] != t.id[1] && t.id[1] != t.id[2] && t.id[0] != t.id[2] && len > 0.f;
			t.area2 = len;
			// (translucent and punch-through strips are not part of the surface: decals follow it,
			// other translucent parts stay as they are)
			if (t.valid && !raw[s].overlay)
				for (int e = 0; e < 3; e++)
				{
					const int a = e, b = (e + 1) % 3;
					const bool swap = t.id[a] > t.id[b];
					const V3 ev = swap ? t.v[a]->p - t.v[b]->p : t.v[b]->p - t.v[a]->p;
					const float elen = glm::length(ev);
					const float width = elen > 0.f ? t.area2 / elen : 0.f;
					edges[edgeKey(t.id[a], t.id[b])].push_back(swap ? EdgeUse { &t.v[b]->n, &t.v[a]->n, ev, width, (u32)s, k, (u32)e }
							: EdgeUse { &t.v[a]->n, &t.v[b]->n, ev, width, (u32)s, k, (u32)e });
				}
			tris[s].push_back(t);
		}
	}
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
					size = std::max(size, glm::length(d));
				}
		for (const auto& st : tris)
			for (const Tri& t : st)
				if (t.valid && flat)
					for (int i = 0; i < 3 && flat; i++)
						flat = std::fabs(glm::dot(t.v[i]->p - ref->v[0]->p, ref->face)) <= 1e-3f * std::max(size, 1e-3f);
		flat = flat && ref != nullptr;
	}
	// An edge is curved if it joins two triangles that agree on the normals at both its ends.
	// Open edges stay straight (they touch other body parts, drawn as separate models), except
	// where one lies exactly on an open edge of another body part with the same normals: that seam
	// is curved on both sides every frame (see findSeams).
	std::unordered_map<u64, bool> smooth;
	std::unordered_map<u64, bool> open;
	struct Partner { u32 strip, tri, edge, other; };
	std::vector<Partner> partners;
	for (const auto& [key, uses] : edges)
	{
		open[key] = uses.size() == 1 && !flat;
		bool ok = uses.size() == 2 && !flat;
		for (const EdgeUse& u : uses)
			ok = ok && glm::dot(*u.na, *uses[0].na) > SameNormalCos && glm::dot(*u.nb, *uses[0].nb) > SameNormalCos;
		// and the curve stays small next to the triangles it bends: a long edge of a thin tube (chair
		// frames) with tilted normals would otherwise swing out far beyond the tube, as a fin
		if (ok)
		{
			const EdgeUse& u = uses[0];
			const float swing = std::max(std::fabs(glm::dot(u.e, *u.na)), std::fabs(glm::dot(u.e, *u.nb))) / 3.f;
			for (const EdgeUse& w : uses)
				ok = ok && swing <= MaxSwingPerWidth * w.width;
		}
		smooth[key] = ok;
		if (ok)
		{
			// each side remembers the strip of the other: if that strip is not replaced in a frame,
			// the edge is drawn straight on both sides
			partners.push_back({ uses[0].strip, uses[0].tri, uses[0].edge, uses[1].strip });
			partners.push_back({ uses[1].strip, uses[1].tri, uses[1].edge, uses[0].strip });
		}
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
			const Tri3 P { { t.v[0]->p, t.v[1]->p, t.v[2]->p } }, N { { t.v[0]->n, t.v[1]->n, t.v[2]->n } };
			evalTriangle(P, N, bits, n, &strip.grid[strip.triGrid.back()]);
		}
		strip.triPartner.assign(strip.triGrid.size() * 3, -1);
	}
	for (const Partner& p : partners)
		cache->strips[p.strip].triPartner[p.tri * 3 + p.edge] = (s32)p.other;
	cache->tooCurved = tooCurved(*cache, n);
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

// float to integer, clamped (NaN: the lowest value)
inline s32 toInt(float f) {
	return !(f > -1e9f) ? -1000000000 : !(f < 1e9f) ? 1000000000 : (s32)f;
}

// Half-pixel cells of the screen
inline s32 cellCoord(float f) {
	return toInt(std::floor(f * 2.f));
}
inline u64 cellKey(s32 cx, s32 cy) {
	return (u64)(u32)cx << 32 | (u32)cy;
}

bool close(const Vertex& v, const Projected& p)
{
	return p.ok && std::fabs(v.x - p.x) < 0.05f && std::fabs(v.y - p.y) < 0.05f && std::fabs(v.z - p.z) <= 1e-3f * std::fabs(v.z);
}


// Appends a triangle grid (rows of strips, see gridIndex) to a strip, keeping every sub-triangle's
// orientation
void emitGrid(std::vector<Vertex>& out, const Vertex *grid, int n)
{
	for (int r = 0; r < n; r++)
	{
		const int m = n - r;
		// row: b0 b0 t0 b1 t1 ... t(m-1) b(m), starting at an even position of the strip
		if (!out.empty())
		{
			const Vertex last = out.back();
			out.push_back(last);
			out.push_back(grid[gridIndex(n, r, 0)]);
			if (out.size() & 1)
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

struct StripRef { u32 draw, strip; };
// first vertex of every strip of every draw call of the list, by screen cell
std::unordered_map<u64, std::vector<StripRef>> byCell;
// Seams: an open edge of one body part lying exactly on an open edge of another (the game moves
// those vertices every frame so the parts meet). If their normals agree there, both sides curve it
// the same way; other open edges stay straight. Per seam edge (edgeId): the strip on the other side.
std::unordered_map<u64, StripRef> curvedSeams;
// per draw call and strip: replaced by the curved surface in this list
std::vector<std::vector<u8>> smoothedStrips;
// per draw call and strip: already matched to a TA strip of this list
std::vector<std::vector<u8>> consumedStrips;

inline u64 edgeId(u32 draw, u32 strip, u32 tri, u32 e) {
	return (u64)draw << 44 | (u64)strip << 26 | (u64)tri << 2 | e;
}

struct OpenEdge
{
	u32 draw, strip, tri, e;
	Projected a, b;
	V3 na, nb;	// view space
};

// model normal -> view space normal (XMTRX rows: w, x*w, y*w)
struct NormalXform
{
	V3 X, Y, Z;
	explicit NormalXform(const float *m)
	{
		const V3 r0 { m[0], m[4], m[8] }, r1 { m[1], m[5], m[9] }, r2 { m[2], m[6], m[10] };
		const float n0 = glm::dot(r0, r0);
		const float cx = n0 > 0.f ? glm::dot(r1, r0) / n0 : 0.f;
		const float cy = n0 > 0.f ? glm::dot(r2, r0) / n0 : 0.f;
		X = unit(r1 - r0 * cx);
		Y = unit(r2 - r0 * cy);
		Z = unit(r0);
	}
	V3 operator()(const V3& n) const {
		return unit({ glm::dot(X, n), glm::dot(Y, n), glm::dot(Z, n) });
	}
	static V3 unit(const V3& v)
	{
		const float l = glm::length(v);
		return l > 0.f ? v * (1.f / l) : v;
	}
};

inline u64 pointKey(const Projected& p) {
	return cellKey(toInt(std::round(p.x * 16.f)), toInt(std::round(p.y * 16.f)));
}
inline bool samePoint(const Projected& a, const Projected& b) {
	return std::fabs(a.x - b.x) < 0.02f && std::fabs(a.y - b.y) < 0.02f && std::fabs(a.z - b.z) <= 1e-3f * std::fabs(a.z);
}

void findSeams(const std::vector<ModelSmoothDraw>& draws)
{
	curvedSeams.clear();
	std::vector<OpenEdge> openEdges;
	for (u32 d = 0; d < draws.size(); d++)
	{
		const ModelSmoothCache& model = *draws[d].model;
		const float *m = draws[d].m;
		const NormalXform toView(m);
		for (u32 s = 0; s < model.strips.size(); s++)
		{
			const ModelSmoothCache::Strip& strip = model.strips[s];
			if (strip.overlay)
				continue;
			for (u32 k = 0; k + 2 < strip.count; k++)
			{
				if (strip.triGrid[k] < 0 || strip.triOpen[k] == 0)
					continue;
				const Tri3 P = corners(strip.corners, k), N = corners(strip.normals, k);
				for (u32 e = 0; e < 3; e++)
					if (strip.triOpen[k] & (1 << e))
					{
						const V3& pa = P[e];
						const V3& pb = P[(e + 1) % 3];
						const OpenEdge oe { d, s, k, e, project(m, pa.x, pa.y, pa.z), project(m, pb.x, pb.y, pb.z),
							toView(N[e]), toView(N[(e + 1) % 3]) };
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
		const OpenEdge& p = openEdges[list[0]];
		const OpenEdge& q = openEdges[list[1]];
		// (different subdivision levels would not meet along a curved edge)
		if (p.draw == q.draw || draws[p.draw].model->level != draws[q.draw].model->level)
			continue;
		bool agree;
		if (samePoint(p.a, q.a) && samePoint(p.b, q.b))
			agree = glm::dot(p.na, q.na) > 0.999f && glm::dot(p.nb, q.nb) > 0.999f;
		else if (samePoint(p.a, q.b) && samePoint(p.b, q.a))
			agree = glm::dot(p.na, q.nb) > 0.999f && glm::dot(p.nb, q.na) > 0.999f;
		else
			continue;
		if (agree)
		{
			curvedSeams[edgeId(p.draw, p.strip, p.tri, p.e)] = { q.draw, q.strip };
			curvedSeams[edgeId(q.draw, q.strip, q.tri, q.e)] = { p.draw, p.strip };
		}
	}
}

// Curved edges of a strip triangle as drawn in this list: the model's curved edges and the seams
// with other body parts, except those whose other triangle is in a strip that is not replaced this
// time (it would stay straight there and a crack would open)
u32 triBits(u32 draw, u32 stripIndex, u32 k, const ModelSmoothCache::Strip& s)
{
	u32 bits = s.triSmooth[k];
	for (u32 e = 0; e < 3; e++)
		if (bits & (1 << e))
		{
			const s32 partner = s.triPartner[k * 3 + e];
			if (partner >= 0 && !smoothedStrips[draw][partner])
				bits &= ~(1u << e);
		}
		else if (s.triOpen[k] & (1 << e))
		{
			const auto seam = curvedSeams.find(edgeId(draw, stripIndex, k, e));
			if (seam != curvedSeams.end() && smoothedStrips[seam->second.draw][seam->second.strip])
				bits |= 1 << e;
		}
	return bits;
}

// Seams between body parts, as drawn in this pass. The game puts the two parts' vertices of a seam
// at the same screen point, but not to the last bit (each part goes through its own matrix): with
// only the original corners that does not show, but the many points of a curved seam open pixel
// cracks. So the seam vertices that nearly meet are merged into one (the first one registered), in
// every triangle using them, and the part drawn second takes the very same edge points.
constexpr int MaxGridSide = 16;
struct SeamVertex
{
	float x, y, z;
};
std::unordered_map<u64, std::vector<SeamVertex>> seamVertices;	// by screen cell (1/4 pixel)
struct EdgePoints
{
	u32 ends[6];
	std::vector<std::array<float, 3>> points;	// from the end that sorts first
};
std::unordered_map<u64, EdgePoints> openEdgePoints;

inline u64 seamCell(s32 cx, s32 cy) {
	return (u64)(u32)cx << 32 | (u32)cy;
}
const SeamVertex *findSeamVertex(float x, float y, float z)
{
	const s32 cx = toInt(std::floor(x * 4.f)), cy = toInt(std::floor(y * 4.f));
	for (s32 dy = -1; dy <= 1; dy++)
		for (s32 dx = -1; dx <= 1; dx++)
		{
			const auto it = seamVertices.find(seamCell(cx + dx, cy + dy));
			if (it == seamVertices.end())
				continue;
			for (const SeamVertex& v : it->second)
				if (std::fabs(v.x - x) < 0.05f && std::fabs(v.y - y) < 0.05f && std::fabs(v.z - z) <= 1e-3f * std::fabs(z))
					return &v;
		}
	return nullptr;
}
void addSeamVertex(const Vertex& v)
{
	if (findSeamVertex(v.x, v.y, v.z) == nullptr)
		seamVertices[seamCell(toInt(std::floor(v.x * 4.f)), toInt(std::floor(v.y * 4.f)))].push_back({ v.x, v.y, v.z });
}

inline bool screenLess(const Vertex& a, const Vertex& b) {
	return a.x != b.x ? a.x < b.x : a.y != b.y ? a.y < b.y : a.z < b.z;
}

// Grid corners: the game's own vertices, merged at seams. Open edges (bit e: corner e to e + 1):
// straight ones along the screen line between the corners (exact: x, y and z = 1/w are linear on
// screen), curved seams as the first part to draw them computed them.
void sealEdges(Vertex *grid, int n, const Vertex& A, const Vertex& B, const Vertex& C, u32 open, u32 curved)
{
	const Vertex *cornerV[3] { &A, &B, &C };
	const int cornerIdx[3] { gridIndex(n, 0, 0), gridIndex(n, 0, n), gridIndex(n, n, 0) };
	for (int i = 0; i < 3; i++)
	{
		Vertex& o = grid[cornerIdx[i]];
		const SeamVertex *sv = seamVertices.empty() ? nullptr : findSeamVertex(cornerV[i]->x, cornerV[i]->y, cornerV[i]->z);
		o.x = sv ? sv->x : cornerV[i]->x;
		o.y = sv ? sv->y : cornerV[i]->y;
		o.z = sv ? sv->z : cornerV[i]->z;
	}
	if (open == 0)
		return;
	int idx[MaxGridSide + 1];
	if (n > MaxGridSide)
		return;
	for (u32 e = 0; e < 3; e++)
	{
		if ((open & (1 << e)) == 0)
			continue;
		for (int k = 0; k <= n; k++)
			idx[k] = e == 0 ? gridIndex(n, 0, k) : e == 1 ? gridIndex(n, k, n - k) : gridIndex(n, n - k, 0);
		const bool fwd = !screenLess(grid[idx[n]], grid[idx[0]]);
		const Vertex& a = grid[idx[fwd ? 0 : n]];
		const Vertex& b = grid[idx[fwd ? n : 0]];
		u32 ends[6];
		memcpy(&ends[0], &a.x, 4); memcpy(&ends[1], &a.y, 4); memcpy(&ends[2], &a.z, 4);
		memcpy(&ends[3], &b.x, 4); memcpy(&ends[4], &b.y, 4); memcpy(&ends[5], &b.z, 4);
		u64 key = 0xcbf29ce484222325ull;
		for (u32 v : ends)
			key = (key ^ v) * 0x100000001b3ull;
		const auto it = openEdgePoints.find(key);
		if (it != openEdgePoints.end() && memcmp(it->second.ends, ends, sizeof(ends)) == 0
				&& it->second.points.size() == (size_t)n + 1)
		{
			for (int k = 1; k < n; k++)
			{
				const auto& q = it->second.points[fwd ? k : n - k];
				grid[idx[k]].x = q[0]; grid[idx[k]].y = q[1]; grid[idx[k]].z = q[2];
			}
			continue;
		}
		const float ax = a.x, ay = a.y, az = a.z, bx = b.x, by = b.y, bz = b.z;
		EdgePoints& stored = openEdgePoints[key];
		memcpy(stored.ends, ends, sizeof(ends));
		stored.points.resize(n + 1);
		for (int kc = 0; kc <= n; kc++)
		{
			Vertex& o = grid[idx[fwd ? kc : n - kc]];
			if ((curved & (1 << e)) == 0 && kc > 0 && kc < n)
			{
				const float t = (float)kc / n;
				o.x = ax + (bx - ax) * t;
				o.y = ay + (by - ay) * t;
				o.z = az + (bz - az) * t;
			}
			stored.points[kc] = { o.x, o.y, o.z };
		}
	}
}

// GPU path (smooth_gpu.cpp): open edges already given to a triangle in this pass, by their two end
// points (as in sealEdges): the later triangles copy its points (GPU vertex numbers, canonical order)
struct GpuEdge
{
	u32 ends[6];
	int n;
	u32 verts[MaxGridSide + 1];
};
std::unordered_map<u64, GpuEdge> gpuEdges;

inline bool screenLess3(const float *a, const float *b) {
	return a[0] != b[0] ? a[0] < b[0] : a[1] != b[1] ? a[1] < b[1] : a[2] < b[2];
}
// grid point k of open edge e (corner e to corner e + 1), as in sealEdges
inline int edgeGridIndex(int n, u32 e, int k) {
	return e == 0 ? gridIndex(n, 0, k) : e == 1 ? gridIndex(n, k, n - k) : gridIndex(n, n - k, 0);
}

struct Match
{
	std::vector<PolyParam> *polys;
	int index;
	u32 draw, strip;
	bool flatShaded;
};
} // namespace

void modelSmoothBegin(const std::vector<ModelSmoothDraw>& draws)
{
	byCell.clear();
	smoothedStrips.resize(draws.size());
	consumedStrips.resize(draws.size());
	for (u32 d = 0; d < draws.size(); d++)
	{
		const ModelSmoothCache& model = *draws[d].model;
		for (u32 s = 0; s < model.strips.size(); s++)
		{
			const float *c = model.strips[s].corners.data();
			const Projected p = project(draws[d].m, c[0], c[1], c[2]);
			if (p.ok)
				byCell[cellKey(cellCoord(p.x), cellCoord(p.y))].push_back({ d, s });
		}
		smoothedStrips[d].assign(model.strips.size(), 0);
		consumedStrips[d].assign(model.strips.size(), 0);
	}
	findSeams(draws);
}

void modelSmoothApply(rend_context& ctx, const std::vector<ModelSmoothDraw>& draws,
		std::vector<PolyParam> *const lists[], const int firsts[], const int ends[], int listCount)
{
	if (draws.empty())
		return;
	// Phase 1: recognise the strips of every list first, so that each triangle knows which of its
	// neighbours will be replaced (they may be in another list)
	static std::vector<Match> matches;
	matches.clear();
	openEdgePoints.clear();
	seamVertices.clear();
	gpuEdges.clear();
	// (VT_SMOOTH_CPU=1: always on the CPU, for comparisons)
	static const bool forceCpu = getenv("VT_SMOOTH_CPU") != nullptr && atoi(getenv("VT_SMOOTH_CPU")) != 0;
	const bool gpu = modelSmoothGpu && !forceCpu && config::RendererType == RenderType::Vulkan;
	static std::vector<int> drawMatrix;
	drawMatrix.assign(draws.size(), -1);
	for (int l = 0; l < listCount; l++)
	{
		std::vector<PolyParam>& polys = *lists[l];
		for (int i = firsts[l]; i < ends[l]; i++)
		{
			const PolyParam& pp = polys[i];
			if (pp.count < 3)
				continue;
			const Vertex& v0 = ctx.verts[pp.first];
			const s32 cx = cellCoord(v0.x), cy = cellCoord(v0.y);
			const StripRef *found = nullptr;
			for (int dx = -1; dx <= 1 && found == nullptr; dx++)
				for (int dy = -1; dy <= 1 && found == nullptr; dy++)
				{
					const auto it = byCell.find(cellKey(cx + dx, cy + dy));
					if (it == byCell.end())
						continue;
					for (const StripRef& cand : it->second)
					{
						const ModelSmoothCache::Strip& s = draws[cand.draw].model->strips[cand.strip];
						if (s.count != pp.count || consumedStrips[cand.draw][cand.strip])
							continue;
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

	// the end points of the open edges (seams) first: merged before any triangle uses them
	for (const Match& match : matches)
	{
		const ModelSmoothCache::Strip& s = draws[match.draw].model->strips[match.strip];
		if (s.decal)
			continue;
		const PolyParam& pp = (*match.polys)[match.index];
		for (u32 k = 0; k + 2 < s.count; k++)
		{
			if (s.triGrid[k] < 0 || s.triOpen[k] == 0)
				continue;
			u32 ix[3];
			triCorners(k, ix[0], ix[1], ix[2]);
			for (u32 e = 0; e < 3; e++)
				if (s.triOpen[k] & (1 << e))
				{
					addSeamVertex(ctx.verts[pp.first + ix[e]]);
					addSeamVertex(ctx.verts[pp.first + ix[(e + 1) % 3]]);
				}
		}
	}

	// Phase 2: replace them
	std::vector<Vertex> grid, out;
	std::vector<float> triGrid, decalGrid;
	for (const Match& match : matches)
	{
		PolyParam& pp = (*match.polys)[match.index];
		const ModelSmoothCache& model = *draws[match.draw].model;
		const ModelSmoothCache::Strip& s = model.strips[match.strip];
		const float *m = draws[match.draw].m;
		const int n = model.level;
		// On the GPU (opaque and punch-through curved strips): a record per triangle, the vertices are
		// written by smooth_gpu.cpp's compute shader with the same arithmetic as below
		if (gpu && match.polys != &ctx.global_param_tr && !s.decal && !match.flatShaded && n <= 15)	// (n: 4 bits in the record)
		{
			rend_context::SmoothGpuFrame& G = ctx.smoothGpu;
			if (drawMatrix[match.draw] < 0)
			{
				drawMatrix[match.draw] = (int)(G.matrices.size() / 16);
				G.matrices.insert(G.matrices.end(), m, m + 16);
			}
			const u32 gridSize = (n + 1) * (n + 2) / 2;
			const u32 vertBase = G.vertCount;
			const u32 firstTri = (u32)(G.tris.size() / rend_context::SmoothGpuFrame::TriWords);
			u32 triCount = 0;
			// the nearest vertex (the largest 1/w), as the CPU path's fZ_max update below sees its output:
			// the merged corners, the curve's own points, not the straight open edges (between their
			// corners), and the original corners for a triangle behind the camera
			s32 nearestBits = 0;
			auto considerZ = [&](float z) {
				s32 zi;
				memcpy(&zi, &z, 4);
				if (zi < 0x49800000)
					nearestBits = std::max(nearestBits, zi);
			};
			for (u32 k = 0; k + 2 < s.count; k++)
			{
				if (s.triGrid[k] < 0)
					continue;
				const u32 bits = triBits(match.draw, match.strip, k, s);
				const u32 gridAt = (u32)G.data.size();
				G.data.resize(gridAt + gridSize * 3 + 9);
				float *g = &G.data[gridAt];
				if (bits != s.triSmooth[k])
					evalTriangle(corners(s.corners, k), corners(s.normals, k), bits, n, g);
				else
					memcpy(g, &s.grid[s.triGrid[k]], gridSize * 3 * sizeof(float));
				const Tri3 N = corners(s.normals, k);
				for (int i = 0; i < 3; i++)
				{
					g[gridSize * 3 + i * 3] = N[i].x;
					g[gridSize * 3 + i * 3 + 1] = N[i].y;
					g[gridSize * 3 + i * 3 + 2] = N[i].z;
				}
				// each point's 1/w (for fZ_max, once the edges are known below)
				float zs[(MaxGridSide + 1) * (MaxGridSide + 2) / 2];
				bool triOk = true;
				for (u32 i = 0; i < gridSize; i++)
				{
					const float w = m[0] * g[i * 3] + m[4] * g[i * 3 + 1] + m[8] * g[i * 3 + 2] + m[12];
					if (!(w > 1e-4f))
					{
						triOk = false;
						break;
					}
					zs[i] = 1.f / w;
				}
				u32 i0, i1, i2;
				triCorners(k, i0, i1, i2);
				const u32 vi[3] { pp.first + i0, pp.first + i1, pp.first + i2 };
				// the corners: the game's vertices, merged at seams (sealEdges)
				float cp[3][3];
				for (int i = 0; i < 3; i++)
				{
					const Vertex& cv = ctx.verts[vi[i]];
					const SeamVertex *sv = seamVertices.empty() ? nullptr : findSeamVertex(cv.x, cv.y, cv.z);
					cp[i][0] = sv ? sv->x : cv.x;
					cp[i][1] = sv ? sv->y : cv.y;
					cp[i][2] = sv ? sv->z : cv.z;
				}
				const u32 out = G.vertCount;
				G.vertCount += gridSize;
				// open edges: the first triangle to draw one computes its points (straight: along the
				// screen line between the corners, flag bit e; curved: its own), the others copy them
				u32 flags = 0;
				// (behind the camera: no seam points given or taken, as the CPU path's sealEdges isn't called)
				const u32 open = triOk ? s.triOpen[k] : 0;
				u8 edgeCopied = 0;	// (bit e: its points copied from an earlier triangle)
				for (u32 e = 0; e < 3; e++)
				{
					if ((open & (1 << e)) == 0)
						continue;
					const float *p0 = cp[e], *pn = cp[(e + 1) % 3];
					const bool fwd = !screenLess3(pn, p0);
					const float *a = fwd ? p0 : pn, *b = fwd ? pn : p0;
					u32 ends[6];
					memcpy(&ends[0], a, 12);
					memcpy(&ends[3], b, 12);
					u64 key = 0xcbf29ce484222325ull;
					for (u32 v : ends)
						key = (key ^ v) * 0x100000001b3ull;
					auto vertAt = [&](int kc) { return out + edgeGridIndex(n, e, fwd ? kc : n - kc); };
					const auto it = gpuEdges.find(key);
					if (it != gpuEdges.end() && memcmp(it->second.ends, ends, sizeof(ends)) == 0 && it->second.n == n)
					{
						for (int kc = 1; kc < n; kc++)
						{
							G.copies.push_back(vertAt(kc));
							G.copies.push_back(it->second.verts[kc]);
						}
						edgeCopied |= 1 << e;
						continue;
					}
					GpuEdge& stored = gpuEdges[key];
					memcpy(stored.ends, ends, sizeof(ends));
					stored.n = n;
					for (int kc = 0; kc <= n; kc++)
						stored.verts[kc] = vertAt(kc);
					if ((bits & (1 << e)) == 0)
						flags |= 1 << e;
				}
				// fZ_max as the CPU path's output: the merged corners, the copied edges' points (counted
				// with their first triangle), the straight edges along the screen line, the curve's own
				// points; the original corners behind the camera
				if (triOk)
				{
					u8 own[(MaxGridSide + 1) * (MaxGridSide + 2) / 2];
					memset(own, 1, gridSize);
					own[gridIndex(n, 0, 0)] = own[gridIndex(n, 0, n)] = own[gridIndex(n, n, 0)] = 0;
					for (int i = 0; i < 3; i++)
						considerZ(cp[i][2]);
					for (u32 e = 0; e < 3; e++)
					{
						const bool copied = (edgeCopied & (1 << e)) != 0;
						const bool straight = (flags & (1 << e)) != 0;
						if (!copied && !straight)
							continue;
						const float *p0 = cp[e], *pn = cp[(e + 1) % 3];
						const bool fwd = !screenLess3(pn, p0);
						const float az = fwd ? p0[2] : pn[2], bz = fwd ? pn[2] : p0[2];
						for (int kc = 0; kc <= n; kc++)
						{
							own[edgeGridIndex(n, e, kc)] = 0;
							if (straight && kc > 0 && kc < n)
								considerZ(az + (bz - az) * ((float)kc / n));
						}
					}
					for (u32 i = 0; i < gridSize; i++)
						if (own[i])
							considerZ(zs[i]);
				}
				else
					for (int i = 0; i < 3; i++)
						considerZ(ctx.verts[vi[i]].z);
				const size_t r = G.tris.size();
				G.tris.resize(r + rend_context::SmoothGpuFrame::TriWords);
				u32 *t = &G.tris[r];
				t[0] = gridAt;
				t[1] = gridAt + gridSize * 3;
				t[2] = vi[0];
				t[3] = vi[1];
				t[4] = vi[2];
				t[5] = out;
				t[6] = (u32)drawMatrix[match.draw] << 4 | (u32)n;
				t[7] = flags | (triOk ? 0u : 8u);	// (bit 3: behind the camera, ta_util.cpp's index takes its corners)
				memcpy(&t[8], cp, sizeof(cp));
				triCount++;
			}
			if (triCount == 0)
				continue;
			// the curved surface may come nearer than the original vertices (see update_fz in ta_vtx.cpp)
			s32 zmax;
			memcpy(&zmax, &ctx.fZ_max, 4);
			if (zmax < nearestBits)
				memcpy(&ctx.fZ_max, &nearestBits, 4);
			pp.first = vertBase;
			pp.count = triCount * gridSize;
			G.polys.push_back({ vertBase, triCount, (u32)n, firstTri });
			pp.smoothGpu = (u32)G.polys.size();
			continue;
		}
		// a decal follows the surface under it, as that surface is drawn this time: curved where its
		// strip is replaced (with this frame's curved seams), flat where it is left alone
		if (s.decal)
		{
			decalGrid.resize(s.grid.size());
			const ModelSmoothCache::Attach *att = s.attach.data();
			for (u32 k = 0; k + 2 < s.count; k++)
			{
				if (s.triGrid[k] < 0)
					continue;
				const Tri3 P = corners(s.corners, k);
				float *o = &decalGrid[s.triGrid[k]];
				forGrid(n, [&](float u, float v, float w) {
					V3 q = bary(P, u, v, w);
					if (smoothedStrips[match.draw][att->strip])
					{
						const ModelSmoothCache::Strip& base = model.strips[att->strip];
						q = q + PnPatch(corners(base.corners, att->tri), corners(base.normals, att->tri),
								triBits(match.draw, att->strip, att->tri, base)).offset(att->u, att->v, att->w);
					}
					*o++ = q.x; *o++ = q.y; *o++ = q.z;
					att++;
				});
			}
		}
		out.clear();
		grid.resize((n + 1) * (n + 2) / 2);
		for (u32 k = 0; k + 2 < s.count; k++)
		{
			if (s.triGrid[k] < 0)
				continue;
			const float *g = s.decal ? &decalGrid[s.triGrid[k]] : &s.grid[s.triGrid[k]];
			const u32 bits = s.decal ? 0 : triBits(match.draw, match.strip, k, s);
			if (!s.decal)
			{
				if (bits != s.triSmooth[k])
				{
					// a neighbour left alone, or a curved seam: this triangle's own curve
					triGrid.resize(grid.size() * 3);
					evalTriangle(corners(s.corners, k), corners(s.normals, k), bits, n, triGrid.data());
					g = triGrid.data();
				}
			}
			u32 i0, i1, i2;
			triCorners(k, i0, i1, i2);
			const Vertex& A = ctx.verts[pp.first + i0];
			const Vertex& B = ctx.verts[pp.first + i1];
			const Vertex& C = ctx.verts[pp.first + i2];
			const Vertex& last = ctx.verts[pp.first + k + 2];	// gives a flat-shaded triangle its colour
			bool ok = true;
			Vertex *gv = grid.data();
			forGrid(n, [&](float u, float v, float w) {
				const Projected p = project(m, g[0], g[1], g[2]);
				g += 3;
				Vertex& o = *gv++;
				ok = ok && p.ok;
				if (!ok)
					return;
				o = lerpVertex(A, B, C, u, v, w);
				if (match.flatShaded)
				{
					memcpy(o.col, last.col, 4);
					memcpy(o.spc, last.spc, 4);
				}
				o.x = p.x;
				o.y = p.y;
				o.z = p.z;
			});
			if (ok)
			{
				sealEdges(grid.data(), n, A, B, C, s.decal ? 0 : s.triOpen[k], bits);
				emitGrid(out, grid.data(), n);
			}
			else
			{
				// behind the camera: the original triangle
				const Vertex tri[3] { A, B, C };
				emitGrid(out, tri, 1);
			}
		}
		if (out.empty())
			continue;
		// the curved surface may come nearer than the original vertices (see update_fz in ta_vtx.cpp)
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
	}
}
