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
// Round sphere meshes (Virtua Tennis ball) at render time.
//
// The game draws its ball as a once-subdivided icosahedron (42 vertices, 80 triangles), which looks
// like a polygon in close-ups at high resolutions. The TA only receives screen-space vertices after
// the game's own transform and lighting, so the mesh is recognised geometrically: a run of strips
// with identical parameters whose vertices, taken back to (x*w, y*w, w) space, lie on one
// axis-aligned ellipsoid (a sphere seen through the projection), with radial faces and short edges.
// Every triangle is then split n x n times and the new vertices are pushed onto that ellipsoid.
// Texture coordinates and colours are interpolated as the PVR would, so the texture and the
// game's lighting are unchanged; only the silhouette and the facets become round.
//
#include "ta_ctx.h"
#include "cfg/option.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace
{

constexpr float CX = 320.f;	// principal point of the game's projection (640x480 TA space)
constexpr float CY = 240.f;
constexpr double PI = 3.14159265358979323846;

struct Vec3
{
	double x, y, z;
	Vec3 operator+(const Vec3& o) const { return { x + o.x, y + o.y, z + o.z }; }
	Vec3 operator-(const Vec3& o) const { return { x - o.x, y - o.y, z - o.z }; }
	Vec3 operator*(double s) const { return { x * s, y * s, z * s }; }
	double dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
	Vec3 cross(const Vec3& o) const { return { y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x }; }
	double length() const { return std::sqrt(dot(*this)); }
};

bool vertexInvalid(const Vertex& v)
{
	return std::isnan(v.x) || std::fabs(v.x) > 1e25f || std::isnan(v.y) || std::fabs(v.y) > 1e25f
			|| !(v.z > 0.f) || v.z > 3.4e37f;
}

// screen space -> (x*w, y*w, w): a linear image of view space (scaled by fx, fy per axis)
Vec3 toLinear(const Vertex& v)
{
	const double w = 1.0 / v.z;
	return { (v.x - CX) * w, (v.y - CY) * w, w };
}

// Solve the n x n system m * x = b (Gaussian elimination, partial pivoting)
bool solve(double m[6][7], int n, double *x)
{
	for (int c = 0; c < n; c++)
	{
		int p = c;
		for (int r = c + 1; r < n; r++)
			if (std::fabs(m[r][c]) > std::fabs(m[p][c]))
				p = r;
		if (std::fabs(m[p][c]) < 1e-300)
			return false;
		if (p != c)
			for (int k = 0; k <= n; k++)
				std::swap(m[p][k], m[c][k]);
		for (int r = 0; r < n; r++)
		{
			if (r == c)
				continue;
			const double f = m[r][c] / m[c][c];
			for (int k = c; k <= n; k++)
				m[r][k] -= f * m[c][k];
		}
	}
	for (int i = 0; i < n; i++)
		x[i] = m[i][n] / m[i][i];
	return true;
}

struct Ellipsoid
{
	Vec3 center;
	Vec3 axes;
	Vec3 toUnit(const Vec3& p) const { const Vec3 d = p - center; return { d.x / axes.x, d.y / axes.y, d.z / axes.z }; }
	Vec3 fromUnit(const Vec3& u) const { return { center.x + u.x * axes.x, center.y + u.y * axes.y, center.z + u.z * axes.z }; }
};

// Least squares fit of A x^2 + B y^2 + C z^2 + D x + E y + F z = 1 around the centroid
bool fitEllipsoid(const std::vector<Vec3>& pts, Ellipsoid& e)
{
	Vec3 c {};
	for (const Vec3& p : pts)
		c = c + p;
	c = c * (1.0 / pts.size());
	// scale the coordinates to ~1 for conditioning
	Vec3 s {};
	for (const Vec3& p : pts)
	{
		const Vec3 d = p - c;
		s.x = std::max(s.x, std::fabs(d.x));
		s.y = std::max(s.y, std::fabs(d.y));
		s.z = std::max(s.z, std::fabs(d.z));
	}
	if (s.x <= 0 || s.y <= 0 || s.z <= 0)
		return false;
	double m[6][7] {};
	for (const Vec3& p : pts)
	{
		const double x = (p.x - c.x) / s.x, y = (p.y - c.y) / s.y, z = (p.z - c.z) / s.z;
		const double r[6] { x * x, y * y, z * z, x, y, z };
		for (int i = 0; i < 6; i++)
		{
			for (int j = 0; j < 6; j++)
				m[i][j] += r[i] * r[j];
			m[i][6] += r[i];
		}
	}
	double k[6];
	if (!solve(m, 6, k) || k[0] <= 0 || k[1] <= 0 || k[2] <= 0)
		return false;
	// A (x + D/2A)^2 + ... = 1 + D^2/4A + ...
	const double ox = -k[3] / (2 * k[0]), oy = -k[4] / (2 * k[1]), oz = -k[5] / (2 * k[2]);
	const double g = 1 + k[0] * ox * ox + k[1] * oy * oy + k[2] * oz * oz;
	if (g <= 0)
		return false;
	e.center = { c.x + ox * s.x, c.y + oy * s.y, c.z + oz * s.z };
	e.axes = { std::sqrt(g / k[0]) * s.x, std::sqrt(g / k[1]) * s.y, std::sqrt(g / k[2]) * s.z };
	return true;
}

struct Tri
{
	u32 v[3];	// indices into ctx.verts, in front-facing order
};

// Collect the triangles of the strips polys[first, end) in the order the PVR rasterises them
bool collectTriangles(const std::vector<PolyParam>& polys, size_t first, size_t end, const rend_context& ctx,
		std::vector<Tri>& tris)
{
	tris.clear();
	for (size_t p = first; p < end; p++)
	{
		const PolyParam& pp = polys[p];
		for (u32 i = 0; i < pp.count; i++)
			if (vertexInvalid(ctx.verts[pp.first + i]))
				return false;
		for (u32 i = 0; i + 2 < pp.count; i++)
		{
			Tri t { { pp.first + i, pp.first + i + 1, pp.first + i + 2 } };
			if (i & 1)
				std::swap(t.v[0], t.v[1]);
			tris.push_back(t);
		}
	}
	return true;
}

Vertex lerpVertex(const Vertex& a, const Vertex& b, const Vertex& c, double la, double lb, double lc)
{
	Vertex r = a;
	auto mixf = [&](float fa, float fb, float fc) { return (float)(fa * la + fb * lb + fc * lc); };
	auto mixc = [&](u8 *dst, const u8 *ca, const u8 *cb, const u8 *cc) {
		for (int i = 0; i < 4; i++)
			dst[i] = (u8)std::clamp((int)std::lround(ca[i] * la + cb[i] * lb + cc[i] * lc), 0, 255);
	};
	r.u = mixf(a.u, b.u, c.u);
	r.v = mixf(a.v, b.v, c.v);
	r.u1 = mixf(a.u1, b.u1, c.u1);
	r.v1 = mixf(a.v1, b.v1, c.v1);
	mixc(r.col, a.col, b.col, c.col);
	mixc(r.spc, a.spc, b.spc, c.spc);
	mixc(r.col1, a.col1, b.col1, c.col1);
	mixc(r.spc1, a.spc1, b.spc1, c.spc1);
	return r;
}

int envInt(const char *name, int def)
{
	const char *v = getenv(name);
	return v != nullptr ? atoi(v) : def;
}

// Rounds the strips polys[first, end) if they form a sphere. Returns true if done.
bool roundSphere(std::vector<PolyParam>& polys, size_t first, size_t end, rend_context& ctx, std::vector<Tri>& tris)
{
	if (!collectTriangles(polys, first, end, ctx, tris) || tris.size() < 20 || tris.size() > 2000)
		return false;

	// duplicated strip vertices only weight the fit
	std::vector<Vec3> pts;
	pts.reserve(tris.size() * 3);
	for (const Tri& t : tris)
		for (u32 vi : t.v)
			pts.push_back(toLinear(ctx.verts[vi]));

	Ellipsoid e;
	if (!fitEllipsoid(pts, e))
		return false;
	// the depth axis is the radius in view units, x/y are scaled by the projection (fx, fy ~ 300..20000)
	const double fx = e.axes.x / e.axes.z, fy = e.axes.y / e.axes.z;
	if (fx < 100 || fx > 50000 || fy < 100 || fy > 50000 || e.center.z <= e.axes.z * 2)
		return false;
	// all vertices on the ellipsoid
	for (const Vec3& p : pts)
		if (std::fabs(e.toUnit(p).length() - 1) > 0.05)
			return false;
	// a sphere tessellation, not some other convex mesh whose vertices happen to fit:
	// faces point away from the centre and edges are short
	const double cosFace = std::cos(25 * PI / 180), cosEdge = std::cos(50 * PI / 180);
	double maxEdgeAngle = 0;
	for (const Tri& t : tris)
	{
		Vec3 u[3];
		for (int i = 0; i < 3; i++)
			u[i] = e.toUnit(toLinear(ctx.verts[t.v[i]]));
		const Vec3 n = (u[1] - u[0]).cross(u[2] - u[0]);
		const Vec3 centroid = (u[0] + u[1] + u[2]) * (1.0 / 3);
		const double nl = n.length(), cl = centroid.length();
		if (nl == 0)
			continue;	// degenerate
		if (cl == 0 || std::fabs(n.dot(centroid)) / (nl * cl) < cosFace)
			return false;
		for (int i = 0; i < 3; i++)
		{
			const double c = u[i].dot(u[(i + 1) % 3]) / (u[i].length() * u[(i + 1) % 3].length());
			if (c < cosEdge)
				return false;
			maxEdgeAngle = std::max(maxEdgeAngle, std::acos(std::clamp(c, -1.0, 1.0)));
		}
	}

	// Subdivision level: keep the silhouette within ~1/4 pixel of the true circle at the output resolution
	const double scale = config::RenderResolution / 480.0;
	const double radiusPx = std::max(e.axes.x, e.axes.y) / e.center.z * scale;
	int n = envInt("VNBA_SMOOTH_N", 0);
	if (n <= 0)
	{
		const double maxAngle = radiusPx > 0.25 ? 2 * std::acos(std::max(0.0, 1 - 0.25 / radiusPx)) : PI;
		n = std::clamp((int)std::ceil(maxEdgeAngle / maxAngle), 1, 8);
	}
	if (n <= 1)
		return false;

	// Emit every sub-triangle at an even strip position, linked by degenerate triangles:
	// a b c c a' a' a' b' c' ...
	const u32 newFirst = ctx.verts.size();
	ctx.verts.reserve(ctx.verts.size() + tris.size() * n * n * 6);
	bool firstTri = true;
	auto emit = [&](const Vertex& a, const Vertex& b, const Vertex& c) {
		if (!firstTri)
		{
			ctx.verts.push_back(ctx.verts.back());
			ctx.verts.push_back(a);
			ctx.verts.push_back(a);
		}
		firstTri = false;
		ctx.verts.push_back(a);
		ctx.verts.push_back(b);
		ctx.verts.push_back(c);
	};
	std::vector<Vertex> grid((n + 1) * (n + 2) / 2);
	auto gridIndex = [n](int i, int j) { return j * (n + 1) - j * (j - 1) / 2 + i; };	// i + j <= n
	for (const Tri& t : tris)
	{
		// copy: ctx.verts may reallocate below
		const Vertex va = ctx.verts[t.v[0]], vb = ctx.verts[t.v[1]], vc = ctx.verts[t.v[2]];
		const Vec3 pa = toLinear(va), pb = toLinear(vb), pc = toLinear(vc);
		for (int j = 0; j <= n; j++)
			for (int i = 0; i + j <= n; i++)
			{
				const double lb = (double)i / n, lc = (double)j / n, la = 1 - lb - lc;
				Vertex r = lerpVertex(va, vb, vc, la, lb, lc);
				Vec3 u = e.toUnit(pa * la + pb * lb + pc * lc);
				u = u * (1 / u.length());
				const Vec3 p = e.fromUnit(u);
				r.x = (float)(p.x / p.z + CX);
				r.y = (float)(p.y / p.z + CY);
				r.z = (float)(1 / p.z);
				grid[gridIndex(i, j)] = r;
			}
		for (int j = 0; j < n; j++)
			for (int i = 0; i + j < n; i++)
			{
				emit(grid[gridIndex(i, j)], grid[gridIndex(i + 1, j)], grid[gridIndex(i, j + 1)]);
				if (i + j + 1 < n)
					emit(grid[gridIndex(i + 1, j)], grid[gridIndex(i + 1, j + 1)], grid[gridIndex(i, j + 1)]);
			}
	}
	polys[first].first = newFirst;
	polys[first].count = ctx.verts.size() - newFirst;
	for (size_t p = first + 1; p < end; p++)
		polys[p].count = 0;
	return true;
}

bool sameMesh(const PolyParam& a, const PolyParam& b)
{
	return a.isp.full == b.isp.full && a.tsp.full == b.tsp.full && a.tcw.full == b.tcw.full
			&& a.pcw.full == b.pcw.full && a.texture == b.texture && a.tileclip == b.tileclip;
}

} // namespace

bool smoothModelsEnabled()
{
	static const int env = envInt("VNBA_SMOOTH", -1);
	if (env >= 0)
		return env != 0;
	return config::SmoothModels;
}

void smoothModels(std::vector<PolyParam>& polys, int first, int end, rend_context& ctx)
{
	if (!smoothModelsEnabled())
		return;
	std::vector<Tri> tris;
	for (size_t p = first; p < (size_t)end; )
	{
		size_t q = p + 1;
		while (q < (size_t)end && sameMesh(polys[q], polys[p]))
			q++;
		u32 verts = 0;
		for (size_t i = p; i < q; i++)
			verts += polys[i].count;
		if (verts >= 20 && verts <= 3000 && !polys[p].isNaomi2())
			roundSphere(polys, p, q, ctx, tris);
		p = q;
	}
}
