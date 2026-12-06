#pragma once
#include <cstdlib>

// Opaque and punch-through polygons that lie in the same plane (e.g. overlapping court lines)
// get depths that differ only by rounding, so the GREATER/GEQUAL depth test picks a different
// winner on every pixel and the seam shows as streaks at high resolution. On the PVR such
// polygons tie exactly: GREATER keeps the first one drawn, GEQUAL the last one.
// The OIT renderers draw opaque geometry twice: a depth pass, then a colour pass. In the colour
// pass, a GREATER/GEQUAL fragment whose depth is within this bias of the final depth of the depth
// pass takes exactly that depth. Coplanar polygons then tie exactly and the unchanged depth
// compare resolves them by draw order, as on the PVR. Other fragments and depth modes are left
// as they are.
// VT_DEPTH_TIE=<bias> overrides the default, VT_DEPTH_TIE=0 turns it off.
inline float depthTieBias()
{
	static const float bias = [] {
		const char *v = std::getenv("VT_DEPTH_TIE");
		return v != nullptr ? (float)std::atof(v) : 2e-7f;
	}();
	return bias;
}

// PVR depth compare modes handled: 4 (greater) and 6 (greater or equal)
inline bool depthTieApplies(int depthMode)
{
	return depthMode == 4 || depthMode == 6;
}

// Polygons of constant depth (flat, facing the screen: backdrops, 2D layers) tie exactly on the PVR
// too, and the game relies on GREATER keeping the first one drawn: their fragments take exactly the
// depth pass depth (positive bias). Opaque GREATER polygons in perspective (court lines that overlap)
// only tie within rounding, which the PVR also resolves arbitrarily, pixel by pixel. For them the
// lighter fragment wins the tie (negative bias): where two line strips overlap, the white of one strip
// stays over the soft dark edge of the other, whatever the draw order. Such a fragment stores a depth
// up to the bias below the depth pass depth, so an EQUAL/LEQUAL layer drawn later over it would fail
// (not seen in VT). Punch-through, GEQUAL and Naomi2 polygons keep the exact PVR rule.
// VT_DEPTH_TIE_LIGHTER=0 snaps them all.
// A draw can hold several strips merged with primitive restarts: it is flat if any of its strips is.
template<typename Context, typename Poly>
inline bool depthTieFlat(const Poly& pp, const Context& ctx)
{
	if (pp.isNaomi2())
		return true;
	bool first = true;
	bool flat = true;
	float z = 0.f;
	for (unsigned i = pp.first; i < pp.first + pp.count; i++)
	{
		const unsigned v = ctx.idx[i];
		if (v == ~0u)
		{
			// end of a strip
			if (flat && !first)
				return true;
			first = true;
			flat = true;
			continue;
		}
		if (first) {
			z = ctx.verts[v].z;
			first = false;
		}
		else if (ctx.verts[v].z != z)
			flat = false;
	}
	return flat && !first;
}

inline bool depthTieLighter()
{
	static const bool lighter = [] {
		const char *v = std::getenv("VT_DEPTH_TIE_LIGHTER");
		return v == nullptr || std::atoi(v) != 0;
	}();
	return lighter;
}

// Bias passed to the colour pass shader for a polygon: 0 off, > 0 snap to the depth pass depth,
// < 0 lighter fragment wins (the depth compare must then be GEQUAL)
template<typename Context, typename Poly>
inline float depthTieShaderBias(bool opaque, const Poly& pp, const Context& ctx)
{
	if (depthTieLighter() && opaque && pp.isp.DepthMode == 4 && !depthTieFlat(pp, ctx))
		return -depthTieBias();
	return depthTieBias();
}
