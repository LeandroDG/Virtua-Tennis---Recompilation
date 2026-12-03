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
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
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
layout (set = 0, binding = 2) uniform sampler2D mulTex;
layout (set = 0, binding = 3) uniform sampler2D addTex;
layout (set = 0, binding = 4) uniform sampler2D colorTex;
// the net: texture coordinates of its triangles (3 per triangle, geometry 1) and its texture
layout (set = 0, binding = 5, std430) readonly buffer NetUVs { vec2 netUV[]; };
layout (set = 0, binding = 6) uniform sampler2D netTex;
// the opaque triangles (geometry 0): vertex positions (view space), indices, and smooth normals per
// triangle corner (averaged over the faces sharing the vertex: the game lights its models on the
// CPU, their normals don't reach the GPU)
layout (set = 0, binding = 7, std430) readonly buffer Positions { float vtxPos[]; };
layout (set = 0, binding = 8, std430) readonly buffer Indices { uint triIdx[]; };
layout (set = 0, binding = 9, std430) readonly buffer CornerNormals { float cornerN[]; };
// the court found by the compute shaders: up direction, and its layers (top layer height along up,
// depth of the layers below it, 1 if found)
layout (set = 0, binding = 10, std430) readonly buffer Ground { vec4 gUp; vec4 gGround; };

layout (push_constant) uniform pushBlock
{
	vec4 pixToPvrX;		// pvr.x = dot(xyz, (pixel.x, pixel.y, 1))
	vec4 pixToPvrY;		// w: cone radius of the sun rays on players and objects
	vec4 proj;			// fx, fy, cx, cy
	vec4 light;			// xyz: direction towards the light, w: shadow strength on non-horizontal surfaces
	vec4 up;			// world up direction, w = 1 if known
	vec4 misc;			// x: full-res pixels per low-res pixel, y: net texture texels per unit (0: no net texture), z: game ambient, w: shadow ray length
	vec4 fx;			// x/y: horizontal receiver smoothstep on dot(normal, up), z: AO strength, w: bounce strength
} pc;

// pc.up, or the court's normal when the court was found; the court's layers (see Ground)
vec4 UP;
vec4 GROUND;
void initGround()
{
	UP = gGround.z > 0.0 ? vec4(gUp.xyz, pc.up.w) : pc.up;
	GROUND = gGround;
}

#if BLUR_PASS == 0
layout (location = 0) out vec4 MulColor;
layout (location = 1) out vec4 AddColor;
#else
layout (location = 0) out vec4 FragColor;
#endif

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

// Whether the neighbour at depth wn lies on the same surface as the pixel (depth w), given the
// neighbour on the opposite side (wo, 0 if none): across a depth step (one body part in front of
// another, an object in front of the ground) the step is much larger than on the other side.
// A pixel whose two neighbours are both in front of it (or both behind) by similar large steps is a
// sliver of another surface showing through a crack between two parts: none of its neighbours
// count. (Ground under an overhanging object, a raised foot or a bench edge, also has both
// neighbours nearer, but by very different steps: its ground neighbour still counts.)
bool sameSurface(float wn, float w, float wo)
{
	if (wn == 0.0)
		return false;
	if (wo == 0.0)
		return true;
	float a = wn - w, b = wo - w;
	if (a * b > 0.0 && min(abs(a), abs(b)) > 0.005 * w && min(abs(a), abs(b)) > 0.25 * max(abs(a), abs(b)))
		return false;
	return abs(a) <= 2.0 * abs(b) + 0.002 * w;
}

// The court is drawn in layers a few cm apart (court lines lie under the court surface and still
// show on top): points of those layers are moved onto the top layer along their view ray, so that
// they reproject to the same pixel. Returns true for points on the ground.
// Raised court lines rise less than GROUND_BAND above the top layer.
const float GROUND_BAND = 0.08;
bool snapGround(inout vec3 P)
{
	if (GROUND.z == 0.0)
		return false;
	float h = dot(P, UP.xyz);
	float d = h - GROUND.x;
	if (d <= -GROUND.y || d >= GROUND_BAND || h >= 0.0)
		return false;
	P *= GROUND.x / h;
	return true;
}

// Full-res pixel centre sampled by low-res pixel q
vec2 lowToFull(vec2 q)
{
	return floor((q + 0.5) * pc.misc.x) + 0.5;
}

// Light let through by the net along a ray towards the light (1: no net crossed). Its texture's
// alpha is the thread (1) or a hole (0), read at the mip level of the footprint (view-space size of
// a pixel at the receiver). hit: whether the ray crossed the net at all.
float netTransmission(vec3 origin, vec3 L, float tMax, float footprint, out bool hit)
{
	hit = false;
	rayQueryEXT rq;
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsCullOpaqueEXT, 0xFF, origin, 0.02, L, tMax);
	float transmitted = 1.0;
	while (rayQueryProceedEXT(rq))
		if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT)
		{
			hit = true;
			int prim = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
			if (netUV[prim * 3].x > 1e8)
				transmitted = 0.0;	// the tape
			else if (pc.misc.y > 0.0)
			{
				vec2 bc = rayQueryGetIntersectionBarycentricsEXT(rq, false);
				vec2 uv = netUV[prim * 3] * (1.0 - bc.x - bc.y) + netUV[prim * 3 + 1] * bc.x + netUV[prim * 3 + 2] * bc.y;
				float lod = log2(max(footprint * pc.misc.y, 1.0));
				transmitted *= 1.0 - 0.9 * textureLod(netTex, uv, lod).a;
			}
			else
				transmitted *= 0.6;
		}
	return transmitted;
}

#if BLUR_PASS == 0
// Closest hit distance along a ray, or -1
float traceClosest(vec3 origin, vec3 dir, float tMax)
{
	rayQueryEXT rq;
	// (the net, not opaque, is left out)
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsCullNoOpaqueEXT, 0xFF, origin, 0.2, dir, tMax);
	while (rayQueryProceedEXT(rq))
		;
	if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT)
		return -1.0;
	return rayQueryGetIntersectionTEXT(rq, true);
}

// How horizontal the triangle seen at P is: |dot(face normal, up)|, or -1 when the camera ray doesn't
// land on P's surface
float triangleUp(vec3 P)
{
	float dist = length(P);
	rayQueryEXT rq;
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsCullNoOpaqueEXT, 0xFF, vec3(0.0), 0.5, P / dist, dist * 1.03 + 2.0);
	while (rayQueryProceedEXT(rq))
		;
	if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT)
		return -1.0;
	if (abs(rayQueryGetIntersectionTEXT(rq, true) - dist) > 0.02 * dist + 0.5)
		return -1.0;
	int prim = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
	vec3 v[3];
	for (int k = 0; k < 3; k++)
	{
		uint i = triIdx[prim * 3 + k];
		v[k] = vec3(vtxPos[i * 3u], vtxPos[i * 3u + 1u], vtxPos[i * 3u + 2u]);
	}
	vec3 fn = cross(v[1] - v[0], v[2] - v[0]);
	return dot(fn, fn) > 1e-12 ? abs(dot(normalize(fn), UP.xyz)) : -1.0;
}

// The opaque surface seen at P: its smooth normal (facing the camera) and a shadow ray origin moved
// off the flat triangle towards the curved surface its vertex normals describe (Hanika 2021, "Hacking
// the shadow terminator"), so that the low-poly faces don't show in the shadows they cast on
// themselves. False when the camera ray doesn't land on P's surface.
bool smoothSurface(vec3 P, out vec3 ns, out vec3 origin)
{
	ns = vec3(0.0);
	origin = P;
	float dist = length(P);
	vec3 dir = P / dist;
	rayQueryEXT rq;
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsCullNoOpaqueEXT, 0xFF, vec3(0.0), 0.5, dir, dist * 1.03 + 2.0);
	while (rayQueryProceedEXT(rq))
		;
	if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT)
		return false;
	float t = rayQueryGetIntersectionTEXT(rq, true);
	if (abs(t - dist) > 0.02 * dist + 0.5)
		return false;
	int prim = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
	vec2 bc = rayQueryGetIntersectionBarycentricsEXT(rq, true);
	float b[3] = float[3](1.0 - bc.x - bc.y, bc.x, bc.y);
	vec3 v[3], nv[3];
	for (int k = 0; k < 3; k++)
	{
		uint i = triIdx[prim * 3 + k];
		v[k] = vec3(vtxPos[i * 3u], vtxPos[i * 3u + 1u], vtxPos[i * 3u + 2u]);
		int c = (prim * 3 + k) * 3;
		nv[k] = vec3(cornerN[c], cornerN[c + 1], cornerN[c + 2]);
		ns += b[k] * nv[k];
	}
	if (dot(ns, ns) < 1e-8)
		return false;
	float flip = dot(ns, dir) > 0.0 ? -1.0 : 1.0;
	ns = normalize(ns) * flip;
	vec3 hit = b[0] * v[0] + b[1] * v[1] + b[2] * v[2];
	origin = vec3(0.0);
	for (int k = 0; k < 3; k++)
	{
		vec3 nk = nv[k] * flip;
		vec3 tmp = hit - v[k];
		tmp -= min(dot(tmp, nk), 0.0) * nk;
		origin += b[k] * (v[k] + tmp);
	}
	return true;
}

// Colour of a view-space point if it is the visible surface at its pixel (screen-space radiance)
bool colorAt(vec3 X, out vec3 color)
{
	color = vec3(0.0);
	if (X.z < 1.0)
		return false;
	vec2 pvr = X.xy * pc.proj.xy / X.z + pc.proj.zw;
	vec2 pix = vec2((pvr.x - pc.pixToPvrX.z) / pc.pixToPvrX.x, (pvr.y - pc.pixToPvrY.z) / pc.pixToPvrY.y);
	float w = wAt(pix);
	if (w == 0.0 || abs(w - X.z) > 0.03 * X.z + 1.0)
		return false;
	color = texelFetch(colorTex, ivec2(pix), 0).rgb;
	return true;
}

// Pass 1, at reduced resolution (about 1080p):
// MulColor = sun shadow * ambient occlusion, AddColor = bounce light
void main()
{
	initGround();
	vec2 lc = floor(gl_FragCoord.xy);
	vec2 c = lowToFull(lc);
	float w = wAt(c);
	MulColor = vec4(1.0);
	AddColor = vec4(0.0);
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
	const bool onGround = snapGround(P);
	w = P.z;
	vec3 origin = P + n * (0.3 + 0.002 * w);
	const float bayer[16] = float[16](0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5);
	uvec2 ic = uvec2(lc) & 3u;
	float rot = 6.2831853 * (bayer[ic.y * 4u + ic.x] + 0.5) / 16.0;
	// AO and contact rays: a random rotation per pixel. With the 16 phases of the pattern above, thin
	// legs were only hit along a few fixed directions: radial streaks on the ground around them
	float rotAO = 6.2831853 * fract(sin(dot(lc, vec2(12.9898, 78.233))) * 43758.5453);
	// horizontal surfaces: court, ground, seats (none until the up direction is known, e.g. right
	// after a scene change)
	float horizontal = 0.0;
	if (UP.w > 0.0)
	{
		// Next to an object standing on the ground (a shoe), the neighbour chosen above can be on the
		// object: the ground pixels around it would get its normal and no shadow, a light gap that
		// detaches the shadow from the feet. The ground is horizontal with any pair of neighbours
		// that are on it: the most horizontal of the four pairs decides.
		vec3 xs[2] = vec3[2](wr != 0.0 ? viewAt(c + vec2(1, 0), wr) - P : dx, wl != 0.0 ? P - viewAt(c - vec2(1, 0), wl) : dx);
		vec3 ys[2] = vec3[2](wd != 0.0 ? viewAt(c + vec2(0, 1), wd) - P : dy, wu != 0.0 ? P - viewAt(c - vec2(0, 1), wu) : dy);
		// Only neighbours on the pixel's own surface: along the edge where one body part covers
		// another (a collar, a knuckle), a pair with a neighbour on the part behind gave a false,
		// up-facing normal: those edges were taken for the ground and drew thin dark lines (full
		// strength occlusion from right next to the surface).
		const float w0 = wAt(c);
		bool xOk[2] = bool[2](sameSurface(wr, w0, wl), sameSurface(wl, w0, wr));
		bool yOk[2] = bool[2](sameSurface(wd, w0, wu), sameSurface(wu, w0, wd));
		// (none valid, e.g. a 1-pixel sliver: not horizontal; n came from the same neighbours)
		vec3 bestN = n;
		float bestUp = -1.0;
		for (int i = 0; i < 2; i++)
			for (int j = 0; j < 2; j++)
			{
				if (!xOk[i] || !yOk[j])
					continue;
				vec3 m = normalize(cross(xs[i], ys[j]));
				if (dot(m, P) > 0.0)
					m = -m;
				if (dot(m, UP.xyz) > bestUp)
				{
					bestUp = dot(m, UP.xyz);
					bestN = m;
				}
			}
		horizontal = smoothstep(pc.fx.x, pc.fx.y, bestUp);
		// Off the court plane, the triangle the camera sees has the last word: where a part shows
		// through a crack between two others (a shoulder seam) no pair of neighbours is reliable
		if (horizontal > 0.0 && !onGround)
		{
			float tu = triangleUp(P);
			if (tu >= 0.0)
				horizontal = min(horizontal, smoothstep(pc.fx.x, pc.fx.y, tu));
		}
		if (horizontal > 0.0)
			n = bestN;
		if (onGround)
		{
			// (the depth steps between the layers would tilt the normal)
			horizontal = 1.0;
			n = UP.xyz;
		}
	}
	// Players and objects: their smooth surface (the depth gives each triangle its flat normal: the
	// shadows they cast on themselves showed the faces)
	vec3 ns = n;
	vec3 smoothOrigin = P;
	bool smoothOK = horizontal < 1.0 && pc.light.w > 0.0 && smoothSurface(P, ns, smoothOrigin);
	vec3 mul = vec3(1.0);
	vec3 add = vec3(0.0);
	float netStrength = 0.0;	// alpha of MulColor, see the net above

	// Sun shadow. The game lights its models with ambient + max(0, n.l) (see aot_rt_capture.h):
	// a point in shadow only keeps the ambient part. Horizontal surfaces get the full effect,
	// others (players, objects, already lit by the game) the light.w part.
	vec3 L = normalize(pc.light.xyz);
	float ndl = dot(smoothOK ? normalize(mix(ns, n, horizontal)) : n, L);
	// (not on flat billboards facing the camera, like the photos behind the player cards)
	float receiver = max(horizontal, pc.light.w * (1.0 - smoothstep(0.998, 0.9995, abs(n.z))));
	if (ndl > 0.02 && receiver > 0.0 && pc.misc.z < 0.99)
	{
		float shadowed = pc.misc.z / min(1.0, pc.misc.z + ndl);
		// Soft shadows: rays spread over a cone the size of a light source (~0.7 deg), the pattern
		// rotated per pixel (4x4 Bayer) so that neighbouring pixels sample different directions
		vec3 t1 = normalize(abs(L.x) < 0.9 ? cross(L, vec3(1, 0, 0)) : cross(L, vec3(0, 1, 0)));
		vec3 t2 = cross(L, t1);
		// Players and objects: a much wider cone (soft shadows, like the game's own shading: in the
		// close-ups of the player cards sharp ones looked harsh), with more rays for it; and close
		// hits are skipped: their low-poly faces near the light's grazing angle would show their facets
		const int RAYS = horizontal < 1.0 ? 8 : 4;
		const float coneRadius = mix(pc.pixToPvrY.w, 0.012, horizontal);
		const float tMin = mix(0.8, 0.02, horizontal);
		// On non-horizontal surfaces only close occluders count (an arm or a racket on the body,
		// ~1.5 m): backdrops (e.g. the photos behind the player cards) would show far shadows
		float tMax = mix(15.0, pc.misc.w, horizontal);
		// Rays leave the ground from just above it (towards the light, they can't hit it again):
		// a larger gap would detach the shadows from the feet
		vec3 shadowOrigin = smoothOK && horizontal == 0.0 ? smoothOrigin + ns * (0.05 + 0.0005 * w)
				: P + n * mix(0.3 + 0.002 * w, 0.03 + 0.0003 * w, horizontal);
		float blocked = 0.0;
		for (int i = 0; i < RAYS; i++)
		{
			float r = coneRadius * sqrt((float(i) + 0.5) / float(RAYS));
			float a = rot + float(i) * 2.3999632;
			vec3 dir = normalize(L + (t1 * cos(a) + t2 * sin(a)) * r);
			// opaque casters (the net, not opaque, is left out)
			rayQueryEXT rq;
			rayQueryInitializeEXT(rq, tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullNoOpaqueEXT, 0xFF, shadowOrigin, tMin, dir, tMax);
			while (rayQueryProceedEXT(rq))
				;
			if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT)
				blocked += 1.0;
		}
		// (fading out towards the game's own terminator, where the faces' normals vary the most)
		float fade = mix(smoothstep(0.05, 0.35, ndl), 1.0, horizontal);
		mul *= 1.0 - (1.0 - shadowed) * receiver * fade * blocked / float(RAYS);

		// The net: traced again by pass 2 at full resolution where this ray crossed it (its mesh is
		// finer than these pixels). Alpha: the shadow's strength there, 0 elsewhere.
		bool netHit;
		netTransmission(shadowOrigin, L, tMax, 1.0, netHit);
		if (netHit)
			netStrength = max((1.0 - shadowed) * receiver, 0.004);
	}

	// Ambient occlusion and one bounce of light: cosine-weighted rays over the hemisphere. Close
	// hits occlude; hits on visible surfaces bring their colour (screen-space radiance)
	if (pc.fx.z > 0.0 || pc.fx.w > 0.0)
	{
		vec3 t1 = normalize(abs(n.x) < 0.9 ? cross(n, vec3(1, 0, 0)) : cross(n, vec3(0, 1, 0)));
		vec3 t2 = cross(n, t1);
		const int RAYS = 4;
		const float aoRadius = 6.0;		// ~60 cm
		const float bounceRadius = 40.0;
		const float contactRadius = 4.0;	// ~40 cm
		float occlusion = 0.0;
		float contact = 0.0;
		vec3 bounce = vec3(0.0);
		// Hits on the court itself (its layers, raised lines) don't occlude the ground: only what
		// rises above GROUND_BAND does. (A larger margin left a light ring around the feet: the
		// grazing contact rays below reach that height only ~0.85 units away from a shoe.)
		const float minHitHeight = GROUND_BAND + 0.02;
		// from just above the ground, like the shadow rays (under a shoe sole the gap is small)
		vec3 aoOrigin = P + n * mix(0.3 + 0.002 * w, 0.03 + 0.0003 * w, horizontal);
		for (int i = 0; i < RAYS; i++)
		{
			float r = sqrt((float(i) + 0.5) / float(RAYS));
			float a = rotAO + float(i) * 2.3999632;
			vec3 dir = normalize((t1 * cos(a) + t2 * sin(a)) * r + n * sqrt(1.0 - r * r));
			float t = traceClosest(aoOrigin, dir, bounceRadius);
			if (t < 0.0)
				continue;
			if (horizontal == 0.0 || dot(aoOrigin + dir * t - P, n) > minHitHeight)
				occlusion += max(1.0 - t / aoRadius, 0.0);
			vec3 hitColor;
			if (pc.fx.w > 0.0 && colorAt(aoOrigin + dir * t, hitColor))
				bounce += hitColor;
		}
		// (weaker on players and objects: their flat triangles would show)
		mul *= 1.0 - pc.fx.z * mix(0.4, 1.0, horizontal) * occlusion / float(RAYS);
		// contact shadow on the ground: what touches it (feet, chair legs, a bag) stays grounded
		// even when the sun shadow falls elsewhere
		if (horizontal > 0.0 && pc.fx.z > 0.0)
		{
			// a ring of short grazing rays (~20 deg above the ground) finds what stands next to
			// the point (the hemisphere rays above mostly go up and miss a shoe)
			const int CONTACT_RAYS = 16;	// (fewer show as spokes around thin legs)
			for (int i = 0; i < CONTACT_RAYS; i++)
			{
				float a = rotAO + float(i) * (6.2831853 / float(CONTACT_RAYS));
				vec3 dir = normalize(t1 * cos(a) + t2 * sin(a) + n * 0.36);
				float t = traceClosest(aoOrigin, dir, contactRadius);
				if (t > 0.0 && dot(aoOrigin + dir * t - P, n) > minHitHeight)
					contact += 1.0 - t / contactRadius;
			}
			mul *= 1.0 - min(pc.fx.z * 1.8, 0.9) * horizontal * min(contact / float(CONTACT_RAYS) * 2.0, 1.0);
		}
		if (pc.fx.w > 0.0)
			add += texelFetch(colorTex, ivec2(c), 0).rgb * bounce * (pc.fx.w / float(RAYS));
	}

	// Where the net's shadow falls on the court: from the court point behind this pixel along the
	// view ray, whatever this pixel shows (next to the net's base it mostly shows the net itself)
	if (GROUND.z > 0.0 && pc.misc.z < 0.99 && dot(P, UP.xyz) < 0.0)
	{
		vec3 G = P * (GROUND.x / dot(P, UP.xyz));
		bool groundNetHit;
		netTransmission(G + UP.xyz * (0.03 + 0.0003 * G.z), normalize(pc.light.xyz), pc.misc.w, 1.0, groundNetHit);
		if (groundNetHit)
			netStrength = max(netStrength, 0.004);
	}
	MulColor = vec4(mul, netStrength);
	// alpha: whether this is a horizontal receiver, for pass 2
	AddColor = vec4(add, horizontal);
}
#else
// Pass 2: full-res depth-aware upsample over 5x5 low-res pixels, weights (0.5, 1, 1, 1, 0.5) per
// axis: every phase of the 4x4 rotation pattern gets the same weight, so the pattern averages out.
// BLUR_PASS 1: multiplied onto the color, 2: added.
void main()
{
	initGround();
	vec2 c = floor(gl_FragCoord.xy) + 0.5;
	float w = wAt(c);
	FragColor = vec4(BLUR_PASS == 1 ? 1.0 : 0.0);
	if (w == 0.0)
		return;
	vec3 P = viewAt(c, w);
	const bool onGround = snapGround(P);
	w = P.z;
	// Whether this pixel is a horizontal receiver (the ground), like pass 1 decides it: the most
	// horizontal of the normals from its four pairs of neighbours
	float horizontal = onGround ? 1.0 : 0.0;
	if (!onGround && UP.w > 0.0)
	{
		vec3 Pc = viewAt(c, wAt(c));
		float wr = wAt(c + vec2(1, 0)), wl = wAt(c - vec2(1, 0));
		float wd = wAt(c + vec2(0, 1)), wu = wAt(c - vec2(0, 1));
		vec3 xs[2] = vec3[2](viewAt(c + vec2(1, 0), wr) - Pc, Pc - viewAt(c - vec2(1, 0), wl));
		vec3 ys[2] = vec3[2](viewAt(c + vec2(0, 1), wd) - Pc, Pc - viewAt(c - vec2(0, 1), wu));
		float bestUp = -1.0;
		for (int i = 0; i < 2; i++)
			for (int j = 0; j < 2; j++)
				// (only neighbours on the same surface, as in pass 1)
				if ((i == 0 ? sameSurface(wr, Pc.z, wl) : sameSurface(wl, Pc.z, wr)) && (j == 0 ? sameSurface(wd, Pc.z, wu) : sameSurface(wu, Pc.z, wd)))
				{
					vec3 m = normalize(cross(xs[i], ys[j]));
					bestUp = max(bestUp, abs(dot(m, UP.xyz)));
				}
		horizontal = smoothstep(pc.fx.x, pc.fx.y, bestUp);
	}
	vec2 b = floor(c / pc.misc.x);
	// Where pass 1 traced this very pixel (output at its resolution), its class is the one pass 1
	// settled on, including the camera ray's check of the triangle: the neighbours alone would put
	// a body-part seam back among the ground, its samples (correctly not ground) would all weigh 0
	// and the seam would show one unfiltered sample
	if (!onGround && UP.w > 0.0 && all(equal(lowToFull(b), c)))
		horizontal = texelFetch(addTex, ivec2(b), 0).a;
	vec3 sum = vec3(0.0);
	float weights = 0.0;
	// fallback: the closest sample in depth
	vec3 closest = FragColor.rgb;
	float closestDist = 1e30;
	for (int y = -2; y <= 2; y++)
		for (int x = -2; x <= 2; x++)
		{
			vec2 q = b + vec2(x, y);
			vec2 fq = lowToFull(q);
			float wq = wAt(fq);
			if (wq == 0.0)
				continue;
			vec3 Pq = viewAt(fq, wq);
			const bool qOnGround = snapGround(Pq);
			float box = (abs(x) == 2 ? 0.5 : 1.0) * (abs(y) == 2 ? 0.5 : 1.0);
			// both on the ground plane: same surface
			float k = onGround && qOnGround ? box : box * clamp(1.0 - abs(Pq.z - w) / (0.02 * w), 0.0, 1.0);
			// Only samples that pass 1 classed the same way (horizontal or not, AddColor's alpha): at
			// the foot of a shoe, a chair leg or a post, the ground's samples next to the object get
			// partly its normal and almost no shadow, a light rim around everything standing on the
			// grass. (The ground plane, when found, classes them by height instead.)
			if (!(onGround && qOnGround))
				k *= clamp(1.0 - 2.0 * abs(texelFetch(addTex, ivec2(q), 0).a - horizontal), 0.0, 1.0);
#if BLUR_PASS == 1
			vec3 v = texelFetch(mulTex, ivec2(q), 0).rgb;
#else
			vec3 v = texelFetch(addTex, ivec2(q), 0).rgb;
#endif
			sum += v * k;
			weights += k;
			if (abs(x) <= 1 && abs(y) <= 1 && abs(Pq.z - w) < closestDist)
			{
				closestDist = abs(Pq.z - w);
				closest = v;
			}
		}
	FragColor = vec4(weights > 0.05 ? sum / weights : closest, 1.0);
#if BLUR_PASS == 1
	// The net's shadow, at full resolution, where a low-res neighbour's ray crossed the net
	float strength = 0.0;
	for (int y = -2; y <= 2; y++)
		for (int x = -2; x <= 2; x++)
			strength = max(strength, texelFetch(mulTex, ivec2(b) + ivec2(x, y), 0).a);
	if (strength > 0.0 && onGround)
	{
		// the ground: same lighting model as pass 1 (a point in shadow keeps the ambient part)
		float ndl = dot(UP.xyz, normalize(pc.light.xyz));
		strength = ndl > 0.02 ? 1.0 - pc.misc.z / min(1.0, pc.misc.z + ndl) : 0.0;
	}
	if (strength > 0.0 && pc.misc.z < 0.99)
	{
		vec3 L = normalize(pc.light.xyz);
		vec3 n = onGround ? UP.xyz : vec3(0.0);
		vec3 origin = P + (onGround ? n * (0.03 + 0.0003 * w) : -normalize(P) * (0.3 + 0.002 * w));
		bool hit;
		float t = netTransmission(origin, L, pc.misc.w, w * pc.pixToPvrX.x / pc.proj.x, hit);
		// The net only blocks the sun's light: where another shadow already falls (a net post's),
		// it adds nothing
		FragColor.rgb = mix(FragColor.rgb, min(FragColor.rgb, vec3(1.0 - strength)), 1.0 - t);
	}
#endif
}
#endif
)";

// The frame's opaque casters are built on the GPU from the drawer's buffer (ctx.verts, ctx.idx), one
// kernel per step (KERNEL), each dispatch reading what the previous ones wrote:
//  0 unproject: view-space position per vertex (x = NaN outside the w range: the triangles using it
//    are inactive in the acceleration structure); one extra vertex, always NaN, for inactive triangles
//  1 bounds: bounding box of the untextured ranges (the 3D tutorial props are left out)
//  12-13 where each index's strip starts (after a primitive restart or at its range's start): an
//    inclusive max-scan per block of 256 indices (12), then over the blocks (13). (The opaque
//    polygons' strips are merged into long ones joined by repeated vertices: scanning back from
//    each index to its strip's start would cost the square of their length.)
//  2 strips: triangle j of a range's strips into slot triPrefix + j - 2, or an inactive triangle
//  3-9 the court (only when the up direction is established): 3 flat triangles below the camera,
//    4 the 64 largest as candidate planes, 5 the area on each candidate's plane, 6 the court's plane
//    and the up direction, 7 area per 0.1 unit of height, 8 the court's top layer, 9 the triangles of
//    the other layers made inactive
//  10-11 smooth normals per triangle corner: the corners at the same position (to 0.005 units) are
//    chained in a hash table (10), each corner averages the faces on its chain within 60 deg (11)
// Same steps and thresholds as the CPU version they replace (apply() before the GPU version).
static const char RTPrepShader[] = R"(#version 460
layout (local_size_x = 256) in;

layout (set = 0, binding = 0, std430) readonly buffer MainData { uint mainData[]; };
struct Range { uint first; uint count; uint idxPrefix; uint triPrefix; uint flags; uint pad0; uint pad1; uint pad2; };
layout (set = 0, binding = 1, std430) readonly buffer Ranges { Range ranges[]; };
layout (set = 0, binding = 2, std430) buffer Positions { float pos[]; };
layout (set = 0, binding = 3, std430) buffer TriIdx { uint triIdx[]; };
// per range: max of the ordered x/y/z, max of their complement (= -min - 1)
layout (set = 0, binding = 4, std430) buffer Bounds { int bounds[]; };
struct Flat { vec4 nd; vec4 at; };	// normal, plane distance; area, triangle (bits)
layout (set = 0, binding = 5, std430) buffer Flats { Flat flats[]; };
layout (set = 0, binding = 6, std430) buffer Misc
{
	vec4 gUp;		// the court's up direction (w: unused)
	vec4 gGround;	// top layer height, its depth + 0.1, valid, top of the thin layers above it
	uint flatCount;
	uint seedCount;
	uint groundPlane;
	int planeBin;
	float groundPlaneH;
	float groundLow;
	uint pad0;
	uint pad1;
	uint seeds[64];
	vec4 seedRes[64];	// area, sum of the area-weighted normals
	uint hist[44];		// float bits, bins planeBin - 21 .. planeBin + 21
};
layout (set = 0, binding = 7, std430) buffer Heads { uint heads[]; };
layout (set = 0, binding = 8, std430) buffer Next { uint nextCorner[]; };
layout (set = 0, binding = 9, std430) buffer CornerN { float cornerN[]; };
// per index: the position where its strip starts, max-scanned within its block of 256
layout (set = 0, binding = 10, std430) buffer StripScan { int stripScan[]; };
// per block of 256 indices: the max of the strip starts in it (13: of the previous blocks)
layout (set = 0, binding = 11, std430) buffer BlockScan { int blockScan[]; };

layout (push_constant) uniform pushBlock
{
	uint vertCount;		// (vertex vertCount: the NaN one)
	uint idxBase;		// ctx.idx in mainData
	uint rangeCount;
	uint totalIdx;
	uint maxTris;
	uint hashMask;
	uint vertexWords;	// sizeof(Vertex) / 4
	uint pad1;
	vec4 cam;			// cx, cy, fx, fy
	vec4 up;			// the camera's up estimate
} pc;

const int HIST_CENTER = 21;
const int HIST_BINS = 43;

vec3 P(uint v) { return vec3(pos[v * 3u], pos[v * 3u + 1u], pos[v * 3u + 2u]); }
bool valid(uint v) { return (floatBitsToUint(pos[v * 3u]) & 0x7fffffffu) <= 0x7f800000u; }	// (not NaN)
bool triActive(uint t) { return triIdx[t * 3u] != pc.vertCount; }
uint idxAt(uint i) { return mainData[pc.idxBase + i]; }

uint findRange(uint t)
{
	uint lo = 0u, hi = pc.rangeCount - 1u;
	while (lo < hi)
	{
		uint mid = (lo + hi + 1u) >> 1;
		if (ranges[mid].idxPrefix <= t)
			lo = mid;
		else
			hi = mid - 1u;
	}
	return lo;
}

// float <-> int with the same order
int orderedInt(float f) { int i = floatBitsToInt(f); return i >= 0 ? i : i ^ 0x7fffffff; }
float orderedFloat(int i) { return intBitsToFloat(i >= 0 ? i : i ^ 0x7fffffff); }

vec3 faceNormal(uint t)
{
	vec3 p0 = P(triIdx[t * 3u]), p1 = P(triIdx[t * 3u + 1u]), p2 = P(triIdx[t * 3u + 2u]);
	return cross(p1 - p0, p2 - p0);	// (length: twice the area)
}

// A flat horizontal triangle below the camera: its height and area
bool flatHeight(uint t, vec3 up, out float h, out float area)
{
	h = 0.0;
	area = 0.0;
	if (!triActive(t))
		return false;
	vec3 p0 = P(triIdx[t * 3u]), p1 = P(triIdx[t * 3u + 1u]), p2 = P(triIdx[t * 3u + 2u]);
	vec3 nrm = cross(p1 - p0, p2 - p0);
	float len = length(nrm);
	if (len < 1e-4 || abs(dot(nrm / len, up)) < 0.995)
		return false;
	float h0 = dot(p0, up), h1 = dot(p1, up), h2 = dot(p2, up);
	if (max(h0, max(h1, h2)) - min(h0, min(h1, h2)) > 0.05 || h0 > -3.0)
		return false;
	h = (h0 + h1 + h2) / 3.0;
	area = len / 2.0;
	return true;
}

int lroundf(float v) { return int(v >= 0.0 ? floor(v + 0.5) : -floor(-v + 0.5)); }
// the corner's position to 0.005 units, 21 bits per axis
uvec2 cornerKey(uint c)
{
	vec3 p = P(triIdx[c]) * 200.0;
	uint qx = uint(lroundf(p.x)) & 0x1fffffu, qy = uint(lroundf(p.y)) & 0x1fffffu, qz = uint(lroundf(p.z)) & 0x1fffffu;
	return uvec2(qx | (qy << 21), (qy >> 11) | (qz << 10));
}
uint hashKey(uvec2 k)
{
	uint h = k.x * 0x9E3779B1u ^ (k.y + 0x7F4A7C15u) * 0x85EBCA77u;
	h ^= h >> 15;
	h *= 0x2C1B3C6Du;
	h ^= h >> 13;
	return h & pc.hashMask;
}

#if KERNEL == 7
// the court's triangles all fall in a few bins: summed per workgroup first (global atomics on
// the same addresses from every thread cost ~1 ms)
shared uint sHist[HIST_BINS];
void sharedAddFloat(uint i, float v)
{
	uint old = sHist[i];
	while (true)
	{
		uint prev = atomicCompSwap(sHist[i], old, floatBitsToUint(uintBitsToFloat(old) + v));
		if (prev == old)
			break;
		old = prev;
	}
}
void globalAddFloat(uint i, float v)
{
	uint old = hist[i];
	while (true)
	{
		uint prev = atomicCompSwap(hist[i], old, floatBitsToUint(uintBitsToFloat(old) + v));
		if (prev == old)
			break;
		old = prev;
	}
}
#endif

#if KERNEL == 12 || KERNEL == 13
shared int scanTmp[256];
#endif
#if KERNEL == 4
shared uint digitHist[256];
shared uint sPrefix, sMask, sNeed, sGt, sEq;
#endif
#if KERNEL == 5
shared float sArea[256];
shared vec3 sSum[256];
#endif

void main()
{
	const uint gid = gl_GlobalInvocationID.x;
#if KERNEL == 0
	if (gid > pc.vertCount)
		return;
	const float NaN = uintBitsToFloat(0x7fc00000u);
	vec3 p = vec3(NaN);
	if (gid < pc.vertCount)
	{
		float sx = uintBitsToFloat(mainData[gid * pc.vertexWords]);
		float sy = uintBitsToFloat(mainData[gid * pc.vertexWords + 1u]);
		float z = uintBitsToFloat(mainData[gid * pc.vertexWords + 2u]);
		float w = z > 0.0 ? 1.0 / z : 0.0;
		if (w >= 2.0 && w <= 5000.0)
			p = vec3((sx - pc.cam.x) * w / pc.cam.z, (sy - pc.cam.y) * w / pc.cam.w, w);
	}
	pos[gid * 3u] = p.x;
	pos[gid * 3u + 1u] = p.y;
	pos[gid * 3u + 2u] = p.z;

#elif KERNEL == 1
	if (gid >= pc.totalIdx)
		return;
	uint r = findRange(gid);
	if ((ranges[r].flags & 1u) == 0u)
		return;
	uint v = idxAt(ranges[r].first + gid - ranges[r].idxPrefix);
	if (v >= pc.vertCount || !valid(v))
		return;
	vec3 p = P(v);
	for (int k = 0; k < 3; k++)
	{
		int o = orderedInt(p[k]);
		atomicMax(bounds[r * 6u + uint(k)], o);
		atomicMax(bounds[r * 6u + 3u + uint(k)], ~o);
	}

#elif KERNEL == 2
	if (gid >= pc.totalIdx)
		return;
	uint r = findRange(gid);
	Range R = ranges[r];
	uint j = gid - R.idxPrefix;
	if (j < 2u)
		return;
	uint slot = R.triPrefix + j - 2u;
	uvec3 tri = uvec3(pc.vertCount);
	// The 3D tutorial props (joystick, buttons, the arrow of "how to play") are untextured opaque
	// models drawn into the scene: they mustn't cast shadows. (The ball, also untextured, is ~1 unit.
	// No upper size: the shot arrow of VT2's "how to play" spans more than 5 m.)
	bool prop = false;
	if ((R.flags & 1u) != 0u && bounds[r * 6u] != int(0x80000000u))
	{
		float size = -1e30;
		for (uint k = 0u; k < 3u; k++)
			size = max(size, orderedFloat(bounds[r * 6u + k]) - orderedFloat(~bounds[r * 6u + 3u + k]));
		prop = size > 2.0;
	}
	uint v = idxAt(R.first + j);
	if (!prop && v < pc.vertCount)
	{
		// position in the strip: the indices since the last primitive restart or the range's start
		const int stripStart = max(stripScan[gid], gl_WorkGroupID.x > 0u ? blockScan[gl_WorkGroupID.x] : -1);
		const uint s = gid - uint(stripStart);
		if (s >= 2u)
		{
			uint a = idxAt(R.first + j - 2u), b = idxAt(R.first + j - 1u);
			if ((s & 1u) != 0u)
			{
				uint tmp = a;
				a = b;
				b = tmp;
			}
			if (a != b && b != v && a != v && valid(a) && valid(b) && valid(v))
				tri = uvec3(a, b, v);
		}
	}
	triIdx[slot * 3u] = tri.x;
	triIdx[slot * 3u + 1u] = tri.y;
	triIdx[slot * 3u + 2u] = tri.z;

#elif KERNEL == 3
	if (gid >= pc.maxTris || !triActive(gid))
		return;
	vec3 p0 = P(triIdx[gid * 3u]), p1 = P(triIdx[gid * 3u + 1u]), p2 = P(triIdx[gid * 3u + 2u]);
	vec3 nrm = cross(p1 - p0, p2 - p0);
	float len = length(nrm);
	if (len < 1e-4 || dot(p0, pc.up.xyz) > -3.0)
		return;
	if (dot(nrm, pc.up.xyz) < 0.0)
		nrm = -nrm;
	nrm /= len;
	if (dot(nrm, pc.up.xyz) > 0.99)
	{
		uint i = atomicAdd(flatCount, 1u);
		flats[i].nd = vec4(nrm, dot(nrm, (p0 + p1 + p2) / 3.0));
		flats[i].at = vec4(len / 2.0, uintBitsToFloat(gid), 0.0, 0.0);
	}

#elif KERNEL == 4
	// one workgroup: the 64 largest flat triangles (radix select on the area's bits, 8 at a time)
	const uint F = flatCount;
	const uint tid = gl_LocalInvocationID.x;
	if (F <= 64u)
	{
		for (uint i = tid; i < F; i += 256u)
			seeds[i] = i;
		if (tid == 0u)
			seedCount = F;
		return;
	}
	if (tid == 0u)
	{
		sPrefix = 0u;
		sMask = 0u;
		sNeed = 64u;
		sGt = 0u;
		sEq = 0u;
	}
	for (int shift = 24; shift >= 0; shift -= 8)
	{
		digitHist[tid] = 0u;
		barrier();
		for (uint i = tid; i < F; i += 256u)
		{
			uint b = floatBitsToUint(flats[i].at.x);
			if ((b & sMask) == sPrefix)
				atomicAdd(digitHist[(b >> uint(shift)) & 255u], 1u);
		}
		barrier();
		if (tid == 0u)
		{
			uint acc = 0u;
			for (int d = 255; d >= 0; d--)
			{
				if (acc + digitHist[d] >= sNeed)
				{
					sPrefix |= uint(d) << uint(shift);
					sMask |= 255u << uint(shift);
					sNeed -= acc;
					break;
				}
				acc += digitHist[d];
			}
		}
		barrier();
	}
	// sPrefix: the 64th largest area; 64 - sNeed areas are larger, sNeed of the equal ones are taken
	const uint threshold = sPrefix;
	const uint above = 64u - sNeed;
	for (uint i = tid; i < F; i += 256u)
	{
		uint b = floatBitsToUint(flats[i].at.x);
		if (b > threshold)
			seeds[atomicAdd(sGt, 1u)] = i;
		else if (b == threshold)
		{
			uint e = atomicAdd(sEq, 1u);
			if (e < sNeed)
				seeds[above + e] = i;
		}
	}
	if (tid == 0u)
		seedCount = 64u;

#elif KERNEL == 5
	// one workgroup per candidate plane: the flat triangles on it (vertices within 3 cm)
	const uint s = gl_WorkGroupID.x;
	const uint tid = gl_LocalInvocationID.x;
	if (s >= seedCount)
		return;
	const Flat seed = flats[seeds[s]];
	float area = 0.0;
	vec3 sum = vec3(0.0);
	for (uint f = tid; f < flatCount; f += 256u)
	{
		const Flat fl = flats[f];
		if (dot(fl.nd.xyz, seed.nd.xyz) < 0.9995)
			continue;
		uint t = floatBitsToUint(fl.at.y);
		bool on = true;
		for (uint k = 0u; k < 3u && on; k++)
			on = abs(dot(seed.nd.xyz, P(triIdx[t * 3u + k])) - seed.nd.w) < 0.3;
		if (on)
		{
			area += fl.at.x;
			sum += fl.nd.xyz * fl.at.x;
		}
	}
	sArea[tid] = area;
	sSum[tid] = sum;
	barrier();
	for (uint n = 128u; n > 0u; n >>= 1)
	{
		if (tid < n)
		{
			sArea[tid] += sArea[tid + n];
			sSum[tid] += sSum[tid + n];
		}
		barrier();
	}
	if (tid == 0u)
		seedRes[s] = vec4(sArea[0], sSum[0]);

#elif KERNEL == 6
	// the court: the candidate plane with the largest area (ties: the largest seed triangle)
	if (gid != 0u)
		return;
	int best = -1;
	float bestArea = 0.0;
	for (uint s = 0u; s < seedCount; s++)
	{
		float area = seedRes[s].x;
		if (area > bestArea || (best >= 0 && area == bestArea && flats[seeds[s]].at.x > flats[seeds[best]].at.x))
		{
			bestArea = area;
			best = int(s);
		}
	}
	if (bestArea > 200.0)	// ~2 m2
	{
		gUp = vec4(normalize(seedRes[best].yzw), 0.0);
		groundPlaneH = flats[seeds[best]].nd.w;
		planeBin = int(floor(groundPlaneH / 0.1));
		groundPlane = 1u;
	}

#elif KERNEL == 7
	if (groundPlane == 0u)
		return;
	const uint tid = gl_LocalInvocationID.x;
	if (tid < uint(HIST_BINS))
		sHist[tid] = 0u;
	barrier();
	float h, area;
	if (gid < pc.maxTris && flatHeight(gid, gUp.xyz, h, area))
	{
		int bin = int(floor(h / 0.1)) - planeBin + HIST_CENTER;
		if (bin >= 0 && bin < HIST_BINS)
			sharedAddFloat(uint(bin), area);
	}
	barrier();
	if (tid < uint(HIST_BINS) && sHist[tid] != 0u)
		globalAddFloat(tid, uintBitsToFloat(sHist[tid]));

#elif KERNEL == 8
	// The top layer is the dominant one, the visible court the players stand on (plus the bins right
	// above it with a good part of its area); the layers up to 1 unit under it are the court too;
	// thin flat layers up to 1 unit above it (VT2's raised lines) don't cast shadows either
	if (gid != 0u || groundPlane == 0u)
		return;
	int dominant = 0;
	float dominantArea = 0.0;
	for (int b = HIST_CENTER - 10; b <= HIST_CENTER + 10; b++)
	{
		float a = uintBitsToFloat(hist[b]);
		if (a > dominantArea)
		{
			dominantArea = a;
			dominant = b;
		}
	}
	if (dominantArea > 200.0)	// ~2 m2
	{
		int top = dominant, low = dominant;
		while (top + 1 < HIST_BINS && uintBitsToFloat(hist[top + 1]) > dominantArea * 0.25)
			top++;
		for (int b = 0; b < dominant; b++)
			if (dominant - b <= 10 && uintBitsToFloat(hist[b]) > dominantArea * 0.002)
				low = min(low, b);
		int above = top;
		for (int b = top + 1; b < HIST_BINS; b++)
			if (b - dominant <= 10 && uintBitsToFloat(hist[b]) > dominantArea * 0.002)
				above = max(above, b);
		const int shift = planeBin - HIST_CENTER;
		float groundTop = (float(top + shift) + 0.5) * 0.1;
		groundLow = float(low + shift) * 0.1;
		gGround = vec4(groundTop, groundTop - groundLow + 0.1, 1.0, float(above + shift + 1) * 0.1);
	}

#elif KERNEL == 9
	if (gid >= pc.maxTris || gGround.z == 0.0)
		return;
	float h, area;
	const float groundTop = gGround.x;
	if (flatHeight(gid, gUp.xyz, h, area)
			&& ((h < groundTop - 0.1 && h > groundLow - 0.05) || (h > groundTop + 0.05 && h < gGround.w + 0.05)))
	{
		triIdx[gid * 3u] = pc.vertCount;
		triIdx[gid * 3u + 1u] = pc.vertCount;
		triIdx[gid * 3u + 2u] = pc.vertCount;
	}

#elif KERNEL == 10
	if (gid >= pc.maxTris * 3u || !triActive(gid / 3u))
		return;
	nextCorner[gid] = atomicExchange(heads[hashKey(cornerKey(gid))], gid);

#elif KERNEL == 11
	// The faces sharing the corner's position within 60 deg of its own face (sharp edges, e.g. a
	// box's, stay sharp), weighted by area
	if (gid >= pc.maxTris * 3u)
		return;
	vec3 n = vec3(0.0);
	if (triActive(gid / 3u))
	{
		const uvec2 key = cornerKey(gid);
		const uint head = heads[hashKey(key)];
		uint groupSize = 0u;
		for (uint e = head; e != 0xffffffffu; e = nextCorner[e])
			if (cornerKey(e) == key)
				groupSize++;
		const vec3 own = faceNormal(gid / 3u);
		const float ownLen = length(own);
		vec3 sum = own;
		if (ownLen > 1e-8 && groupSize < 64u)
			for (uint e = head; e != 0xffffffffu; e = nextCorner[e])
			{
				if (e == gid || cornerKey(e) != key)
					continue;
				const vec3 other = faceNormal(e / 3u);
				const float otherLen = length(other);
				if (otherLen < 1e-8)
					continue;
				// (either winding: strips of different models may face either way)
				const float cosA = dot(own, other) / (ownLen * otherLen);
				if (abs(cosA) > 0.5)
					sum += cosA > 0.0 ? other : -other;
			}
		const float len = length(sum);
		if (len > 1e-8)
			n = sum / len;
	}
	cornerN[gid * 3u] = n.x;
	cornerN[gid * 3u + 1u] = n.y;
	cornerN[gid * 3u + 2u] = n.z;

#elif KERNEL == 12
	// strip starts: the range's first index, the index after a primitive restart
	const uint tid = gl_LocalInvocationID.x;
	int u = -1;
	if (gid < pc.totalIdx)
	{
		uint r = findRange(gid);
		if (gid == ranges[r].idxPrefix)
			u = int(gid);
		else if (idxAt(ranges[r].first + gid - ranges[r].idxPrefix) >= pc.vertCount)
			u = int(gid) + 1;
	}
	scanTmp[tid] = u;
	barrier();
	for (uint d = 1u; d < 256u; d <<= 1)
	{
		int v = tid >= d ? scanTmp[tid - d] : -1;
		barrier();
		scanTmp[tid] = max(scanTmp[tid], v);
		barrier();
	}
	if (gid < pc.totalIdx)
		stripScan[gid] = scanTmp[tid];
	if (tid == 255u)
		blockScan[gl_WorkGroupID.x] = scanTmp[255];

#elif KERNEL == 13
	// one workgroup: blockScan[b] = max of the blocks before b (each thread a chunk of blocks)
	const uint tid = gl_LocalInvocationID.x;
	const uint blocks = (pc.totalIdx + 255u) / 256u;
	const uint chunk = (blocks + 255u) / 256u;
	const uint b0 = min(tid * chunk, blocks), b1 = min(b0 + chunk, blocks);
	int m = -1;
	for (uint b = b0; b < b1; b++)
		m = max(m, blockScan[b]);
	scanTmp[tid] = m;
	barrier();
	for (uint d = 1u; d < 256u; d <<= 1)
	{
		int v = tid >= d ? scanTmp[tid - d] : -1;
		barrier();
		scanTmp[tid] = max(scanTmp[tid], v);
		barrier();
	}
	int running = tid > 0u ? scanTmp[tid - 1u] : -1;
	for (uint b = b0; b < b1; b++)
	{
		int v = blockScan[b];
		blockScan[b] = running;
		running = max(running, v);
	}
#endif
}
)";
static constexpr u32 PrepKernelCount = 14;
static constexpr u32 PrepBindingCount = 12;

struct RTPrepPushConstants
{
	u32 vertCount;
	u32 idxBase;
	u32 rangeCount;
	u32 totalIdx;
	u32 maxTris;
	u32 hashMask;
	u32 vertexWords;
	u32 pad;
	float cam[4];
	float up[4];
};
// Misc buffer (see the shader): size, and where the court's results (gUp, gGround) are
static constexpr u32 PrepMiscSize = 1536;

struct RTPushConstants
{
	float pixToPvrX[4];
	float pixToPvrY[4];
	float proj[4];
	float light[4];
	float up[4];
	float misc[4];
	float fx[4];
};

static constexpr u32 DescSetCount = 16;

static vk::Device getDevice() {
	return VulkanContext::Instance()->GetDevice();
}

bool VulkanRTShadows::active()
{
	if (!config::RayTracing || !VulkanContext::Instance()->SupportsRayQuery())
		return false;
	// (re)attach to the running game (each frame's camera is checked in apply())
	static std::string gameId;
	static bool supported = false;
	if (aot_game_id() != gameId)
	{
		gameId = aot_game_id();
		supported = aot_rt_enable(true);
	}
	return supported && aot_rt_mode_on();
}

namespace {
// Calls f(a, b, c) for each triangle of a translucent range (vertex indices)
template<typename F>
void forEachTriangle(const rend_context& ctx, const VulkanRTShadows::TranslucentRange& r, F f)
{
	if ((size_t)r.first + r.count > ctx.idx.size())
		return;
	const u32 vertCount = (u32)ctx.verts.size();
	if (!r.strip)
	{
		for (u32 j = 0; j + 2 < r.count; j += 3)
		{
			const u32 a = ctx.idx[r.first + j], b = ctx.idx[r.first + j + 1], c = ctx.idx[r.first + j + 2];
			if (a < vertCount && b < vertCount && c < vertCount)
				f(a, b, c);
		}
		return;
	}
	u32 stripPos = 0;
	u32 prev[2] {};
	for (u32 j = 0; j < r.count; j++)
	{
		const u32 v = ctx.idx[r.first + j];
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
			if (a != b && b != v && a != v)
				f(a, b, v);
		}
		prev[0] = prev[1];
		prev[1] = v;
		stripPos++;
	}
}
}

void VulkanRTShadows::translucentRanges(const rend_context& ctx, int passIndex, std::vector<TranslucentRange>& ranges)
{
	ranges.clear();
	RenderPass previous {};
	for (int p = 0; p < (int)ctx.render_passes.size(); p++)
	{
		const RenderPass& pass = ctx.render_passes[p];
		if (passIndex < 0 || p == passIndex)
		{
			if (pass.autosort && !config::PerStripSorting)
			{
				for (u32 i = previous.sorted_tr_count; i < pass.sorted_tr_count && i < ctx.sortedTriangles.size(); i++)
				{
					const SortedTriangle& t = ctx.sortedTriangles[i];
					if (t.count != 0 && t.polyIndex < ctx.global_param_tr.size())
						ranges.push_back({ t.polyIndex, t.first, t.count, false });
				}
			}
			else
			{
				for (u32 i = previous.tr_count; i < pass.tr_count && i < ctx.global_param_tr.size(); i++)
					if (ctx.global_param_tr[i].count > 2)
						ranges.push_back({ i, ctx.global_param_tr[i].first, ctx.global_param_tr[i].count, true });
			}
		}
		previous = pass;
	}
}

std::vector<bool> VulkanRTShadows::groundDecals(const rend_context& ctx, const std::vector<TranslucentRange>& ranges)
{
	std::vector<bool> decal(ctx.global_param_tr.size());
	const RtCamera cam = aot_rt_camera(&ctx);
	// only when this frame's up direction is well established (not in close-ups, where a backdrop
	// could pass for the ground)
	if (!cam.valid || cam.upAgreeing < 8)
		return decal;
	// per polygon: height range of its vertices (h: height above the camera), any vertex out of range
	std::vector<float> minH(decal.size(), 1e30f), maxH(decal.size(), -1e30f);
	std::vector<bool> bad(decal.size());
	auto height = [&](u32 i, u32 poly) {
		const Vertex& v = ctx.verts[i];
		const float w = v.z > 0.f ? 1.f / v.z : 0.f;
		if (w < 2.f || w > 5000.f)
		{
			bad[poly] = true;
			return;
		}
		const float h = (v.x - cam.cx) * w / cam.fx * cam.up[0] + (v.y - cam.cy) * w / cam.fy * cam.up[1] + w * cam.up[2];
		minH[poly] = std::min(minH[poly], h);
		maxH[poly] = std::max(maxH[poly], h);
	};
	for (const TranslucentRange& r : ranges)
		forEachTriangle(ctx, r, [&](u32 a, u32 b, u32 c) { height(a, r.poly); height(b, r.poly); height(c, r.poly); });
	// depth-writing polygons, all vertices at the same height (within ~5 cm), below the camera
	for (size_t i = 0; i < decal.size(); i++)
		decal[i] = !bad[i] && maxH[i] >= minH[i] && !ctx.global_param_tr[i].isp.ZWriteDis
				&& maxH[i] - minH[i] < 0.5f && maxH[i] < -3.f;
	return decal;
}

void VulkanRTShadows::term()
{
	shadowFramebuffer.reset();
	mulImage.reset();
	addImage.reset();
	shadowPipeline.reset();
	addPipeline.reset();
	shadowRenderPass.reset();
	descSets.clear();
	descPool.reset();
	sampler.reset();
	netSampler.reset();
	pipeline.reset();
	pipelineLayout.reset();
	descSetLayout.reset();
	renderPass.reset();
	prepDescSets.clear();
	prepDescPool.reset();
	prepPipelines.clear();
	prepPipelineLayout.reset();
	prepDescSetLayout.reset();
	prepFailed = false;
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

		// mul and add targets
		vk::AttachmentDescription lowAttachment(vk::AttachmentDescriptionFlags(), vk::Format::eR8G8B8A8Unorm, vk::SampleCountFlagBits::e1,
				vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eStore,
				vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
				vk::ImageLayout::eUndefined, vk::ImageLayout::eShaderReadOnlyOptimal);
		std::array<vk::AttachmentDescription, 2> lowAttachments = { lowAttachment, lowAttachment };
		std::array<vk::AttachmentReference, 2> lowReferences = {
			vk::AttachmentReference(0, vk::ImageLayout::eColorAttachmentOptimal),
			vk::AttachmentReference(1, vk::ImageLayout::eColorAttachmentOptimal),
		};
		vk::SubpassDescription lowSubpass(vk::SubpassDescriptionFlags(), vk::PipelineBindPoint::eGraphics, nullptr, lowReferences);
		vk::SubpassDependency shadowDependency(0, vk::SubpassExternal,
				vk::PipelineStageFlagBits::eColorAttachmentOutput, vk::PipelineStageFlagBits::eFragmentShader,
				vk::AccessFlagBits::eColorAttachmentWrite, vk::AccessFlagBits::eShaderRead);
		shadowRenderPass = device.createRenderPassUnique(vk::RenderPassCreateInfo(vk::RenderPassCreateFlags(), lowAttachments, lowSubpass, shadowDependency));

		std::array<vk::DescriptorSetLayoutBinding, 11> bindings = {
			vk::DescriptorSetLayoutBinding(0, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(1, vk::DescriptorType::eAccelerationStructureKHR, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(2, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(3, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(4, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(5, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(6, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(7, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(8, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(9, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(10, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment),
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
		vk::UniqueShaderModule addFs = ShaderCompiler::CompileSpirv14(vk::ShaderStageFlagBits::eFragment,
				source.substr(0, afterVersion) + "#define BLUR_PASS 2\n" + source.substr(afterVersion));
		if (!vs || !fs || !shadowFs || !addFs)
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
		// color += add
		vk::PipelineColorBlendAttachmentState addBlendAttachment(true,
				vk::BlendFactor::eOne, vk::BlendFactor::eOne, vk::BlendOp::eAdd,
				vk::BlendFactor::eZero, vk::BlendFactor::eOne, vk::BlendOp::eAdd,
				vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eB);
		vk::PipelineColorBlendStateCreateInfo addBlend(vk::PipelineColorBlendStateCreateFlags(), false, vk::LogicOp::eNoOp, addBlendAttachment);
		stages[1].module = *addFs;
		createInfo.pColorBlendState = &addBlend;
		addPipeline = device.createGraphicsPipelineUnique(VulkanContext::Instance()->GetPipelineCache(), createInfo).value;
		// ray queries into the mul and add targets
		vk::PipelineColorBlendAttachmentState noBlend;
		noBlend.colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eB
				| vk::ColorComponentFlagBits::eA;
		std::array<vk::PipelineColorBlendAttachmentState, 2> noBlends = { noBlend, noBlend };
		vk::PipelineColorBlendStateCreateInfo shadowBlend(vk::PipelineColorBlendStateCreateFlags(), false, vk::LogicOp::eNoOp, noBlends);
		stages[1].module = *shadowFs;
		createInfo.pColorBlendState = &shadowBlend;
		createInfo.renderPass = *shadowRenderPass;
		shadowPipeline = device.createGraphicsPipelineUnique(VulkanContext::Instance()->GetPipelineCache(), createInfo).value;

		sampler = device.createSamplerUnique(vk::SamplerCreateInfo(vk::SamplerCreateFlags(), vk::Filter::eNearest, vk::Filter::eNearest,
				vk::SamplerMipmapMode::eNearest, vk::SamplerAddressMode::eClampToEdge, vk::SamplerAddressMode::eClampToEdge,
				vk::SamplerAddressMode::eClampToEdge, 0.f, false, 1.f, false, vk::CompareOp::eNever, 0.f, 0.f,
				vk::BorderColor::eFloatOpaqueBlack));
		netSampler = device.createSamplerUnique(vk::SamplerCreateInfo(vk::SamplerCreateFlags(), vk::Filter::eLinear, vk::Filter::eLinear,
				vk::SamplerMipmapMode::eLinear, vk::SamplerAddressMode::eRepeat, vk::SamplerAddressMode::eRepeat,
				vk::SamplerAddressMode::eRepeat, 0.f, false, 1.f, false, vk::CompareOp::eNever, 0.f, VK_LOD_CLAMP_NONE,
				vk::BorderColor::eFloatOpaqueBlack));

		std::array<vk::DescriptorPoolSize, 3> poolSizes = {
			vk::DescriptorPoolSize(vk::DescriptorType::eCombinedImageSampler, DescSetCount * 5),
			vk::DescriptorPoolSize(vk::DescriptorType::eStorageBuffer, DescSetCount * 5),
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

void VulkanRTShadows::createShadowImages(u32 width, u32 height)
{
	if (mulImage && mulImage->getExtent().width >= width && mulImage->getExtent().height >= height)
		return;
	if (mulImage)
		VulkanContext::Instance()->WaitIdle();
	shadowFramebuffer.reset();
	width = std::max(width, mulImage ? mulImage->getExtent().width : 0u);
	height = std::max(height, mulImage ? mulImage->getExtent().height : 0u);
	const vk::ImageUsageFlags usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled;
	mulImage = std::make_unique<FramebufferAttachment>(VulkanContext::Instance()->GetPhysicalDevice(), getDevice());
	mulImage->Init(width, height, vk::Format::eR8G8B8A8Unorm, usage, "RT MUL");
	addImage = std::make_unique<FramebufferAttachment>(VulkanContext::Instance()->GetPhysicalDevice(), getDevice());
	addImage->Init(width, height, vk::Format::eR8G8B8A8Unorm, usage, "RT ADD");
	std::array<vk::ImageView, 2> views = { mulImage->GetImageView(), addImage->GetImageView() };
	shadowFramebuffer = getDevice().createFramebufferUnique(vk::FramebufferCreateInfo(vk::FramebufferCreateFlags(), *shadowRenderPass, views, width, height, 1));
}

namespace {
// Everything a frame's acceleration structures use, released when the frame is done
struct RTFrameResources : public Deletable
{
	std::unique_ptr<BufferData> vertices, indices, instances, netUVs, cornerNormals;
	std::unique_ptr<BufferData> netIndices, ranges, bounds, flats, misc, heads, next, stripScan, blockScan;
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

bool VulkanRTShadows::initPrep()
{
	if (!prepPipelines.empty())
		return true;
	if (prepFailed)
		return false;
	vk::Device device = getDevice();
	try {
		std::array<vk::DescriptorSetLayoutBinding, PrepBindingCount> bindings;
		for (u32 i = 0; i < bindings.size(); i++)
			bindings[i] = vk::DescriptorSetLayoutBinding(i, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute);
		prepDescSetLayout = device.createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo(vk::DescriptorSetLayoutCreateFlags(), bindings));
		vk::PushConstantRange pushConstantRange(vk::ShaderStageFlagBits::eCompute, 0, sizeof(RTPrepPushConstants));
		prepPipelineLayout = device.createPipelineLayoutUnique(vk::PipelineLayoutCreateInfo(vk::PipelineLayoutCreateFlags(), *prepDescSetLayout, pushConstantRange));
		const std::string source = RTPrepShader;
		const size_t afterVersion = source.find('\n') + 1;
		for (u32 k = 0; k < PrepKernelCount; k++)
		{
			vk::UniqueShaderModule cs = ShaderCompiler::Compile(vk::ShaderStageFlagBits::eCompute,
					source.substr(0, afterVersion) + "#define KERNEL " + std::to_string(k) + "\n" + source.substr(afterVersion));
			if (!cs)
			{
				WARN_LOG(RENDERER, "RT prep shader %u compilation failed", k);
				prepPipelines.clear();
				prepFailed = true;
				return false;
			}
			vk::ComputePipelineCreateInfo createInfo(vk::PipelineCreateFlags(),
					vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(), vk::ShaderStageFlagBits::eCompute, *cs, "main"),
					*prepPipelineLayout);
			prepPipelines.push_back(device.createComputePipelineUnique(VulkanContext::Instance()->GetPipelineCache(), createInfo).value);
		}
		vk::DescriptorPoolSize poolSize(vk::DescriptorType::eStorageBuffer, DescSetCount * PrepBindingCount);
		prepDescPool = device.createDescriptorPoolUnique(vk::DescriptorPoolCreateInfo(vk::DescriptorPoolCreateFlags(), DescSetCount, poolSize));
		std::vector<vk::DescriptorSetLayout> layouts(DescSetCount, *prepDescSetLayout);
		prepDescSets = device.allocateDescriptorSets(vk::DescriptorSetAllocateInfo(*prepDescPool, layouts));
	} catch (const vk::SystemError& e) {
		WARN_LOG(RENDERER, "RT prep initialization failed: %s", e.what());
		prepPipelines.clear();
		prepFailed = true;
		return false;
	}
	return true;
}

void VulkanRTShadows::apply(vk::CommandBuffer cmdBuffer, vk::Image colorImage, vk::ImageView colorView, vk::ImageView depthView,
		const vk::Extent2D& extent, const rend_context& ctx, const glm::mat4& viewportMatrix, FlightManager *flightManager,
		vk::Buffer mainBuffer, vk::DeviceSize indexOffset)
{
	if (extent.width == 0 || extent.height == 0 || !mainBuffer || ctx.verts.empty() || !init() || !initPrep())
		return;
	const RtCamera cam = aot_rt_camera(&ctx);
	if (!cam.valid)
		return;
	static_assert(sizeof(Vertex) % sizeof(u32) == 0, "RTPrepShader reads ctx.verts as words");
	const u32 vertCount = (u32)ctx.verts.size();
	// Casters: opaque strips (punch-through is mostly crowd and fences: blocky shadows), then the
	// net (translucent mesh), a second geometry that lets part of the light through.
	// The opaque triangles are built on the GPU (RTPrepShader): here only a table of the polygons'
	// index ranges. Triangle j of a range goes to slot triPrefix + j - 2 (an inactive triangle where
	// the strip has none), so the triangle count's upper bound is known without reading anything back.
	casterRanges.clear();
	u32 totalIdx = 0, maxTris = 0;
	for (const PolyParam& pp : ctx.global_param_op)
	{
		if (pp.count < 3 || (size_t)pp.first + pp.count > ctx.idx.size() || aot_rt_is_net_tape(pp.tsp.full, pp.tcw.full))
			continue;
		if (!pp.pcw.Texture && getenv("VNBA_RT_LOGPROPS") != nullptr)
		{
			float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f, z0 = 1e9f, z1 = -1e9f;
			for (u32 j = 0; j < pp.count; j++)
			{
				const u32 v = ctx.idx[pp.first + j];
				if (v >= ctx.verts.size())
					continue;
				const Vertex& vx = ctx.verts[v];
				x0 = std::min(x0, vx.x); x1 = std::max(x1, vx.x);
				y0 = std::min(y0, vx.y); y1 = std::max(y1, vx.y);
				z0 = std::min(z0, vx.z); z1 = std::max(z1, vx.z);
			}
			const Vertex& v0 = ctx.verts[ctx.idx[pp.first]];
			NOTICE_LOG(RENDERER, "untextured op: count %u screen %.0f-%.0f x %.0f-%.0f w %.1f-%.1f tsp %08x isp %08x pcw %08x col %02x%02x%02x%02x",
					pp.count, x0, x1, y0, y1, z1 > 0 ? 1.f / z1 : 0.f, z0 > 0 ? 1.f / z0 : 0.f, pp.tsp.full, pp.isp.full, pp.pcw.full,
					v0.col[0], v0.col[1], v0.col[2], v0.col[3]);
		}
		casterRanges.push_back({ pp.first, pp.count, totalIdx, maxTris, pp.pcw.Texture ? 0u : 1u, {} });
		totalIdx += pp.count;
		maxTris += pp.count - 2;
	}
	constexpr u32 MaxThreads = 65535u * 256u;
	if (maxTris == 0 || totalIdx >= MaxThreads || maxTris * 3ull >= MaxThreads || vertCount >= MaxThreads)
		return;
	const bool findGround = cam.upValid && cam.upAgreeing >= 8;

	// The net (a few hundred triangles) on the CPU. View-space vertices: w = 1/z,
	// x = (sx - cx) w / fx, y = (sy - cy) w / fy; far background and 2D overlays (w out of range) are
	// left out (the GPU does the same for the opaque ones).
	constexpr float minW = 2.f, maxW = 5000.f;
	auto viewPos = [&](u32 v) {
		const Vertex& vx = ctx.verts[v];
		const float w = vx.z > 0.f ? 1.f / vx.z : 0.f;
		return glm::vec4((vx.x - cam.cx) * w / cam.fx, (vx.y - cam.cy) * w / cam.fy, w, w >= minW && w <= maxW ? 1.f : 0.f);
	};
	netIndices.clear();
	auto addNet = [&](u32 a, u32 b, u32 c) {
		if (viewPos(a).w != 0.f && viewPos(b).w != 0.f && viewPos(c).w != 0.f)
		{
			netIndices.push_back(a);
			netIndices.push_back(b);
			netIndices.push_back(c);
		}
	};
	translucentRanges(ctx, -1, trRanges);
	for (const TranslucentRange& r : trRanges)
	{
		const PolyParam& pp = ctx.global_param_tr[r.poly];
		if (aot_rt_is_net(pp.tsp.full, pp.tcw.full))
			forEachTriangle(ctx, r, addNet);
	}
	const u32 netMeshTris = (u32)(netIndices.size() / 3);
	// the tape, ~5 cm wide: its shadow is too thin for the reduced resolution, so it goes with the
	// net (full resolution), as a solid part
	for (const PolyParam& pp : ctx.global_param_op)
		if (aot_rt_is_net_tape(pp.tsp.full, pp.tcw.full))
			forEachTriangle(ctx, { 0, pp.first, pp.count, true }, addNet);
	const u32 netTris = (u32)(netIndices.size() / 3);
	// the net's texture coordinates per triangle corner, and its texture
	Texture *netTexture = nullptr;
	for (const PolyParam& pp : ctx.global_param_tr)
		if (aot_rt_is_net(pp.tsp.full, pp.tcw.full) && pp.texture != nullptr)
		{
			netTexture = static_cast<Texture *>(pp.texture);
			break;
		}
	netUVs.clear();
	for (size_t i = 0; i < netIndices.size(); i++)
	{
		// (the tape: solid, marked by an out of range coordinate)
		const bool tape = i >= (size_t)netMeshTris * 3;
		netUVs.push_back(tape ? 1e9f : ctx.verts[netIndices[i]].u);
		netUVs.push_back(tape ? 1e9f : ctx.verts[netIndices[i]].v);
	}
	// the net texture's density: texels per unit
	float netTexelsPerUnit = 0.f;
	if (netTexture != nullptr && netUVs.size() >= 6)
	{
		double uvArea = 0, worldArea = 0;
		for (size_t t = 0; t + 2 < (size_t)netMeshTris * 3; t += 3)
		{
			const glm::vec3 p0 = viewPos(netIndices[t]);
			const glm::vec3 p1 = viewPos(netIndices[t + 1]);
			const glm::vec3 p2 = viewPos(netIndices[t + 2]);
			worldArea += glm::length(glm::cross(p1 - p0, p2 - p0));
			const float *uv = &netUVs[t * 2];
			uvArea += std::abs((uv[2] - uv[0]) * (uv[5] - uv[1]) - (uv[4] - uv[0]) * (uv[3] - uv[1]))
					* netTexture->width * netTexture->height;
		}
		if (worldArea > 0)
			netTexelsPerUnit = (float)std::sqrt(uvArea / worldArea);
	}
	if (netUVs.empty())
		netUVs.resize(2);
	if (netIndices.empty())
		netIndices.resize(3);

	vk::Device device = getDevice();
	auto res = std::make_unique<RTFrameResources>();
	const u32 corners = maxTris * 3;
	u32 hashSize = 1024;
	while (hashSize < corners * 2)
		hashSize *= 2;
	try {
		const vk::BufferUsageFlags inputUsage = vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR
				| vk::BufferUsageFlagBits::eShaderDeviceAddress;
		const vk::BufferUsageFlags gpuUsage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst;
		const vk::MemoryPropertyFlags deviceLocal = vk::MemoryPropertyFlagBits::eDeviceLocal;
		res->vertices = std::make_unique<BufferData>((vertCount + 1) * 3 * sizeof(float), inputUsage | gpuUsage, deviceLocal);
		res->indices = std::make_unique<BufferData>(corners * sizeof(u32), inputUsage | gpuUsage, deviceLocal);
		res->cornerNormals = std::make_unique<BufferData>(corners * 3 * sizeof(float), gpuUsage, deviceLocal);
		res->ranges = std::make_unique<BufferData>(casterRanges.size() * sizeof(CasterRange), vk::BufferUsageFlagBits::eStorageBuffer);
		res->ranges->upload((u32)(casterRanges.size() * sizeof(CasterRange)), casterRanges.data());
		res->bounds = std::make_unique<BufferData>(casterRanges.size() * 6 * sizeof(s32), gpuUsage, deviceLocal);
		res->flats = std::make_unique<BufferData>((findGround ? maxTris : 1) * 8 * sizeof(float), gpuUsage, deviceLocal);
		res->misc = std::make_unique<BufferData>(PrepMiscSize, gpuUsage, deviceLocal);
		res->heads = std::make_unique<BufferData>(hashSize * sizeof(u32), gpuUsage, deviceLocal);
		res->next = std::make_unique<BufferData>(corners * sizeof(u32), gpuUsage, deviceLocal);
		const u32 idxBlocks = (totalIdx + 255) / 256;
		res->stripScan = std::make_unique<BufferData>(idxBlocks * 256 * sizeof(s32), gpuUsage, deviceLocal);
		res->blockScan = std::make_unique<BufferData>(idxBlocks * sizeof(s32), gpuUsage, deviceLocal);
		res->netIndices = std::make_unique<BufferData>(netIndices.size() * sizeof(u32), inputUsage | vk::BufferUsageFlagBits::eStorageBuffer);
		res->netIndices->upload((u32)(netIndices.size() * sizeof(u32)), netIndices.data());
		res->netUVs = std::make_unique<BufferData>(netUVs.size() * sizeof(float), vk::BufferUsageFlagBits::eStorageBuffer);
		res->netUVs->upload((u32)(netUVs.size() * sizeof(float)), netUVs.data());

		// The compute passes
		vk::DescriptorSet prepSet = prepDescSets[descIndex];
		const std::array<vk::Buffer, PrepBindingCount> prepBuffers = {
			mainBuffer, *res->ranges->buffer, *res->vertices->buffer, *res->indices->buffer, *res->bounds->buffer,
			*res->flats->buffer, *res->misc->buffer, *res->heads->buffer, *res->next->buffer, *res->cornerNormals->buffer,
			*res->stripScan->buffer, *res->blockScan->buffer,
		};
		std::array<vk::DescriptorBufferInfo, PrepBindingCount> prepInfos;
		std::array<vk::WriteDescriptorSet, PrepBindingCount> prepWrites;
		for (u32 i = 0; i < prepBuffers.size(); i++)
		{
			prepInfos[i] = vk::DescriptorBufferInfo(prepBuffers[i], 0, VK_WHOLE_SIZE);
			prepWrites[i] = vk::WriteDescriptorSet(prepSet, i, 0, vk::DescriptorType::eStorageBuffer, nullptr, prepInfos[i]);
		}
		device.updateDescriptorSets(prepWrites, nullptr);

		cmdBuffer.fillBuffer(*res->bounds->buffer, 0, VK_WHOLE_SIZE, 0x80000000u);
		cmdBuffer.fillBuffer(*res->misc->buffer, 0, VK_WHOLE_SIZE, 0);
		cmdBuffer.fillBuffer(*res->heads->buffer, 0, VK_WHOLE_SIZE, 0xffffffffu);
		cmdBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eComputeShader, vk::DependencyFlags(),
				vk::MemoryBarrier(vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite), nullptr, nullptr);
		RTPrepPushConstants prepPc {};
		prepPc.vertCount = vertCount;
		prepPc.idxBase = (u32)(indexOffset / sizeof(u32));
		prepPc.rangeCount = (u32)casterRanges.size();
		prepPc.totalIdx = totalIdx;
		prepPc.maxTris = maxTris;
		prepPc.hashMask = hashSize - 1;
		prepPc.vertexWords = sizeof(Vertex) / sizeof(u32);
		prepPc.cam[0] = cam.cx; prepPc.cam[1] = cam.cy; prepPc.cam[2] = cam.fx; prepPc.cam[3] = cam.fy;
		prepPc.up[0] = cam.up[0]; prepPc.up[1] = cam.up[1]; prepPc.up[2] = cam.up[2];
		cmdBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *prepPipelineLayout, 0, prepSet, nullptr);
		cmdBuffer.pushConstants(*prepPipelineLayout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(prepPc), &prepPc);
		bool firstDispatch = true;
		auto dispatch = [&](u32 kernel, u32 groups) {
			if (!firstDispatch)
				cmdBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eComputeShader, vk::DependencyFlags(),
						vk::MemoryBarrier(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite), nullptr, nullptr);
			firstDispatch = false;
			cmdBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *prepPipelines[kernel]);
			cmdBuffer.dispatch(groups, 1, 1);
		};
		auto groupsFor = [](u32 threads) { return (threads + 255) / 256; };
		dispatch(0, groupsFor(vertCount + 1));	// unproject
		dispatch(1, groupsFor(totalIdx));		// untextured ranges' bounds
		dispatch(12, groupsFor(totalIdx));		// strip starts per block
		dispatch(13, 1);						// over the blocks
		dispatch(2, groupsFor(totalIdx));		// strips to triangles
		if (findGround)
		{
			dispatch(3, groupsFor(maxTris));	// flat triangles
			dispatch(4, 1);						// the 64 largest
			dispatch(5, 64);					// area on each one's plane
			dispatch(6, 1);						// the court's plane
			dispatch(7, groupsFor(maxTris));	// layer heights
			dispatch(8, 1);						// the top layer
			dispatch(9, groupsFor(maxTris));	// drop the other layers
		}
		dispatch(10, groupsFor(corners));		// corners by position
		dispatch(11, groupsFor(corners));		// smooth normals
		cmdBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
				vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR | vk::PipelineStageFlagBits::eFragmentShader, vk::DependencyFlags(),
				vk::MemoryBarrier(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead), nullptr, nullptr);

		// Bottom level: the frame's triangles. Geometry 1 (the net) isn't opaque: ray queries see
		// its hits as candidates.
		vk::AccelerationStructureGeometryTrianglesDataKHR triangles(vk::Format::eR32G32B32Sfloat,
				bufferAddress(*res->vertices), sizeof(float) * 3, vertCount,
				vk::IndexType::eUint32, bufferAddress(*res->indices));
		vk::AccelerationStructureGeometryTrianglesDataKHR netTriangles = triangles;
		netTriangles.indexData = bufferAddress(*res->netIndices);
		std::array<vk::AccelerationStructureGeometryKHR, 2> blasGeometries = {
			vk::AccelerationStructureGeometryKHR(vk::GeometryTypeKHR::eTriangles, triangles, vk::GeometryFlagBitsKHR::eOpaque),
			vk::AccelerationStructureGeometryKHR(vk::GeometryTypeKHR::eTriangles, netTriangles, vk::GeometryFlagBitsKHR::eNoDuplicateAnyHitInvocation),
		};
		const u32 geometryCount = netTris > 0 ? 2 : 1;
		vk::AccelerationStructureBuildGeometryInfoKHR blasInfo(vk::AccelerationStructureTypeKHR::eBottomLevel,
				vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastBuild, vk::BuildAccelerationStructureModeKHR::eBuild,
				nullptr, nullptr, geometryCount, blasGeometries.data());
		const std::array<u32, 2> maxTriCounts = { maxTris, netTris };
		vk::AccelerationStructureBuildSizesInfoKHR blasSizes = device.getAccelerationStructureBuildSizesKHR(
				vk::AccelerationStructureBuildTypeKHR::eDevice, blasInfo, vk::ArrayProxy<const u32>(geometryCount, maxTriCounts.data()));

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
		const std::array<vk::AccelerationStructureBuildRangeInfoKHR, 2> blasRange = {
			vk::AccelerationStructureBuildRangeInfoKHR(maxTris, 0, 0, 0),
			vk::AccelerationStructureBuildRangeInfoKHR(netTris, 0, 0, 0),
		};
		const vk::AccelerationStructureBuildRangeInfoKHR *blasRanges = blasRange.data();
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
		// (commands using some of them may have been recorded: released when the frame is done)
		flightManager->addToFlight(res.release());
		return;
	}

	// The effects are computed at about 1080p whatever the output resolution
	const float scale = std::max(1.f, std::floor(extent.height / 1080.f + 0.5f));
	const u32 lowW = (u32)std::ceil(extent.width / scale);
	const u32 lowH = (u32)std::ceil(extent.height / scale);
	try {
		createShadowImages(lowW, lowH);
	} catch (const vk::SystemError& e) {
		WARN_LOG(RENDERER, "RT image creation failed: %s", e.what());
		// (the acceleration structure builds are recorded)
		flightManager->addToFlight(res.release());
		return;
	}

	const u32 effects = aot_rt_effects();
	const bool readsColor = colorImage && (effects & 8) != 0;
	vk::DescriptorSet descSet = descSets[descIndex];
	descIndex = (descIndex + 1) % DescSetCount;
	vk::DescriptorImageInfo depthInfo(*sampler, depthView, vk::ImageLayout::eDepthStencilReadOnlyOptimal);
	vk::DescriptorImageInfo mulInfo(*sampler, mulImage->GetImageView(), vk::ImageLayout::eShaderReadOnlyOptimal);
	vk::DescriptorImageInfo addInfo(*sampler, addImage->GetImageView(), vk::ImageLayout::eShaderReadOnlyOptimal);
	// without a readable color, a placeholder (not read: the bounce light is off)
	vk::DescriptorImageInfo colorInfo = readsColor ? vk::DescriptorImageInfo(*sampler, colorView, vk::ImageLayout::eShaderReadOnlyOptimal)
			: depthInfo;
	vk::DescriptorBufferInfo netUVInfo(*res->netUVs->buffer, 0, VK_WHOLE_SIZE);
	// without the net's texture, a placeholder (not read)
	vk::DescriptorImageInfo netTexInfo = netTexture != nullptr
			? vk::DescriptorImageInfo(*netSampler, netTexture->GetReadOnlyImageView(), vk::ImageLayout::eShaderReadOnlyOptimal)
			: depthInfo;
	vk::WriteDescriptorSetAccelerationStructureKHR asInfo(*res->tlas);
	vk::DescriptorBufferInfo positionsInfo(*res->vertices->buffer, 0, VK_WHOLE_SIZE);
	vk::DescriptorBufferInfo indicesInfo(*res->indices->buffer, 0, VK_WHOLE_SIZE);
	vk::DescriptorBufferInfo cornerNormalsInfo(*res->cornerNormals->buffer, 0, VK_WHOLE_SIZE);
	vk::DescriptorBufferInfo groundInfo(*res->misc->buffer, 0, 32);
	std::array<vk::WriteDescriptorSet, 11> writes = {
		vk::WriteDescriptorSet(descSet, 0, 0, vk::DescriptorType::eCombinedImageSampler, depthInfo),
		vk::WriteDescriptorSet(descSet, 1, 0, 1, vk::DescriptorType::eAccelerationStructureKHR, nullptr, nullptr, nullptr, &asInfo),
		vk::WriteDescriptorSet(descSet, 2, 0, vk::DescriptorType::eCombinedImageSampler, mulInfo),
		vk::WriteDescriptorSet(descSet, 3, 0, vk::DescriptorType::eCombinedImageSampler, addInfo),
		vk::WriteDescriptorSet(descSet, 4, 0, vk::DescriptorType::eCombinedImageSampler, colorInfo),
		vk::WriteDescriptorSet(descSet, 5, 0, vk::DescriptorType::eStorageBuffer, nullptr, netUVInfo),
		vk::WriteDescriptorSet(descSet, 6, 0, vk::DescriptorType::eCombinedImageSampler, netTexInfo),
		vk::WriteDescriptorSet(descSet, 7, 0, vk::DescriptorType::eStorageBuffer, nullptr, positionsInfo),
		vk::WriteDescriptorSet(descSet, 8, 0, vk::DescriptorType::eStorageBuffer, nullptr, indicesInfo),
		vk::WriteDescriptorSet(descSet, 9, 0, vk::DescriptorType::eStorageBuffer, nullptr, cornerNormalsInfo),
		vk::WriteDescriptorSet(descSet, 10, 0, vk::DescriptorType::eStorageBuffer, nullptr, groundInfo),
	};
	device.updateDescriptorSets(writes, nullptr);

	// pixel -> PVR screen coordinates
	const glm::mat4 inv = glm::inverse(viewportMatrix);
	RTPushConstants pc;
	pc.pixToPvrX[0] = inv[0][0]; pc.pixToPvrX[1] = inv[1][0]; pc.pixToPvrX[2] = inv[3][0]; pc.pixToPvrX[3] = 0.f;
	pc.pixToPvrY[0] = inv[0][1]; pc.pixToPvrY[1] = inv[1][1]; pc.pixToPvrY[2] = inv[3][1]; pc.pixToPvrY[3] = 0.f;
	pc.proj[0] = cam.fx; pc.proj[1] = cam.fy; pc.proj[2] = cam.cx; pc.proj[3] = cam.cy;
	pc.light[0] = cam.light[0]; pc.light[1] = cam.light[1]; pc.light[2] = cam.light[2];
	// sun shadows on non-horizontal surfaces (players, objects)
	// at 60% (the light the sky and the court bounce onto them), and soft: a cone of ~11 deg (full
	// strength and 3 deg looked harsh in the close-ups of the player cards)
	pc.light[3] = (effects & 2) ? 0.6f : 0.f;
	pc.pixToPvrY[3] = 0.2f;
	pc.up[0] = cam.up[0]; pc.up[1] = cam.up[1]; pc.up[2] = cam.up[2];
	// horizontal receivers only when this frame's up direction is well established (in close-ups a
	// backdrop could pass for the ground)
	pc.up[3] = cam.upValid && cam.upAgreeing >= 8 ? 1.f : 0.f;
	pc.misc[0] = scale;
	pc.misc[1] = netTexture != nullptr ? std::max(netTexelsPerUnit, 0.01f) : 0.f;
	// the game's ambient level sets how dark a shadow is (1: no directional light, no shadows)
	pc.misc[2] = (effects & 1) ? std::clamp(cam.ambient, 0.f, 1.f) : 1.f;
	// Shadow rays stop after ~15 m: players, chairs, the net and the umpire chair cast shadows, the
	// stands don't (the game's light isn't the one its stadium textures were lit with)
	pc.misc[3] = 150.f;
	// Horizontal receivers: dot(normal, up) from 0.95 to 0.99
	pc.fx[0] = 0.95f; pc.fx[1] = 0.99f;
	pc.fx[2] = (effects & 4) ? 0.5f : 0.f;				// ambient occlusion
	pc.fx[3] = readsColor && (effects & 8) ? 0.35f : 0.f;	// bounce light
	// (the court's up direction and layers come from the compute shaders, see initGround())

	// The color is read by pass 1
	const vk::ImageSubresourceRange colorRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1);
	if (readsColor)
		cmdBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eColorAttachmentOutput, vk::PipelineStageFlagBits::eFragmentShader,
				vk::DependencyFlags(), nullptr, nullptr,
				vk::ImageMemoryBarrier(vk::AccessFlagBits::eColorAttachmentWrite, vk::AccessFlagBits::eShaderRead,
						vk::ImageLayout::eColorAttachmentOptimal, vk::ImageLayout::eShaderReadOnlyOptimal,
						VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, colorImage, colorRange));

	// Pass 1: ray queries at reduced resolution
	cmdBuffer.beginRenderPass(vk::RenderPassBeginInfo(*shadowRenderPass, *shadowFramebuffer, vk::Rect2D({ 0, 0 }, { lowW, lowH })), vk::SubpassContents::eInline);
	cmdBuffer.setViewport(0, vk::Viewport(0.f, 0.f, (float)lowW, (float)lowH, 0.f, 1.f));
	cmdBuffer.setScissor(0, vk::Rect2D({ 0, 0 }, { lowW, lowH }));
	cmdBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *shadowPipeline);
	cmdBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0, descSet, nullptr);
	cmdBuffer.pushConstants(*pipelineLayout, vk::ShaderStageFlagBits::eFragment, 0, sizeof(pc), &pc);
	cmdBuffer.draw(4, 1, 0, 0);
	cmdBuffer.endRenderPass();

	if (readsColor)
		cmdBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eFragmentShader, vk::PipelineStageFlagBits::eColorAttachmentOutput,
				vk::DependencyFlags(), nullptr, nullptr,
				vk::ImageMemoryBarrier(vk::AccessFlagBits::eShaderRead, vk::AccessFlagBits::eColorAttachmentRead | vk::AccessFlagBits::eColorAttachmentWrite,
						vk::ImageLayout::eShaderReadOnlyOptimal, vk::ImageLayout::eColorAttachmentOptimal,
						VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, colorImage, colorRange));

	// Pass 2: upsample, color = color * mul + add
	res->framebuffer = device.createFramebufferUnique(vk::FramebufferCreateInfo(vk::FramebufferCreateFlags(),
			*renderPass, colorView, extent.width, extent.height, 1));
	cmdBuffer.beginRenderPass(vk::RenderPassBeginInfo(*renderPass, *res->framebuffer, vk::Rect2D({ 0, 0 }, extent)), vk::SubpassContents::eInline);
	cmdBuffer.setViewport(0, vk::Viewport(0.f, 0.f, (float)extent.width, (float)extent.height, 0.f, 1.f));
	cmdBuffer.setScissor(0, vk::Rect2D({ 0, 0 }, extent));
	cmdBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipeline);
	cmdBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0, descSet, nullptr);
	cmdBuffer.pushConstants(*pipelineLayout, vk::ShaderStageFlagBits::eFragment, 0, sizeof(pc), &pc);
	cmdBuffer.draw(4, 1, 0, 0);
	if (readsColor)
	{
		cmdBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *addPipeline);
		cmdBuffer.draw(4, 1, 0, 0);
	}
	cmdBuffer.endRenderPass();

	flightManager->addToFlight(res.release());
	aot_rt_drawn();
}
