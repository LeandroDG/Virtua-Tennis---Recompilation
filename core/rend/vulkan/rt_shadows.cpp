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
#include "rend/rt/rt_scene.h"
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
// The lights (one list for every effect, built from the scene config, see rt_scene.h):
// type (a.w): 0 point, 1 directional, 2 spot, 3 line segment (a.xyz, b.xyz its ends, b.w width,
// d.x reach, d.y no light closer than that); a.xyz position (directional: direction towards it),
// b.xyz spot axis, b.w cosine of its outer half-angle, c.rgb colour x intensity, c.w flags,
// d = (source radius: point = view units, directional = angular; share of the light its shadows
// remove, < 0: the game's lambert part; shadow rays; cosine of the spot's inner half-angle).
// Header: h0 = (light count, emitter triangle count, medium density, medium samples per beam),
// h1 = (medium fade-in start and full distance from the camera, beam core exponent, shadow strength
// on bodies), h2.x = shadow cone radius on bodies, h3.rgb = medium colour.
// Glowing triangles (area lights): emitTri[3 i .. 3 i + 2] = corners, w of the first = colour index
// in emitCol (rgb: colour x intensity, w: reach), w of the second = area.
struct Light { vec4 a, b, c, d; };
const uint LIGHT_BAKED = 1u, LIGHT_GROUND = 2u, LIGHT_BODIES = 4u, LIGHT_NET = 8u, LIGHT_NET_FULLRES = 16u,
		LIGHT_MEDIA = 32u, LIGHT_SURFACE = 64u;
// h2.yzw = (frame index, 1: the previous frame's history can be reused, history length cap);
// prevRow0..2: view space -> the previous frame's view space (camera motion); h7.xy = low-res size
layout (set = 0, binding = 7, std430) readonly buffer Lights { vec4 h0, h1, h2, h3, prevRow0, prevRow1, prevRow2, h7;
	vec4 emitCol[4]; Light lights[64]; vec4 emitTri[768]; };
// the previous frame's accumulated layers (temporal pass)
layout (set = 0, binding = 8) uniform sampler2D prevHistMul;
layout (set = 0, binding = 9) uniform sampler2D prevHistAdd;
layout (set = 0, binding = 10) uniform sampler2D prevHistAux;

uint hashU(uint x)
{
	x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
	return x;
}
float rand01(inout uint seed)
{
	seed = hashU(seed);
	return float(seed >> 8) * (1.0 / 16777216.0);
}
// the opaque triangles (geometry 0): vertex positions (view space), indices, and smooth normals per
// triangle corner (averaged over the faces sharing the vertex: the game lights its models on the
// CPU, their normals don't reach the GPU)
layout (set = 0, binding = 11, std430) readonly buffer Positions { float vtxPos[]; };
layout (set = 0, binding = 12, std430) readonly buffer Indices { uint triIdx[]; };
layout (set = 0, binding = 13, std430) readonly buffer CornerNormals { float cornerN[]; };

layout (push_constant) uniform pushBlock
{
	vec4 pixToPvrX;		// pvr.x = dot(xyz, (pixel.x, pixel.y, 1))
	vec4 pixToPvrY;
	vec4 proj;			// fx, fy, cx, cy
	vec4 light;			// xyz: direction towards the light, w: shadow strength on non-horizontal surfaces
	vec4 up;			// world up direction, w = 1 if known
	vec4 misc;			// x: full-res pixels per low-res pixel, y: net texture texels per unit (0: no net texture), z: game ambient, w: shadow ray length
	vec4 fx;			// x/y: horizontal receiver smoothstep on dot(normal, up), z: AO strength, w: bounce strength
	vec4 ground;		// x: height of the court's top layer along up, y: depth of the layers below it, z: 1 if known
} pc;

#if BLUR_PASS == 0
layout (location = 0) out vec4 MulColor;
layout (location = 1) out vec4 AddColor;
#elif BLUR_PASS == 3
layout (location = 0) out vec4 HistMul;
layout (location = 1) out vec4 HistAdd;
layout (location = 2) out vec4 HistAux;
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

// The court is drawn in layers a few cm apart (court lines lie under the court surface and still
// show on top): points of those layers are moved onto the top layer along their view ray, so that
// they reproject to the same pixel. Returns true for points on the ground.
// Raised court lines rise less than GROUND_BAND above the top layer.
const float GROUND_BAND = 0.08;
bool snapGround(inout vec3 P)
{
	if (pc.ground.z == 0.0)
		return false;
	float h = dot(P, pc.up.xyz);
	float d = h - pc.ground.x;
	if (d <= -pc.ground.y || d >= GROUND_BAND || h >= 0.0)
		return false;
	P *= pc.ground.x / h;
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
// Light let through along a ray: 0 if an opaque caster blocks it; with net, times what the net
// lets through (its alpha-textured mesh, at the footprint's mip level). One query: the net's
// triangles are non-opaque candidates, an opaque hit ends it.
float visibility(vec3 origin, vec3 dir, float tMin, float tMax, bool net, float footprint)
{
	rayQueryEXT rq;
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsTerminateOnFirstHitEXT | (net ? 0u : gl_RayFlagsCullNoOpaqueEXT), 0xFF,
			origin, tMin, dir, tMax);
	float transmitted = 1.0;
	while (rayQueryProceedEXT(rq))
		if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT)
		{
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
	if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT)
		return 0.0;
	return transmitted;
}

// Fraction of the light blocked, over rays spread across a cone around L (the source's size: soft
// shadows; the pattern rotated by rot)
float blockedFraction(vec3 origin, vec3 L, float coneRadius, float tMin, float tMax, int rays, float rot, bool net, float footprint)
{
	vec3 t1 = normalize(abs(L.x) < 0.9 ? cross(L, vec3(1, 0, 0)) : cross(L, vec3(0, 1, 0)));
	vec3 t2 = cross(L, t1);
	float blocked = 0.0;
	for (int i = 0; i < rays; i++)
	{
		float r = coneRadius * sqrt((float(i) + 0.5) / float(rays));
		float a = rot + float(i) * 2.3999632;
		vec3 dir = normalize(L + (t1 * cos(a) + t2 * sin(a)) * r);
		blocked += 1.0 - visibility(origin, dir, tMin, tMax, net, footprint);
	}
	return blocked / float(rays);
}

// Light scattered towards the camera by the air in the floodlights' beams, along the view ray
// dir from the camera to distance tEnd. Each beam is a cone: the part of the ray inside it is
// found analytically and sampled there, each sample lit if it sees the beam's apex (a ray query:
// what stands in a beam casts a shaft of shadow in the air).
vec3 beams(vec3 dir, float tEnd, float jitter)
{
	vec3 sum = vec3(0.0);
	if (h0.z <= 0.0)
		return sum;
	const int samples = int(h0.w);
	for (int k = 0; k < int(h0.x); k++)
	{
		if ((uint(lights[k].c.w) & LIGHT_MEDIA) == 0u)
			continue;
		vec3 A = lights[k].a.xyz, D = lights[k].b.xyz;
		const float cosOut = lights[k].b.w, cos2 = cosOut * cosOut;
		// |dot(X - A, D)|^2 = cos^2 |X - A|^2, X = t dir
		vec3 co = -A;
		float vd = dot(dir, D), cd = dot(co, D);
		float a = vd * vd - cos2;
		float b = 2.0 * (vd * cd - cos2 * dot(dir, co));
		float c = cd * cd - cos2 * dot(co, co);
		float disc = b * b - 4.0 * a * c;
		if (disc < 0.0 || abs(a) < 1e-6)
			continue;
		float sq = sqrt(disc);
		float r0 = (-b - sq) / (2.0 * a), r1 = (-b + sq) / (2.0 * a);
		float ts[4] = float[4](0.0, clamp(min(r0, r1), 0.0, tEnd), clamp(max(r0, r1), 0.0, tEnd), tEnd);
		for (int i = 0; i < 3; i++)
		{
			float t0 = ts[i], t1 = ts[i + 1];
			if (t1 - t0 < 0.5)
				continue;
			// inside the (forward) cone?
			vec3 M = dir * (0.5 * (t0 + t1)) - A;
			if (dot(M, D) < cosOut * length(M))
				continue;
			float dt = (t1 - t0) / float(samples);
			for (int j = 0; j < samples; j++)
			{
				float t = t0 + (float(j) + jitter) * dt;
				vec3 X = dir * t;
				vec3 toLight = A - X;
				float d = length(toLight);
				vec3 Lk = toLight / d;
				// the light falls off from the axis as cone^core: bright cores
				float cone = pow(smoothstep(cosOut, lights[k].d.w, dot(-Lk, D)), h1.z);
				if (cone <= 0.001)
					continue;
				// (a beam's tip can lie behind its lamp, d.x before it: nothing there, and the shadow ray
				// stops at the lamp)
				if (dot(X - A, D) < lights[k].d.x)
					continue;
				// what stands in a beam casts a shaft of shadow in the air
				if (h2.x >= 0.0 && visibility(X, Lk, 0.5, max(d - lights[k].d.x - 10.0, 0.6), false, 1.0) <= 0.0)
					continue;
				// Henyey-Greenstein phase (g 0.3: a bit brighter looking into a beam), falloff with
				// distance; no haze right in front of the camera (a camera inside the beams would see a
				// flat veil, the beams show against the dark further away)
				float cosTheta = dot(dir, -Lk);
				float phase = 0.91 / pow(1.09 - 0.6 * cosTheta, 1.5) * 0.08;
				float nearFade = smoothstep(h1.x, h1.y, t);
				sum += lights[k].c.rgb * (cone * phase * nearFade / (1.0 + d * d / 160000.0) * dt);
			}
		}
	}
	return sum * h0.z * h3.rgb;
}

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
	vec2 lc = floor(gl_FragCoord.xy);
	vec2 c = lowToFull(lc);
	float w = wAt(c);
	MulColor = vec4(1.0);
	AddColor = vec4(0.0);
	const float bayerJitter[16] = float[16](0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5);
	// (varied per frame: the temporal pass averages successive frames' samples)
	const float jitter = fract((bayerJitter[(uint(lc.y) & 3u) * 4u + (uint(lc.x) & 3u)] + 0.5) / 16.0 + h2.y * 0.618034);
	if (w == 0.0 || w > 3000.0)
	{
		// the sky and the far background: the beams in front of them
		AddColor.rgb = beams(normalize(viewAt(c, 1.0)), 5000.0, jitter);
		return;
	}
	vec3 P = viewAt(c, w);
	const vec3 beamLight = beams(normalize(P), min(length(P), 5000.0), jitter);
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
	float rot = 6.2831853 * (bayer[ic.y * 4u + ic.x] + 0.5) / 16.0 + h2.y * 2.3999632;
	// AO and contact rays: a random rotation per pixel. With the 16 phases of the pattern above, thin
	// legs were only hit along a few fixed directions: radial streaks on the ground around them
	float rotAO = 6.2831853 * fract(sin(dot(lc, vec2(12.9898, 78.233))) * 43758.5453) + h2.y * 2.3999632;
	// horizontal surfaces: court, ground, seats (none until the up direction is known, e.g. right
	// after a scene change)
	float horizontal = 0.0;
	if (pc.up.w > 0.0)
	{
		// Next to an object standing on the ground (a shoe), the neighbour chosen above can be on the
		// object: the ground pixels around it would get its normal and no shadow, a light gap that
		// detaches the shadow from the feet. The ground is horizontal with any pair of neighbours
		// that are on it: the most horizontal of the four pairs decides.
		vec3 xs[2] = vec3[2](wr != 0.0 ? viewAt(c + vec2(1, 0), wr) - P : dx, wl != 0.0 ? P - viewAt(c - vec2(1, 0), wl) : dx);
		vec3 ys[2] = vec3[2](wd != 0.0 ? viewAt(c + vec2(0, 1), wd) - P : dy, wu != 0.0 ? P - viewAt(c - vec2(0, 1), wu) : dy);
		vec3 bestN = n;
		float bestUp = dot(n, pc.up.xyz);
		for (int i = 0; i < 2; i++)
			for (int j = 0; j < 2; j++)
			{
				vec3 m = normalize(cross(xs[i], ys[j]));
				if (dot(m, P) > 0.0)
					m = -m;
				if (dot(m, pc.up.xyz) > bestUp)
				{
					bestUp = dot(m, pc.up.xyz);
					bestN = m;
				}
			}
		horizontal = smoothstep(pc.fx.x, pc.fx.y, bestUp);
		if (horizontal > 0.0)
			n = bestN;
		if (onGround)
		{
			// (the depth steps between the layers would tilt the normal)
			horizontal = 1.0;
			n = pc.up.xyz;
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

	// Shadows of the lights already in the game's image (baked: the sun, a stage's floodlights).
	// The game lights its models with ambient + max(0, n.l) (see aot_rt_capture.h): in the sun's
	// shadow a point keeps the ambient part (share < 0); a stage light's shadow removes its share.
	// Horizontal surfaces (ground) and upright ones (players, objects, already lit by the game,
	// subtler) are separate receiver classes, each light says which it shades.
	// (not on flat billboards facing the camera, like the photos behind the player cards)
	// (subtler: the faces' low-poly shapes show in their shadows, e.g. the chin's on the neck)
	float upright = pc.light.w * h1.w * (1.0 - smoothstep(0.998, 0.9995, abs(n.z)));
	// Players and objects: close hits are skipped, their low-poly faces near the light's grazing
	// angle would show their facets
	const float tMin = mix(0.8, 0.02, horizontal);
	// Rays leave the ground from just above it (towards the light, they can't hit it again):
	// a larger gap would detach the shadows from the feet
	vec3 shadowOrigin = P + n * mix(0.3 + 0.002 * w, 0.03 + 0.0003 * w, horizontal);
	// view-space size of a pixel here: the net's holes average out
	const float footprint = w * pc.pixToPvrX.x * pc.misc.x / pc.proj.x;
	bool netFullRes = false;
	float lost = 0.0;
	for (int k = 0; k < int(h0.x); k++)
	{
		const uint flags = uint(lights[k].c.w);
		if ((flags & (LIGHT_SURFACE | LIGHT_BAKED)) != (LIGHT_SURFACE | LIGHT_BAKED))
			continue;
		netFullRes = netFullRes || (flags & LIGHT_NET_FULLRES) != 0u;
		const bool ground = (flags & LIGHT_GROUND) != 0u, bodies = (flags & LIGHT_BODIES) != 0u;
		float receiver = ground && bodies ? max(horizontal, upright) : ground ? horizontal : bodies ? upright * (1.0 - horizontal) : 0.0;
		if (receiver <= 0.0)
			continue;
		vec3 Lk;
		float dist, angular;
		if (lights[k].a.w == 1.0)
		{
			Lk = normalize(lights[k].a.xyz);
			dist = 1e30;
			angular = lights[k].d.x;
		}
		else
		{
			vec3 toLight = lights[k].a.xyz - shadowOrigin;
			dist = length(toLight);
			Lk = toLight / dist;
			angular = lights[k].d.x / dist;
		}
		// (players and objects: the smooth normal rebuilt from their vertices, see smoothSurface)
		float ndl = dot(smoothOK ? normalize(mix(ns, n, horizontal)) : n, Lk);
		if (ndl <= 0.02)
			continue;
		float share = lights[k].d.y >= 0.0 ? lights[k].d.y : 1.0 - pc.misc.z / min(1.0, pc.misc.z + ndl);
		// Players and objects: a much wider cone (soft shadows: their faces' facets would show). On
		// them only close occluders count (an arm or a racket on the body, ~1.5 m): backdrops (e.g.
		// the photos behind the player cards) would show far shadows
		float coneRadius = mix(abs(h2.x), angular, horizontal);
		float tMax = min(mix(15.0, pc.misc.w, horizontal), dist);
		// the net: traced here (soft, at this resolution), or by pass 2 at full resolution (the sun)
		const bool net = (flags & LIGHT_NET) != 0u;
		// (bodies: from the curved surface the vertex normals describe, not the flat triangle)
		vec3 origin = smoothOK && horizontal == 0.0 ? smoothOrigin + ns * (0.05 + 0.0005 * w) : shadowOrigin;
		float blocked = blockedFraction(origin, Lk, coneRadius, tMin, tMax, int(lights[k].d.z), rot + float(k) * 1.618, net, footprint);
		// (fading out towards the game's own terminator, where the faces' normals vary the most)
		float fade = mix(smoothstep(0.05, 0.35, ndl), 1.0, horizontal);
		lost += share * receiver * fade * blocked;
		// pass 2 traces the net again at full resolution where this light's rays crossed it (its
		// mesh is finer than these pixels). Alpha: the shadow's strength there, 0 elsewhere.
		if ((flags & LIGHT_NET_FULLRES) != 0u)
		{
			bool netHit;
			netTransmission(shadowOrigin, Lk, tMax, 1.0, netHit);
			if (netHit)
				netStrength = max(share * receiver, 0.004);
		}
	}
	mul *= 1.0 - min(lost, 0.9);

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

	// Light from glowing lines (neon bars, rows of lamps): for each segment within reach, its light
	// integrated along it without shadows (8 points), times the fraction of it seen from here (a ray
	// to a point along it, varied per frame: the temporal pass averages). Times this pixel's colour,
	// like the bounce light (needs the colour: pc.fx.w).
	if (pc.fx.w > 0.0)
	{
		vec3 lo = P + n * mix(0.3 + 0.002 * w, 0.03 + 0.0003 * w, horizontal);
		uint lseed = hashU(uint(lc.x) * 7243u + uint(lc.y) * 3041u + uint(h2.y) * 15731u + 9973u);
		vec3 lineLight = vec3(0.0);
		for (int k = 0; k < int(h0.x); k++)
		{
			if (lights[k].a.w != 3.0)
				continue;
			vec3 A = lights[k].a.xyz, B = lights[k].b.xyz;
			float reach = lights[k].d.x;
			vec3 AB = B - A;
			float len = length(AB);
			// closest point of the segment
			float tc = clamp(dot(lo - A, AB) / max(len * len, 1e-6), 0.0, 1.0);
			if (distance(A + AB * tc, lo) >= reach)
				continue;
			float sum = 0.0;
			const int N = 8;
			for (int s = 0; s < N; s++)
			{
				vec3 X = A + AB * ((float(s) + 0.5) / float(N));
				vec3 toX = X - lo;
				float d2 = dot(toX, toX);
				float d = sqrt(d2);
				float ndl = dot(n, toX) / max(d, 1e-4);
				if (ndl <= 0.0 || d >= reach)
					continue;
				float fall = (1.0 - d / reach) * smoothstep(lights[k].d.y, lights[k].d.y * 2.0, d);
				sum += ndl * fall * fall / (d2 + 400.0);
			}
			if (sum <= 0.0)
				continue;
			sum *= len * lights[k].b.w / float(N);
			vec3 X = A + AB * rand01(lseed);
			vec3 toX = X - lo;
			float d = length(toX);
			float seen = d > 0.1 ? visibility(lo, toX / d, 0.05, max(d - 1.0, 0.1), false, 1.0) : 1.0;
			lineLight += lights[k].c.rgb * (sum * seen);
		}
		add += texelFetch(colorTex, ivec2(c), 0).rgb * lineLight;
	}

	// Light from the glowing things (neon bars, lamps): area lights, their whole surface glows.
	// Each pixel picks 4 points on them (weighted reservoir sampling over the triangles by their
	// unshadowed light here, then a random point on the picked triangle) and traces the points'
	// visibility: continuous light and soft shadows, the noise averaged by the upsample. Times
	// this pixel's colour, like the bounce light (needs the colour: pc.fx.w).
	const int emitTris = int(h0.y);
	if (emitTris > 0 && pc.fx.w > 0.0)
	{
		vec3 eo = P + n * mix(0.3 + 0.002 * w, 0.03 + 0.0003 * w, horizontal);
		uint seed = hashU(uint(lc.x) * 1973u + uint(lc.y) * 9277u + 26699u + uint(h2.y) * 7919u);
		const int SAMPLES = 4;
		int pick[SAMPLES] = int[SAMPLES](-1, -1, -1, -1);
		float pickW[SAMPLES] = float[SAMPLES](0.0, 0.0, 0.0, 0.0);
		float total = 0.0;
		for (int i = 0; i < emitTris; i++)
		{
			vec3 a = emitTri[3 * i].xyz, b = emitTri[3 * i + 1].xyz, cc = emitTri[3 * i + 2].xyz;
			vec3 toE = (a + b + cc) / 3.0 - eo;
			float d2 = dot(toE, toE);
			vec4 col = emitCol[int(emitTri[3 * i].w)];
			if (d2 >= col.w * col.w)
				continue;
			float ndl = dot(n, toE) * inversesqrt(d2);
			if (ndl <= 0.0)
				continue;
			float fall = 1.0 - sqrt(d2) / col.w;
			float wi = emitTri[3 * i + 1].w * ndl * fall * fall / (d2 + 400.0) * dot(col.rgb, vec3(0.3, 0.6, 0.1));
			if (wi <= 0.0)
				continue;
			total += wi;
			for (int r = 0; r < SAMPLES; r++)
				if (rand01(seed) * total < wi)
				{
					pick[r] = i;
					pickW[r] = wi;
				}
		}
		vec3 glow = vec3(0.0);
		for (int r = 0; r < SAMPLES; r++)
		{
			int i = pick[r];
			if (i < 0)
				continue;
			// a random point on the triangle
			float u = rand01(seed), v = rand01(seed);
			if (u + v > 1.0) { u = 1.0 - u; v = 1.0 - v; }
			vec3 a = emitTri[3 * i].xyz;
			vec3 X = a + (emitTri[3 * i + 1].xyz - a) * u + (emitTri[3 * i + 2].xyz - a) * v;
			vec3 toE = X - eo;
			float d2 = dot(toE, toE);
			float d = sqrt(d2);
			vec3 Le = toE / d;
			float ndl = dot(n, Le);
			vec4 col = emitCol[int(emitTri[3 * i].w)];
			if (ndl <= 0.0 || d >= col.w)
				continue;
			rayQueryEXT rq;
			rayQueryInitializeEXT(rq, tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullNoOpaqueEXT, 0xFF, eo, 0.05, Le, max(d - 1.0, 0.1));
			while (rayQueryProceedEXT(rq))
				;
			if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT)
				continue;
			float fall = 1.0 - d / col.w;
			vec3 f = col.rgb * (emitTri[3 * i + 1].w * ndl * fall * fall / (d2 + 400.0));
			// estimator: f / (picked weight / total), averaged over the samples
			glow += f * (total / pickW[r]) / float(SAMPLES);
		}
		add += texelFetch(colorTex, ivec2(c), 0).rgb * glow;
	}

	// Where the net's shadow falls on the court: from the court point behind this pixel along the
	// view ray, whatever this pixel shows (next to the net's base it mostly shows the net itself)
	if (pc.ground.z > 0.0 && pc.misc.z < 0.99 && dot(P, pc.up.xyz) < 0.0 && netFullRes)
	{
		vec3 G = P * (pc.ground.x / dot(P, pc.up.xyz));
		bool groundNetHit;
		netTransmission(G + pc.up.xyz * (0.03 + 0.0003 * G.z), normalize(pc.light.xyz), pc.misc.w, 1.0, groundNetHit);
		if (groundNetHit)
			netStrength = max(netStrength, 0.004);
	}
	MulColor = vec4(mul, netStrength);
	// alpha: whether this is a horizontal receiver, for pass 2
	AddColor = vec4(add + beamLight, horizontal);
}
#elif BLUR_PASS == 3
// Temporal accumulation at low resolution: this frame's noisy layers blended with the previous
// frame's history, reprojected with the camera's motion (the static world is rigid). History is
// rejected where the depth doesn't match (disocclusions, moving players) and clamped to the
// current neighbourhood's range (moving shadows on static ground don't lag). Up to h2.w frames.
// HistAux = (history length, view depth here).
void main()
{
	ivec2 q = ivec2(gl_FragCoord.xy);
	vec4 m = texelFetch(mulTex, q, 0), a = texelFetch(addTex, q, 0);
	vec2 c = lowToFull(vec2(q));
	float w = wAt(c);
	HistMul = m;
	HistAdd = a;
	HistAux = vec4(1.0, w, 0.0, 0.0);
	if (w == 0.0 || h2.z == 0.0)
		return;
	vec3 P = viewAt(c, w);
	vec4 P4 = vec4(P, 1.0);
	vec3 Pp = vec3(dot(prevRow0, P4), dot(prevRow1, P4), dot(prevRow2, P4));
	if (Pp.z < 1.0)
		return;
	vec2 pvr = Pp.xy * pc.proj.xy / Pp.z + pc.proj.zw;
	vec2 pix = vec2((pvr.x - pc.pixToPvrX.z) / pc.pixToPvrX.x, (pvr.y - pc.pixToPvrY.z) / pc.pixToPvrY.y);
	vec2 lp = pix / pc.misc.x - 0.5;
	ivec2 i0 = ivec2(floor(lp));
	vec2 f = lp - vec2(i0);
	vec4 hm = vec4(0.0), ha = vec4(0.0);
	float hl = 0.0, wsum = 0.0;
	for (int t = 0; t < 4; t++)
	{
		ivec2 o = ivec2(t & 1, t >> 1);
		ivec2 s = i0 + o;
		if (any(lessThan(s, ivec2(0))) || any(greaterThanEqual(vec2(s), h7.xy)))
			continue;
		vec4 aux = texelFetch(prevHistAux, s, 0);
		if (aux.y == 0.0 || abs(aux.y - Pp.z) > 0.02 * Pp.z + 0.5)
			continue;
		float bw = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
		hm += texelFetch(prevHistMul, s, 0) * bw;
		ha += texelFetch(prevHistAdd, s, 0) * bw;
		hl += aux.x * bw;
		wsum += bw;
	}
	if (wsum < 0.25)
		return;
	hm /= wsum;
	ha /= wsum;
	hl /= wsum;
	// the current 3x3 neighbourhood on the same surface: mean and deviation
	vec3 m1 = vec3(0.0), m2 = vec3(0.0), a1 = vec3(0.0), a2 = vec3(0.0);
	float n = 0.0;
	for (int y = -1; y <= 1; y++)
		for (int x = -1; x <= 1; x++)
		{
			ivec2 s = q + ivec2(x, y);
			float ws = wAt(lowToFull(vec2(s)));
			if (ws == 0.0 || abs(ws - w) > 0.02 * w + 0.5)
				continue;
			vec3 vm = texelFetch(mulTex, s, 0).rgb, va = texelFetch(addTex, s, 0).rgb;
			m1 += vm; m2 += vm * vm;
			a1 += va; a2 += va * va;
			n += 1.0;
		}
	m1 /= n; m2 /= n; a1 /= n; a2 /= n;
	vec3 sm = sqrt(max(m2 - m1 * m1, 0.0)), sa = sqrt(max(a2 - a1 * a1, 0.0));
	const float gamma = 1.5;
	hm.rgb = clamp(hm.rgb, m1 - gamma * sm - 0.01, m1 + gamma * sm + 0.01);
	ha.rgb = clamp(ha.rgb, a1 - gamma * sa - 0.002, a1 + gamma * sa + 0.002);
	float len = min(hl + 1.0, h2.w);
	float alpha = 1.0 / len;
	HistMul = vec4(mix(hm.rgb, m.rgb, alpha), m.a);
	HistAdd = vec4(mix(ha.rgb, a.rgb, alpha), a.a);
	HistAux = vec4(len, w, 0.0, 0.0);
}
#else
// Pass 2: full-res depth-aware upsample over 5x5 low-res pixels, weights (0.5, 1, 1, 1, 0.5) per
// axis: every phase of the 4x4 rotation pattern gets the same weight, so the pattern averages out.
// BLUR_PASS 1: multiplied onto the color, 2: added.
void main()
{
	vec2 c = floor(gl_FragCoord.xy) + 0.5;
	float w = wAt(c);
	FragColor = vec4(BLUR_PASS == 1 ? 1.0 : 0.0);
	if (w == 0.0)
	{
#if BLUR_PASS == 2
		// the sky: the floodlights' beams in front of it (smooth, no depth to follow)
		FragColor = vec4(texture(addTex, c / pc.misc.x / vec2(textureSize(addTex, 0))).rgb, 1.0);
#endif
		return;
	}
	vec3 P = viewAt(c, w);
	const bool onGround = snapGround(P);
	w = P.z;
	// Whether this pixel is a horizontal receiver (the ground), like pass 1 decides it: the most
	// horizontal of the normals from its four pairs of neighbours
	float horizontal = onGround ? 1.0 : 0.0;
	if (!onGround && pc.up.w > 0.0)
	{
		vec3 Pc = viewAt(c, wAt(c));
		float wr = wAt(c + vec2(1, 0)), wl = wAt(c - vec2(1, 0));
		float wd = wAt(c + vec2(0, 1)), wu = wAt(c - vec2(0, 1));
		vec3 xs[2] = vec3[2](viewAt(c + vec2(1, 0), wr) - Pc, Pc - viewAt(c - vec2(1, 0), wl));
		vec3 ys[2] = vec3[2](viewAt(c + vec2(0, 1), wd) - Pc, Pc - viewAt(c - vec2(0, 1), wu));
		float bestUp = -1.0;
		for (int i = 0; i < 2; i++)
			for (int j = 0; j < 2; j++)
				if ((i == 0 ? wr : wl) != 0.0 && (j == 0 ? wd : wu) != 0.0)
				{
					vec3 m = normalize(cross(xs[i], ys[j]));
					bestUp = max(bestUp, abs(dot(m, pc.up.xyz)));
				}
		horizontal = smoothstep(pc.fx.x, pc.fx.y, bestUp);
	}
	vec2 b = floor(c / pc.misc.x);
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
		float ndl = dot(pc.up.xyz, normalize(pc.light.xyz));
		strength = ndl > 0.02 ? 1.0 - pc.misc.z / min(1.0, pc.misc.z + ndl) : 0.0;
	}
	if (strength > 0.0 && pc.misc.z < 0.99)
	{
		vec3 L = normalize(pc.light.xyz);
		vec3 n = onGround ? pc.up.xyz : vec3(0.0);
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

struct RTPushConstants
{
	float pixToPvrX[4];
	float pixToPvrY[4];
	float proj[4];
	float light[4];
	float up[4];
	float misc[4];
	float fx[4];
	float ground[4];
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
	for (int i = 0; i < 2; i++)
	{
		temporalFramebuffer[i].reset();
		histMul[i].reset();
		histAdd[i].reset();
		histAux[i].reset();
	}
	temporalPipeline.reset();
	temporalRenderPass.reset();
	histValid = false;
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
		vk::AttachmentDescription lowAttachment(vk::AttachmentDescriptionFlags(), vk::Format::eR16G16B16A16Sfloat, vk::SampleCountFlagBits::e1,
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
		// temporal accumulation: history mul, add, aux (written over the previous frame's reads)
		std::array<vk::AttachmentDescription, 3> histAttachments = { lowAttachment, lowAttachment, lowAttachment };
		std::array<vk::AttachmentReference, 3> histReferences = {
			vk::AttachmentReference(0, vk::ImageLayout::eColorAttachmentOptimal),
			vk::AttachmentReference(1, vk::ImageLayout::eColorAttachmentOptimal),
			vk::AttachmentReference(2, vk::ImageLayout::eColorAttachmentOptimal),
		};
		vk::SubpassDescription histSubpass(vk::SubpassDescriptionFlags(), vk::PipelineBindPoint::eGraphics, nullptr, histReferences);
		std::array<vk::SubpassDependency, 2> histDependencies = {
			vk::SubpassDependency(vk::SubpassExternal, 0,
					vk::PipelineStageFlagBits::eFragmentShader | vk::PipelineStageFlagBits::eColorAttachmentOutput, vk::PipelineStageFlagBits::eColorAttachmentOutput,
					vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eColorAttachmentWrite, vk::AccessFlagBits::eColorAttachmentWrite),
			shadowDependency,
		};
		temporalRenderPass = device.createRenderPassUnique(vk::RenderPassCreateInfo(vk::RenderPassCreateFlags(), histAttachments, histSubpass, histDependencies));

		std::array<vk::DescriptorSetLayoutBinding, 14> bindings = {
			vk::DescriptorSetLayoutBinding(0, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(1, vk::DescriptorType::eAccelerationStructureKHR, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(2, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(3, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(4, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(5, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(6, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(7, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(8, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(9, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(10, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(11, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(12, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(13, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment),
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
		vk::UniqueShaderModule temporalFs = ShaderCompiler::CompileSpirv14(vk::ShaderStageFlagBits::eFragment,
				source.substr(0, afterVersion) + "#define BLUR_PASS 3\n" + source.substr(afterVersion));
		if (!vs || !fs || !shadowFs || !addFs || !temporalFs)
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
		std::array<vk::PipelineColorBlendAttachmentState, 3> noBlends3 = { noBlend, noBlend, noBlend };
		vk::PipelineColorBlendStateCreateInfo temporalBlend(vk::PipelineColorBlendStateCreateFlags(), false, vk::LogicOp::eNoOp, noBlends3);
		stages[1].module = *temporalFs;
		createInfo.pColorBlendState = &temporalBlend;
		createInfo.renderPass = *temporalRenderPass;
		temporalPipeline = device.createGraphicsPipelineUnique(VulkanContext::Instance()->GetPipelineCache(), createInfo).value;

		sampler = device.createSamplerUnique(vk::SamplerCreateInfo(vk::SamplerCreateFlags(), vk::Filter::eNearest, vk::Filter::eNearest,
				vk::SamplerMipmapMode::eNearest, vk::SamplerAddressMode::eClampToEdge, vk::SamplerAddressMode::eClampToEdge,
				vk::SamplerAddressMode::eClampToEdge, 0.f, false, 1.f, false, vk::CompareOp::eNever, 0.f, 0.f,
				vk::BorderColor::eFloatOpaqueBlack));
		netSampler = device.createSamplerUnique(vk::SamplerCreateInfo(vk::SamplerCreateFlags(), vk::Filter::eLinear, vk::Filter::eLinear,
				vk::SamplerMipmapMode::eLinear, vk::SamplerAddressMode::eRepeat, vk::SamplerAddressMode::eRepeat,
				vk::SamplerAddressMode::eRepeat, 0.f, false, 1.f, false, vk::CompareOp::eNever, 0.f, VK_LOD_CLAMP_NONE,
				vk::BorderColor::eFloatOpaqueBlack));

		std::array<vk::DescriptorPoolSize, 3> poolSizes = {
			vk::DescriptorPoolSize(vk::DescriptorType::eCombinedImageSampler, DescSetCount * 2 * 8),
			vk::DescriptorPoolSize(vk::DescriptorType::eStorageBuffer, DescSetCount * 2 * 5),
			vk::DescriptorPoolSize(vk::DescriptorType::eAccelerationStructureKHR, DescSetCount * 2),
		};
		// two sets per frame: pass 1 + temporal (current layers), pass 2 (accumulated layers)
		descPool = device.createDescriptorPoolUnique(vk::DescriptorPoolCreateInfo(vk::DescriptorPoolCreateFlags(), DescSetCount * 2, poolSizes));
		std::vector<vk::DescriptorSetLayout> layouts(DescSetCount * 2, *descSetLayout);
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
	mulImage->Init(width, height, vk::Format::eR16G16B16A16Sfloat, usage, "RT MUL");
	addImage = std::make_unique<FramebufferAttachment>(VulkanContext::Instance()->GetPhysicalDevice(), getDevice());
	addImage->Init(width, height, vk::Format::eR16G16B16A16Sfloat, usage, "RT ADD");
	std::array<vk::ImageView, 2> views = { mulImage->GetImageView(), addImage->GetImageView() };
	shadowFramebuffer = getDevice().createFramebufferUnique(vk::FramebufferCreateInfo(vk::FramebufferCreateFlags(), *shadowRenderPass, views, width, height, 1));
	for (int i = 0; i < 2; i++)
	{
		temporalFramebuffer[i].reset();
		auto make = [&](std::unique_ptr<FramebufferAttachment>& img, const char *name) {
			img = std::make_unique<FramebufferAttachment>(VulkanContext::Instance()->GetPhysicalDevice(), getDevice());
			img->Init(width, height, vk::Format::eR16G16B16A16Sfloat, usage, name);
		};
		make(histMul[i], "RT HIST MUL");
		make(histAdd[i], "RT HIST ADD");
		make(histAux[i], "RT HIST AUX");
		std::array<vk::ImageView, 3> hviews = { histMul[i]->GetImageView(), histAdd[i]->GetImageView(), histAux[i]->GetImageView() };
		temporalFramebuffer[i] = getDevice().createFramebufferUnique(vk::FramebufferCreateInfo(vk::FramebufferCreateFlags(), *temporalRenderPass, hviews, width, height, 1));
	}
	histValid = false;
	histFresh = true;
}

namespace {
// Everything a frame's acceleration structures use, released when the frame is done
struct RTFrameResources : public Deletable
{
	std::unique_ptr<BufferData> vertices, indices, instances, netUVs, lights, cornerNormals;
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

void VulkanRTShadows::apply(vk::CommandBuffer cmdBuffer, vk::Image colorImage, vk::ImageView colorView, vk::ImageView depthView,
		const vk::Extent2D& extent, const rend_context& ctx, const glm::mat4& viewportMatrix, FlightManager *flightManager)
{
	if (extent.width == 0 || extent.height == 0 || !init())
		return;
	const RtCamera cam = aot_rt_camera(&ctx);
	if (!cam.valid)
		return;
	// the low-res targets first: a (re)created history is not reused this frame
	try {
		const float s0 = std::max(1.f, std::floor(extent.height / 1080.f + 0.5f));
		createShadowImages((u32)std::ceil(extent.width / s0), (u32)std::ceil(extent.height / s0));
	} catch (const vk::SystemError& e) {
		WARN_LOG(RENDERER, "RT image creation failed: %s", e.what());
		failed = true;
		return;
	}
	// Camera motion since the previous frame, from the world frame (the static world is rigid). A
	// different world (another scene) or a projection change is a cut: no reuse.
	{
		viewToPrevValid = false;
		if (cam.worldValid)
		{
			glm::mat4 w(1.f);
			for (int r = 0; r < 3; r++)
			{
				for (int k = 0; k < 3; k++)
					w[k][r] = cam.world[r * 3 + k];
				w[3][r] = cam.world[9 + r];
			}
			if (prevWorldValid)
			{
				// (a cut: the camera jumps more than ~5 m or turns more than ~25 deg in a frame)
				const glm::mat4 m = prevWorldToView * glm::inverse(w);
				const float jump = glm::length(glm::vec3(m[3]));
				const float turn = m[0][0] + m[1][1] + m[2][2];
				if (jump < 50.f && turn > 1.f + 2.f * 0.9f)
				{
					viewToPrevView = m;
					viewToPrevValid = true;
				}
			}
			prevWorldToView = w;
			prevWorldValid = true;
		}
		else
			prevWorldValid = false;
		if (!viewToPrevValid)
			viewToPrevView = glm::mat4(1.f);
		if (getenv("VNBA_RT_LOGWORLD") != nullptr && FrameCount % 25 == 0)
			WARN_LOG(RENDERER, "RT motion: frame %u %s move %.2f", FrameCount, viewToPrevValid ? "reuse" : "cut",
					glm::length(glm::vec3(viewToPrevView[3])));
	}
	// View-space vertices: w = 1/z, x = (sx - cx) w / fx, y = (sy - cy) w / fy.
	// Far background and 2D overlays (w out of range) are left out.
	constexpr float minW = 2.f, maxW = 5000.f;
	positions.resize(ctx.verts.size() * 3);
	std::vector<u8> validVertex(ctx.verts.size());
	for (size_t i = 0; i < ctx.verts.size(); i++)
	{
		const Vertex& v = ctx.verts[i];
		const float w = v.z > 0.f ? 1.f / v.z : 0.f;
		validVertex[i] = w >= minW && w <= maxW;
		positions[i * 3 + 0] = (v.x - cam.cx) * w / cam.fx;
		positions[i * 3 + 1] = (v.y - cam.cy) * w / cam.fy;
		positions[i * 3 + 2] = w;
	}
	// Strips, separated by primitive restart indices, to triangles
	const u32 vertCount = (u32)ctx.verts.size();
	auto addTriangles = [&](const PolyParam& pp) {
		if ((size_t)pp.first + pp.count > ctx.idx.size())
			return;
		u32 stripPos = 0;
		u32 prev[2] {};
		for (u32 j = 0; j < pp.count; j++)
		{
			const u32 v = ctx.idx[pp.first + j];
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
				if (a != b && b != v && a != v && validVertex[a] && validVertex[b] && validVertex[v])
				{
					indices.push_back(a);
					indices.push_back(b);
					indices.push_back(v);
				}
			}
			prev[0] = prev[1];
			prev[1] = v;
			stripPos++;
		}
	};
	// Casters: opaque strips (punch-through is mostly crowd and fences: blocky shadows), then the
	// net (translucent mesh), a second geometry that lets part of the light through
	// The 3D tutorial props (joystick, buttons, the arrow of "how to play") are untextured opaque
	// models drawn into the scene: they mustn't cast shadows. (The ball, also untextured, is ~1 unit.)
	auto isOverlayProp = [&](const PolyParam& pp) {
		if (pp.pcw.Texture || (size_t)pp.first + pp.count > ctx.idx.size())
			return false;
		float lo[3] = { 1e30f, 1e30f, 1e30f }, hi[3] = { -1e30f, -1e30f, -1e30f };
		for (u32 j = 0; j < pp.count; j++)
		{
			const u32 v = ctx.idx[pp.first + j];
			if (v >= vertCount || !validVertex[v])
				continue;
			for (int k = 0; k < 3; k++)
			{
				lo[k] = std::min(lo[k], positions[v * 3 + k]);
				hi[k] = std::max(hi[k], positions[v * 3 + k]);
			}
		}
		const float size = std::max({ hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2] });
		return size > 2.f && size < 50.f;
	};
	indices.clear();
	for (const PolyParam& pp : ctx.global_param_op)
		if (!isOverlayProp(pp) && !aot_rt_is_net_tape(pp.tsp.full, pp.tcw.full))
			addTriangles(pp);
	// The court's layers: flat horizontal triangles below the camera, area per 0.1 unit of height.
	// The dominant height is the court's surface, the layers up to 1 unit under it are the court too
	// (lines lie ~2 cm under its surface); the lower layers are left out of the casters and their
	// pixels are moved onto the top layer by the shaders (snapGround).
	float groundTop = 0.f, groundLow = 0.f;
	bool groundValid = false;
	glm::vec3 upDir(cam.up[0], cam.up[1], cam.up[2]);
	auto vertexAt = [&](u32 v) { return glm::vec3(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]); };
	// The estimated up direction is ~1 deg off: over a 20 m court that's more than the layers'
	// spacing. The court isn't even parallel to the other flat surfaces (VT1: the stands' steps are
	// ~0.5 deg off it), so an average of them won't do: the court is the plane with the largest area
	// of nearly horizontal triangles below the camera, and its normal is the up direction. (Averaged,
	// the court's triangles weren't flat enough for the layers below and a step of the stands, out of
	// view, could pass for the ground, with a different one from frame to frame: the pixels of upright
	// surfaces at its height, e.g. a band across the umpire chair's box, were taken for the ground.)
	float groundPlaneH = 0.f;
	bool groundPlane = false;
	if (cam.upValid && cam.upAgreeing >= 8)
	{
		struct Flat { glm::vec3 n; float d, area; size_t i; };
		std::vector<Flat> flats;
		for (size_t i = 0; i + 2 < indices.size(); i += 3)
		{
			const glm::vec3 p0 = vertexAt(indices[i]), p1 = vertexAt(indices[i + 1]), p2 = vertexAt(indices[i + 2]);
			glm::vec3 nrm = glm::cross(p1 - p0, p2 - p0);
			const float len = glm::length(nrm);
			if (len < 1e-4f || glm::dot(p0, upDir) > -3.f)
				continue;
			if (glm::dot(nrm, upDir) < 0.f)
				nrm = -nrm;
			nrm /= len;
			if (glm::dot(nrm, upDir) > 0.99f)
				flats.push_back({ nrm, glm::dot(nrm, (p0 + p1 + p2) / 3.f), len / 2.f, i });
		}
		// candidate planes: the largest triangles'; a triangle is on a plane when its vertices are
		// within 3 cm of it
		std::vector<size_t> seeds(flats.size());
		for (size_t k = 0; k < seeds.size(); k++)
			seeds[k] = k;
		const size_t seedCount = std::min<size_t>(seeds.size(), 64);
		std::partial_sort(seeds.begin(), seeds.begin() + seedCount, seeds.end(),
				[&](size_t a, size_t b) { return flats[a].area > flats[b].area; });
		float bestArea = 0.f;
		glm::vec3 bestSum(0.f);
		for (size_t s = 0; s < seedCount; s++)
		{
			const Flat& seed = flats[seeds[s]];
			float area = 0.f;
			glm::vec3 sum(0.f);
			for (const Flat& f : flats)
			{
				if (glm::dot(f.n, seed.n) < 0.9995f)
					continue;
				bool on = true;
				for (int k = 0; k < 3 && on; k++)
					on = std::abs(glm::dot(seed.n, vertexAt(indices[f.i + k])) - seed.d) < 0.3f;
				if (on)
				{
					area += f.area;
					sum += f.n * f.area;
				}
			}
			if (area > bestArea)
			{
				bestArea = area;
				bestSum = sum;
				groundPlaneH = seed.d;
			}
		}
		if (bestArea > 200.f)	// ~2 m2
		{
			upDir = glm::normalize(bestSum);
			groundPlane = true;
		}
	}
	// With the world frame (the static world's model space), heights are measured from its origin
	// along its exact vertical: the layer bins below stay put in the world. Measured from the
	// camera, their edges slid along the ground as it moved, and the court's height jumped by up to
	// a bin (10 cm) from frame to frame: shadows and their edges shook (VT1 close-ups).
	float hOff = 0.f, binCentre = 0.f;
	static const bool groundWorld = getenv("VNBA_RT_GROUND_WORLD") == nullptr || atoi(getenv("VNBA_RT_GROUND_WORLD")) != 0;
	if (groundPlane && cam.worldValid && groundWorld)
	{
		const glm::vec3 wy(cam.world[1], cam.world[4], cam.world[7]);
		const float wl = glm::length(wy);
		if (wl > 1e-4f && std::abs(glm::dot(wy / wl, upDir)) > 0.9986f)	// within ~3 deg
		{
			const float sign = glm::dot(wy, upDir) > 0.f ? 1.f : -1.f;
			const float planeBefore = groundPlaneH;
			const glm::vec3 seedPoint = upDir * planeBefore;
			upDir = wy / wl * sign;
			groundPlaneH = glm::dot(seedPoint, upDir);
			hOff = glm::dot(glm::vec3(cam.world[9], cam.world[10], cam.world[11]), upDir);
			binCentre = 0.5f;	// bins centred on the world's heights (the court at 0)
		}
	}
	auto flatHeight = [&](u32 a, u32 b, u32 c, float& h, float& area) {
		const glm::vec3 p0 = vertexAt(a), p1 = vertexAt(b), p2 = vertexAt(c);
		const glm::vec3 nrm = glm::cross(p1 - p0, p2 - p0);
		const float len = glm::length(nrm);
		if (len < 1e-4f || std::abs(glm::dot(nrm / len, upDir)) < 0.995f)
			return false;
		const float h0 = glm::dot(p0, upDir), h1 = glm::dot(p1, upDir), h2 = glm::dot(p2, upDir);
		if (std::max({ h0, h1, h2 }) - std::min({ h0, h1, h2 }) > 0.05f || h0 > -3.f)
			return false;
		h = (h0 + h1 + h2) / 3.f;
		area = len / 2.f;
		return true;
	};
	if (groundPlane)
	{
		std::map<int, float> layers;
		for (size_t i = 0; i + 2 < indices.size(); i += 3)
		{
			float h, area;
			if (flatHeight(indices[i], indices[i + 1], indices[i + 2], h, area))
				layers[(int)std::floor((h - hOff) / 0.1f + binCentre)] += area;
		}
		// the court's top layer: the largest around the court's plane
		const int planeBin = (int)std::floor((groundPlaneH - hOff) / 0.1f + binCentre);
		int dominant = 0;
		float dominantArea = 0.f;
		for (const auto& [bin, area] : layers)
			if (std::abs(bin - planeBin) <= 10 && area > dominantArea)
			{
				dominantArea = area;
				dominant = bin;
			}
		if (dominantArea > 200.f)	// ~2 m2
		{
			// The top layer is the dominant one, the visible court the players stand on (plus the
			// bins right above it with a good part of its area: the same surface, binned apart by a
			// slight tilt). Smaller flat surfaces up to 1 unit above it are something else (in VT1 a
			// layer 10 cm above the grass): taking them as the top moved every ground point up
			// along its view ray, and the shadows away from the feet.
			int top = dominant, low = dominant;
			while (layers.count(top + 1) && layers[top + 1] > dominantArea * 0.25f)
				top++;
			for (const auto& [bin, area] : layers)
				if (bin < dominant && dominant - bin <= 10 && area > dominantArea * 0.002f)
					low = std::min(low, bin);
			// Thin flat layers up to 1 unit above it (VT2's court lines lie 5-7 cm above its grass)
			// don't cast shadows either: their edges would shade the grass along the lines
			int above = top;
			for (const auto& [bin, area] : layers)
				if (bin > top && bin - dominant <= 10 && area > dominantArea * 0.002f)
					above = std::max(above, bin);
			// (bin b covers heights [b - binCentre, b + 1 - binCentre) x 0.1 above hOff)
			groundTop = (top + 0.5f - binCentre) * 0.1f + hOff;
			groundLow = (low - binCentre) * 0.1f + hOff;
			const float aboveTop = (above + 1 - binCentre) * 0.1f + hOff;
			groundValid = true;
			// drop the other layers' triangles
			size_t out = 0;
			for (size_t i = 0; i + 2 < indices.size(); i += 3)
			{
				float h, area;
				if (flatHeight(indices[i], indices[i + 1], indices[i + 2], h, area)
						&& ((h < groundTop - 0.1f && h > groundLow - 0.05f) || (h > groundTop + 0.05f && h < aboveTop + 0.05f)))
					continue;
				indices[out++] = indices[i];
				indices[out++] = indices[i + 1];
				indices[out++] = indices[i + 2];
			}
			indices.resize(out);
			if (indices.empty())
				return;
		}
	}
	const u32 opaqueTris = (u32)(indices.size() / 3);
	// Smooth normals per triangle corner: the faces sharing the corner's position (to 0.005 units)
	// within 60 deg of its own face (sharp edges, e.g. a box's, stay sharp), weighted by area
	{
		std::vector<glm::vec3> faceN(opaqueTris);
		for (u32 t = 0; t < opaqueTris; t++)
		{
			const glm::vec3 p0 = vertexAt(indices[t * 3]), p1 = vertexAt(indices[t * 3 + 1]), p2 = vertexAt(indices[t * 3 + 2]);
			faceN[t] = glm::cross(p1 - p0, p2 - p0);	// (length: twice the area)
		}
		auto key = [&](u32 v) {
			auto q = [&](int k) { return (u64)(u32)(s32)std::lround(positions[v * 3 + k] * 200.f) & 0x1fffff; };
			return q(0) | (q(1) << 21) | (q(2) << 42);
		};
		cornerKeys.resize((size_t)opaqueTris * 3);
		for (u32 c = 0; c < opaqueTris * 3; c++)
			cornerKeys[c] = { key(indices[c]), c };
		std::sort(cornerKeys.begin(), cornerKeys.end());
		cornerNormals.assign((size_t)opaqueTris * 9, 0.f);
		for (size_t g = 0; g < cornerKeys.size(); )
		{
			size_t e = g + 1;
			while (e < cornerKeys.size() && cornerKeys[e].first == cornerKeys[g].first)
				e++;
			for (size_t a = g; a < e; a++)
			{
				const u32 c = cornerKeys[a].second;
				const glm::vec3 own = faceN[c / 3];
				const float ownLen = glm::length(own);
				glm::vec3 sum = own;
				if (ownLen > 1e-8f && e - g < 64)
					for (size_t b = g; b < e; b++)
					{
						if (b == a)
							continue;
						const glm::vec3 other = faceN[cornerKeys[b].second / 3];
						const float otherLen = glm::length(other);
						if (otherLen < 1e-8f)
							continue;
						// (either winding: strips of different models may face either way)
						const float cosA = glm::dot(own, other) / (ownLen * otherLen);
						if (std::abs(cosA) > 0.5f)
							sum += cosA > 0.f ? other : -other;
					}
				const float len = glm::length(sum);
				if (len > 1e-8f)
					for (int k = 0; k < 3; k++)
						cornerNormals[(size_t)c * 3 + k] = sum[k] / len;
			}
			g = e;
		}
	}
	translucentRanges(ctx, -1, trRanges);
	for (const TranslucentRange& r : trRanges)
	{
		const PolyParam& pp = ctx.global_param_tr[r.poly];
		if (aot_rt_is_net(pp.tsp.full, pp.tcw.full))
			forEachTriangle(ctx, r, [&](u32 a, u32 b, u32 c) {
				if (validVertex[a] && validVertex[b] && validVertex[c])
				{
					indices.push_back(a);
					indices.push_back(b);
					indices.push_back(c);
				}
			});
	}
	const u32 netMeshTris = (u32)(indices.size() / 3) - opaqueTris;
	// the tape, ~5 cm wide: its shadow is too thin for the reduced resolution, so it goes with the
	// net (full resolution), as a solid part
	for (const PolyParam& pp : ctx.global_param_op)
		if (aot_rt_is_net_tape(pp.tsp.full, pp.tcw.full))
			addTriangles(pp);
	const u32 netTris = (u32)(indices.size() / 3) - opaqueTris;
	// (VNBA_RT_LOGWORLD: the world frame and where the net's centre and the camera are in it)
	if (getenv("VNBA_RT_LOGWORLD") != nullptr && FrameCount % 25 == 0)
	{
		glm::vec3 netCentre(0.f);
		for (size_t i = (size_t)opaqueTris * 3; i < ((size_t)opaqueTris + netMeshTris) * 3; i++)
			netCentre += vertexAt(indices[i]);
		if (netMeshTris > 0)
			netCentre /= (float)(netMeshTris * 3);
		if (cam.worldValid)
		{
			const glm::mat3 R = glm::transpose(glm::mat3(cam.world[0], cam.world[1], cam.world[2], cam.world[3], cam.world[4],
					cam.world[5], cam.world[6], cam.world[7], cam.world[8]));
			const glm::vec3 t(cam.world[9], cam.world[10], cam.world[11]);
			const glm::mat3 Ri = glm::inverse(R);
			const glm::vec3 netW = Ri * (netCentre - t), camW = Ri * -t;
			WARN_LOG(RENDERER, "RT world: frame %u draws %u scale %.4f net(world) %.1f %.1f %.1f (%u tris) camera(world) %.1f %.1f %.1f up(world) %.3f %.3f %.3f",
					FrameCount, cam.worldAgreeing, glm::length(R[0]), netW.x, netW.y, netW.z, netMeshTris, camW.x, camW.y, camW.z,
					(Ri * upDir).x, (Ri * upDir).y, (Ri * upDir).z);
		}
		else
			WARN_LOG(RENDERER, "RT world: frame %u none", FrameCount);
	}
	if (opaqueTris == 0)
		return;
	// The scene config: the stage being played
	const RtSceneDef *scene = aot_rt_scene();
	const RtStageDef *stage = scene != nullptr ? &scene->stage(cam.stage) : nullptr;
	const u32 fxBits = aot_rt_effects();
	// Glowing things (the stage's emitters): their triangles are area lights (up to 256), with up to
	// 4 colours (colour x intensity, reach)
	struct EmitTri { glm::vec3 a, b, c; u32 color; };
	std::vector<EmitTri> emitTris;
	std::vector<std::array<float, 4>> emitColors;
	if (stage != nullptr && !stage->emitters.empty())
	{
		auto colorIndex = [&](const RtEmitterDef& e) {
			const std::array<float, 4> c { e.color[0] * e.intensity, e.color[1] * e.intensity, e.color[2] * e.intensity, e.reach };
			for (u32 i = 0; i < emitColors.size(); i++)
				if (emitColors[i] == c)
					return i;
			if (emitColors.size() == 4)
				return 3u;
			emitColors.push_back(c);
			return (u32)emitColors.size() - 1;
		};
		auto addTri = [&](u32 a, u32 b, u32 c, u32 color) {
			if (emitTris.size() >= 256 || !validVertex[a] || !validVertex[b] || !validVertex[c])
				return;
			emitTris.push_back({ vertexAt(a), vertexAt(b), vertexAt(c), color });
		};
		auto emitterOf = [&](const PolyParam& pp, int list) -> const RtEmitterDef * {
			for (const RtEmitterDef& e : stage->emitters)
				if (e.match.matches(pp.tsp.full, pp.tcw.full, list))
					return &e;
			return nullptr;
		};
		for (const PolyParam& pp : ctx.global_param_op)
			if (const RtEmitterDef *e = emitterOf(pp, RtPolyMatch::Opaque); e != nullptr && (size_t)pp.first + pp.count <= ctx.idx.size())
			{
				const u32 color = colorIndex(*e);
				u32 stripPos = 0, prev[2] {};
				for (u32 j = 0; j < pp.count; j++)
				{
					const u32 v = ctx.idx[pp.first + j];
					if (v >= vertCount) { stripPos = 0; continue; }
					if (stripPos >= 2)
						addTri(prev[0], prev[1], v, color);
					prev[0] = prev[1];
					prev[1] = v;
					stripPos++;
				}
			}
		for (const TranslucentRange& r : trRanges)
		{
			const PolyParam& pp = ctx.global_param_tr[r.poly];
			if (const RtEmitterDef *e = emitterOf(pp, RtPolyMatch::Translucent); e != nullptr)
			{
				const u32 color = colorIndex(*e);
				forEachTriangle(ctx, r, [&](u32 a, u32 b, u32 c) { addTri(a, b, c, color); });
			}
		}
	}
	// the net's texture coordinates per triangle corner, and its texture
	Texture *netTexture = nullptr;
	for (const PolyParam& pp : ctx.global_param_tr)
		if (aot_rt_is_net(pp.tsp.full, pp.tcw.full) && pp.texture != nullptr)
		{
			netTexture = static_cast<Texture *>(pp.texture);
			break;
		}
	netUVs.clear();
	for (size_t i = (size_t)opaqueTris * 3; i < indices.size(); i++)
	{
		// (the tape: solid, marked by an out of range coordinate)
		const bool tape = i >= ((size_t)opaqueTris + netMeshTris) * 3;
		netUVs.push_back(tape ? 1e9f : ctx.verts[indices[i]].u);
		netUVs.push_back(tape ? 1e9f : ctx.verts[indices[i]].v);
	}
	// the net texture's density: texels per unit
	float netTexelsPerUnit = 0.f;
	if (netTexture != nullptr && netUVs.size() >= 6)
	{
		double uvArea = 0, worldArea = 0;
		for (size_t t = 0; t + 2 < (size_t)netMeshTris * 3; t += 3)
		{
			const glm::vec3 p0 = vertexAt(indices[opaqueTris * 3 + t]);
			const glm::vec3 p1 = vertexAt(indices[opaqueTris * 3 + t + 1]);
			const glm::vec3 p2 = vertexAt(indices[opaqueTris * 3 + t + 2]);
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

	// The light buffer (see the shader's Lights block): header, emitter colours, lights, emitter
	// triangles
	enum LightFlags : u32 { Baked = 1, Ground = 2, Bodies = 4, NetTraced = 8, NetFullRes = 16, Media = 32, Surface = 64 };
	constexpr size_t MaxLights = 64, EmitColAt = 32, LightsAt = 48, EmitTrisAt = LightsAt + MaxLights * 16;
	std::vector<float> lightData(EmitTrisAt + 768 * 4);
	u32 lightCount = 0;
	auto addLight = [&](u32 type, const glm::vec3& pos, const glm::vec3& axis, float cosOuter, const glm::vec3& color, u32 flags,
			float radius, float share, int rays, float cosInner) {
		if (lightCount == MaxLights)
			return;
		float *l = &lightData[LightsAt + lightCount * 16];
		l[0] = pos.x; l[1] = pos.y; l[2] = pos.z; l[3] = (float)type;
		l[4] = axis.x; l[5] = axis.y; l[6] = axis.z; l[7] = cosOuter;
		l[8] = color.r; l[9] = color.g; l[10] = color.b; l[11] = (float)flags;
		l[12] = radius; l[13] = share; l[14] = (float)rays; l[15] = cosInner;
		lightCount++;
	};
	const RtRenderDef render = scene != nullptr ? scene->render : RtRenderDef();
	lightData[7] = render.bodyShadowStrength;
	lightData[8] = render.bodyConeRadius;
	// (VNBA_RT_BEAMS_NOVIS: beams without their shadows, for checks; h2.x's sign)
	if (getenv("VNBA_RT_BEAMS_NOVIS") != nullptr)
		lightData[8] = -lightData[8];
	// temporal accumulation: frame index (varies the samples), whether the history can be reused
	// (the camera's motion is known: no cut, the world was found), the history length cap,
	// view -> previous view, the low-res size
	{
		const float s = std::max(1.f, std::floor(extent.height / 1080.f + 0.5f));
		lightData[9] = (float)(frameIndex++ & 0xffff);
		lightData[10] = viewToPrevValid && histValid ? 1.f : 0.f;
		lightData[11] = 8.f;
		for (int r = 0; r < 3; r++)
			for (int k = 0; k < 4; k++)
				lightData[16 + r * 4 + k] = viewToPrevView[k][r];
		lightData[28] = std::ceil(extent.width / s);
		lightData[29] = std::ceil(extent.height / s);
	}
	// The court frame (world space): centre on the ground under the net's middle, across = along the
	// net (world x), along = down the court (world z), up (world y). From the world frame when this
	// frame's static world is the court's (its origin on the ground): the lights stay when the net
	// leaves the view. Otherwise from the net in view (principal axis of its vertices).
	glm::vec3 centre(0.f), across(0.f), along(0.f);
	bool courtFrame = false;
	if (cam.worldValid && groundValid)
	{
		const glm::vec3 t(cam.world[9], cam.world[10], cam.world[11]);
		const glm::vec3 wx(cam.world[0], cam.world[3], cam.world[6]), wy(cam.world[1], cam.world[4], cam.world[7]),
				wz(cam.world[2], cam.world[5], cam.world[8]);
		const float s = glm::length(wy);
		if (s > 1e-4f && std::abs(glm::dot(t, upDir) - groundTop) < 1.f && glm::dot(wy / s, upDir) > 0.99f)
		{
			centre = t;
			across = wx / s;
			along = wz / s;
			courtFrame = true;
		}
	}
	if (!courtFrame && groundValid && netMeshTris > 0)
	{
		const size_t first = (size_t)opaqueTris * 3, count = (size_t)netMeshTris * 3;
		for (size_t i = first; i < first + count; i++)
			centre += vertexAt(indices[i]);
		centre /= (float)count;
		// on the ground (the court's top layer)
		centre -= upDir * (glm::dot(centre, upDir) - groundTop);
		glm::vec3 a = glm::normalize(glm::abs(upDir.x) < 0.9f ? glm::cross(upDir, glm::vec3(1, 0, 0)) : glm::cross(upDir, glm::vec3(0, 1, 0)));
		glm::vec3 b = glm::cross(upDir, a);
		float saa = 0.f, sab = 0.f, sbb = 0.f;
		for (size_t i = first; i < first + count; i++)
		{
			const glm::vec3 d = vertexAt(indices[i]) - centre;
			const float da = glm::dot(d, a), db = glm::dot(d, b);
			saa += da * da;
			sab += da * db;
			sbb += db * db;
		}
		const float angle = 0.5f * std::atan2(2.f * sab, saa - sbb);
		across = a * std::cos(angle) + b * std::sin(angle);
		along = glm::cross(upDir, across);
		courtFrame = true;
	}
	auto worldToView = [&](const std::array<float, 3>& p, float sx = 1.f, float sz = 1.f) {
		return centre + across * (p[0] * sx) + upDir * p[1] + along * (p[2] * sz);
	};
	// mirrored copies: bit 0 = also at -x, bit 1 = also at -z
	auto forMirrors = [](u32 mirror, auto f) {
		for (int m = 0; m < 4; m++)
			if ((m & ~mirror) == 0)
				f((m & 1) ? -1.f : 1.f, (m & 2) ? -1.f : 1.f);
	};
	// The stage's lights (only with the stage's frame, and when shadows are on and the game has a
	// directional light: else no shadows at all, as for the sun)
	const bool shadows = (fxBits & 1) && cam.ambient < 0.99f;
	bool lightShadesBodies = false;
	if (stage != nullptr && courtFrame && shadows)
		for (const RtLightDef& def : stage->lights)
		{
			const u32 flags = Surface | NetTraced | (def.baked ? Baked : 0) | (def.shadesGround ? Ground : 0)
					| (def.shadesBodies && (fxBits & 2) ? Bodies : 0);
			lightShadesBodies |= (flags & Bodies) != 0;
			forMirrors(def.mirror, [&](float sx, float sz) {
				addLight(0, worldToView(def.pos, sx, sz), glm::vec3(0.f), -1.f, glm::vec3(1.f), flags, def.radius, def.share,
						render.shadowRaysPerLight, 1.f);
			});
		}
	// The game's directional light (last: its rays keep the rotation pattern of index 0 on the
	// stages that have only it). Its shadows remove the game's lambert part (share < 0).
	if (shadows && (stage == nullptr || stage->sun != RtStageDef::Off))
	{
		u32 flags = Surface | Baked;
		if (stage == nullptr || stage->sun == RtStageDef::Game)
			flags |= Ground | NetFullRes | ((fxBits & 2) ? Bodies : 0);
		else if (!lightShadesBodies && (fxBits & 2))
			flags |= Bodies;
		if (flags & (Ground | Bodies))
			addLight(1, glm::normalize(glm::vec3(cam.light[0], cam.light[1], cam.light[2])), glm::vec3(0.f), -1.f, glm::vec3(1.f),
					flags, 0.012f, -1.f, 4, 1.f);
	}
	// Beams in the air: spot lights that only light the medium
	bool beamsOn = false;
	if (stage != nullptr && stage->media.density > 0.f)
	{
		const RtMediaDef& media = stage->media;
		lightData[2] = media.density;
		lightData[3] = (float)std::clamp(media.samples, 1, 16);
		lightData[4] = media.nearStart;
		lightData[5] = media.nearStart * 2.f + 1.f;
		lightData[6] = media.core;
		lightData[12] = media.color[0]; lightData[13] = media.color[1]; lightData[14] = media.color[2];
		// The beams the game painted (dropped from the frame): strips grouped by definition and
		// proximity, each group a cone along its long axis from the end where the lamp is, as wide
		// as the strips (the cone's tip set back so that it is as wide as they are at the lamp)
		{
			const auto& strips = aot_rt_painted_beams();
			std::vector<int> group(strips.size(), -1);
			std::vector<glm::vec3> centres;
			std::vector<u32> defs;
			for (const auto& s : strips)
			{
				glm::vec3 c(0.f);
				for (size_t i = 1; i + 2 < s.size(); i += 3)
					c += glm::vec3(s[i], s[i + 1], s[i + 2]);
				centres.push_back(c / (float)(s.size() / 3));
				defs.push_back((u32)s[0]);
			}
			int groups = 0;
			for (size_t i = 0; i < strips.size(); i++)
			{
				if (group[i] >= 0)
					continue;
				group[i] = groups;
				// (flood fill: strips of the same definition whose centres are within 60 units, ~6 m)
				for (bool grew = true; grew; )
				{
					grew = false;
					for (size_t j = 0; j < strips.size(); j++)
						if (group[j] < 0 && defs[j] == defs[i])
							for (size_t k = 0; k < strips.size(); k++)
								if (group[k] == groups && glm::length(centres[j] - centres[k]) < 60.f)
								{
									group[j] = groups;
									grew = true;
									break;
								}
				}
				groups++;
			}
			// up in view space: the world's y axis, or the estimated one
			glm::vec3 up = cam.worldValid ? glm::normalize(glm::vec3(cam.world[1], cam.world[4], cam.world[7])) : upDir;
			if (cam.worldValid && glm::dot(up, upDir) < 0.f && cam.upValid)
				up = -up;
			for (int g = 0; g < groups; g++)
			{
				std::vector<glm::vec3> pts;
				u32 defIndex = 0;
				for (size_t i = 0; i < strips.size(); i++)
					if (group[i] == g)
					{
						defIndex = defs[i];
						for (size_t k = 1; k + 2 < strips[i].size(); k += 3)
							pts.emplace_back(strips[i][k], strips[i][k + 1], strips[i][k + 2]);
					}
				if (defIndex >= media.beamPolys.size())
					continue;
				const RtMediaDef::BeamPolys& def = media.beamPolys[defIndex];
				if (def.onlyOffCourt && courtFrame)
					continue;
				glm::vec3 mean(0.f);
				for (const glm::vec3& p : pts)
					mean += p;
				mean /= (float)pts.size();
				// long axis: power iteration on the covariance; pointing away from the lamp
				glm::mat3 cov(0.f);
				for (const glm::vec3& p : pts)
					cov += glm::outerProduct(p - mean, p - mean);
				glm::vec3 axis = up;
				for (int it = 0; it < 16; it++)
					axis = glm::normalize(cov * axis + glm::vec3(1e-6f));
				if ((glm::dot(axis, up) < 0.f) != def.lampAtTop)
					axis = -axis;
				float t0 = 1e30f, t1 = -1e30f;
				for (const glm::vec3& p : pts)
				{
					t0 = std::min(t0, glm::dot(p - mean, axis));
					t1 = std::max(t1, glm::dot(p - mean, axis));
				}
				const float length = t1 - t0;
				if (length < def.minLength)
					continue;
				// radius at the lamp end (first 15%) and at the far end (last 15%)
				float r0 = 0.f, r1 = 0.f;
				for (const glm::vec3& p : pts)
				{
					const float t = glm::dot(p - mean, axis);
					const float r = glm::length(p - mean - axis * t);
					if (t - t0 < length * 0.15f)
						r0 = std::max(r0, r);
					if (t1 - t < length * 0.15f)
						r1 = std::max(r1, r);
				}
				const float spread = std::max((r1 - r0) / (length * 0.85f), 0.02f);
				const float half = std::clamp(glm::degrees(std::atan(spread)), 1.5f, 20.f);
				// the tip behind the lamp, where the cone is a point
				const float setBack = r0 / std::tan(glm::radians(half));
				const glm::vec3 apex = mean + axis * (t0 - setBack);
				const glm::vec3 color = glm::vec3(def.color[0], def.color[1], def.color[2]) * def.intensity;
				if (getenv("VNBA_RT_LOGBEAMS") != nullptr && FrameCount % 50 == 0)
					WARN_LOG(RENDERER, "RT painted beam: frame %u def %u apex %.0f %.0f %.0f axis %.2f %.2f %.2f length %.0f r0 %.1f r1 %.1f half %.1f",
							FrameCount, defIndex, apex.x, apex.y, apex.z, axis.x, axis.y, axis.z, length, r0, r1, half);
				addLight(2, apex, axis, std::cos(glm::radians(half)), color, Media, setBack, 0.f, 0, std::cos(glm::radians(half * 0.4f)));
				beamsOn = true;
			}
		}
		if (courtFrame)
		for (const RtBeamDef& beam : media.beams)
			forMirrors(beam.mirror, [&](float sx, float sz) {
				const glm::vec3 apex = worldToView(beam.from, sx, sz);
				// the aims mirror with the beam
				for (const auto& aim : beam.aims)
				{
					const glm::vec3 axis = glm::normalize(worldToView(aim, sx, sz) - apex);
					addLight(2, apex, axis, std::cos(glm::radians(beam.halfAngle)), glm::vec3(1.f), Media, 0.f, 0.f, 0,
							std::cos(glm::radians(beam.halfAngle * 0.4f)));
				}
				beamsOn = true;
			});
	}
	// Glowing lines (the stage's neon bars, rows of lamps): one light per segment
	if (stage != nullptr && courtFrame && (fxBits & 8))
		for (const RtLineLightDef& line : stage->lines)
		{
			const size_t n = line.points.size();
			const glm::vec3 color = glm::vec3(line.color[0], line.color[1], line.color[2]) * line.intensity;
			for (size_t i = 0; i + 1 < n || (line.closed && i < n && n > 2); i++)
			{
				const glm::vec3 a = worldToView(line.points[i]), b = worldToView(line.points[(i + 1) % n]);
				// (a in pos, b in axis with the width; reach in the radius slot)
				addLight(3, a, b, line.width, color, Surface, line.reach, line.minDistance, 0, 0.f);
			}
		}
	lightData[0] = (float)lightCount;
	// emitters: their light is added times the pixel's colour (needs the colour: bounce light on)
	if (fxBits & 8)
	{
		lightData[1] = (float)emitTris.size();
		for (size_t i = 0; i < emitColors.size(); i++)
			for (int k = 0; k < 4; k++)
				lightData[EmitColAt + i * 4 + k] = emitColors[i][k];
		for (size_t i = 0; i < emitTris.size(); i++)
		{
			const EmitTri& t = emitTris[i];
			float *q = &lightData[EmitTrisAt + i * 12];
			q[0] = t.a.x; q[1] = t.a.y; q[2] = t.a.z; q[3] = (float)t.color;
			q[4] = t.b.x; q[5] = t.b.y; q[6] = t.b.z; q[7] = glm::length(glm::cross(t.b - t.a, t.c - t.a)) * 0.5f;
			q[8] = t.c.x; q[9] = t.c.y; q[10] = t.c.z; q[11] = 0.f;
		}
	}

	vk::Device device = getDevice();
	auto res = std::make_unique<RTFrameResources>();
	try {
		const vk::BufferUsageFlags inputUsage = vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR
				| vk::BufferUsageFlagBits::eShaderDeviceAddress;
		res->vertices = std::make_unique<BufferData>(positions.size() * sizeof(float), inputUsage | vk::BufferUsageFlagBits::eStorageBuffer);
		res->vertices->upload((u32)(positions.size() * sizeof(float)), positions.data());
		res->indices = std::make_unique<BufferData>(indices.size() * sizeof(u32), inputUsage | vk::BufferUsageFlagBits::eStorageBuffer);
		res->indices->upload((u32)(indices.size() * sizeof(u32)), indices.data());
		res->netUVs = std::make_unique<BufferData>(netUVs.size() * sizeof(float), vk::BufferUsageFlagBits::eStorageBuffer);
		res->netUVs->upload((u32)(netUVs.size() * sizeof(float)), netUVs.data());
		res->lights = std::make_unique<BufferData>(lightData.size() * sizeof(float), vk::BufferUsageFlagBits::eStorageBuffer);
		res->lights->upload((u32)(lightData.size() * sizeof(float)), lightData.data());
		res->cornerNormals = std::make_unique<BufferData>(cornerNormals.size() * sizeof(float), vk::BufferUsageFlagBits::eStorageBuffer);
		res->cornerNormals->upload((u32)(cornerNormals.size() * sizeof(float)), cornerNormals.data());

		// Bottom level: the frame's triangles. Geometry 1 (the net) isn't opaque: ray queries see
		// its hits as candidates.
		vk::AccelerationStructureGeometryTrianglesDataKHR triangles(vk::Format::eR32G32B32Sfloat,
				bufferAddress(*res->vertices), sizeof(float) * 3, (u32)(ctx.verts.size() - 1),
				vk::IndexType::eUint32, bufferAddress(*res->indices));
		std::array<vk::AccelerationStructureGeometryKHR, 2> blasGeometries = {
			vk::AccelerationStructureGeometryKHR(vk::GeometryTypeKHR::eTriangles, triangles, vk::GeometryFlagBitsKHR::eOpaque),
			vk::AccelerationStructureGeometryKHR(vk::GeometryTypeKHR::eTriangles, triangles, vk::GeometryFlagBitsKHR::eNoDuplicateAnyHitInvocation),
		};
		const u32 geometryCount = netTris > 0 ? 2 : 1;
		vk::AccelerationStructureBuildGeometryInfoKHR blasInfo(vk::AccelerationStructureTypeKHR::eBottomLevel,
				vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastBuild, vk::BuildAccelerationStructureModeKHR::eBuild,
				nullptr, nullptr, geometryCount, blasGeometries.data());
		const std::array<u32, 2> maxTris = { opaqueTris, netTris };
		vk::AccelerationStructureBuildSizesInfoKHR blasSizes = device.getAccelerationStructureBuildSizesKHR(
				vk::AccelerationStructureBuildTypeKHR::eDevice, blasInfo, vk::ArrayProxy<const u32>(geometryCount, maxTris.data()));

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
			vk::AccelerationStructureBuildRangeInfoKHR(opaqueTris, 0, 0, 0),
			vk::AccelerationStructureBuildRangeInfoKHR(netTris, opaqueTris * 3 * sizeof(u32), 0, 0),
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
	// two sets: pass 1 and the temporal pass read the current layers, pass 2 the accumulated ones
	vk::DescriptorSet descSet = descSets[descIndex * 2];
	vk::DescriptorSet descSet2 = descSets[descIndex * 2 + 1];
	descIndex = (descIndex + 1) % DescSetCount;
	const u32 cur = histIndex, prev = histIndex ^ 1;
	vk::DescriptorImageInfo depthInfo(*sampler, depthView, vk::ImageLayout::eDepthStencilReadOnlyOptimal);
	vk::DescriptorImageInfo mulInfo(*sampler, mulImage->GetImageView(), vk::ImageLayout::eShaderReadOnlyOptimal);
	vk::DescriptorImageInfo addInfo(*sampler, addImage->GetImageView(), vk::ImageLayout::eShaderReadOnlyOptimal);
	vk::DescriptorImageInfo histMulInfo(*sampler, histMul[cur]->GetImageView(), vk::ImageLayout::eShaderReadOnlyOptimal);
	vk::DescriptorImageInfo histAddInfo(*sampler, histAdd[cur]->GetImageView(), vk::ImageLayout::eShaderReadOnlyOptimal);
	vk::DescriptorImageInfo prevMulInfo(*sampler, histMul[prev]->GetImageView(), vk::ImageLayout::eShaderReadOnlyOptimal);
	vk::DescriptorImageInfo prevAddInfo(*sampler, histAdd[prev]->GetImageView(), vk::ImageLayout::eShaderReadOnlyOptimal);
	vk::DescriptorImageInfo prevAuxInfo(*sampler, histAux[prev]->GetImageView(), vk::ImageLayout::eShaderReadOnlyOptimal);
	// without a readable color, a placeholder (not read: the bounce light is off)
	vk::DescriptorImageInfo colorInfo = readsColor ? vk::DescriptorImageInfo(*sampler, colorView, vk::ImageLayout::eShaderReadOnlyOptimal)
			: depthInfo;
	vk::DescriptorBufferInfo netUVInfo(*res->netUVs->buffer, 0, VK_WHOLE_SIZE);
	vk::DescriptorBufferInfo lightsInfo(*res->lights->buffer, 0, VK_WHOLE_SIZE);
	// without the net's texture, a placeholder (not read)
	vk::DescriptorImageInfo netTexInfo = netTexture != nullptr
			? vk::DescriptorImageInfo(*netSampler, netTexture->GetReadOnlyImageView(), vk::ImageLayout::eShaderReadOnlyOptimal)
			: depthInfo;
	vk::WriteDescriptorSetAccelerationStructureKHR asInfo(*res->tlas);
	vk::DescriptorBufferInfo positionsInfo(*res->vertices->buffer, 0, VK_WHOLE_SIZE);
	vk::DescriptorBufferInfo indicesInfo(*res->indices->buffer, 0, VK_WHOLE_SIZE);
	vk::DescriptorBufferInfo cornerNormalsInfo(*res->cornerNormals->buffer, 0, VK_WHOLE_SIZE);
	for (int k = 0; k < 2; k++)
	{
		const vk::DescriptorSet set = k == 0 ? descSet : descSet2;
		std::array<vk::WriteDescriptorSet, 14> writes = {
			vk::WriteDescriptorSet(set, 0, 0, vk::DescriptorType::eCombinedImageSampler, depthInfo),
			vk::WriteDescriptorSet(set, 1, 0, 1, vk::DescriptorType::eAccelerationStructureKHR, nullptr, nullptr, nullptr, &asInfo),
			vk::WriteDescriptorSet(set, 2, 0, vk::DescriptorType::eCombinedImageSampler, k == 0 ? mulInfo : histMulInfo),
			vk::WriteDescriptorSet(set, 3, 0, vk::DescriptorType::eCombinedImageSampler, k == 0 ? addInfo : histAddInfo),
			vk::WriteDescriptorSet(set, 4, 0, vk::DescriptorType::eCombinedImageSampler, colorInfo),
			vk::WriteDescriptorSet(set, 5, 0, vk::DescriptorType::eStorageBuffer, nullptr, netUVInfo),
			vk::WriteDescriptorSet(set, 6, 0, vk::DescriptorType::eCombinedImageSampler, netTexInfo),
			vk::WriteDescriptorSet(set, 7, 0, vk::DescriptorType::eStorageBuffer, nullptr, lightsInfo),
			vk::WriteDescriptorSet(set, 8, 0, vk::DescriptorType::eCombinedImageSampler, prevMulInfo),
			vk::WriteDescriptorSet(set, 9, 0, vk::DescriptorType::eCombinedImageSampler, prevAddInfo),
			vk::WriteDescriptorSet(set, 10, 0, vk::DescriptorType::eCombinedImageSampler, prevAuxInfo),
			vk::WriteDescriptorSet(set, 11, 0, vk::DescriptorType::eStorageBuffer, nullptr, positionsInfo),
			vk::WriteDescriptorSet(set, 12, 0, vk::DescriptorType::eStorageBuffer, nullptr, indicesInfo),
			vk::WriteDescriptorSet(set, 13, 0, vk::DescriptorType::eStorageBuffer, nullptr, cornerNormalsInfo),
		};
		device.updateDescriptorSets(writes, nullptr);
	}
	// freshly created history: into a readable layout (its content is not used: histValid is false)
	if (histFresh)
	{
		const vk::ImageSubresourceRange range(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1);
		std::vector<vk::ImageMemoryBarrier> barriers;
		for (int i = 0; i < 2; i++)
			for (FramebufferAttachment *img : { histMul[i].get(), histAdd[i].get(), histAux[i].get() })
				barriers.emplace_back(vk::AccessFlags(), vk::AccessFlagBits::eShaderRead, vk::ImageLayout::eUndefined,
						vk::ImageLayout::eShaderReadOnlyOptimal, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->GetImage(), range);
		cmdBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe, vk::PipelineStageFlagBits::eFragmentShader,
				vk::DependencyFlags(), nullptr, nullptr, barriers);
		histFresh = false;
	}

	// pixel -> PVR screen coordinates
	const glm::mat4 inv = glm::inverse(viewportMatrix);
	RTPushConstants pc;
	pc.pixToPvrX[0] = inv[0][0]; pc.pixToPvrX[1] = inv[1][0]; pc.pixToPvrX[2] = inv[3][0]; pc.pixToPvrX[3] = 0.f;
	pc.pixToPvrY[0] = inv[0][1]; pc.pixToPvrY[1] = inv[1][1]; pc.pixToPvrY[2] = inv[3][1]; pc.pixToPvrY[3] = 0.f;
	pc.proj[0] = cam.fx; pc.proj[1] = cam.fy; pc.proj[2] = cam.cx; pc.proj[3] = cam.cy;
	pc.light[0] = cam.light[0]; pc.light[1] = cam.light[1]; pc.light[2] = cam.light[2];
	// sun shadows on non-horizontal surfaces (players, objects)
	pc.light[3] = (effects & 2) ? 1.f : 0.f;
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
	pc.ground[0] = groundTop;
	pc.ground[1] = groundTop - groundLow + 0.1f;
	pc.ground[2] = groundValid ? 1.f : 0.f;
	if (groundValid)
	{
		pc.up[0] = upDir.x; pc.up[1] = upDir.y; pc.up[2] = upDir.z;
	}
	pc.ground[3] = 0.f;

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

	// Temporal accumulation into the history (low resolution)
	cmdBuffer.beginRenderPass(vk::RenderPassBeginInfo(*temporalRenderPass, *temporalFramebuffer[cur], vk::Rect2D({ 0, 0 }, { lowW, lowH })), vk::SubpassContents::eInline);
	cmdBuffer.setViewport(0, vk::Viewport(0.f, 0.f, (float)lowW, (float)lowH, 0.f, 1.f));
	cmdBuffer.setScissor(0, vk::Rect2D({ 0, 0 }, { lowW, lowH }));
	cmdBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *temporalPipeline);
	cmdBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0, descSet, nullptr);
	cmdBuffer.pushConstants(*pipelineLayout, vk::ShaderStageFlagBits::eFragment, 0, sizeof(pc), &pc);
	cmdBuffer.draw(4, 1, 0, 0);
	cmdBuffer.endRenderPass();
	histIndex ^= 1;
	histValid = true;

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
	cmdBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0, descSet2, nullptr);
	cmdBuffer.pushConstants(*pipelineLayout, vk::ShaderStageFlagBits::eFragment, 0, sizeof(pc), &pc);
	cmdBuffer.draw(4, 1, 0, 0);
	if (readsColor || beamsOn)
	{
		cmdBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *addPipeline);
		cmdBuffer.draw(4, 1, 0, 0);
	}
	cmdBuffer.endRenderPass();

	flightManager->addToFlight(res.release());
	aot_rt_drawn();
}
