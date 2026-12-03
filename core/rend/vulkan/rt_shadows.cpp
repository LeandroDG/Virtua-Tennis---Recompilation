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
// per triangle corner of the alpha-tested geometry: texture coordinates, texture slot (0: the net)
layout (set = 0, binding = 5, std430) readonly buffer NetUVs { vec4 netUV[]; };
layout (set = 0, binding = 6) uniform sampler2D casterTex[8];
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
// prevRow0..2: view space -> the previous frame's view space (camera motion); h7.xy = low-res size,
// h7.z = mode (0: overlay on the game's lighting, 1: relight, 2: relight + path traced indirect light),
// h7.w = first alpha-tested caster's triangle in the net's geometry (after the net and its tape),
// h3.w = alpha-tested casters' triangle count
layout (set = 0, binding = 7, std430) readonly buffer Lights { vec4 h0, h1, h2, h3, prevRow0, prevRow1, prevRow2, h7;
	vec4 emitCol[4]; Light lights[64]; vec4 emitTri[768]; vec4 mats[36]; };
// the opaque polygons' index ranges (triangle slots from triPrefix; pad0: material, see mats)
struct CasterRange { uint first; uint count; uint idxPrefix; uint triPrefix; uint flags; uint mat; uint pad1; uint pad2; };
layout (set = 0, binding = 15, std430) readonly buffer CasterRanges { CasterRange cranges[]; };
// the previous frame's accumulated layers (temporal pass)
layout (set = 0, binding = 8) uniform sampler2D prevHistMul;
layout (set = 0, binding = 9) uniform sampler2D prevHistAdd;
layout (set = 0, binding = 10) uniform sampler2D prevHistAux;
// our material maps under each pixel (rend/texmaps.h, rt_materials.cpp): matTex = (roughness,
// specular 0.5 = x1, sheen absorbed, coverage), nrmTex = (view-space normal * 0.5 + 0.5, coverage)
layout (set = 0, binding = 16) uniform sampler2D matTex;
layout (set = 0, binding = 17) uniform sampler2D nrmTex;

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

// the court found by the compute shaders (RTPrepShader): up direction, and its layers (top layer
// height along up, depth of the layers below it, 1 if found)
layout (set = 0, binding = 14, std430) readonly buffer Ground { vec4 gUp; vec4 gGround; };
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

// Texture alpha of a caster texture slot (constant indices: no non-uniform indexing needed)
float casterAlpha(int k, vec2 uv, float lod)
{
	switch (k)
	{
	case 1: return textureLod(casterTex[1], uv, lod).a;
	case 2: return textureLod(casterTex[2], uv, lod).a;
	case 3: return textureLod(casterTex[3], uv, lod).a;
	case 4: return textureLod(casterTex[4], uv, lod).a;
	case 5: return textureLod(casterTex[5], uv, lod).a;
	case 6: return textureLod(casterTex[6], uv, lod).a;
	case 7: return textureLod(casterTex[7], uv, lod).a;
	default: return textureLod(casterTex[0], uv, lod).a;
	}
}

// Texture coordinates at a candidate hit of the net's geometry
vec2 candidateUV(rayQueryEXT rq, int prim)
{
	vec2 bc = rayQueryGetIntersectionBarycentricsEXT(rq, false);
	return netUV[prim * 3].xy * (1.0 - bc.x - bc.y) + netUV[prim * 3 + 1].xy * bc.x + netUV[prim * 3 + 2].xy * bc.y;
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
			int prim = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
			if (prim >= int(h7.w))
				continue;	// an alpha-tested caster (pass 1 has its shadow)
			hit = true;
			if (netUV[prim * 3].x > 1e8)
				transmitted = 0.0;	// the tape
			else if (pc.misc.y > 0.0)
			{
				float lod = log2(max(footprint * pc.misc.y, 1.0));
				transmitted *= 1.0 - 0.9 * casterAlpha(0, candidateUV(rq, prim), lod);
			}
			else
				transmitted *= 0.6;
		}
	return transmitted;
}

#if BLUR_PASS == 0
// Light let through along a ray: 0 if an opaque caster blocks it; with net, times what the net
// lets through (its alpha-textured mesh, at the footprint's mip level). One query: the net's
// triangles are non-opaque candidates, an opaque hit ends it. The alpha-tested casters (wheels'
// tyres and such, from the scene config) block where their texture is solid.
float visibility(vec3 origin, vec3 dir, float tMin, float tMax, bool net, float footprint)
{
	rayQueryEXT rq;
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsTerminateOnFirstHitEXT | (net || h3.w > 0.0 ? 0u : gl_RayFlagsCullNoOpaqueEXT), 0xFF,
			origin, tMin, dir, tMax);
	float transmitted = 1.0;
	while (rayQueryProceedEXT(rq))
		if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT)
		{
			int prim = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
			if (prim >= int(h7.w))
			{
				if (casterAlpha(int(netUV[prim * 3].z), candidateUV(rq, prim), 0.0) >= 0.5)
					rayQueryConfirmIntersectionEXT(rq);
				continue;
			}
			if (!net)
				continue;
			if (netUV[prim * 3].x > 1e8)
				transmitted = 0.0;	// the tape
			else if (pc.misc.y > 0.0)
			{
				float lod = log2(max(footprint * pc.misc.y, 1.0));
				transmitted *= 1.0 - 0.9 * casterAlpha(0, candidateUV(rq, prim), lod);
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
				// (and none near the court: where the beams meet it they would add up to a bright veil
				// over it; shafts show in the air between the towers and the court)
				if (GROUND.z > 0.0)
					nearFade *= smoothstep(15.0, 70.0, dot(X, UP.xyz) - GROUND.x);
				sum += lights[k].c.rgb * (cone * phase * nearFade / (1.0 + d * d / 160000.0) * dt);
			}
		}
	}
	return sum * h0.z * h3.rgb;
}

// (traceHit's last hit: its primitive and geometry, for its material)
int lastHitPrim = -1, lastHitGeom = -1;

// Closest opaque hit along a ray: distance (or -1) and the hit triangle's normal facing the ray
float traceHit(vec3 origin, vec3 dir, float tMin, float tMax, out vec3 nh)
{
	nh = vec3(0.0);
	rayQueryEXT rq;
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsCullNoOpaqueEXT, 0xFF, origin, tMin, dir, tMax);
	while (rayQueryProceedEXT(rq))
		;
	if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT)
		return -1.0;
	int prim = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
	lastHitPrim = prim;
	lastHitGeom = rayQueryGetIntersectionGeometryIndexEXT(rq, true);
	vec3 v[3];
	for (int k = 0; k < 3; k++)
	{
		uint i = triIdx[prim * 3 + k];
		v[k] = vec3(vtxPos[i * 3u], vtxPos[i * 3u + 1u], vtxPos[i * 3u + 2u]);
	}
	nh = cross(v[1] - v[0], v[2] - v[0]);
	float len = length(nh);
	nh = len > 1e-8 ? nh / len : -dir;
	if (dot(nh, dir) > 0.0)
		nh = -nh;
	return rayQueryGetIntersectionTEXT(rq, true);
}

// The material of the opaque surface seen at P (a ray from the eye: the triangle there, its
// polygon's range, the range's material): 0 none or not opaque, k the stage's material k - 1 + 1
// (index in mats, 2 vec4 each; mats[0..1] is the ground's)
int materialOfPrim(uint prim);
int materialAt(vec3 P)
{
	float d = length(P);
	vec3 dir = P / d;
	rayQueryEXT rq;
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsCullNoOpaqueEXT, 0xFF, vec3(0.0), max(d - 3.0 - 0.003 * d, 0.0), dir, d + 3.0 + 0.003 * d);
	while (rayQueryProceedEXT(rq))
		;
	if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT
			|| rayQueryGetIntersectionGeometryIndexEXT(rq, true) != 0)
		return 0;
	return materialOfPrim(uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true)));
}

// The material of an opaque triangle (geometry 0): its polygon's range's
int materialOfPrim(uint prim)
{
	// the last range starting at or before it
	int lo = 0, hi = cranges.length() - 1;
	while (lo < hi)
	{
		int mid = (lo + hi + 1) / 2;
		if (cranges[mid].triPrefix <= prim)
			lo = mid;
		else
			hi = mid - 1;
	}
	return int(cranges[lo].mat);
}

// Relight's specular: a light's radiance factor towards V (times its irradiance at normal
// incidence, without n.l): pi D F G / (4 n.v), GGX with alpha a (roughness squared), Schlick
// Fresnel, Smith masking (rough surfaces at grazing angles: no glare)
float specGGX(vec3 n, vec3 V, vec3 L, float a, float f0)
{
	vec3 H = normalize(L + V);
	float nh = max(dot(n, H), 0.0);
	float nv = max(dot(n, V), 1e-3), nl = max(dot(n, L), 0.0);
	float a2 = a * a;
	float dd = nh * nh * (a2 - 1.0) + 1.0;
	float D = a2 / (3.14159265 * dd * dd);
	float F = f0 + (1.0 - f0) * pow(1.0 - max(dot(V, H), 0.0), 5.0);
	float G = 4.0 * nv * nl / ((nv + sqrt(a2 + (1.0 - a2) * nv * nv)) * (nl + sqrt(a2 + (1.0 - a2) * nl * nl)));
	return nl > 0.0 ? min(3.14159265 * D * F * G / (4.0 * nv), 3.0) : 0.0;
}

// relight: shadows on players and objects from what stands beyond 1.5 m (mats[33].w: 0 off, 1 on)
#define VNBA_FAR_BODY mats[33].w

// Relight's stage lights: inverse square, no more than at the stage's near limit (floodlight optics)
float lightAtt(int k, float d2)
{
	float r = max(lights[k].d.x, mats[32].w);
	return 1.0 / max(d2, r * r);
}

// Relight's light at a point with normal nX, unshadowed (bounces, reflections, the ground under
// a point): the sky's hemisphere, the sun, the stage's lights
vec3 ownLightAt(vec3 X, vec3 nX)
{
	vec3 E = mats[30].rgb * (0.5 + 0.5 * dot(nX, UP.xyz));
	E += mats[31].rgb * max(dot(nX, normalize(pc.light.xyz)), 0.0);
	for (int k = 0; k < int(h0.x); k++)
	{
		if ((uint(lights[k].c.w) & LIGHT_SURFACE) == 0u || lights[k].a.w != 0.0)
			continue;
		const vec3 Ik = lights[k].c.rgb;
		if (Ik.r + Ik.g + Ik.b <= 0.0)
			continue;
		vec3 toL = lights[k].a.xyz - X;
		float d2 = dot(toL, toL);
		vec3 Lk = toL * inversesqrt(d2);
		float ndl = dot(nX, Lk);
		float cone = lights[k].b.w > -1.0 ? smoothstep(lights[k].b.w, lights[k].d.w, dot(-Lk, lights[k].b.xyz)) : 1.0;
		if (ndl > 0.0 && cone > 0.0)
			E += Ik * (cone * ndl * lightAtt(k, d2));
	}
	return E;
}

// Relight's haze along the view ray to distance tEnd (the eye at the origin): the stage's lights
// scattered towards the eye (their cones and distance, unshadowed, Henyey-Greenstein lobe mats[34].z),
// out: the transmittance to tEnd. 6 jittered samples, the temporal pass averages.
vec3 hazeAlong(vec3 dir, float tEnd, float jitter, out float Tr)
{
	const float sigma = mats[34].x;
	Tr = 1.0;
	if (sigma <= 0.0)
		return vec3(0.0);
	tEnd = min(tEnd, mats[34].w);
	Tr = exp(-sigma * tEnd);
	const int N = 6;
	const float dt = tEnd / float(N);
	const float g = mats[34].z;
	vec3 sum = vec3(0.0);
	for (int i = 0; i < N; i++)
	{
		float t = (float(i) + jitter) * dt;
		vec3 X = dir * t;
		vec3 Ex = vec3(0.0);
		for (int k = 0; k < int(h0.x); k++)
		{
			if ((uint(lights[k].c.w) & LIGHT_SURFACE) == 0u || lights[k].a.w != 0.0)
				continue;
			const vec3 Ik = lights[k].c.rgb;
			if (Ik.r + Ik.g + Ik.b <= 0.0)
				continue;
			vec3 toL = lights[k].a.xyz - X;
			float d2 = dot(toL, toL);
			vec3 Lk = toL * inversesqrt(d2);
			float cone = lights[k].b.w > -1.0 ? smoothstep(lights[k].b.w, lights[k].d.w, dot(-Lk, lights[k].b.xyz)) : 1.0;
			if (cone <= 0.0)
				continue;
			float ct = dot(dir, Lk);
			float phase = 0.0796 * (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * ct, 1.5);
			// (none right next to the source either: the light's own housing, not a milky wash over
			// the floor below a near tower)
			Ex += Ik * (cone * phase * lightAtt(k, d2) * smoothstep(1600.0, 25600.0, d2));
		}
		// (none in the first metres: a veil right at the lens, a glare blob next to a near tower)
		sum += Ex * (exp(-sigma * t) * smoothstep(30.0, 150.0, t));
	}
	return sum * (sigma * mats[34].y * dt);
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
	initGround();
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
	if (UP.w > 0.0)
	{
		// Next to an object standing on the ground (a shoe), the neighbour chosen above can be on the
		// object: the ground pixels around it would get its normal and no shadow, a light gap that
		// detaches the shadow from the feet. The ground is horizontal with any pair of neighbours
		// that are on it: the most horizontal of the four pairs decides.
		vec3 xs[2] = vec3[2](wr != 0.0 ? viewAt(c + vec2(1, 0), wr) - P : dx, wl != 0.0 ? P - viewAt(c - vec2(1, 0), wl) : dx);
		vec3 ys[2] = vec3[2](wd != 0.0 ? viewAt(c + vec2(0, 1), wd) - P : dy, wu != 0.0 ? P - viewAt(c - vec2(0, 1), wu) : dy);
		vec3 bestN = n;
		float bestUp = dot(n, UP.xyz);
		for (int i = 0; i < 2; i++)
			for (int j = 0; j < 2; j++)
			{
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
	// Under a caster: the game draws feet and object bases floating 2-4 cm above the court, and the
	// ground the camera sees just below a shoe's silhouette lies under it, lit from the side by
	// rays passing under the sole: a light band between the foot and its shadow. Ground points with
	// a caster right above them (a short ray straight up, jittered in a small cone: soft edge) are
	// in its shadow for every light; fades out as the caster rises (5 to 12 cm).
	float under = 0.0;
	if (onGround && horizontal > 0.0 && h2.x >= 0.0)
	{
		vec3 t1u = normalize(abs(UP.x) < 0.9 ? cross(UP.xyz, vec3(1, 0, 0)) : cross(UP.xyz, vec3(0, 1, 0)));
		vec3 t2u = cross(UP.xyz, t1u);
		vec3 du = normalize(UP.xyz + (t1u * cos(rot) + t2u * sin(rot)) * 0.25 * sqrt(jitter));
		rayQueryEXT rqu;
		rayQueryInitializeEXT(rqu, tlas, gl_RayFlagsCullNoOpaqueEXT, 0xFF, P + UP.xyz * 0.02, 0.0, du, 1.2);
		while (rayQueryProceedEXT(rqu))
			;
		if (rayQueryGetIntersectionTypeEXT(rqu, true) != gl_RayQueryCommittedIntersectionNoneEXT)
		{
			float t = rayQueryGetIntersectionTEXT(rqu, true);
			// (not what barely rises from the ground: raised court lines)
			if (t * dot(du, UP.xyz) > GROUND_BAND)
				under = 1.0 - smoothstep(0.5, 1.2, t);
		}
	}
	// (relight: its own light loop below)
	for (int k = 0; k < (h7.z >= 1.0 ? 0 : int(h0.x)); k++)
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
		blocked = max(blocked, under * horizontal);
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
	// Relight (h7.z >= 1): the pixel's colour is albedo x E_game, the game's irradiance
	// min(1, ambient + max(0, n.l)) with its light (the light colour cancels). The result is
	// albedo x E with our lighting: the multiply layer gets E / E_game, the gain above 1 goes to the
	// add layer (the multiply is clamped to 1 on the colour target). See docs/RT Lighting
	// Architecture.md. Same normal in E and E_game: unshadowed, with only the game's light, the
	// ratio is 1 whatever the mismatch with the game's own vertex normals.
	const int mode = int(h7.z);
	const vec3 nr = smoothOK ? normalize(mix(ns, n, horizontal)) : n;
	const vec3 Ls = normalize(pc.light.xyz);
	const float amb = pc.misc.z;
	const float eGame = clamp(min(1.0, amb + max(0.0, dot(nr, Ls))), max(amb, 0.25), 1.0);
	float sunVis = 1.0;
	// Relight's own lighting (h7.z >= 1): E, the irradiance (linear) from our lights: the sky
	// (mats[30], with what covers it), the sun (mats[31], day stages), the stage's lights with their
	// colours, distances, cones and shadows, the glowing lines and things, the light bounced off the
	// surroundings; S, the radiance not multiplied by the albedo (highlights, reflections). The pixel
	// becomes albedo x E + S, albedo = its colour / E_game (linear). See docs/RT Lighting Architecture.md.
	vec3 E = vec3(0.0), S = vec3(0.0);
	float rough = 0.6, f0 = 0.035, reflectW = 0.0, reflRough = 0.6, gloss = 0.0;
	// our mat map under the pixel and the normal our lights use (see below)
	vec4 texMat = vec4(0.0);
	vec3 nl = nr;
	bool emissive = false, defaultMat = true;
	const vec3 V = normalize(-P);
	const float rw = max(horizontal, min(upright / max(h1.w, 1e-3), 1.0));
	if (mode >= 1)
	{
		mul = vec3(1.0);
		netStrength = 0.0;
		// the surface's material (the ground's for the court, else the players' and objects' defaults)
		int mid = materialAt(P);
		vec4 mat0 = mid > 0 ? mats[mid * 2] : horizontal > 0.5 ? mats[0] : vec4(0.6, 0.035, 0.0, 0.0);
		rough = clamp(mat0.x, 0.05, 1.0);
		f0 = mat0.y;
		reflectW = mat0.z;
		emissive = mat0.w > 0.5;
		defaultMat = mid <= 0;
		reflRough = clamp(mid > 0 ? mats[mid * 2 + 1].x : horizontal > 0.5 ? mats[1].x : rough, 0.03, 1.0);
		// our maps over the textures (rend/texmaps.h, rt_materials.cpp; mats[35].x: available): the mat
		// map's roughness and specular scale, the nrm map's normal for our lights only (E_game keeps
		// the game's normal: the relief shows as our light on it, unshadowed it isn't a gain or a loss)
		if (mats[35].x > 0.5)
		{
			texMat = texelFetch(matTex, ivec2(c), 0);
			if (texMat.a > 0.0)
			{
				rough = mix(rough, clamp(texMat.r, 0.05, 1.0), texMat.a);
				f0 *= mix(1.0, texMat.g * 2.0, texMat.a);
			}
			vec4 texNrm = texelFetch(nrmTex, ivec2(c), 0);
			if (texNrm.a > 0.0)
				nl = normalize(mix(nr, normalize(texNrm.xyz * 2.0 - 1.0), texNrm.a));
		}
		// (highlights only on glossy surfaces: on rough ones the game's albedo already holds their
		// look, a specular lobe there is a grey veil)
		gloss = 1.0 - smoothstep(0.35, 0.7, rough);
		const float a = rough * rough;
		vec3 origin = smoothOK && horizontal == 0.0 ? smoothOrigin + ns * (0.05 + 0.0005 * w) : shadowOrigin;
		// the sun
		const vec3 sunC = mats[31].rgb;
		float ndlS = dot(nl, Ls);
		if (ndlS > 0.0 && sunC.r + sunC.g + sunC.b > 0.0)
		{
			// (relight: shadows from anything, at any distance, on every surface)
			float blockedS = blockedFraction(origin, Ls, mix(abs(h2.x), 0.012, horizontal), tMin, mix(15.0, pc.misc.w, horizontal), 4, rot, true, footprint);
			if (horizontal < 1.0 && VNBA_FAR_BODY > 0.0)
				blockedS = max(blockedS, blockedFraction(origin, Ls, 0.012, 15.0, pc.misc.w, 1, rot + 0.7, true, footprint) * VNBA_FAR_BODY);
			sunVis = 1.0 - max(blockedS, under * horizontal);
			E += sunC * ndlS * sunVis;
			S += sunC * (sunVis * gloss) * specGGX(nl, V, Ls, a, f0);
		}
		// the stage's lights (floodlights): inverse square, their cone, soft shadows
		for (int k = 0; k < int(h0.x); k++)
		{
			const uint flags = uint(lights[k].c.w);
			if ((flags & LIGHT_SURFACE) == 0u || lights[k].a.w != 0.0)
				continue;
			const vec3 Ik = lights[k].c.rgb;
			if (Ik.r + Ik.g + Ik.b <= 0.0)
				continue;
			vec3 toLight = lights[k].a.xyz - shadowOrigin;
			float dist = length(toLight);
			vec3 Lk = toLight / dist;
			float ndl = dot(nl, Lk);
			if (ndl <= 0.0)
				continue;
			float cone = lights[k].b.w > -1.0 ? smoothstep(lights[k].b.w, lights[k].d.w, dot(-Lk, lights[k].b.xyz)) : 1.0;
			if (cone <= 0.0)
				continue;
			const float r = lights[k].d.x;
			// (on players and objects: their own close occluders as in the overlay, an arm or a racket
			// on the body, and then what stands further away, one ray)
			float blocked = blockedFraction(origin, Lk, mix(abs(h2.x), r / dist, horizontal), tMin,
					min(mix(15.0, pc.misc.w, horizontal), dist), int(lights[k].d.z), rot + float(k) * 1.618, true, footprint);
			if (horizontal < 1.0 && dist > 15.0 && VNBA_FAR_BODY > 0.0)
				blocked = max(blocked, blockedFraction(origin, Lk, r / dist, 15.0, dist, 1, rot + float(k) * 0.7, true, footprint) * VNBA_FAR_BODY);
			blocked = max(blocked, under * horizontal);
			vec3 Ek = Ik * (cone * (1.0 - blocked) * lightAtt(k, dist * dist));
			E += Ek * ndl;
			// (the source's size widens its highlight)
			S += Ek * gloss * specGGX(nl, V, Lk, max(a, min(r / dist, 0.5)), f0);
		}
	}
	else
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
		vec3 indirect = vec3(0.0);
		float skySeen = 0.0;
		uint pseed = hashU(uint(lc.x) * 4099u + uint(lc.y) * 6481u + uint(h2.y) * 3967u + 1013u);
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
			if (mode >= 1)
			{
				// relight: a ray that leaves (or hits the court's own layers) sees the sky; one that hits
				// something nearby brings its light instead (relight: its colour on the screen, the
				// game's light; path traced: its albedo times our light there, one light sampled with a
				// shadow ray), faded out with distance
				vec3 nh;
				// (path traced: what the ray finds up to 40 m, the court lighting a player from below)
				float th = traceHit(aoOrigin, dir, 0.2, mode == 2 ? 400.0 : bounceRadius, nh);
				vec3 X = aoOrigin + dir * th;
				if (th < 0.0 || (horizontal > 0.0 && dot(X - P, n) <= minHitHeight))
				{
					skySeen += 1.0;
					continue;
				}
				float wHit = mode == 2 ? 1.0 : 1.0 - smoothstep(0.35, 1.0, th / bounceRadius);
				skySeen += 1.0 - wHit;
				vec3 hitColor;
				bool onScreen = colorAt(X, hitColor);
				vec3 Lh;
				if (mode == 1)
				{
					// relight without path tracing: a nearby hit only takes the sky away (the light
					// bounced off the ground comes in analytically below, one colour, mats[32])
					indirect += wHit * mats[30].rgb * 0.15;
					continue;
				}
				else
				{
					// a glowing surface (an emissive material: neon, signs): its own light, its colour on
					// the screen as radiance (the scale of the glowing lines, mats[31].w)
					if (onScreen && lastHitGeom == 0 && lastHitPrim >= 0)
					{
						int hm = materialOfPrim(uint(lastHitPrim));
						if (hm > 0 && mats[hm * 2].w > 0.5)
						{
							indirect += wHit * min(pow(hitColor, vec3(2.2)) * mats[31].w, vec3(4.0));
							continue;
						}
					}
					float ndlH = dot(nh, Ls);
					float eGameH = clamp(min(1.0, amb + max(0.0, ndlH)), max(amb, 0.25), 1.0);
					vec3 albedoH = onScreen ? min(pow(hitColor / eGameH, vec3(2.2)), vec3(0.8)) : vec3(0.12);
					vec3 Eh = mats[30].rgb * 0.6;
					const vec3 sunC = mats[31].rgb;
					if (sunC.r + sunC.g + sunC.b > 0.0 && ndlH > 0.0)
						Eh += sunC * ndlH * visibility(X + nh * 0.3, Ls, 0.2, pc.misc.w, false, 1.0);
					else
					{
						// one of the stage's lights, picked at random (its light times their count)
						int count = 0;
						for (int k = 0; k < int(h0.x); k++)
							if ((uint(lights[k].c.w) & LIGHT_SURFACE) != 0u && lights[k].a.w == 0.0 && lights[k].c.r + lights[k].c.g + lights[k].c.b > 0.0)
								count++;
						int pickK = int(rand01(pseed) * float(count));
						for (int k = 0, j = 0; k < int(h0.x) && count > 0; k++)
						{
							if ((uint(lights[k].c.w) & LIGHT_SURFACE) == 0u || lights[k].a.w != 0.0 || lights[k].c.r + lights[k].c.g + lights[k].c.b <= 0.0)
								continue;
							if (j++ != pickK)
								continue;
							vec3 toL = lights[k].a.xyz - X;
							float dl = length(toL);
							vec3 Lk = toL / dl;
							float ndlK = dot(nh, Lk);
							float cone = lights[k].b.w > -1.0 ? smoothstep(lights[k].b.w, lights[k].d.w, dot(-Lk, lights[k].b.xyz)) : 1.0;
							if (ndlK > 0.0 && cone > 0.0)
								Eh += lights[k].c.rgb * (float(count) * cone * ndlK / max(dl * dl, 50.0))
										* visibility(X + nh * 0.3, Lk, 0.2, max(dl - 5.0, 0.3), false, 1.0);
						}
					}
					// (further bounces folded in)
					Lh = albedoH * Eh / (1.0 - 0.6 * albedoH);
				}
				indirect += wHit * min(Lh, vec3(4.0));
				continue;
			}
			float t = traceClosest(aoOrigin, dir, bounceRadius);
			if (t < 0.0)
				continue;
			// (the ground: over a longer range, what covers it from above, e.g. the umpire chair's
			// platform 30 cm up, takes its sky away)
			if (horizontal == 0.0 || dot(aoOrigin + dir * t - P, n) > minHitHeight)
				occlusion += max(1.0 - t / mix(aoRadius, 14.0, horizontal), 0.0);
			vec3 hitColor;
			if (pc.fx.w > 0.0 && colorAt(aoOrigin + dir * t, hitColor))
			{
				bounce += hitColor;
				if (mode == 1)
					indirect += (1.0 - smoothstep(0.35, 1.0, t / bounceRadius)) * (hitColor - vec3(amb));
			}
		}
		// (weaker on players and objects: their flat triangles would show)
		if (mode >= 1)
		{
			E += mats[30].rgb * (skySeen / float(RAYS)) + indirect / float(RAYS);
			// relight (level 5): the light the ground bounces up, analytic: its albedo (mats[32]) times
			// our light on it below this point, over the lower hemisphere's share of this normal (none
			// on the ground itself). Level 6 traces it (above).
			if (mode == 1 && GROUND.z > 0.0)
			{
				vec3 Pg = P - UP.xyz * (dot(P, UP.xyz) - GROUND.x);
				float below = 0.5 - 0.5 * dot(nr, UP.xyz);
				if (below > 0.01)
					E += mats[32].rgb * ownLightAt(Pg, UP.xyz) * (below * (1.0 - horizontal) * min(skySeen / float(RAYS) + 0.25, 1.0));
			}
		}
		else
		{
			// Occlusion takes away the sky's part of the game's light (its ambient level), all of it
			// on the ground where something covers it, much less on players and objects
			float ambFrac = pc.misc.z / clamp(pc.misc.z + max(0.0, dot(n, normalize(pc.light.xyz))), pc.misc.z, 1.0);
			mul *= 1.0 - min(2.0 * pc.fx.z, 1.0) * mix(0.2, ambFrac, horizontal) * occlusion / float(RAYS);
		}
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
		if (pc.fx.w > 0.0 && mode == 0)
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
		if (mode >= 1)
			E += lineLight * mats[31].w;
		else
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
		if (mode >= 1)
			E += glow * mats[31].w;
		else
			add += texelFetch(colorTex, ivec2(c), 0).rgb * glow;
	}

	// Relight: reflections (glossy materials: one ray around the mirror direction, its roughness
	// sampled per frame, the temporal pass averages), then albedo x E + S over the game's colour
	if (mode >= 1)
	{
		vec3 colour = texelFetch(colorTex, ivec2(c), 0).rgb;
		if (reflectW > 0.0 && !emissive)
		{
			uint rseed = hashU(uint(lc.x) * 2971u + uint(lc.y) * 7193u + uint(h2.y) * 1597u + 3301u);
			vec3 b1 = normalize(abs(nr.x) < 0.9 ? cross(nr, vec3(1, 0, 0)) : cross(nr, vec3(0, 1, 0)));
			vec3 b2 = cross(nr, b1);
			float a = reflRough * reflRough;
			float u1 = rand01(rseed), u2 = rand01(rseed);
			float cosT = sqrt((1.0 - u2) / (1.0 + (a * a - 1.0) * u2));
			float sinT = sqrt(max(1.0 - cosT * cosT, 0.0));
			float phi = 6.2831853 * u1;
			vec3 H = normalize(b1 * (cos(phi) * sinT) + b2 * (sin(phi) * sinT) + nr * cosT);
			vec3 Rd = reflect(-V, H);
			if (dot(Rd, nr) > 0.0)
			{
				vec3 ro = P + nr * mix(0.3 + 0.002 * w, 0.05 + 0.0005 * w, horizontal);
				vec3 nh;
				float tr = traceHit(ro, Rd, 0.3, 800.0, nh);
				// a miss, a far hit, a hit off screen: the sky; a hit on screen: its colour relit by our
				// light there (unshadowed)
				vec3 Lr = mats[30].rgb;
				if (tr > 0.0)
				{
					vec3 hc;
					vec3 X = ro + Rd * tr;
					if (colorAt(X, hc))
					{
						float eGameH = clamp(min(1.0, amb + max(0.0, dot(nh, Ls))), max(amb, 0.25), 1.0);
						vec3 Lhit = pow(hc, vec3(2.2)) * clamp(ownLightAt(X, nh) / pow(eGameH, 2.2), vec3(0.0), vec3(2.0));
						Lr = mix(Lhit, Lr, smoothstep(400.0, 800.0, tr));
					}
				}
				float F = f0 + (1.0 - f0) * pow(1.0 - max(dot(V, H), 0.0), 5.0);
				S += reflectW * F * min(Lr, vec3(2.0));
			}
		}
		// E_game (linear) and the ratio; emissive surfaces, unknown receivers (flat billboards) and
		// the far backdrop keep the game's colour
		float fade = emissive ? 0.0 : rw * (1.0 - smoothstep(mats[33].x, mats[33].y, w));
		vec3 Rl = mix(vec3(1.0), clamp(E * (1.0 - f0 - 0.05 * gloss) / pow(eGame, 2.2), vec3(0.0), vec3(1.8)), fade);
		S *= fade;
		// (players and objects without a material of their own: dark ones absorb, no sheen; hair is
		// a dark, rough fibre mass, not a grey glossy shell)
		if (texMat.a > 0.0)
		{
			// our mat map: its sheen absorbed (b), the painted light pulled towards the darks
			float lumA = dot(pow(colour, vec3(2.2)), vec3(0.2126, 0.7152, 0.0722)) / pow(eGame, 2.2);
			float absorbed = min(lumA, 0.04 + 0.22 * max(lumA - 0.04, 0.0)) / max(lumA, 1e-4);
			Rl *= mix(1.0, absorbed, texMat.b * texMat.a * fade);
		}
		else if (defaultMat && horizontal < 0.5)
		{
			float lumA = dot(pow(colour, vec3(2.2)), vec3(0.2126, 0.7152, 0.0722)) / pow(eGame, 2.2);
			S *= smoothstep(0.03, 0.25, lumA);
			// (and the sheen painted into dark, unsaturated textures, hair above all, absorbed: their
			// mid tones pulled down towards the darks; whites and coloured cloth untouched)
			float cmx = max(colour.r, max(colour.g, colour.b)), cmn = min(colour.r, min(colour.g, colour.b));
			float sat = (cmx - cmn) / max(cmx, 1e-3);
			// (only where the texture is busy: hair's strands vary ~4% from pixel to pixel, cloth in its
			// painted shade is a smooth gradient, <1%)
			float lc0 = dot(colour, vec3(0.333));
			float detail = 0.0;
			for (int q = 0; q < 8; q++)
			{
				ivec2 o = ivec2(q < 4 ? (q & 1) * 2 - 1 : 0, q < 4 ? 0 : (q & 1) * 2 - 1) * (1 + (q & 2) / 2);
				detail += abs(dot(texelFetch(colorTex, ivec2(c) + o, 0).rgb, vec3(0.333)) - lc0);
			}
			detail /= 8.0 * max(lc0, 0.05);
			float wDark = (1.0 - smoothstep(0.22, 0.32, lumA)) * (1.0 - smoothstep(0.25, 0.45, sat))
					* smoothstep(0.015, 0.035, detail) * fade;
			float absorbed = min(lumA, 0.04 + 0.22 * max(lumA - 0.04, 0.0)) / max(lumA, 1e-4);
			Rl *= mix(1.0, absorbed, wDark);
		}
		vec3 m = pow(Rl, vec3(1.0 / 2.2));
		// gain limited on already bright pixels (signs, lit walls: they would wash out)
		float cmax = max(colour.r, max(colour.g, colour.b));
		float gainCap = mix(clamp(0.95 / max(cmax, 1e-3), 1.0, 3.0), 1.0, smoothstep(0.6, 0.85, cmax));
		m = min(m, vec3(gainCap));
		vec3 x = pow(colour, vec3(2.2)) * pow(m, vec3(2.2)) + S;
		// the haze between the eye and the surface
		{
			float Tr;
			uint fseed = hashU(uint(lc.x) * 5303u + uint(lc.y) * 9473u + uint(h2.y) * 2111u + 701u);
			vec3 haze = hazeAlong(normalize(P), length(P), rand01(fseed), Tr);
			x = x * Tr + haze;
		}
		// (a shoulder: highlights roll off instead of clipping)
		x = mix(x, 0.7 + 0.3 * (1.0 - exp(-(x - 0.7) / 0.3)), step(0.7, x));
		vec3 T = pow(x, vec3(1.0 / 2.2));
		// (colour x mul + add = T: where T is darker than colour x m, the haze, the shoulder, both scaled)
		vec3 base = colour * m;
		vec3 kd = clamp(T / max(base, vec3(1e-4)), vec3(0.0), vec3(1.0));
		mul *= min(m, vec3(1.0)) * kd;
		add += colour * max(m - 1.0, 0.0) * kd + max(T - base, vec3(0.0));
		// (VNBA_RT_RELIGHTDBG: 1 = E / E_game as grey (0.5 = 1), 2 = S, 3 = material id, 4 = sun, 5 = our
		// mat map, 6 = the normal our lights use)
		if (mats[33].z > 0.5)
		{
			mul = vec3(0.0);
			add = mats[33].z > 5.5 ? nl * 0.5 + 0.5 : mats[33].z > 4.5 ? texMat.rgb * texMat.a : mats[33].z > 3.5 ? vec3(sunVis, min(mats[31].g, 1.0), max(dot(nr, Ls), 0.0)) : mats[33].z < 1.5 ? vec3(Rl * 0.5) : mats[33].z < 2.5 ? S : vec3(fract(float(materialAt(P)) * 0.37), fract(float(materialAt(P)) * 0.61), emissive ? 1.0 : 0.0);
		}
	}

	// Where the net's shadow falls on the court: from the court point behind this pixel along the
	// view ray, whatever this pixel shows (next to the net's base it mostly shows the net itself)
	if (GROUND.z > 0.0 && pc.misc.z < 0.99 && dot(P, UP.xyz) < 0.0 && netFullRes && mode == 0)
	{
		vec3 G = P * (GROUND.x / dot(P, UP.xyz));
		bool groundNetHit;
		netTransmission(G + UP.xyz * (0.03 + 0.0003 * G.z), normalize(pc.light.xyz), pc.misc.w, 1.0, groundNetHit);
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
	initGround();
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
		// (same depth and the same class: ground or not, AddColor's alpha; in close-ups the depth
		// margin spans a shoe and the ground next to it)
		if (aux.y == 0.0 || abs(aux.y - Pp.z) > 0.02 * Pp.z + 0.5 || abs(texelFetch(prevHistAdd, s, 0).a - a.a) > 0.5)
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
			if (ws == 0.0 || abs(ws - w) > 0.02 * w + 0.5 || abs(texelFetch(addTex, s, 0).a - a.a) > 0.5)
				continue;
			vec3 vm = texelFetch(mulTex, s, 0).rgb, va = texelFetch(addTex, s, 0).rgb;
			m1 += vm; m2 += vm * vm;
			a1 += va; a2 += va * va;
			n += 1.0;
		}
	m1 /= n; m2 /= n; a1 /= n; a2 /= n;
	vec3 sm = sqrt(max(m2 - m1 * m1, 0.0)), sa = sqrt(max(a2 - a1 * a1, 0.0));
	const float gamma = 1.5;
	// (margins relative to the mean: the add layer is HDR)
	hm.rgb = clamp(hm.rgb, m1 - gamma * sm - max(vec3(0.01), 0.05 * m1), m1 + gamma * sm + max(vec3(0.01), 0.05 * m1));
	ha.rgb = clamp(ha.rgb, a1 - gamma * sa - max(vec3(0.002), 0.1 * a1), a1 + gamma * sa + max(vec3(0.002), 0.1 * a1));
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
	initGround();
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
				if ((i == 0 ? wr : wl) != 0.0 && (j == 0 ? wd : wu) != 0.0)
				{
					vec3 m = normalize(cross(xs[i], ys[j]));
					bestUp = max(bestUp, abs(dot(m, UP.xyz)));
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
	float hOff;		// heights measured from here (the world's origin along up), see kernel 6
	float binCentre;	// 0.5: bins centred on the world's heights, 0: from the camera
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
	vec4 worldUp;		// the world frame's vertical in view space, w = 1 if known
	vec4 worldOrigin;	// the world's origin in view space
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
	// models drawn into the scene: they mustn't cast shadows. (The ball, also untextured, is ~1 unit.)
	bool prop = false;
	if ((R.flags & 1u) != 0u && bounds[r * 6u] != int(0x80000000u))
	{
		float size = -1e30;
		for (uint k = 0u; k < 3u; k++)
			size = max(size, orderedFloat(bounds[r * 6u + k]) - orderedFloat(~bounds[r * 6u + 3u + k]));
		prop = size > 2.0 && size < 50.0;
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
		hOff = 0.0;
		binCentre = 0.0;
		// With the world frame (the static world's model space), heights are measured from its
		// origin along its exact vertical: the layer bins stay put in the world. Measured from the
		// camera, their edges slid along the ground as it moved, and the court's height jumped by up
		// to a bin (10 cm) from frame to frame: shadows and their edges shook (VT1 close-ups).
		if (pc.worldUp.w > 0.0 && abs(dot(pc.worldUp.xyz, gUp.xyz)) > 0.9986)	// within ~3 deg
		{
			const vec3 seedPoint = gUp.xyz * groundPlaneH;
			gUp = vec4(pc.worldUp.xyz * sign(dot(pc.worldUp.xyz, gUp.xyz)), 0.0);
			groundPlaneH = dot(seedPoint, gUp.xyz);
			hOff = dot(pc.worldOrigin.xyz, gUp.xyz);
			binCentre = 0.5;
		}
		planeBin = int(floor((groundPlaneH - hOff) / 0.1 + binCentre));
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
		int bin = int(floor((h - hOff) / 0.1 + binCentre)) - planeBin + HIST_CENTER;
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
		// (bin b covers heights [b - binCentre, b + 1 - binCentre) x 0.1 above hOff)
		float groundTop = (float(top + shift) + 0.5 - binCentre) * 0.1 + hOff;
		groundLow = (float(low + shift) - binCentre) * 0.1 + hOff;
		gGround = vec4(groundTop, groundTop - groundLow + 0.1, 1.0, (float(above + shift + 1) - binCentre) * 0.1 + hOff);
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
	float worldUp[4];
	float worldOrigin[4];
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
	termMaterialPass();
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
	prepDescSets.clear();
	prepDescPool.reset();
	prepPipelines.clear();
	prepPipelineLayout.reset();
	prepDescSetLayout.reset();
	prepFailed = false;
	timingPool.reset();
	timingFrame = 0;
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

		std::array<vk::DescriptorSetLayoutBinding, 18> bindings = {
			vk::DescriptorSetLayoutBinding(0, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(1, vk::DescriptorType::eAccelerationStructureKHR, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(2, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(3, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(4, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(5, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(6, vk::DescriptorType::eCombinedImageSampler, CasterTexSlots, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(7, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(8, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(9, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(10, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(11, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(12, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(13, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(14, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(15, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(16, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
			vk::DescriptorSetLayoutBinding(17, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment),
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
			vk::DescriptorPoolSize(vk::DescriptorType::eCombinedImageSampler, DescSetCount * 2 * (9 + CasterTexSlots)),
			vk::DescriptorPoolSize(vk::DescriptorType::eStorageBuffer, DescSetCount * 2 * 7),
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
		const vk::Extent2D& extent, const rend_context& ctx, const glm::mat4& viewportMatrix, const glm::mat4& ndcMatrix,
		FlightManager *flightManager, vk::Buffer mainBuffer, vk::DeviceSize indexOffset)
{
	if (extent.width == 0 || extent.height == 0 || !mainBuffer || ctx.verts.empty() || !init() || !initPrep())
		return;
	// (VNBA_RT_TIMING=1: GPU time of the whole RT pass, averaged and logged every 120 frames)
	static const bool timing = getenv("VNBA_RT_TIMING") != nullptr;
	u32 timingSlot = 0;
	if (timing)
	{
		if (!timingPool)
			timingPool = getDevice().createQueryPoolUnique(vk::QueryPoolCreateInfo(vk::QueryPoolCreateFlags(), vk::QueryType::eTimestamp, 64));
		// the pair written 8 frames ago is done by now
		const u32 old = ((timingFrame + 24) % 32) * 2;
		if (timingFrame >= 8)
		{
			u64 t[2];
			if (getDevice().getQueryPoolResults(*timingPool, old, 2, sizeof(t), t, sizeof(u64), vk::QueryResultFlagBits::e64) == vk::Result::eSuccess)
			{
				const float period = VulkanContext::Instance()->GetPhysicalDevice().getProperties().limits.timestampPeriod;
				timingSum += (double)(t[1] - t[0]) * period * 1e-6;
				timingCount++;
			}
		}
		if (timingCount >= 120)
		{
			WARN_LOG(RENDERER, "RT timing: frame %u RT pass %.3f ms (avg of %u)", FrameCount, timingSum / timingCount, timingCount);
			// (VNBA_RT_TIMING=<file>: also appended there, flushed)
			static FILE *timingFile = strlen(getenv("VNBA_RT_TIMING")) > 1 ? fopen(getenv("VNBA_RT_TIMING"), "a") : nullptr;
			if (timingFile != nullptr)
			{
				fprintf(timingFile, "frame %u effects %x RT pass %.3f ms\n", FrameCount, aot_rt_effects(), timingSum / timingCount);
				fflush(timingFile);
			}
			timingSum = 0;
			timingCount = 0;
		}
		timingSlot = (timingFrame % 32) * 2;
		cmdBuffer.resetQueryPool(*timingPool, timingSlot, 2);
		cmdBuffer.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, *timingPool, timingSlot);
		timingFrame++;
	}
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
	static_assert(sizeof(Vertex) % sizeof(u32) == 0, "RTPrepShader reads ctx.verts as words");
	const u32 vertCount = (u32)ctx.verts.size();
	// Casters: opaque strips (punch-through is mostly crowd and fences: blocky shadows), then the
	// net (translucent mesh), a second geometry that lets part of the light through.
	// The opaque triangles are built on the GPU (RTPrepShader): here only a table of the polygons'
	// index ranges. Triangle j of a range goes to slot triPrefix + j - 2 (an inactive triangle where
	// the strip has none), so the triangle count's upper bound is known without reading anything back.
	casterRanges.clear();
	u32 totalIdx = 0, maxTris = 0;
	// (each polygon's material, for relight: see RtMaterialDef)
	const RtSceneDef *matScene = aot_rt_scene();
	const RtStageDef *matStage = matScene != nullptr ? &matScene->stage(cam.stage) : nullptr;
	for (const PolyParam& pp : ctx.global_param_op)
	{
		if (pp.count < 3 || (size_t)pp.first + pp.count > ctx.idx.size() || aot_rt_is_net_tape(pp.tsp.full, pp.tcw.full))
			continue;
		u32 mat = 0;
		if (matStage != nullptr)
			for (size_t m = 0; m < matStage->materials.size(); m++)
				if (matStage->materials[m].match.matches(pp.tsp.full, pp.tcw.full, RtPolyMatch::Opaque))
				{
					mat = (u32)m + 1;
					break;
				}
		casterRanges.push_back({ pp.first, pp.count, totalIdx, maxTris, pp.pcw.Texture ? 0u : 1u, { mat, 0, 0 } });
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
	// Alpha-tested casters (the scene config's alphaCasters: translucent polygons whose texture is
	// solid or empty, like a wheel's tyre): after the net in its geometry, their texture in a slot
	casterTextures.clear();
	std::vector<float> casterSlot;	// per triangle
	for (const TranslucentRange& r : trRanges)
	{
		const PolyParam& pp = ctx.global_param_tr[r.poly];
		if (pp.texture == nullptr || !aot_rt_is_alpha_caster(pp.tsp.full, pp.tcw.full))
			continue;
		Texture *t = static_cast<Texture *>(pp.texture);
		auto it = std::find(casterTextures.begin(), casterTextures.end(), t);
		if (it == casterTextures.end())
		{
			if (casterTextures.size() >= CasterTexSlots - 1)
				continue;
			casterTextures.push_back(t);
			it = casterTextures.end() - 1;
		}
		const float slot = (float)(1 + (it - casterTextures.begin()));
		const size_t before = netIndices.size();
		forEachTriangle(ctx, r, addNet);
		casterSlot.resize(casterSlot.size() + (netIndices.size() - before) / 3, slot);
	}
	const u32 alphaTris = (u32)(netIndices.size() / 3) - netTris;
	const u32 netGeomTris = netTris + alphaTris;	// the net's geometry: net, tape, alpha-tested casters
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
		const bool tape = i >= (size_t)netMeshTris * 3 && i < (size_t)netTris * 3;
		const bool alpha = i >= (size_t)netTris * 3;
		netUVs.push_back(tape ? 1e9f : ctx.verts[netIndices[i]].u);
		netUVs.push_back(tape ? 1e9f : ctx.verts[netIndices[i]].v);
		netUVs.push_back(alpha ? casterSlot[i / 3 - netTris] : 0.f);
		netUVs.push_back(0.f);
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
			const float *uv = &netUVs[t * 4];
			uvArea += std::abs((uv[4] - uv[0]) * (uv[9] - uv[1]) - (uv[8] - uv[0]) * (uv[5] - uv[1]))
					* netTexture->width * netTexture->height;
		}
		if (worldArea > 0)
			netTexelsPerUnit = (float)std::sqrt(uvArea / worldArea);
	}
	if (netUVs.empty())
		netUVs.resize(4);
	if (netIndices.empty())
		netIndices.resize(3);

	// the camera's up estimate (the court's, found on the GPU, isn't read back)
	glm::vec3 upDir = glm::normalize(glm::vec3(cam.up[0], cam.up[1], cam.up[2]) + glm::vec3(0.f, 1e-6f, 0.f));
	auto vertexAt = [&](u32 v) { return glm::vec3(viewPos(v)); };
	// (VNBA_RT_LOGWORLD: the world frame and where the net's centre and the camera are in it)
	if (getenv("VNBA_RT_LOGWORLD") != nullptr && FrameCount % 25 == 0 && cam.worldValid)
	{
		glm::vec3 netCentre(0.f);
		for (u32 i = 0; i < netMeshTris * 3; i++)
			netCentre += vertexAt(netIndices[i]);
		if (netMeshTris > 0)
			netCentre /= (float)(netMeshTris * 3);
		const glm::mat3 R = glm::transpose(glm::mat3(cam.world[0], cam.world[1], cam.world[2], cam.world[3], cam.world[4],
				cam.world[5], cam.world[6], cam.world[7], cam.world[8]));
		const glm::mat3 Ri = glm::inverse(R);
		const glm::vec3 t(cam.world[9], cam.world[10], cam.world[11]);
		const glm::vec3 netW = Ri * (netCentre - t), camW = Ri * -t;
		WARN_LOG(RENDERER, "RT world: frame %u draws %u net(world) %.1f %.1f %.1f (%u tris) camera(world) %.1f %.1f %.1f",
				FrameCount, cam.worldAgreeing, netW.x, netW.y, netW.z, netMeshTris, camW.x, camW.y, camW.z);
	}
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
			if (emitTris.size() >= 256 || viewPos(a).w == 0.f || viewPos(b).w == 0.f || viewPos(c).w == 0.f)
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
	// The light buffer (see the shader's Lights block): header, emitter colours, lights, emitter
	// triangles
	enum LightFlags : u32 { Baked = 1, Ground = 2, Bodies = 4, NetTraced = 8, NetFullRes = 16, Media = 32, Surface = 64 };
	constexpr size_t MaxLights = 64, EmitColAt = 32, LightsAt = 48, EmitTrisAt = LightsAt + MaxLights * 16,
			MatsAt = EmitTrisAt + 768 * 4;
	std::vector<float> lightData(MatsAt + 36 * 4);
	// mats[35].x: our material maps under each pixel (rt_materials.cpp) are there
	lightData[MatsAt + 35 * 4] = initMaterialPass() ? 1.f : 0.f;
	// materials: 0 the ground's, k the stage's polygon material k - 1; (roughness, F0, reflection,
	// emissive), (unused). Then (mats[30], mats[31]) = relight's sky light (rgb), its sun (rgb, the
	// game's direction; w = glowing lines' scale), see RtLightingDef
	{
		auto putMat = [&](size_t i, const RtMaterialDef& m) {
			float *q = &lightData[MatsAt + i * 8];
			q[0] = m.roughness; q[1] = m.specular; q[2] = m.reflect; q[3] = m.emissive ? 1.f : 0.f;
			q[4] = m.reflectRoughness >= 0.f ? m.reflectRoughness : m.roughness;
		};
		putMat(0, stage != nullptr ? stage->ground : RtMaterialDef());
		// (the ground's second vec4: relight's fade to the game's image with distance)
		// mats[33]: relight's fade to the game's image with distance, debug view; mats[32]: the
		// ground's albedo (bounce), the lights' near limit
		lightData[MatsAt + 33 * 4] = stage != nullptr ? stage->lighting.farFade[0] : 600.f;
		lightData[MatsAt + 33 * 4 + 1] = stage != nullptr ? stage->lighting.farFade[1] : 900.f;
		const RtLightingDef lt = stage != nullptr ? stage->lighting : RtLightingDef();
		lightData[MatsAt + 32 * 4] = lt.groundAlbedo[0];
		lightData[MatsAt + 32 * 4 + 1] = lt.groundAlbedo[1];
		lightData[MatsAt + 32 * 4 + 2] = lt.groundAlbedo[2];
		lightData[MatsAt + 32 * 4 + 3] = lt.minDistance;
		// mats[34]: the haze (density, scatter, g, max distance); VNBA_RT_FOG=<density> overrides
		static const float fogEnv = getenv("VNBA_RT_FOG") != nullptr ? (float)atof(getenv("VNBA_RT_FOG")) : -1.f;
		lightData[MatsAt + 34 * 4] = fogEnv >= 0.f ? fogEnv : lt.fogDensity;
		lightData[MatsAt + 34 * 4 + 1] = lt.fogScatter;
		lightData[MatsAt + 34 * 4 + 2] = lt.fogG;
		lightData[MatsAt + 34 * 4 + 3] = lt.fogMaxDistance;
		static const float relightDbg = getenv("VNBA_RT_RELIGHTDBG") != nullptr ? (float)atoi(getenv("VNBA_RT_RELIGHTDBG")) : 0.f;
		lightData[MatsAt + 33 * 4 + 2] = relightDbg;
		static const float farBody = getenv("VNBA_RT_FARBODY") != nullptr ? (float)atof(getenv("VNBA_RT_FARBODY")) : 1.f;
		lightData[MatsAt + 33 * 4 + 3] = farBody;
		if (stage != nullptr)
			for (size_t m = 0; m < stage->materials.size() && m < 14; m++)
				putMat(m + 1, stage->materials[m]);
	}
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
	// (VNBA_RT_BEAMS_NOVIS: beams without their shadows, VNBA_RT_UNDER=0: no shade under casters;
	// for checks; h2.x's sign)
	if (getenv("VNBA_RT_BEAMS_NOVIS") != nullptr || (getenv("VNBA_RT_UNDER") != nullptr && atoi(getenv("VNBA_RT_UNDER")) == 0))
		lightData[8] = -lightData[8];
	// temporal accumulation: frame index (varies the samples), whether the history can be reused
	// (the camera's motion is known: no cut, the world was found), the history length cap,
	// view -> previous view, the low-res size
	{
		const float s = std::max(1.f, std::floor(extent.height / 1080.f + 0.5f));
		lightData[9] = (float)(frameIndex++ & 0xffff);
		lightData[10] = viewToPrevValid && histValid ? 1.f : 0.f;
		// (path traced: longer history, its 1-sample noise needs it)
		lightData[11] = (aot_rt_effects() & 0x20) ? 16.f : 8.f;
		// mode: overlay, relight, relight + path traced
		lightData[30] = (aot_rt_effects() & 0x20) ? 2.f : (aot_rt_effects() & 0x10) ? 1.f : 0.f;
		for (int r = 0; r < 3; r++)
			for (int k = 0; k < 4; k++)
				lightData[16 + r * 4 + k] = viewToPrevView[k][r];
		// the alpha-tested casters: where they start in the net's geometry, how many
		lightData[31] = (float)netTris;
		lightData[15] = (float)alphaTris;
		lightData[28] = std::ceil(extent.width / s);
		lightData[29] = std::ceil(extent.height / s);
	}
	// The court frame (world space): centre on the ground under the net's middle, across = along the
	// net (world x), along = down the court (world z), up (world y). From the world frame when this
	// frame's static world is the court's (its origin on the ground): the lights stay when the net
	// leaves the view. Otherwise from the net in view (principal axis of its vertices).
	glm::vec3 centre(0.f), across(0.f), along(0.f);
	bool courtFrame = false;
	if (cam.worldValid && cam.upValid)
	{
		const glm::vec3 t(cam.world[9], cam.world[10], cam.world[11]);
		const glm::vec3 wx(cam.world[0], cam.world[3], cam.world[6]), wy(cam.world[1], cam.world[4], cam.world[7]),
				wz(cam.world[2], cam.world[5], cam.world[8]);
		const float s = glm::length(wy);
		// (the court's world: vertical like the camera's up estimate, its origin below the camera)
		if (s > 1e-4f && glm::dot(wy / s, upDir) > 0.99f && glm::dot(t, wy / s) < -3.f)
		{
			centre = t;
			upDir = wy / s;
			across = wx / s;
			along = wz / s;
			courtFrame = true;
		}
	}
	if (!courtFrame && cam.upValid && netMeshTris > 0)
	{
		const size_t count = (size_t)netMeshTris * 3;
		float low = 1e30f;
		for (size_t i = 0; i < count; i++)
		{
			centre += vertexAt(netIndices[i]);
			low = std::min(low, glm::dot(vertexAt(netIndices[i]), upDir));
		}
		centre /= (float)count;
		// on the ground (the net's lowest point)
		centre -= upDir * (glm::dot(centre, upDir) - low);
		glm::vec3 a = glm::normalize(glm::abs(upDir.x) < 0.9f ? glm::cross(upDir, glm::vec3(1, 0, 0)) : glm::cross(upDir, glm::vec3(0, 1, 0)));
		glm::vec3 b = glm::cross(upDir, a);
		float saa = 0.f, sab = 0.f, sbb = 0.f;
		for (size_t i = 0; i < count; i++)
		{
			const glm::vec3 d = vertexAt(netIndices[i]) - centre;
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
	// Relight's exposure (levels 5 and 6, see RtLightingDef): the game's light level on the court,
	// linear; the sky's part of it, the rest for the sun or the stage's lights
	const RtLightingDef lighting = stage != nullptr ? stage->lighting : RtLightingDef();
	const glm::vec3 gameL = glm::normalize(glm::vec3(cam.light[0], cam.light[1], cam.light[2]) + glm::vec3(0.f, 1e-6f, 0.f));
	const float eGameGround = std::clamp(std::min(1.f, cam.ambient + std::max(0.f, glm::dot(upDir, gameL))), std::max(cam.ambient, 0.25f), 1.f);
	const float target = std::pow(eGameGround, 2.2f) * lighting.exposure;
	const float skyLum = std::max(0.2126f * lighting.sky[0] + 0.7152f * lighting.sky[1] + 0.0722f * lighting.sky[2], 1e-3f);
	const float skyLevel = lighting.skyLevel >= 0.f ? lighting.skyLevel
			: std::clamp(0.4f * std::pow(std::max(cam.ambient, 0.f), 2.2f) / std::max(target, 1e-3f), 0.03f, 0.5f);
	const glm::vec3 skyLight = glm::vec3(lighting.sky[0], lighting.sky[1], lighting.sky[2]) * (skyLevel * target / skyLum);
	float stageLightsRaw = 0.f;		// their unshadowed light on the court, before scaling (see below)
	// the court's points the exposure looks at (world units: the court is ~110 x 238): the centre
	// alone is the darkest spot, the baselines near the towers would be 2x over and clip
	struct CalibLight { glm::vec3 pos, axis, color; float cosOuter, cosInner, nearLimit; bool aim; };
	std::vector<CalibLight> calibLights;
	if (stage != nullptr && courtFrame && shadows)
		for (const RtLightDef& def : stage->lights)
		{
			const u32 flags = Surface | NetTraced | (def.baked ? Baked : 0) | (def.shadesGround ? Ground : 0)
					| (def.shadesBodies && (fxBits & 2) ? Bodies : 0);
			lightShadesBodies |= (flags & Bodies) != 0;
			forMirrors(def.mirror, [&](float sx, float sz) {
				const glm::vec3 pos = worldToView(def.pos, sx, sz);
				// (the aim mirrors with the light)
				const glm::vec3 axis = def.hasAim ? glm::normalize(worldToView(def.aim, sx, sz) - pos) : glm::vec3(0.f);
				const float cosOuter = def.hasAim ? std::cos(glm::radians(def.outer)) : -1.f;
				const float cosInner = def.hasAim ? std::cos(glm::radians(def.inner)) : 1.f;
				const int mi = (sx < 0.f ? 1 : 0) | (sz < 0.f ? 2 : 0);
				const glm::vec3 color = glm::vec3(def.color[0], def.color[1], def.color[2]) * (def.intensity * def.intensities[mi]);
				calibLights.push_back({ pos, axis, color, cosOuter, cosInner, std::max(def.radius, lighting.minDistance), def.hasAim });
				addLight(0, pos, axis, cosOuter, color, flags, def.radius, def.share, render.shadowRaysPerLight, cosInner);
			});
		}
	// Exposure: the unshadowed light (normal up) over a grid of the court, blended from its mean to
	// its brightest point (VNBA_RT_CALIB, default 0.7): the court keeps the game's level where the
	// towers light it most instead of going over it there (shadows survive, nothing clips)
	if (!calibLights.empty())
	{
		static const float calibMax = getenv("VNBA_RT_CALIB") != nullptr ? (float)atof(getenv("VNBA_RT_CALIB")) : 0.7f;
		float sum = 0.f, best = 0.f;
		int count = 0;
		for (float x : { -50.f, 0.f, 50.f })
			for (float z : { -115.f, -60.f, 0.f, 60.f, 115.f })
			{
				const glm::vec3 X = worldToView({ x, 0.f, z });
				float e = 0.f;
				for (const CalibLight& l : calibLights)
				{
					const glm::vec3 toL = l.pos - X;
					const float d2 = std::max(glm::dot(toL, toL), l.nearLimit * l.nearLimit);
					const glm::vec3 Lk = toL / std::sqrt(glm::dot(toL, toL));
					float cone = 1.f;
					if (l.aim)
					{
						const float t = std::clamp((glm::dot(-Lk, l.axis) - l.cosOuter) / std::max(l.cosInner - l.cosOuter, 1e-4f), 0.f, 1.f);
						cone = t * t * (3.f - 2.f * t);
					}
					e += (0.2126f * l.color.r + 0.7152f * l.color.g + 0.0722f * l.color.b) * cone * std::max(glm::dot(Lk, upDir), 0.f) / d2;
				}
				sum += e;
				best = std::max(best, e);
				count++;
			}
		stageLightsRaw = glm::mix(sum / (float)count, best, std::clamp(calibMax, 0.f, 1.f));
	}
	// (scaled so that the stage's lights bring the rest of the court's light)
	// (and when the stage's lights could not be placed: a close-up without the court's frame, e.g.
	// the attract's player profiles, keeps the game's light instead of the sky alone)
	const bool sunLights = stage == nullptr || stage->sun == RtStageDef::Game || calibLights.empty();
	{
		const float rest = std::max(target - skyLevel * target, 0.f);
		const float scale = stageLightsRaw > 1e-12f && !sunLights ? rest / stageLightsRaw : 0.f;
		for (u32 k = 0; k < lightCount; k++)
		{
			float *l = &lightData[LightsAt + k * 16];
			l[8] *= scale; l[9] *= scale; l[10] *= scale;
		}
		const float sunI = sunLights ? rest / std::max(glm::dot(upDir, gameL), 0.1f) : 0.f;
		float *q = &lightData[MatsAt + 30 * 4];
		q[0] = skyLight.r; q[1] = skyLight.g; q[2] = skyLight.b; q[3] = 1.f;
		q[4] = lighting.sunColor[0] * sunI; q[5] = lighting.sunColor[1] * sunI; q[6] = lighting.sunColor[2] * sunI;
		q[7] = lighting.lineScale * target;
	}
	// (VNBA_RT_LOGRELIGHT=<file>: relight's exposure, appended every 60 frames)
	if (const char *logPath = getenv("VNBA_RT_LOGRELIGHT"))
		if (FrameCount % 60 == 0)
			if (FILE *f = fopen(logPath, "a"))
			{
				fprintf(f, "frame %u stage %d courtFrame %d shadows %d amb %.3f up.L %.3f target %.4f raw %.3g lights %u sunLights %d sky %.4f\n",
						FrameCount, cam.stage, courtFrame, shadows, cam.ambient, glm::dot(upDir, gameL), target, stageLightsRaw, lightCount,
						sunLights, skyLight.g);
				for (u32 k = 0; k < lightCount; k++)
				{
					const float *l = &lightData[LightsAt + k * 16];
					fprintf(f, "  light %u type %.0f pos %.0f %.0f %.0f axis %.2f %.2f %.2f cos %.2f/%.2f I %.4g %.4g %.4g flags %.0f\n", k, l[3], l[0], l[1], l[2],
							l[4], l[5], l[6], l[7], l[15], l[8], l[9], l[10], l[11]);
				}
				fclose(f);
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
					addLight(2, apex, axis, std::cos(glm::radians(beam.halfAngle)),
							glm::vec3(beam.color[0], beam.color[1], beam.color[2]) * beam.intensity, Media, 0.f, 0.f, 0,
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
		res->lights = std::make_unique<BufferData>(lightData.size() * sizeof(float), vk::BufferUsageFlagBits::eStorageBuffer);
		res->lights->upload((u32)(lightData.size() * sizeof(float)), lightData.data());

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
		// the world frame: the court's layers are measured in it (see kernel 6)
		static const bool groundWorld = getenv("VNBA_RT_GROUND_WORLD") == nullptr || atoi(getenv("VNBA_RT_GROUND_WORLD")) != 0;
		if (cam.worldValid && groundWorld)
		{
			const glm::vec3 wy(cam.world[1], cam.world[4], cam.world[7]);
			const float wl = glm::length(wy);
			if (wl > 1e-4f)
			{
				prepPc.worldUp[0] = wy.x / wl; prepPc.worldUp[1] = wy.y / wl; prepPc.worldUp[2] = wy.z / wl; prepPc.worldUp[3] = 1.f;
				prepPc.worldOrigin[0] = cam.world[9]; prepPc.worldOrigin[1] = cam.world[10]; prepPc.worldOrigin[2] = cam.world[11];
			}
		}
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
		const u32 geometryCount = netGeomTris > 0 ? 2 : 1;
		vk::AccelerationStructureBuildGeometryInfoKHR blasInfo(vk::AccelerationStructureTypeKHR::eBottomLevel,
				vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastBuild, vk::BuildAccelerationStructureModeKHR::eBuild,
				nullptr, nullptr, geometryCount, blasGeometries.data());
		const std::array<u32, 2> maxTriCounts = { maxTris, netGeomTris };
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
			vk::AccelerationStructureBuildRangeInfoKHR(netGeomTris, 0, 0, 0),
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
	// our material maps under each pixel (relight only; else cleared targets, not read)
	const bool materials = initMaterialPass();
	if (materials)
	{
		const float proj[4] = { cam.fx, cam.fy, cam.cx, cam.cy };
		materialPass(cmdBuffer, depthView, extent, ctx, ndcMatrix, proj, mainBuffer, indexOffset);
	}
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
	// the net's texture and the alpha-tested casters' (slot 0: the net); without one, a placeholder (not read)
	std::array<vk::DescriptorImageInfo, CasterTexSlots> casterTexInfo;
	for (u32 k = 0; k < CasterTexSlots; k++)
	{
		Texture *t = k == 0 ? netTexture : (k - 1 < casterTextures.size() ? casterTextures[k - 1] : nullptr);
		casterTexInfo[k] = t != nullptr ? vk::DescriptorImageInfo(*netSampler, t->GetReadOnlyImageView(), vk::ImageLayout::eShaderReadOnlyOptimal)
				: depthInfo;
	}
	vk::WriteDescriptorSetAccelerationStructureKHR asInfo(*res->tlas);
	vk::DescriptorBufferInfo positionsInfo(*res->vertices->buffer, 0, VK_WHOLE_SIZE);
	vk::DescriptorBufferInfo indicesInfo(*res->indices->buffer, 0, VK_WHOLE_SIZE);
	vk::DescriptorBufferInfo cornerNormalsInfo(*res->cornerNormals->buffer, 0, VK_WHOLE_SIZE);
	vk::DescriptorBufferInfo groundInfo(*res->misc->buffer, 0, 32);
	vk::DescriptorBufferInfo rangesInfo(*res->ranges->buffer, 0, VK_WHOLE_SIZE);
	vk::DescriptorImageInfo matInfo = materials ? vk::DescriptorImageInfo(*sampler, matImage->GetImageView(), vk::ImageLayout::eShaderReadOnlyOptimal) : depthInfo;
	vk::DescriptorImageInfo nrmInfo = materials ? vk::DescriptorImageInfo(*sampler, nrmImage->GetImageView(), vk::ImageLayout::eShaderReadOnlyOptimal) : depthInfo;
	for (int k = 0; k < 2; k++)
	{
		const vk::DescriptorSet set = k == 0 ? descSet : descSet2;
		std::array<vk::WriteDescriptorSet, 18> writes = {
			vk::WriteDescriptorSet(set, 0, 0, vk::DescriptorType::eCombinedImageSampler, depthInfo),
			vk::WriteDescriptorSet(set, 1, 0, 1, vk::DescriptorType::eAccelerationStructureKHR, nullptr, nullptr, nullptr, &asInfo),
			vk::WriteDescriptorSet(set, 2, 0, vk::DescriptorType::eCombinedImageSampler, k == 0 ? mulInfo : histMulInfo),
			vk::WriteDescriptorSet(set, 3, 0, vk::DescriptorType::eCombinedImageSampler, k == 0 ? addInfo : histAddInfo),
			vk::WriteDescriptorSet(set, 4, 0, vk::DescriptorType::eCombinedImageSampler, colorInfo),
			vk::WriteDescriptorSet(set, 5, 0, vk::DescriptorType::eStorageBuffer, nullptr, netUVInfo),
			vk::WriteDescriptorSet(set, 6, 0, vk::DescriptorType::eCombinedImageSampler, casterTexInfo),
			vk::WriteDescriptorSet(set, 7, 0, vk::DescriptorType::eStorageBuffer, nullptr, lightsInfo),
			vk::WriteDescriptorSet(set, 8, 0, vk::DescriptorType::eCombinedImageSampler, prevMulInfo),
			vk::WriteDescriptorSet(set, 9, 0, vk::DescriptorType::eCombinedImageSampler, prevAddInfo),
			vk::WriteDescriptorSet(set, 10, 0, vk::DescriptorType::eCombinedImageSampler, prevAuxInfo),
			vk::WriteDescriptorSet(set, 11, 0, vk::DescriptorType::eStorageBuffer, nullptr, positionsInfo),
			vk::WriteDescriptorSet(set, 12, 0, vk::DescriptorType::eStorageBuffer, nullptr, indicesInfo),
			vk::WriteDescriptorSet(set, 13, 0, vk::DescriptorType::eStorageBuffer, nullptr, cornerNormalsInfo),
			vk::WriteDescriptorSet(set, 14, 0, vk::DescriptorType::eStorageBuffer, nullptr, groundInfo),
			vk::WriteDescriptorSet(set, 15, 0, vk::DescriptorType::eStorageBuffer, nullptr, rangesInfo),
			vk::WriteDescriptorSet(set, 16, 0, vk::DescriptorType::eCombinedImageSampler, matInfo),
			vk::WriteDescriptorSet(set, 17, 0, vk::DescriptorType::eCombinedImageSampler, nrmInfo),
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
	// (the court's up direction and layers come from the compute shaders, see initGround())
	pc.ground[0] = pc.ground[1] = pc.ground[2] = pc.ground[3] = 0.f;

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
	if (timing)
		cmdBuffer.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, *timingPool, timingSlot + 1);
	aot_rt_drawn();
}
