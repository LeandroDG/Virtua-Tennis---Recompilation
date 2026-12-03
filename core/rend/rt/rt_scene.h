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
// Ray-traced lighting scene: everything game and stage specific, read from a JSON config per game
// (resources/rt/<game>.json, overridable by data/rt/<game>.json or VNBA_RT_SCENE=<file>).
// See docs/RT Lighting Architecture.md.
#pragma once
#include "types.h"
#include <array>
#include <map>
#include <string>
#include <vector>

// A polygon signature: PVR TSP/TCW words (masked), the list it is in, and predicates on its vertices
struct RtPolyMatch
{
	enum List { Any = -1, Opaque = 0, Translucent = 2 };
	u32 tsp = 0, tspMask = 0;	// mask 0: any
	u32 tcw = 0, tcwMask = 0;
	int list = Any;
	bool darkPacked = false;	// packed colours (PCW col type 0) that are dark only
	bool dark = false;			// dark vertex colours only (any colour type)
	bool ball = false;			// small ones are the ball's shadow (RtRenderDef::keepBallShadow)

	bool matches(u32 tsp, u32 tcw, int list) const {
		return ((tsp ^ this->tsp) & tspMask) == 0 && ((tcw ^ this->tcw) & tcwMask) == 0
				&& (this->list == Any || this->list == list);
	}
	bool valid() const { return tspMask != 0 || tcwMask != 0; }
};

// Positions and directions are in world space: the static world's model space (on the courts: the
// net's centre on the ground at the origin, x along the net, y up, z down the court; view-space units,
// ~10 per metre). mirror: bit 0 = also at -x, bit 1 = also at -z.
struct RtLightDef
{
	enum Type { Point, Directional, Spot };
	Type type = Point;
	std::array<float, 3> pos {};
	u32 mirror = 0;
	// baked: the game's image already has this light (it baked its shadows): its shadows remove
	// `share` of the light. Otherwise its light is added.
	bool baked = true;
	float share = 0.25f;
	float radius = 7.5f;		// size of the source: shadow softness
	bool shadesGround = true;
	bool shadesBodies = true;
	// relight (levels 5 and 6): the light's own colour and relative intensity (all of a stage's lights
	// are scaled together, see RtLightingDef), and its spot cone towards `aim` (no aim: all around)
	std::array<float, 3> color { 1.f, 1.f, 1.f };
	float intensity = 1.f;
	// per mirrored copy (index: bit 0 = the -x copy, bit 1 = the -z copy): a key and a back light
	std::array<float, 4> intensities { 1.f, 1.f, 1.f, 1.f };
	bool hasAim = false;
	std::array<float, 3> aim {};
	float inner = 30.f, outer = 45.f;	// half-angles, degrees
};

// Relight's own lighting of a stage (levels 5 and 6): a sky (its light where nothing covers the
// sky) and the stage's lights, plus the game's sun on stages where it lights the ground. Exposure:
// unshadowed, the court's centre gets the game's own light level (times `exposure`); `skyLevel` of
// it from the sky, the rest from the sun or the stage's lights. Everything else follows from their
// directions, distances and cones.
struct RtLightingDef
{
	std::array<float, 3> sky { 0.55f, 0.72f, 1.f };
	float skyLevel = -1.f;		// < 0: the game's own ambient level (linear), its shade stays as dark
	std::array<float, 3> sunColor { 1.f, 0.94f, 0.82f };
	float exposure = 1.f;
	float lineScale = 0.5f;		// glowing lines and emitters: their light in E units
	// floodlight optics flatten their field: no more light than at this distance (0: their radius)
	float minDistance = 0.f;
	// the ground's colour (linear) for the light it bounces up onto players and objects (relight)
	std::array<float, 3> groundAlbedo { 0.15f, 0.15f, 0.15f };
	std::array<float, 2> farFade { 600.f, 900.f };	// view distances where relight fades to the game's image
	// haze (relight): the stage's lights scattered towards the eye along each view ray (their cones,
	// a forward lobe: halos looking towards them), and what lies further fades into it. density: per
	// world unit (0: none); scatter: its light's gain; g: the forward lobe; maxDistance: beyond, the
	// backdrop gets the same veil
	float fogDensity = 0.f;
	float fogScatter = 1.f;
	float fogG = 0.6f;
	float fogMaxDistance = 1200.f;
	// what the ray-traced pass can't relight (punch-through and translucent polygons: the crowd, the
	// stands' sprites; opaque ones beyond farFade) relit per vertex instead, without shadows: their
	// vertex colours times our light there over the court's (glows, additive, keep theirs)
	bool relightVertices = false;
	float vertexFacing = 0.6f;		// n.l assumed for them (sprites face the camera)
	float vertexMaxDistance = 3000.f;	// beyond: the backdrop (a city), its own light
};

// Polygons that glow: area lights over their triangles
struct RtEmitterDef
{
	RtPolyMatch match;
	std::array<float, 3> color { 1.f, 1.f, 1.f };
	float intensity = 1.f;
	float reach = 60.f;
};

// Glowing lines (neon bars, rows of lamps), declared in world space: their whole length lights the
// surroundings (analytic along the line, shadows from a ray per segment). The light per unit length
// is colour x intensity x width (the bar's height, view units).
struct RtLineLightDef
{
	std::vector<std::array<float, 3>> points;
	bool closed = false;
	std::array<float, 3> color { 1.f, 1.f, 1.f };
	float intensity = 1.f;
	float width = 5.f;
	float reach = 60.f;
	// no light within this distance (the light's own surface: a screen's lamps don't light the screen)
	float minDistance = 0.f;
};

// Beams of light in the air (single scattering), each a narrow cone from `from` towards each aim
struct RtBeamDef
{
	std::array<float, 3> from {};
	u32 mirror = 0;
	float halfAngle = 5.f;
	float intensity = 1.f;
	std::array<float, 3> color { 1.f, 1.f, 1.f };
	std::vector<std::array<float, 3>> aims;
};

struct RtMediaDef
{
	float density = 0.f;
	int samples = 3;
	std::array<float, 3> color { 1.f, 1.f, 1.f };
	float core = 4.f;			// light falls off as cone^core from a beam's axis
	float nearStart = 50.f;		// no haze closer to the camera (fades in up to twice that)
	std::vector<RtBeamDef> beams;
	// Beams the game paints (long flat bright strips): each group becomes a beam of light in the air
	// (its axis and width, from the end where the lamp is) and the painted strips are dropped
	struct BeamPolys
	{
		RtPolyMatch match;
		bool lampAtTop = false;			// the lamp is at the upper end (floodlights), else the lower (searchlights)
		bool onlyOffCourt = false;		// only in shots that aren't the court's (the outside shot): on the
										// court the stage's own beams are used, these are just dropped
		float minLength = 50.f;			// strips shorter than that are something else
		float intensity = 1.f;
		std::array<float, 3> color { 0.7f, 0.85f, 1.f };
	};
	std::vector<BeamPolys> beamPolys;
};

// Surface materials for relight (levels 5 and 6): the game's colour gives the albedo, these give
// the rest. The stage's ground (the court and the surroundings at its level) has one, and opaque
// polygons matched by TSP/TCW have theirs (up to 15 per stage).
struct RtMaterialDef
{
	RtPolyMatch match;
	float roughness = 0.9f;		// GGX roughness (perceptual)
	float specular = 0.02f;		// F0, reflectance at normal incidence
	float reflect = 0.f;		// ray-traced mirror reflection's weight (0: none, the highlights only)
	float reflectRoughness = -1.f;	// the reflection's own roughness (a clear coat), < 0: roughness
	bool emissive = false;		// glows by itself (neon, screens): not relit
};

struct RtStageDef
{
	std::string name;
	// the game's own directional light: Game = shadows on the ground and bodies; Bodies = only on
	// bodies, and only when no stage light shades them; Off
	enum Sun { Game, Bodies, Off } sun = Game;
	std::vector<RtLightDef> lights;
	std::vector<RtEmitterDef> emitters;
	std::vector<RtLineLightDef> lines;
	std::vector<RtPolyMatch> drop;		// polygons dropped from the frame (painted light pools...)
	RtMediaDef media;
	RtMaterialDef ground;
	std::vector<RtMaterialDef> materials;
	RtLightingDef lighting;
};

struct RtRenderDef
{
	int shadowRaysPerLight = 2;
	float bodyConeRadius = 0.25f;		// shadow rays' cone on players and objects (soft)
	float bodyShadowStrength = 0.6f;
	bool keepBallShadow = false;
};

struct RtSceneDef
{
	std::string game;
	u32 stageAddr = 0;					// u32 stage id in RAM, 0: none
	// stages recognised by their own polygons (a court's floor), for games without a stage id:
	// a stage is played while one of its polygons was drawn lately (it takes precedence over stageAddr)
	struct StageDetect { int stage; RtPolyMatch match; };
	std::vector<StageDetect> stageDetect;
	RtRenderDef render;
	RtPolyMatch net, netTape;
	bool bakedShadowsNeedUserClip = false;
	std::vector<RtPolyMatch> bakedShadows;
	// translucent polygons whose texture is solid or empty (a wheel's tyre): shadow casters,
	// alpha-tested (up to 7 textures per frame)
	std::vector<RtPolyMatch> alphaCasters;
	RtStageDef defaultStage;
	std::map<int, RtStageDef> stages;

	const RtStageDef& stage(int id) const {
		auto it = stages.find(id);
		return it != stages.end() ? it->second : defaultStage;
	}
};

// The scene of a game (loaded once, thread-safe), nullptr if it has none
const RtSceneDef *rt_scene(const std::string& game);
