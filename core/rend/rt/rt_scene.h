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
