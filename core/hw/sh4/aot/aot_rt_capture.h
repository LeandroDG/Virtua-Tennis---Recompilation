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
#pragma once
#include "types.h"
#include <vector>

struct RtSceneDef;

// Camera data for ray tracing, taken from the game's own draw calls (see aot_rt_capture.cpp)
struct RtCamera
{
	// projection of the 640x480 frame: sx = cx + fx * x / w, sy = cy + fy * y / w (y down)
	float fx = 0.f, fy = 0.f, cx = 0.f, cy = 0.f;
	// light direction in the same view space (x right, y down, w forward), towards the light
	float light[3] {};
	// the game's vertex lighting: intensity = ambient + max(0, dot(normal, light)), times the light
	// colour. ambient 1 means no directional light.
	float ambient = 1.f;
	float lightColor[3] { 1.f, 1.f, 1.f };
	// the stage (court) being played, from the scene config's stage address (-1: none known, the
	// scene's default stage applies)
	int stage = -1;
	// World space: the static world's model space (court, stands, ground are modelled in it and drawn
	// with the same matrix). world[12] maps a world point p to view space: view = R p + t, R = the
	// 3x3 row-major in world[0..8] (rows: view x, y, w; it carries the model scale), t = world[9..11].
	// worldAgreeing: draw calls that used it this frame (0: not found, world invalid).
	float world[12] {};
	bool worldValid = false;
	u32 worldAgreeing = 0;
	// world up direction in the same view space
	float up[3] {};
	bool upValid = false;
	// draw calls of this frame that agree with up (0: kept from an earlier frame)
	u32 upAgreeing = 0;
	bool valid = false;
};

// Starts following the running game's draw calls (Virtua Tennis and Virtua Tennis 2).
// Returns false if the game isn't supported.
bool aot_rt_enable(bool enable);
// Ray tracing levels (rend.RayTracingLevel, cycled with a key, EMU_BTN_RT_MODE): 0 off (the
// game's own shadows), then sun shadows on the ground, on bodies, ambient occlusion, bounce light
void aot_rt_cycle_mode();
int aot_rt_level_count();
const char *aot_rt_level_name(int level);
// false at level 0
bool aot_rt_mode_on();
// Effects of the current level: 1 sun shadows on the ground, 2 sun shadows on players and
// objects, 4 ambient occlusion, 8 bounce light (VNBA_RT_FX overrides the top level's)
u32 aot_rt_effects();
// Emulation thread, when a TA list is handed to the renderer: keeps the camera of that list's
// draw calls for key (the list's rend_context)
void aot_rt_latch(const void *key);
// Camera data of the list rendered from key, or the latest one. Thread-safe snapshot.
RtCamera aot_rt_camera(const void *key = nullptr);
// Called by the renderer every frame (render thread, before the TA is parsed): drops the game's
// baked shadow polygons while ray-traced shadows are on
// (key: the list's rend_context, see aot_rt_latch)
void aot_rt_frame(bool rayTracing, const void *key);
// Called by the renderer when it has drawn ray-traced shadows on a frame. The game's own shadows
// are kept while it doesn't.
void aot_rt_drawn();
// The Vulkan renderer's GPU supports ray queries (set when its device is created)
void aot_rt_set_hardware(bool supported);
// 1 supported, 0 not, -1 unknown (the Vulkan renderer hasn't run yet)
int aot_rt_hardware();
// The polygon (translucent list) is the court net, an alpha-textured shadow caster
bool aot_rt_is_net(u32 tsp, u32 tcw);
// The polygon (opaque list) is the net's tape: a thin caster traced with the net at full resolution
bool aot_rt_is_net_tape(u32 tsp, u32 tcw);
// The polygon (translucent list) is an alpha-tested shadow caster (the scene's alphaCasters)
bool aot_rt_is_alpha_caster(u32 tsp, u32 tcw);
// The running game's ray-traced lighting scene (core/rend/rt/rt_scene.h), nullptr if none
const RtSceneDef *aot_rt_scene();
// Painted beams dropped from the list being rendered (the stage's media.beamPolys): one entry per
// strip, its vertices in view space (x, y, w triples) after the index of the beamPolys definition it
// matched. Render thread, valid until the next frame.
const std::vector<std::vector<float>>& aot_rt_painted_beams();
