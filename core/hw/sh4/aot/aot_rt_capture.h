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

// Camera data for ray tracing, taken from the game's own draw calls (see aot_rt_capture.cpp)
struct RtCamera
{
	// projection of the 640x480 frame: sx = cx + fx * x / w, sy = cy + fy * y / w (y down)
	float fx = 0.f, fy = 0.f, cx = 0.f, cy = 0.f;
	// light direction in the same view space (x right, y down, w forward), towards the light
	float light[3] {};
	// world up direction in the same view space
	float up[3] {};
	bool upValid = false;
	bool valid = false;
};

// Starts following the running game's draw calls (Virtua Tennis and Virtua Tennis 2).
// Returns false if the game isn't supported.
bool aot_rt_enable(bool enable);
// Latest camera data. Thread-safe snapshot.
RtCamera aot_rt_camera();
// Called by the renderer every frame (render thread, before the TA is parsed): drops the game's
// baked shadow polygons while ray-traced shadows are on
void aot_rt_frame(bool rayTracing);
