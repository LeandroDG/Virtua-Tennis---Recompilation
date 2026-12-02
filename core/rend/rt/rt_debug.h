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

struct rend_context;

namespace rt
{
// Ray tracing spike, phase 0: get view-space geometry out of the TA stream.
// The PVR receives screen x/y and z = 1/w per vertex. With the game's projection scales fx/fy
// (pixels of the 640x480 frame per unit at depth 1) the view-space position is
//   w = 1/z, x = (sx - cx) * w / fx, y = (sy - cy) * w / fy
//
// VNBA_RT_DUMP_OBJ=<frame>[,<frame>...] writes those frames' opaque, punch-through and
// translucent strips as Wavefront OBJ files (to VNBA_RT_DUMP_DIR, default ".").
// fx/fy are read from guest RAM (Virtua Tennis 2 globals) unless VNBA_RT_FX / VNBA_RT_FY are set;
// VNBA_RT_CX / VNBA_RT_CY override the screen centre (320, 240).
void debugCapture(const rend_context& ctx);
}
