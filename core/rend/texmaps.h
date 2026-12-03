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
// Texture maps of our own laid over the game's textures, found by the game texture's hash (the
// one custom textures use: its content, not its address). The game's texture stays as it is; a
// map only changes something where its alpha is above 0. Maps are painted over the HD textures
// (custom textures, same hash) and only used while the HD replacement is on.
//
//   <hash>.mul.png  colour multiplier: rgb 128 = x1 (0..255 = x0..x2), alpha = how much
//   <hash>.add.png  colour added: rgb x alpha
//   <hash>.mat.png  material: r = roughness (ray-traced relight), g = specular, 128 = x1 (the
//                   game's own highlight, its offset colour, and the relight's F0; 0: none),
//                   b = sheen absorbed (relight: the light painted into the texture pulled to its
//                   darks), alpha = how much (0: the defaults)
//   <hash>.nrm.png  tangent-space normal map (rgb), alpha = how much
//
// Looked up in, by priority: VNBA_TEXMAPS (a folder; "off": none), data/texmaps/<game>/, the built-in
// resources texmaps/<game>/. Images are flipped vertically on load,
// like custom textures, so a map lines up with the dumped texture it was painted over.
#pragma once
#include "types.h"
#include <string>
#include <vector>

struct TexMapImage
{
	int w = 0;
	int h = 0;
	std::vector<u8> rgba;
	bool valid() const { return w > 0 && h > 0; }
};

struct TexMapSet
{
	TexMapImage mul, add, mat, nrm;
	bool any() const { return mul.valid() || add.valid() || mat.valid() || nrm.valid(); }
};

// The maps for a texture hash (loaded on first use), or nullptr
const TexMapSet *texmaps_find(u32 hash);
// (re)scans the folders for the current game: on game start
void texmaps_reset();
