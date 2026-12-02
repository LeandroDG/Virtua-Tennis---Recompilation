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
// AOT executor: functions called before a given recompiled block runs (by its start address), to
// follow the game's own calls without changing its code. Several features may hook the same
// block; the executor checks at most two distinct addresses.
#pragma once
#include "types.h"

struct Sh4Context;
using AotPreHook = void (*)(u32 pc, Sh4Context *ctx);

// Returns false if both addresses are taken by other blocks
bool aot_add_pre_hook(u32 pc, AotPreHook fn);
void aot_remove_pre_hooks(AotPreHook fn);
// Debug tools: also called for every hooked block
extern AotPreHook aot_pre_hook_debug;
