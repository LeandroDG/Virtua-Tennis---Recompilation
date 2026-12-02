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
#include "aot_hooks.h"
#include <algorithm>
#include <vector>

extern u32 aot_hook_pc, aot_hook_pc2;
AotPreHook aot_pre_hook_debug;

namespace
{
struct Entry
{
	u32 pc;
	AotPreHook fn;
};
// (function-local: hooks may be added from static initialisers)
std::vector<Entry>& hookList()
{
	static std::vector<Entry> list;
	return list;
}

void updateAddresses()
{
	aot_hook_pc = aot_hook_pc2 = 0xFFFFFFFF;
	for (const Entry& e : hookList())
		if (aot_hook_pc == 0xFFFFFFFF || aot_hook_pc == e.pc)
			aot_hook_pc = e.pc;
		else
			aot_hook_pc2 = e.pc;
}
}

bool aot_add_pre_hook(u32 pc, AotPreHook fn)
{
	std::vector<Entry>& entries = hookList();
	for (const Entry& e : entries)
		if (e.pc == pc && e.fn == fn)
			return true;
	if (pc != aot_hook_pc && pc != aot_hook_pc2 && aot_hook_pc != 0xFFFFFFFF && aot_hook_pc2 != 0xFFFFFFFF)
		return false;
	entries.push_back({ pc, fn });
	updateAddresses();
	return true;
}

void aot_remove_pre_hooks(AotPreHook fn)
{
	std::vector<Entry>& entries = hookList();
	entries.erase(std::remove_if(entries.begin(), entries.end(), [fn](const Entry& e) { return e.fn == fn; }), entries.end());
	updateAddresses();
}

// Called by the executor before a hooked block runs
void aot_run_pre_hook(u32 pc, Sh4Context *ctx)
{
	if (aot_pre_hook_debug != nullptr)
		aot_pre_hook_debug(pc, ctx);
	for (const Entry& e : hookList())
		if (e.pc == pc)
			e.fn(pc, ctx);
}
