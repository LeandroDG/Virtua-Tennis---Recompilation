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
#include "texmaps.h"
#include "oslib/storage.h"
#include "oslib/resources.h"
#include "hw/sh4/aot/aot_game.h"
#include "log/Log.h"
#include "stbi.h"
#include <array>
#include <map>
#include <memory>
#include <mutex>

std::string get_readonly_data_path(const std::string& filename);

namespace
{

enum Kind { Mul, Add, Mat, Nrm, KindCount };
const char *const KindNames[KindCount] = { "mul", "add", "mat", "nrm" };

struct Source
{
	std::string path;		// a file, or a resource
	bool resource = false;
};

std::mutex mutex;
bool scanned = false;
// hash -> the files of each kind (the first source found wins)
std::map<u32, std::array<Source, KindCount>> files;
std::map<u32, std::unique_ptr<TexMapSet>> loaded;

// "<hash>.<kind>.png" -> hash, kind
bool parseName(const std::string& name, u32& hash, int& kind)
{
	const size_t dot1 = name.find('.');
	if (dot1 == std::string::npos || dot1 == 0)
		return false;
	const size_t dot2 = name.find('.', dot1 + 1);
	if (dot2 == std::string::npos || name.substr(dot2) != ".png")
		return false;
	const std::string hex = name.substr(0, dot1);
	char *end;
	hash = (u32)strtoul(hex.c_str(), &end, 16);
	if (*end != '\0')
		return false;
	const std::string k = name.substr(dot1 + 1, dot2 - dot1 - 1);
	for (kind = 0; kind < KindCount; kind++)
		if (k == KindNames[kind])
			return true;
	return false;
}

void add(u32 hash, int kind, const std::string& path, bool resource)
{
	Source& s = files[hash][kind];
	if (s.path.empty())
		s = { path, resource };
}

void scanFolder(const std::string& dir)
{
	if (dir.empty() || !hostfs::storage().exists(dir))
		return;
	hostfs::DirectoryTree tree(dir);
	for (const hostfs::FileInfo& item : tree)
	{
		u32 hash;
		int kind;
		if (!item.isDirectory && parseName(item.name, hash, kind))
			add(hash, kind, item.path, false);
	}
}

void scan()
{
	files.clear();
	loaded.clear();
	const std::string game = aot_game_id();
	scanned = true;
	if (const char *env = getenv("VNBA_TEXMAPS"))
	{
		// (VNBA_TEXMAPS=off: none, for comparisons)
		if (std::string(env) == "off")
			return;
		scanFolder(env);
	}
	if (!game.empty())
	{
		scanFolder(get_readonly_data_path("texmaps/" + game));
		const std::string resDir = "texmaps/" + game;
		for (const std::string& name : resource::listDirectory(resDir))
		{
			u32 hash;
			int kind;
			if (parseName(name, hash, kind))
				add(hash, kind, resDir + "/" + name, true);
		}
	}
	if (!files.empty())
		NOTICE_LOG(RENDERER, "Texture maps: %zu textures with maps (%s)", files.size(), game.c_str());
	scanned = true;
}

void loadImage(const Source& src, TexMapImage& img)
{
	if (src.path.empty())
		return;
	stbi_set_flip_vertically_on_load_thread(1);
	int n;
	u8 *data = nullptr;
	if (src.resource)
	{
		size_t size;
		std::unique_ptr<u8[]> bytes = resource::load(src.path, size);
		if (bytes != nullptr)
			data = stbi_load_from_memory(bytes.get(), (int)size, &img.w, &img.h, &n, STBI_rgb_alpha);
	}
	else if (hostfs::File *file = hostfs::storage().openFile(src.path, "rb"))
	{
		data = stbi_load_from_file(file, &img.w, &img.h, &n, STBI_rgb_alpha);
		delete file;
	}
	if (data == nullptr)
	{
		WARN_LOG(RENDERER, "Texture maps: can't load %s", src.path.c_str());
		img = TexMapImage();
		return;
	}
	img.rgba.assign(data, data + (size_t)img.w * img.h * 4);
	stbi_image_free(data);
}

}

void texmaps_reset()
{
	std::lock_guard<std::mutex> _(mutex);
	scanned = false;
	files.clear();
	loaded.clear();
}

const TexMapSet *texmaps_find(u32 hash)
{
	std::lock_guard<std::mutex> _(mutex);
	if (!scanned)
		scan();
	auto it = files.find(hash);
	if (it == files.end())
		return nullptr;
	std::unique_ptr<TexMapSet>& set = loaded[hash];
	if (set == nullptr)
	{
		set = std::make_unique<TexMapSet>();
		loadImage(it->second[Mul], set->mul);
		loadImage(it->second[Add], set->add);
		loadImage(it->second[Mat], set->mat);
		loadImage(it->second[Nrm], set->nrm);
	}
	return set.get();
}
