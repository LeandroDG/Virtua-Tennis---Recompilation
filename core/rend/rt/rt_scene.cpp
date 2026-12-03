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
#include "rt_scene.h"
#include "oslib/resources.h"
#include "json.hpp"
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>

using nlohmann::json;
std::string get_readonly_data_path(const std::string& filename);

namespace
{
u32 hex(const json& j, const char *key, u32 def = 0)
{
	if (!j.contains(key))
		return def;
	const json& v = j[key];
	if (v.is_string())
		return (u32)strtoul(v.get<std::string>().c_str(), nullptr, 16);
	return v.get<u32>();
}

template<typename T>
T value(const json& j, const char *key, T def)
{
	return j.contains(key) ? j[key].get<T>() : def;
}

std::array<float, 3> vec3(const json& j, const char *key, std::array<float, 3> def = {})
{
	if (!j.contains(key) || !j[key].is_array() || j[key].size() != 3)
		return def;
	return { j[key][0].get<float>(), j[key][1].get<float>(), j[key][2].get<float>() };
}

u32 mirror(const json& j)
{
	const std::string m = value<std::string>(j, "mirror", "");
	return (m.find('x') != std::string::npos ? 1 : 0) | (m.find('z') != std::string::npos ? 2 : 0);
}

RtPolyMatch polyMatch(const json& j)
{
	RtPolyMatch m;
	if (j.contains("tsp"))
	{
		m.tsp = hex(j, "tsp");
		m.tspMask = hex(j, "tspMask", 0xffffffff);
	}
	if (j.contains("tcw"))
	{
		m.tcw = hex(j, "tcw");
		m.tcwMask = hex(j, "tcwMask", 0xffffffff);
	}
	const std::string list = value<std::string>(j, "list", "");
	m.list = list == "opaque" ? RtPolyMatch::Opaque : list == "translucent" ? RtPolyMatch::Translucent : RtPolyMatch::Any;
	m.darkPacked = value(j, "darkPacked", false);
	m.dark = value(j, "dark", false);
	m.ball = value(j, "ball", false);
	return m;
}

RtMaterialDef material(const json& j)
{
	RtMaterialDef m;
	m.match = polyMatch(j);
	m.roughness = value(j, "roughness", m.roughness);
	m.specular = value(j, "specular", m.specular);
	m.reflect = value(j, "reflect", m.reflect);
	m.reflectRoughness = value(j, "reflectRoughness", m.reflectRoughness);
	m.emissive = value(j, "emissive", false);
	return m;
}

RtStageDef stage(const json& j)
{
	RtStageDef s;
	s.name = value<std::string>(j, "name", "");
	if (j.contains("ground"))
		s.ground = material(j["ground"]);
	if (j.contains("lighting"))
	{
		const json& g = j["lighting"];
		s.lighting.sky = vec3(g, "sky", s.lighting.sky);
		s.lighting.skyLevel = value(g, "skyLevel", s.lighting.skyLevel);
		s.lighting.sunColor = vec3(g, "sunColor", s.lighting.sunColor);
		s.lighting.exposure = value(g, "exposure", s.lighting.exposure);
		s.lighting.lineScale = value(g, "lineScale", s.lighting.lineScale);
		s.lighting.minDistance = value(g, "minDistance", s.lighting.minDistance);
		s.lighting.groundAlbedo = vec3(g, "groundAlbedo", s.lighting.groundAlbedo);
		s.lighting.relightVertices = value(g, "relightVertices", false);
		s.lighting.vertexFacing = value(g, "vertexFacing", s.lighting.vertexFacing);
		s.lighting.vertexMaxDistance = value(g, "vertexMaxDistance", s.lighting.vertexMaxDistance);
		if (g.contains("fog"))
		{
			const json& f = g["fog"];
			s.lighting.fogDensity = value(f, "density", s.lighting.fogDensity);
			s.lighting.fogScatter = value(f, "scatter", s.lighting.fogScatter);
			s.lighting.fogG = value(f, "g", s.lighting.fogG);
			s.lighting.fogMaxDistance = value(f, "maxDistance", s.lighting.fogMaxDistance);
		}
		if (g.contains("farFade"))
			s.lighting.farFade = { g["farFade"][0].get<float>(), g["farFade"][1].get<float>() };
	}
	if (j.contains("materials"))
		for (const json& m : j["materials"])
			if (s.materials.size() < 14)
				s.materials.push_back(material(m));
	const std::string sun = value<std::string>(j, "sun", "game");
	s.sun = sun == "off" ? RtStageDef::Off : sun == "bodies" ? RtStageDef::Bodies : RtStageDef::Game;
	if (j.contains("lights"))
		for (const json& l : j["lights"])
		{
			RtLightDef d;
			const std::string type = value<std::string>(l, "type", "point");
			d.type = type == "directional" ? RtLightDef::Directional : type == "spot" ? RtLightDef::Spot : RtLightDef::Point;
			d.pos = vec3(l, "pos");
			d.mirror = mirror(l);
			d.baked = value(l, "baked", true);
			d.share = value(l, "share", 0.25f);
			d.radius = value(l, "radius", 7.5f);
			d.shadesGround = value(l, "shadesGround", true);
			d.shadesBodies = value(l, "shadesBodies", true);
			d.color = vec3(l, "color", d.color);
			d.intensity = value(l, "intensity", 1.f);
			if (l.contains("intensities") && l["intensities"].is_array() && l["intensities"].size() == 4)
				for (int k = 0; k < 4; k++)
					d.intensities[k] = l["intensities"][k].get<float>();
			d.hasAim = l.contains("aim");
			d.aim = vec3(l, "aim");
			d.inner = value(l, "inner", d.inner);
			d.outer = value(l, "outer", d.outer);
			s.lights.push_back(d);
		}
	if (j.contains("emitters"))
		for (const json& e : j["emitters"])
		{
			RtEmitterDef d;
			d.match = polyMatch(e);
			d.color = vec3(e, "color", { 1.f, 1.f, 1.f });
			d.intensity = value(e, "intensity", 1.f);
			d.reach = value(e, "reach", 60.f);
			s.emitters.push_back(d);
		}
	if (j.contains("lines"))
		for (const json& l : j["lines"])
		{
			RtLineLightDef d;
			if (l.contains("points"))
				for (const json& p : l["points"])
					d.points.push_back({ p[0].get<float>(), p[1].get<float>(), p[2].get<float>() });
			d.closed = value(l, "closed", false);
			d.color = vec3(l, "color", { 1.f, 1.f, 1.f });
			d.intensity = value(l, "intensity", 1.f);
			d.width = value(l, "width", 5.f);
			d.reach = value(l, "reach", 60.f);
			d.minDistance = value(l, "minDistance", 0.f);
			s.lines.push_back(d);
		}
	if (j.contains("drop"))
		for (const json& d : j["drop"])
			s.drop.push_back(polyMatch(d));
	if (j.contains("media"))
	{
		const json& m = j["media"];
		s.media.density = value(m, "density", 0.f);
		s.media.samples = value(m, "samples", 3);
		s.media.color = vec3(m, "color", { 1.f, 1.f, 1.f });
		s.media.core = value(m, "core", 4.f);
		s.media.nearStart = value(m, "nearStart", 50.f);
		if (m.contains("beamPolys"))
			for (const json& b : m["beamPolys"])
			{
				RtMediaDef::BeamPolys d;
				d.match = polyMatch(b);
				d.lampAtTop = value<std::string>(b, "lamp", "bottom") == "top";
				d.onlyOffCourt = value(b, "onlyOffCourt", false);
				d.minLength = value(b, "minLength", 50.f);
				d.intensity = value(b, "intensity", 1.f);
				d.color = vec3(b, "color", { 0.7f, 0.85f, 1.f });
				s.media.beamPolys.push_back(d);
			}
		if (m.contains("beams"))
			for (const json& b : m["beams"])
			{
				RtBeamDef d;
				d.from = vec3(b, "from");
				d.mirror = mirror(b);
				d.halfAngle = value(b, "halfAngle", 5.f);
				d.intensity = value(b, "intensity", 1.f);
				if (b.contains("color"))
					d.color = { b["color"][0].get<float>(), b["color"][1].get<float>(), b["color"][2].get<float>() };
				if (b.contains("aims"))
					for (const json& a : b["aims"])
						d.aims.push_back({ a[0].get<float>(), a[1].get<float>(), a[2].get<float>() });
				s.media.beams.push_back(d);
			}
	}
	return s;
}

std::unique_ptr<RtSceneDef> parse(const std::string& text, const std::string& origin)
{
	try {
		const json j = json::parse(text);
		auto scene = std::make_unique<RtSceneDef>();
		scene->game = value<std::string>(j, "game", "");
		scene->stageAddr = hex(j, "stageAddr");
		if (j.contains("stageDetect"))
			for (const json& d : j["stageDetect"])
				scene->stageDetect.push_back({ value(d, "stage", -1), polyMatch(d) });
		if (j.contains("render"))
		{
			const json& r = j["render"];
			scene->render.shadowRaysPerLight = value(r, "shadowRaysPerLight", 2);
			scene->render.bodyConeRadius = value(r, "bodyConeRadius", 0.25f);
			scene->render.bodyShadowStrength = value(r, "bodyShadowStrength", 0.6f);
			scene->render.keepBallShadow = value(r, "keepBallShadow", false);
		}
		if (j.contains("polygons"))
		{
			const json& p = j["polygons"];
			if (p.contains("net"))
				scene->net = polyMatch(p["net"]);
			if (p.contains("netTape"))
				scene->netTape = polyMatch(p["netTape"]);
			scene->bakedShadowsNeedUserClip = value(p, "bakedShadowsNeedUserClip", false);
			if (p.contains("alphaCasters"))
				for (const json& b : p["alphaCasters"])
					scene->alphaCasters.push_back(polyMatch(b));
			if (p.contains("bakedShadows"))
				for (const json& b : p["bakedShadows"])
					scene->bakedShadows.push_back(polyMatch(b));
		}
		if (j.contains("stages"))
			for (const auto& [key, s] : j["stages"].items())
			{
				if (key == "default")
					scene->defaultStage = stage(s);
				else
					scene->stages[atoi(key.c_str())] = stage(s);
			}
		INFO_LOG(RENDERER, "RT scene %s from %s: %zu stages", scene->game.c_str(), origin.c_str(), scene->stages.size());
		return scene;
	} catch (const std::exception& e) {
		WARN_LOG(RENDERER, "RT scene %s: %s", origin.c_str(), e.what());
		return nullptr;
	}
}

bool readFile(const std::string& path, std::string& text)
{
	FILE *f = fopen(path.c_str(), "rb");
	if (f == nullptr)
		return false;
	text.clear();
	char buf[4096];
	size_t n;
	while ((n = fread(buf, 1, sizeof(buf), f)) > 0)
		text.append(buf, n);
	fclose(f);
	return true;
}
}

const RtSceneDef *rt_scene(const std::string& game)
{
	static std::mutex mutex;
	static std::map<std::string, std::unique_ptr<RtSceneDef>> scenes;
	std::lock_guard<std::mutex> _(mutex);
	auto it = scenes.find(game);
	if (it != scenes.end())
		return it->second.get();
	// the first of: VNBA_RT_SCENE (if it is this game's), data/rt/<game>.json, the built-in one
	std::unique_ptr<RtSceneDef> scene;
	std::string text;
	const char *env = getenv("VNBA_RT_SCENE");
	if (env != nullptr && readFile(env, text))
		scene = parse(text, env);
	if ((scene == nullptr || scene->game != game) && readFile(get_readonly_data_path("rt/" + game + ".json"), text))
		scene = parse(text, "data/rt/" + game + ".json");
	if (scene == nullptr || scene->game != game)
	{
		size_t size;
		std::unique_ptr<u8[]> data = resource::load("rt/" + game + ".json", size);
		if (data != nullptr)
			scene = parse(std::string((const char *)data.get(), size), "resource rt/" + game + ".json");
	}
	if (scene != nullptr && scene->game != game)
		scene.reset();
	return (scenes[game] = std::move(scene)).get();
}
