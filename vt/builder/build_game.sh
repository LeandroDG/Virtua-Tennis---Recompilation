#!/bin/bash
# VIRTUA TENNIS - RECOMP : builder (Linux / SteamOS)
# Generates the recompiled game code from YOUR Virtua Tennis / Virtua Tennis 2 ROMs and compiles it
# into libvt_game.so.
# Genera el código recompilado a partir de TUS ROMs y lo compila en libvt_game.so.
#
# Nothing has to be installed: if the system has no C++ compiler (SteamOS, for example) a portable
# one (Zig, ~45 MB) is downloaded once into builder/tools. No root/sudo needed.
# No hace falta instalar nada: si el sistema no tiene compilador de C++ (por ejemplo SteamOS) se
# descarga una vez uno portátil (Zig, ~45 MB) en builder/tools. No hace falta root/sudo.
#
#   ./build_game.sh                 generate + compile
#   ./build_game.sh --compile-only  compile the sources already in builder/gen (testing)
# Env: CXX=<compiler> forces a compiler; VNBA_USE_ZIG=1 forces the portable compiler.
set -e
cd "$(dirname "$(readlink -f "$0")")"
say() { printf '\n\033[36m== %s\033[0m\n   %s\n' "$1" "$2"; }
fail() { printf '\n\033[31mERROR: %s\n       %s\033[0m\n' "$1" "$2"; pause_exit 1; }
pause_exit() {
	# When started by double-click there is no terminal to read the message: wait for a key.
	if [ -t 0 ] && [ -z "$VNBA_NO_PAUSE" ]; then read -r -p "Pulsa Enter / Press Enter " _ || true; fi
	exit "$1"
}

ZIG_VER=0.13.0
ZIG_NAME="zig-linux-x86_64-$ZIG_VER"
ZIG_URL="https://ziglang.org/download/$ZIG_VER/$ZIG_NAME.tar.xz"
ZIG_SHA256=d45312e61ebcc48032b77bc4cf7fd6915c11fa16e4aad116b66c9468211230ea
ZIG_DIR="builder/tools/$ZIG_NAME"

COMPILE_ONLY=0
[ "$1" = "--compile-only" ] && COMPILE_ONLY=1

say "VIRTUA TENNIS - RECOMP: construcción del código de los juegos" "VIRTUA TENNIS - RECOMP: building the game code"
[ "$(uname -m)" = "x86_64" ] || fail "Sólo x86_64." "x86_64 only."

# ---------------------------------------------------------------- compiler
download() {	# url file
	if command -v curl >/dev/null; then curl -fL --retry 3 -o "$2" "$1"
	elif command -v wget >/dev/null; then wget -O "$2" "$1"
	else return 1; fi
}
get_zig() {
	if [ ! -x "$ZIG_DIR/zig" ]; then
		say "No hay compilador de C++: descargando Zig $ZIG_VER (una sola vez, ~45 MB)..." \
			"No C++ compiler found: downloading Zig $ZIG_VER (only once, ~45 MB)..."
		mkdir -p builder/tools
		local t="builder/tools/$ZIG_NAME.tar.xz"
		download "$ZIG_URL" "$t" || fail "No se pudo descargar $ZIG_URL (¿hay conexión a internet?)" \
			"Could not download $ZIG_URL (internet connection?)"
		local h; h=$(sha256sum "$t" | cut -d' ' -f1)
		if [ "$h" != "$ZIG_SHA256" ]; then rm -f "$t"; fail "El archivo descargado no es válido (sha256 $h)." \
			"The downloaded file is not valid (sha256 $h)."; fi
		tar -xJf "$t" -C builder/tools || fail "No se pudo descomprimir Zig." "Could not extract Zig."
		rm -f "$t"
	fi
	export ZIG_GLOBAL_CACHE_DIR="$PWD/builder/tools/zig-cache" ZIG_LOCAL_CACHE_DIR="$PWD/builder/tools/zig-cache"
	# glibc 2.28 baseline: the module then loads on any distribution from 2018 onwards
	CXXCMD=("$PWD/$ZIG_DIR/zig" c++ -target x86_64-linux-gnu.2.28)
	LINKFLAGS=(-shared -Wl,-Bsymbolic -Wl,-z,defs -s)
}
works() {	# test that the compiler really builds a shared library
	local d; d=$(mktemp -d)
	printf 'extern "C" int f(){return 1;}\n' > "$d/t.cpp"
	"$@" -fPIC -shared -o "$d/t.so" "$d/t.cpp" >/dev/null 2>&1; local r=$?
	rm -rf "$d"; return $r
}
if [ -n "$VNBA_USE_ZIG" ]; then get_zig
elif [ -n "$CXX" ]; then CXXCMD=($CXX); LINKFLAGS=(-shared -Wl,-Bsymbolic -Wl,--no-undefined -s)
elif command -v g++ >/dev/null && works g++; then CXXCMD=(g++); LINKFLAGS=(-shared -Wl,-Bsymbolic -Wl,--no-undefined -s)
elif command -v clang++ >/dev/null && works clang++; then CXXCMD=(clang++); LINKFLAGS=(-shared -Wl,-Bsymbolic -Wl,--no-undefined -s)
else get_zig
fi
works "${CXXCMD[@]}" || fail "El compilador no funciona: ${CXXCMD[*]}" "The compiler does not work: ${CXXCMD[*]}"

# ---------------------------------------------------------------- generate
if [ $COMPILE_ONLY = 0 ]; then
	games=()
	for id in vtennis vtenis2c; do
		{ [ -f "roms/$id.zip" ] || [ -f "$id.zip" ]; } && games+=("$id")
	done
	[ ${#games[@]} -gt 0 ] || fail "No se encuentra ningún juego. Copia vtennis.zip y/o vtenis2c.zip en la carpeta 'roms'." \
		"No game found. Copy vtennis.zip and/or vtenis2c.zip to the 'roms' folder."
	echo "   ${games[*]}"
	chmod +x VirtuaTennis-Recompiled 2>/dev/null || true
	rm -rf builder/gen builder/obj && mkdir -p builder/gen
	dumps=""
	for id in "${games[@]}"; do
		say "Generando el código C++ a partir de $id.zip..." "Generating C++ code from $id.zip..."
		VNBA_AOT=1 VNBA_START_GAME=$id VNBA_AOT_DUMP=builder/gen/dump_$id.cpp VNBA_AOT_STATIC=builder/seeds_$id.txt \
		VNBA_AOT_STATIC_PTR=1 VNBA_AOT_STATIC_SZ1=1 VNBA_AOT_STATIC_FUNCS=1 ./VirtuaTennis-Recompiled || true
		[ "$(stat -c %s builder/gen/dump_$id.cpp 2>/dev/null || echo 0)" -gt 1000000 ] || fail \
			"La generación de $id ha fallado. La primera vez hace falta la BIOS naomi.zip en la carpeta 'data'." \
			"Generation of $id failed. The first time, the NAOMI BIOS naomi.zip is needed in the 'data' folder."
		dumps="$dumps${dumps:+;}builder/gen/dump_$id.cpp"
	done
	say "Preparando las fuentes..." "Preparing the sources..."
	VNBA_SPLIT=builder/gen VNBA_SPLIT_INPUTS="$dumps" ./VirtuaTennis-Recompiled || true
	[ -f builder/gen/aot_gen_table.cpp ] || fail "No se han podido preparar las fuentes." "Could not prepare the sources."
	rm -f builder/gen/dump_*.cpp
fi
[ -f builder/gen/aot_gen_table.cpp ] || fail "No hay código generado en builder/gen." "No generated code in builder/gen."

# ---------------------------------------------------------------- compile (no make needed)
JOBS=$(nproc 2>/dev/null || echo 4)
say "Compilando con ${CXXCMD[0]##*/} ($JOBS núcleos, de 5 a 25 minutos)..." "Compiling with ${CXXCMD[0]##*/} ($JOBS cores, 5 to 25 minutes)..."
rm -rf builder/obj && mkdir -p builder/obj
CXXFLAGS=(-std=c++17 -O2 -fPIC -fno-strict-aliasing -fvisibility=hidden -w -DNDEBUG
	-Ibuilder/sdk/core -Ibuilder/sdk/core/deps -Ibuilder/sdk/core/deps/nowide/include)
export VNBA_CC_CMD
VNBA_CC_CMD=$(printf '%q ' "${CXXCMD[@]}" "${CXXFLAGS[@]}")
SRCS=(builder/gen/aot_gen_*.cpp builder/sdk/core/hw/sh4/aot/aot_dll_shim.cpp)
printf '%s\0' "${SRCS[@]}" | xargs -0 -n1 -P"$JOBS" bash -c '
	o="builder/obj/$(basename "${1%.cpp}").o"
	eval "$VNBA_CC_CMD -c \"\$1\" -o \"\$o\"" || { echo "FAILED: $1" >&2; exit 255; }
	echo "  ok  $(basename "$1")"' _ \
	|| fail "La compilación ha fallado (mira los mensajes de arriba)." "Compilation failed (see the messages above)."
"${CXXCMD[@]}" "${LINKFLAGS[@]}" -o libvt_game.so builder/obj/*.o -lm \
	|| fail "El enlazado ha fallado." "Linking failed."

if [ $COMPILE_ONLY = 0 ]; then
	mkdir -p data
	printf '%s\n' "${games[@]}" > data/vt_games.txt
fi
rm -rf builder/gen builder/obj	# generated sources contain code derived from the games
# HD texture packs built from your own ROMs, with nothing to install by hand.
# Python with torch: a Python that already has it is used (VT_PYTHON = its python or folder, else python3;
# missing small packages go to builder/tools/pyextra-*, on PYTHONPATH);
# when none can use the GPU, a private one for this PC's graphics card is set up once in builder/tools by uv:
# NVIDIA -> CUDA, AMD RX 7000 / RX 9000 -> ROCm, Intel Arc -> XPU, anything else (Steam Deck too) -> CPU.
# Models go to builder/models: 4x-UltraSharpV2 on a GPU, the faster 4x-UltraSharpV2_Lite on the CPU,
# CodeFormer for the player faces (files already there are used as they are). uv, torch, the packages and the models are
# pinned (single files by sha256); any failure skips the step and the game works the same. VT_NO_HD=1 skips it.
get_pinned() {	# url file sha256: download once, keep only a file with the expected hash
	[ -f "$2" ] && [ "$(sha256sum "$2" | cut -d' ' -f1)" = "$3" ] && return 0
	mkdir -p "$(dirname "$2")"
	download "$1" "$2.part" || { echo "   $1: download failed"; rm -f "$2.part"; return 1; }
	[ "$(sha256sum "$2.part" | cut -d' ' -f1)" = "$3" ] || { echo "   $1: sha256"; rm -f "$2.part"; return 1; }
	mv -f "$2.part" "$2"
}
probe() {	# python -> sets p_dev (cuda/xpu/cpu/none) and p_miss (missing pip requirements); fails if it does not run
	# optional 2nd argument: a folder of added packages, put on PYTHONPATH for this probe
	local o; o=$(PYTHONPATH="${2:-$PYTHONPATH}" "$1" builder/textures/hdprobe.py 2>/dev/null | grep '^HDPROBE|' | tail -n 1) || true
	[ -n "$o" ] || return 1
	o=${o#HDPROBE|}; p_dev=${o%%|*}; p_miss=${o#*|}
	[ -n "$p_dev" ]
}
get_uv() {
	[ -x builder/tools/uv/uv ] && return 0
	get_pinned https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz builder/tools/uv.tar.gz \
		c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 || return 1
	mkdir -p builder/tools/uv && tar -xzf builder/tools/uv.tar.gz -C builder/tools/uv --strip-components=1 && rm -f builder/tools/uv.tar.gz
}
if [ $COMPILE_ONLY = 0 ] && [ -f builder/textures/build_pack.py ] && [ -z "$VT_NO_HD" ]; then
	uv="$PWD/builder/tools/uv/uv"
	export UV_PYTHON_INSTALL_DIR="$PWD/builder/tools/python" UV_CACHE_DIR="$PWD/builder/tools/uv-cache"
	# graphics card -> which torch build can use it
	gpus=$( (lspci 2>/dev/null || true) | grep -iE 'vga|3d|display' || true)
	kind=cpu
	if command -v nvidia-smi >/dev/null || printf '%s' "$gpus" | grep -qi nvidia; then kind=nvidia
	elif printf '%s' "$gpus" | grep -qiE 'navi 3[123]|navi 4[48]|rx 7[0-9]00|rx 9[0-9]{3}'; then kind=amd
	elif printf '%s' "$gpus" | grep -qiE 'intel.*(arc|dg2|battlemage)'; then kind=intel; fi
	# 1) a Python that already has torch: VT_PYTHON, the private ones from an earlier run, python3
	cands=()
	if [ -n "$VT_PYTHON" ]; then
		for p in "$VT_PYTHON" "$VT_PYTHON/bin/python" "$VT_PYTHON/bin/python3"; do [ -f "$p" ] && [ -x "$p" ] && { cands+=("$p"); break; }; done
	fi
	envpy="$PWD/builder/tools/pyenv/bin/python"
	[ -x "$envpy" ] && cands+=("$envpy")
	command -v python3 >/dev/null && cands+=(python3)
	py=; dev=; extra=
	for c in "${cands[@]}"; do
		probe "$c" || continue
		[ "$p_dev" = none ] && continue
		# a CPU torch is only worth it on a PC without a usable card, or when it is our own env (set up before for
		# this card, and torch could not use it: no point in downloading it again)
		[ "$p_dev" = cpu ] && [ $kind != cpu ] && [ "$c" != "$envpy" ] && continue
		[ "$p_dev" = cpu ] && [ -n "$py" ] && continue	# one CPU fallback is enough
		x=
		if [ -n "$p_miss" ]; then
			# torch works but small packages are missing: they go to builder/tools/pyextra-<id>, one folder per
			# Python, used through PYTHONPATH (that Python is left untouched; --no-deps never replaces its torch)
			base=$("$c" -c 'import sys; print(sys.executable)' 2>/dev/null) || true
			[ -n "$base" ] || continue
			x="$PWD/builder/tools/pyextra-$(printf '%s' "$base" | md5sum | cut -c1-8)"
			miss="$p_miss"
			if ! { [ -d "$x" ] && probe "$c" "$x" && [ -z "$p_miss" ]; }; then
				{ get_uv && "$uv" pip install --quiet --no-deps --target "$x" --python "$base" $miss; } || continue
				{ probe "$c" "$x" && [ -z "$p_miss" ] && [ "$p_dev" != none ]; } || continue
			fi
		fi
		if [ "$p_dev" != cpu ]; then py="$c"; dev="$p_dev"; extra="$x"; break; fi
		[ -z "$py" ] && { py="$c"; dev="$p_dev"; extra="$x"; }
	done
	if [ -n "$extra" ]; then export PYTHONPATH="$extra"; fi
	if [ -z "$py" ]; then
		# 2) none: set up the private one for this graphics card
		case $kind in
			nvidia) what="PyTorch con CUDA (NVIDIA), ~3 GB|PyTorch with CUDA (NVIDIA), ~3 GB"; tv=torch==2.11.0; idx=cu128;;
			amd) what="PyTorch con ROCm (AMD), ~4 GB|PyTorch with ROCm (AMD), ~4 GB"; tv=torch==2.14.1; idx=rocm7.2;;
			intel) what="PyTorch con XPU (Intel Arc), ~3 GB|PyTorch with XPU (Intel Arc), ~3 GB"; tv=torch==2.15.0; idx=xpu;;
			*) what="PyTorch para CPU (sin placa compatible: más lento), ~300 MB|PyTorch for the CPU (no supported graphics card: slower), ~300 MB"; tv=torch==2.15.0; idx=cpu;;
		esac
		say "Texturas HD: se va a descargar ${what%%|*}, en builder/tools (sólo la primera vez). Para usar un Python que ya tenga torch: VT_PYTHON=<carpeta>. Para saltear este paso: VT_NO_HD=1." \
			"HD textures: downloading ${what##*|}, into builder/tools (first time only). To use a Python that already has torch: VT_PYTHON=<folder>. To skip this step: VT_NO_HD=1."
		if get_uv && "$uv" venv --quiet --allow-existing --python 3.12 builder/tools/pyenv \
				&& "$uv" pip install --quiet --python "$envpy" $tv torchvision --index-url https://download.pytorch.org/whl/$idx \
				&& "$uv" pip install --quiet --python "$envpy" spandrel==0.4.1 spandrel_extra_arches==0.2.0 safetensors==0.8.0 einops==0.8.2 numpy==2.5.4 pillow==13.0.0 scipy==1.18.1 xxhash==4.1.0 opencv-python-headless==5.1.0.95 \
				&& probe "$envpy" && [ -z "$p_miss" ]; then
			py="$envpy"; dev="$p_dev"
		fi
	fi
	rm -rf "$UV_CACHE_DIR" || true	# installed: the cache is just a second copy
	model=; face=()
	if [ -n "$py" ]; then
		[ "$dev" = cpu ] && echo "   Texturas HD en CPU: va a tardar bastante. / HD textures on the CPU: this takes a while."
		hf=https://huggingface.co/Kim2091/UltraSharpV2/resolve/main
		full=builder/models/4x-UltraSharpV2.safetensors; lite=builder/models/4x-UltraSharpV2_Lite.safetensors
		if [ "$dev" != cpu ] && [ -f $full ]; then model=$full
		elif [ -f $lite ]; then model=$lite
		elif [ -f $full ]; then model=$full
		else
			say "Descargando el modelo de escalado de texturas (sólo la primera vez)..." "Downloading the texture upscale model (first time only)..."
			if [ "$dev" != cpu ]; then
				get_pinned $hf/4x-UltraSharpV2.safetensors $full 2b5db674aa8f3864a696dccd1d07d7cc0500fbf220f35044cd30eee9a7f971a7 && model=$full
			else
				get_pinned $hf/4x-UltraSharpV2_Lite.safetensors $lite 7a330ef6b7c632477d311ac03499c91c350e35c5986d4a6c295f0628cb871a09 && model=$lite
			fi
		fi
		face=(--face-model builder/models/codeformer.pth)
		[ -f builder/models/codeformer.pth ] || get_pinned https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth \
			builder/models/codeformer.pth 1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7 || face=()
	fi
	if [ -n "$model" ] && [ -n "$py" ]; then
		any_ok=0
		for id in "${games[@]}"; do
			zip="roms/$id.zip"; [ -f "$zip" ] || zip="$id.zip"
			say "Generando texturas HD de $id (GPU: ~20 min, CPU: varias horas)..." "Building HD textures for $id (GPU: ~20 min, CPU: several hours)..."
			"$py" builder/textures/build_pack.py "$zip" --data data --model "$model" \
				--work "builder/textures_work/$id" "${face[@]}" \
				&& any_ok=1 \
				|| echo "   Texturas HD de $id: fallaron, el juego funciona igual. / HD textures for $id: failed, the game works anyway."
		done
		if [ $any_ok = 1 ]; then
			# turn on Custom Textures in emu.cfg (next to the executable; [config] section), preload stays as it is
			[ -f emu.cfg ] || : > emu.cfg || true
			if awk 'function put() { print "rend.CustomTextures = yes"; done = 1 }
				/^\[/ { if (sec == "config" && !done) put(); sec = ($0 ~ /^\[config\][ \t\r]*$/) ? "config" : ""; print; next }
				sec == "config" && /^[ \t]*rend\.CustomTextures[ \t]*=/ { if (!done) put(); next }
				{ print }
				END { if (!done) { if (sec != "config") print "[config]"; put() } }' emu.cfg > emu.cfg.tmp 2>/dev/null && mv emu.cfg.tmp emu.cfg; then
				echo "   Texturas HD activadas (F10 las alterna). / HD textures turned on (F10 toggles them)."
			else
				echo "   No se pudo escribir emu.cfg: activa Custom Textures en Video. / Could not write emu.cfg: turn on Custom Textures in Video."
			fi
		fi
	else
		echo "   Texturas HD: no se pudo preparar lo necesario (¿conexión a internet?); el juego funciona igual. Vuelve a ejecutar el builder para reintentar."
		echo "   HD textures: could not set up what they need (internet connection?); the game works the same. Run the builder again to retry."
	fi
fi
say "¡Listo! Ya puedes ejecutar ./VirtuaTennis.sh (o ./VirtuaTennis-Recompiled)" "Done! You can now run ./VirtuaTennis.sh (or ./VirtuaTennis-Recompiled)"
pause_exit 0
