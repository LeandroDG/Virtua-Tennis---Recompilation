# VIRTUA TENNIS - RECOMP : builder
# Generates the recompiled game code from YOUR Virtua Tennis / Virtua Tennis 2 ROMs and compiles it
# into vt_game.dll.
# Genera el código recompilado a partir de TUS ROMs de Virtua Tennis / Virtua Tennis 2 y lo compila
# en vt_game.dll.
#
# Nothing derived from the games is distributed: this runs on your PC with your own files.
# No se distribuye nada derivado de los juegos: todo se hace en tu PC con tus propios archivos.

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$builder = $PSScriptRoot
$root = Split-Path -Parent $builder
$exe = Join-Path $root 'VirtuaTennis-Recompiled.exe'
$toolsDir = Join-Path $builder 'tools'
$tcName = 'llvm-mingw-20251104-ucrt-x86_64'
$tcUrl = "https://github.com/mstorsjo/llvm-mingw/releases/download/20251104/$tcName.zip"
$tcSha256 = '171b298f46fa4b5653dc7b01cc5e709caca645991be8e1b0724466c4a282a1ac'
$genDir = Join-Path $builder 'gen'
$objDir = Join-Path $builder 'obj'
$dataDir = Join-Path $root 'data'

function Say($es, $en) { Write-Host ""; Write-Host "== $es" -ForegroundColor Cyan; Write-Host "   $en" -ForegroundColor DarkCyan }
function Fail($es, $en) { Write-Host ""; Write-Host "ERROR: $es" -ForegroundColor Red; Write-Host "       $en" -ForegroundColor Red; exit 1 }

Say 'VIRTUA TENNIS - RECOMP: construcción del código de los juegos' 'VIRTUA TENNIS - RECOMP: building the game code'

# 1. ROMs (one or both games)
$games = @()
foreach ($id in @('vtennis', 'vtenis2c')) {
	if ((Test-Path (Join-Path $root "roms\$id.zip")) -or (Test-Path (Join-Path $root "$id.zip"))) { $games += $id }
}
if ($games.Count -eq 0) {
	Fail "No se encuentra ningún juego. Copia vtennis.zip y/o vtenis2c.zip en la carpeta 'roms'." "No game found. Copy vtennis.zip and/or vtenis2c.zip to the 'roms' folder."
}
if (-not (Test-Path $exe)) { Fail "No se encuentra $exe" "$exe not found" }
Write-Host "   $($games -join ', ')"

# 2. Compiler (llvm-mingw, free, ~180 MB, only once)
$tcBin = Join-Path $toolsDir "$tcName\bin"
if (-not (Test-Path (Join-Path $tcBin 'x86_64-w64-mingw32-clang++.exe'))) {
	Say "Descargando el compilador llvm-mingw (180 MB, sólo la primera vez)..." "Downloading the llvm-mingw compiler (180 MB, first time only)..."
	New-Item -ItemType Directory -Force -Path $toolsDir | Out-Null
	$zip = Join-Path $toolsDir "$tcName.zip"
	Invoke-WebRequest -Uri $tcUrl -OutFile $zip -UseBasicParsing
	$hash = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower()
	if ($hash -ne $tcSha256) { Remove-Item $zip; Fail "El archivo descargado no es correcto (SHA-256)." "Downloaded file is corrupt (SHA-256 mismatch)." }
	Say "Descomprimiendo..." "Extracting..."
	$tar = Get-Command tar.exe -ErrorAction SilentlyContinue
	if ($tar) { & tar.exe -xf $zip -C $toolsDir } else { Expand-Archive -Path $zip -DestinationPath $toolsDir -Force }
	Remove-Item $zip
}
$env:PATH = "$tcBin;$env:PATH"

# 3. Generate C++ from each ROM (runs the game up to its entry point and decodes its code)
if (Test-Path $genDir) { Remove-Item -Recurse -Force $genDir }
New-Item -ItemType Directory -Force -Path $genDir | Out-Null
$dumps = @()
foreach ($id in $games) {
	Say "Generando el código C++ a partir de $id.zip..." "Generating C++ code from $id.zip..."
	# relative to the game folder (the executable runs there): avoids problems with non-ASCII paths
	$env:VNBA_AOT = '1'
	$env:VNBA_START_GAME = $id
	$env:VNBA_AOT_DUMP = "builder\gen\dump_$id.cpp"
	$env:VNBA_AOT_STATIC = "builder\seeds_$id.txt"
	$env:VNBA_AOT_STATIC_PTR = '1'
	$env:VNBA_AOT_STATIC_SZ1 = '1'
	$env:VNBA_AOT_STATIC_FUNCS = '1'
	$p = Start-Process -FilePath $exe -WorkingDirectory $root -PassThru -Wait
	Remove-Item Env:VNBA_AOT, Env:VNBA_START_GAME, Env:VNBA_AOT_DUMP, Env:VNBA_AOT_STATIC, Env:VNBA_AOT_STATIC_PTR, Env:VNBA_AOT_STATIC_SZ1, Env:VNBA_AOT_STATIC_FUNCS
	$dump = Join-Path $genDir "dump_$id.cpp"
	if (-not (Test-Path $dump) -or (Get-Item $dump).Length -lt 1000000) {
		Fail "La generación de $id ha fallado (código $($p.ExitCode)). La primera vez hace falta la BIOS naomi.zip en la carpeta 'data'." "Generation of $id failed (code $($p.ExitCode)). The first time, the NAOMI BIOS naomi.zip is needed in the 'data' folder."
	}
	$dumps += "builder\gen\dump_$id.cpp"
}
Say "Preparando las fuentes..." "Preparing the sources..."
$env:VNBA_SPLIT = 'builder\gen'
$env:VNBA_SPLIT_INPUTS = ($dumps -join ';')
$p = Start-Process -FilePath $exe -WorkingDirectory $root -PassThru -Wait
Remove-Item Env:VNBA_SPLIT, Env:VNBA_SPLIT_INPUTS
if (-not (Test-Path (Join-Path $genDir 'aot_gen_table.cpp'))) { Fail "No se han podido preparar las fuentes (código $($p.ExitCode))." "Could not prepare the sources (code $($p.ExitCode))." }
Remove-Item (Join-Path $genDir 'dump_*.cpp') -ErrorAction SilentlyContinue

# 4. Compile
$jobs = [Math]::Max(1, [int]$env:NUMBER_OF_PROCESSORS)
Say "Compilando (puede tardar de 5 a 25 minutos, $jobs núcleos)..." "Compiling (5 to 25 minutes, $jobs cores)..."
if (Test-Path $objDir) { Remove-Item -Recurse -Force $objDir }
New-Item -ItemType Directory -Force -Path $objDir | Out-Null
Push-Location $builder
try {
	& mingw32-make.exe "-j$jobs" --no-print-directory
	if ($LASTEXITCODE -ne 0) { Fail "Error de compilación." "Compilation error." }
} finally { Pop-Location }

# 5. Remember which games are in the module, clean up the generated sources (derived from the games)
New-Item -ItemType Directory -Force -Path $dataDir | Out-Null
Set-Content -Path (Join-Path $dataDir 'vt_games.txt') -Value $games -Encoding ascii
Remove-Item -Recurse -Force $genDir, $objDir

# 6. HD texture packs, built from your own ROMs, with nothing to install by hand.
#    Python with torch: a Python that already has it is used (VT_PYTHON = its python.exe or folder, else the
#    one on PATH or any the py launcher lists; missing small packages go to builder\tools\pyextra-*, on
#    PYTHONPATH); when none can use the GPU, a private one for this PC's graphics
#    card is set up once in builder\tools by uv: NVIDIA -> CUDA, AMD RX 9000 / RX 7900 / Ryzen AI -> ROCm,
#    Intel Arc -> XPU, anything else -> CPU. Models go to builder\models: 4x-UltraSharpV2 on a GPU, the faster
#    4x-UltraSharpV2_Lite on the CPU, CodeFormer for the player faces (files already there are used as they
#    are). uv, torch, the packages and the models are pinned (single files by SHA-256); any failure skips the
#    step and the game works the same. VT_NO_HD=1 skips it.
$texTools = Join-Path $builder 'textures'
$modelsDir = Join-Path $builder 'models'
$ErrorActionPreference = 'Continue'   # Python writes warnings to stderr: not an error here
function Get-Pinned($url, $out, $sha) {
	# download once, keep only a file with the expected SHA-256
	if ((Test-Path $out) -and ((Get-FileHash -Algorithm SHA256 $out).Hash.ToLower() -eq $sha)) { return $true }
	New-Item -ItemType Directory -Force -Path (Split-Path -Parent $out) | Out-Null
	try { Invoke-WebRequest -Uri $url -OutFile "$out.part" -UseBasicParsing } catch { Write-Host "   $url : $_" -ForegroundColor Yellow; return $false }
	if ((Get-FileHash -Algorithm SHA256 "$out.part").Hash.ToLower() -ne $sha) { Remove-Item "$out.part"; Write-Host "   $url : SHA-256" -ForegroundColor Yellow; return $false }
	Move-Item -Force "$out.part" $out
	return $true
}
function Probe-Python($cmd, $extra) {
	# -> @{ cmd; device (cuda/xpu/cpu/none); missing (pip requirements); extra } or $null when it does not run.
	# $extra: a folder of added packages, put on PYTHONPATH for this probe
	$old = $env:PYTHONPATH
	if ($extra) { $env:PYTHONPATH = $extra }
	try { $o = @(& $cmd[0] @($cmd | Select-Object -Skip 1) (Join-Path $texTools 'hdprobe.py') 2>$null) } catch { $o = @() }
	$env:PYTHONPATH = $old
	$line = @($o | Where-Object { "$_" -like 'HDPROBE|*' }) | Select-Object -Last 1
	if (-not $line) { return $null }
	$f = "$line".Split('|')
	return @{ cmd = $cmd; device = $f[1]; missing = @($f[2].Trim() -split ' ' | Where-Object { $_ }); extra = $extra }
}
$py = $null; $model = $null; $faceModel = $null
if ((Test-Path (Join-Path $texTools 'build_pack.py')) -and -not $env:VT_NO_HD) {
	$uv = Join-Path $toolsDir 'uv\uv.exe'
	$env:UV_PYTHON_INSTALL_DIR = Join-Path $toolsDir 'python'
	$env:UV_CACHE_DIR = Join-Path $toolsDir 'uv-cache'
	function Get-Uv {
		if (Test-Path $uv) { return $true }
		$zip = Join-Path $toolsDir 'uv-0.13.7.zip'
		if (-not (Get-Pinned 'https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-pc-windows-msvc.zip' $zip '0cdc5b38fe5a8168ed6a25814f5ba43c21d313dd3187314fccb37b7cec46e021')) { return $false }
		Expand-Archive -Path $zip -DestinationPath (Join-Path $toolsDir 'uv') -Force; Remove-Item $zip
		return (Test-Path $uv)
	}
	# graphics card -> which torch build can use it
	$names = ((Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue).Name) -join '; '
	$kind = if ($names -match 'NVIDIA') { 'nvidia' }
		elseif ($names -match 'Radeon.*(RX 9070|RX 9060|RX 7900|AI PRO R9700|PRO W7900|8060S|8050S|8040S|890M|880M)') { 'amd' }
		elseif ($names -match 'Intel.*Arc') { 'intel' } else { 'cpu' }
	$envDir = Join-Path $toolsDir 'pyenv'
	$envPy = Join-Path $envDir 'Scripts\python.exe'
	# 1) a Python that already has torch: VT_PYTHON, the private one from an earlier run, PATH, py launcher
	$cands = @()
	if ($env:VT_PYTHON) {
		foreach ($p in @($env:VT_PYTHON, (Join-Path $env:VT_PYTHON 'python.exe'), (Join-Path $env:VT_PYTHON 'Scripts\python.exe'))) {
			if (Test-Path $p -PathType Leaf) { $cands += , @($p); break }
		}
	}
	if (Test-Path $envPy) { $cands += , @($envPy) }
	if (Get-Command python -ErrorAction SilentlyContinue) { $cands += , @('python') }
	if (Get-Command py -ErrorAction SilentlyContinue) {
		foreach ($l in @(& py -0p 2>$null)) { if ($l -match '([A-Za-z]:\\.*python\.exe)\s*$') { $cands += , @($Matches[1]) } }
	}
	$found = $null
	foreach ($c in $cands) {
		$r = Probe-Python $c
		if (-not $r -or $r.device -eq 'none') { continue }
		# a CPU torch is only worth it on a PC without a usable card, or when it is our own env (set up before for
		# this card, and torch could not use it: no point in downloading it again)
		$cpuOk = ($kind -eq 'cpu') -or ($c[0] -eq $envPy)
		if ($r.device -eq 'cpu' -and (-not $cpuOk -or $found)) { continue }   # one CPU fallback is enough
		if ($r.missing.Count) {
			# torch works but small packages are missing: they go to builder\tools\pyextra-<id>, one folder per
			# Python, used through PYTHONPATH (that Python is left untouched; --no-deps never replaces its torch)
			$base = "$(& $c[0] @($c | Select-Object -Skip 1) -c 'import sys; print(sys.executable)' 2>$null)".Trim()
			if (-not $base) { continue }
			$id = -join ([Security.Cryptography.MD5]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($base.ToLower())) | Select-Object -First 4 | ForEach-Object { $_.ToString('x2') })
			$dir = Join-Path $toolsDir "pyextra-$id"
			$r2 = if (Test-Path $dir) { Probe-Python $c $dir } else { $null }
			if (-not ($r2 -and $r2.missing.Count -eq 0) -and (Get-Uv)) {
				& $uv pip install --quiet --no-deps --target $dir --python $base @($r.missing)
				if ($LASTEXITCODE -eq 0) { $r2 = Probe-Python $c $dir }
			}
			if (-not ($r2 -and $r2.missing.Count -eq 0 -and $r2.device -ne 'none')) { continue }
			$r = $r2
		}
		if ($r.device -ne 'cpu') { $found = $r; break }   # a GPU one: take it
		if (-not $found) { $found = $r }
	}
	if ($found) { $py = $found.cmd; $device = $found.device; if ($found.extra) { $env:PYTHONPATH = $found.extra } }
	else {
		# 2) none: set up the private one for this graphics card
		$what = @{ nvidia = @('PyTorch con CUDA (NVIDIA)', 'PyTorch with CUDA (NVIDIA)', '~3 GB'); amd = @('PyTorch con ROCm (AMD)', 'PyTorch with ROCm (AMD)', '~4 GB')
			intel = @('PyTorch con XPU (Intel Arc)', 'PyTorch with XPU (Intel Arc)', '~3 GB'); cpu = @('PyTorch para CPU (sin placa compatible: más lento)', 'PyTorch for the CPU (no supported graphics card: slower)', '~300 MB') }[$kind]
		Say "Texturas HD: se va a descargar $($what[0]), $($what[2]), en builder\tools (sólo la primera vez). Para usar un Python que ya tenga torch: VT_PYTHON=<carpeta>. Para saltear este paso: VT_NO_HD=1." `
			"HD textures: downloading $($what[1]), $($what[2]), into builder\tools (first time only). To use a Python that already has torch: VT_PYTHON=<folder>. To skip this step: VT_NO_HD=1."
		if (Get-Uv) {
			& $uv venv --quiet --allow-existing --python 3.12 $envDir
			if ($LASTEXITCODE -eq 0) {
				if ($kind -eq 'amd') {
					# AMD's own Windows wheels (Windows 11, Adrenalin 26.2.2 or newer)
					$r7 = 'https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1'
					& $uv pip install --quiet --python $envPy "$r7/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl" "$r7/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl" "$r7/rocm-7.2.1.tar.gz"
					if ($LASTEXITCODE -eq 0) { & $uv pip install --quiet --python $envPy "$r7/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl" "$r7/torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl" }
				} else {
					$idx = @{ nvidia = @('torch==2.11.0', 'cu128'); intel = @('torch==2.15.0', 'xpu'); cpu = @('torch==2.15.0', 'cpu') }[$kind]
					& $uv pip install --quiet --python $envPy $idx[0] torchvision --index-url "https://download.pytorch.org/whl/$($idx[1])"
				}
			}
			if ($LASTEXITCODE -eq 0) { & $uv pip install --quiet --python $envPy spandrel==0.4.1 spandrel_extra_arches==0.2.0 safetensors==0.8.0 einops==0.8.2 numpy==2.5.4 pillow==13.0.0 scipy==1.18.1 xxhash==4.1.0 opencv-python-headless==5.1.0.95 }
			if ($LASTEXITCODE -eq 0) { $r = Probe-Python @($envPy); if ($r -and -not $r.missing.Count) { $py = @($envPy); $device = $r.device } }
		}
	}
	Remove-Item -Recurse -Force $env:UV_CACHE_DIR -ErrorAction SilentlyContinue   # installed: the cache is just a second copy
	if ($py) {
		if ($device -eq 'cpu') { Write-Host "   Texturas HD en CPU: va a tardar bastante. / HD textures on the CPU: this takes a while." -ForegroundColor Yellow }
		# models: the full one on a GPU, the Lite one on the CPU
		$hf = 'https://huggingface.co/Kim2091/UltraSharpV2/resolve/main'
		$full = Join-Path $modelsDir '4x-UltraSharpV2.safetensors'
		$lite = Join-Path $modelsDir '4x-UltraSharpV2_Lite.safetensors'
		if ($device -ne 'cpu' -and (Test-Path $full)) { $model = $full }
		elseif (Test-Path $lite) { $model = $lite }
		elseif (Test-Path $full) { $model = $full }
		else {
			Say "Descargando el modelo de escalado de texturas (sólo la primera vez)..." "Downloading the texture upscale model (first time only)..."
			if ($device -ne 'cpu') { if (Get-Pinned "$hf/4x-UltraSharpV2.safetensors" $full '2b5db674aa8f3864a696dccd1d07d7cc0500fbf220f35044cd30eee9a7f971a7') { $model = $full } }
			elseif (Get-Pinned "$hf/4x-UltraSharpV2_Lite.safetensors" $lite '7a330ef6b7c632477d311ac03499c91c350e35c5986d4a6c295f0628cb871a09') { $model = $lite }
		}
		$faceModel = Join-Path $modelsDir 'codeformer.pth'
		if (-not (Test-Path $faceModel) -and -not (Get-Pinned 'https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth' $faceModel '1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7')) { $faceModel = $null }
	}
}
if ($model -and $py) {
	$anyOk = $false
	foreach ($id in $games) {
		$romZip = if (Test-Path (Join-Path $root "roms\$id.zip")) { Join-Path $root "roms\$id.zip" } else { Join-Path $root "$id.zip" }
		Say "Generando texturas HD de $id (GPU: ~20 min, CPU: varias horas)..." "Building HD textures for $id (GPU: ~20 min, CPU: several hours)..."
		$pyArgs = @((Join-Path $texTools 'build_pack.py'), $romZip, '--data', $dataDir, '--model', $model, '--work', (Join-Path $builder "textures_work\$id"))
		if ($faceModel) { $pyArgs += @('--face-model', $faceModel) }
		$ok = $false
		try { & $py[0] @(@($py | Select-Object -Skip 1) + $pyArgs); $ok = ($LASTEXITCODE -eq 0) } catch { Write-Host "   $_" -ForegroundColor Yellow }
		if ($ok) { $anyOk = $true }
		if (-not $ok) { Write-Host "   Texturas HD de ${id}: fallaron, el juego funciona igual. / HD textures for ${id}: failed, the game works anyway." -ForegroundColor Yellow }
	}
	if ($anyOk) {
		# turn on Custom Textures in emu.cfg (next to the exe; [config] section), preload stays as it is
		$cfg = Join-Path $root 'emu.cfg'
		$lines = if (Test-Path $cfg) { [IO.File]::ReadAllLines($cfg) } else { @() }
		$out = New-Object System.Collections.Generic.List[string]
		$sec = ''; $done = $false
		foreach ($l in $lines) {
			if ($l -match '^\[') {
				if ($sec -eq 'config' -and -not $done) { $out.Add('rend.CustomTextures = yes'); $done = $true }
				$sec = if ($l.Trim() -eq '[config]') { 'config' } else { '' }
			} elseif ($sec -eq 'config' -and $l -match '^\s*rend\.CustomTextures\s*=') {
				if (-not $done) { $out.Add('rend.CustomTextures = yes'); $done = $true }
				continue
			}
			$out.Add($l)
		}
		if (-not $done) { if ($sec -ne 'config') { $out.Add('[config]') }; $out.Add('rend.CustomTextures = yes') }
		[IO.File]::WriteAllLines($cfg, $out, (New-Object System.Text.UTF8Encoding $false))
		Write-Host "   Texturas HD activadas (F10 las alterna). / HD textures turned on (F10 toggles them)." -ForegroundColor DarkCyan
	}
} elseif ((Test-Path $texTools) -and -not $env:VT_NO_HD) {
	Write-Host ""
	Write-Host "   Texturas HD: no se pudo preparar lo necesario (¿conexión a internet?); el juego funciona igual. Vuelve a ejecutar el builder para reintentar." -ForegroundColor DarkGray
	Write-Host "   HD textures: could not set up what they need (internet connection?); the game works the same. Run the builder again to retry." -ForegroundColor DarkGray
}
Say "¡Listo! Ya puedes ejecutar VirtuaTennis-Recompiled.exe" "Done! You can now run VirtuaTennis-Recompiled.exe"
