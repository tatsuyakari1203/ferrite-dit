# Windows 10/11 Native Build Script (MSVC 2022 + CUDA 12.8+/13.x Toolkit, CMake >= 3.22)
# Builds triple-arch sm_86 (Ampere) + sm_89 (Ada) + sm_120 (Blackwell):
#   - ferrite_dit.dll  (includes FLUX.2/3 engine + INT8/W6A8/W4A8/NVFP4 + Sage/Sol/Sparge + Qwen3 TE +
#                       zero-cuDNN Hann Tiled BF16 VAE enc/dec + Darkroom Post-FX/EXR + ConvRot LoRA folder +
#                       async pinned-ring streaming + CudaGraph + FBC)
#   - ferrite_dit_cli.exe (standalone zero-Python E2E DiT + VAE -> PNG/PPM CLI)
#   - test_fwht256.exe    (bit-exact FWHT-256 + memory bandwidth unit test)
param(
    [string]$Archs = "86;89;120",
    [string]$BuildDir = "build-win",
    [string]$Config = "Release",
    [string]$Generator = "",
    [string]$CudaVersion = "",
    # Verified exact FDIT_API export count from libferrite_dit.so (nm -g --defined-only,
    # TOTAL_T == FDIT_T == 402 after wiring Wave-19..24 + FD-Q21 W1..W7 engines + Wave FD-W25e
    # fdit_skin_blotch_v8_* (2) and fdit_roi_chain_lock_* / fdit_roi_protect_mask_f32 (3) plus
    # Wave FD-W25g fdit_lens_match_default_config / fdit_lens_match_apply_rgb_f32 (2) and
    # Wave FD-W31f fdit_u8_to_f32_div255 / fdit_f32_to_u8_rint_clip / fdit_u8_mask_gt0_to_f32 (3),
    # Wave FD-W33a fdit_qwen3vl_te_encode_multilayer_f32 (1), Wave FD-W33b the 12 fdit_ideogram46_*
    # exports, and Wave FD-W33c fdit_flux2_vae_decode_raw32_hann_rgb8 (1); 0 leaked globals).
    [int]$ExpectedExports = 402
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$CudaSrc  = Join-Path $RepoRoot "cuda"
$OutDir   = if ([System.IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $RepoRoot $BuildDir }

# Auto-discover VS 2022 Build Tools / IDE (for cmake.exe & dumpbin.exe when run outside Developer PowerShell)
$vsWhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$vsRoot = $null
if (Test-Path $vsWhere) {
    $vsRoot = & $vsWhere -latest -products * -version "[17.0,19.0)" -property installationPath 2>$null
    if (-not $vsRoot) {
        $vsRoot = & $vsWhere -latest -products * -property installationPath 2>$null
    }
}

$cmakeCmd = Get-Command cmake -ErrorAction SilentlyContinue
if (-not $cmakeCmd -and $vsRoot) {
    $vsCmake = Join-Path $vsRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    if (Test-Path $vsCmake) {
        $env:PATH = "$(Split-Path -Parent $vsCmake);$env:PATH"
        $cmakeCmd = Get-Command cmake -ErrorAction SilentlyContinue
    }
}
if (-not $cmakeCmd) {
    throw "cmake.exe not found in PATH or Visual Studio installation. Install CMake >= 3.22 or run from VS 2022 Developer PowerShell."
}

# Auto-select CUDA Toolkit (preferring requested -CudaVersion, else newest >= 12.8 when sm_120 is requested)
$cudaRoot = Join-Path $env:ProgramFiles "NVIDIA GPU Computing Toolkit\CUDA"
$selectedCudaDir = $null
$selectedCudaVer = $null

if ($CudaVersion) {
    $cand = Join-Path $cudaRoot "v$($CudaVersion.TrimStart('v','V'))"
    if (-not (Test-Path (Join-Path $cand "bin\nvcc.exe"))) {
        throw "Requested CUDA version $CudaVersion not found at $cand"
    }
    $selectedCudaDir = $cand
    $selectedCudaVer = $CudaVersion.TrimStart('v', 'V')
} elseif (Test-Path $cudaRoot) {
    $toolkits = Get-ChildItem $cudaRoot -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^v(\d+)\.(\d+)$' -and (Test-Path (Join-Path $_.FullName "bin\nvcc.exe")) } |
        Sort-Object { [version]($_.Name.Substring(1)) } -Descending
    $need128 = ($Archs -match '(^|;)120($|;)')
    if ($toolkits) {
        $best = $toolkits | Select-Object -First 1
        $bestVer = [version]($best.Name.Substring(1))
        $curOk = $false
        if ($env:CUDA_PATH -and (Test-Path (Join-Path $env:CUDA_PATH "bin\nvcc.exe"))) {
            $curName = Split-Path -Leaf $env:CUDA_PATH
            if ($curName -match '^v(\d+)\.(\d+)$') {
                $curVer = [version]($curName.Substring(1))
                if (-not $need128 -or $curVer -ge [version]"12.8") {
                    $selectedCudaDir = $env:CUDA_PATH
                    $selectedCudaVer = $curName.Substring(1)
                    $curOk = $true
                }
            }
        }
        if (-not $curOk) {
            if ($need128 -and $bestVer -lt [version]"12.8") {
                throw "Architecture sm_120 requires CUDA Toolkit >= 12.8, but newest installed is v$bestVer. Pass -Archs `"86`" for Ampere-only builds."
            }
            $selectedCudaDir = $best.FullName
            $selectedCudaVer = $best.Name.Substring(1)
        }
    }
}

if ($selectedCudaDir) {
    $env:CUDA_PATH = $selectedCudaDir
    $env:PATH = "$(Join-Path $selectedCudaDir 'bin');$env:PATH"
    Write-Host "Using CUDA Toolkit v${selectedCudaVer} at ${selectedCudaDir}"
}

$cmakeArgs = @(
    "-S", $CudaSrc,
    "-B", $OutDir,
    "-DCMAKE_CUDA_ARCHITECTURES=$Archs"
)
if ($Generator) {
    $cmakeArgs += @("-G", $Generator)
}
$isMultiConfig = (-not $Generator) -or ($Generator -match 'Visual Studio|Multi-Config')
if (-not $isMultiConfig) {
    $cmakeArgs += "-DCMAKE_BUILD_TYPE=$Config"
} elseif ($selectedCudaVer) {
    # Pin VS MSBuild CUDA toolset so older CUDA versions on PATH cannot hijack the build
    $cmakeArgs += @("-T", "cuda=$selectedCudaVer")
}

& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) {
    throw "CMake configure failed with exit code $LASTEXITCODE"
}

& cmake --build $OutDir --config $Config --parallel
if ($LASTEXITCODE -ne 0) {
    throw "CMake build failed with exit code $LASTEXITCODE"
}

$BinDir = Join-Path $OutDir "bin\$Config"
if (-not (Test-Path $BinDir)) {
    $BinDir = Join-Path $OutDir "bin"
}

$Required = @("ferrite_dit.dll", "ferrite_dit_cli.exe", "test_fwht256.exe")
foreach ($f in $Required) {
    $p = Join-Path $BinDir $f
    if (-not (Test-Path $p)) {
        throw "Missing expected build artifact: $p"
    }
}

Write-Host "Built successfully in ${BinDir}:"
Get-ChildItem $BinDir | Where-Object { $Required -contains $_.Name } | Format-Table Name, Length

# Verify exact exported FDIT_API count via MSVC dumpbin (auto-located if not on PATH)
$dumpbin = Get-Command dumpbin -ErrorAction SilentlyContinue
if (-not $dumpbin -and $vsRoot) {
    $foundDb = Get-ChildItem (Join-Path $vsRoot "VC\Tools\MSVC") -Recurse -Filter "dumpbin.exe" -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -match 'Hostx64\\x64\\dumpbin\.exe$' } |
        Sort-Object FullName -Descending |
        Select-Object -First 1
    if ($foundDb) { $dumpbin = $foundDb.FullName }
}
if ($dumpbin) {
    $dllPath = Join-Path $BinDir "ferrite_dit.dll"
    $rawExports = & $dumpbin /nologo /exports $dllPath
    $fditExports = $rawExports | Select-String -Pattern "\bfdit_[a-z0-9_]+\b"
    $count = ($fditExports | Measure-Object).Count
    $totalLine = $rawExports | Select-String -Pattern "^\s*(\d+)\s+number of functions" | Select-Object -First 1
    $totalCount = if ($totalLine) { [int]$totalLine.Matches[0].Groups[1].Value } else { $count }
    Write-Host "Exported C ABI symbols: $count fdit_* / $totalCount total (expected exact $ExpectedExports)"
    if ($count -ne $ExpectedExports -or $totalCount -ne $ExpectedExports) {
        throw "Export count mismatch: got $count fdit_* ($totalCount total), expected exact $ExpectedExports"
    }
} else {
    Write-Host "Note: dumpbin not found; skipping DLL export count verification."
}
