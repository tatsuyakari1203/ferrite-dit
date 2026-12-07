# Windows 10/11 Native Build Script (MSVC 2022 + CUDA >= 12.8 Toolkit, CMake >= 3.22)
# Builds triple-arch sm_86 (Ampere) + sm_89 (Ada) + sm_120 (Blackwell):
#   - ferrite_dit.dll  (includes FLUX.2/3 engine + INT8/W6A8/W4A8/NVFP4 + Sage/Sol/Sparge + Qwen3 TE +
#                       zero-cuDNN Hann Tiled BF16 VAE enc/dec + Darkroom Post-FX/EXR + ConvRot LoRA folder)
#   - ferrite_dit_cli.exe (standalone zero-Python E2E DiT + VAE -> PNG/PPM CLI)
#   - test_fwht256.exe    (bit-exact FWHT-256 + memory bandwidth unit test)
param(
    [string]$Archs = "86;89;120",
    [string]$BuildDir = "build-win",
    [string]$Config = "Release",
    [int]$ExpectedExports = 132
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$CudaSrc  = Join-Path $RepoRoot "cuda"
$OutDir   = Join-Path $RepoRoot $BuildDir

cmake -S $CudaSrc -B $OutDir `
    -DCMAKE_CUDA_ARCHITECTURES="$Archs" `
    -DCMAKE_BUILD_TYPE=$Config

cmake --build $OutDir --config $Config --parallel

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

# Verify exported FDIT_API count when MSVC dumpbin is available in Developer PowerShell
$dumpbin = Get-Command dumpbin -ErrorAction SilentlyContinue
if ($dumpbin) {
    $dllPath = Join-Path $BinDir "ferrite_dit.dll"
    $exports = & dumpbin /nologo /exports $dllPath | Select-String -Pattern "\bfdit_[a-z0-9_]+\b"
    $count = ($exports | Measure-Object).Count
    Write-Host "Exported fdit_* C ABI symbols: $count (expected >= $ExpectedExports)"
    if ($count -lt $ExpectedExports) {
        throw "Export count mismatch: got $count, expected >= $ExpectedExports"
    }
} else {
    Write-Host "Note: dumpbin not in PATH; skipping DLL export count verification."
}
