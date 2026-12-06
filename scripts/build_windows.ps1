# Windows 10/11 Native Build Script (MSVC 2022 + CUDA 12.x/13.x Toolkit)
# Produces: build-win\bin\Release\ferrite_dit.dll, test_fwht256.exe, ferrite_dit_cli.exe
param(
    [string]$Archs = "86;120",
    [string]$BuildDir = "build-win",
    [string]$Config = "Release"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$CudaSrc  = Join-Path $RepoRoot "cuda"
$OutDir   = Join-Path $RepoRoot $BuildDir

cmake -S $CudaSrc -B $OutDir `
    -DCMAKE_CUDA_ARCHITECTURES="$Archs" `
    -DCMAKE_BUILD_TYPE=$Config

cmake --build $OutDir --config $Config --parallel

Write-Host "Built successfully:"
Get-ChildItem (Join-Path $OutDir "bin\$Config") -ErrorAction SilentlyContinue | Format-Table Name, Length
