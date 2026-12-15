# Wave FD-S3: One-Click Windows Ferrite Studio Installer Build Script.
# Builds the native Windows Studio end-to-end:
#   1) ferrite_dit.dll via scripts/build_windows.ps1 (triple-arch sm_86;89;120 by default)
#   2) stages ferrite_dit.dll into studio\src-tauri\resources\ AND studio\src-tauri\target\release\
#   3) validates node / npm / cargo / cargo tauri toolchain availability
#   4) npm ci && npm run build (Vite frontend -> studio\dist)
#   5) cargo tauri build --bundles <nsis,msi> (Windows NSIS + MSI installers)
#   6) prints the installer summary (paths + sizes)
# Usage examples:
#   powershell -ExecutionPolicy Bypass -File scripts\build_studio_windows.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\build_studio_windows.ps1 -Archs "86;89;120" -CudaVersion "" -Bundles "nsis,msi"
#   powershell -ExecutionPolicy Bypass -File scripts\build_studio_windows.ps1 -SkipDllBuild   # reuse existing ferrite_dit.dll
param(
    [string]$Archs = "86;89;120",
    [string]$CudaVersion = "",
    [switch]$SkipDllBuild,
    [string]$Bundles = "nsis,msi"
)

$ErrorActionPreference = "Stop"

$RepoRoot    = Split-Path -Parent $PSScriptRoot
$StudioDir   = Join-Path $RepoRoot "studio"
$SrcTauriDir = Join-Path $StudioDir "src-tauri"
$DllName     = "ferrite_dit.dll"

function Require-Command([string]$Name, [string]$Hint) {
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if (-not $cmd) { throw "$Name not found in PATH. $Hint" }
    return $cmd
}

Write-Host "=== Ferrite Studio Windows one-click build ==="
Write-Host "Repo root : $RepoRoot"
Write-Host "Archs     : $Archs"
Write-Host "Bundles   : $Bundles"

# ---------------------------------------------------------------------------
# 1) Build ferrite_dit.dll (unless -SkipDllBuild reuses an existing artifact)
# ---------------------------------------------------------------------------
$DllPath = $null
if (-not $SkipDllBuild) {
    Write-Host "`n--- Building ferrite_dit.dll via scripts\build_windows.ps1 ---"
    & (Join-Path $PSScriptRoot "build_windows.ps1") -Archs $Archs -CudaVersion $CudaVersion
} else {
    Write-Host "`n--- Skipping DLL build (-SkipDllBuild); locating existing ferrite_dit.dll ---"
}

# Locate the freshly built (or pre-existing) DLL: build-win\bin\Release first, then build-win\bin.
$BuildBinCandidates = @(
    (Join-Path $RepoRoot "build-win\bin\Release"),
    (Join-Path $RepoRoot "build-win\bin")
)
foreach ($cand in $BuildBinCandidates) {
    $p = Join-Path $cand $DllName
    if (Test-Path $p) { $DllPath = $p; break }
}
if (-not $DllPath) {
    throw "ferrite_dit.dll not found under build-win\bin (expected after build_windows.ps1). Re-run without -SkipDllBuild or build it first."
}
Write-Host "Using DLL: $DllPath"

# ---------------------------------------------------------------------------
# 2) Stage ferrite_dit.dll into Tauri resources + release target dir
# ---------------------------------------------------------------------------
$ResourcesDir = Join-Path $SrcTauriDir "resources"
New-Item -ItemType Directory -Force -Path $ResourcesDir | Out-Null
Copy-Item $DllPath (Join-Path $ResourcesDir $DllName) -Force

$TargetReleaseDir = Join-Path $SrcTauriDir "target\release"
New-Item -ItemType Directory -Force -Path $TargetReleaseDir | Out-Null
Copy-Item $DllPath (Join-Path $TargetReleaseDir $DllName) -Force
Write-Host "Staged $DllName into resources\ and target\release\"

# ---------------------------------------------------------------------------
# 3) Validate the Node / Rust / Tauri toolchain
# ---------------------------------------------------------------------------
Write-Host "`n--- Validating toolchain ---"
Require-Command "node"       "Install Node.js >= 20 (https://nodejs.org)."        | Out-Null
Require-Command "npm"        "Install npm (ships with Node.js >= 20)."            | Out-Null
Require-Command "cargo"      "Install Rust stable >= 1.88 (rustup)."              | Out-Null
$cargoTauri = & cargo tauri --version 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "'cargo tauri' is not available. Install it with: cargo install tauri-cli --locked"
}
Write-Host "node      : $(node --version)"
Write-Host "npm       : $(npm --version)"
Write-Host "cargo     : $(cargo --version)"
Write-Host "tauri cli : $cargoTauri"

# ---------------------------------------------------------------------------
# 4) Frontend: npm ci && npm run build (Vite -> studio\dist)
# ---------------------------------------------------------------------------
Write-Host "`n--- Frontend build (npm ci && npm run build) ---"
Push-Location $StudioDir
try {
    npm ci
    if ($LASTEXITCODE -ne 0) { throw "npm ci failed with exit code $LASTEXITCODE" }
    npm run build
    if ($LASTEXITCODE -ne 0) { throw "npm run build failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}

# ---------------------------------------------------------------------------
# 5) Native installer: cargo tauri build --bundles <nsis,msi>
# ---------------------------------------------------------------------------
Write-Host "`n--- Tauri bundle build (cargo tauri build --bundles $Bundles) ---"
Push-Location $SrcTauriDir
$OverlayPath = Join-Path $SrcTauriDir "tauri.cuda.conf.json"
try {
    if (Test-Path (Join-Path $ResourcesDir $DllName)) {
        '{"bundle":{"resources":["resources/ferrite_dit.dll"]}}' | Set-Content -Path $OverlayPath -Encoding utf8
        cargo tauri build --bundles $Bundles --config $OverlayPath
    } else {
        cargo tauri build --bundles $Bundles
    }
    if ($LASTEXITCODE -ne 0) { throw "cargo tauri build failed with exit code $LASTEXITCODE" }
} finally {
    Remove-Item -Path $OverlayPath -ErrorAction SilentlyContinue
    Pop-Location
}

# ---------------------------------------------------------------------------
# 6) Installer summary
# ---------------------------------------------------------------------------
Write-Host "`n=== Installer summary ==="
$BundleRoot = Join-Path $SrcTauriDir "target\release\bundle"
$found = $false
foreach ($kind in @("nsis", "msi")) {
    $dir = Join-Path $BundleRoot $kind
    if (Test-Path $dir) {
        Get-ChildItem $dir -File | ForEach-Object {
            $found = $true
            Write-Host ("{0,-6} {1}  ({2:N1} MiB)" -f $kind, $_.FullName, ($_.Length / 1MB))
        }
    }
}
$exe = Join-Path $SrcTauriDir "target\release\ferrite-studio.exe"
if (Test-Path $exe) {
    Write-Host ("exe     {0}  ({1:N1} MiB)" -f $exe, ((Get-Item $exe).Length / 1MB))
}
if (-not $found) {
    Write-Warning "No NSIS/MSI installers found under $BundleRoot — check the cargo tauri build output above."
} else {
    Write-Host "`nFerrite Studio Windows installers built successfully."
}