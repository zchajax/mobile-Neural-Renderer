param(
    [ValidateSet("Release", "Debug")]
    [string]$Config = "Release",
    [switch]$Clean,
    [switch]$WithDirectML
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

# Ensure CMake, DXC, and SPIRV-Cross are available (reuses system/VULKAN_SDK or bootstraps into .tools/)
if ($WithDirectML) {
    & (Join-Path $PSScriptRoot "setup_tools.ps1") -WithDirectML
} else {
    & (Join-Path $PSScriptRoot "setup_tools.ps1")
}

$cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source
$portableCmake = Join-Path $Root ".tools\cmake-3.30.5-windows-x86_64\bin\cmake.exe"
if (-not $cmake -and (Test-Path $portableCmake)) {
    $cmake = $portableCmake
}
if (-not $cmake) {
    throw "CMake not found after setup_tools.ps1."
}

$buildDir = Join-Path $Root "build\windows"
if ($Clean -and (Test-Path $buildDir)) {
    Remove-Item -Recurse -Force $buildDir
}

Write-Host "[MNR] Configuring Windows Desktop build ($Config)..."
& $cmake -S $Root -B $buildDir -A x64
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed with exit code $LASTEXITCODE" }

Write-Host "[MNR] Building MobileNeuralRenderer ($Config)..."
& $cmake --build $buildDir --config $Config --parallel
if ($LASTEXITCODE -ne 0) { throw "CMake build failed with exit code $LASTEXITCODE" }

$exe = Join-Path $buildDir "$Config\MobileNeuralRenderer.exe"
Write-Host "[MNR] Build succeeded: $exe"
