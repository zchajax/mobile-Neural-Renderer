param(
    [ValidateSet("Release", "Debug")]
    [string]$Config = "Release",
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

# Prefer system CMake >= 3.20; otherwise use local portable CMake in .tools/
$cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source
$portableCmake = Join-Path $Root ".tools\cmake-3.30.5-windows-x86_64\bin\cmake.exe"
if (-not $cmake -and (Test-Path $portableCmake)) {
    $cmake = $portableCmake
}
if (-not $cmake) {
    $toolsDir = Join-Path $Root ".tools"
    New-Item -ItemType Directory -Force -Path $toolsDir | Out-Null
    $zip = Join-Path $toolsDir "cmake.zip"
    Write-Host "[MNR] Downloading portable CMake 3.30.5 into .tools/..."
    Invoke-WebRequest -Uri "https://github.com/Kitware/CMake/releases/download/v3.30.5/cmake-3.30.5-windows-x86_64.zip" -OutFile $zip -UseBasicParsing
    Expand-Archive -Path $zip -DestinationPath $toolsDir -Force
    Remove-Item $zip -Force
    $cmake = $portableCmake
}

$buildDir = Join-Path $Root "build\windows"
if ($Clean -and (Test-Path $buildDir)) {
    Remove-Item -Recurse -Force $buildDir
}

Write-Host "[MNR] Configuring Windows Desktop build ($Config) using $cmake..."
& $cmake -S $Root -B $buildDir -A x64
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed with exit code $LASTEXITCODE" }

Write-Host "[MNR] Building MobileNeuralRenderer ($Config)..."
& $cmake --build $buildDir --config $Config --parallel
if ($LASTEXITCODE -ne 0) { throw "CMake build failed with exit code $LASTEXITCODE" }

$exe = Join-Path $buildDir "$Config\MobileNeuralRenderer.exe"
Write-Host "[MNR] Build succeeded: $exe"
