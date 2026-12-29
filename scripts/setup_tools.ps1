<#
.SYNOPSIS
  Bootstraps portable build tools into project-local .tools/ without touching system PATH or global env vars.
.DESCRIPTION
  Default run ensures CMake, DXC (HLSL -> SPIR-V), and SPIRV-Cross (SPIR-V -> MSL / reflection) are available,
  reusing system/VULKAN_SDK installations when present.
  Optional flags install DirectML (ONNX Runtime), isolated Android JDK 17 + Gradle 7.6.4, or astcenc.
.EXAMPLE
  .\scripts\setup_tools.ps1                    # Core Windows build tools (CMake + DXC + SPIRV-Cross)
  .\scripts\setup_tools.ps1 -WithDirectML      # Also install ONNX Runtime + DirectML C++ SDK
  .\scripts\setup_tools.ps1 -WithAndroidTools  # Also install isolated JDK 17 + Gradle 7.6.4
  .\scripts\setup_tools.ps1 -All               # Install all optional tools
#>
param(
    [switch]$WithDirectML,
    [switch]$WithAndroidTools,
    [switch]$WithAstcenc,
    [switch]$All
)

$ErrorActionPreference = "Stop"
if ($All) {
    $WithDirectML = $true
    $WithAndroidTools = $true
    $WithAstcenc = $true
}

$Root     = Split-Path -Parent $PSScriptRoot
$ToolsDir = Join-Path $Root ".tools"
New-Item -ItemType Directory -Force -Path $ToolsDir | Out-Null

function Find-Tool {
    param([string[]]$Names, [string[]]$ExtraDirs)
    foreach ($d in $ExtraDirs) {
        if (-not $d) { continue }
        foreach ($n in $Names) {
            $p = Join-Path $d $n
            if (Test-Path $p) { return $p }
        }
    }
    foreach ($n in $Names) {
        $cmd = Get-Command $n -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
    }
    return $null
}

function Download-File {
    param([string]$Url, [string]$Dest)
    Write-Host "[MNR-Tools] Downloading $Url ..."
    Invoke-WebRequest -Uri $Url -OutFile $Dest -UseBasicParsing
}

# 1. CMake 3.30.5 (reuses system cmake if available)
$cmake = Find-Tool -Names @("cmake.exe") -ExtraDirs @(
    (Join-Path $ToolsDir "cmake-3.30.5-windows-x86_64\bin")
)
if (-not $cmake) {
    $zip = Join-Path $ToolsDir "cmake-3.30.5.zip"
    Download-File "https://github.com/Kitware/CMake/releases/download/v3.30.5/cmake-3.30.5-windows-x86_64.zip" $zip
    Expand-Archive -Path $zip -DestinationPath $ToolsDir -Force
    Remove-Item $zip -Force
    $cmake = Join-Path $ToolsDir "cmake-3.30.5-windows-x86_64\bin\cmake.exe"
}
Write-Host "[MNR-Tools] CMake       : $cmake"

# 2. DXC (HLSL -> SPIR-V 1.1)
$vkBin = if ($env:VULKAN_SDK) { Join-Path $env:VULKAN_SDK "Bin" } else { $null }
$dxc = Find-Tool -Names @("dxc.exe") -ExtraDirs @(
    (Join-Path $ToolsDir "dxc\bin\x64"),
    (Join-Path $ToolsDir "dxc\bin"),
    $vkBin
)
if (-not $dxc) {
    $zip = Join-Path $ToolsDir "dxc.zip"
    $dxcDir = Join-Path $ToolsDir "dxc"
    Download-File "https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.8.2505.1/dxc_2025_07_14.zip" $zip
    New-Item -ItemType Directory -Force -Path $dxcDir | Out-Null
    Expand-Archive -Path $zip -DestinationPath $dxcDir -Force
    Remove-Item $zip -Force
    $dxc = Join-Path $dxcDir "bin\x64\dxc.exe"
}
Write-Host "[MNR-Tools] DXC         : $dxc"

# 3. SPIRV-Cross (SPIR-V -> MSL 2.4 & JSON reflection gate)
$sc = Find-Tool -Names @("spirv-cross.exe") -ExtraDirs @(
    (Join-Path $ToolsDir "spirv-cross\bin"),
    (Join-Path $ToolsDir "spirv-cross"),
    $vkBin
)
if (-not $sc) {
    $zip = Join-Path $ToolsDir "spirv-cross-src.zip"
    $srcTmp = Join-Path $ToolsDir "_spirv_cross_tmp"
    if (Test-Path $srcTmp) { Remove-Item $srcTmp -Recurse -Force }
    Download-File "https://github.com/KhronosGroup/SPIRV-Cross/archive/refs/tags/vulkan-sdk-1.3.296.0.zip" $zip
    Expand-Archive -Path $zip -DestinationPath $srcTmp -Force
    Remove-Item $zip -Force
    $scSrc = Join-Path $srcTmp "SPIRV-Cross-vulkan-sdk-1.3.296.0"
    $scBld = Join-Path $srcTmp "build"
    $scOut = Join-Path $ToolsDir "spirv-cross\bin"
    Write-Host "[MNR-Tools] Building spirv-cross CLI from source..."
    & $cmake -S $scSrc -B $scBld -A x64 `
        -DSPIRV_CROSS_CLI=ON -DSPIRV_CROSS_ENABLE_TESTS=OFF `
        -DSPIRV_CROSS_ENABLE_GLSL=ON -DSPIRV_CROSS_ENABLE_MSL=ON -DSPIRV_CROSS_ENABLE_REFLECT=ON `
        -DSPIRV_CROSS_ENABLE_HLSL=OFF -DSPIRV_CROSS_ENABLE_CPP=OFF -DSPIRV_CROSS_ENABLE_C_API=OFF
    if ($LASTEXITCODE -ne 0) { throw "SPIRV-Cross CMake configure failed" }
    & $cmake --build $scBld --config Release --target spirv-cross --parallel
    if ($LASTEXITCODE -ne 0) { throw "SPIRV-Cross build failed" }
    New-Item -ItemType Directory -Force -Path $scOut | Out-Null
    Copy-Item (Join-Path $scBld "Release\spirv-cross.exe") (Join-Path $scOut "spirv-cross.exe") -Force
    Remove-Item $srcTmp -Recurse -Force
    $sc = Join-Path $scOut "spirv-cross.exe"
}
Write-Host "[MNR-Tools] SPIRV-Cross : $sc"

# 4. Optional: ONNX Runtime + DirectML C++ SDK (Desktop GPU/NPU neural preview)
if ($WithDirectML) {
    $ortDir = Join-Path $ToolsDir "onnxruntime"
    if (-not (Test-Path (Join-Path $ortDir "lib\onnxruntime.lib"))) {
        $tmp = Join-Path $ToolsDir "_ort_tmp"
        if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
        New-Item -ItemType Directory -Force -Path "$tmp\ort","$tmp\dml","$ortDir\include","$ortDir\lib","$ortDir\bin" | Out-Null
        $ortPkg = Join-Path $tmp "ort.zip"
        $dmlPkg = Join-Path $tmp "dml.zip"
        Download-File "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.20.1/microsoft.ml.onnxruntime.directml.1.20.1.nupkg" $ortPkg
        Download-File "https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.2/microsoft.ai.directml.1.15.2.nupkg" $dmlPkg
        Expand-Archive -Path $ortPkg -DestinationPath "$tmp\ort" -Force
        Expand-Archive -Path $dmlPkg -DestinationPath "$tmp\dml" -Force
        Copy-Item "$tmp\ort\build\native\include\*" "$ortDir\include\" -Force
        Copy-Item "$tmp\ort\runtimes\win-x64\native\onnxruntime.lib" "$ortDir\lib\" -Force
        Copy-Item "$tmp\ort\runtimes\win-x64\native\onnxruntime*.dll" "$ortDir\bin\" -Force
        Copy-Item "$tmp\dml\bin\x64-win\DirectML.dll" "$ortDir\bin\" -Force
        Remove-Item $tmp -Recurse -Force
    }
    Write-Host "[MNR-Tools] DirectML SDK: $ortDir"
}

# 5. Optional: Isolated Android JDK 17 + Gradle 7.6.4
if ($WithAndroidTools) {
    $jdkDir = Join-Path $ToolsDir "jdk-17"
    if (-not (Test-Path (Join-Path $jdkDir "bin\java.exe"))) {
        $zip = Join-Path $ToolsDir "jdk17.zip"
        $tmp = Join-Path $ToolsDir "_jdk_tmp"
        if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
        Download-File "https://aka.ms/download-jdk/microsoft-jdk-17-windows-x64.zip" $zip
        Expand-Archive -Path $zip -DestinationPath $tmp -Force
        Remove-Item $zip -Force
        $inner = Get-ChildItem $tmp -Directory | Select-Object -First 1
        Move-Item $inner.FullName $jdkDir
        Remove-Item $tmp -Recurse -Force
    }
    $gradleDir = Join-Path $ToolsDir "gradle-7.6.4"
    if (-not (Test-Path (Join-Path $gradleDir "bin\gradle.bat"))) {
        $zip = Join-Path $ToolsDir "gradle-7.6.4.zip"
        Download-File "https://services.gradle.org/distributions/gradle-7.6.4-bin.zip" $zip
        Expand-Archive -Path $zip -DestinationPath $ToolsDir -Force
        Remove-Item $zip -Force
    }
    Write-Host "[MNR-Tools] Android JDK : $jdkDir"
    Write-Host "[MNR-Tools] Gradle      : $gradleDir"
}

# 6. Optional: Arm astcenc (for regenerating TexLab ASTC baselines via fetch_ntc_assets.py)
if ($WithAstcenc) {
    $astcBin = Join-Path $ToolsDir "astcenc\bin\astcenc-avx2.exe"
    if (-not (Test-Path $astcBin)) {
        $zip = Join-Path $ToolsDir "astcenc.zip"
        $tmp = Join-Path $ToolsDir "_astc_tmp"
        if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
        Download-File "https://github.com/ARM-software/astc-encoder/releases/download/5.1.0/astcenc-5.1.0-windows-x64.zip" $zip
        Expand-Archive -Path $zip -DestinationPath $tmp -Force
        Remove-Item $zip -Force
        New-Item -ItemType Directory -Force -Path (Join-Path $ToolsDir "astcenc\bin") | Out-Null
        Get-ChildItem $tmp -Recurse -Filter "astcenc-*.exe" | Copy-Item -Destination (Join-Path $ToolsDir "astcenc\bin") -Force
        Remove-Item $tmp -Recurse -Force
    }
    Write-Host "[MNR-Tools] astcenc     : $astcBin"
}

Write-Host "[MNR-Tools] Ready."
