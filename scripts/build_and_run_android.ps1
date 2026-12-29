<#
.SYNOPSIS
  Build, install, and run MobileNeuralRenderer on a connected Android device
  using the project-isolated JDK 17 + Gradle 7.6.4 toolchain (never modifies global JAVA_HOME).
  Run `.\scripts\setup_tools.ps1 -WithAndroidTools` first on a fresh clone.
.EXAMPLE
  .\scripts\build_and_run_android.ps1               # Build Release APK, install, launch & show live MNR_PERF
  .\scripts\build_and_run_android.ps1 -Config Debug # Build Debug APK
#>
param(
    [ValidateSet("Release", "Debug")]
    [string]$Config = "Release",
    [switch]$NoLaunch
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Jdk17    = Join-Path $RepoRoot ".tools\jdk-17"
$Gradle76 = Join-Path $RepoRoot ".tools\gradle-7.6.4"
$Sdk      = Join-Path $env:LOCALAPPDATA "Android\Sdk"

if (-not (Test-Path "$Jdk17\bin\java.exe")) {
    throw "Isolated JDK 17 not found at $Jdk17"
}
if (-not (Test-Path "$Gradle76\bin\gradle.bat")) {
    throw "Isolated Gradle 7.6.4 not found at $Gradle76"
}

$env:JAVA_HOME        = $Jdk17
$env:ANDROID_HOME     = $Sdk
$env:ANDROID_SDK_ROOT = $Sdk
$env:PATH             = "$Jdk17\bin;$Gradle76\bin;$Sdk\platform-tools;$env:PATH"

$task = if ($Config -eq "Release") { "assembleRelease" } else { "assembleDebug" }
$apk  = if ($Config -eq "Release") {
    Join-Path $RepoRoot "android\app\build\outputs\apk\release\app-release.apk"
} else {
    Join-Path $RepoRoot "android\app\build\outputs\apk\debug\app-debug.apk"
}

Push-Location (Join-Path $RepoRoot "android")
try {
    & gradle $task --console=plain
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

if ($NoLaunch) {
    Write-Host "APK ready: $apk"
    exit 0
}

$adb = Join-Path $Sdk "platform-tools\adb.exe"
$dev = (& $adb devices | Select-String "\tdevice$" | ForEach-Object { ($_ -split "\s+")[0] } | Select-Object -First 1)
if (-not $dev) {
    throw "No authorized Android device connected via ADB."
}

Write-Host "Installing $apk to device $dev ..."
& $adb -s $dev install -r -t $apk
& $adb -s $dev shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard"
& $adb -s $dev logcat -c
& $adb -s $dev shell "am force-stop com.mnr.renderer; am start -n com.mnr.renderer/android.app.NativeActivity"
Write-Host "Launched com.mnr.renderer on $dev. Streaming MNR logs (Ctrl+C to stop)..."
& $adb -s $dev logcat -s MNR:V
