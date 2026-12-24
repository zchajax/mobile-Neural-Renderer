param(
    [switch]$Install,
    [string]$PushWeights = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$AndroidDir = Join-Path $Root "android"

Write-Host "[MNR-Android] Open $AndroidDir in Android Studio or run Gradle with JDK 11+ & Android NDK."
Write-Host "[MNR-Android] Supported ABIs: arm64-v8a (Qualcomm Snapdragon Adreno & MediaTek Dimensity Mali/Immortalis)."

if ($Install) {
    $apk = Join-Path $AndroidDir "app\build\outputs\apk\debug\app-debug.apk"
    if (-not (Test-Path $apk)) {
        throw "APK not found at $apk. Build via Android Studio or 'gradle assembleDebug' first."
    }
    adb install -r $apk
}

if ($PushWeights -ne "" -and (Test-Path $PushWeights)) {
    $dest = "/sdcard/Android/data/com.mnr.renderer/files/assets/weights/"
    adb shell "mkdir -p $dest"
    adb push $PushWeights $dest
    Write-Host "[MNR-Android] Pushed weights to $dest"
}
