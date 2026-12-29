#!/usr/bin/env bash
set -euo pipefail

# Native Apple Metal 2.4+ & CoreML iOS build (zero MoltenVK / Vulkan SDK runtime dependency).
# Host requirements on macOS: Xcode 15+, CMake >= 3.20, dxc, and spirv-cross (e.g. `brew install cmake spirv-cross` + DXC or Vulkan SDK).

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build/ios"

for tool in cmake dxc spirv-cross; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "[MNR-iOS] Warning: '${tool}' not found on PATH (CMake will also search .tools/ and VULKAN_SDK)."
  fi
done

echo "[MNR-iOS] Generating native Metal 2.4 Xcode project at ${BUILD_DIR}"
cmake -S "${ROOT_DIR}/ios" -B "${BUILD_DIR}" -G Xcode \
  -DCMAKE_SYSTEM_NAME=iOS \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0

echo "[MNR-iOS] Done! Open ${BUILD_DIR}/MNRiOSApp.xcodeproj in Xcode, set your Team ID, and deploy to iOS 15+ (A11+ / Metal Tier-2)."
