#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build/ios"
MOLTENVK="${MOLTENVK_XCFRAMEWORK:-${VULKAN_SDK:-}/../MoltenVK/static/MoltenVK.xcframework}"

echo "[MNR-iOS] Generating Xcode project at ${BUILD_DIR}"
echo "[MNR-iOS] MoltenVK path: ${MOLTENVK}"

cmake -S "${ROOT_DIR}/ios" -B "${BUILD_DIR}" -G Xcode \
  -DCMAKE_SYSTEM_NAME=iOS \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
  -DMOLTENVK_XCFRAMEWORK="${MOLTENVK}"

echo "[MNR-iOS] Done! Open ${BUILD_DIR}/MNRiOSApp.xcodeproj in Xcode, set your Team ID, and deploy to iPhone/iPad."
