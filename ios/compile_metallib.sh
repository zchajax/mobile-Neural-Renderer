#!/bin/sh
set -eu

CONFIG="${1:-Debug}"
SHADER_DIR="${2:-}"
MIN_IOS="${3:-15.0}"

if [ -z "$SHADER_DIR" ] || [ ! -d "$SHADER_DIR" ]; then
    echo "[MNR-iOS] compile_metallib.sh: shader directory missing: '$SHADER_DIR'" >&2
    exit 1
fi

# Always purge stale precompiled binaries/intermediates (including in Debug so Debug always loads live .metal)
rm -f "$SHADER_DIR"/*.metallib "$SHADER_DIR"/*.air

if [ "$CONFIG" = "Debug" ]; then
    echo "[MNR-iOS] Debug config: keeping runtime .metal shaders in $SHADER_DIR"
    exit 0
fi

if ! command -v xcrun >/dev/null 2>&1; then
    echo "[MNR-iOS] Warning: xcrun not found; shipping runtime .metal shaders only."
    exit 0
fi

SDK="${PLATFORM_NAME:-iphoneos}"
if ! xcrun -sdk "$SDK" -f metal >/dev/null 2>&1 || ! xcrun -sdk "$SDK" -f metallib >/dev/null 2>&1; then
    echo "[MNR-iOS] Warning: Xcode metal/metallib toolchain unavailable for SDK '$SDK'; shipping runtime .metal shaders."
    exit 0
fi

if [ "$SDK" = "iphonesimulator" ]; then
    TARGET_FLAG="-mios-simulator-version-min=${MIN_IOS}"
else
    TARGET_FLAG="-mios-version-min=${MIN_IOS}"
fi

COUNT=0
for f in "$SHADER_DIR"/*.metal; do
    [ -f "$f" ] || continue
    base="${f%.metal}"
    xcrun -sdk "$SDK" metal -std=ios-metal2.4 "$TARGET_FLAG" -O2 -c "$f" -o "${base}.air"
    xcrun -sdk "$SDK" metallib "${base}.air" -o "${base}.metallib"
    rm -f "${base}.air"
    COUNT=$((COUNT + 1))
done

echo "[MNR-iOS] Precompiled ${COUNT} Metal 2.4 shaders into .metallib (SDK=${SDK}, minOS=${MIN_IOS})"
