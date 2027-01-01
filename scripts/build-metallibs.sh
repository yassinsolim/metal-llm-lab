#!/usr/bin/env bash
# Compiles every shader for macOS and iOS with warnings as errors and links one metallib per SDK.
# Usage: scripts/build-metallibs.sh [output directory, default build/metallib]
set -euo pipefail

cd "$(dirname "$0")/.."
out="${1:-build/metallib}"

build() {
  local sdk="$1" min_version="$2"
  local airs=()
  mkdir -p "$out/$sdk"
  for source in Sources/MetalForgeShaders/Shaders/*.metal; do
    local air
    air="$out/$sdk/$(basename "$source" .metal).air"
    echo "metal    $sdk  $source"
    xcrun -sdk "$sdk" metal -std=metal3.0 "$min_version" -Wall -Wextra -Werror -c "$source" -o "$air"
    airs+=("$air")
  done
  xcrun -sdk "$sdk" metallib "${airs[@]}" -o "$out/$sdk/MetalForge.metallib"
  echo "metallib $sdk  $out/$sdk/MetalForge.metallib"
}

build macosx -mmacosx-version-min=14.0
build iphoneos -mios-version-min=17.0
