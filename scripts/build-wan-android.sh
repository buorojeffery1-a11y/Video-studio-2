#!/usr/bin/env bash
set -euo pipefail

readonly EXPECTED_COMMIT="e31a86ce9110b11a98bd5990c329093244c2d1e3"
readonly PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly SOURCE_ROOT="${SD_CPP_SOURCE:-$PROJECT_ROOT/.cache/stable-diffusion.cpp}"
readonly NDK_ROOT="${ANDROID_NDK_ROOT:-${ANDROID_HOME:-}/ndk/27.2.12479018}"
readonly BUILD_ROOT="$SOURCE_ROOT/build-android-wan"
readonly VULKAN_HPP_ROOT="$BUILD_ROOT/host-vulkan-hpp"
readonly OUTPUT="$PROJECT_ROOT/engine/android/studio/src/main/jniLibs/arm64-v8a/libquartz-wan.so"

command -v git >/dev/null
command -v cmake >/dev/null
command -v glslangValidator >/dev/null || { echo "Install glslang-tools first." >&2; exit 1; }
command -v glslc >/dev/null || { echo "Install the glslc package (Vulkan shader compiler) first." >&2; exit 1; }
test -f "$NDK_ROOT/build/cmake/android.toolchain.cmake" || { echo "Android NDK 27.2.12479018 not found at $NDK_ROOT" >&2; exit 1; }

if [[ ! -d "$SOURCE_ROOT/.git" ]]; then
  mkdir -p "$(dirname "$SOURCE_ROOT")"
  git clone --filter=blob:none https://github.com/leejet/stable-diffusion.cpp.git "$SOURCE_ROOT"
fi
git -C "$SOURCE_ROOT" fetch --depth=1 origin "$EXPECTED_COMMIT"
git -C "$SOURCE_ROOT" checkout --detach "$EXPECTED_COMMIT"
git -C "$SOURCE_ROOT" submodule update --init --recursive
actual="$(git -C "$SOURCE_ROOT" rev-parse HEAD)"
test "$actual" = "$EXPECTED_COMMIT" || { echo "Unexpected stable-diffusion.cpp commit: $actual" >&2; exit 1; }

# NDK r27 ships Vulkan C headers at VK_HEADER_VERSION 275. Keep Vulkan-Hpp
# at the same Khronos release: a newer host wrapper (often 1.4.x) against
# these Android 1.3.275 C headers causes missing Vk* type errors.
readonly VULKAN_HEADERS_ROOT="$BUILD_ROOT/vulkan-headers"
if [[ ! -d "$VULKAN_HEADERS_ROOT/.git" ]]; then
  git clone --depth=1 --branch v1.3.275 https://github.com/KhronosGroup/Vulkan-Headers.git "$VULKAN_HEADERS_ROOT"
fi
mkdir -p "$VULKAN_HPP_ROOT/vulkan"
cp "$VULKAN_HEADERS_ROOT"/include/vulkan/*.hpp "$VULKAN_HPP_ROOT/vulkan/"
if [[ -d /usr/include/spirv ]]; then cp -a /usr/include/spirv "$VULKAN_HPP_ROOT/"; fi

CMAKE_BIN="${ANDROID_HOME:-}/cmake/3.22.1/bin/cmake"
if [[ ! -x "$CMAKE_BIN" ]]; then CMAKE_BIN="$(command -v cmake)"; fi
"$CMAKE_BIN" -S "$SOURCE_ROOT" -B "$BUILD_ROOT" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$NDK_ROOT/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DANDROID_STL=c++_static \
  -DCMAKE_CXX_FLAGS="-I$VULKAN_HPP_ROOT" \
  -DSPIRV-Headers_DIR=/usr/share/cmake/SPIRV-Headers \
  -DGGML_OPENMP=OFF \
  -DSD_VULKAN=ON \
  -DSD_WEBP=ON \
  -DSD_WEBM=ON

"$CMAKE_BIN" --build "$BUILD_ROOT" --target sd-cli --parallel "${BUILD_JOBS:-4}"
mkdir -p "$(dirname "$OUTPUT")"
cp "$BUILD_ROOT/bin/sd-cli" "$OUTPUT"
"$NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip" --strip-unneeded "$OUTPUT"
chmod 0755 "$OUTPUT"
file "$OUTPUT"
readelf -h "$OUTPUT" | grep -E 'Class:|Machine:|Type:'
sha256sum "$OUTPUT"
