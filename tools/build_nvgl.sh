#!/usr/bin/env bash
set -euo pipefail

PROJ="$(cd "$(dirname "$0")/.." && pwd)"
SDKROOT="${SDKROOT:-$(xcrun --show-sdk-path)}"
MINOS="${MINOS:-${MACOSX_DEPLOYMENT_TARGET:-13.0}}"
CONFIG="${CONFIGURATION:-Release}"
VER="${VER:-${MODULE_VERSION:-1.0.0}}"
B="${BUILD_ROOT:-$PROJ/build}/${CONFIG}"
MESA="${MESA_ROOT:-$PROJ/mesa}"
NAK="${MESA_NAK_LIB_DIR:-$B/NVMesaNAK}"
NVGL="$PROJ/src/userspace/nvgl"
PP2NIR="$PROJ/src/userspace/nvpp2nir"
A2N="$PROJ/src/userspace/nvair2nir"
M="$PROJ/src/userspace/nvmtl"

for f in libnak.a libnak_rs.a libnvidia_headers.a libnir.a libmesa_util.a libnil_rs.a; do
    [ -f "$NAK/$f" ] || { echo "missing $NAK/$f (run tools/build_mesa_nak.py first)"; exit 1; }
done

OPT_FLAGS=(-O2 -DNDEBUG=1)
if [ "$CONFIG" = "Debug" ]; then
    OPT_FLAGS=(-O0 -DDEBUG=1)
fi

DEFS=(
    "${OPT_FLAGS[@]}" -DHAVE_PTHREAD=1 -DHAVE_FUNC_ATTRIBUTE_PACKED=1 -DHAVE_FUNC_ATTRIBUTE_UNUSED=1
    -DHAVE_FUNC_ATTRIBUTE_FORMAT=1 -DHAVE_FUNC_ATTRIBUTE_MALLOC=1 -DHAVE_FUNC_ATTRIBUTE_NORETURN=1
    -DHAVE_FUNC_ATTRIBUTE_CONST=1 -DHAVE_FUNC_ATTRIBUTE_PURE=1 -DHAVE_FUNC_ATTRIBUTE_RETURNS_NONNULL=1
    -DHAVE_FUNC_ATTRIBUTE_WARN_UNUSED_RESULT=1 -DHAVE___BUILTIN_BSWAP32=1 -DHAVE___BUILTIN_BSWAP64=1
    -DHAVE___BUILTIN_CLZ=1 -DHAVE___BUILTIN_CLZLL=1 -DHAVE___BUILTIN_EXPECT=1 -DHAVE___BUILTIN_FFS=1
    -DHAVE___BUILTIN_FFSLL=1 -DHAVE___BUILTIN_POPCOUNT=1 -DHAVE___BUILTIN_POPCOUNTLL=1
    -DHAVE___BUILTIN_UNREACHABLE=1 -DHAVE___BUILTIN_TYPES_COMPATIBLE_P=1 -DHAVE_UINT128=1
    -DHAVE_STRUCT_TIMESPEC=1 -DHAVE_TIMESPEC_GET=1
    -D__STDC_CONSTANT_MACROS -D__STDC_FORMAT_MACROS -D__STDC_LIMIT_MACROS
    -DGL_SILENCE_DEPRECATION=1
)

COMMON=(
    -arch x86_64 -mmacosx-version-min="$MINOS" -isysroot "$SDKROOT"
    -g -fvisibility=hidden -march=haswell "${DEFS[@]}"
    -I"$PROJ/src/userspace" -I"$NVGL/include" -I"$PP2NIR/include" -I"$A2N/include" -I"$A2N/src" -I"$M/include" -I"$M/src"
    -isystem "$NAK/gen" -isystem "$NAK/gen/util" -isystem "$NAK/gen/util/format"
    -isystem "$NAK/gen/compiler" -isystem "$NAK/gen/compiler/glsl" -isystem "$NAK/gen/compiler/nir"
    -isystem "$NAK/gen/nouveau/headers" -isystem "$NAK/gen/nouveau/nil"
    -isystem "$MESA/include" -isystem "$MESA/src" -isystem "$MESA/src/util"
    -isystem "$MESA/src/compiler" -isystem "$MESA/src/compiler/nir"
    -isystem "$MESA/src/nouveau/headers" -isystem "$MESA/src/nouveau/headers/nvidia/classes"
    -isystem "$MESA/src/nouveau/compiler"
)

OUT_ROOT="${OUT_DIR:-$B/NVGLDriver}"
BND="$OUT_ROOT/NVGLDriver.bundle"
OBJ="$OUT_ROOT/obj"
rm -rf "$OUT_ROOT"
mkdir -p "$BND/Contents/MacOS" "$OBJ"

echo "=== Building NVGLDriver.bundle (Zero-Metal Native OpenGL Driver) ==="

C_SRCS=(
    "$NVGL/src/nvgl_ioaccel.c"
    "$M/src/nvmtl_descriptors.c"
    "$M/src/nvmtl_formats.c"
    "$M/src/nvmtl_hw_encoder.c"
)

CPP_SRCS=(
    "$PP2NIR/src/pp_to_nir.cpp"
    "$A2N"/src/*.cpp
    "$NVGL/src/nvgl_device.cpp"
    "$NVGL/src/nvgl_objects.cpp"
    "$NVGL/src/nvgl_drawable.cpp"
    "$NVGL/src/nvgl_context.cpp"
    "$NVGL/src/nvgl_draw.cpp"
    "$NVGL/src/nvgl_cl_compiler.cpp"
    "$NVGL/src/nvgl_opencl_proxy.cpp"
)

pids=()
for src in "${C_SRCS[@]}"; do
    out="$OBJ/$(basename "$src" .c).o"
    xcrun clang "${COMMON[@]}" -std=gnu11 -c "$src" -o "$out" &
    pids+=($!)
done

for src in "${CPP_SRCS[@]}"; do
    out="$OBJ/$(basename "$src" .cpp).o"
    xcrun clang++ "${COMMON[@]}" -std=gnu++20 -stdlib=libc++ -Wno-gnu-anonymous-struct -Wno-nested-anon-types \
        -c "$src" -o "$out" &
    pids+=($!)
done

fail=0
for p in "${pids[@]}"; do
    wait "$p" || fail=1
done
[ "$fail" -eq 0 ] || exit 1

xcrun clang++ -arch x86_64 -mmacosx-version-min="$MINOS" -isysroot "$SDKROOT" \
    -bundle -stdlib=libc++ -Wl,-dead_strip \
    "$OBJ"/*.o \
    "$NAK/libnak.a" "$NAK/libnak_rs.a" "$NAK/libnil_rs.a" \
    "$NAK/libnvidia_headers.a" "$NAK/libnir.a" "$NAK/libmesa_util.a" \
    -framework IOKit -framework CoreFoundation -framework IOSurface \
    -F/System/Library/PrivateFrameworks -framework IOAccelerator \
    -o "$BND/Contents/MacOS/NVGLDriver"

cp -f "$NVGL/Info.plist" "$BND/Contents/Info.plist"
if [ "$CONFIG" = "Release" ]; then
    strip -x "$BND/Contents/MacOS/NVGLDriver"
fi
if [ -n "${SIGNING_IDENTITY:-}" ]; then
    /usr/bin/codesign -f -s "$SIGNING_IDENTITY" --timestamp=none "$BND"
    /usr/bin/codesign --verify --strict --verbose=1 "$BND"
else
    /usr/bin/codesign --force --sign - --timestamp=none "$BND" >/dev/null 2>&1 || true
fi

if [ -n "${ARCHIVE_ZIP:-}" ]; then
    mkdir -p "$(dirname "$ARCHIVE_ZIP")"
    rm -f "$ARCHIVE_ZIP"
    (cd "$OUT_ROOT" && zip -qry -FS "$ARCHIVE_ZIP" "NVGLDriver.bundle")
fi

echo "=== Built $BND ==="
otool -L "$BND/Contents/MacOS/NVGLDriver"
echo "Exported _gld* symbols: $(nm -gU "$BND/Contents/MacOS/NVGLDriver" | grep -c ' _gld')"
