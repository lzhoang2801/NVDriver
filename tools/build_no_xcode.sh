#!/bin/bash
set -euo pipefail
PROJ=$(cd "$(dirname "$0")/.." && pwd)
B="$PROJ/build/Release"
SDKROOT=$(xcrun --show-sdk-path)
export SDKROOT
MINOS=13.0
VER=1.0.0
KSDK="$PROJ/MacKernelSDK"
OGKM="$PROJ/open-gpu-kernel-modules"
MESA="$PROJ/mesa"
NAK="$B/NVMesaNAK"
JOBS=${NVDRIVER_JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 1)}

export PATH="$HOME/.cargo/bin:/usr/local/bin:/opt/local/bin:$PATH"
if [ "${SKIP_DEPS:-0}" != "1" ]; then
  echo "=== Mesa NAK + OGKM core + GSP firmware"
  mkdir -p "$B/logs"
  python3 "$PROJ/tools/build_mesa_nak.py" --mesa "$PROJ/mesa" --out-dir "$B/NVMesaNAK" --min-macos 13.0 --config Release > "$B/logs/mesa.log" 2>&1 &
  p1=$!
  python3 "$PROJ/tools/build_ogkm_core.py" --ogkm-root "$PROJ/open-gpu-kernel-modules" --work-dir "$B/ogkm-tmp" --out-dir "$B/NVOGKMCore" --deployment-target 13.0 --config Release > "$B/logs/ogkm.log" 2>&1 &
  p2=$!
  python3 "$PROJ/tools/fetch_gsp_firmware.py" --ogkm-root "$PROJ/open-gpu-kernel-modules" --out-dir "$PROJ/firmware" > "$B/logs/fw.log" 2>&1 &
  p3=$!
  for p in $p1 $p2 $p3; do wait "$p" || { echo "dependency stage failed; see $B/logs"; exit 1; }; done
fi

subst_plist() {
  sed -e "s|\$(DEVELOPMENT_LANGUAGE)|en|g" -e "s|\$(EXECUTABLE_NAME)|$5|g" \
      -e "s|\$(PRODUCT_BUNDLE_IDENTIFIER)|$4|g" -e "s|\$(PRODUCT_NAME)|$3|g" \
      -e "s|\$(MARKETING_VERSION)|$VER|g" -e "s|\$(CURRENT_PROJECT_VERSION)|$VER|g" \
      -e "s|\$(MODULE_VERSION)|$VER|g" -e "s|\$(MACOSX_DEPLOYMENT_TARGET)|$MINOS|g" "$1" > "$2"
  plutil -lint "$2" >/dev/null
}

compile_all() {
  local outdir=$1; shift; local -a flags=(); local f
  while [ "$1" != "--" ]; do flags+=("$1"); shift; done; shift
  mkdir -p "$outdir"
  printf '%s\0' "$@" | xargs -0 -I{} -P"$JOBS" bash -c '
    src=$1; shift; out=$1; shift
    o="$out/$(basename "${src%.*}").o"
    case "$src" in
      *.c)   cc=clang;;
      *)     cc=clang++;;
    esac
    xcrun $cc "$@" -c "$src" -o "$o" || { echo "FAILED: $src" >&2; exit 255; }
  ' _ {} "$outdir" "${flags[@]}" 2>&1 | grep -v "^$" || true
  for f in "$@"; do [ -f "$outdir/$(basename "${f%.*}").o" ] || { echo "missing object for $f"; return 1; }; done
}

kext_info_c() {
  cat > "$2" <<EOF
#include <mach/mach_types.h>
extern kern_return_t _start(kmod_info_t *ki, void *data);
extern kern_return_t _stop(kmod_info_t *ki, void *data);
__attribute__((visibility("default"))) KMOD_EXPLICIT_DECL($1, "$VER", _start, _stop)
__private_extern__ kmod_start_func_t *_realmain = 0;
__private_extern__ kmod_stop_func_t *_antimain = 0;
__private_extern__ int _kext_apple_cc = __APPLE_CC__;
EOF
}

KFLAGS=(-arch x86_64 -mmacosx-version-min=$MINOS -isysroot "$SDKROOT" -fapple-kext -mkernel -nostdinc
  -I"$KSDK/Headers" -DKERNEL -DKERNEL_PRIVATE -DDRIVER_PRIVATE -DAPPLE -DNeXT
  -O3 -funroll-loops -fno-rtti -fno-exceptions -fvisibility-inlines-hidden
  -msoft-float -mno-mmx -mno-sse -mno-sse2 -mno-3dnow -mno-avx -fno-non-call-exceptions -fno-builtin
  -fno-asynchronous-unwind-tables -fno-common -g
  -Wno-unknown-warning-option -Wno-ossharedptr-misuse -Wno-vla -Wno-deprecated-declarations)

build_kext() {
  local name=$1 srcdir=$2 bid="com.lzhoang2801.$1"; shift 2
  local out="$B/$name" obj="$B/$name/obj"
  rm -rf "$out"; mkdir -p "$out/$name.kext/Contents/MacOS" "$obj"
  kext_info_c "$bid" "$obj/${name}_info.c"
  compile_all "$obj" "${KFLAGS[@]}" -std=gnu11 -- "$obj/${name}_info.c"
  compile_all "$obj" "${KFLAGS[@]}" -std=gnu++17 "$@" -- "${SRCS[@]}"
  [ ${#CSRCS[@]} -eq 0 ] || compile_all "$obj" "${KFLAGS[@]}" -std=gnu11 "$@" -- "${CSRCS[@]}"
  xcrun clang++ -arch x86_64 -mmacosx-version-min=$MINOS -isysroot "$SDKROOT" -nostdlib -fapple-kext -static \
    -Xlinker -kext "$obj"/*.o "$KSDK/Library/x86_64/libkmod.a" ${LINKLIBS[@]+"${LINKLIBS[@]}"} \
    -o "$out/$name.kext/Contents/MacOS/$name"
  subst_plist "$srcdir/../Info.plist" "$out/$name.kext/Contents/Info.plist" "$name" "$bid" "$name"
}

echo "=== NVRMOpen.kext"
for f in NVOGKMCore/libnv_kernel.a NVOGKMCore/libnv_modeset_kernel.a; do [ -f "$B/$f" ] || { echo "missing $B/$f"; exit 1; }; done
SRCS=("$PROJ"/src/kernel-darwin/nvrm-os/src/*.cpp)
CSRCS=("$PROJ"/src/kernel-darwin/nvrm-os/src/*.c)
LINKLIBS=("$B/NVOGKMCore/libnv_kernel.a" "$B/NVOGKMCore/libnv_modeset_kernel.a")
O="$OGKM"
build_kext NVRMOpen "$PROJ/src/kernel-darwin/nvrm-os/src" \
  -I"$PROJ/src/kernel-darwin/nvrm-os/include" -I"$O/kernel-open/common/inc" -I"$O/kernel-open/nvidia-modeset" \
  -I"$O/src/common/sdk/nvidia/inc" -I"$O/src/common/shared/inc" -I"$O/src/common/inc" -I"$O/src/common/nvlink/interface" \
  -I"$O/src/nvidia/inc" -I"$O/src/nvidia/inc/os" -I"$O/src/nvidia/arch/nvalloc/unix/include" \
  -I"$O/src/common/unix/common/inc" -I"$O/src/nvidia-modeset/interface" -I"$O/src/nvidia-modeset/kapi/interface" \
  -DMODULE_VERSION=$VER -DPRODUCT_NAME=NVRMOpen -DNVRM -DNV_UNIX=1 -DNV_KERNEL_INTERFACE_LAYER=1 \
  -include "$O/src/common/sdk/nvidia/inc/cpuopsys.h" --embed-dir="$PROJ/firmware"
CSRCS=()

echo "=== NVGeForce.kext"
SRCS=("$PROJ"/src/kernel-darwin/nvgeforce/src/*.cpp)
LINKLIBS=()
build_kext NVGeForce "$PROJ/src/kernel-darwin/nvgeforce/src" \
  -I"$PROJ/src/kernel-darwin/nvgeforce/include" -I"$PROJ/src/kernel-darwin/nvrm-os/include" -I"$MESA/src/nouveau/headers" \
  -DMODULE_VERSION=$VER -DPRODUCT_NAME=NVGeForce

echo "=== libnvair2nak.dylib"
for f in libnak.a libnak_rs.a libnvidia_headers.a libnir.a libmesa_util.a libnil_rs.a; do [ -f "$NAK/$f" ] || { echo "missing $NAK/$f"; exit 1; }; done
DEFS=(-DNDEBUG=1 -DHAVE_PTHREAD=1 -DHAVE_FUNC_ATTRIBUTE_PACKED=1 -DHAVE_FUNC_ATTRIBUTE_UNUSED=1 -DHAVE_FUNC_ATTRIBUTE_FORMAT=1
  -DHAVE_FUNC_ATTRIBUTE_MALLOC=1 -DHAVE_FUNC_ATTRIBUTE_NORETURN=1 -DHAVE_FUNC_ATTRIBUTE_CONST=1 -DHAVE_FUNC_ATTRIBUTE_PURE=1
  -DHAVE_FUNC_ATTRIBUTE_RETURNS_NONNULL=1 -DHAVE_FUNC_ATTRIBUTE_WARN_UNUSED_RESULT=1 -DHAVE___BUILTIN_BSWAP32=1
  -DHAVE___BUILTIN_BSWAP64=1 -DHAVE___BUILTIN_CLZ=1 -DHAVE___BUILTIN_CLZLL=1 -DHAVE___BUILTIN_EXPECT=1 -DHAVE___BUILTIN_FFS=1
  -DHAVE___BUILTIN_FFSLL=1 -DHAVE___BUILTIN_POPCOUNT=1 -DHAVE___BUILTIN_POPCOUNTLL=1 -DHAVE___BUILTIN_UNREACHABLE=1
  -DHAVE___BUILTIN_TYPES_COMPATIBLE_P=1 -DHAVE_UINT128=1 -DHAVE_STRUCT_TIMESPEC=1 -DHAVE_TIMESPEC_GET=1
  -D__STDC_CONSTANT_MACROS -D__STDC_FORMAT_MACROS -D__STDC_LIMIT_MACROS)
UFLAGS=(-arch x86_64 -mmacosx-version-min=$MINOS -isysroot "$SDKROOT" -O3 -funroll-loops -fvisibility=default -g "${DEFS[@]}")
A2N="$PROJ/src/userspace/nvair2nir"
OUT="$B/NVAir2Nak"; rm -rf "$OUT"; mkdir -p "$OUT/obj"
SRCS=("$A2N"/src/*.cpp)
compile_all "$OUT/obj" "${UFLAGS[@]}" -std=gnu++20 -stdlib=libc++ -I"$A2N/include" -I"$A2N/src" \
  -march=haswell -Wno-gnu-anonymous-struct -Wno-nested-anon-types \
  -isystem "$NAK/gen" -isystem "$NAK/gen/util" -isystem "$NAK/gen/util/format" -isystem "$NAK/gen/compiler" \
  -isystem "$NAK/gen/compiler/glsl" -isystem "$NAK/gen/compiler/nir" -isystem "$NAK/gen/nouveau/headers" \
  -isystem "$NAK/gen/nouveau/nil" -isystem "$MESA/include" -isystem "$MESA/src" -isystem "$MESA/src/util" \
  -isystem "$MESA/src/compiler" -isystem "$MESA/src/compiler/nir" -isystem "$MESA/src/nouveau/headers" \
  -isystem "$MESA/src/nouveau/compiler" -- "${SRCS[@]}"
xcrun clang++ -arch x86_64 -mmacosx-version-min=$MINOS -isysroot "$SDKROOT" -dynamiclib -stdlib=libc++ \
  -install_name @rpath/libnvair2nak.dylib -compatibility_version 1 -current_version $VER -Wl,-dead_strip \
  "$OUT"/obj/*.o "$NAK/libnak.a" "$NAK/libnak_rs.a" "$NAK/libnvidia_headers.a" "$NAK/libnir.a" "$NAK/libmesa_util.a" \
  -o "$OUT/libnvair2nak.dylib"

echo "=== NVVADriver.bundle"
V="$PROJ/src/userspace/nvva"
VO="$B/NVVADriver"; VB="$VO/NVVADriver.bundle"
rm -rf "$VO"; mkdir -p "$VB/Contents/MacOS" "$VO/obj"
VFLAGS=("${UFLAGS[@]}" -fvisibility=hidden -Wno-nullability-completeness
  -I"$V" -I"$PROJ/src/kernel-darwin/nvgeforce/include" -I"$PROJ/src/kernel-darwin/nvrm-os/include")
SRCS=("$V"/*.cpp)
compile_all "$VO/obj" "${VFLAGS[@]}" -std=gnu++17 -- "${SRCS[@]}"
SRCS=("$V"/*.mm)
compile_all "$VO/obj" "${VFLAGS[@]}" -std=gnu++17 -stdlib=libc++ -fobjc-arc -- "${SRCS[@]}"
xcrun clang++ -arch x86_64 -mmacosx-version-min=$MINOS -isysroot "$SDKROOT" -bundle -stdlib=libc++ -fobjc-arc \
  -Wl,-dead_strip -framework Foundation -framework VideoToolbox -framework CoreMedia -framework CoreVideo \
  -framework IOSurface -framework IOKit "$VO"/obj/*.o -o "$VB/Contents/MacOS/NVVADriver"
cat > "$VO/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleDevelopmentRegion</key><string>en</string>
<key>CFBundleExecutable</key><string>NVVADriver</string>
<key>CFBundleIdentifier</key><string>com.lzhoang2801.NVVADriver</string>
<key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
<key>CFBundleName</key><string>NVVADriver</string>
<key>CFBundlePackageType</key><string>BNDL</string>
<key>CFBundleShortVersionString</key><string>$VER</string>
<key>CFBundleVersion</key><string>$VER</string>
<key>NSHumanReadableCopyright</key><string>Copyright © 2026 lzhoang2801. All rights reserved.</string>
<key>NSPrincipalClass</key><string></string>
</dict></plist>
EOF
cp -f "$VO/Info.plist" "$VB/Contents/Info.plist"

echo "=== NVMTLDriver.bundle"
BND="$B/NVMTLDriver/NVMTLDriver.bundle"; rm -rf "$B/NVMTLDriver"
mkdir -p "$BND/Contents/MacOS" "$BND/Contents/Frameworks" "$B/NVMTLDriver/obj"
M="$PROJ/src/userspace/nvmtl"
MFLAGS=("${UFLAGS[@]}" -fvisibility=hidden -fobjc-arc -fobjc-weak -march=haswell -Wno-gnu-zero-variadic-macro-arguments
  -I"$M/include" -I"$M/src" -I"$A2N/include"
  -isystem "$NAK/gen" -isystem "$NAK/gen/util" -isystem "$NAK/gen/util/format" -isystem "$NAK/gen/nouveau/headers"
  -isystem "$NAK/gen/nouveau/nil" -isystem "$MESA/include" -isystem "$MESA/src" -isystem "$MESA/src/util"
  -isystem "$MESA/src/nouveau/headers" -isystem "$MESA/src/nouveau/headers/nvidia/classes")
SRCS=("$M"/src/*.c)
compile_all "$B/NVMTLDriver/obj" "${MFLAGS[@]}" -std=gnu11 -- "${SRCS[@]}"
SRCS=("$M"/src/*.mm)
compile_all "$B/NVMTLDriver/obj" "${MFLAGS[@]}" -std=gnu++20 -stdlib=libc++ -Wno-nullability-completeness -- "${SRCS[@]}"
UNDEF=()
for c in MTLIOAccelDevice MTLIOAccelCommandQueue MTLIOAccelCommandBuffer MTLIOAccelBuffer MTLIOAccelTexture \
         MTLIOAccelRenderCommandEncoder MTLIOAccelComputeCommandEncoder MTLIOAccelBlitCommandEncoder MTLIOAccelFence \
         _MTLSamplerState _MTLDepthStencilState _MTLRenderPipelineState _MTLComputePipelineState _MTLHeap MTLIOAccelHeap; do
  UNDEF+=("-Wl,-U,_OBJC_CLASS_\$_$c" "-Wl,-U,_OBJC_METACLASS_\$_$c")
done
cp -f "$B/NVAir2Nak/libnvair2nak.dylib" "$BND/Contents/Frameworks/libnvair2nak.dylib"
xcrun clang++ -arch x86_64 -mmacosx-version-min=$MINOS -isysroot "$SDKROOT" -bundle -stdlib=libc++ -fobjc-arc -Wl,-dead_strip \
  -Wl,-rpath,@loader_path/../Frameworks -framework Foundation -framework CoreFoundation -framework IOKit -framework IOSurface -framework Metal \
  "$B/NVAir2Nak/libnvair2nak.dylib" "$NAK/libnil_rs.a" "$NAK/libnvidia_headers.a" "$NAK/libmesa_util.a" "${UNDEF[@]}" \
  "$B"/NVMTLDriver/obj/*.o -o "$BND/Contents/MacOS/NVMTLDriver"
install_name_tool -change "@rpath/libnvair2nak.dylib" "@rpath/libnvair2nak.dylib" "$BND/Contents/MacOS/NVMTLDriver"
subst_plist "$M/Info.plist" "$BND/Contents/Info.plist" NVMTLDriver com.lzhoang2801.NVMTLDriver NVMTLDriver

echo "=== strip + ad-hoc sign + package"
mkdir -p "$B/dist"
for k in NVRMOpen NVGeForce; do
  strip -x -T "$B/$k/$k.kext/Contents/MacOS/$k" 2>/dev/null || strip -x "$B/$k/$k.kext/Contents/MacOS/$k"
  codesign -f -s - --timestamp=none "$B/$k/$k.kext"
  rm -rf "$B/dist/$k.kext"; ditto "$B/$k/$k.kext" "$B/dist/$k.kext"
done
strip -x "$BND/Contents/MacOS/NVMTLDriver"; strip -x "$BND/Contents/Frameworks/libnvair2nak.dylib"
codesign -f -s - --timestamp=none "$BND/Contents/Frameworks/libnvair2nak.dylib"
codesign -f -s - --timestamp=none "$BND"
rm -rf "$B/dist/NVMTLDriver.bundle"; ditto "$BND" "$B/dist/NVMTLDriver.bundle"
strip -x "$VB/Contents/MacOS/NVVADriver"
codesign -f -s - --timestamp=none "$VB"
rm -rf "$B/dist/NVVADriver.bundle"; ditto "$VB" "$B/dist/NVVADriver.bundle"
VA_ALIAS="$B/dist/AMDRadeonVADriver2.bundle"
rm -rf "$VA_ALIAS"; mkdir -p "$VA_ALIAS/Contents/MacOS"
ln -s ../../../NVVADriver.bundle/Contents/MacOS/NVVADriver "$VA_ALIAS/Contents/MacOS/AMDRadeonVADriver2"
test "$VA_ALIAS/Contents/MacOS/AMDRadeonVADriver2" -ef "$B/dist/NVVADriver.bundle/Contents/MacOS/NVVADriver"
echo "DONE -> $B/dist"; ls -la "$B/dist"
