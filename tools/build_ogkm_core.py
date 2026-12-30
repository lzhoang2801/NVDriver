#!/usr/bin/env python3
"""Cross-platform Darwin x86_64 kernel build driver for unmodified NVIDIA open-gpu-kernel-modules.

Builds static Mach-O kernel archives directly from unmodified upstream OGKM sources:
  - libnv_kernel.a         (src/nvidia/srcs.mk + libspdm + NVRM_ID)
  - libnv_modeset_kernel.a (src/nvidia-modeset/srcs.mk + 5 XZ shader blobs + NV_KMS_ID)

Works identically in:
  1. Xcode / xcodebuild on macOS (invoked by NVOGKMCore target in NVDriver.xcodeproj)
  2. Windows LLVM 23 local cross-compile verification
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import lzma
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
IS_WINDOWS = platform.system() == "Windows"
IS_MACOS = platform.system() == "Darwin"

# Skipped on Darwin: XNU com.apple.kpi.libkern exports native _memset/_memcpy;
# compiling gcc_helper.c would recurse infinitely with os_mem_set/os_mem_copy.
DARWIN_SKIP_NVRM_SRCS = {
    "arch/nvalloc/unix/src/gcc_helper.c",
}

# Skipped in NVKMS when linked into the same NVRMOpen.kext as libnv_kernel.a:
# libnv_kernel.a already compiles the identical unmodified src/common/nvstatus/nvstatus.c.
DARWIN_SKIP_NVKMS_SRCS = {
    "../common/shared/nvstatus/nvstatus.c",
}

NVKMS_SHADER_ARCHS = ("turing", "ampere", "hopper", "blackwell", "gb20x")


def parse_version_mk(ogkm: Path) -> str:
    text = (ogkm / "version.mk").read_text(encoding="utf-8")
    m = re.search(r"^\s*NVIDIA_VERSION\s*=\s*(\S+)", text, re.M)
    if not m:
        raise RuntimeError(f"Could not parse NVIDIA_VERSION from {ogkm / 'version.mk'}")
    return m.group(1)


def parse_mbedtls_version(nv_dir: Path) -> str:
    text = (nv_dir / "Makefile").read_text(encoding="utf-8")
    m = re.search(r"^\s*MBEDTLS_VERSION\s*\?=\s*(\S+)", text, re.M)
    return m.group(1) if m else "3.6.2"


def parse_srcs_mk(mk_path: Path) -> tuple[list[str], list[str]]:
    c_srcs: list[str] = []
    cxx_srcs: list[str] = []
    for raw in mk_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("SRCS +="):
            c_srcs.append(line.split("+=", 1)[1].strip())
        elif line.startswith("SRCS_CXX +="):
            cxx_srcs.append(line.split("+=", 1)[1].strip())
    return c_srcs, cxx_srcs


def parse_openspdm_mk(mk_path: Path) -> tuple[set[str], list[str], list[str]]:
    vars_map: dict[str, str] = {}
    sources: set[str] = set()
    includes: list[str] = []
    defines: list[str] = []

    def expand(val: str) -> str:
        for k, v in vars_map.items():
            val = val.replace(f"$({k})", v)
        return val

    for raw in mk_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":=" in line:
            k, v = [p.strip() for p in line.split(":=", 1)]
            vars_map[k] = expand(v)
        elif line.startswith("LIBSPDM_SOURCES +="):
            sources.add(expand(line.split("+=", 1)[1].strip()).replace("\\", "/"))
        elif line.startswith("LIBSPDM_INCLUDES +="):
            includes.append(expand(line.split("+=", 1)[1].strip()))
        elif line.startswith("LIBSPDM_DEFINES"):
            val = expand(line.split("+=", 1)[1].strip()).strip('"')
            defines.append(val)
    return sources, includes, defines


def _xcrun_find(tool: str, fallback: str) -> str:
    if IS_MACOS:
        try:
            r = subprocess.run(["xcrun", "--find", tool], capture_output=True, text=True, check=True)
            out = r.stdout.strip()
            if out:
                return out
        except Exception:
            pass
    return shutil.which(tool) or fallback


def resolve_toolchain(args: argparse.Namespace) -> tuple[str, str, str, str | None]:
    if args.cc:
        cc = args.cc
    elif IS_WINDOWS:
        cc = str(ROOT / "local" / "tools" / "llvm" / "bin" / "clang.exe")
    else:
        cc = os.environ.get("CC") or _xcrun_find("clang", "/usr/bin/clang")

    if args.cxx:
        cxx = args.cxx
    elif IS_WINDOWS:
        cxx = str(ROOT / "local" / "tools" / "llvm" / "bin" / "clang++.exe")
    else:
        cxx = os.environ.get("CXX") or _xcrun_find("clang++", "/usr/bin/clang++")

    if args.ar:
        ar = args.ar
    elif IS_WINDOWS:
        ar = str(ROOT / "local" / "tools" / "llvm" / "bin" / "llvm-ar.exe")
    else:
        ar = os.environ.get("AR") or _xcrun_find("ar", "/usr/bin/ar")

    ranlib = None
    if not IS_WINDOWS:
        ranlib = _xcrun_find("ranlib", "/usr/bin/ranlib")

    return cc, cxx, ar, ranlib


def write_if_changed(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)


def write_darwin_version_headers(gen_dir: Path, nv_version: str) -> None:
    write_if_changed(gen_dir / "version.h", f'#define NVIDIA_VERSION "{nv_version}"\n')
    write_if_changed(
        gen_dir / "nvUnixVersion.h",
        f'#ifndef __NV_UNIX_VERSION_H__\n#define __NV_UNIX_VERSION_H__\n#define NV_VERSION_STRING "{nv_version}"\n#endif\n',
    )
    write_if_changed(
        gen_dir / "nvVer.h",
        '#define NV_COMPANY_NAME_STRING_SHORT    "NVIDIA"\n'
        '#define NV_COMPANY_NAME_STRING_FULL     "NVIDIA Corporation"\n'
        '#define NV_COMPANY_NAME_STRING          NV_COMPANY_NAME_STRING_FULL\n'
        '#define NV_COPYRIGHT_YEAR               "2026"\n'
        '#define NV_COPYRIGHT                    "(C) " NV_COPYRIGHT_YEAR " NVIDIA Corporation. All rights reserved."\n'
        '#include "nvUnixVersion.h"\n',
    )


def generate_nvid_string(out_path: Path, sym: str, desc: str, nv_version: str, config: str) -> Path:
    build_type = "Debug Build" if config.lower() == "debug" else "Release Build"
    text = (
        f'const char {sym}[] = "nvidia id: NVIDIA {desc} for x86_64  {nv_version}  {build_type}  (lzhoang2801@darwin)";\n'
        f"const char *const p{sym} = {sym} + 11;\n"
    )
    write_if_changed(out_path, text)
    return out_path


def generate_nvkms_shader_asms(ogkm: Path, gen_dir: Path) -> list[tuple[Path, Path]]:
    shader_src_dir = ogkm / "src" / "nvidia-modeset" / "src" / "shaders"
    asms: list[tuple[Path, Path]] = []
    for arch in NVKMS_SHADER_ARCHS:
        raw_blob = shader_src_dir / f"g_{arch}_shaders"
        xz_path = gen_dir / f"{arch}_shaders.xz"
        raw_sig_path = gen_dir / f"{arch}_shaders.raw.sha256"
        asm_path = gen_dir / f"{arch}_shaders_xz.S"

        raw_bytes = raw_blob.read_bytes()
        raw_sha = hashlib.sha256(raw_bytes).hexdigest()
        need_compress = (
            not xz_path.exists()
            or not raw_sig_path.exists()
            or raw_sig_path.read_text(encoding="utf-8").strip() != raw_sha
            or xz_path.stat().st_mtime < raw_blob.stat().st_mtime
        )
        if need_compress:
            compressed = lzma.compress(
                raw_bytes,
                format=lzma.FORMAT_XZ,
                check=lzma.CHECK_NONE,
            )
            xz_path.parent.mkdir(parents=True, exist_ok=True)
            xz_path.write_bytes(compressed)
            raw_sig_path.write_text(raw_sha, encoding="utf-8")

        xz_posix = xz_path.resolve().as_posix()
        asm_src = (
            ".section __TEXT,__const\n"
            f".globl __binary_{arch}_shaders_xz_start\n"
            f".private_extern __binary_{arch}_shaders_xz_start\n"
            f".globl __binary_{arch}_shaders_xz_end\n"
            f".private_extern __binary_{arch}_shaders_xz_end\n"
            f"__binary_{arch}_shaders_xz_start:\n"
            f'    .incbin "{xz_posix}"\n'
            f"__binary_{arch}_shaders_xz_end:\n"
        )
        write_if_changed(asm_path, asm_src)
        asms.append((asm_path, xz_path))
    return asms


def make_obj_path(obj_root: Path, rel_src: str) -> Path:
    norm = rel_src.replace("\\", "/")
    while norm.startswith("../"):
        norm = "parent_" + norm[3:]
    stem = norm.replace("/", "__")
    return obj_root / f"{stem}.o"


def build_jobs(
    label: str,
    jobs: list[tuple[Path, Path, list[str], tuple[Path, ...]]],
    max_workers: int,
    verbose: bool,
) -> list[Path]:
    t0 = time.monotonic()
    compiled = 0
    skipped = 0
    failures: list[tuple[Path, int, str]] = []

    def run_one(job: tuple[Path, Path, list[str], tuple[Path, ...]]) -> tuple[Path, bool, int, str]:
        src, obj, cmd, extra_deps = job
        obj.parent.mkdir(parents=True, exist_ok=True)
        sig_path = obj.with_suffix(".o.sig")
        hasher = hashlib.sha256("\0".join(cmd).encode("utf-8"))
        for dep in extra_deps:
            hasher.update(b"\0")
            hasher.update(hashlib.sha256(dep.read_bytes()).digest())
        sig = hasher.hexdigest()

        if obj.exists() and sig_path.exists():
            obj_mt = obj.stat().st_mtime
            if (
                sig_path.read_text(encoding="utf-8").strip() == sig
                and obj_mt >= src.stat().st_mtime
                and all(obj_mt >= dep.stat().st_mtime for dep in extra_deps)
            ):
                return src, True, 0, ""

        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            sig_path.write_text(sig, encoding="utf-8")
        out = (r.stdout + "\n" + r.stderr).strip()
        return src, False, r.returncode, out

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(run_one, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            src, was_skipped, rc, out = fut.result()
            if was_skipped:
                skipped += 1
            elif rc == 0:
                compiled += 1
                if verbose and out:
                    print(f"  [WARN] {src.name}:\n{out}")
            else:
                failures.append((src, rc, out))
                if len(failures) <= 12:
                    print(f"  [FAIL] {src}:\n{out}", file=sys.stderr)

    dt = time.monotonic() - t0
    print(f"[{label}] total={len(jobs)} compiled={compiled} cached={skipped} failed={len(failures)} ({dt:.1f}s)")
    if failures:
        if len(failures) > 12:
            print(f"  ... and {len(failures) - 12} more failures", file=sys.stderr)
        raise SystemExit(1)

    return [obj for _, obj, _, _ in jobs]


def archive_objects(ar: str, ranlib: str | None, out_lib: Path, objs: Iterable[Path]) -> None:
    objs_list = sorted(set(objs))
    out_lib.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = out_lib.with_suffix(".a.manifest")
    manifest_text = "\n".join(str(o) for o in objs_list) + "\n"
    if out_lib.exists() and manifest_path.exists():
        lib_mt = out_lib.stat().st_mtime
        if (
            manifest_path.read_text(encoding="utf-8") == manifest_text
            and all(o.stat().st_mtime <= lib_mt for o in objs_list)
        ):
            print(f"[AR  ] {out_lib.name} up-to-date ({len(objs_list)} objs)")
            return
    if out_lib.exists():
        out_lib.unlink()

    # On macOS, libtool -static -filelist handles 1,100+ objects cleanly in one pass.
    if IS_MACOS and shutil.which("libtool"):
        flist = out_lib.with_suffix(".filelist")
        flist.write_text(manifest_text, encoding="utf-8")
        subprocess.run(["libtool", "-static", "-no_warning_for_no_symbols", "-o", str(out_lib), "-filelist", str(flist)], check=True)
    else:
        chunk_size = 120
        for i in range(0, len(objs_list), chunk_size):
            chunk = [str(o) for o in objs_list[i : i + chunk_size]]
            flags = "rcs" if i + chunk_size >= len(objs_list) else "rc"
            subprocess.run([ar, flags, str(out_lib), *chunk], check=True)
        if ranlib:
            subprocess.run([ranlib, str(out_lib)], check=True)

    manifest_path.write_text(manifest_text, encoding="utf-8")
    size_mb = out_lib.stat().st_size / (1024 * 1024)
    print(f"[AR  ] {out_lib} ({len(objs_list)} objs, {size_mb:.2f} MiB)")


def build_nvrm_core(
    ogkm: Path,
    work_dir: Path,
    out_lib: Path,
    cc: str,
    ar: str,
    ranlib: str | None,
    nv_version: str,
    deployment_target: str,
    config: str,
    jobs_n: int,
    verbose: bool,
) -> Path:
    nv_dir = ogkm / "src" / "nvidia"
    src_common = ogkm / "src" / "common"
    gen_dir = work_dir / "nvrm" / "gen"
    obj_dir = work_dir / "nvrm" / "obj"

    write_darwin_version_headers(gen_dir, nv_version)
    nvid_c = generate_nvid_string(gen_dir / "g_nvid_string.c", "NVRM_ID", "UNIX Open Kernel Module", nv_version, config)

    c_srcs, cxx_srcs = parse_srcs_mk(nv_dir / "srcs.mk")
    if cxx_srcs:
        raise RuntimeError(f"Unexpected SRCS_CXX in src/nvidia/srcs.mk: {cxx_srcs}")

    spdm_srcs, spdm_incs, spdm_defs = parse_openspdm_mk(nv_dir / "src/libraries/libspdm/nvidia/openspdm.mk")
    mbedtls_ver = parse_mbedtls_version(nv_dir)

    # Upstream OGKM requires -O2 to stay within XNU's 16 KiB kernel stack on deep RMAPI/MMU walks.
    opt_flags = ["-O2", "-g"] if config.lower() == "debug" else ["-O2"]
    base_flags = [
        f"--target=x86_64-apple-macos{deployment_target}",
        "-mkernel",
        "-ffreestanding",
        "-fno-common",
        "-fno-strict-aliasing",
        "-fno-stack-protector",
        "-mno-red-zone",
        "-msoft-float",
        "-mno-mmx",
        "-mno-sse",
        "-mno-sse2",
        "-mno-3dnow",
        "-mno-avx",
        "-fno-jump-tables",
        "-fvisibility=hidden",
        "-std=gnu11",
        *opt_flags,
        "-include", str(src_common / "sdk/nvidia/inc/cpuopsys.h"),
        "-I", str(gen_dir),
        "-I", str(nv_dir / "kernel/inc"),
        "-I", str(nv_dir / "interface"),
        "-I", str(src_common / "sdk/nvidia/inc"),
        "-I", str(src_common / "sdk/nvidia/inc/hw"),
        "-I", str(nv_dir / "arch/nvalloc/common/inc"),
        "-I", str(nv_dir / "arch/nvalloc/common/inc/gsp"),
        "-I", str(nv_dir / "arch/nvalloc/common/inc/deprecated"),
        "-I", str(nv_dir / "arch/nvalloc/unix/include"),
        "-I", str(nv_dir / "inc"),
        "-I", str(nv_dir / "inc/os"),
        "-I", str(src_common / "shared/inc"),
        "-I", str(src_common / "inc"),
        "-I", str(src_common / "uproc/os/libos-v2.0.0/include"),
        "-I", str(src_common / "uproc/os/common/include"),
        "-I", str(src_common / "inc/swref"),
        "-I", str(src_common / "inc/swref/published"),
        "-I", str(nv_dir / "generated"),
        "-I", str(src_common / "nvswitch/kernel/inc"),
        "-I", str(src_common / "nvswitch/interface"),
        "-I", str(src_common / "nvswitch/common/inc"),
        "-I", str(src_common / "inc/displayport"),
        "-I", str(src_common / "nvlink/interface"),
        "-I", str(src_common / "nvlink/inband/interface"),
        "-I", str(nv_dir / "src/mm/uvm/interface"),
        "-I", str(nv_dir / "inc/libraries"),
        "-I", str(nv_dir / "src/libraries"),
        "-I", str(nv_dir / "inc/kernel"),
        "-I", str(src_common / "mbedtls" / mbedtls_ver / "include"),
        "-I", str(src_common / "mbedtls" / mbedtls_ver / "nvidia"),
        "-DMBEDTLS_USER_CONFIG_FILE=<nvrm_mbedtls_config.h>",
        "-DNV_UNIX=1",
        "-DNV_X86_64",
        "-DNV_ARCH_BITS=64",
        "-D_LANGUAGE_C",
        "-D__NO_CTYPE",
        "-DNVRM",
        "-DLOCK_VAL_ENABLED=0",
        "-DPORT_ATOMIC_64_BIT_SUPPORTED=1",
        "-DPORT_IS_KERNEL_BUILD=1",
        "-DPORT_IS_CHECKED_BUILD=0",
        "-DPORT_MODULE_atomic=1",
        "-DPORT_MODULE_core=1",
        "-DPORT_MODULE_cpu=1",
        "-DPORT_MODULE_crypto=1",
        "-DPORT_MODULE_debug=1",
        "-DPORT_MODULE_memory=1",
        "-DPORT_MODULE_safe=1",
        "-DPORT_MODULE_string=1",
        "-DPORT_MODULE_sync=1",
        "-DPORT_MODULE_thread=1",
        "-DPORT_MODULE_time=1",
        "-DPORT_MODULE_util=1",
        "-DPORT_MODULE_example=0",
        "-DPORT_MODULE_mmio=0",
        "-DRS_STANDALONE=0",
        "-DRS_STANDALONE_TEST=0",
        "-DRS_COMPATABILITY_MODE=1",
        "-DRS_PROVIDES_API_STATE=0",
        "-DNV_CONTAINERS_NO_TEMPLATES",
        "-DINCLUDE_NVLINK_LIB",
        "-DINCLUDE_NVSWITCH_LIB",
        "-DNV_PRINTF_STRINGS_ALLOWED=1",
        "-DNV_ASSERT_FAILED_USES_STRINGS=1",
        "-DPORT_ASSERT_FAILED_USES_STRINGS=1",
        "-Werror-implicit-function-declaration",
        "-Wno-unused-parameter",
        "-Wno-format-zero-length",
        "-Wno-unknown-warning-option",
    ]

    spdm_extra: list[str] = []
    for inc in spdm_incs:
        spdm_extra.extend(["-I", str(nv_dir / inc)])
    for d in spdm_defs:
        spdm_extra.append(f"-D{d}")

    jobs: list[tuple[Path, Path, list[str], tuple[Path, ...]]] = []
    for rel in c_srcs:
        norm = rel.replace("\\", "/")
        if norm in DARWIN_SKIP_NVRM_SRCS:
            continue
        src = (nv_dir / norm).resolve()
        obj = make_obj_path(obj_dir, norm)
        extra = spdm_extra if norm in spdm_srcs else []
        jobs.append((src, obj, [cc, *base_flags, *extra, "-c", str(src), "-o", str(obj)], ()))

    jobs.append((nvid_c, obj_dir / "g_nvid_string.o", [cc, *base_flags, "-c", str(nvid_c), "-o", str(obj_dir / "g_nvid_string.o")], ()))
    tgp_bridge = ROOT / "src" / "kernel-darwin" / "nvrm-os" / "src" / "nvrm_tgp_bridge.c"
    if tgp_bridge.is_file():
        tgp_obj = obj_dir / "nvrm_tgp_bridge.o"
        jobs.append((tgp_bridge, tgp_obj, [cc, *base_flags, "-c", str(tgp_bridge), "-o", str(tgp_obj)], ()))
    objs = build_jobs("OGKM-NVRM", jobs, jobs_n, verbose)
    archive_objects(ar, ranlib, out_lib, objs)
    return out_lib


def build_nvkms_core(
    ogkm: Path,
    work_dir: Path,
    out_lib: Path,
    cc: str,
    cxx: str,
    ar: str,
    ranlib: str | None,
    nv_version: str,
    deployment_target: str,
    config: str,
    jobs_n: int,
    verbose: bool,
) -> Path:
    kms_dir = ogkm / "src" / "nvidia-modeset"
    src_common = ogkm / "src" / "common"
    gen_dir = work_dir / "nvkms" / "gen"
    obj_dir = work_dir / "nvkms" / "obj"

    write_darwin_version_headers(gen_dir, nv_version)
    nvid_c = generate_nvid_string(gen_dir / "g_nvid_string.c", "NV_KMS_ID", "UNIX Open Kernel Mode Setting Driver", nv_version, config)
    shader_asms = generate_nvkms_shader_asms(ogkm, gen_dir)

    c_srcs, cxx_srcs = parse_srcs_mk(kms_dir / "srcs.mk")
    # Upstream OGKM requires -O2 to stay within XNU's 16 KiB kernel stack on deep RMAPI/MMU walks.
    opt_flags = ["-O2", "-g"] if config.lower() == "debug" else ["-O2"]

    common_flags = [
        f"--target=x86_64-apple-macos{deployment_target}",
        "-mkernel",
        "-ffreestanding",
        "-fno-common",
        "-fno-strict-aliasing",
        "-fno-stack-protector",
        "-mno-red-zone",
        "-msoft-float",
        "-mno-mmx",
        "-mno-sse",
        "-mno-sse2",
        "-mno-3dnow",
        "-mno-avx",
        "-fno-jump-tables",
        "-fvisibility=hidden",
        *opt_flags,
        "-include", str(src_common / "sdk/nvidia/inc/cpuopsys.h"),
        "-I", str(gen_dir),
        "-I", str(src_common / "sdk/nvidia/inc"),
        "-I", str(src_common / "sdk/nvidia/inc/hw"),
        "-I", str(src_common / "shared/inc"),
        "-I", str(src_common / "inc"),
        "-I", str(src_common / "softfloat/nvidia"),
        "-I", str(src_common / "softfloat/source/include"),
        "-I", str(src_common / "softfloat/source/8086-SSE"),
        "-I", str(src_common / "unix/common/utils/interface"),
        "-I", str(src_common / "unix/common/inc"),
        "-I", str(src_common / "modeset"),
        "-I", str(kms_dir / "os-interface/include"),
        "-I", str(kms_dir / "kapi/interface"),
        "-I", str(ogkm / "src/nvidia/arch/nvalloc/unix/include"),
        "-I", str(kms_dir / "interface"),
        "-I", str(kms_dir / "include"),
        "-I", str(kms_dir / "kapi/include"),
        "-I", str(kms_dir / "generated"),
        "-I", str(src_common / "displayport/inc"),
        "-I", str(src_common / "displayport/inc/dptestutil"),
        "-I", str(src_common / "inc/displayport"),
        "-I", str(src_common / "unix/nvidia-3d/interface"),
        "-I", str(src_common / "unix/nvidia-push/interface"),
        "-I", str(src_common / "unix/nvidia-3d/include"),
        "-I", str(src_common / "unix/nvidia-push/include"),
        "-I", str(src_common / "unix/xzminidec/interface"),
        "-I", str(src_common / "unix/nvidia-headsurface"),
        "-I", str(kms_dir / "src/shaders"),
        "-DNV_UNIX=1",
        "-DNV_X86_64",
        "-DNV_ARCH_BITS=64",
        "-DNDEBUG",
        "-D_LANGUAGE_C",
        "-D__NO_CTYPE",
        "-DNV_CPU_INTRINSICS_KERNEL",
        "-DNVHDMIPKT_RM_CALLS_INTERNAL=0",
        "-DNVHDMIPKT_NVKMS",
        "-DSOFTFLOAT_ROUND_ODD",
        "-DSOFTFLOAT_FAST_DIV32TO16",
        "-DSOFTFLOAT_FAST_DIV64TO32",
        "-DNVT_USE_NVKMS",
        "-DNV_SMG_IN_NVKMS",
        "-DNV_PUSH_IN_KERNEL",
        "-DNV_XZ_CUSTOM_MEM_HOOKS",
        "-DNV_XZ_USE_NVTYPES",
        "-DXZ_DEC_SINGLE",
        "-Wno-sign-compare",
        "-Wno-unused-parameter",
        "-Wno-missing-field-initializers",
        "-Wno-format-zero-length",
        "-Wno-cast-qual",
        "-Wno-unknown-warning-option",
    ]

    c_only = ["-std=gnu11"]
    cxx_only = [
        "-fapple-kext",
        "-fno-use-cxa-atexit",
        "-std=gnu++11",
        "-fno-operator-names",
        "-fno-rtti",
        "-fno-exceptions",
        "-fcheck-new",
    ]

    jobs: list[tuple[Path, Path, list[str], tuple[Path, ...]]] = []
    for rel in c_srcs:
        norm = rel.replace("\\", "/")
        if norm in DARWIN_SKIP_NVKMS_SRCS:
            continue
        src = (kms_dir / norm).resolve()
        obj = make_obj_path(obj_dir, norm)
        jobs.append((src, obj, [cc, *common_flags, *c_only, "-c", str(src), "-o", str(obj)], ()))

    for rel in cxx_srcs:
        norm = rel.replace("\\", "/")
        src = (kms_dir / norm).resolve()
        obj = make_obj_path(obj_dir, norm)
        jobs.append((src, obj, [cxx, *common_flags, *cxx_only, "-c", str(src), "-o", str(obj)], ()))

    jobs.append((nvid_c, obj_dir / "g_nvid_string.o", [cc, *common_flags, *c_only, "-c", str(nvid_c), "-o", str(obj_dir / "g_nvid_string.o")], ()))

    asm_flags = [f"--target=x86_64-apple-macos{deployment_target}", "-c"]
    for asm, xz_path in shader_asms:
        obj = obj_dir / f"{asm.stem}.o"
        jobs.append((asm, obj, [cc, *asm_flags, str(asm), "-o", str(obj)], (xz_path,)))

    objs = build_jobs("OGKM-NVKMS", jobs, jobs_n, verbose)
    archive_objects(ar, ranlib, out_lib, objs)
    return out_lib


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unmodified NVIDIA open-gpu-kernel-modules core for Darwin x86_64.")
    parser.add_argument("--ogkm-root", default=os.environ.get("OGKM_ROOT", str(ROOT / "local" / "references" / "open-gpu-kernel-modules")))
    parser.add_argument("--work-dir", default=os.environ.get("OGKM_WORK_DIR", str(ROOT / "local" / "tmp" / "ogkm_build")))
    parser.add_argument("--out-dir", default=os.environ.get("OGKM_OUT_DIR", str(ROOT / "local" / "tmp" / "ogkm_build" / "lib")))
    parser.add_argument("--deployment-target", default=os.environ.get("MACOSX_DEPLOYMENT_TARGET", "13.0"))
    parser.add_argument("--config", default=os.environ.get("CONFIGURATION", "Release"))
    parser.add_argument("--cc", default=None)
    parser.add_argument("--cxx", default=None)
    parser.add_argument("--ar", default=None)
    parser.add_argument("--jobs", type=int, default=max(1, os.cpu_count() or 4))
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    ogkm = Path(args.ogkm_root).resolve()
    work_dir = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve()

    if not (ogkm / "version.mk").exists():
        raise SystemExit(f"Error: open-gpu-kernel-modules not found at {ogkm}")

    if args.clean and work_dir.exists():
        shutil.rmtree(work_dir)

    cc, cxx, ar, ranlib = resolve_toolchain(args)
    nv_version = parse_version_mk(ogkm)
    print(f"=== Building Unmodified OGKM {nv_version} Core (target=x86_64-apple-macos{args.deployment_target}, config={args.config}, jobs={args.jobs}) ===")
    print(f"  OGKM_ROOT = {ogkm}")
    print(f"  CC        = {cc}")
    print(f"  OUT_DIR   = {out_dir}")

    build_nvrm_core(ogkm, work_dir, out_dir / "libnv_kernel.a", cc, ar, ranlib, nv_version, args.deployment_target, args.config, args.jobs, args.verbose)
    build_nvkms_core(ogkm, work_dir, out_dir / "libnv_modeset_kernel.a", cc, cxx, ar, ranlib, nv_version, args.deployment_target, args.config, args.jobs, args.verbose)
    print("=== OGKM Core Build Complete ===")


if __name__ == "__main__":
    main()
