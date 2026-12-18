#!/usr/bin/env python3
"""Cross-platform build driver for unmodified Mesa NIR, NAK, and NIL headers.

Builds static libraries directly from unmodified upstream Mesa sources
(zero libdrm dependency, zero upstream source patches):
  - libmesa_util.a     (src/c11 + src/util + src/util/blake3 + src/util/format)
  - libnir.a           (src/compiler + src/compiler/nir + Rust C helpers/wrappers)
  - libnvidia_headers.a (src/nouveau/headers pushbuffer tables + nil_format_table)
  - libnak.a           (src/nouveau/compiler C NIR lowering passes)
  - libnak_rs.a        (src/nouveau/compiler/nak Rust compiler + SPH + QMD)
  - libnil_rs.a        (src/nouveau/nil Rust tiling + TIC/image layout)
  - gen/               (generated NIR, NAK, and NIL C headers)

Works identically in:
  1. Xcode / xcodebuild on macOS (invoked by NVMesaNAK target in NVDriver.xcodeproj)
  2. Windows host builds with LLVM-MinGW + portable Rust
"""

from __future__ import annotations

import argparse
import concurrent.futures
import configparser
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATCH_DIR = ROOT / "src" / "userspace" / "nvair2nir" / "patches"
IS_WINDOWS = platform.system() == "Windows"
IS_MACOS = platform.system() == "Darwin"

REQUIRED_WRAP_PREFIXES = (
    "unicode-ident-",
    "proc-macro2-",
    "quote-",
    "syn-",
    "paste-",
    "rustc-hash-",
)

UTIL_SKIP_SRCS = {
    "anon_file.c",
    "disk_cache.c",
    "disk_cache_os.c",
    "fossilize_db.c",
    "mesa_cache_db.c",
    "mesa_cache_db_multipart.c",
    "os_file_notify.c",
    "os_memory_fd.c",
    "os_socket.c",
    "perf/u_trace.c",
}

COMPILER_BINDING_TYPES = [
    "exec_list",
    "exec_node",
    "float_controls",
    "gc_ctx",
    "gl_access_qualifier",
    "gl_frag_result",
    "gl_interp_mode",
    "mesa_shader_stage",
    "gl_subgroup_size",
    "gl_system_value",
    "gl_tess_spacing",
    "gl_varying_slot",
    "gl_vert_attrib",
    "glsl_sampler_dim",
    "glsl_type",
    "glsl_matrix_layout",
    "nir_.*",
    "mesa_scope",
    "mesa_prim",
    "shader_info",
    "tess_primitive_mode",
    "u_printf_info",
    "util_dynarray",
]

UTIL_BINDING_TYPES = [
    "pipe_format",
    "util_format_*",
]

RUST_COMMON_LINTS = [
    "-Awarnings",
    "-Anon_snake_case",
    "-Aunused_imports",
    "-Aunused_variables",
    "-Adead_code",
]


def write_text_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_if_changed(path: Path, text: str) -> bool:
    if path.exists():
        try:
            if path.read_text(encoding="utf-8") == text:
                return False
        except OSError:
            pass
    write_text_lf(path, text)
    return True


def run_checked(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    capture_stdout_to: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    if capture_stdout_to is not None:
        r = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(
                "Command failed ({}): {}\n{}".format(
                    r.returncode, " ".join(cmd), r.stderr[-4000:]
                )
            )
        write_if_changed(capture_stdout_to, r.stdout)
        return r
    r = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(
            "Command failed ({}): {}\n{}\n{}".format(
                r.returncode, " ".join(cmd), r.stdout[-2000:], r.stderr[-4000:]
            )
        )
    return r


def _xcrun_find(tool: str, fallback: str) -> str:
    if IS_MACOS:
        try:
            r = subprocess.run(
                ["xcrun", "--find", tool],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
            )
            out = r.stdout.strip()
            if out:
                return out
        except Exception:
            pass
    return shutil.which(tool) or fallback


def _find_exe(name: str, extra_dirs: list[Path]) -> str:
    suffixes = (".exe", ".cmd", "") if IS_WINDOWS else ("",)
    for d in extra_dirs:
        for suf in suffixes:
            cand = d / (name + suf)
            if cand.is_file():
                return str(cand)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(
        "Required tool '{}' not found in PATH or local toolchains".format(name)
    )


def detect_windows_msvc_env() -> dict[str, str]:
    """Query VS Build Tools vcvars64.bat once to obtain INCLUDE/LIB/PATH for MSVC."""
    env = os.environ.copy()
    if env.get("INCLUDE") and env.get("LIB"):
        return env
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if not vswhere.is_file():
        return env
    try:
        r = subprocess.run(
            [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        vs_path = Path(r.stdout.strip())
        vcvars = vs_path / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if not vcvars.is_file():
            return env
        r2 = subprocess.run(
            ["cmd.exe", "/c", '"{}" >nul && set'.format(vcvars)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        for line in r2.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                env[k] = v
    except Exception:
        pass
    return env


def find_local_mingw_root() -> Path | None:
    base = ROOT / "local" / "tools" / "llvm-mingw"
    if not base.is_dir():
        return None
    if (base / "bin" / "x86_64-w64-mingw32-clang.exe").is_file():
        return base
    for child in sorted(base.iterdir()):
        if child.is_dir() and (child / "bin" / "x86_64-w64-mingw32-clang.exe").is_file():
            return child
    return None


def resolve_toolchain(args: argparse.Namespace) -> dict[str, str]:
    env = detect_windows_msvc_env() if IS_WINDOWS else os.environ.copy()
    local_llvm_bin = ROOT / "local" / "tools" / "llvm" / "bin"
    local_rust_bin = ROOT / "local" / "tools" / "rust" / "cargo" / "bin"
    mingw_root = find_local_mingw_root() if IS_WINDOWS else None

    extra_dirs: list[Path] = []
    if IS_WINDOWS:
        extra_dirs.extend([local_rust_bin, local_llvm_bin])
        if mingw_root is not None:
            extra_dirs.append(mingw_root / "bin")
        if (ROOT / "local" / "tools" / "rust" / "rustup").is_dir():
            env.setdefault("RUSTUP_HOME", str(ROOT / "local" / "tools" / "rust" / "rustup"))
            env.setdefault("CARGO_HOME", str(ROOT / "local" / "tools" / "rust" / "cargo"))
        if local_llvm_bin.is_dir():
            env.setdefault("LIBCLANG_PATH", str(local_llvm_bin))
    elif IS_MACOS:
        for p in (
            Path.home() / ".cargo" / "bin",
            Path("/opt/homebrew/bin"),
            Path("/usr/local/bin"),
        ):
            if p.is_dir():
                extra_dirs.append(p)
        env["MACOSX_DEPLOYMENT_TARGET"] = args.min_macos

    if args.cc:
        cc = args.cc
    elif IS_WINDOWS and mingw_root is not None:
        cc = str(mingw_root / "bin" / "x86_64-w64-mingw32-clang.exe")
    elif IS_WINDOWS:
        cc = str(local_llvm_bin / "clang.exe")
    else:
        cc = _xcrun_find("clang", "clang")

    if args.cxx:
        cxx = args.cxx
    elif IS_WINDOWS and mingw_root is not None:
        cxx = str(mingw_root / "bin" / "x86_64-w64-mingw32-clang++.exe")
    elif IS_WINDOWS:
        cxx = str(local_llvm_bin / "clang++.exe")
    else:
        cxx = _xcrun_find("clang++", "clang++")

    if args.ar:
        ar = args.ar
    elif IS_WINDOWS and mingw_root is not None:
        ar = str(mingw_root / "bin" / "llvm-ar.exe")
    elif IS_WINDOWS:
        ar = str(local_llvm_bin / "llvm-ar.exe")
    else:
        ar = _xcrun_find("ar", "ar")

    rustc = args.rustc or _find_exe("rustc", extra_dirs)
    bindgen = args.bindgen or _find_exe("bindgen", extra_dirs)
    cbindgen = args.cbindgen or _find_exe("cbindgen", extra_dirs)

    if IS_MACOS and not env.get("LIBCLANG_PATH"):
        try:
            dev_dir = subprocess.check_output(
                ["xcode-select", "-p"], text=True
            ).strip()
            for cand in (
                Path(dev_dir) / "Toolchains/XcodeDefault.xctoolchain/usr/lib",
                Path("/Library/Developer/CommandLineTools/usr/lib"),
                Path("/opt/homebrew/opt/llvm/lib"),
                Path("/usr/local/opt/llvm/lib"),
            ):
                if (cand / "libclang.dylib").is_file():
                    env["LIBCLANG_PATH"] = str(cand)
                    break
        except Exception:
            pass

    sdkroot = args.sdkroot or ""
    if IS_MACOS and not sdkroot:
        try:
            sdkroot = subprocess.check_output(
                ["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True
            ).strip()
        except Exception:
            sdkroot = ""

    path_parts = [str(d) for d in extra_dirs if d.is_dir()]
    if env.get("PATH"):
        path_parts.append(env["PATH"])
    env["PATH"] = os.pathsep.join(path_parts)

    return {
        "cc": cc,
        "cxx": cxx,
        "ar": ar,
        "rustc": rustc,
        "bindgen": bindgen,
        "cbindgen": cbindgen,
        "sdkroot": sdkroot,
        "mingw_root": str(mingw_root) if mingw_root else "",
        "env": env,  # type: ignore[dict-item]
    }


def detect_mesa_dir(args: argparse.Namespace) -> Path:
    if args.mesa:
        p = Path(args.mesa).resolve()
        if not (p / "src" / "nouveau" / "compiler" / "nak.h").is_file():
            raise FileNotFoundError("Mesa sources not found at {}".format(p))
        return p
    for cand in (
        ROOT / "mesa",
        ROOT / "local" / "references" / "mesa",
    ):
        if (cand / "src" / "nouveau" / "compiler" / "nak.h").is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Mesa directory not found. Pass --mesa or clone Mesa into 'mesa/'."
    )


def parse_meson_string_list(text: str, var_name: str, files_call: bool = False) -> list[str]:
    if files_call:
        pat = r"(?:^|\n)\s*" + re.escape(var_name) + r"\s*(?:\+?=)\s*files\s*\((.*?)\)"
    else:
        pat = r"(?:^|\n)\s*" + re.escape(var_name) + r"\s*=\s*\[(.*?)\]"
    matches = list(re.finditer(pat, text, re.S))
    if not matches:
        raise RuntimeError("Could not parse {} from meson.build".format(var_name))
    best: list[str] = []
    for m in matches:
        body = re.sub(r"#[^\n]*", "", m.group(1))
        items = re.findall(r"'([^']+)'", body)
        if len(items) > len(best):
            best = items
    return best


def parse_meson_latencies(lat_meson: Path) -> dict[str, list[str]]:
    text = lat_meson.read_text(encoding="utf-8")
    sms_m = re.search(r"_nak_lat_sms\s*=\s*\{(.*?)\}", text, re.S)
    if not sms_m:
        raise RuntimeError("Could not parse _nak_lat_sms from {}".format(lat_meson))
    out: dict[str, list[str]] = {}
    for sm, var in re.findall(r"'([^']+)'\s*:\s*([A-Za-z0-9_]+)", sms_m.group(1)):
        out[sm] = parse_meson_string_list(text, var, files_call=False)
    return out


def fetch_and_extract_crates(mesa: Path, crates_dir: Path) -> dict[str, Path]:
    """Read Mesa subprojects/*.wrap files and ensure the 6 Rust crates are present & SHA-256 verified."""
    crates_dir.mkdir(parents=True, exist_ok=True)
    subprojects = mesa / "subprojects"
    result: dict[str, Path] = {}

    for prefix in REQUIRED_WRAP_PREFIXES:
        matches = sorted(subprojects.glob(prefix + "*-rs.wrap"))
        if not matches:
            raise FileNotFoundError(
                "No wrap file matching {}*-rs.wrap in {}".format(prefix, subprojects)
            )
        wrap_path = matches[0]
        cp = configparser.ConfigParser()
        cp.read(str(wrap_path), encoding="utf-8")
        sec = cp["wrap-file"]
        directory = sec["directory"].strip()
        url = sec["source_url"].strip()
        filename = sec["source_filename"].strip()
        expected_hash = sec["source_hash"].strip().lower()

        crate_key = prefix.rstrip("-").replace("-", "_")
        extracted_dir = crates_dir / directory
        marker = extracted_dir / ".nvdriver_sha256"
        if extracted_dir.is_dir() and marker.is_file():
            if marker.read_text(encoding="utf-8").strip().lower() == expected_hash:
                result[crate_key] = extracted_dir
                continue

        tarball = crates_dir / filename
        need_download = True
        if tarball.is_file():
            h = hashlib.sha256(tarball.read_bytes()).hexdigest().lower()
            if h == expected_hash:
                need_download = False
        if need_download:
            print("[mesa-nak] downloading {} ...".format(filename), flush=True)
            tmp = tarball.with_suffix(tarball.suffix + ".tmp")
            curl_bin = "curl.exe" if IS_WINDOWS else "curl"
            last_err: Exception | None = None
            for attempt in range(4):
                try:
                    run_checked(
                        [
                            curl_bin,
                            "-fsSL",
                            "--connect-timeout",
                            "20",
                            "--retry",
                            "3",
                            "--retry-delay",
                            "2",
                            "-o",
                            str(tmp),
                            url,
                        ]
                    )
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    if tmp.exists():
                        tmp.unlink()
                    time.sleep(1.5 * (attempt + 1))
            if last_err is not None:
                raise last_err
            h = hashlib.sha256(tmp.read_bytes()).hexdigest().lower()
            if h != expected_hash:
                tmp.unlink()
                raise RuntimeError(
                    "SHA-256 mismatch for {}: expected {}, got {}".format(
                        filename, expected_hash, h
                    )
                )
            tmp.replace(tarball)

        if extracted_dir.exists():
            shutil.rmtree(extracted_dir)
        with tarfile.open(str(tarball), "r:gz") as tf:
            if sys.version_info >= (3, 12):
                tf.extractall(str(crates_dir), filter="data")
            else:
                tf.extractall(str(crates_dir))
        if not extracted_dir.is_dir():
            raise RuntimeError("Expected extracted crate directory {}".format(extracted_dir))
        write_text_lf(marker, expected_hash + "\n")
        result[crate_key] = extracted_dir

    return result


def get_common_c_defines(is_windows: bool, is_macos: bool) -> list[str]:
    defs = [
        "-DPACKAGE_VERSION=\"nvdriver\"",
        "-DPACKAGE_BUGREPORT=\"\"",
        "-D__STDC_CONSTANT_MACROS",
        "-D__STDC_FORMAT_MACROS",
        "-D__STDC_LIMIT_MACROS",
        "-DXXH_FORCE_ALIGN_CHECK=0",
        "-DXXH_FORCE_MEMORY_ACCESS=0",
        "-DWITH_XMLCONFIG=0",
        "-DHAVE_GFX_COMPUTE=1",
        "-DHAVE_FUNC_ATTRIBUTE_COLD=1",
        "-DHAVE_FUNC_ATTRIBUTE_CONST=1",
        "-DHAVE_FUNC_ATTRIBUTE_FLATTEN=1",
        "-DHAVE_FUNC_ATTRIBUTE_FORMAT=1",
        "-DHAVE_FUNC_ATTRIBUTE_MALLOC=1",
        "-DHAVE_FUNC_ATTRIBUTE_NORETURN=1",
        "-DHAVE_FUNC_ATTRIBUTE_PACKED=1",
        "-DHAVE_FUNC_ATTRIBUTE_PURE=1",
        "-DHAVE_FUNC_ATTRIBUTE_RETURNS_NONNULL=1",
        "-DHAVE_FUNC_ATTRIBUTE_UNUSED=1",
        "-DHAVE_FUNC_ATTRIBUTE_WARN_UNUSED_RESULT=1",
        "-DHAVE___BUILTIN_BSWAP32=1",
        "-DHAVE___BUILTIN_BSWAP64=1",
        "-DHAVE___BUILTIN_CLZ=1",
        "-DHAVE___BUILTIN_CLZLL=1",
        "-DHAVE___BUILTIN_EXPECT=1",
        "-DHAVE___BUILTIN_FFS=1",
        "-DHAVE___BUILTIN_FFSLL=1",
        "-DHAVE___BUILTIN_POPCOUNT=1",
        "-DHAVE___BUILTIN_POPCOUNTLL=1",
        "-DHAVE___BUILTIN_UNREACHABLE=1",
        "-DHAVE___BUILTIN_TYPES_COMPATIBLE_P=1",
        "-DHAVE___BUILTIN_ADD_OVERFLOW=1",
        "-DHAVE_UINT128=1",
        "-DHAVE_STRTOF=1",
        "-DHAVE_STRUCT_TIMESPEC=1",
        "-DBLAKE3_NO_SSE2",
        "-DBLAKE3_NO_SSE41",
        "-DBLAKE3_NO_AVX2",
        "-DBLAKE3_NO_AVX512",
    ]
    if is_macos:
        defs.extend(
            [
                "-DHAVE_PTHREAD=1",
                "-DHAVE_DLFCN_H=1",
                "-DHAVE_DLADDR=1",
                "-DHAVE_FLOCK=1",
                "-DHAVE_POSIX_MEMALIGN=1",
                "-DHAVE_SYSCONF=1",
                "-DHAVE_SC_PHYS_PAGES=1",
                "-DHAVE_STRTOK_R=1",
                "-DHAVE_STRTOD_L=1",
                "-DHAVE_XLOCALE_H=1",
                "-DHAVE_BSD_QSORT_R=1",
                "-DHAVE_TIMESPEC_GET=1",
                "-DHAVE_MKOSTEMP=1",
                "-DHAVE_DIRENT_D_TYPE=1",
                "-DHAVE_POLL_H=1",
                "-DHAVE_FUNC_ATTRIBUTE_WEAK=1",
            ]
        )
    elif is_windows:
        defs.extend(
            [
                "-D_USE_MATH_DEFINES",
                "-D_CRT_SECURE_NO_WARNINGS",
                "-D_CRT_NONSTDC_NO_DEPRECATE",
                "-DWIN32_LEAN_AND_MEAN",
                "-DNOMINMAX",
                "-DHAVE_QSORT_S=1",
                "-DHAVE_TIMESPEC_GET=1",
            ]
        )
    return defs


def _apply_patch_file(patch_path: Path, cwd: Path) -> None:
    patch_bin = shutil.which("patch")
    env = None
    if patch_bin:
        cmd = [patch_bin, "-p1", "--fuzz=0", "--batch", "-N", "-r", os.devnull, "-i", str(patch_path.resolve())]
    else:
        git_bin = shutil.which("git")
        if not git_bin:
            raise RuntimeError(f"Neither 'patch' nor 'git' found to apply {patch_path.name}")
        cmd = [git_bin, "-c", "core.autocrlf=false", "apply", "--whitespace=nowarn", str(patch_path.resolve())]
        env = os.environ.copy()
        env.pop("GIT_DIR", None)
        env.pop("GIT_WORK_TREE", None)
        env["GIT_CEILING_DIRECTORIES"] = str(cwd.resolve().parent)
    r = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Failed to apply Mesa patch {patch_path.name}:\n{r.stdout}\n{r.stderr}")


def _validate_mesa_patch_rel(patch_name: str, rel: str) -> None:
    if (
        not rel
        or "\\" in rel
        or ".." in Path(rel).parts
        or Path(rel).is_absolute()
        or not rel.startswith("src/nouveau/compiler/")
    ):
        raise RuntimeError(
            f"Mesa patch {patch_name} targets unsupported path '{rel}' (only src/nouveau/compiler/ is overlaid)"
        )


def stage_mesa_patches(mesa: Path, out_dir: Path, patch_dir: Path | None) -> tuple[Path, bool]:
    """Stage src/nouveau/compiler patches into out_dir/patched-mesa without modifying upstream mesa/."""
    orig_nak = mesa / "src" / "nouveau" / "compiler"
    overlay = out_dir / "patched-mesa"
    if patch_dir is None:
        if overlay.exists():
            shutil.rmtree(overlay)
            invalidate_nak_outputs(out_dir)
            print("[mesa-nak] cleared stale patch overlay (building unmodified Mesa)", flush=True)
            return orig_nak, True
        return orig_nak, False
    if not patch_dir.is_dir():
        raise RuntimeError(f"Mesa patch directory not found: {patch_dir}")

    patches = sorted(p for p in patch_dir.glob("*.patch") if p.is_file())
    if not patches:
        if overlay.exists():
            shutil.rmtree(overlay)
            invalidate_nak_outputs(out_dir)
            print("[mesa-nak] cleared stale patch overlay (building unmodified Mesa)", flush=True)
            return orig_nak, True
        return orig_nak, False

    touched: list[str] = []
    seen: set[str] = set()
    hasher = hashlib.sha256()
    for p in patches:
        raw = p.read_bytes()
        hasher.update(p.name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(raw)
        hasher.update(b"\0")
        prev_was_minus = False
        for line in raw.decode("utf-8").splitlines():
            if line.startswith("--- "):
                old_raw = line[4:].split("\t", 1)[0].strip()
                if old_raw != "/dev/null":
                    if not old_raw.startswith("a/"):
                        raise RuntimeError(f"Mesa patch {p.name} has unsupported header line: {line}")
                    _validate_mesa_patch_rel(p.name, old_raw[2:])
                prev_was_minus = True
                continue
            if prev_was_minus and line.startswith("+++ "):
                prev_was_minus = False
                new_raw = line[4:].split("\t", 1)[0].strip()
                if new_raw == "/dev/null":
                    raise RuntimeError(f"Mesa patch {p.name} deletes files (unsupported by overlay)")
                if not new_raw.startswith("b/"):
                    raise RuntimeError(f"Mesa patch {p.name} has unsupported header line: {line}")
                rel = new_raw[2:]
                _validate_mesa_patch_rel(p.name, rel)
                if rel not in seen:
                    seen.add(rel)
                    touched.append(rel)
                continue
            prev_was_minus = False

    for rel in sorted(touched):
        orig = mesa / rel
        if not orig.is_file():
            raise RuntimeError(f"Mesa patch target missing: {orig}")

    # Hash the full copied src/nouveau/compiler tree so upstream edits to untouched files refresh the overlay.
    ignore_suffixes = (".pyc", ".orig", ".rej")
    for src_file in sorted(p for p in orig_nak.rglob("*") if p.is_file()):
        rel_parts = src_file.relative_to(orig_nak).parts
        if "__pycache__" in rel_parts or src_file.name == ".DS_Store" or src_file.name.endswith(ignore_suffixes):
            continue
        hasher.update("/".join(rel_parts).encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(hashlib.sha256(src_file.read_bytes()).digest())

    digest = hasher.hexdigest()
    stamp = overlay / ".stamp"
    staged_nak = overlay / "src" / "nouveau" / "compiler"
    if (
        stamp.is_file()
        and stamp.read_text(encoding="utf-8").strip() == digest
        and all((overlay / rel).is_file() for rel in touched)
    ):
        return staged_nak, False

    if overlay.exists():
        shutil.rmtree(overlay)
    shutil.copytree(
        orig_nak,
        staged_nak,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "*.orig", "*.rej"),
    )
    for p in patches:
        _apply_patch_file(p, overlay)
    invalidate_nak_outputs(out_dir)
    stamp.write_text(digest, encoding="utf-8")
    print(f"[mesa-nak] applied {len(patches)} Mesa patch(es) ({len(touched)} file(s)) -> {overlay}", flush=True)
    return staged_nak, True


def invalidate_nak_outputs(out_dir: Path) -> None:
    for rel in (
        "obj/nak",
        "gen/nouveau/compiler",
        "libnak.a",
        "libnak_rs.a",
        "rust/target/libnak_latencies.rlib",
        "rust/target/libnak_bindings.rlib",
    ):
        p = out_dir / rel
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
    host_dir = out_dir / "rust" / "host"
    if host_dir.is_dir():
        for p in host_dir.glob("*nak_ir_proc*"):
            p.unlink()


def get_include_dirs(mesa: Path, gen: Path, nak_dir: Path | None = None) -> list[Path]:
    dirs = [
        gen,
        gen / "util",
        gen / "util" / "format",
        gen / "compiler",
        gen / "compiler" / "glsl",
        gen / "compiler" / "nir",
        gen / "nouveau" / "headers",
        gen / "nouveau" / "nil",
        mesa / "include",
    ]
    if nak_dir is not None and nak_dir != (mesa / "src" / "nouveau" / "compiler"):
        dirs.append(nak_dir.parents[1])
    dirs.extend([
        mesa / "src",
        mesa / "src" / "util",
        mesa / "src" / "util" / "format",
        mesa / "src" / "compiler",
        mesa / "src" / "compiler" / "nir",
        mesa / "src" / "compiler" / "rust",
        mesa / "src" / "nouveau" / "headers",
        mesa / "src" / "nouveau" / "headers" / "nvidia" / "classes",
        nak_dir if nak_dir is not None else (mesa / "src" / "nouveau" / "compiler"),
        mesa / "src" / "nouveau" / "nil",
    ])
    return dirs


def generate_mesa_sources(
    mesa: Path,
    gen: Path,
    tc: dict[str, str],
    c_defines: list[str],
    clang_target_args: list[str],
    nak_dir: Path | None = None,
) -> dict[str, object]:
    """Run Mesa Python, bindgen, and cbindgen generators (using staged nak_dir when patched)."""
    nak_root = nak_dir if nak_dir is not None else (mesa / "src/nouveau/compiler")
    py = sys.executable
    env: dict[str, str] = tc["env"]  # type: ignore[assignment]
    bindgen = tc["bindgen"]
    cbindgen = tc["cbindgen"]

    for sub in (
        "util/format",
        "util/rust/bindings",
        "util/rust/macro_tmp",
        "compiler/glsl",
        "compiler/nir",
        "compiler/rust",
        "nouveau/headers",
        "nouveau/nil",
        "nouveau/compiler/latencies",
    ):
        (gen / sub).mkdir(parents=True, exist_ok=True)

    if IS_WINDOWS:
        # drm_fourcc.h -> drm.h includes BSD <sys/ioccom.h> on non-Linux; macOS SDK has it natively.
        write_if_changed(gen / "sys/ioccom.h", "#ifndef _SYS_IOCCOM_H_\n#define _SYS_IOCCOM_H_\n#endif\n")

    # 1. Util generators
    t0 = time.time()
    print("[mesa-nak] generating util, compiler, NIR, headers, NIL, and NAK tables...", flush=True)

    fmt_script = mesa / "src/util/format/u_format_table.py"
    fmt_yaml = mesa / "src/util/format/u_format.yaml"
    u_format_gen_h = gen / "util/format/u_format_gen.h"
    u_format_pack_h = gen / "util/format/u_format_pack.h"
    u_format_table_c = gen / "util/format/u_format_table.c"
    format_srgb_c = gen / "util/format_srgb.c"
    shader_stats_h = gen / "util/shader_stats.h"

    if not u_format_gen_h.is_file():
        run_checked([py, str(fmt_script), str(fmt_yaml), "--enums"], capture_stdout_to=u_format_gen_h)
    if not u_format_pack_h.is_file():
        run_checked([py, str(fmt_script), str(fmt_yaml), "--header"], capture_stdout_to=u_format_pack_h)
    if not u_format_table_c.is_file():
        run_checked([py, str(fmt_script), str(fmt_yaml)], capture_stdout_to=u_format_table_c)
    if not format_srgb_c.is_file():
        run_checked([py, str(mesa / "src/util/format_srgb.py")], capture_stdout_to=format_srgb_c)
    if not shader_stats_h.is_file():
        run_checked(
            [
                py,
                str(mesa / "src/util/process_shader_stats.py"),
                str(mesa / "src/util/shader_stats.rnc"),
                str(mesa / "src/util/shader_stats.xml"),
            ],
            capture_stdout_to=shader_stats_h,
        )

    # 2. Compiler + NIR generators
    builtin_types_h = gen / "compiler/builtin_types.h"
    builtin_types_c = gen / "compiler/builtin_types.c"
    ir_expr_h = gen / "compiler/glsl/ir_expression_operation.h"
    if not builtin_types_h.is_file():
        run_checked([py, str(mesa / "src/compiler/builtin_types_h.py"), str(builtin_types_h)])
    if not builtin_types_c.is_file():
        run_checked([py, str(mesa / "src/compiler/builtin_types_c.py"), str(builtin_types_c)])
    if not ir_expr_h.is_file():
        run_checked(
            [py, str(mesa / "src/compiler/glsl/ir_expression_operation.py"), "enum"],
            capture_stdout_to=ir_expr_h,
        )

    nir_dir = mesa / "src/compiler/nir"
    nir_gen = gen / "compiler/nir"
    nir_opcodes_h = nir_gen / "nir_opcodes.h"
    nir_opcodes_c = nir_gen / "nir_opcodes.c"
    nir_builder_opcodes_h = nir_gen / "nir_builder_opcodes.h"
    nir_const_expr_c = nir_gen / "nir_constant_expressions.c"
    nir_intrinsics_h = nir_gen / "nir_intrinsics.h"
    nir_intrinsics_indices_h = nir_gen / "nir_intrinsics_indices.h"
    nir_intrinsics_c = nir_gen / "nir_intrinsics.c"
    nir_opt_algebraic_c = nir_gen / "nir_opt_algebraic.c"

    if not nir_opcodes_h.is_file():
        run_checked([py, str(nir_dir / "nir_opcodes_h.py")], capture_stdout_to=nir_opcodes_h)
    if not nir_opcodes_c.is_file():
        run_checked([py, str(nir_dir / "nir_opcodes_c.py")], capture_stdout_to=nir_opcodes_c)
    if not nir_builder_opcodes_h.is_file():
        run_checked(
            [py, str(nir_dir / "nir_builder_opcodes_h.py")],
            capture_stdout_to=nir_builder_opcodes_h,
        )
    if not nir_const_expr_c.is_file():
        run_checked(
            [py, str(nir_dir / "nir_constant_expressions.py")],
            capture_stdout_to=nir_const_expr_c,
        )
    if not nir_intrinsics_h.is_file():
        run_checked([py, str(nir_dir / "nir_intrinsics_h.py"), "--out", str(nir_intrinsics_h)])
    if not nir_intrinsics_indices_h.is_file():
        run_checked(
            [py, str(nir_dir / "nir_intrinsics_indices_h.py"), "--out", str(nir_intrinsics_indices_h)]
        )
    if not nir_intrinsics_c.is_file():
        run_checked([py, str(nir_dir / "nir_intrinsics_c.py"), "--out", str(nir_intrinsics_c)])
    if not nir_opt_algebraic_c.is_file():
        run_checked([py, str(nir_dir / "nir_opt_algebraic.py"), "--out", str(nir_opt_algebraic_c)])

    # 3. NVIDIA class headers (C + Rust)
    nvh_src = mesa / "src/nouveau/headers"
    nvh_gen = gen / "nouveau/headers"
    nvh_meson_text = (nvh_src / "meson.build").read_text(encoding="utf-8")
    nv_classes = parse_meson_string_list(nvh_meson_text, "nv_classes", files_call=False)
    hwref_gens = parse_meson_string_list(nvh_meson_text, "hwref_gens", files_call=False)

    nvh_c_files: list[Path] = []
    nvh_rs_files: list[Path] = []
    class_parser = nvh_src / "class_parser.py"
    struct_parser = nvh_src / "struct_parser.py"

    gen_jobs: list[tuple[list[str], Path]] = []
    for cl in nv_classes:
        in_h = nvh_src / "nvidia/classes" / (cl + ".h")
        prev_h: Path | None = None
        for prev_cl in nv_classes:
            if prev_cl == cl:
                break
            if prev_cl[-2:] == cl[-2:]:
                prev_h = nvh_src / "nvidia/classes" / (prev_cl + ".h")

        out_h = nvh_gen / ("nv_push_" + cl + ".h")
        out_c = nvh_gen / ("nv_push_" + cl + ".c")
        nvh_c_files.append(out_c)
        if not (out_h.is_file() and out_c.is_file()):
            cmd = [py, str(class_parser), "--in-h", str(in_h)]
            if prev_h is not None:
                cmd.extend(["--prev-in-h", str(prev_h)])
            cmd.extend(["--out-h", str(out_h), "--out-c", str(out_c)])
            gen_jobs.append((cmd, out_c))

        out_rs = nvh_gen / ("nvh_classes_" + cl + ".rs")
        nvh_rs_files.append(out_rs)
        if not out_rs.is_file():
            gen_jobs.append(
                ([py, str(class_parser), "--in-h", str(in_h), "--out-rs", str(out_rs)], out_rs)
            )

        out_rs_mthd = nvh_gen / ("nvh_classes_" + cl + "_mthd.rs")
        nvh_rs_files.append(out_rs_mthd)
        if not out_rs_mthd.is_file():
            cmd = [py, str(class_parser), "--in-h", str(in_h)]
            if prev_h is not None:
                cmd.extend(["--prev-in-h", str(prev_h)])
            cmd.extend(["--out-rs-mthd", str(out_rs_mthd)])
            gen_jobs.append((cmd, out_rs_mthd))

        qmd_h = nvh_src / "nvidia/classes" / (cl + "qmd.h")
        if cl.endswith("c0") and qmd_h.is_file():
            out_rs_qmd = nvh_gen / ("nvh_classes_" + cl + "_qmd.rs")
            nvh_rs_files.append(out_rs_qmd)
            if not out_rs_qmd.is_file():
                gen_jobs.append(
                    (
                        [py, str(struct_parser), "--in-h", str(qmd_h), "--out-rs", str(out_rs_qmd)],
                        out_rs_qmd,
                    )
                )

        tex_h = nvh_src / "nvidia/classes" / (cl + "tex.h")
        if cl.endswith("97") and tex_h.is_file():
            out_rs_tex = nvh_gen / ("nvh_classes_" + cl + "_tex.rs")
            nvh_rs_files.append(out_rs_tex)
            if not out_rs_tex.is_file():
                gen_jobs.append(
                    (
                        [py, str(struct_parser), "--in-h", str(tex_h), "--out-rs", str(out_rs_tex)],
                        out_rs_tex,
                    )
                )

        sph_h = nvh_src / "nvidia/classes" / (cl + "sph.h")
        if sph_h.is_file():
            out_rs_sph = nvh_gen / ("nvh_classes_" + cl + "_sph.rs")
            nvh_rs_files.append(out_rs_sph)
            if not out_rs_sph.is_file():
                gen_jobs.append(
                    (
                        [py, str(struct_parser), "--in-h", str(sph_h), "--out-rs", str(out_rs_sph)],
                        out_rs_sph,
                    )
                )

    if gen_jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
            futs = [ex.submit(run_checked, cmd, None, env) for cmd, _ in gen_jobs]
            for fut in futs:
                fut.result()

    nv_push_class_dump_h = nvh_gen / "nv_push_class_dump.h"
    if not nv_push_class_dump_h.is_file():
        run_checked(
            [
                py,
                str(nvh_src / "nv_push_class_dump_h.py"),
                "--classes",
                " ".join(nv_classes) + " ",
                "--out-h",
                str(nv_push_class_dump_h),
            ],
            env=env,
        )

    for fam_gen in hwref_gens:
        fam, gname = fam_gen.split("/", 1)
        in_mmu = nvh_src / "nvidia/hwref" / fam / gname / "dev_mmu.h"
        out_mmu = nvh_gen / ("nvh_hwref_" + gname + "_mmu.rs")
        nvh_rs_files.append(out_mmu)
        if not out_mmu.is_file():
            run_checked(
                [
                    bindgen,
                    str(in_mmu),
                    "--allowlist-var",
                    "NV_MMU_.*",
                    "-o",
                    str(out_mmu),
                    "--",
                ]
                + clang_target_args,
                env=env,
            )

    nvh_lib_rs = nvh_gen / "lib.rs"
    if not nvh_lib_rs.is_file():
        run_checked(
            [py, str(nvh_src / "lib_rs_gen.py"), "--out-rs", str(nvh_lib_rs)]
            + [str(p) for p in nvh_rs_files],
            env=env,
        )

    # 4. NIL header (nil.h via cbindgen) & format table
    nil_src = mesa / "src/nouveau/nil"
    nil_gen = gen / "nouveau/nil"
    nil_fmt_h = nil_gen / "nil_format_table.h"
    nil_fmt_c = nil_gen / "nil_format_table.c"
    if not (nil_fmt_h.is_file() and nil_fmt_c.is_file()):
        run_checked(
            [
                py,
                str(nil_src / "nil_format_table_gen.py"),
                "--csv",
                str(nil_src / "nil_formats.csv"),
                "--out-h",
                str(nil_fmt_h),
                "--out-c",
                str(nil_fmt_c),
            ],
            env=env,
        )
    nil_h = nil_gen / "nil.h"
    if not nil_h.is_file():
        run_checked(
            [
                cbindgen,
                "-q",
                "--config",
                str(nil_src / "cbindgen.toml"),
                "--lang",
                "c",
                "--output",
                str(nil_h),
                "--",
                str(nil_src / "lib.rs"),
            ],
            env=env,
        )

    # 5. NAK latencies & nak_nir_algebraic.c
    lat_src = nak_root / "latencies"
    lat_gen = gen / "nouveau/compiler/latencies"
    lat_sms = parse_meson_latencies(lat_src / "meson.build")
    lat_gen_py = lat_src / "lat_rs_gen.py"
    for sm, csvs in lat_sms.items():
        out_sm_rs = lat_gen / (sm + ".rs")
        csv_paths = [lat_src / sm / c for c in csvs]
        stale = (not out_sm_rs.is_file()) or any(
            dep.stat().st_mtime > out_sm_rs.stat().st_mtime for dep in [lat_gen_py] + csv_paths
        )
        if stale:
            run_checked(
                [py, str(lat_gen_py)]
                + [str(cp) for cp in csv_paths]
                + ["-p", str(nvh_src), "--out-rs", str(out_sm_rs), "--sm", sm],
                env=env,
            )
    lat_lib_rs = lat_gen / "lib.rs"
    lib_gen_py = lat_src / "lib_rs_gen.py"
    if (not lat_lib_rs.is_file()) or lib_gen_py.stat().st_mtime > lat_lib_rs.stat().st_mtime:
        run_checked(
            [
                py,
                str(lib_gen_py),
                "-p",
                str(nvh_src),
                "--out-rs",
                str(lat_lib_rs),
            ]
            + list(lat_sms.keys()),
            env=env,
        )

    nak_alg_c = gen / "nouveau/compiler/nak_nir_algebraic.c"
    nak_alg_py = nak_root / "nak_nir_algebraic.py"
    if (not nak_alg_c.is_file()) or nak_alg_py.stat().st_mtime > nak_alg_c.stat().st_mtime:
        run_checked(
            [
                py,
                str(nak_alg_py),
                "-p",
                str(nir_dir),
                "--out",
                str(nak_alg_c),
            ],
            env=env,
        )

    # 6. Bindgen wrappers: util_bindings, compiler bindings, nak_bindings (DRM-free!)
    inc_flags = ["-I" + str(d) for d in get_include_dirs(mesa, gen)]
    bindgen_clang_args = clang_target_args + c_defines + ["-DMESA_BINDGEN=1"] + inc_flags
    if IS_WINDOWS and tc.get("mingw_root"):
        mingw_inc = Path(tc["mingw_root"]) / "x86_64-w64-mingw32" / "include"
        if mingw_inc.is_dir():
            bindgen_clang_args.extend(["-isystem", str(mingw_inc)])
    elif IS_WINDOWS and env.get("INCLUDE"):
        for inc in env["INCLUDE"].split(os.pathsep):
            if inc:
                bindgen_clang_args.extend(["-isystem", inc])

    bindgen_base_args = [
        "--wrap-unsafe-ops",
        "--raw-line",
        "#![allow(clippy::all)]",
        "--raw-line",
        "#![allow(warnings)]",
        "--raw-line",
        "#![allow(unsafe_op_in_unsafe_fn)]",
        "--no-prepend-enum-name",
    ]

    util_bindings_rs = gen / "util/rust/bindings/util_bindings.rs"
    util_bindings_c = gen / "util/rust/util_bindings.c"
    shutil.copyfile(
        str(mesa / "src/util/rust/bindings/lib.rs"),
        str(gen / "util/rust/bindings/lib.rs"),
    )
    if not (util_bindings_rs.is_file() and util_bindings_c.is_file()):
        cmd = [bindgen, str(mesa / "src/util/rust/util_bindgen.h")] + bindgen_base_args + [
            "--allowlist-function",
            "util_.*format_.*",
            "--rustified-enum",
            "pipe_format",
            "--rustified-enum",
            "util_format_layout",
            "--allowlist-var",
            "PIPE_FORMAT_.*",
            "--clang-macro-fallback",
            "--clang-macro-fallback-build-dir",
            str(gen / "util/rust/macro_tmp"),
            "--experimental",
            "--wrap-static-fns",
            "--wrap-static-fns-path",
            str(util_bindings_c),
            "--wrap-static-fns-suffix",
            "_mesa_util_rs_extern",
            "-o",
            str(util_bindings_rs),
        ]
        for t in UTIL_BINDING_TYPES:
            cmd.extend(["--allowlist-type", t])
        cmd.append("--")
        cmd.extend(bindgen_clang_args)
        run_checked(cmd, env=env)

    compiler_bindings_rs = gen / "compiler/rust/bindings.rs"
    compiler_bindings_c = gen / "compiler/rust/bindings.c"
    for rs_src in (mesa / "src/compiler/rust").glob("*.rs"):
        if rs_src.name == "bindings.rs":
            continue
        shutil.copyfile(str(rs_src), str(gen / "compiler/rust" / rs_src.name))
    if not (compiler_bindings_rs.is_file() and compiler_bindings_c.is_file()):
        cmd = [bindgen, str(mesa / "src/compiler/rust/bindings.h")] + bindgen_base_args + [
            "--raw-line",
            "use mesa_util::format::pipe_format;",
            "--allowlist-var",
            "NIR_.*",
            "--allowlist-var",
            "nir_.*_infos",
            "--allowlist-var",
            "rust_.*",
            "--allowlist-function",
            "glsl_.*",
            "--allowlist-function",
            "_mesa_shader_stage_to_string",
            "--allowlist-function",
            "_mesa_.*half.*",
            "--allowlist-function",
            "_mesa_.*float16.*",
            "--allowlist-function",
            "nir_.*",
            "--allowlist-function",
            "compiler_rs.*",
            "--allowlist-function",
            "u_memstream.*",
            "--allowlist-function",
            "util_dynarray.*",
            "--allowlist-type",
            "u_memstream",
            "--with-derive-default",
            "--experimental",
            "--wrap-static-fns",
            "--wrap-static-fns-path",
            str(compiler_bindings_c),
            "--wrap-static-fns-suffix",
            "_compiler_rs_extern",
            "-o",
            str(compiler_bindings_rs),
        ]
        for t in UTIL_BINDING_TYPES:
            cmd.extend(["--blocklist-type", t])
        for t in COMPILER_BINDING_TYPES:
            cmd.extend(["--allowlist-type", t])
        cmd.append("--")
        cmd.extend(bindgen_clang_args)
        run_checked(cmd, env=env)

    nak_bindings_rs = gen / "nouveau/compiler/nak_bindings.rs"
    if not nak_bindings_rs.is_file():
        nak_inc_flags = ["-I" + str(d) for d in get_include_dirs(mesa, gen, nak_root)]
        nak_bindgen_clang_args = clang_target_args + c_defines + ["-DMESA_BINDGEN=1"] + nak_inc_flags
        if IS_WINDOWS and tc.get("mingw_root"):
            mingw_inc = Path(tc["mingw_root"]) / "x86_64-w64-mingw32" / "include"
            if mingw_inc.is_dir():
                nak_bindgen_clang_args.extend(["-isystem", str(mingw_inc)])
        elif IS_WINDOWS and env.get("INCLUDE"):
            for inc in env["INCLUDE"].split(os.pathsep):
                if inc:
                    nak_bindgen_clang_args.extend(["-isystem", str(inc)])
        cmd = [bindgen, str(nak_root / "nak_private.h")] + bindgen_base_args + [
            "--raw-line",
            "use compiler::bindings::*;",
            "--allowlist-type",
            "nak_.*",
            "--allowlist-type",
            "nv_device_.*",
            "--allowlist-type",
            "nv_zcull_device_info",
            "--allowlist-var",
            "NAK_.*",
            "--allowlist-function",
            "nak_.*",
            "--blocklist-type",
            "glsl_.*",
            "--blocklist-type",
            "pipe_format.*",
            "--blocklist-type",
            "gl_frag_depth_layout",
            "--with-derive-default",
            "-o",
            str(nak_bindings_rs),
        ]
        for t in COMPILER_BINDING_TYPES:
            cmd.extend(["--blocklist-type", t])
        cmd.append("--")
        cmd.extend(nak_bindgen_clang_args)
        run_checked(cmd, env=env)

    nil_bindings_rs = gen / "nouveau/nil/nil_bindings.rs"
    if not nil_bindings_rs.is_file():
        cmd = [bindgen, str(nil_src / "nil_bindings.h")] + bindgen_base_args + [
            "--allowlist-function",
            "drm_format_mod_block_linear_2D",
            "--allowlist-function",
            "drm_mod_is_nvidia",
            "--allowlist-type",
            "nil_format_support_flags",
            "--allowlist-type",
            "nv_device_info",
            "--allowlist-type",
            "nv_device_type",
            "--allowlist-type",
            "nv_zcull_device_info",
            "--allowlist-type",
            "pipe_swizzle",
            "--allowlist-var",
            "nil_format_table",
            "--allowlist-var",
            "drm_format_mod_invalid",
            "--allowlist-var",
            "drm_format_mod_linear",
            "-o",
            str(nil_bindings_rs),
            "--",
        ] + bindgen_clang_args
        run_checked(cmd, env=env)

    print("[mesa-nak] codegen complete in {:.1f}s".format(time.time() - t0), flush=True)

    return {
        "u_format_table_c": u_format_table_c,
        "format_srgb_c": format_srgb_c,
        "builtin_types_c": builtin_types_c,
        "nir_opcodes_c": nir_opcodes_c,
        "nir_const_expr_c": nir_const_expr_c,
        "nir_intrinsics_c": nir_intrinsics_c,
        "nir_opt_algebraic_c": nir_opt_algebraic_c,
        "nvh_c_files": nvh_c_files,
        "nvh_lib_rs": nvh_lib_rs,
        "lat_lib_rs": lat_lib_rs,
        "nak_alg_c": nak_alg_c,
        "util_bindings_c": util_bindings_c,
        "compiler_bindings_c": compiler_bindings_c,
        "nak_bindings_rs": nak_bindings_rs,
        "nil_fmt_c": nil_fmt_c,
        "nil_bindings_rs": nil_bindings_rs,
    }


def compile_c_archive(
    name: str,
    sources: list[tuple[Path, list[str]]],
    out_archive: Path,
    obj_dir: Path,
    tc: dict[str, str],
    base_c_flags: list[str],
    base_cxx_flags: list[str],
    jobs: int,
) -> None:
    obj_dir.mkdir(parents=True, exist_ok=True)
    cc = tc["cc"]
    cxx = tc["cxx"]
    ar = tc["ar"]
    env: dict[str, str] = tc["env"]  # type: ignore[assignment]

    def compile_one(item: tuple[Path, list[str]]) -> Path:
        src, extra_flags = item
        is_cxx = src.suffix.lower() in (".cpp", ".cc", ".cxx")
        compiler = cxx if is_cxx else cc
        flags = (base_cxx_flags if is_cxx else base_c_flags) + extra_flags
        key = hashlib.sha256(
            (str(src.resolve()) + "\0" + "\0".join(flags)).encode("utf-8")
        ).hexdigest()[:16]
        obj = obj_dir / "{}_{}.o".format(src.stem, key)
        if obj.is_file() and obj.stat().st_mtime >= src.stat().st_mtime:
            return obj
        cmd = [compiler] + flags + ["-c", str(src), "-o", str(obj)]
        run_checked(cmd, env=env)
        return obj

    t0 = time.time()
    objs: list[Path] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(compile_one, item) for item in sources]
        for fut in futs:
            objs.append(fut.result())

    if out_archive.exists():
        out_archive.unlink()
    # Pass object list via response file to avoid Windows command-line length limits
    rsp = obj_dir / (name + ".ar.rsp")
    write_text_lf(rsp, "\n".join('"{}"'.format(str(o).replace("\\", "/")) for o in objs) + "\n")
    if IS_MACOS:
        run_checked([ar, "rcs", str(out_archive)] + [str(o) for o in objs], env=env)
    else:
        run_checked([ar, "rcs", str(out_archive), "@" + str(rsp)], env=env)
    print(
        "[mesa-nak] built {} ({} objs, {:.1f}s)".format(
            out_archive.name, len(objs), time.time() - t0
        ),
        flush=True,
    )


def build_rust_crates(
    mesa: Path,
    gen: Path,
    crates: dict[str, Path],
    rust_out: Path,
    out_dir: Path,
    tc: dict[str, str],
    gen_info: dict[str, object],
    config: str,
    target_triple: str | None,
    nak_dir: Path | None = None,
) -> Path:
    nak_root = nak_dir if nak_dir is not None else (mesa / "src/nouveau/compiler")
    rustc = tc["rustc"]
    env: dict[str, str] = tc["env"]  # type: ignore[assignment]
    host_dir = rust_out / "host"
    tgt_dir = rust_out / "target"
    host_dir.mkdir(parents=True, exist_ok=True)
    tgt_dir.mkdir(parents=True, exist_ok=True)

    opt_flags = ["-C", "opt-level=2"] if config == "Release" else ["-C", "opt-level=1", "-C", "debuginfo=2"]
    target_cpu_flags: list[str] = []
    if IS_MACOS and target_triple and target_triple.startswith("x86_64"):
        target_cpu_flags = ["-C", "target-cpu=haswell"]
    target_sig_file = tgt_dir / ".rustc_target_flags.sig"
    target_sig = "\0".join(opt_flags + target_cpu_flags + ([target_triple] if target_triple else []))
    force_target_rebuild = (
        not target_sig_file.is_file() or target_sig_file.read_text(encoding="utf-8").strip() != target_sig
    )
    dylib_prefix = "" if IS_WINDOWS else "lib"
    dylib_ext = ".dll" if IS_WINDOWS else ".dylib"

    def rustc_cmd(
        crate_name: str,
        crate_type: str,
        src: Path,
        out_path: Path,
        edition: str,
        extra: list[str],
        for_target: bool,
    ) -> None:
        if (not (for_target and force_target_rebuild)) and out_path.is_file() and out_path.stat().st_mtime >= src.stat().st_mtime:
            return
        cmd = [
            rustc,
            "--crate-name",
            crate_name,
            "--crate-type",
            crate_type,
            "--edition=" + edition,
        ] + opt_flags + RUST_COMMON_LINTS
        if for_target:
            if target_triple:
                cmd.extend(["--target", target_triple])
            cmd.extend(target_cpu_flags)
        cmd.extend(extra)
        cmd.extend([str(src), "-o", str(out_path)])
        run_checked(cmd, env=env)

    t0 = time.time()
    print("[mesa-nak] compiling Rust proc-macros and NAK crates...", flush=True)

    # Host crates for proc-macros
    r_uident = host_dir / "libunicode_ident.rlib"
    rustc_cmd(
        "unicode_ident",
        "rlib",
        crates["unicode_ident"] / "src/lib.rs",
        r_uident,
        "2018",
        [],
        for_target=False,
    )

    r_pm2 = host_dir / "libproc_macro2.rlib"
    rustc_cmd(
        "proc_macro2",
        "rlib",
        crates["proc_macro2"] / "src/lib.rs",
        r_pm2,
        "2021",
        [
            "--cfg", 'feature="proc-macro"',
            "--cfg", 'feature="default"',
            "--cfg", "use_proc_macro",
            "--cfg", "wrap_proc_macro",
            "-L", "dependency=" + str(host_dir),
            "--extern", "unicode_ident=" + str(r_uident),
        ],
        for_target=False,
    )

    r_quote = host_dir / "libquote.rlib"
    rustc_cmd(
        "quote",
        "rlib",
        crates["quote"] / "src/lib.rs",
        r_quote,
        "2018",
        [
            "--cfg", 'feature="default"',
            "--cfg", 'feature="proc-macro"',
            "-L", "dependency=" + str(host_dir),
            "--extern", "proc_macro2=" + str(r_pm2),
        ],
        for_target=False,
    )

    r_syn = host_dir / "libsyn.rlib"
    rustc_cmd(
        "syn",
        "rlib",
        crates["syn"] / "src/lib.rs",
        r_syn,
        "2021",
        [
            "--cfg", 'feature="default"',
            "--cfg", 'feature="derive"',
            "--cfg", 'feature="parsing"',
            "--cfg", 'feature="printing"',
            "--cfg", 'feature="clone-impls"',
            "--cfg", 'feature="proc-macro"',
            "--cfg", 'feature="quote"',
            "--cfg", 'feature="full"',
            "--cfg", 'feature="visit-mut"',
            "-L", "dependency=" + str(host_dir),
            "--extern", "unicode_ident=" + str(r_uident),
            "--extern", "proc_macro2=" + str(r_pm2),
            "--extern", "quote=" + str(r_quote),
        ],
        for_target=False,
    )

    pm_paste = host_dir / (dylib_prefix + "paste" + dylib_ext)
    rustc_cmd(
        "paste",
        "proc-macro",
        crates["paste"] / "src/lib.rs",
        pm_paste,
        "2018",
        [],
        for_target=False,
    )

    pm_util_proc = host_dir / (dylib_prefix + "mesa_util_proc" + dylib_ext)
    rustc_cmd(
        "mesa_util_proc",
        "proc-macro",
        mesa / "src/util/rust/proc/lib.rs",
        pm_util_proc,
        "2021",
        [
            "-L", "dependency=" + str(host_dir),
            "--extern", "proc_macro2=" + str(r_pm2),
            "--extern", "quote=" + str(r_quote),
            "--extern", "syn=" + str(r_syn),
        ],
        for_target=False,
    )

    r_comp_proc = host_dir / "libcompiler_proc.rlib"
    rustc_cmd(
        "compiler_proc",
        "rlib",
        mesa / "src/compiler/rust/proc/lib.rs",
        r_comp_proc,
        "2021",
        [
            "-L", "dependency=" + str(host_dir),
            "--extern", "proc_macro2=" + str(r_pm2),
            "--extern", "quote=" + str(r_quote),
            "--extern", "syn=" + str(r_syn),
        ],
        for_target=False,
    )

    pm_nak_ir_proc = host_dir / (dylib_prefix + "nak_ir_proc" + dylib_ext)
    rustc_cmd(
        "nak_ir_proc",
        "proc-macro",
        nak_root / "nak/ir_proc.rs",
        pm_nak_ir_proc,
        "2021",
        [
            "-L", "dependency=" + str(host_dir),
            "--extern", "proc_macro2=" + str(r_pm2),
            "--extern", "quote=" + str(r_quote),
            "--extern", "syn=" + str(r_syn),
            "--extern", "compiler_proc=" + str(r_comp_proc),
        ],
        for_target=False,
    )

    # Target crates
    r_rustc_hash = tgt_dir / "librustc_hash.rlib"
    rustc_cmd(
        "rustc_hash",
        "rlib",
        crates["rustc_hash"] / "src/lib.rs",
        r_rustc_hash,
        "2021",
        ["--cfg", 'feature="std"'],
        for_target=True,
    )

    r_util_bind = tgt_dir / "libmesa_util_bindings.rlib"
    rustc_cmd(
        "mesa_util_bindings",
        "rlib",
        gen / "util/rust/bindings/lib.rs",
        r_util_bind,
        "2021",
        [],
        for_target=True,
    )

    r_mesa_util = tgt_dir / "libmesa_util.rlib"
    rustc_cmd(
        "mesa_util",
        "rlib",
        mesa / "src/util/rust/lib.rs",
        r_mesa_util,
        "2021",
        [
            "-L", "dependency=" + str(tgt_dir),
            "-L", "dependency=" + str(host_dir),
            "--extern", "mesa_util_bindings=" + str(r_util_bind),
            "--extern", "mesa_util_proc=" + str(pm_util_proc),
        ],
        for_target=True,
    )

    r_compiler = tgt_dir / "libcompiler.rlib"
    rustc_cmd(
        "compiler",
        "rlib",
        gen / "compiler/rust/lib.rs",
        r_compiler,
        "2021",
        [
            "-L", "dependency=" + str(tgt_dir),
            "-L", "dependency=" + str(host_dir),
            "--extern", "mesa_util=" + str(r_mesa_util),
            "--extern", "mesa_util_proc=" + str(pm_util_proc),
        ],
        for_target=True,
    )

    r_nvh = tgt_dir / "libnvidia_headers.rlib"
    rustc_cmd(
        "nvidia_headers",
        "rlib",
        gen_info["nvh_lib_rs"],  # type: ignore[arg-type]
        r_nvh,
        "2021",
        [],
        for_target=True,
    )

    r_lat = tgt_dir / "libnak_latencies.rlib"
    lat_gen_files = list((gen / "nouveau/compiler/latencies").glob("*.rs"))
    if r_lat.is_file() and any(p.stat().st_mtime > r_lat.stat().st_mtime for p in lat_gen_files):
        r_lat.unlink()
    rustc_cmd(
        "nak_latencies",
        "rlib",
        gen_info["lat_lib_rs"],  # type: ignore[arg-type]
        r_lat,
        "2021",
        [],
        for_target=True,
    )

    r_nak_bind = tgt_dir / "libnak_bindings.rlib"
    rustc_cmd(
        "nak_bindings",
        "rlib",
        gen_info["nak_bindings_rs"],  # type: ignore[arg-type]
        r_nak_bind,
        "2021",
        [
            "-L", "dependency=" + str(tgt_dir),
            "--extern", "compiler=" + str(r_compiler),
        ],
        for_target=True,
    )

    out_nak_rs = out_dir / "libnak_rs.a"
    nak_deps = [
        r_rustc_hash,
        r_compiler,
        r_mesa_util,
        r_nvh,
        r_nak_bind,
        r_lat,
        pm_paste,
        pm_util_proc,
        pm_nak_ir_proc,
    ] + list((nak_root / "nak").glob("*.rs"))
    nak_uptodate = (not force_target_rebuild) and out_nak_rs.is_file() and all(
        p.is_file() and out_nak_rs.stat().st_mtime >= p.stat().st_mtime for p in nak_deps
    )
    if nak_uptodate:
        print("[mesa-nak] {} up to date".format(out_nak_rs.name), flush=True)
    else:
        cmd = [
            rustc,
            "--crate-name",
            "nak_rs",
            "--crate-type",
            "staticlib",
            "--edition=2021",
        ] + opt_flags + RUST_COMMON_LINTS
        if target_triple:
            cmd.extend(["--target", target_triple])
        cmd.extend(target_cpu_flags)
        cmd.extend(
            [
                "-L", "dependency=" + str(tgt_dir),
                "-L", "dependency=" + str(host_dir),
                "--extern", "paste=" + str(pm_paste),
                "--extern", "rustc_hash=" + str(r_rustc_hash),
                "--extern", "compiler=" + str(r_compiler),
                "--extern", "mesa_util=" + str(r_mesa_util),
                "--extern", "mesa_util_proc=" + str(pm_util_proc),
                "--extern", "nvidia_headers=" + str(r_nvh),
                "--extern", "nak_bindings=" + str(r_nak_bind),
                "--extern", "nak_ir_proc=" + str(pm_nak_ir_proc),
                "--extern", "nak_latencies=" + str(r_lat),
                str(nak_root / "nak/lib.rs"),
                "-o",
                str(out_nak_rs),
            ]
        )
        run_checked(cmd, env=env)
        print(
            "[mesa-nak] built {} ({:.1f}s)".format(out_nak_rs.name, time.time() - t0),
            flush=True,
        )

    r_nil_bind = tgt_dir / "libnil_rs_bindings.rlib"
    rustc_cmd(
        "nil_rs_bindings",
        "rlib",
        gen_info["nil_bindings_rs"],  # type: ignore[arg-type]
        r_nil_bind,
        "2021",
        [],
        for_target=True,
    )

    out_nil_rs = out_dir / "libnil_rs.a"
    nil_deps = [
        r_mesa_util,
        r_nvh,
        r_nil_bind,
        pm_paste,
    ] + list((mesa / "src/nouveau/nil").glob("*.rs"))
    nil_uptodate = (not force_target_rebuild) and out_nil_rs.is_file() and all(
        p.is_file() and out_nil_rs.stat().st_mtime >= p.stat().st_mtime for p in nil_deps
    )
    if nil_uptodate:
        print("[mesa-nak] {} up to date".format(out_nil_rs.name), flush=True)
    else:
        t1 = time.time()
        cmd = [
            rustc,
            "--crate-name",
            "nil",
            "--crate-type",
            "staticlib",
            "--edition=2021",
        ] + opt_flags + RUST_COMMON_LINTS
        if target_triple:
            cmd.extend(["--target", target_triple])
        cmd.extend(target_cpu_flags)
        cmd.extend(
            [
                "-L", "dependency=" + str(tgt_dir),
                "-L", "dependency=" + str(host_dir),
                "--extern", "paste=" + str(pm_paste),
                "--extern", "mesa_util=" + str(r_mesa_util),
                "--extern", "nvidia_headers=" + str(r_nvh),
                "--extern", "nil_rs_bindings=" + str(r_nil_bind),
                str(mesa / "src/nouveau/nil/lib.rs"),
                "-o",
                str(out_nil_rs),
            ]
        )
        run_checked(cmd, env=env)
        print(
            "[mesa-nak] built {} ({:.1f}s)".format(out_nil_rs.name, time.time() - t1),
            flush=True,
        )
    if force_target_rebuild:
        write_text_lf(target_sig_file, target_sig + "\n")
    return out_nak_rs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build unmodified Mesa NIR + NAK static libraries.")
    ap.add_argument("--mesa", default=None, help="Path to unmodified Mesa checkout")
    ap.add_argument("--out-dir", default=str(ROOT / "build/mesa-nak"), help="Output directory")
    ap.add_argument("--crates-dir", default=None, help="Cache directory for Mesa Rust crates")
    ap.add_argument("--config", choices=("Debug", "Release"), default="Release")
    ap.add_argument("--min-macos", default="13.0", help="MACOSX_DEPLOYMENT_TARGET on macOS")
    ap.add_argument("--target-triple", default=None, help="Override target triple")
    ap.add_argument("--sdkroot", default=None, help="macOS SDKROOT")
    ap.add_argument("--cc", default=None)
    ap.add_argument("--cxx", default=None)
    ap.add_argument("--ar", default=None)
    ap.add_argument("--rustc", default=None)
    ap.add_argument("--bindgen", default=None)
    ap.add_argument("--cbindgen", default=None)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument(
        "--patch-dir",
        default=os.environ.get("MESA_PATCH_DIR", str(DEFAULT_PATCH_DIR) if DEFAULT_PATCH_DIR.is_dir() else ""),
        help="Directory of *.patch files overlaid onto src/nouveau/compiler/ (empty to disable)",
    )
    args = ap.parse_args(argv)

    mesa = detect_mesa_dir(args)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.crates_dir:
        crates_dir = Path(args.crates_dir).resolve()
    elif IS_WINDOWS:
        crates_dir = (ROOT / "local" / "mesa-crates").resolve()
    else:
        crates_dir = (ROOT / "mesa-crates").resolve()

    tc = resolve_toolchain(args)

    target_triple = args.target_triple
    if target_triple is None:
        if IS_MACOS:
            target_triple = "x86_64-apple-darwin"
        elif IS_WINDOWS and tc.get("mingw_root"):
            target_triple = "x86_64-pc-windows-gnu"
        elif IS_WINDOWS:
            target_triple = "x86_64-pc-windows-msvc"

    clang_target_args: list[str] = []
    if IS_MACOS:
        clang_target_args = ["--target=x86_64-apple-macos" + args.min_macos]
        if tc["sdkroot"]:
            clang_target_args.extend(["-isysroot", tc["sdkroot"]])
    elif IS_WINDOWS and tc.get("mingw_root"):
        clang_target_args = ["--target=x86_64-w64-windows-gnu", "-mno-ms-bitfields"]
    elif IS_WINDOWS:
        clang_target_args = ["--target=x86_64-pc-windows-msvc"]

    c_defines = get_common_c_defines(IS_WINDOWS, IS_MACOS)
    if args.config == "Release":
        c_defines.append("-DNDEBUG")

    patch_dir = Path(args.patch_dir).resolve() if args.patch_dir else None
    nak_dir, _ = stage_mesa_patches(mesa, out_dir, patch_dir)

    crates = fetch_and_extract_crates(mesa, crates_dir)
    gen = out_dir / "gen"
    gen_info = generate_mesa_sources(mesa, gen, tc, c_defines, clang_target_args, nak_dir=nak_dir)

    inc_flags = ["-I" + str(d) for d in get_include_dirs(mesa, gen)]
    opt_c = ["-O2"] if args.config == "Release" else ["-O0", "-g"]
    cpu_c_flags = ["-march=haswell"] if (IS_MACOS and target_triple and target_triple.startswith("x86_64")) else []
    common_warn_suppress = [
        "-w",
        "-fvisibility=hidden" if not IS_WINDOWS else "-Wno-everything",
    ]
    base_c_flags = (
        clang_target_args
        + cpu_c_flags
        + ["-std=gnu11"]
        + opt_c
        + common_warn_suppress
        + c_defines
        + inc_flags
    )
    base_cxx_flags = (
        clang_target_args
        + cpu_c_flags
        + ["-std=c++17"]
        + opt_c
        + common_warn_suppress
        + c_defines
        + inc_flags
    )
    if IS_WINDOWS:
        base_c_flags.append("-fms-extensions")
        base_cxx_flags.append("-fms-extensions")

    # 1. libmesa_util.a
    util_meson = (mesa / "src/util/meson.build").read_text(encoding="utf-8")
    fmt_meson = (mesa / "src/util/format/meson.build").read_text(encoding="utf-8")
    util_srcs: list[tuple[Path, list[str]]] = []

    c11_dir = mesa / "src/c11/impl"
    util_srcs.append((c11_dir / "time.c", []))
    if IS_WINDOWS:
        util_srcs.append((c11_dir / "threads_win32.c", []))
        util_srcs.append((c11_dir / "threads_win32_tls_callback.cpp", []))
    else:
        util_srcs.append((c11_dir / "threads_posix.c", []))

    for bf in ("blake3.c", "blake3_dispatch.c", "blake3_portable.c"):
        util_srcs.append((mesa / "src/util/blake3" / bf, []))

    for f in parse_meson_string_list(util_meson, "files_mesa_util", files_call=True):
        if not (f.endswith(".c") or f.endswith(".cpp")):
            continue
        if f in UTIL_SKIP_SRCS:
            continue
        util_srcs.append((mesa / "src/util" / f, []))

    util_srcs.append((mesa / "src/util/u_debug_stack.c", []))
    util_srcs.append((mesa / "src/util/u_debug_symbol.c", []))
    if IS_WINDOWS:
        util_srcs.append((mesa / "src/util/cache_ops_null.c", []))
    else:
        util_srcs.append((mesa / "src/util/cache_ops_x86.c", ["-msse2"]))
    util_srcs.append((mesa / "src/util/streaming-load-memcpy.c", ["-msse4.1"]))
    util_srcs.append((gen_info["format_srgb_c"], []))  # type: ignore[arg-type]

    for f in parse_meson_string_list(fmt_meson, "files_mesa_format", files_call=True):
        if f.endswith(".c"):
            util_srcs.append((mesa / "src/util/format" / f, []))
    util_srcs.append((gen_info["u_format_table_c"], []))  # type: ignore[arg-type]
    util_srcs.append((gen_info["util_bindings_c"], []))  # type: ignore[arg-type]

    compile_c_archive(
        "mesa_util",
        util_srcs,
        out_dir / "libmesa_util.a",
        out_dir / "obj/mesa_util",
        tc,
        base_c_flags,
        base_cxx_flags,
        args.jobs,
    )

    # 2. libnir.a (includes libcompiler + libnir + Rust C helpers & inline wrappers)
    comp_meson = (mesa / "src/compiler/meson.build").read_text(encoding="utf-8")
    nir_meson = (mesa / "src/compiler/nir/meson.build").read_text(encoding="utf-8")
    nir_srcs: list[tuple[Path, list[str]]] = []

    for f in parse_meson_string_list(comp_meson, "files_libcompiler", files_call=True):
        if f.endswith(".c") or f.endswith(".cpp"):
            nir_srcs.append((mesa / "src/compiler" / f, []))
    nir_srcs.append((gen_info["builtin_types_c"], []))  # type: ignore[arg-type]
    nir_srcs.append((mesa / "src/compiler/rust/rust_helpers.c", []))
    nir_srcs.append((gen_info["compiler_bindings_c"], []))  # type: ignore[arg-type]

    for f in parse_meson_string_list(nir_meson, "files_libnir", files_call=True):
        if f.endswith(".c") or f.endswith(".cpp"):
            nir_srcs.append((mesa / "src/compiler/nir" / f, []))
    for key in ("nir_opcodes_c", "nir_const_expr_c", "nir_intrinsics_c", "nir_opt_algebraic_c"):
        nir_srcs.append((gen_info[key], []))  # type: ignore[arg-type]

    compile_c_archive(
        "nir",
        nir_srcs,
        out_dir / "libnir.a",
        out_dir / "obj/nir",
        tc,
        base_c_flags,
        base_cxx_flags,
        args.jobs,
    )

    # 3. libnvidia_headers.a (pushbuffer tables + NIL format table)
    nvh_srcs: list[tuple[Path, list[str]]] = [
        (mesa / "src/nouveau/headers/nv_push.c", []),
        (gen_info["nil_fmt_c"], []),  # type: ignore[list-item]
    ]
    for cf in gen_info["nvh_c_files"]:  # type: ignore[attr-defined]
        nvh_srcs.append((cf, []))
    compile_c_archive(
        "nvidia_headers",
        nvh_srcs,
        out_dir / "libnvidia_headers.a",
        out_dir / "obj/nvidia_headers",
        tc,
        base_c_flags,
        base_cxx_flags,
        args.jobs,
    )

    # 4. libnak.a (NAK C NIR lowering passes)
    nak_meson = (nak_dir / "meson.build").read_text(encoding="utf-8")
    nak_srcs: list[tuple[Path, list[str]]] = []
    for f in parse_meson_string_list(nak_meson, "libnak_c_files", files_call=True):
        if f.endswith(".c"):
            nak_srcs.append((nak_dir / f, []))
    nak_srcs.append((gen_info["nak_alg_c"], []))  # type: ignore[arg-type]
    nak_inc_flags = ["-I" + str(d) for d in get_include_dirs(mesa, gen, nak_dir)]
    nak_c_flags = (
        clang_target_args
        + cpu_c_flags
        + ["-std=gnu11"]
        + opt_c
        + common_warn_suppress
        + c_defines
        + nak_inc_flags
        + (["-fms-extensions"] if IS_WINDOWS else [])
    )
    compile_c_archive(
        "nak",
        nak_srcs,
        out_dir / "libnak.a",
        out_dir / "obj/nak",
        tc,
        nak_c_flags,
        base_cxx_flags,
        args.jobs,
    )

    # 5. libnak_rs.a (Rust staticlib)
    build_rust_crates(
        mesa,
        gen,
        crates,
        out_dir / "rust",
        out_dir,
        tc,
        gen_info,
        args.config,
        target_triple,
        nak_dir=nak_dir,
    )

    print("[mesa-nak] ALL Mesa NIR + NAK artifacts ready in {}".format(out_dir), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
