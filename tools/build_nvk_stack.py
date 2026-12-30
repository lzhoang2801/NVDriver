#!/usr/bin/env python3
"""Build NVK.bundle with the Vulkan ICD and Zink OpenGL bridge."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import plistlib
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from build_mesa_nak import get_common_c_defines, run_checked, write_if_changed

REPO_ROOT = Path(__file__).resolve().parents[1]
NVK_DIR = REPO_ROOT / "src/userspace/nvk"
ZINK_FE_SRC = NVK_DIR / "zink"
NVKMD_DARWIN_DIR = NVK_DIR / "nvkmd_darwin"
SHIMS_DIR = NVK_DIR / "nvk_darwin_shims"
NVGEFORCE_INC = REPO_ROOT / "src/kernel-darwin/nvgeforce/include"
# Zink opens this name via @rpath. The ICD is also the bundle executable.
ICD_NAME = "libvulkan.1.dylib"


def generate(jobs, gen: Path, workers: int) -> None:
    # Mesa generators import sibling modules and include other XML files.
    inputs = set()
    directories = set()
    for cmd, outputs, _, _ in jobs:
        for path in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
        for arg in cmd:
            path = Path(arg)
            if not path.is_absolute() or path in outputs:
                continue
            if path.is_dir():
                directories.add(path)
            elif path.is_file():
                inputs.add(path)
                if path.suffix in (".py", ".xml"):
                    directories.add(path.parent)
    for directory in directories:
        for pattern in ("*.py", "*.xml", "*.mako"):
            inputs.update(directory.glob(pattern))
    digest = hashlib.sha256(repr(jobs).encode())
    for path in sorted(inputs):
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    stamp = gen / "codegen.sha256"
    if stamp.exists() and stamp.read_text() == digest.hexdigest() and all(
        path.is_file() and path.stat().st_size for _, outputs, _, _ in jobs for path in outputs
    ):
        return
    stamp.unlink(missing_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(run_checked, cmd, cwd=cwd, capture_stdout_to=stdout) for cmd, _, stdout, cwd in jobs]
        for task in tasks:
            task.result()
    stamp.write_text(digest.hexdigest())


def compile_objects(sources, c_flags, cpp_flags, obj_dir: Path, jobs: int) -> list[Path]:
    obj_dir.mkdir(parents=True, exist_ok=True)

    def compile_one(item):
        src, extra = item
        cpp = src.suffix in (".cpp", ".cc", ".mm")
        flags = (cpp_flags if cpp else c_flags) + extra
        key = hashlib.sha256("\0".join([str(src), *flags]).encode()).hexdigest()[:16]
        obj = obj_dir / f"{src.stem}_{key}.o"
        dep = obj.with_suffix(".d")
        if obj.is_file() and dep.is_file():
            files = shlex.split(dep.read_text().replace("\\\n", " ").split(":", 1)[1])
            stamp = obj.stat().st_mtime_ns
            if files and all(os.path.isfile(path) and os.stat(path).st_mtime_ns <= stamp for path in files):
                return obj
        run_checked(["xcrun", "clang++" if cpp else "clang", *flags, "-MMD", "-MF", str(dep),
                     "-c", str(src), "-o", str(obj)])
        return obj

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(compile_one, sources))


def compile_archive(sources, c_flags, cpp_flags, obj_dir: Path, archive: Path, jobs: int, entrypoints=()) -> None:
    objects = compile_objects(sources, c_flags, cpp_flags, obj_dir, jobs)
    if entrypoints:
        symbols = run_checked(["xcrun", "nm", "-gjU", *map(str, objects)]).stdout
        defined = {line[1:] for line in symbols.splitlines() if line.startswith("_")}
        resolved = [(resolve_macos_weak_entrypoints(src, defined), flags) for src, flags in entrypoints]
        objects.extend(compile_objects(resolved, c_flags, cpp_flags, obj_dir, jobs))

    archive.unlink(missing_ok=True)
    run_checked(["ar", "rcs", str(archive), *map(str, objects)])
    print(f"[nvk] {archive.name} ({len(objects)} objects)", flush=True)


def link(args, output: Path, inputs: list[str]) -> None:
    run_checked(["xcrun", "clang++", "-arch", "x86_64", f"-mmacosx-version-min={args.minos}",
                 "-dynamiclib", *args.lto, "-install_name", f"@loader_path/{output.name}",
                 "-Wl,-rpath,@loader_path", "-Wl,-dead_strip", *inputs, "-o", str(output)])
    if output.name != ICD_NAME:
        run_checked(["codesign", "--force", "--sign", args.sign, "--timestamp=none", str(output)])
    print(f"[nvk] {output.name}", flush=True)


def generate_nvk(py: str, mesa: Path, gen: Path, workers: int) -> None:
    vk_xml = mesa / "src/vulkan/registry/vk.xml"
    vk_util = mesa / "src/vulkan/util"
    vk_rt = mesa / "src/vulkan/runtime"
    spv_dir = mesa / "src/compiler/spirv"
    nvk_dir = mesa / "src/nouveau/vulkan"

    write_if_changed(gen / "git_sha1.h", '#define MESA_GIT_SHA1 " (nvdriver-nvkmd-darwin)"\n')
    driconf_h = gen / "util/driconf_static.h"
    jobs = [
        ([py, str(mesa / "src/util/driconf_static.py"), str(mesa / "src/util/00-mesa-defaults.conf"),
          str(nvk_dir / "00-nvk-defaults.conf"), str(driconf_h)], [driconf_h]),
        (
            [py, str(spv_dir / "vtn_gather_types_c.py"), str(spv_dir / "spirv.core.grammar.json"),
             str(gen / "compiler/spirv/vtn_gather_types.c")],
            [gen / "compiler/spirv/vtn_gather_types.c"],
        ),
        (
            [py, str(spv_dir / "spirv_info_gen.py"), "--json", str(spv_dir / "spirv.core.grammar.json"),
             "--out-h", str(gen / "compiler/spirv/spirv_info.h"),
             "--out-c", str(gen / "compiler/spirv/spirv_info.c")],
            [gen / "compiler/spirv/spirv_info.h", gen / "compiler/spirv/spirv_info.c"],
        ),
        (
            [py, str(spv_dir / "vtn_generator_ids_h.py"), str(spv_dir / "spir-v.xml"),
             str(gen / "compiler/spirv/vtn_generator_ids.h")],
            [gen / "compiler/spirv/vtn_generator_ids.h"],
        ),
        (
            [py, str(vk_util / "vk_dispatch_table_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/util/vk_dispatch_table.c"),
             "--out-h", str(gen / "vulkan/util/vk_dispatch_table.h")],
            [gen / "vulkan/util/vk_dispatch_table.c", gen / "vulkan/util/vk_dispatch_table.h"],
        ),
        (
            [py, str(vk_util / "gen_enum_to_str.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/util/vk_enum_to_str.c"),
             "--out-h", str(gen / "vulkan/util/vk_enum_to_str.h"),
             "--out-d", str(gen / "vulkan/util/vk_enum_defines.h")],
            [gen / "vulkan/util/vk_enum_to_str.c", gen / "vulkan/util/vk_enum_to_str.h",
             gen / "vulkan/util/vk_enum_defines.h"],
        ),
        (
            [py, str(vk_util / "vk_struct_type_cast_gen.py"), "--xml", str(vk_xml),
             "--out", str(gen / "vulkan/util/vk_struct_type_cast.h")],
            [gen / "vulkan/util/vk_struct_type_cast.h"],
        ),
        (
            [py, str(vk_util / "vk_extensions_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/util/vk_extensions.c"),
             "--out-h", str(gen / "vulkan/util/vk_extensions.h")],
            [gen / "vulkan/util/vk_extensions.c", gen / "vulkan/util/vk_extensions.h"],
        ),
        (
            [py, str(vk_util / "vk_entrypoints_gen.py"), "--xml", str(vk_xml), "--proto", "--weak",
             "--out-h", str(gen / "vulkan/runtime/vk_common_entrypoints.h"),
             "--out-c", str(gen / "vulkan/runtime/vk_common_entrypoints.c"),
             "--prefix", "vk_common"],
            [gen / "vulkan/runtime/vk_common_entrypoints.h", gen / "vulkan/runtime/vk_common_entrypoints.c"],
        ),
        (
            [py, str(vk_util / "vk_cmd_queue_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/runtime/vk_cmd_queue.c"),
             "--out-h", str(gen / "vulkan/runtime/vk_cmd_queue.h")],
            [gen / "vulkan/runtime/vk_cmd_queue.c", gen / "vulkan/runtime/vk_cmd_queue.h"],
        ),
        (
            [py, str(vk_util / "vk_entrypoints_gen.py"), "--xml", str(vk_xml), "--proto", "--weak",
             "--out-h", str(gen / "vulkan/runtime/vk_cmd_enqueue_entrypoints.h"),
             "--out-c", str(gen / "vulkan/runtime/vk_cmd_enqueue_entrypoints.c"),
             "--prefix", "vk_cmd_enqueue", "--prefix", "vk_cmd_enqueue_unless_primary"],
            [gen / "vulkan/runtime/vk_cmd_enqueue_entrypoints.h",
             gen / "vulkan/runtime/vk_cmd_enqueue_entrypoints.c"],
        ),
        (
            [py, str(vk_util / "vk_dispatch_trampolines_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/runtime/vk_dispatch_trampolines.c"),
             "--out-h", str(gen / "vulkan/runtime/vk_dispatch_trampolines.h")],
            [gen / "vulkan/runtime/vk_dispatch_trampolines.c",
             gen / "vulkan/runtime/vk_dispatch_trampolines.h"],
        ),
        (
            [py, str(vk_util / "vk_physical_device_features_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/runtime/vk_physical_device_features.c"),
             "--out-h", str(gen / "vulkan/runtime/vk_physical_device_features.h")],
            [gen / "vulkan/runtime/vk_physical_device_features.c",
             gen / "vulkan/runtime/vk_physical_device_features.h"],
        ),
        (
            [py, str(vk_util / "vk_physical_device_properties_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/runtime/vk_physical_device_properties.c"),
             "--out-h", str(gen / "vulkan/runtime/vk_physical_device_properties.h")],
            [gen / "vulkan/runtime/vk_physical_device_properties.c",
             gen / "vulkan/runtime/vk_physical_device_properties.h"],
        ),
        (
            [py, str(vk_util / "vk_physical_device_spirv_caps_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/runtime/vk_physical_device_spirv_caps.c")],
            [gen / "vulkan/runtime/vk_physical_device_spirv_caps.c"],
        ),
        (
            [py, str(vk_util / "vk_synchronization_helpers_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/runtime/vk_synchronization_helpers.c")],
            [gen / "vulkan/runtime/vk_synchronization_helpers.c"],
        ),
        (
            [py, str(vk_rt / "vk_format_info_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/runtime/vk_format_info.c"),
             "--out-h", str(gen / "vulkan/runtime/vk_format_info.h")],
            [gen / "vulkan/runtime/vk_format_info.c", gen / "vulkan/runtime/vk_format_info.h"],
        ),
        (
            [py, str(vk_util / "vk_entrypoints_gen.py"), "--xml", str(vk_xml), "--proto", "--weak",
             "--out-h", str(gen / "nouveau/vulkan/nvk_entrypoints.h"),
             "--out-c", str(gen / "nouveau/vulkan/nvk_entrypoints.c"),
             "--prefix", "nvk"],
            [gen / "nouveau/vulkan/nvk_entrypoints.h", gen / "nouveau/vulkan/nvk_entrypoints.c"],
        ),
        (
            [py, str(nvk_dir / "nvk_drirc_gen.py"),
             "--import-path", str(mesa / "src/util"),
             "--drirc-src", str(gen / "nouveau/vulkan/nvk_drirc.c"),
             "--drirc-hdr", str(gen / "nouveau/vulkan/nvk_drirc.h"),
             "--validate", str(nvk_dir / "00-nvk-defaults.conf")],
            [gen / "nouveau/vulkan/nvk_drirc.c", gen / "nouveau/vulkan/nvk_drirc.h"],
        ),
    ]

    generate([(cmd, outputs, None, None) for cmd, outputs in jobs], gen, workers)


def find_bison() -> tuple[str, int]:
    """Prefer Bison 3 and adapt the grammars for the system Bison 2.3."""
    for cand in (
        os.environ.get("BISON"),
        "/opt/homebrew/opt/bison/bin/bison",
        "/usr/local/opt/bison/bin/bison",
        shutil.which("bison"),
        "/usr/bin/bison",
    ):
        if not cand or not Path(cand).is_file():
            continue
        try:
            out = subprocess.check_output([cand, "--version"], text=True).splitlines()[0]
            m = re.search(r"(\d+)\.(\d+)", out)
            if m:
                major = int(m.group(1))
                if major >= 3:
                    return cand, major
        except Exception:
            pass
    return "/usr/bin/bison", 2


def prepare_bison_grammars(mesa: Path, gen: Path, bison_major: int) -> dict[str, Path]:
    grammars = {
        "glcpp-parse.y": mesa / "src/compiler/glsl/glcpp/glcpp-parse.y",
        "glsl_parser.yy": mesa / "src/compiler/glsl/glsl_parser.yy",
        "program_parse.y": mesa / "src/mesa/program/program_parse.y",
    }
    if bison_major >= 3:
        return grammars
    # Stock macOS /usr/bin/bison 2.3 predates %define api.pure / parse.error verbose
    out_dir = gen / "bison23_grammars"
    out_dir.mkdir(parents=True, exist_ok=True)
    compat: dict[str, Path] = {}
    for name, src in grammars.items():
        g = src.read_text(encoding="utf-8")
        g = g.replace("%define api.pure", "%pure-parser")
        g = g.replace("%define parse.error verbose", "%error-verbose")
        dst = out_dir / name
        write_if_changed(dst, g)
        compat[name] = dst
    return compat


def generate_zink(py: str, mesa: Path, gen: Path, workers: int) -> None:
    bison_bin, major = find_bison()
    grammars = prepare_bison_grammars(mesa, gen, major)
    vk_xml = mesa / "src/vulkan/registry/vk.xml"
    gl_es_xml = mesa / "src/mesa/glapi/glapi/gen/gl_and_es_API.xml"
    gl_api_xml = mesa / "src/mesa/glapi/glapi/gen/gl_API.xml"
    gl_reg_xml = mesa / "src/mesa/glapi/glapi/registry/gl.xml"
    gl_syms = mesa / "src/glx/libgl-symbols.txt"
    xxd_py = mesa / "src/util/xxd.py"
    glsl_dir = mesa / "src/compiler/glsl"
    glapi_gen = mesa / "src/mesa/glapi/glapi/gen"
    nir_dir = mesa / "src/compiler/nir"
    gallium_aux = mesa / "src/gallium/auxiliary"
    zink_dir = mesa / "src/gallium/drivers/zink"

    write_if_changed(gen / "git_sha1.h", '#define MESA_GIT_SHA1 " (nvdriver-nvkmd-darwin-zink)"\n')

    jobs: list[tuple[list[str], list[Path], Path | None, Path | None]] = [
        ([py, str(glsl_dir / "ir_expression_operation.py"), "enum"],
         [gen / "compiler/ir_expression_operation.h"], gen / "compiler/ir_expression_operation.h", None),
        ([py, str(glsl_dir / "ir_expression_operation.py"), "constant"],
         [gen / "compiler/glsl/ir_expression_operation_constant.h"], gen / "compiler/glsl/ir_expression_operation_constant.h", None),
        ([py, str(glsl_dir / "ir_expression_operation.py"), "strings"],
         [gen / "compiler/glsl/ir_expression_operation_strings.h"], gen / "compiler/glsl/ir_expression_operation_strings.h", None),
        ([py, str(xxd_py), str(glsl_dir / "float64.glsl"), str(gen / "compiler/glsl/float64_glsl.h"), "-n", "float64_source"],
         [gen / "compiler/glsl/float64_glsl.h"], None, None),
        ([py, str(xxd_py), str(glsl_dir / "CrossPlatformSettings_piece_all.glsl"), str(gen / "compiler/glsl/cross_platform_settings_piece_all.h"), "-n", "cross_platform_settings_piece_all_header"],
         [gen / "compiler/glsl/cross_platform_settings_piece_all.h"], None, None),
        ([py, str(xxd_py), str(glsl_dir / "bc1.glsl"), str(gen / "compiler/glsl/bc1_glsl.h"), "-n", "bc1_source"],
         [gen / "compiler/glsl/bc1_glsl.h"], None, None),
        ([py, str(xxd_py), str(glsl_dir / "bc4.glsl"), str(gen / "compiler/glsl/bc4_glsl.h"), "-n", "bc4_source"],
         [gen / "compiler/glsl/bc4_glsl.h"], None, None),
        ([py, str(xxd_py), str(glsl_dir / "etc2_rgba_stitch.glsl"), str(gen / "compiler/glsl/etc2_rgba_stitch_glsl.h"), "-n", "etc2_rgba_stitch_source"],
         [gen / "compiler/glsl/etc2_rgba_stitch_glsl.h"], None, None),
        ([py, str(xxd_py), str(glsl_dir / "astc_decoder.glsl"), str(gen / "compiler/glsl/astc_glsl.h"), "-n", "astc_source"],
         [gen / "compiler/glsl/astc_glsl.h"], None, None),
        ([bison_bin, "-o", str(gen / "compiler/glsl/glcpp/glcpp-parse.c"), "-p", "glcpp_parser_",
          f"--defines={gen / 'compiler/glsl/glcpp/glcpp-parse.h'}", str(grammars["glcpp-parse.y"])],
         [gen / "compiler/glsl/glcpp/glcpp-parse.c", gen / "compiler/glsl/glcpp/glcpp-parse.h"], None, None),
        (["/usr/bin/flex", "-o", str(gen / "compiler/glsl/glcpp/glcpp-lex.c"), str(glsl_dir / "glcpp/glcpp-lex.l")],
         [gen / "compiler/glsl/glcpp/glcpp-lex.c"], None, None),
        ([bison_bin, "-o", str(gen / "compiler/glsl/glsl_parser.cpp"), "-p", "_mesa_glsl_",
          f"--defines={gen / 'compiler/glsl/glsl_parser.h'}", str(grammars["glsl_parser.yy"])],
         [gen / "compiler/glsl/glsl_parser.cpp", gen / "compiler/glsl/glsl_parser.h"], None, None),
        (["/usr/bin/flex", "-o", str(gen / "compiler/glsl/glsl_lexer.cpp"), str(glsl_dir / "glsl_lexer.ll")],
         [gen / "compiler/glsl/glsl_lexer.cpp"], None, None),
        ([bison_bin, "-o", str(gen / "mesa/program/program_parse.tab.c"),
          f"--defines={gen / 'mesa/program/program_parse.tab.h'}", str(grammars["program_parse.y"])],
         [gen / "mesa/program/program_parse.tab.c", gen / "mesa/program/program_parse.tab.h"], None, None),
        (["/usr/bin/flex", "-o", str(gen / "mesa/program/lex.yy.c"), str(mesa / "src/mesa/program/program_lexer.l")],
         [gen / "mesa/program/lex.yy.c"], None, None),
        ([py, str(mesa / "src/mesa/glapi/mapi_abi.py"), "--printer", "shared-glapi", "--gl_symbols", str(gl_syms), str(gl_es_xml)],
         [gen / "mesa/glapi/shared-glapi/shared_glapi_mapi_tmp.h"], gen / "mesa/glapi/shared-glapi/shared_glapi_mapi_tmp.h", None),
        ([py, str(glapi_gen / "gl_enums.py"), "-f", str(gl_reg_xml)], [gen / "mesa/main/enums.c"], gen / "mesa/main/enums.c", None),
        ([py, str(glapi_gen / "api_exec_init.py"), "-f", str(gl_es_xml)], [gen / "mesa/main/api_exec_init.c"], gen / "mesa/main/api_exec_init.c", None),
        ([py, str(glapi_gen / "api_exec_decl_h.py"), "-f", str(gl_es_xml)], [gen / "mesa/main/api_exec_decl.h"], gen / "mesa/main/api_exec_decl.h", None),
        ([py, str(glapi_gen / "api_save_init_h.py"), "-f", str(gl_es_xml)], [gen / "mesa/main/api_save_init.h"], gen / "mesa/main/api_save_init.h", None),
        ([py, str(glapi_gen / "api_save_h.py"), "-f", str(gl_es_xml)], [gen / "mesa/main/api_save.h"], gen / "mesa/main/api_save.h", None),
        ([py, str(glapi_gen / "api_beginend_init_h.py"), "-f", str(gl_es_xml)], [gen / "mesa/main/api_beginend_init.h"], gen / "mesa/main/api_beginend_init.h", None),
        ([py, str(glapi_gen / "api_hw_select_init_h.py"), "-f", str(gl_api_xml)], [gen / "mesa/main/api_hw_select_init.h"], gen / "mesa/main/api_hw_select_init.h", None),
        ([py, str(glapi_gen / "gl_table.py"), "-f", str(gl_es_xml), "-m", "dispatch"], [gen / "mesa/main/dispatch.h"], gen / "mesa/main/dispatch.h", None),
        ([py, str(glapi_gen / "marshal_generated_h.py"), str(gl_es_xml), "8"], [gen / "mesa/main/marshal_generated.h"], gen / "mesa/main/marshal_generated.h", None),
        ([py, str(glapi_gen / "unmarshal_table_c.py"), str(gl_es_xml), "8"], [gen / "mesa/main/unmarshal_table.c"], gen / "mesa/main/unmarshal_table.c", None),
        ([py, str(glapi_gen / "api_trace_c.py"), "-f", str(gl_es_xml)], [gen / "mesa/main/api_trace.c"], gen / "mesa/main/api_trace.c", None),
        ([py, str(mesa / "src/mesa/main/format_fallback.py"), str(mesa / "src/mesa/main/formats.csv"), str(gen / "mesa/main/format_fallback.c")],
         [gen / "mesa/main/format_fallback.c"], None, None),
        ([py, str(mesa / "src/mesa/main/format_info.py"), str(mesa / "src/mesa/main/formats.csv")],
         [gen / "mesa/main/format_info.h"], gen / "mesa/main/format_info.h", None),
        ([py, str(mesa / "src/mesa/main/get_hash_generator.py"), "-f", str(gl_es_xml)],
         [gen / "mesa/main/get_hash.h"], gen / "mesa/main/get_hash.h", None),
        ([py, str(gallium_aux / "draw/draw_nir_lower_opcodes.py"), "-p", str(nir_dir)],
         [gen / "gallium/auxiliary/draw_nir_lower_opcodes.c"], gen / "gallium/auxiliary/draw_nir_lower_opcodes.c", None),
        ([py, str(gallium_aux / "driver_trace/enums2names.py"),
          str(mesa / "src/gallium/include/pipe/p_defines.h"),
          str(mesa / "src/gallium/include/pipe/p_video_enums.h"),
          str(mesa / "src/util/blend.h"),
          "-C", str(gen / "gallium/auxiliary/tr_util.c"),
          "-H", str(gen / "gallium/auxiliary/tr_util.h")],
         [gen / "gallium/auxiliary/tr_util.c", gen / "gallium/auxiliary/tr_util.h"], None, None),
        ([py, str(gallium_aux / "util/u_tracepoints.py"), "-p", str(mesa / "src/util/perf"), "-C", str(gen / "gallium/auxiliary/u_tracepoints.c")],
         [gen / "gallium/auxiliary/u_tracepoints.c"], None, None),
        ([py, str(gallium_aux / "util/u_tracepoints.py"), "-p", str(mesa / "src/util/perf"), "-H", str(gen / "gallium/auxiliary/u_tracepoints.h")],
         [gen / "gallium/auxiliary/u_tracepoints.h"], None, None),
        ([py, str(gallium_aux / "indices/u_indices_gen.py"), str(gen / "gallium/auxiliary/u_indices_gen.c")],
         [gen / "gallium/auxiliary/u_indices_gen.c"], None, None),
        ([py, str(gallium_aux / "indices/u_unfilled_gen.py"), str(gen / "gallium/auxiliary/u_unfilled_gen.c")],
         [gen / "gallium/auxiliary/u_unfilled_gen.c"], None, None),
        ([py, str(zink_dir / "zink_device_info.py"),
          str(gen / "gallium/drivers/zink/zink_device_info.h"),
          str(gen / "gallium/drivers/zink/zink_device_info.c"),
          str(vk_xml)],
         [gen / "gallium/drivers/zink/zink_device_info.h", gen / "gallium/drivers/zink/zink_device_info.c"], None, zink_dir),
        ([py, str(zink_dir / "zink_instance.py"),
          str(gen / "gallium/drivers/zink/zink_instance.h"),
          str(gen / "gallium/drivers/zink/zink_instance.c"),
          str(vk_xml)],
         [gen / "gallium/drivers/zink/zink_instance.h", gen / "gallium/drivers/zink/zink_instance.c"], None, zink_dir),
        ([py, str(zink_dir / "nir_to_spirv/zink_nir_algebraic.py"), "-p", str(nir_dir)],
         [gen / "gallium/drivers/zink/zink_nir_algebraic.c"], gen / "gallium/drivers/zink/zink_nir_algebraic.c", None),
    ]
    for idx in range(8):
        out_m = gen / f"mesa/main/marshal_generated{idx}.c"
        jobs.append(([py, str(glapi_gen / "marshal_generated_c.py"), str(gl_es_xml), str(idx), "8", "8"], [out_m], out_m, None))

    generate(jobs, gen, workers)


def resolve_macos_weak_entrypoints(entrypoints_c: Path, defined: set[str]) -> Path:
    """Resolve optional weak Vulkan entrypoints against this target's Mach-O symbols."""
    out_c = entrypoints_c.with_suffix(".macos.c")
    pat = re.compile(r"^(\s*\.\w+\s*=\s*)(\w+)(,\s*)$")
    src_lines = entrypoints_c.read_text(encoding="utf-8").splitlines(keepends=True)
    out_lines: list[str] = []
    wired = 0
    nulled = 0
    for line in src_lines:
        m = pat.match(line)
        if m:
            lhs, sym, rhs = m.groups()
            if sym in defined:
                out_lines.append(line)
                wired += 1
            else:
                out_lines.append(f"{lhs}NULL{rhs}")
                nulled += 1
        else:
            out_lines.append(line)
    write_if_changed(out_c, "".join(out_lines))
    print(f"[nvk-darwin] resolved {out_c.name}: {wired} wired, {nulled} optional -> NULL", flush=True)
    return out_c


def parse_meson_files(meson_path: Path, var_name: str, extra_blocks: list[str] | None = None) -> list[str]:
    txt = meson_path.read_text(encoding="utf-8")
    out: list[str] = []
    patterns = [rf"{re.escape(var_name)}\s*=\s*files\((.*?)\)"] + (extra_blocks or [])
    for pat in patterns:
        for m in re.finditer(pat, txt, re.S):
            for s in re.findall(r"'([^']+)'", m.group(1)):
                if s.endswith((".c", ".cpp")) and s not in out:
                    out.append(s)
    return out


def mesa_flags(args, includes: list[Path]) -> list[str]:
    defines = get_common_c_defines(is_windows=False, is_macos=True)
    version = (args.mesa / "VERSION").read_text().strip()
    return [
        *args.flags, "-fPIC", "-fno-math-errno", "-fno-trapping-math",
        "-Wno-unused-parameter", "-Wno-sign-compare", "-Wno-missing-field-initializers",
        "-Wno-initializer-overrides", "-Wno-gnu-variable-sized-type-not-at-end", "-Wno-c23-extensions",
        *(flag for flag in defines if not flag.startswith("-DPACKAGE_VERSION=")),
        f'-DPACKAGE_VERSION="{version}"', "-DNO_REGEX=1", "-DUSE_SSE41=1", "-DUSE_GCC_ATOMIC_BUILTINS=1",
        "-DHAVE_ZLIB=1", "-DHAVE_COMPRESSION=1", "-DENABLE_SHADER_CACHE=1", "-DVK_USE_PLATFORM_METAL_EXT=1",
        *(f"-I{path}" for path in includes),
    ]


def build_nvk(args) -> None:
    mesa, nak_dir, dist = args.mesa, args.nak_dir, args.out
    build = args.build_dir / "nvk"
    gen = build / "gen"
    generate_nvk(sys.executable, mesa, gen, args.jobs)
    nak_gen = nak_dir / "gen"
    inc_dirs = [
        NVGEFORCE_INC,
        NVK_DIR,
        SHIMS_DIR,
        gen,
        gen / "util",
        gen / "compiler/spirv",
        gen / "vulkan/util",
        gen / "vulkan/runtime",
        gen / "nouveau/vulkan",
        nak_gen,
        nak_gen / "util",
        nak_gen / "util/format",
        nak_gen / "compiler",
        nak_gen / "compiler/glsl",
        nak_gen / "compiler/nir",
        nak_gen / "nouveau/headers",
        nak_gen / "nouveau/nil",
        nak_gen / "nouveau/compiler",
        mesa / "include",
        mesa / "src",
        mesa / "src/util",
        mesa / "src/compiler",
        mesa / "src/compiler/nir",
        mesa / "src/compiler/spirv",
        mesa / "src/vulkan/util",
        mesa / "src/vulkan/runtime",
        mesa / "src/vulkan/wsi",
        mesa / "src/nouveau/headers",
        mesa / "src/nouveau/headers/nvidia/classes",
        mesa / "src/nouveau/mme",
        mesa / "src/nouveau/nil",
        mesa / "src/nouveau/compiler",
        mesa / "src/nouveau/vulkan",
    ]

    common_flags = mesa_flags(args, inc_dirs) + [
        "-std=gnu11", "-fblocks", "-DVK_USE_PLATFORM_MACOS_MVK", "-DVIDEO_CODEC_H264DEC=0", "-DMESA_VK_LOG=1",
    ]

    # NVK and the Vulkan runtime require vk_image.drm_format_mod.
    vk_drm_flags = ["-DDETECT_OS_BSD=1", "-DHAVE_LIBDRM=1"]

    util_extra_srcs = [
        (mesa / "src/util/xmlconfig.c", []),
        (mesa / "src/util/os_file.c", []),
        (mesa / "src/util/os_file_notify.c", []),
        (mesa / "src/util/u_cpu_detect.c", []),
        (mesa / "src/util/u_idalloc.c", []),
        (mesa / "src/util/compress.c", []),
        (mesa / "src/util/disk_cache.c", []),
        (mesa / "src/util/disk_cache_os.c", []),
        (mesa / "src/util/fossilize_db.c", []),
        (mesa / "src/util/mesa_cache_db.c", []),
        (mesa / "src/util/mesa_cache_db_multipart.c", []),
    ]
    lib_util_extra = build / "libmesa_util_extra.a"
    compile_archive(util_extra_srcs, common_flags, None, build / "obj/util_extra", lib_util_extra, args.jobs)

    spv_files = [
        "gl_spirv.c", "spirv_to_nir.c", "vtn_alu.c", "vtn_amd.c",
        "vtn_cfg.c", "vtn_cmat.c", "vtn_constants.c", "vtn_debug.c",
        "vtn_glsl450.c", "vtn_opencl.c", "vtn_structured_cfg.c",
        "vtn_subgroup.c", "vtn_variables.c",
    ]
    vtn_srcs = [(mesa / "src/compiler/spirv" / f, []) for f in spv_files] + [
        (gen / "compiler/spirv/spirv_info.c", []),
        (gen / "compiler/spirv/vtn_gather_types.c", []),
    ]
    lib_vtn = build / "libvtn.a"
    compile_archive(vtn_srcs, common_flags, None, build / "obj/vtn", lib_vtn, args.jobs)

    mme_files = [
        "mme_fermi.c", "mme_fermi_builder.c", "mme_fermi_sim.c",
        "mme_sim.c", "mme_tu104.c", "mme_tu104_builder.c", "mme_tu104_sim.c",
    ]
    lib_mme = build / "libnouveau_mme.a"
    compile_archive([(mesa / "src/nouveau/mme" / f, []) for f in mme_files], common_flags, None, build / "obj/mme", lib_mme, args.jobs)

    vk_util_srcs = [
        (mesa / "src/vulkan/util/vk_alloc.c", []),
        (mesa / "src/vulkan/util/vk_format.c", []),
        (mesa / "src/vulkan/util/vk_util.c", []),
        (gen / "vulkan/util/vk_dispatch_table.c", []),
        (gen / "vulkan/util/vk_enum_to_str.c", []),
        (gen / "vulkan/util/vk_extensions.c", []),
    ]
    lib_vk_util = build / "libvulkan_util.a"
    compile_archive(vk_util_srcs, common_flags, None, build / "obj/vk_util", lib_vk_util, args.jobs)

    vk_rt_files = [
        "rmv/vk_rmv_common.c", "rmv/vk_rmv_exporter.c",
        "vk_app_workarounds.c", "vk_blend.c", "vk_buffer.c", "vk_buffer_view.c",
        "vk_cmd_copy.c", "vk_cmd_enqueue.c", "vk_command_buffer.c", "vk_command_pool.c",
        "vk_debug_report.c", "vk_debug_utils.c", "vk_deferred_operation.c",
        "vk_descriptor_set_layout.c", "vk_descriptors.c", "vk_descriptor_update_template.c",
        "vk_device.c", "vk_device_generated_commands.c", "vk_device_memory.c",
        "vk_fence.c", "vk_framebuffer.c", "vk_frame_pacer.c", "vk_graphics_state.c",
        "vk_image.c", "vk_log.c", "vk_memory.c", "vk_meta_object_list.c",
        "vk_object.c", "vk_physical_device.c", "vk_pipeline_layout.c", "vk_query_pool.c",
        "vk_queue.c", "vk_render_pass.c", "vk_sampler.c", "vk_semaphore.c",
        "vk_standard_sample_locations.c", "vk_sync.c", "vk_sync_binary.c",
        "vk_sync_dummy.c", "vk_sync_timeline.c", "vk_synchronization.c",
        "vk_video.c", "vk_ycbcr_conversion.c",
        "vk_meta.c", "vk_meta_blit_resolve.c", "vk_meta_clear.c",
        "vk_meta_copy_fill_update.c", "vk_meta_draw_rects.c", "vk_nir.c",
        "vk_nir_convert_ycbcr.c", "vk_nir_lower_descriptor_heaps.c",
        "vk_pipeline.c", "vk_pipeline_cache.c", "vk_shader.c", "vk_shader_module.c",
        "vk_texcompress_etc2.c",
    ]
    vk_rt_srcs = [(mesa / "src/vulkan/runtime" / f, vk_drm_flags) for f in vk_rt_files] + [
        (mesa / "src/vulkan/runtime/vk_instance.c", ["-DVK_LITE_RUNTIME_INSTANCE=0"] + vk_drm_flags),
        (gen / "vulkan/runtime/vk_cmd_queue.c", vk_drm_flags),
        (gen / "vulkan/runtime/vk_dispatch_trampolines.c", vk_drm_flags),
        (gen / "vulkan/runtime/vk_format_info.c", vk_drm_flags),
        (gen / "vulkan/runtime/vk_physical_device_features.c", vk_drm_flags),
        (gen / "vulkan/runtime/vk_physical_device_properties.c", vk_drm_flags),
        (gen / "vulkan/runtime/vk_physical_device_spirv_caps.c", vk_drm_flags),
        (gen / "vulkan/runtime/vk_synchronization_helpers.c", vk_drm_flags),
    ]
    lib_vk_rt = build / "libvulkan_runtime.a"
    compile_archive(
        vk_rt_srcs, common_flags, None, build / "obj/vk_rt", lib_vk_rt, args.jobs,
        entrypoints=[(gen / "vulkan/runtime/vk_common_entrypoints.c", vk_drm_flags),
                     (gen / "vulkan/runtime/vk_cmd_enqueue_entrypoints.c", vk_drm_flags)],
    )

    nvk_core_files = [
        "nvk_acceleration_structure.c",
        "nvk_buffer.c", "nvk_buffer_view.c",
        "nvk_cmd_buffer.c", "nvk_cmd_clear.c", "nvk_cmd_copy.c",
        "nvk_cmd_dispatch.c", "nvk_cmd_draw.c", "nvk_cmd_indirect.c",
        "nvk_cmd_meta.c", "nvk_cmd_pool.c", "nvk_cmd_video.c",
        "nvk_descriptor_set.c", "nvk_descriptor_set_layout.c", "nvk_descriptor_table.c",
        "nvk_device.c", "nvk_device_memory.c",
        "nvk_edb_bview_cache.c", "nvk_event.c", "nvk_format.c",
        "nvk_heap.c", "nvk_host_copy.c", "nvk_image.c", "nvk_image_view.c",
        "nvk_indirect_execution_set.c",
        "nvk_mem_arena.c", "nvk_mem_stream.c", "nvk_mme.c",
        "nvk_nir_lower_descriptors.c", "nvk_nir_lower_mesh_shader.c",
        "nvk_physical_device.c", "nvk_query_pool.c", "nvk_queue.c",
        "nvk_sampler.c", "nvk_shader.c", "nvk_upload_queue.c", "nvk_video_session.c",
        "nvkmd/nvkmd.c",
    ]
    nvk_srcs: list[tuple[Path, list[str]]] = [
        (mesa / "src/nouveau/vulkan" / rel, vk_drm_flags) for rel in nvk_core_files
    ]
    # Only the NVK instance translation unit needs the Darwin platform hooks.
    nvk_srcs.extend([
        (mesa / "src/nouveau/vulkan/nvk_instance.c", vk_drm_flags + [
            "-Dbuild_id_length=nvk_darwin_padded_id_size",
            "-Dvk_instance_init=nvk_darwin_instance_init",
            "-Dvk_enumerate_instance_extension_properties=nvk_darwin_enumerate_extensions",
            "-Dnvk_create_drm_physical_device=nvk_darwin_create_physical_device",
        ]),
        (gen / "nouveau/vulkan/nvk_drirc.c", vk_drm_flags),
        (NVKMD_DARWIN_DIR / "nvkmd_darwin_ioaccel.c", []),
        (NVKMD_DARWIN_DIR / "nvkmd_darwin_pdev.c", vk_drm_flags),
        (NVKMD_DARWIN_DIR / "nvkmd_darwin_dev.c", vk_drm_flags),
        (NVKMD_DARWIN_DIR / "nvkmd_darwin_va.c", vk_drm_flags),
        (NVKMD_DARWIN_DIR / "nvkmd_darwin_mem.c", vk_drm_flags),
        (NVKMD_DARWIN_DIR / "nvkmd_darwin_sync.c", vk_drm_flags),
        (NVKMD_DARWIN_DIR / "nvkmd_darwin_ctx.c", vk_drm_flags),
        (SHIMS_DIR / "nvk_darwin_shims.c", vk_drm_flags),
        (SHIMS_DIR / "nvkcl_nir.c", []),
    ])
    lib_nvk = build / "libnvk.a"
    compile_archive(
        nvk_srcs, common_flags, None, build / "obj/nvk", lib_nvk, args.jobs,
        entrypoints=[(gen / "nouveau/vulkan/nvk_entrypoints.c", vk_drm_flags)],
    )

    (wsi,) = compile_objects(
        [(NVK_DIR / "wsi/nvk_darwin_wsi.mm", ["-Wextra", "-Wall"])], None,
        [*args.objc_flags, *get_common_c_defines(is_windows=False, is_macos=True),
         f"-I{mesa / 'include'}", f"-I{mesa / 'src'}", f"-I{gen / 'vulkan/util'}"],
        build / "obj/wsi", args.jobs,
    )
    link(args, dist / ICD_NAME, [
        str(wsi),
        "-Wl,-exported_symbol,_vk_icdGetInstanceProcAddr",
        "-Wl,-exported_symbol,_vk_icdGetPhysicalDeviceProcAddr",
        "-Wl,-exported_symbol,_vk_icdNegotiateLoaderICDInterfaceVersion",
        "-Wl,-exported_symbol,_vkGetInstanceProcAddr",
        "-Wl,-exported_symbol,_vkGetDeviceProcAddr",
        "-Wl,-exported_symbol,_nvk_wsi_present_zink",
        "-framework", "Cocoa", "-framework", "QuartzCore", "-framework", "IOSurface", "-framework", "Metal",
        "-Wl,-force_load", str(lib_nvk),
        "-Wl,-force_load", str(lib_vk_rt),
        str(lib_vk_util),
        str(lib_mme),
        str(lib_vtn),
        str(nak_dir / "libnak.a"),
        str(nak_dir / "libnak_rs.a"),
        str(nak_dir / "libnil_rs.a"),
        str(nak_dir / "libnir.a"),
        str(nak_dir / "libnvidia_headers.a"),
        str(nak_dir / "libmesa_util.a"),
        str(lib_util_extra),
        "-framework", "IOKit",
        "-framework", "CoreFoundation",
        "-lz",
        "-lm",
        "-lpthread",
    ])


def build_zink(args) -> None:
    mesa, nak_dir, dist = args.mesa, args.nak_dir, args.out
    build, nvk_build = args.build_dir / "zink", args.build_dir / "nvk"
    gen = build / "gen"
    generate_zink(sys.executable, mesa, gen, args.jobs)
    nak_gen = nak_dir / "gen"
    nvk_gen = nvk_build / "gen"

    inc_dirs = [
        ZINK_FE_SRC,
        gen,
        gen / "compiler",
        gen / "compiler/glsl",
        gen / "compiler/glsl/glcpp",
        gen / "mesa",
        gen / "mesa/main",
        gen / "mesa/program",
        gen / "mesa/glapi/shared-glapi",
        gen / "gallium/auxiliary",
        gen / "gallium/drivers/zink",
        nvk_gen,
        nvk_gen / "util",
        nvk_gen / "compiler/spirv",
        nvk_gen / "vulkan/util",
        nak_gen,
        nak_gen / "util",
        nak_gen / "util/format",
        nak_gen / "compiler",
        nak_gen / "compiler/nir",
        mesa / "include",
        mesa / "src",
        mesa / "src/mesa",
        mesa / "src/mesa/main",
        mesa / "src/mesa/glapi",
        mesa / "src/mesa/program",
        mesa / "src/compiler",
        mesa / "src/compiler/glsl",
        mesa / "src/compiler/glsl/glcpp",
        mesa / "src/compiler/nir",
        mesa / "src/compiler/spirv",
        mesa / "src/gallium/include",
        mesa / "src/gallium/auxiliary",
        mesa / "src/gallium/auxiliary/util",
        mesa / "src/gallium/drivers",
        mesa / "src/gallium/drivers/zink",
        mesa / "src/gallium/winsys",
        mesa / "src/vulkan/util",
    ]

    flags = mesa_flags(args, inc_dirs) + [
        "-DHAVE_SYS_SYSCTL_H=1",
        "-DVK_NO_PROTOTYPES=1",
        "-DMAPI_MODE_SHARED_GLAPI=1",
        "-DHAVE_OPENGL=1",
        "-DHAVE_OPENGL_ES_1=0",
        "-DHAVE_OPENGL_ES_2=1",
        "-DGALLIUM_ZINK=1",
        "-DHAVE_GALLIUM_ZINK=1",
        "-DDRAW_LLVM_AVAILABLE=0",
        "-DMESA_EXECMEM=1",
        "-DWITH_GFX_COMPUTE=1",
    ]
    flags += [
        "-Wno-unused-function", "-Wno-unused-variable", "-Wno-unused-but-set-variable",
        "-Wno-pointer-arith", "-Wno-incompatible-pointer-types", "-Wno-int-conversion",
        "-Wno-macro-redefined", "-Wno-gnu-alignof-expression", "-Wno-c++11-narrowing",
    ]
    base_c = flags + ["-std=gnu11"]
    base_cpp = flags + ["-std=gnu++17", "-fno-exceptions", "-fno-rtti"]

    compile_archive(
        [(gen / "compiler/glsl/glcpp/glcpp-parse.c", []),
         (gen / "compiler/glsl/glcpp/glcpp-lex.c", []),
         (mesa / "src/compiler/glsl/glcpp/pp.c", [])],
        base_c, base_cpp, build / "obj/glcpp", build / "libglcpp.a", args.jobs,
    )
    glsl_files = parse_meson_files(mesa / "src/compiler/glsl/meson.build", "files_libglsl")
    compile_archive(
        [(mesa / "src/compiler/glsl" / f, []) for f in glsl_files] +
        [(gen / "compiler/glsl/glsl_parser.cpp", []), (gen / "compiler/glsl/glsl_lexer.cpp", [])],
        base_c, base_cpp, build / "obj/glsl", build / "libglsl.a", args.jobs,
    )

    compile_archive([(mesa / "src/mesa/glapi/shared-glapi/core.c", [])], base_c, base_cpp, build / "obj/glapi", build / "libglapi.a", args.jobs)

    mesa_files = parse_meson_files(mesa / "src/mesa/meson.build", "files_libmesa")
    compile_archive(
        [(mesa / "src/mesa" / f, []) for f in mesa_files] + [
            (mesa / "src/mesa/main/sse_minmax.c", []),
            (gen / "mesa/program/lex.yy.c", []),
            (gen / "mesa/program/program_parse.tab.c", []),
            (gen / "mesa/main/api_exec_init.c", []),
            (gen / "mesa/main/api_trace.c", []),
            (gen / "mesa/main/enums.c", []),
            (gen / "mesa/main/format_fallback.c", []),
            (gen / "mesa/main/unmarshal_table.c", []),
        ] + [(gen / f"mesa/main/marshal_generated{i}.c", []) for i in range(8)],
        base_c, base_cpp, build / "obj/mesa", build / "libmesa.a", args.jobs,
    )

    gallium_files = parse_meson_files(
        mesa / "src/gallium/auxiliary/meson.build", "files_libgallium",
        extra_blocks=[r"if with_gfx_compute\s+files_libgallium\s*\+=\s*files\((.*?)\)"],
    )
    compile_archive(
        [(mesa / "src/gallium/auxiliary" / f, []) for f in gallium_files] + [
            (gen / "gallium/auxiliary/draw_nir_lower_opcodes.c", []),
            (gen / "gallium/auxiliary/tr_util.c", []),
            (gen / "gallium/auxiliary/u_tracepoints.c", []),
            (gen / "gallium/auxiliary/u_indices_gen.c", []),
            (gen / "gallium/auxiliary/u_unfilled_gen.c", []),
            (mesa / "src/gallium/auxiliary/vl/vl_stubs.c", []),
            (mesa / "src/gallium/winsys/sw/null/null_sw_winsys.c", []),
            (mesa / "src/util/perf/u_trace.c", []),
        ],
        base_c, base_cpp, build / "obj/gallium", build / "libgallium.a", args.jobs,
    )

    zink_files = parse_meson_files(mesa / "src/gallium/drivers/zink/meson.build", "files_libzink")
    zink_srcs: list[tuple[Path, list[str]]] = [
        (mesa / "src/gallium/drivers/zink" / f, [])
        for f in zink_files
    ] + [
        (mesa / "src/gallium/drivers/zink/nir_to_spirv/nir_to_spirv.c", []),
        (mesa / "src/gallium/drivers/zink/nir_to_spirv/spirv_builder.c", []),
        (gen / "gallium/drivers/zink/zink_device_info.c", []),
        (gen / "gallium/drivers/zink/zink_instance.c", []),
        (gen / "gallium/drivers/zink/zink_nir_algebraic.c", []),
        (nvk_gen / "vulkan/util/vk_dispatch_table.c", []),
    ]
    compile_archive(zink_srcs, base_c, base_cpp, build / "obj/zink", build / "libzink.a", args.jobs)

    compile_archive(
        [(ZINK_FE_SRC / "nvk_zink_frontend.c", [])],
        base_c, base_cpp, build / "obj/frontend", build / "libnvk_zink_frontend.a", args.jobs,
    )

    out_dylib = dist / "libnvk_zink.dylib"
    export_syms = build / "exports.txt"
    write_if_changed(
        export_syms,
        "\n".join([
            "_nvk_zink_screen_acquire",
            "_nvk_zink_screen_release",
            "_nvk_zink_context_create",
            "_nvk_zink_context_destroy",
            "_nvk_zink_context_make_current",
            "_nvk_zink_context_set_layer",
            "_nvk_zink_context_swap_buffers",
            "_nvk_zink_get_proc_address",
            "_nvk_zink_last_error",
        ]) + "\n",
    )

    link(args, out_dylib, [
        "-Wl,-exported_symbols_list," + str(export_syms),
        "-Wl,-force_load," + str(build / "libnvk_zink_frontend.a"),
        str(build / "libzink.a"),
        str(build / "libmesa.a"),
        str(build / "libglapi.a"),
        str(build / "libglsl.a"),
        str(build / "libglcpp.a"),
        str(build / "libgallium.a"),
        str(nvk_build / "libvulkan_util.a"),
        str(nvk_build / "libvtn.a"),
        str(nvk_build / "libmesa_util_extra.a"),
        str(nak_dir / "libnir.a"),
        str(nak_dir / "libmesa_util.a"),
        "-lz",
        "-lm",
        "-lpthread",
        "-framework", "Foundation",
        "-framework", "QuartzCore",
    ])


def build_cgl(args) -> None:
    build = args.build_dir / "cgl"
    build.mkdir(parents=True, exist_ok=True)
    cgl = NVK_DIR / "cgl"
    table = args.build_dir / "zink/gen/mesa/glapi/shared-glapi/shared_glapi_mapi_tmp.h"
    thunks = build / "gli_dispatch_thunks.c"
    sdk = Path(run_checked(["xcrun", "--show-sdk-path"]).stdout.strip())
    gli = sdk / "System/Library/Frameworks/OpenGL.framework/Headers/gliDispatch.h"
    cmd = [sys.executable, str(cgl / "gen_gli_dispatch.py"), str(gli), str(table)]
    generate([(cmd, [thunks], thunks, None)], build, args.jobs)
    includes = [f"-I{ZINK_FE_SRC}"]
    bridge, dispatch, interpose = compile_objects(
        [(cgl / "nvk_cgl.mm", includes), (thunks, includes), (cgl / "nvk_zink_interpose.mm", [])],
        args.flags, args.objc_flags, build, args.jobs,
    )
    link(args, args.out / "libnvk_cgl.dylib", [
        str(bridge), str(dispatch), str(args.out / "libnvk_zink.dylib"),
        "-framework", "Cocoa", "-framework", "Metal", "-framework", "QuartzCore", "-framework", "OpenGL",
    ])
    link(args, args.out / "libnvk_zink_interpose.dylib", [
        str(interpose), str(args.out / "libnvk_cgl.dylib"),
        "-framework", "Cocoa", "-framework", "OpenGL",
    ])


def package_bundle(args) -> None:
    contents = args.bundle / "Contents"
    resources = contents / "Resources"
    resources.mkdir(exist_ok=True)
    shutil.copy(NVK_DIR / "bin/nvk", resources)
    header = (args.mesa / "include/vulkan/vulkan_core.h").read_text()
    patch = re.search(r"^#define VK_HEADER_VERSION (\d+)$", header, re.M).group(1)
    manifest = {"file_format_version": "1.0.0", "ICD": {
        "library_path": f"../MacOS/{ICD_NAME}", "api_version": f"1.4.{patch}",
    }}
    write_if_changed(resources / "nvk_nvdriver_icd.json", json.dumps(manifest, indent=2) + "\n")
    info = {
        "CFBundleExecutable": ICD_NAME,
        "CFBundleIdentifier": "com.lzhoang2801.NVK",
        "CFBundleName": "NVK",
        "CFBundlePackageType": "BNDL",
        "CFBundleVersion": os.environ.get("MODULE_VERSION", "1.0.0"),
        "LSMinimumSystemVersion": args.minos,
    }
    write_if_changed(contents / "Info.plist", plistlib.dumps(info).decode())
    run_checked(["codesign", "--force", "--sign", args.sign, "--timestamp=none", str(args.bundle)])
    run_checked(["codesign", "--verify", "--deep", "--strict", str(args.bundle)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", choices=("Debug", "Release"), default=os.environ.get("CONFIGURATION", "Debug"))
    ap.add_argument("--mesa", type=Path, default=REPO_ROOT / "mesa")
    ap.add_argument("--nak-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--build-dir", type=Path, required=True)
    ap.add_argument("--min-macos", dest="minos", default=os.environ.get("MACOSX_DEPLOYMENT_TARGET", "13.0"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 8)
    args = ap.parse_args()
    args.mesa = args.mesa.resolve()
    args.nak_dir = args.nak_dir.resolve()
    args.build_dir = args.build_dir.resolve()
    args.bundle = args.out_dir.resolve() / "NVK.bundle"
    args.out = args.bundle / "Contents/MacOS"
    args.sign = os.environ.get("SIGNING_IDENTITY") or "-"
    debug = args.config == "Debug"
    args.lto = [] if debug else ["-flto=thin"]
    args.flags = ["-arch", "x86_64", f"-mmacosx-version-min={args.minos}", "-fvisibility=hidden",
                  "-Wno-deprecated-declarations", "-msse4.2", "-mpopcnt", *args.lto,
                  *(["-O0", "-g"] if debug else ["-O3", "-DNDEBUG"])]
    args.objc_flags = [*args.flags, "-std=gnu++17", "-fobjc-arc"]
    if sys.version_info < (3, 10):
        ap.error("Set MESA_PYTHON to Python 3.10 or newer with Mako and PyYAML.")
    args.out.mkdir(parents=True, exist_ok=True)
    build_nvk(args)
    build_zink(args)
    build_cgl(args)
    package_bundle(args)


if __name__ == "__main__":
    main()
