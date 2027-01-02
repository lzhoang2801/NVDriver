//
// nvair_nak_pipeline.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_to_nir_internal.hpp"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "nouveau/compiler/nak_private.h"
#include "nouveau/headers/nvidia/classes/clc5c0.h"
#include "util/ralloc.h"

namespace nvair {

static void preprocess_air_nir(nir_shader *nir, const nak_compiler *nak) {
    if (!nir->info.uses_memory_barrier) {
        nak_preprocess_nir(nir, nak);
        return;
    }

    // AIR already addresses memory explicitly. NAK's two deref-based barrier passes must precede explicit I/O.
    nir_function_impl *entry = nir_shader_get_entrypoint(nir);
    nir_validate_ssa_dominance(nir, "before AIR preprocessing");
    nir_lower_io_vars_to_temporaries(nir, entry, nir_var_shader_out);
    nir_lower_tex_options tex {};
    tex.lower_txd_3d = true;
    tex.lower_txd_cube_map = true;
    tex.lower_txd_clamp = true;
    tex.lower_txd_shadow = true;
    tex.lower_txp = ~0u;
    tex.lower_invalid_implicit_lod = true;
    nir_lower_tex(nir, &tex);
    nir_normalize_cubemap_coords(nir);
    nir_lower_image_options image {};
    image.lower_cube_size = true;
    nir_lower_image(nir, &image);
    nir_lower_global_vars_to_local(nir);
    nak_optimize_nir(nir, nak);
    nir_lower_var_copies(nir);
    nir_lower_compute_system_values(nir, nullptr);
    if (nir->info.stage == MESA_SHADER_FRAGMENT) {
        nir_shader_gather_info(nir, entry);
        nir_opt_move_discards_to_top(nir);
        nir_lower_terminate_to_demote(nir);
    }
}

static bool validate_constants(const AirModule &mod, const NVAirCompileOptions *opts) {
    for (const auto &[gid, index] : mod.func_const_globals) {
        const auto *global = get_value(mod, nullptr, gid);
        if (!global)
            return false;
        bool found = false;
        for (uint32_t n = 0; opts && n < opts->num_function_constants; ++n) {
            const auto &fc = opts->function_constants[n];
            if (fc.index != index)
                continue;
            if (found || fc.byte_size != mod.function_constant_size(global->global_elem_type))
                return false;
            found = true;
        }
        if (!found && std::find(mod.required_constants.begin(), mod.required_constants.end(), gid) !=
                          mod.required_constants.end())
            return false;
    }
    return true;
}

static NVAirStatus decode_module(const uint8_t *bc,
                                 size_t size,
                                 AirModule &mod,
                                 std::vector<AirEntryPoint> &entries,
                                 std::string &err,
                                 NVAirCompiler *compiler = nullptr) {
#ifdef DEBUG
    if (compiler && compiler->cache.count_hits)
        compiler->cache.bitcode_parses.fetch_add(1, std::memory_order_relaxed);
#else
    (void)compiler;
#endif
    auto status = parse_llvm_bitcode(bc, size, mod, err);
    return status == NVAIR_OK ? decode_air_entry_points(mod, entries, err) : status;
}

static bool specialize_interface(const AirModule &mod, AirEntryPoint &entry, const NVAirCompileOptions *opts);

static NVAirStatus prepare_link(NVAirLinkedFunction &link,
                                LinkedAirUnit &unit,
                                std::string &err,
                                NVAirCompiler *compiler = nullptr) {
    if (!valid_function_constants(link.function_constants, link.num_function_constants))
        return NVAIR_ERR_INVALID_ARG;
    const auto *bc = static_cast<const uint8_t *>(link.bitcode);
    NVAirStage stage = NVAIR_STAGE_UNKNOWN;
    auto status = select_library_function(bc, link.bitcode_size, link.name, stage, err);
    if (status != NVAIR_OK)
        return status;
    link.bitcode = bc;
    std::vector<AirEntryPoint> entries;
    status = decode_module(bc, link.bitcode_size, unit.mod, entries, err, compiler);
    if (status != NVAIR_OK)
        return status;
    unit.opts.function_constants = link.function_constants;
    unit.opts.num_function_constants = link.num_function_constants;
    if (link.name && *link.name) {
        unit.function_index = unit.mod.find_function(link.name);
    } else if (link.function_id && entries.size() == 1) {
        unit.function_index = entries.front().func_index;
    }
    if ((link.name && *link.name) || link.function_id) {
        if (unit.function_index >= unit.mod.functions.size() ||
            unit.mod.functions[unit.function_index].is_declaration ||
            unit.mod.functions[unit.function_index].blocks.empty()) {
            err = "Linked function definition not found";
            return NVAIR_ERR_ENTRY_NOT_FOUND;
        }
        unit.function_id =
            link.function_id
                ? link.function_id
                : hash_visible_function(
                      link.name, bc, link.bitcode_size, link.function_constants, link.num_function_constants);
    }
    for (auto &entry : entries) {
        if (entry.func_index != unit.function_index || entry.intersection == IntersectionKind::None)
            continue;
        if (unit.function_id <= 1 ||
            unit.function_id > UINT32_MAX ||
            entry.intersection == IntersectionKind::Unsupported ||
            !specialize_interface(unit.mod, entry, &unit.opts)) {
            err = "Unsupported intersection function signature";
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
        unit.callback = std::make_unique<IntersectionCallback>();
        unit.callback->entry = std::move(entry);
        // ray_data aliases the caller's private payload throughout the callback.
        for (auto &type : unit.mod.types)
            if ((type.kind == TypeKind::Pointer || type.kind == TypeKind::OpaquePointer) &&
                type.addrspace == kAddrSpaceRayData)
                type.addrspace = kAddrSpacePrivate;
        return NVAIR_OK;
    }
    if (!validate_constants(unit.mod, &unit.opts)) {
        err = "Missing or invalid linked function constant";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    return NVAIR_OK;
}

static NVAirStatus effective_options(const NVAirCompiler *compiler,
                                     const NVAirCompileOptions *opts,
                                     NVAirCompileOptions &storage) {
    if (opts)
        storage = *opts;
    storage.disable_tensor_cores |= !compiler->matrix_k;
    if (!valid_function_constants(storage.function_constants, storage.num_function_constants) ||
        (storage.num_linked_functions && !storage.linked_functions) ||
        (bool(storage.raytracing_runtime) != bool(storage.raytracing_runtime_size)) ||
        (storage.num_prev_stage_outputs && !storage.prev_stage_outputs) ||
        storage.num_prev_stage_outputs > NVAIR_MAX_STAGE_OUTPUTS ||
        storage.max_total_threads_per_threadgroup > NVAIR_MAX_WORKGROUP_THREADS)
        return NVAIR_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < storage.num_linked_functions; ++i) {
        const auto &link = storage.linked_functions[i];
        if (!link.bitcode ||
            link.bitcode_size < 4 ||
            !valid_function_constants(link.function_constants, link.num_function_constants))
            return NVAIR_ERR_INVALID_ARG;
    }
    return NVAIR_OK;
}

ResultHolder *alloc_error_result(NVAirStatus status, uint8_t sm, const std::string &msg) {
    auto *h = new ResultHolder();
    h->pub.status = status;
    h->pub.sm = sm;
    h->pub.stage = NVAIR_STAGE_UNKNOWN;
    if (!msg.empty()) {
        std::snprintf(h->pub.error_msg, sizeof(h->pub.error_msg), "%s", msg.c_str());
    }
    return h;
}

void fill_pub_from_cache(ResultHolder *h, nvair::CacheRecord &rec, const uint8_t key[32]) {
    nvair::apply_cache_record(rec, h->pub);
    std::memcpy(h->pub.cache_key, key, 32);
    h->pub.cache_hit = true;
    h->code = std::move(rec.code);
    h->rodata = std::move(rec.rodata);
    h->asm_str = std::move(rec.asm_str);
    h->pub.code = h->code.empty() ? nullptr : h->code.data();
    h->pub.code_size = static_cast<uint32_t>(h->code.size());
    h->pub.rodata = h->rodata.empty() ? nullptr : h->rodata.data();
    h->pub.rodata_size = static_cast<uint32_t>(h->rodata.size());
    h->pub.asm_str = h->asm_str.empty() ? nullptr : h->asm_str.c_str();
}

bool lower_nvair_sysval_intrin(nir_builder *b, nir_intrinsic_instr *intrin, void *cb_data) {
    const bool has_task = cb_data ? *static_cast<const bool *>(cb_data) : false;
    b->cursor = nir_before_instr(&intrin->instr);
    nir_def *val = nullptr;
    auto ldc_root = [&](unsigned comps, unsigned bits, uint32_t off) -> nir_def * {
        _nir_ldc_nv_indices idx {};
        idx.access = static_cast<gl_access_qualifier>(ACCESS_CAN_REORDER);
        idx.align_mul = 16;
        idx.align_offset = off & 15u;
        return _nir_build_ldc_nv(b, comps, bits, nir_imm_int(b, NV_ROOT_CBUF_INDEX), nir_imm_int(b, off), idx);
    };

    switch (intrin->intrinsic) {
    case nir_intrinsic_load_num_workgroups:
        if (b->shader->info.stage == MESA_SHADER_MESH && has_task) {
            return false;
        }
        val = ldc_root(intrin->def.num_components, 32, NV_ROOT_CBUF_GRID_GROUPS_OFFSET);
        break;
    case nir_intrinsic_load_workgroup_size:
        if (!b->shader->info.workgroup_size_variable)
            return false;
        val = ldc_root(intrin->def.num_components, 32, NV_ROOT_CBUF_TG_THREADS_OFFSET);
        break;
    case nir_intrinsic_load_num_subgroups:
    case nir_intrinsic_load_subgroup_id: {
        if (b->shader->info.stage != MESA_SHADER_COMPUTE)
            return false;
        const bool count = intrin->intrinsic == nir_intrinsic_load_num_subgroups;
        const auto &size = b->shader->info.workgroup_size;
        const uint32_t threads = nvair_workgroup_threads(size[0], size[1], size[2]);
        // Variable groups carry the entry's thread limit, not the launch dimensions.
        if (!b->shader->info.workgroup_size_variable || (threads && threads <= NVAIR_WARP_SIZE)) {
            if (!count && threads > NVAIR_WARP_SIZE)
                return false;
            val = nir_imm_int(b, count ? (threads + NVAIR_WARP_SIZE - 1u) / NVAIR_WARP_SIZE : 0u);
            break;
        }
        nir_def *wg = ldc_root(3, 32, NV_ROOT_CBUF_TG_THREADS_OFFSET);
        nir_def *wx = nir_channel(b, wg, 0);
        nir_def *wy = nir_channel(b, wg, 1);
        if (count) {
            nir_def *total = nir_imul(b, nir_imul(b, wx, wy), nir_channel(b, wg, 2));
            val = nir_udiv_imm(b, nir_iadd_imm(b, total, NVAIR_WARP_SIZE - 1u), NVAIR_WARP_SIZE);
        } else {
            nir_def *lid = nir_load_local_invocation_id(b);
            nir_def *lin =
                nir_iadd(b,
                         nir_channel(b, lid, 0),
                         nir_imul(b, wx, nir_iadd(b, nir_channel(b, lid, 1), nir_imul(b, wy, nir_channel(b, lid, 2)))));
            val = nir_udiv_imm(b, lin, NVAIR_WARP_SIZE);
        }
        break;
    }
    case nir_intrinsic_load_local_invocation_id:
        if (b->shader->info.stage == MESA_SHADER_COMPUTE &&
            !b->shader->info.workgroup_size_variable &&
            b->shader->info.workgroup_size[1] == 1u &&
            b->shader->info.workgroup_size[2] == 1u &&
            b->shader->info.workgroup_size[0] <= NVAIR_WARP_SIZE) {
            nir_def *lane = nir_load_subgroup_invocation(b);
            nir_def *zero = nir_imm_int(b, 0);
            nir_def *vec = nir_vec3(b, lane, zero, zero);
            val = (intrin->def.num_components < 3) ? nir_trim_vector(b, vec, intrin->def.num_components) : vec;
            break;
        }
        return false;
    case nir_intrinsic_load_base_vertex:
    case nir_intrinsic_load_first_vertex:
        val = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 0u);
        break;
    case nir_intrinsic_load_base_instance:
        val = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 4u);
        break;
    case nir_intrinsic_load_draw_id:
        val = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 8u);
        break;
    case nir_intrinsic_load_view_index:
        val = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 12u);
        break;
    default:
        return false;
    }

    if (val->bit_size != intrin->def.bit_size) {
        val = nir_u2uN(b, val, intrin->def.bit_size);
    }
    nir_def_rewrite_uses(&intrin->def, val);
    nir_instr_remove(&intrin->instr);
    return true;
}

bool shift_task_payload_base_intrin(nir_builder *, nir_intrinsic_instr *intrin, void *data) {
    switch (intrin->intrinsic) {
    case nir_intrinsic_load_task_payload:
    case nir_intrinsic_store_task_payload:
    case nir_intrinsic_task_payload_atomic:
    case nir_intrinsic_task_payload_atomic_swap:
        break;
    default:
        return false;
    }
    const uint32_t offset = *static_cast<const uint32_t *>(data);
    nir_intrinsic_set_base(intrin, nir_intrinsic_base(intrin) + offset);
    return true;
}

bool shift_shared_base_intrin(nir_builder *, nir_intrinsic_instr *intrin, void *data) {
    switch (intrin->intrinsic) {
    case nir_intrinsic_load_shared:
    case nir_intrinsic_store_shared:
    case nir_intrinsic_shared_atomic:
    case nir_intrinsic_shared_atomic_swap:
        break;
    default:
        return false;
    }
    const uint32_t offset = *static_cast<const uint32_t *>(data);
    nir_intrinsic_set_base(intrin, nir_intrinsic_base(intrin) + offset);
    return true;
}

bool lower_task_payload_to_shared_intrin(nir_builder *, nir_intrinsic_instr *intrin, void *) {
    switch (intrin->intrinsic) {
    case nir_intrinsic_load_task_payload:
        intrin->intrinsic = nir_intrinsic_load_shared;
        return true;
    case nir_intrinsic_store_task_payload:
        intrin->intrinsic = nir_intrinsic_store_shared;
        return true;
    case nir_intrinsic_task_payload_atomic:
        intrin->intrinsic = nir_intrinsic_shared_atomic;
        return true;
    case nir_intrinsic_task_payload_atomic_swap:
        intrin->intrinsic = nir_intrinsic_shared_atomic_swap;
        return true;
    case nir_intrinsic_barrier: {
        unsigned modes = static_cast<unsigned>(nir_intrinsic_memory_modes(intrin));
        if (modes & nir_var_mem_task_payload) {
            modes = (modes & ~nir_var_mem_task_payload) | nir_var_mem_shared;
            nir_intrinsic_set_memory_modes(intrin, static_cast<nir_variable_mode>(modes));
            return true;
        }
        return false;
    }
    default:
        return false;
    }
}

static constexpr uint32_t kMeshGridBytes = 32u;
static uint32_t object_payload_bytes(uint32_t size) {
    return ALIGN_POT(size + kMeshGridBytes, NVAIR_PAYLOAD_ALIGNMENT);
}

void lower_nvair_mesh_task_payload(nir_shader *nir, bool has_task) {
    // ISBE payload begins with the launch_mesh_workgroups grid dimensions.
    if (nir->info.stage == MESA_SHADER_TASK) {
        uint32_t off = kMeshGridBytes;
        nir_shader_intrinsics_pass(nir, shift_task_payload_base_intrin, nir_metadata_all, &off);
        nir->info.task_payload_size = object_payload_bytes(nir->info.task_payload_size);
        nir->info.shared_size += nir->info.task_payload_size;
        uint32_t payload_base = nir->info.task_payload_size;
        nir_shader_intrinsics_pass(nir, shift_shared_base_intrin, nir_metadata_all, &payload_base);
        nir_shader_intrinsics_pass(nir, lower_task_payload_to_shared_intrin, nir_metadata_all, nullptr);
    } else if (nir->info.stage == MESA_SHADER_MESH && has_task) {
        uint32_t off = kMeshGridBytes;
        nir->info.task_payload_size += kMeshGridBytes;
        nir_shader_intrinsics_pass(nir, shift_task_payload_base_intrin, nir_metadata_all, &off);
    }
}

static bool can_pair_threadgroups(nir_shader *nir) {
    if (nir->info.stage != MESA_SHADER_COMPUTE ||
        !nir->info.workgroup_size_variable ||
        nir->info.workgroup_size[0] < 64u ||
        nir->info.shared_size != 0u) {
        return false;
    }
    // Check before lowering global IDs into group and lane operations. Reject all other group observations.
    bool global_id = false;
    nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
        nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex && nir_tex_instr_has_implicit_derivative(nir_instr_as_tex(instr))) {
                return false;
            }
            if (instr->type != nir_instr_type_intrinsic) {
                continue;
            }
            const auto *intrin = nir_instr_as_intrinsic(instr);
            switch (intrin->intrinsic) {
            case nir_intrinsic_load_global_invocation_id:
                global_id = true;
                break;
            case nir_intrinsic_ldc_nv:
                break;
            case nir_intrinsic_load_deref:
            case nir_intrinsic_store_deref: {
                const auto *deref = nir_src_as_deref(intrin->src[0]);
                if (!deref || deref->modes != nir_var_function_temp) {
                    return false;
                }
                [[fallthrough]];
            }
            case nir_intrinsic_bindless_image_store:
            case nir_intrinsic_load_global:
            case nir_intrinsic_load_global_constant:
            case nir_intrinsic_store_global:
                if (nir_intrinsic_access(intrin) & (ACCESS_COHERENT | ACCESS_VOLATILE)) {
                    return false;
                }
                break;
            default:
                return false;
            }
        }
    }
    return global_id;
}

static void group_shared_copies(nir_function_impl *impl) {
    bool progress = false;
    nir_foreach_block(block, impl) {
        nir_instr *stores[4];
        unsigned count = 0;
        // Global and shared addresses are disjoint. Keep both memory orders and stop at any other effect.
        nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu || instr->type == nir_instr_type_load_const) {
                continue;
            }
            if (instr->type != nir_instr_type_intrinsic) {
                count = 0;
                continue;
            }
            const auto *intr = nir_instr_as_intrinsic(instr);
            if ((intr->intrinsic == nir_intrinsic_load_global ||
                 intr->intrinsic == nir_intrinsic_load_global_constant) &&
                !(nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_COHERENT))) {
                continue;
            }
            if (intr->intrinsic != nir_intrinsic_store_shared ||
                nir_intrinsic_access(intr) ||
                !nir_def_is_intrinsic(intr->src[0].ssa)) {
                count = 0;
                continue;
            }
            const auto *load = nir_def_as_intrinsic(intr->src[0].ssa);
            if ((load->intrinsic != nir_intrinsic_load_global &&
                 load->intrinsic != nir_intrinsic_load_global_constant) ||
                (nir_intrinsic_access(load) & (ACCESS_VOLATILE | ACCESS_COHERENT))) {
                count = 0;
                continue;
            }
            stores[count++] = instr;
            if (count == std::size(stores)) {
                for (unsigned i = 0; i + 1 < count; ++i) {
                    progress |= nir_instr_move(nir_before_instr(instr), stores[i]);
                }
                count = 0;
            }
        }
    }
    nir_progress(progress, impl, nir_metadata_control_flow);
}

static bool prepare_opencl_bindings(const AirModule &mod, AirEntryPoint &entry) {
    if (entry.stage != NVAIR_STAGE_COMPUTE ||
        entry.args.size() > NVAIR_MAX_BINDINGS - 2u ||
        entry.func_index >= mod.functions.size() ||
        entry.args.size() != mod.functions[entry.func_index].arg_vals.size()) {
        return false;
    }
    // The queue numbers each resource class independently. Only buffer indices include the reserved slots.
    uint32_t buffers = 0, textures = 0, samplers = 0, local = 0;
    for (size_t i = 0; i < entry.args.size(); ++i) {
        auto &arg = entry.args[i];
        if (arg.arg_index != i || arg.array_size != 1u || arg.location_global_val != kInvalidId) {
            return false;
        }
        switch (arg.semantic) {
        case ArgSemantic::Buffer:
            if (arg.location_index != buffers++ ||
                arg.location_index >= NV_ROOT_CBUF_MAX_BUFFERS - NVAIR_CL_USER_BUFFER_BASE) {
                return false;
            }
            arg.location_index += NVAIR_CL_USER_BUFFER_BASE;
            break;
        case ArgSemantic::Texture:
            if (arg.location_index != textures++ || arg.location_index >= NV_ROOT_CBUF_MAX_TEXTURES) {
                return false;
            }
            break;
        case ArgSemantic::Sampler:
            if (arg.location_index != samplers++ || arg.location_index >= NV_ROOT_CBUF_MAX_SAMPLERS) {
                return false;
            }
            break;
        case ArgSemantic::Threadgroup:
            if (arg.location_index != local++ || arg.location_index >= NV_ROOT_CBUF_MAX_TG_BUFFERS) {
                return false;
            }
            break;
        default:
            return false;
        }
    }
    return true;
}

static bool resolve_workgroup(AirEntryPoint &entry, const NVAirCompileOptions *opts) {
    if (opts) {
        const uint16_t limit = opts->max_total_threads_per_threadgroup;
        if (limit > NVAIR_MAX_WORKGROUP_THREADS) {
            return false;
        }
        if (limit && (!entry.max_threads_per_threadgroup || limit < entry.max_threads_per_threadgroup)) {
            entry.max_threads_per_threadgroup = limit;
        }
        const auto &shape = opts->workgroup_size_override;
        if (shape[0] || shape[1] || shape[2]) {
            const uint16_t y = shape[1] ? shape[1] : 1u;
            const uint16_t z = shape[2] ? shape[2] : 1u;
            const auto &required = entry.workgroup_size;
            if (!nvair_workgroup_threads(shape[0], y, z) ||
                (entry.has_fixed_workgroup_size && (shape[0] != required[0] || y != required[1] || z != required[2]))) {
                return false;
            }
            entry.workgroup_size[0] = shape[0];
            entry.workgroup_size[1] = y;
            entry.workgroup_size[2] = z;
            entry.has_fixed_workgroup_size = true;
        }
    }
    if (!entry.has_fixed_workgroup_size) {
        return true;
    }
    const auto &size = entry.workgroup_size;
    const uint32_t count = nvair_workgroup_threads(size[0], size[1], size[2]);
    return count && (!entry.max_threads_per_threadgroup || count <= entry.max_threads_per_threadgroup);
}

static bool resolve_object_storage(const AirModule &mod, AirEntryPoint &entry, const NVAirCompileOptions *opts) {
    const auto &fn = mod.functions[entry.func_index];
    std::vector<AirArgDesc *> args(fn.arg_vals.size());
    for (auto &arg : entry.args) {
        if (arg.arg_index >= args.size() || args[arg.arg_index])
            return false;
        args[arg.arg_index] = &arg;
    }
    std::unordered_map<uint32_t, std::vector<uint8_t>> globals;
    std::unordered_set<uint32_t> unresolved;
    bool evaluated = false;
    auto &storage = entry.object_storage;
    uint32_t payload = 0;
    for (uint32_t i = 0; i < args.size(); ++i) {
        AirArgDesc *arg = args[i];
        const AirValue *av = get_value(mod, &fn, fn.arg_vals[i]);
        const auto semantic = graphics_arg_semantic(mod, av ? av->type_id : kInvalidId, arg);
        if (semantic == ArgSemantic::ObjectPayload) {
            if (payload)
                return false;
            payload = payload_arg_bytes(arg);
        }
        if (semantic != ArgSemantic::Threadgroup)
            continue;
        uint32_t slot = i;
        if (arg) {
            if (!arg->has_location || arg->array_size != 1)
                return false;
            if (arg->location_global_val != kInvalidId) {
                if (!evaluated) {
                    std::unordered_set<uint32_t> defined;
                    if (!evaluate_air_globals(mod, opts, globals, defined, &unresolved))
                        return false;
                    evaluated = true;
                }
                const auto it = globals.find(arg->location_global_val);
                if (it == globals.end() ||
                    unresolved.count(it->first) ||
                    it->second.empty() ||
                    it->second.size() > sizeof(slot))
                    return false;
                arg->location_index = 0;
                std::memcpy(&arg->location_index, it->second.data(), it->second.size());
                arg->location_global_val = kInvalidId;
            }
            slot = arg->location_index;
        }
        if (slot >= NV_ROOT_CBUF_MAX_TG_BUFFERS || (storage.mask & (1u << slot)))
            return false;
        storage.mask |= 1u << slot;
        storage.arg_index[slot] = i;
    }
    storage.payload_bytes = object_payload_bytes(payload);
    return true;
}

static bool assign_vertex_locations(const AirModule &mod, AirEntryPoint &entry) {
    const auto function = mod.functions[entry.func_index].func_type_id;
    if (function >= mod.types.size() || mod.types[function].ret_type >= mod.types.size())
        return false;
    const auto &result = mod.types[mod.types[function].ret_type];
    const bool grouped = result.kind == TypeKind::Struct && result.fields.size() == entry.outputs.size();
    std::array<bool, MAX_VARYING> used {};
    // Reserve explicit spans first so a later declaration cannot split an automatic array.
    for (bool explicitLocation : {true, false}) {
        for (size_t field = 0; field < entry.outputs.size(); ++field) {
            auto &out = entry.outputs[field];
            if (out.disabled ||
                out.semantic != OutSemantic::UserOutput ||
                out.has_explicit_location != explicitLocation)
                continue;
            const size_t count = grouped ? agg_leaf_count(mod, result.fields[field]) : 1;
            if (!count || count > used.size())
                return false;
            if (!explicitLocation) {
                auto first = std::search_n(used.begin(), used.end(), count, false);
                if (first == used.end())
                    return false;
                out.user_loc = static_cast<uint32_t>(first - used.begin());
            }
            if (out.user_loc > used.size() - count)
                return false;
            for (size_t i = 0; i < count; ++i) {
                if (used[out.user_loc + i])
                    return false;
                used[out.user_loc + i] = true;
            }
        }
    }
    return true;
}

static bool specialize_interface(const AirModule &mod, AirEntryPoint &entry, const NVAirCompileOptions *opts) {
    if (!validate_constants(mod, opts))
        return false;
    std::unordered_map<uint32_t, std::vector<uint8_t>> globals;
    std::unordered_set<uint32_t> defined, unresolved;
    bool evaluated = false;
    auto read = [&](uint32_t id, uint32_t &value) {
        if (id == kInvalidId)
            return true;
        if (!evaluated) {
            if (!evaluate_air_globals(mod, opts, globals, defined, &unresolved))
                return false;
            evaluated = true;
        }
        auto it = globals.find(id);
        if (it == globals.end() || unresolved.count(id) || it->second.empty() || it->second.size() > sizeof(value))
            return false;
        value = 0;
        std::memcpy(&value, it->second.data(), it->second.size());
        return true;
    };
    auto resolve = [&](auto &field, uint32_t &slot) {
        uint32_t enabled = 1;
        if (!read(field.predicate, enabled))
            return false;
        field.disabled = !enabled;
        if (!field.disabled && !read(field.location_global_val, slot))
            return false;
        field.location_global_val = kInvalidId;
        return true;
    };
    for (auto &arg : entry.args)
        if (!resolve(arg, arg.location_index))
            return false;
    for (auto &attr : entry.control_point_fields)
        if (!resolve(attr, attr.location_index))
            return false;
    for (auto &out : entry.outputs)
        if (!resolve(out, out.index))
            return false;
    return entry.stage != NVAIR_STAGE_VERTEX || assign_vertex_locations(mod, entry);
}

static NVAirStatus select_entry(NVAirCompiler *compiler,
                                const uint8_t *bc,
                                size_t size,
                                const NVAirCompileOptions *opts,
                                NVAirStage declared,
                                AirModule &mod,
                                AirEntryPoint &chosen,
                                std::string &err) {
    std::vector<AirEntryPoint> entries;
    auto st = decode_module(bc, size, mod, entries, err, compiler);
    if (st != NVAIR_OK)
        return st;
    const char *name =
        opts && opts->entry_name && opts->entry_name[0] ? opts->entry_name : entries.front().name.c_str();
    AirEntryPoint *match = nullptr;
    for (auto &ep : entries) {
        if (ep.name != name)
            continue;
        if (ep.stage == NVAIR_STAGE_UNKNOWN) {
            err = "AIR callback cannot be compiled as a standalone shader";
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
        if ((match && match->stage != ep.stage) || (declared != NVAIR_STAGE_UNKNOWN && declared != ep.stage)) {
            err = "Conflicting shader stages for AIR entry";
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
        match = &ep;
    }
    if (!match) {
        err = std::string("entry point not found: ") + name;
        return NVAIR_ERR_ENTRY_NOT_FOUND;
    }
    chosen = std::move(*match);
    if (!specialize_interface(mod, chosen, opts)) {
        err = "Missing function constant or unresolved AIR interface";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    if (chosen.stage == NVAIR_STAGE_FRAGMENT &&
        std::any_of(chosen.outputs.begin(), chosen.outputs.end(), [](const AirOutDesc &out) {
            return !out.disabled && out.raster_order_group && out.semantic != OutSemantic::RenderTarget;
        })) {
        err = "Fragment raster order groups require an interlock";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    if (chosen.stage == NVAIR_STAGE_OBJECT || chosen.stage == NVAIR_STAGE_MESH) {
        if (chosen.func_index >= mod.functions.size())
            return NVAIR_ERR_UNSUPPORTED_IR;
        for (const auto &arg : chosen.args) {
            if (arg.semantic == ArgSemantic::ObjectPayload &&
                (arg.elem_size > NVAIR_MAX_PAYLOAD_BYTES || arg.alignment > NVAIR_MAX_PAYLOAD_BYTES)) {
                err = "Invalid mesh payload size or alignment";
                return NVAIR_ERR_UNSUPPORTED_IR;
            }
        }
        if (chosen.stage == NVAIR_STAGE_OBJECT && !resolve_object_storage(mod, chosen, opts)) {
            err = "Invalid or unresolved object storage binding";
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
    }
    return NVAIR_OK;
}

static bool mesh_stage(NVAirStage stage) { return stage == NVAIR_STAGE_OBJECT || stage == NVAIR_STAGE_MESH; }

static bool resolve_entry_constraints(AirEntryPoint &entry, const NVAirCompileOptions &opts, NVAirMeshEntry &out) {
    out.stage = entry.stage;
    const bool mesh = mesh_stage(entry.stage);
    if (!mesh && entry.stage != NVAIR_STAGE_COMPUTE)
        return true;
    if (mesh &&
        opts.max_total_threads_per_threadgroup &&
        entry.max_threads_per_threadgroup &&
        opts.max_total_threads_per_threadgroup != entry.max_threads_per_threadgroup)
        return false;
    const bool fixed = entry.has_fixed_workgroup_size;
    if (!resolve_workgroup(entry, &opts))
        return false;
    if (mesh) {
        if (!entry.has_fixed_workgroup_size)
            entry.workgroup_size[0] =
                entry.max_threads_per_threadgroup && entry.max_threads_per_threadgroup < NVAIR_WARP_SIZE
                    ? entry.max_threads_per_threadgroup
                    : NVAIR_WARP_SIZE;
        entry.has_fixed_workgroup_size = fixed;
        out.max_mesh_workgroups = entry.max_mesh_workgroups;
        for (const auto &arg : entry.args)
            if (arg.semantic == ArgSemantic::ObjectPayload)
                out.payload_bytes = arg.elem_size;
    }
    std::memcpy(out.group.size, entry.workgroup_size, sizeof(out.group.size));
    out.group.limit = entry.max_threads_per_threadgroup;
    out.group.fixed = entry.has_fixed_workgroup_size;
    return true;
}

static bool lookup_shader(NVAirCompiler *compiler,
                          const uint8_t key[32],
                          const NVAirCompileOptions &opts,
                          NVAirStage declared,
                          CacheRecord &rec,
                          bool memory_only = false) {
    if (opts.skip_cache || opts.dump_nir)
        return false;
    const bool resident = compiler->cache.load(key, rec);
    if (!resident && (memory_only || !cache_load_record(opts.cache_dir, key, rec)))
        return false;
    const auto &r = rec.reflection;
    if (rec.sm != compiler->dev.sm ||
        (opts.dump_asm && rec.asm_str.empty()) ||
        (opts.disable_tensor_cores && rec.matrix_usage != NVAIR_MATRIX_NONE) ||
        (r.requires_disjoint_buffers && !(opts.assume_disjoint_ro_buffer_mask & r.disjoint_ro_buffer_mask)) ||
        !nvair_entry_matches(&opts, declared, &r) ||
        !nvair_cached_stage_matches(r.entry.stage, &r.entry.group, rec.stage, &r, rec.local_size) ||
        (rec.stage == NVAIR_STAGE_OBJECT &&
         !nvair_object_storage_matches(&r.object_storage, &r, rec.task_payload_smem_size, rec.smem_size)))
        return false;
    if (!resident)
        compiler->cache.store(key, CacheRecord(rec));
    return true;
}

static NVAirStatus decode_program(NVAirCompiler *compiler,
                                  const uint8_t *bc,
                                  size_t size,
                                  NVAirStage declared,
                                  NVAirCompileOptions &opts,
                                  AirModule &mod,
                                  AirEntryPoint &chosen,
                                  NVAirMeshEntry &constraints,
                                  std::vector<NVAirLinkedFunction> &links,
                                  std::vector<LinkedAirUnit> &units,
                                  std::string &err) {
    for (uint32_t i = 0; i < opts.num_linked_functions; ++i) {
        auto link = opts.linked_functions[i];
        auto status = prepare_link(link, units.emplace_back(), err, compiler);
        if (status != NVAIR_OK)
            return status;
        links.push_back(link);
    }
    opts.linked_functions = links.data();
    auto status = select_entry(compiler, bc, size, &opts, declared, mod, chosen, err);
    if (status != NVAIR_OK)
        return status;
    if (!resolve_entry_constraints(chosen, opts, constraints)) {
        err = "Incompatible threadgroup constraints";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    if (opts.opencl_mode && !prepare_opencl_bindings(mod, chosen)) {
        err = "Invalid OpenCL kernel bindings";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    if (opts.raytracing_runtime && !opts.opencl_mode)
        return link_raytracing_runtime(opts, mod, units, err);
    return NVAIR_OK;
}

static bool localize_mesh_offset(nir_builder *b, nir_intrinsic_instr *intrin, void *) {
    if ((intrin->intrinsic != nir_intrinsic_store_per_vertex_output &&
         intrin->intrinsic != nir_intrinsic_store_per_primitive_output) ||
        nir_intrinsic_io_semantics(intrin).num_slots != 1 ||
        !nir_src_is_const(intrin->src[2]) ||
        nir_src_as_uint(intrin->src[2]) != 0)
        return false;
    // Keep the single-slot offset inside the control flow cloned for each warp.
    b->cursor = nir_before_instr(&intrin->instr);
    nir_src_rewrite(&intrin->src[2], nir_imm_int(b, 0));
    return true;
}

// NIR and NAK can eliminate even a volatile load. Keep its full value live through a private per-lane store
// after scratch promotion, unless an unconditional store already consumes it.
static bool lower_ordered_reads(nir_shader *shader, uint32_t limit) {
    auto *impl = nir_shader_get_entrypoint(shader);
    nir_builder b = nir_builder_create(impl);
    constexpr uint32_t alignment = sizeof(uint64_t);
    const uint64_t offset = (uint64_t(shader->scratch_size) + alignment - 1) & ~uint64_t(alignment - 1);
    bool progress = false;
    nir_foreach_block(block, impl) {
        nir_foreach_instr_safe(ins, block) {
            if (ins->type != nir_instr_type_intrinsic || nir_instr_as_intrinsic(ins)->intrinsic != nir_intrinsic_use)
                continue;
            auto *value = nir_instr_as_intrinsic(ins)->src[0].ssa;
            b.cursor = nir_instr_remove(ins);
            progress = true;
            bool stored = false;
            nir_foreach_use(src, value) {
                auto *user = nir_src_use_instr(src);
                if (user->block != block || user->type != nir_instr_type_intrinsic)
                    continue;
                auto *op = nir_instr_as_intrinsic(user);
                if ((op->intrinsic == nir_intrinsic_store_global || op->intrinsic == nir_intrinsic_store_shared) &&
                    src == &op->src[0] &&
                    nir_intrinsic_write_mask(op) == nir_component_mask(value->num_components)) {
                    // A later overlapping store must not erase this use during vectorization.
                    nir_intrinsic_set_access(
                        op, static_cast<gl_access_qualifier>(nir_intrinsic_access(op) | ACCESS_KEEP_SCALAR));
                    stored = true;
                    break;
                }
            }
            if (stored)
                continue;
            const auto end = offset + (value->bit_size == 64 ? sizeof(uint64_t) : sizeof(uint32_t));
            if (end > limit)
                return false;
            shader->scratch_size = std::max(shader->scratch_size, static_cast<uint32_t>(end));
            // Already-lowered stores cannot be merged when successive reads share this slot.
            _nir_store_scratch_nv_indices idx {};
            idx.align_mul = alignment;
            auto *addr = nir_imm_int(&b, static_cast<int>(offset));
            auto *zero = nir_imm_int(&b, 0);
            for (unsigned i = 0; i < value->num_components; ++i) {
                auto *lane = nir_channel(&b, value, i);
                auto *word = lane->bit_size == 64 ? nir_unpack_64_2x32(&b, lane) : nir_u2u32(&b, lane);
                _nir_build_store_scratch_nv(&b, word, addr, zero, idx);
            }
        }
    }
    nir_progress(progress, impl, nir_metadata_control_flow);
    return true;
}

struct FragmentLoadState {
    nir_def *helper;
    bool mutable_load;
};

static bool guard_fragment_load(nir_builder *b, nir_intrinsic_instr *op, void *data) {
    const bool constant = op->intrinsic == nir_intrinsic_load_global_constant;
    if ((!constant && op->intrinsic != nir_intrinsic_load_global) || !(nir_intrinsic_access(op) & ACCESS_SKIP_HELPERS))
        return false;

    // A discard changes the helper mask, including logical discards before interlock retirement.
    auto &state = *static_cast<FragmentLoadState *>(data);
    state.mutable_load |= !constant;
    auto &helper = state.helper;
    if (!helper || b->shader->info.fs.uses_discard) {
        b->cursor = b->shader->info.fs.uses_discard ? nir_before_instr(&op->instr) : nir_before_impl(b->impl);
        helper = nir_is_helper_invocation(b, 1);
    }

    // NAK predicates every chunk of a bounded load, including accesses it must split for alignment.
    b->cursor = nir_before_instr(&op->instr);
    auto *addr = op->src[0].ssa;
    auto *zero = nir_imm_int(b, 0);
    const auto count = op->def.num_components;
    const auto bits = op->def.bit_size;
    auto *size = nir_bcsel(b, helper, zero, nir_imm_int(b, count * bits / CHAR_BIT));
    auto *value = constant ? nir_load_global_constant_bounded(b, count, bits, addr, zero, size)
                           : nir_load_global_bounded(b, count, bits, addr, zero, size);
    nir_intrinsic_copy_const_indices(nir_def_as_intrinsic(value), op);
    nir_def_replace(&op->def, value);
    return true;
}

static void emit_fragment_ticket(nir_builder *b, bool release) {
    constexpr auto modes = static_cast<nir_variable_mode>(nir_var_image | nir_var_mem_global | nir_var_mem_ssbo);
    if (release)
        nir_scoped_memory_barrier(b, SCOPE_DEVICE, NIR_MEMORY_RELEASE, modes);

    auto *active = nir_ballot(b, 1, NAK_SUBGROUP_SIZE, nir_inot(b, nir_is_helper_invocation(b, 1)));
    auto *leader = nir_ieq(b, nir_load_subgroup_invocation(b), nir_ufind_msb(b, active));
    auto *guard = nir_push_if(b, leader);
    _nir_load_sysval_nv_indices sys {};
    sys.base = NAK_SV_AFFINITY;
    sys.access = ACCESS_CAN_REORDER;
    auto *affinity = _nir_build_load_sysval_nv(b, 32, sys);
    sys.base = NAK_SV_ORDERING_TICKET;
    sys.access = static_cast<gl_access_qualifier>(0);
    auto *ticket = _nir_build_load_sysval_nv(b, 32, sys);

    // Each GPC owns 256 counters. The upper half advances when the last warp in a tile retires.
    constexpr unsigned tickets = UINT8_MAX + 1u;
    auto *gpc = nir_iand_imm(b, affinity, UINT8_MAX);
    auto *index = nir_iadd(b, nir_imul_imm(b, gpc, tickets), nir_iand_imm(b, ticket, UINT8_MAX));
    auto *base = emit_ldc(b, 1, 64, NV_FRAGMENT_INTERLOCK_CBUF_INDEX, nir_imm_int(b, 0), alignof(uint64_t));
    auto *slot = nir_iadd(b, base, nir_u2u64(b, nir_imul_imm(b, index, sizeof(uint32_t))));
    auto *counter = nir_iadd_imm(b, slot, sizeof(uint16_t));
    auto *expected = nir_ushr_imm(b, ticket, 16);
    auto *wait = nir_push_loop(b);
    auto *current = nir_load_global(b, 1, 16, counter, ACCESS_VOLATILE, alignof(uint16_t));
    nir_break_if(b, nir_ieq(b, expected, nir_u2u32(b, current)));
    nir_pop_loop(b, wait);
    if (release) {
        constexpr unsigned step = 2u * tickets;
        constexpr unsigned progress = UINT16_MAX & ~(step - 1u);
        auto *increment = nir_iadd_imm(b, nir_iand_imm(b, ticket, progress), step);
        nir_global_atomic(b, 32, slot, increment, ACCESS_COHERENT, nir_atomic_op_iadd);
    }
    nir_pop_if(b, guard);
    if (!release)
        nir_scoped_memory_barrier(b, SCOPE_DEVICE, NIR_MEMORY_ACQUIRE, modes);
}

static bool lower_fragment_interlock(nir_shader *shader) {
    auto *impl = nir_shader_get_entrypoint(shader);
    auto b = nir_builder_create(impl);
    nir_variable *discard = nullptr;
    std::vector<nir_intrinsic_instr *> writes;
    if (shader->info.fs.uses_discard) {
        // Keep a real lane available for ticket retirement even if divergent branches discard the entire warp.
        discard = nir_local_variable_create(impl, glsl_bool_type(), "discard");
        b.cursor = nir_before_impl(impl);
        nir_store_var(&b, discard, nir_imm_bool(&b, false), 1);
    }
    nir_foreach_block(block, impl) {
        nir_foreach_instr_safe(ins, block) {
            if (ins->type == nir_instr_type_jump) {
                auto type = nir_instr_as_jump(ins)->type;
                if (type == nir_jump_halt || type == nir_jump_return)
                    return false;
            }
            if (!discard || ins->type != nir_instr_type_intrinsic)
                continue;
            auto *op = nir_instr_as_intrinsic(ins);
            if (op->intrinsic == nir_intrinsic_demote || op->intrinsic == nir_intrinsic_demote_if) {
                b.cursor = nir_instr_remove(ins);
                auto *kill = op->intrinsic == nir_intrinsic_demote
                                 ? nir_imm_bool(&b, true)
                                 : nir_ior(&b, nir_load_var(&b, discard), op->src[0].ssa);
                nir_store_var(&b, discard, kill, 1);
            } else if (op->intrinsic == nir_intrinsic_is_helper_invocation) {
                b.cursor = nir_after_instr(ins);
                auto *helper = nir_ior(&b, &op->def, nir_load_var(&b, discard));
                nir_def_rewrite_uses_after(&op->def, helper);
            } else if (nir_intrinsic_writes_external_memory(op)) {
                writes.push_back(op);
            }
        }
    }
    for (auto *op : writes) {
        b.cursor = nir_before_instr(&op->instr);
        auto *branch = nir_push_if(&b, nir_inot(&b, nir_load_var(&b, discard)));
        nir_instr_move(b.cursor, &op->instr);
        auto *value = nir_instr_def(&op->instr);
        nir_def *skipped = nullptr;
        if (value) {
            nir_push_else(&b, branch);
            skipped = nir_undef(&b, value->num_components, value->bit_size);
        }
        nir_pop_if(&b, branch);
        if (value) {
            auto *result = nir_if_phi(&b, value, skipped);
            nir_foreach_use_including_if_safe(use, value) {
                if (nir_src_is_if(use) || nir_src_use_instr(use) != nir_def_instr(result))
                    nir_src_rewrite(use, result);
            }
        }
    }
    b.cursor = nir_before_impl(impl);
    emit_fragment_ticket(&b, false);
    b.cursor = nir_after_impl(impl);
    emit_fragment_ticket(&b, true);
    if (discard)
        nir_demote_if(&b, nir_load_var(&b, discard));
    nir_progress(true, impl, nir_metadata_none);
    if (discard)
        nir_lower_vars_to_ssa(shader);
    nir_shader_gather_info(shader, impl);
    return true;
}

static bool preserve_subword_offsets(nir_builder *b, nir_alu_instr *alu, void *) {
    if (alu->op != nir_op_u2u64)
        return false;
    auto *src = nir_def_as_alu_or_null(alu->src[0].src.ssa);
    if (src && src->op == nir_op_u2u32)
        alu = src;
    const unsigned bits = alu->src[0].src.ssa->bit_size;
    if (bits != 8 && bits != 16)
        return false;

    // NAK strips u2u64 for uniform-base addresses. A plain u2u32 folds into it and leaves undefined high bytes.
    b->cursor = nir_before_instr(&alu->instr);
    auto *value = nir_ssa_for_alu_src(b, alu, 0);
    auto *zero = nir_imm_zero(b, value->num_components, bits);
    auto *word =
        bits == 16 ? nir_pack_32_2x16_split(b, value, zero) : nir_pack_32_4x8_split(b, value, zero, zero, zero);
    nir_def_replace(&alu->def, nir_u2uN(b, word, alu->def.bit_size));
    return true;
}

static bool split_wide_global_nv_load(nir_builder *b, nir_intrinsic_instr *intr, void *) {
    if (intr->intrinsic != nir_intrinsic_load_global_nv || intr->def.bit_size < 8u) {
        return false;
    }
    const unsigned bytes = (intr->def.bit_size / 8u) * intr->def.num_components;
    const uint32_t align_mul = nir_intrinsic_has_align_mul(intr) ? nir_intrinsic_align_mul(intr) : 1u;
    const uint32_t align_off = nir_intrinsic_has_align_offset(intr) ? nir_intrinsic_align_offset(intr) : 0u;
    const uint32_t eff_mul = (align_mul != 0u) ? align_mul : 1u;
    const uint32_t eff_off = align_off % eff_mul;
    const uint32_t align = nir_combined_align(eff_mul, eff_off);
    if (bytes == 0u || bytes > NIR_MAX_VEC_COMPONENTS * sizeof(uint64_t) ||
        (bytes <= align && bytes <= 16u && util_is_power_of_two_nonzero(bytes))) {
        return false;
    }

    b->cursor = nir_before_instr(&intr->instr);
    const int base = nir_intrinsic_has_base(intr) ? nir_intrinsic_base(intr) : 0;
    const auto access = nir_intrinsic_has_access(intr) ? nir_intrinsic_access(intr) : static_cast<gl_access_qualifier>(0);
    nir_def *pieces[NIR_MAX_VEC_COMPONENTS * sizeof(uint64_t)];
    unsigned piece_count = 0u;
    unsigned off = 0u;
    while (off < bytes) {
        const unsigned rem = bytes - off;
        const uint32_t piece_align = nir_combined_align(eff_mul, (eff_off + off) % eff_mul);
        unsigned chunk = std::min<unsigned>(std::min<unsigned>(16u, piece_align), 1u << (util_last_bit(rem) - 1u));
        if (chunk == 0u) {
            chunk = 1u;
        }
        const unsigned pcomps = (chunk >= 4u) ? (chunk / 4u) : 1u;
        const unsigned pbits = (chunk >= 4u) ? 32u : (chunk * 8u);
        _nir_load_global_nv_indices idx {};
        idx.access = access;
        idx.base = base + static_cast<int>(off);
        idx.align_mul = chunk;
        idx.align_offset = 0u;
        pieces[piece_count++] =
            _nir_build_load_global_nv(b, pcomps, pbits, intr->src[0].ssa, intr->src[1].ssa, intr->src[2].ssa, idx);
        off += chunk;
    }
    nir_def_replace(
        &intr->def, nir_extract_bits(b, pieces, piece_count, 0u, intr->def.num_components, intr->def.bit_size));
    return true;
}

NVAirStatus compile_checked(NVAirCompiler *compiler,
                            nir_shader *nir,
                            const NVAirCompileOptions *options,
                            struct nak_shader_bin *&bin,
                            std::string &err,
                            bool *requires_matrix) {
    bin = nullptr;
    struct nak_fs_key fs_key {};
    fs_key.force_sample_shading = options && options->force_sample_shading;
    const bool fragment = nir->info.stage == MESA_SHADER_FRAGMENT;
    const uint8_t matrix_k = options && options->disable_tensor_cores ? 0u : compiler->matrix_k;
    nir_shader_alu_pass(nir, preserve_subword_offsets, nir_metadata_control_flow, nullptr);
    auto status = nvair_validate_nir_for_nak(nir, &compiler->dev, true, err, matrix_k, requires_matrix);
    if (status == NVAIR_OK && nir->info.stage != MESA_SHADER_COMPUTE)
        status = nvair_validate_sph_for_nak(&compiler->dev, nir, err);
    if (status != NVAIR_OK)
        return status;

    /* Upstream nak_postprocess_nir's nir_lower_mem_access_bit_sizes does not cover
     * load_global_nv; split wide, unaligned, or non-power-of-two predicated global
     * loads into aligned chunks sharing the bounds predicate before entering NAK. */
    nir_shader_intrinsics_pass(nir, split_wide_global_nv_load, nir_metadata_control_flow, nullptr);

    bin = nak_compile_shader(nir,
                             options && options->dump_asm,
                             compiler->nak,
                             static_cast<nir_variable_mode>(0),
                             fragment ? &fs_key : nullptr,
                             options && options->has_object_shader);
    if (!bin) {
        err = "NAK backend failed to compile NIR shader";
        return NVAIR_ERR_NAK_COMPILE;
    }
    return NVAIR_OK;
}

#ifdef DEBUG
static void append_memory_stats(std::string &dump, nir_function_impl *cimpl) {
    unsigned immutable = 0, ordered = 0, volatile_reads = 0, volatile_writes = 0;
    unsigned prmt = 0, shfr = 0, urol = 0;
    nir_foreach_block(block, cimpl) {
        nir_foreach_instr(ins, block) {
            if (ins->type == nir_instr_type_alu) {
                auto op = nir_instr_as_alu(ins)->op;
                prmt += op == nir_op_prmt_nv;
                shfr += op == nir_op_shfr;
                urol += op == nir_op_urol;
            }
            if (ins->type != nir_instr_type_intrinsic)
                continue;
            auto *op = nir_instr_as_intrinsic(ins);
            immutable += op->intrinsic == nir_intrinsic_load_global_constant;
            ordered += op->intrinsic == nir_intrinsic_load_global;
            if (nir_intrinsic_has_access(op) && (nir_intrinsic_access(op) & ACCESS_VOLATILE)) {
                volatile_reads +=
                    op->intrinsic == nir_intrinsic_load_global || op->intrinsic == nir_intrinsic_load_shared;
                volatile_writes +=
                    op->intrinsic == nir_intrinsic_store_global || op->intrinsic == nir_intrinsic_store_shared;
            }
        }
    }
    dump += "\nprmt=" + std::to_string(prmt) + " shfr=" + std::to_string(shfr) + " urol=" + std::to_string(urol);
    dump += "\nimmutable_loads=" +
            std::to_string(immutable) +
            " ordered_loads=" +
            std::to_string(ordered) +
            " volatile_reads=" +
            std::to_string(volatile_reads) +
            " volatile_writes=" +
            std::to_string(volatile_writes) +
            "\n";
}

static void append_bounds_stats(std::string &dump, nir_function_impl *impl) {
    unsigned bounded = 0, immutable = 0;
    nir_foreach_block(block, impl) {
        nir_foreach_instr(ins, block) {
            if (ins->type != nir_instr_type_intrinsic)
                continue;
            auto op = nir_instr_as_intrinsic(ins)->intrinsic;
            bounded += op == nir_intrinsic_load_global_bounded;
            immutable += op == nir_intrinsic_load_global_constant_bounded;
        }
    }
    dump += "bounded_loads=" + std::to_string(bounded) + " bounded_immutable=" + std::to_string(immutable) + "\n";
}
#endif

static bool has_dynamic_private_scratch(nir_function_impl *impl) {
    bool load = false, store = false;
    nir_foreach_block(block, impl) {
        nir_foreach_instr(ins, block) {
            if (ins->type != nir_instr_type_intrinsic)
                continue;
            auto *op = nir_instr_as_intrinsic(ins);
            const bool write = op->intrinsic == nir_intrinsic_store_scratch;
            if (!write && op->intrinsic != nir_intrinsic_load_scratch)
                continue;
            const auto *value = write ? op->src[0].ssa : &op->def;
            if (value->bit_size != 32 || value->num_components != 1 || nir_src_is_const(op->src[write ? 1 : 0]))
                return false;
            store |= write;
            load |= !write;
        }
    }
    return load && store;
}

using CompileKey = std::tuple<NVAirCompiler *, NVAirStage, std::array<uint8_t, sizeof(NVAirShaderResult::cache_key)>>;

struct PendingCompile {
    std::condition_variable completed;
    bool done = false;
    NVAirStatus status = NVAIR_ERR_OUT_OF_MEMORY;
    char error[sizeof(NVAirShaderResult::error_msg)] {};
    std::unique_ptr<CacheRecord> record;
};

static std::mutex compile_mutex;
static std::map<CompileKey, std::shared_ptr<PendingCompile>> pending_compiles;

struct CompileOwner {
    CompileKey key {};
    std::shared_ptr<PendingCompile> pending;
    NVAirShaderResult **result;

    ~CompileOwner() {
        if (!pending)
            return;
        {
            std::lock_guard lock(compile_mutex);
            pending_compiles.erase(key);
            if (pending.use_count() == 1)
                return;
        }
        // Snapshot only for joiners. The caller owns its result and the LRU may already have evicted it.
        if (auto *shader = *result) {
            pending->status = shader->status;
            if (shader->status != NVAIR_OK) {
                std::memcpy(pending->error, shader->error_msg, sizeof(pending->error));
            } else {
                try {
                    pending->record = std::make_unique<CacheRecord>();
                    populate_cache_record(*shader, *pending->record);
                } catch (const std::bad_alloc &) {
                    pending->status = NVAIR_ERR_OUT_OF_MEMORY;
                }
            }
        }
        {
            std::lock_guard lock(compile_mutex);
            pending->done = true;
        }
        pending->completed.notify_all();
    }
};

NVAirStatus compile_bitcode_impl(NVAirCompiler *compiler,
                                 const uint8_t *bc,
                                 size_t bc_size,
                                 const NVAirCompileOptions *opts,
                                 NVAirShaderResult **out_result,
                                 NVAirStage declared = NVAIR_STAGE_UNKNOWN) {
    if (!compiler || !bc || bc_size < 4 || !out_result) {
        return NVAIR_ERR_INVALID_ARG;
    }
    *out_result = nullptr;

    NVAirCompileOptions effective {};
    std::vector<NVAirLinkedFunction> links;
    std::vector<nvair::LinkedAirUnit> linked_units;
    std::string err;
    auto settings = effective_options(compiler, opts, effective);
    if (settings != NVAIR_OK) {
        *out_result =
            &alloc_error_result(settings, compiler->dev.sm, err.empty() ? "Invalid compile options" : err)->pub;
        return settings;
    }
    opts = &effective;
    const uint8_t matrix_k = opts->disable_tensor_cores ? 0u : compiler->matrix_k;
    uint8_t cache_key[32] {};

    const bool want_cache = !opts->skip_cache && !opts->dump_nir;
    compute_compile_cache_key(compiler->dev.sm, compiler->dev.chipset, bc, bc_size, opts, cache_key);
    std::unique_ptr<CacheRecord> rec;
    CompileOwner owner {.result = out_result};
    if (want_cache) {
        try {
            rec = std::make_unique<CacheRecord>();
            auto hit = [&] {
                auto *h = new ResultHolder();
                fill_pub_from_cache(h, *rec, cache_key);
                *out_result = &h->pub;
                return NVAIR_OK;
            };
            if (lookup_shader(compiler, cache_key, effective, declared, *rec, true))
                return hit();

            owner.key = CompileKey {compiler, declared, std::to_array(cache_key)};
            std::unique_lock lock(compile_mutex);
            if (auto it = pending_compiles.find(owner.key); it != pending_compiles.end()) {
                auto pending = it->second;
                pending->completed.wait(lock, [&] { return pending->done; });
                lock.unlock();
                if (pending->status != NVAIR_OK) {
                    *out_result = &alloc_error_result(pending->status, compiler->dev.sm, pending->error)->pub;
                    return pending->status;
                }
                *rec = *pending->record;
                return hit();
            }
            owner.pending = pending_compiles.emplace(owner.key, std::make_shared<PendingCompile>()).first->second;
            lock.unlock();
            // A previous owner may have published between our memory miss and registration.
            if (lookup_shader(compiler, cache_key, effective, declared, *rec))
                return hit();
        } catch (const std::bad_alloc &) {
            return NVAIR_ERR_OUT_OF_MEMORY;
        }
    }
    AirModule mod;
    AirEntryPoint chosen;
    NVAirMeshEntry constraints {};
    auto st =
        decode_program(compiler, bc, bc_size, declared, effective, mod, chosen, constraints, links, linked_units, err);
    if (st != NVAIR_OK) {
        *out_result = &alloc_error_result(st, compiler->dev.sm, err)->pub;
        return st;
    }
    nir_shader *nir = nullptr;
    auto h = std::make_unique<ResultHolder>();
    auto &refl = h->pub.reflection;
    std::vector<uint8_t> rodata;
    nvair::ScratchLayoutInfo scratch_layout;
    st = nvair::translate_air_to_nir(mod,
                                     chosen,
                                     compiler->nak,
                                     opts,
                                     linked_units.empty() ? nullptr : &linked_units,
                                     &nir,
                                     refl,
                                     &rodata,
                                     err,
                                     &scratch_layout,
                                     compiler->dev.sm);
    if (st != NVAIR_OK || !nir) {
        if (nir) {
            ralloc_free(nir);
        }
        *out_result = &alloc_error_result(st != NVAIR_OK ? st : NVAIR_ERR_UNSUPPORTED_IR, compiler->dev.sm, err)->pub;
        return st != NVAIR_OK ? st : NVAIR_ERR_UNSUPPORTED_IR;
    }

    refl.entry = constraints;
    refl.object_storage = chosen.object_storage;
    refl.max_threads_per_threadgroup = chosen.max_threads_per_threadgroup;
    if (opts->opencl_mode) {
        nir_lower_convert_alu_types(nir, nullptr);
    }
    refl.can_pair_threadgroups = can_pair_threadgroups(nir);
    bool prefer_unsplit_single_warp = false;

    struct CompilePolicy {
        bool allow_partial_scratch_promote;
        uint32_t max_if_else_tree_size;
        uint32_t max_unroll_override;
        bool sink_loads_and_copies;
    };

    struct RetryLimits {
        uint32_t min_warps = 0;
        uint32_t max_slm = UINT32_MAX;
    };

    nir_function_impl *init_impl = nir_shader_get_entrypoint(nir);
    const bool has_loops = init_impl && nir_find_next_loop(nir_start_block(init_impl));
    if (has_loops && nir->info.stage == MESA_SHADER_COMPUTE)
        nvair_lower_byte_pitch_reads(init_impl);
    const bool has_locals = (init_impl && !exec_list_is_empty(&init_impl->locals));
    const bool has_scratch = (nir->scratch_size > 0u);
    constexpr uint32_t kRetryInstructionThreshold = 128u;
    constexpr uint32_t kRetryCodeBytes = 32u * 1024u;
    constexpr uint32_t kInstructionBytes = 16u;
    constexpr uint32_t kRetryRegisterThreshold = 64u;
    uint32_t init_instrs = 0u;
    const bool has_retry_work = has_loops || has_scratch || has_locals;
    if (init_impl && !has_retry_work) {
        nir_foreach_block(blk, init_impl) {
            nir_foreach_instr(ins, blk) {
                (void)ins;
                if (++init_instrs >= kRetryInstructionThreshold) {
                    break;
                }
            }
            if (init_instrs >= kRetryInstructionThreshold) {
                break;
            }
        }
    }
    const bool can_retry_occupancy = has_retry_work || init_instrs >= kRetryInstructionThreshold;
    nir_shader *backup_nir = can_retry_occupancy ? nir_shader_clone(nullptr, nir) : nullptr;

    NVAirStatus preflight_err_st = NVAIR_OK;
    std::string preflight_err_msg;

    const uint32_t shared_bytes = 1024u * compiler->dev.sm_smem_sizes_kB[compiler->dev.sm_smem_size_count - 1u];
    const bool has_fixed_group = nir->info.stage == MESA_SHADER_COMPUTE && !nir->info.workgroup_size_variable;
    const auto &size = nir->info.workgroup_size;
    const uint32_t group_warps =
        has_fixed_group ? DIV_ROUND_UP(nvair_workgroup_threads(size[0], size[1], size[2]), NVAIR_WARP_SIZE) : 0u;
    auto resident_warps = [&](uint32_t limit, uint16_t frame, uint32_t smem) {
        if (!has_fixed_group)
            return frame ? std::min(limit, shared_bytes / (NVAIR_WARP_SIZE * frame)) : limit;
        if (!group_warps)
            return 0u;
        // The static reservation already includes any promoted private frame.
        const uint32_t bytes = ALIGN_POT(std::max(smem, group_warps * NVAIR_WARP_SIZE * frame), kSharedMemoryAlignment);
        const uint32_t blocks = std::min<uint32_t>(compiler->dev.max_blocks_per_mp, limit / group_warps);
        return group_warps * (bytes ? std::min(blocks, shared_bytes / bytes) : blocks);
    };
    auto occupancy = [&](const nak_shader_info &info, uint16_t frame) {
        return resident_warps(info.max_warps_per_sm, frame, has_fixed_group ? info.cs.smem_size : 0u);
    };

    enum class Placement { Shared, Split, Local };
    struct Scratch {
        uint16_t frame = 0;
        uint32_t stack_accesses = 0;
        bool dynamic = false;
    };
    constexpr uint32_t kMaxLocalStack = 256u;

    // Conservatively include every candidate that reaches NAK, including a register-pressure retry.
    bool requires_matrix = false;
    bool try_specialization = backup_nir && has_loops;
    bool specialized = false;
    auto compile_candidate = [&](nir_shader *cand,
                                 const CompilePolicy &pol,
                                 nvair::FixedCbufReads &reads,
                                 std::string *out_nir_dump,
                                 Scratch &scratch,
                                 RetryLimits limits,
                                 Placement placement = Placement::Shared) -> struct nak_shader_bin * {
        scratch = Scratch {};
        const bool split_stack = placement == Placement::Split;
        const nir_shader_compiler_options *orig_opts = cand->options;
        nir_shader_compiler_options custom_opts {};
        if (pol.max_unroll_override > 0u && orig_opts) {
            custom_opts = *orig_opts;
            custom_opts.max_unroll_iterations = pol.max_unroll_override;
            if (custom_opts.max_unroll_iterations_aggressive > pol.max_unroll_override) {
                custom_opts.max_unroll_iterations_aggressive = pol.max_unroll_override;
            }
            cand->options = &custom_opts;
        }

        nvair::ScratchLayoutInfo cand_scratch_layout = scratch_layout;
        nvair_opt_promote_scratch(cand, &cand_scratch_layout, pol.allow_partial_scratch_promote);

        nir_function_impl *cimpl = nir_shader_get_entrypoint(cand);
        if (cimpl && !exec_list_is_empty(&cimpl->locals)) {
            nir_split_array_vars(cand, nir_var_function_temp);
            nir_shrink_vec_array_vars(cand, nir_var_function_temp);
            if (pol.max_if_else_tree_size > 0u) {
                nir_lower_indirect_derefs_to_if_else_trees(cand, nir_var_function_temp, pol.max_if_else_tree_size);
            }
        }

        if (!opts->disable_hw_cbufs) {
            reads.lower(cand, refl);
        }
        if (out_nir_dump) {
            char *s = nir_shader_as_str(cand, nullptr);
            if (s) {
                *out_nir_dump = s;
#ifdef DEBUG
                append_memory_stats(*out_nir_dump, cimpl);
#endif
                ralloc_free(s);
            }
        }

        if (cand->info.stage == MESA_SHADER_FRAGMENT) {
            nir_lower_returns(cand);
            if (BITSET_TEST(cand->info.system_values_read, SYSTEM_VALUE_SAMPLE_ID) ||
                BITSET_TEST(cand->info.system_values_read, SYSTEM_VALUE_SAMPLE_POS) ||
                cand->info.fs.uses_sample_qualifier ||
                (cand->info.fs.pixel_interlock_ordered && opts->force_sample_shading)) {
                cand->info.fs.uses_sample_shading = true;
            }
        }

        nvair_mark_dont_unroll_barrier_loops(cand);
        bool uses_matrix = false;
        {
            std::string verr;
            NVAirStatus vst = nvair_validate_nir_for_nak(cand, &compiler->dev, false, verr, matrix_k, &uses_matrix);
            if (vst != NVAIR_OK) {
                preflight_err_st = vst;
                preflight_err_msg = verr;
                cand->options = orig_opts;
                return nullptr;
            }
        }
        preprocess_air_nir(cand, compiler->nak);

        if (cand->info.stage == MESA_SHADER_COMPUTE) {
            nir_opt_load_store_update_alignments(cand);
            nvair_opt_compute_branches(cand);
            if (try_specialization && !cand->scratch_size && cimpl && exec_list_is_empty(&cimpl->locals))
                specialized = nvair_specialize_reads(cand, kRetryCodeBytes / kInstructionBytes);
            nvair_opt_predicate_zero_loads(cand, refl, reads);
#ifdef DEBUG
            if (out_nir_dump)
                append_bounds_stats(*out_nir_dump, cimpl);
#endif
        }

        if (cand->info.stage == MESA_SHADER_COMPUTE && !pol.max_unroll_override) {
            nvair_opt_strip_mine_loops(cand);
        }

        // Re-run scratch and local-var promotion after preprocessing unrolls fixed-count loops.
        bool post_promote = false;
        if (cand->scratch_size > 0u &&
            nvair_opt_promote_scratch(cand, &cand_scratch_layout, pol.allow_partial_scratch_promote)) {
            post_promote = true;
        }
        if (cimpl && !exec_list_is_empty(&cimpl->locals)) {
            nir_split_array_vars(cand, nir_var_function_temp);
            nir_shrink_vec_array_vars(cand, nir_var_function_temp);
            post_promote = true;
        }
        if (post_promote) {
            nir_lower_vars_to_ssa(cand);
            nir_opt_copy_prop(cand);
            nir_opt_constant_folding(cand);
            nir_opt_dce(cand);
            nir_remove_dead_variables(cand, nir_var_function_temp, nullptr);
        }

        // Sink address arithmetic after unrolling, keeping loads early on the primary path.
        nir_move_options sink_opts = nir_move_alu;
        if (pol.sink_loads_and_copies) {
            sink_opts = static_cast<nir_move_options>(sink_opts |
                                                      nir_move_const_undef |
                                                      nir_move_copies |
                                                      nir_move_load_ubo |
                                                      nir_move_load_input |
                                                      nir_move_comparisons);
        }
        nir_opt_sink(cand, sink_opts);
        if (opts->opencl_mode && cimpl && !pol.sink_loads_and_copies) {
            group_shared_copies(cimpl);
        }

        if (cand->info.stage == MESA_SHADER_COMPUTE &&
            cand->info.shared_size == 0u &&
            placement != Placement::Local &&
            !opts->disable_smem_scratch &&
            !opts->disable_hw_cbufs) {
            if (cimpl && !exec_list_is_empty(&cimpl->locals)) {
                nir_lower_vars_to_explicit_types(cand, nir_var_function_temp, glsl_get_natural_size_align_bytes);
                nir_lower_explicit_io(cand, nir_var_function_temp, nir_address_format_32bit_offset);
                nir_remove_dead_variables(cand, nir_var_function_temp, nullptr);
                nir_opt_copy_prop(cand);
                nir_opt_constant_folding(cand);
                nir_opt_dce(cand);
            }
            if (cimpl && cand->scratch_size > 0u) {
                scratch.dynamic =
                    !split_stack && cand->scratch_size <= kMaxLocalStack && has_dynamic_private_scratch(cimpl);
                nvair_opt_lower_scratch_to_smem(
                    cand, compiler->dev, refl, opts, &scratch.frame, split_stack, &scratch.stack_accesses);
            }
        }

        // NAK starts SLM at scratch_size. Register allocation can only add spills or lower residency.
        if ((split_stack && !scratch.stack_accesses) ||
            cand->scratch_size > limits.max_slm ||
            (scratch.frame &&
             limits.min_warps &&
             resident_warps(compiler->dev.max_warps_per_mp, scratch.frame, cand->info.shared_size) <
                 limits.min_warps)) {
            cand->options = orig_opts;
            return nullptr;
        }

        nvair_opt_canonicalize_disjoint_ior_addr(cand);
        nvair_opt_fuse_dp4a(cand);
        if (uses_matrix) {
            nvair_opt_fold_ldsm_movm(cand);
            nvair_opt_fuse_hmma_m16(cand);
            if (matrix_k >= 16u)
                nvair_opt_fuse_hmma_k16(cand);
            nvair_opt_fuse_ldsm(cand);
        }

        // Fold uniform tile addresses before subgroup ID becomes arithmetic on the local thread index.
        if (cand->info.stage == MESA_SHADER_COMPUTE &&
            cand->info.shared_size &&
            cand->info.uses_wide_subgroup_intrinsics &&
            BITSET_TEST(cand->info.system_values_read, SYSTEM_VALUE_SUBGROUP_ID)) {
            nir_lower_subgroups_options sg {};
            sg.subgroup_size = 32;
            sg.ballot_bit_size = 32;
            sg.ballot_components = 1;
            if (nir_opt_uniform_subgroup(cand, &sg))
                nir_opt_dce(cand);
        }

        // Four loop-carried values can push a 64-warp target past its 32-register occupancy limit.
        [[maybe_unused]] const bool pipelined = cand->info.stage == MESA_SHADER_COMPUTE &&
                                                compiler->dev.max_warps_per_mp <= 48u &&
                                                nvair_opt_pipeline_tiles(cand);
#ifdef DEBUG
        if (pipelined && out_nir_dump)
            *out_nir_dump += "pipelined_tiles=1\n";
#endif

        // Split 64-bit phis into 32-bit halves so late peephole_select inside NAK postprocess
        // cannot synthesize 64-bit bcsel after nir_lower_int64 has already run.
        split_64bit_phis_to_u32(cand);

        nir_lower_compute_system_values_options csv_options {};
        csv_options.lower_local_invocation_index = mesa_shader_stage_is_compute(cand->info.stage);
        csv_options.lower_workgroup_id_to_index = mesa_shader_stage_is_mesh(cand->info.stage);
        csv_options.lower_cs_local_id_to_index = mesa_shader_stage_is_mesh(cand->info.stage);
        nir_lower_compute_system_values(cand, &csv_options);

        bool has_task = opts->has_object_shader;
        if (nir_shader_intrinsics_pass(cand, lower_nvair_sysval_intrin, nir_metadata_control_flow, &has_task)) {
            nir_opt_constant_folding(cand);
            nir_opt_algebraic(cand);
            nir_opt_dce(cand);
        }

        const auto &wg = cand->info.workgroup_size;
        if (cand->info.stage == MESA_SHADER_MESH && nvair_workgroup_threads(wg[0], wg[1], wg[2]) > NVAIR_WARP_SIZE)
            nir_shader_intrinsics_pass(cand, localize_mesh_offset, nir_metadata_control_flow, nullptr);
        nak_lower_nir_before_linking(cand, compiler->nak);
        cand->info.io_lowered = true;
        lower_nvair_mesh_task_payload(cand, has_task);
        if (cand->info.stage == MESA_SHADER_FRAGMENT) {
            // Expose private stores to helper analysis before vectorization can merge unrelated loads.
            if (!exec_list_is_empty(&cimpl->locals)) {
                nir_lower_vars_to_explicit_types(cand, nir_var_function_temp, glsl_get_natural_size_align_bytes);
                nir_lower_explicit_io(cand, nir_var_function_temp, nir_address_format_32bit_offset);
                nir_remove_dead_variables(cand, nir_var_function_temp, nullptr);
            }
            nir_convert_to_lcssa(cand, true, true);
            nir_divergence_analysis(cand);
            nir_opt_load_skip_helpers_options helpers {};
            helpers.no_add_divergence = true;
            helpers.intrinsic_cb = [](nir_intrinsic_instr *op, void *) {
                return op->intrinsic == nir_intrinsic_load_global ||
                       op->intrinsic == nir_intrinsic_load_global_constant;
            };
            nir_opt_load_skip_helpers(cand, &helpers);
        }
        if (!lower_ordered_reads(cand, nv_max_slm_per_lane(compiler->dev.cls_compute))) {
            preflight_err_st = NVAIR_ERR_UNSUPPORTED_IR;
            preflight_err_msg = "Ordered read exceeds the per-lane scratch limit";
            cand->options = orig_opts;
            return nullptr;
        }
        [[maybe_unused]] const unsigned triples = nvair_opt_global_chunks(cand);
        if (cand->info.stage == MESA_SHADER_FRAGMENT) {
            FragmentLoadState state {};
            nir_shader_intrinsics_pass(cand, guard_fragment_load, nir_metadata_control_flow, &state);
            if (state.mutable_load) {
                // The late NAK vectorizer cannot see an aliasing bounded read between two stores.
                nir_foreach_block(block, nir_shader_get_entrypoint(cand)) {
                    nir_foreach_instr(ins, block) {
                        if (ins->type != nir_instr_type_intrinsic)
                            continue;
                        auto *op = nir_instr_as_intrinsic(ins);
                        if (op->intrinsic == nir_intrinsic_store_global)
                            nir_intrinsic_set_access(
                                op, static_cast<gl_access_qualifier>(nir_intrinsic_access(op) | ACCESS_KEEP_SCALAR));
                    }
                }
            }
        }
        if (cand->info.stage == MESA_SHADER_FRAGMENT && cand->info.fs.pixel_interlock_ordered) {
            cand->info.fs.sample_interlock_ordered = cand->info.fs.uses_sample_shading;
            cand->info.fs.pixel_interlock_ordered = !cand->info.fs.sample_interlock_ordered;
            if (!lower_fragment_interlock(cand)) {
                preflight_err_st = NVAIR_ERR_UNSUPPORTED_IR;
                preflight_err_msg = "Fragment exit skips raster order ticket retirement";
                cand->options = orig_opts;
                return nullptr;
            }
        }
#ifdef DEBUG
        if (out_nir_dump)
            *out_nir_dump += "split_triples=" + std::to_string(triples) + "\n";
#endif

        struct nak_shader_bin *out_bin = nullptr;
        std::string verr;
        const NVAirStatus status = compile_checked(compiler, cand, opts, out_bin, verr, &requires_matrix);
        if (status != NVAIR_OK) {
            preflight_err_st = status;
            preflight_err_msg = std::move(verr);
        }
        cand->options = orig_opts;
        return out_bin;
    };

    std::string nir_dump;
    Scratch scratch;
    nvair::FixedCbufReads reads {};
    const CompilePolicy primary_pol {true, 8u, 0u, false};
    CompilePolicy policy = primary_pol;
    auto spill_traffic = [](const nak_shader_info &info) {
        return uint64_t {info.num_spills_to_mem} + info.num_fills_from_mem;
    };
    auto spill_free = [&](const nak_shader_info &info) {
        return !spill_traffic(info) && !info.num_spills_to_reg && !info.num_fills_from_reg;
    };
    struct nak_shader_bin *bin = nullptr;
    for (;;) {
        bin = compile_candidate(nir, primary_pol, reads, opts->dump_nir ? &nir_dump : nullptr, scratch, {});
        ralloc_free(nir);
        try_specialization = false;
        // Byte splitting and register allocation can exceed the IR estimate. Retry the original primary first.
        if (!specialized || (bin &&
                             bin->code_size <= kRetryCodeBytes &&
                             !scratch.frame &&
                             !bin->info.slm_size &&
                             !spill_traffic(bin->info)))
            break;
        if (bin)
            nak_shader_bin_destroy(bin);
        nir = nir_shader_clone(nullptr, backup_nir);
        if (!nir) {
            ralloc_free(backup_nir);
            *out_result = &alloc_error_result(NVAIR_ERR_OUT_OF_MEMORY, compiler->dev.sm, "Could not clone shader")->pub;
            return NVAIR_ERR_OUT_OF_MEMORY;
        }
        reads = nvair::FixedCbufReads {};
        specialized = false;
    }

    if (bin && backup_nir && !specialized) {
        const CompilePolicy tiers[] {
            {true, 4u, has_loops ? 4u : 0u, true},
            {false, 4u, has_loops ? 2u : 0u, true},
            {false, 0u, has_loops ? 1u : 0u, true},
        };
        for (unsigned ti = 0; ti < std::size(tiers); ++ti) {
            if (!has_loops && ((ti == 1 && !has_scratch) || (ti == 2 && !has_locals)))
                continue;
            // Oversized shaders can trade residency for a loop that fits in L1I.
            const bool oversized = bin->code_size > kRetryCodeBytes;
            const bool retry_spills = !oversized &&
                                      has_retry_work &&
                                      backup_nir->info.stage == MESA_SHADER_COMPUTE &&
                                      spill_traffic(bin->info) != 0;
            if (!retry_spills && !oversized && bin->info.num_gprs <= kRetryRegisterThreshold)
                break;
            RetryLimits limits;
            limits.max_slm = bin->info.slm_size + 32u;
            // Unknown launch shapes retain the register ranking and separate shared-memory floor.
            const uint32_t old_resident = occupancy(bin->info, scratch.frame);
            const uint64_t old_warps = has_fixed_group ? old_resident : bin->info.max_warps_per_sm;
            if (retry_spills || (!oversized && scratch.frame))
                limits.min_warps = old_resident;
            nir_shader *cand = nir_shader_clone(nullptr, backup_nir);
            if (!cand) {
                break;
            }
            Scratch alt_scratch;
            nvair::FixedCbufReads alt_reads {};
            struct nak_shader_bin *alt_bin =
                compile_candidate(cand, tiers[ti], alt_reads, nullptr, alt_scratch, limits);
            ralloc_free(cand);
            if (!alt_bin) {
                continue;
            }

            const uint32_t alt_resident = occupancy(alt_bin->info, alt_scratch.frame);
            const uint64_t alt_warps = has_fixed_group ? alt_resident : alt_bin->info.max_warps_per_sm;
            const uint64_t old_cycles = std::max<uint64_t>(1u, bin->info.num_static_cycles);
            const uint64_t alt_cycles = std::max<uint64_t>(1u, alt_bin->info.num_static_cycles);

            const bool better_occ = (alt_warps > old_warps) &&
                                    (alt_bin->info.slm_size <= limits.max_slm) &&
                                    (alt_cycles * old_warps <= old_cycles * alt_warps * 110ULL / 100ULL ||
                                     alt_bin->info.num_instrs <= bin->info.num_instrs * 115u / 100u);
            const bool fits_l1i = (alt_warps == old_warps) &&
                                  oversized &&
                                  alt_bin->code_size <= kRetryCodeBytes &&
                                  (alt_bin->info.slm_size <= bin->info.slm_size);
            const bool tighter = alt_bin->info.num_gprs < bin->info.num_gprs &&
                                 alt_bin->info.slm_size <= bin->info.slm_size &&
                                 alt_bin->info.num_instrs <= bin->info.num_instrs;
            const bool same_occ_tighter = alt_warps == old_warps && tighter;
            // A compact shared loop may lose blocks only if code shrinks proportionally more and cycles fall.
            const bool compact_shared = has_fixed_group &&
                                        tighter &&
                                        !scratch.frame &&
                                        alt_scratch.frame &&
                                        !alt_scratch.dynamic &&
                                        !alt_scratch.stack_accesses &&
                                        !alt_bin->info.slm_size &&
                                        spill_free(alt_bin->info) &&
                                        alt_warps < old_warps &&
                                        alt_cycles < old_cycles &&
                                        alt_bin->code_size * old_warps < bin->code_size * alt_warps;
            // Require at least 25% fewer memory operations within the occupancy retry's 10% cycle margin.
            const bool fewer_spills = retry_spills &&
                                      alt_warps >= old_warps &&
                                      alt_resident >= limits.min_warps &&
                                      alt_bin->info.slm_size <= limits.max_slm &&
                                      alt_bin->code_size <= bin->code_size &&
                                      spill_traffic(alt_bin->info) * 4u <= spill_traffic(bin->info) * 3u &&
                                      alt_cycles <= old_cycles + old_cycles / 10u;
            if (fewer_spills || (!retry_spills && (better_occ || fits_l1i || same_occ_tighter || compact_shared))) {
                // Within the cycle margin, a shared frame can pay for itself by reaching full residency.
                const bool full_occupancy = better_occ && alt_resident == compiler->dev.max_warps_per_mp;
                const bool slower_loop = has_loops &&
                                         backup_nir->info.stage == MESA_SHADER_COMPUTE &&
                                         alt_cycles > old_cycles + old_cycles / 10u;
                if (!scratch.frame &&
                    !bin->info.slm_size &&
                    !oversized &&
                    (slower_loop ||
                     (alt_scratch.frame && alt_cycles > old_cycles && !full_occupancy) ||
                     (alt_cycles == old_cycles &&
                      (old_warps + 1u) * NVAIR_WARP_SIZE * alt_scratch.frame > shared_bytes))) {
                    nak_shader_bin_destroy(alt_bin);
                    if (alt_scratch.frame)
                        break;
                    continue;
                }
                nak_shader_bin_destroy(bin);
                bin = alt_bin;
                reads = alt_reads;
                scratch = alt_scratch;
                policy = tiers[ti];
            } else {
                nak_shader_bin_destroy(alt_bin);
            }
        }
    }
    if (bin && backup_nir && scratch.frame && !bin->info.slm_size && (scratch.dynamic || scratch.stack_accesses)) {
        const uint32_t original_warps = occupancy(bin->info, scratch.frame);
        const uint32_t ceiling = resident_warps(bin->info.max_warps_per_sm, 0u, 0u);
        const bool block_limited = !has_fixed_group && original_warps >= compiler->dev.max_blocks_per_mp;
        const bool single_warp =
            opts->max_total_threads_per_threadgroup && opts->max_total_threads_per_threadgroup <= NVAIR_WARP_SIZE;
        const auto &base = bin->info;
        const bool try_local = scratch.dynamic && original_warps * 3u <= ceiling * 2u && spill_free(base);
        if (original_warps < ceiling && !(block_limited && single_warp)) {
            for (auto placement : {Placement::Local, Placement::Split}) {
                const bool local = placement == Placement::Local;
                if (local ? !try_local : !scratch.stack_accesses)
                    continue;
                auto *cand = local && scratch.stack_accesses ? nir_shader_clone(nullptr, backup_nir) : backup_nir;
                if (!cand)
                    continue;
                Scratch alt_scratch;
                nvair::FixedCbufReads alt_reads {};
                auto *alt = compile_candidate(cand,
                                              policy,
                                              alt_reads,
                                              nullptr,
                                              alt_scratch,
                                              {original_warps + 1u, local ? kMaxLocalStack : 0u},
                                              placement);
                if (cand != backup_nir)
                    ralloc_free(cand);
                if (!alt)
                    continue;
                const auto &info = alt->info;
                const auto warps = occupancy(info, alt_scratch.frame);
                const bool profitable =
                    local ? info.slm_size &&
                                info.slm_size <= kMaxLocalStack &&
                                info.num_gprs <= base.num_gprs &&
                                warps * 2u >= original_warps * 3u
                          : alt_scratch.frame &&
                                !info.slm_size &&
                                uint64_t {info.num_instrs} * 100u <= uint64_t {base.num_instrs} * 115u;
                if (profitable &&
                    warps > original_warps &&
                    alt->code_size <= kRetryCodeBytes &&
                    info.num_static_cycles <= base.num_static_cycles + base.num_static_cycles / 10u &&
                    info.crs_size <= base.crs_size &&
                    info.num_spills_to_mem <= base.num_spills_to_mem &&
                    info.num_fills_from_mem <= base.num_fills_from_mem &&
                    info.num_spills_to_reg <= base.num_spills_to_reg &&
                    info.num_fills_from_reg <= base.num_fills_from_reg) {
                    nak_shader_bin_destroy(bin);
                    bin = alt;
                    reads = alt_reads;
                    scratch = alt_scratch;
                    prefer_unsplit_single_warp = !local && block_limited;
#ifdef DEBUG
                    if (!local && opts->dump_nir)
                        nir_dump += "\nprivate_stack_split_accesses=" + std::to_string(scratch.stack_accesses) + "\n";
#endif
                    break;
                }
                nak_shader_bin_destroy(alt);
            }
        }
    }
    if (backup_nir) {
        ralloc_free(backup_nir);
    }

    if (!bin) {
        const NVAirStatus fail_st = (preflight_err_st != NVAIR_OK) ? preflight_err_st : NVAIR_ERR_NAK_COMPILE;
        err = !preflight_err_msg.empty() ? preflight_err_msg : "NAK backend failed to compile NIR shader";
        *out_result = &alloc_error_result(fail_st, compiler->dev.sm, err)->pub;
        return fail_st;
    }

    h->pub.status = NVAIR_OK;
    h->pub.sm = bin->info.sm;
    h->pub.stage = chosen.stage;
    h->pub.prefer_unsplit_single_warp = prefer_unsplit_single_warp;
    h->pub.num_gprs = bin->info.num_gprs;
    h->pub.num_control_barriers = bin->info.num_control_barriers;
    h->pub.max_warps_per_sm = bin->info.max_warps_per_sm;
    h->pub.num_instrs = bin->info.num_instrs;
    h->pub.num_static_cycles = bin->info.num_static_cycles;
    h->pub.slm_size = bin->info.slm_size;
    h->pub.crs_size = bin->info.crs_size;

    if (chosen.stage == NVAIR_STAGE_COMPUTE) {
        h->pub.smem_size = bin->info.cs.smem_size;
        h->pub.smem_scratch_per_thread = scratch.frame;
        h->pub.local_size[0] = bin->info.cs.local_size[0];
        h->pub.local_size[1] = bin->info.cs.local_size[1];
        h->pub.local_size[2] = bin->info.cs.local_size[2];
    } else if (chosen.stage == NVAIR_STAGE_FRAGMENT) {
        h->pub.writes_depth = bin->info.fs.writes_depth;
        h->pub.z_min_bounded = bin->info.fs.z_min_bounded;
        h->pub.z_max_bounded = bin->info.fs.z_max_bounded;
        h->pub.early_fragment_tests = bin->info.fs.early_fragment_tests;
        h->pub.uses_sample_shading = bin->info.fs.uses_sample_shading;
    } else if (chosen.stage == NVAIR_STAGE_MESH) {
        h->pub.smem_size = bin->info.mesh.smem_size;
        h->pub.local_size[0] = bin->info.mesh.local_size;
        h->pub.local_size[1] = 1;
        h->pub.local_size[2] = 1;
        h->pub.has_gs_sph = bin->info.mesh.has_gs_sph;
        if (bin->info.mesh.has_gs_sph) {
            std::memcpy(h->pub.gs_sph, bin->info.mesh.gs_hdr, sizeof(h->pub.gs_sph));
        }
        h->pub.mesh_topology = static_cast<uint8_t>(bin->info.mesh.topology);
        h->pub.mesh_max_vertices = bin->info.mesh.max_vertices;
        h->pub.mesh_max_primitives = bin->info.mesh.max_primitives;
    } else if (chosen.stage == NVAIR_STAGE_OBJECT) {
        h->pub.smem_size = bin->info.task.smem_size;
        h->pub.task_payload_smem_size = bin->info.task.payload_smem_size;
        h->pub.local_size[0] = bin->info.task.local_size;
        h->pub.local_size[1] = 1;
        h->pub.local_size[2] = 1;
    }

    h->pub.writes_layer = bin->info.vtg.writes_layer;
    h->pub.writes_point_size = bin->info.vtg.writes_point_size;
    h->pub.clip_enable = bin->info.vtg.clip_enable;
    h->pub.cull_enable = bin->info.vtg.cull_enable;
    std::memcpy(h->pub.sph, bin->info.hdr, sizeof(h->pub.sph));
    if (chosen.stage == NVAIR_STAGE_FRAGMENT) {
        // Preserve packed per-primitive slots even when the fragment shader ignores an earlier component.
        constexpr uint32_t kGenericInputBaseBit = 192;
        constexpr uint32_t kBitsPerComponent = 2;
        for (uint32_t attr = 0u; attr < std::size(opts->prev_stage_prim_omap) * 32u; ++attr) {
            if ((opts->prev_stage_prim_omap[attr >> 5] & (1u << (attr & 31u))) == 0u) {
                continue;
            }
            const uint32_t bit = kGenericInputBaseBit + attr * kBitsPerComponent;
            const uint32_t word = bit >> 5;
            const uint32_t shift = bit & 31u;
            if (((h->pub.sph[word] >> shift) & BITFIELD_MASK(kBitsPerComponent)) == 0u) {
                h->pub.sph[word] |= (1u << shift);
            }
        }
    }

    if (bin->code && bin->code_size > 0) {
        h->code.resize(bin->code_size);
        std::memcpy(h->code.data(), bin->code, bin->code_size);
    }
    if (bin->asm_str) {
        h->asm_str = bin->asm_str;
    }
    h->rodata = std::move(rodata);
    h->nir_str = std::move(nir_dump);

    nak_shader_bin_destroy(bin);

    h->pub.code = h->code.empty() ? nullptr : h->code.data();
    h->pub.code_size = static_cast<uint32_t>(h->code.size());
    h->pub.rodata = h->rodata.empty() ? nullptr : h->rodata.data();
    h->pub.rodata_size = static_cast<uint32_t>(h->rodata.size());
    h->pub.asm_str = h->asm_str.empty() ? nullptr : h->asm_str.c_str();
    h->pub.nir_str = h->nir_str.empty() ? nullptr : h->nir_str.c_str();
    std::memcpy(h->pub.cache_key, cache_key, 32);
    h->pub.cache_hit = false;
    h->pub.matrix_usage = requires_matrix ? NVAIR_MATRIX_REQUIRED : NVAIR_MATRIX_NONE;
    reads.apply(refl);
    if (chosen.stage == NVAIR_STAGE_OBJECT &&
        !nvair_object_storage_matches(&chosen.object_storage, &refl, h->pub.task_payload_smem_size, h->pub.smem_size)) {
        *out_result =
            &alloc_error_result(NVAIR_ERR_UNSUPPORTED_IR, compiler->dev.sm, "Inconsistent object storage")->pub;
        return NVAIR_ERR_UNSUPPORTED_IR;
    }

    if (rec && (!opts->dump_asm || h->pub.asm_str)) {
        nvair::populate_cache_record(h->pub, *rec);
        nvair::cache_store_record_async(opts->cache_dir, cache_key, *rec);
        compiler->cache.store(cache_key, std::move(*rec));
    }

    *out_result = &h.release()->pub;
    return NVAIR_OK;
}

}

extern "C" {

const struct nak_constant_offset_info nak_const_offsets_base {
    NV_ROOT_CBUF_INDEX,
    NV_ROOT_CBUF_SAMPLE_LOCS_OFFSET,
    NV_ROOT_CBUF_SAMPLE_MASKS_OFFSET,
    NV_ROOT_CBUF_INDEX,
    NV_ROOT_CBUF_PRINTF_BUF_OFFSET,
};

const struct nak_constant_offset_info nak_const_offsets_turing_graphics {
    NV_ROOT_CBUF_INDEX,
    NV_ROOT_CBUF_SAMPLE_LOCS_OFFSET,
    NV_ROOT_CBUF_SAMPLE_MASKS_OFFSET,
    NV_ROOT_CBUF_INDEX,
    NV_ROOT_CBUF_PRINTF_BUF_OFFSET,
};

NVAirCompiler *nvair_compiler_create_for_device(const NVAirDeviceDesc *desc) {
    if (!desc) {
        return nullptr;
    }
    struct nv_device_info dev;
    uint8_t matrix_k = 0;
    if (!nv_build_device_info(desc, &dev, &matrix_k) || dev.cls_compute < TURING_COMPUTE_A || !dev.sm_smem_size_count) {
        return nullptr;
    }
    // NAK encodes the shared-memory configurations in units of 4 KiB.
    for (uint8_t i = 0; i < dev.sm_smem_size_count; ++i) {
        if (dev.sm_smem_sizes_kB[i] % 4u)
            return nullptr;
    }
    glsl_type_singleton_init_or_ref();
    struct nak_compiler *nak = nak_compiler_create(&dev);
    if (!nak) {
        glsl_type_singleton_decref();
        return nullptr;
    }
    return new NVAirCompiler {dev, nak, matrix_k, nak_qmd_size_B(&dev), {}};
}

NVAirCompiler *nvair_compiler_create(uint8_t sm) {
    NVAirDeviceDesc desc {};
    desc.sm = sm;
    return nvair_compiler_create_for_device(&desc);
}

void nvair_compiler_destroy(NVAirCompiler *compiler) {
    if (!compiler) {
        return;
    }
    if (compiler->nak) {
        nak_compiler_destroy(compiler->nak);
    }
    delete compiler;
    glsl_type_singleton_decref();
}

uint64_t nvair_linked_function_key(const char *name,
                                   const void *bitcode,
                                   size_t bitcode_size,
                                   const NVAirFunctionConstant *fconsts,
                                   uint32_t num_fconsts) {
    const auto *bc = static_cast<const uint8_t *>(bitcode);
    NVAirStage stage = NVAIR_STAGE_UNKNOWN;
    std::string err;
    if (!nvair::valid_function_constants(fconsts, num_fconsts) ||
        nvair::select_library_function(bc, bitcode_size, name, stage, err) != NVAIR_OK)
        return 0;
    return nvair::hash_visible_function(name, bc, bitcode_size, fconsts, num_fconsts);
}

uint64_t nvair_visible_function_id(const char *name,
                                   const void *bitcode,
                                   size_t bitcode_size,
                                   const NVAirFunctionConstant *fconsts,
                                   uint32_t num_fconsts) {
    if (!bitcode_size)
        return nvair::valid_function_constants(fconsts, num_fconsts)
                   ? nvair::hash_visible_function(name, nullptr, 0, fconsts, num_fconsts)
                   : 0;
    NVAirLinkedFunction link {name, bitcode, bitcode_size, fconsts, num_fconsts, 0};
    nvair::LinkedAirUnit unit;
    std::string err;
    return nvair::prepare_link(link, unit, err) == NVAIR_OK ? unit.function_id : 0;
}

NVAirStatus nvair_metallib_list(
    const void *data, size_t size, NVAirMetallibEntry *out_entries, uint32_t max_entries, uint32_t *out_total_count) {
    if (!data || size == 0 || !out_total_count) {
        return NVAIR_ERR_INVALID_ARG;
    }
    std::vector<nvair::MetallibSlice> slices;
    std::string err;
    const NVAirStatus st = nvair::parse_metallib_container(static_cast<const uint8_t *>(data), size, slices, err);
    if (st != NVAIR_OK) {
        *out_total_count = 0;
        return st;
    }
    *out_total_count = static_cast<uint32_t>(slices.size());
    if (out_entries && max_entries > 0) {
        const uint32_t count = (slices.size() < max_entries) ? static_cast<uint32_t>(slices.size()) : max_entries;
        for (uint32_t i = 0; i < count; ++i) {
            out_entries[i] = slices[i].entry;
        }
    }
    return NVAIR_OK;
}

NVAirStatus nvair_resolve_constant_indices(
    const void *data, size_t size, const char *entry_name, const char *const *names, size_t count, uint64_t *indices) {
    if (!entry_name || !*entry_name || (count && (!names || !indices)))
        return NVAIR_ERR_INVALID_ARG;
    const auto *bc = static_cast<const uint8_t *>(data);
    NVAirStage stage = NVAIR_STAGE_UNKNOWN;
    std::string err;
    auto status = nvair::select_library_function(bc, size, entry_name, stage, err);
    if (status != NVAIR_OK)
        return status;
    nvair::AirModule mod;
    std::vector<nvair::AirEntryPoint> entries;
    status = nvair::decode_module(bc, size, mod, entries, err);
    if (status != NVAIR_OK)
        return status;
    if (std::none_of(entries.begin(), entries.end(), [&](const auto &ep) { return ep.name == entry_name; }))
        return NVAIR_ERR_ENTRY_NOT_FOUND;
    for (size_t i = 0; i < count; ++i) {
        if (!names[i])
            return NVAIR_ERR_INVALID_ARG;
        indices[i] = UINT64_MAX;
        for (const auto &[gid, name] : mod.func_const_names) {
            if (name != names[i])
                continue;
            auto it = mod.func_const_globals.find(gid);
            if (it == mod.func_const_globals.end() || (indices[i] != UINT64_MAX && indices[i] != it->second))
                return NVAIR_ERR_UNSUPPORTED_IR;
            indices[i] = it->second;
        }
    }
    return NVAIR_OK;
}

NVAirStatus nvair_compile_metallib(NVAirCompiler *compiler,
                                   const void *data,
                                   size_t size,
                                   const NVAirCompileOptions *options,
                                   NVAirShaderResult **out_result) {
    if (!compiler || !data || size < 4 || !out_result) {
        return NVAIR_ERR_INVALID_ARG;
    }
    const auto *bytes = static_cast<const uint8_t *>(data);
    NVAirStage stage = NVAIR_STAGE_UNKNOWN;
    std::string err;
    auto status = nvair::select_library_function(bytes, size, options ? options->entry_name : nullptr, stage, err);
    if (status != NVAIR_OK) {
        *out_result = &nvair::alloc_error_result(status, compiler->dev.sm, err)->pub;
        return status;
    }
    return nvair::compile_bitcode_impl(compiler, bytes, size, options, out_result, stage);
}

NVAirStatus nvair_compile_bitcode(NVAirCompiler *compiler,
                                  const void *bitcode,
                                  size_t bitcode_size,
                                  const NVAirCompileOptions *options,
                                  NVAirShaderResult **out_result) {
    return nvair::compile_bitcode_impl(
        compiler, static_cast<const uint8_t *>(bitcode), bitcode_size, options, out_result);
}

NVAirStatus nvair_compute_cache_key(NVAirCompiler *compiler,
                                    const void *payload,
                                    size_t payload_size,
                                    bool is_metallib,
                                    const NVAirCompileOptions *options,
                                    uint8_t out_key[32]) {
    return nvair_compute_cache_key_and_stage(compiler, payload, payload_size, is_metallib, options, out_key, nullptr);
}

NVAirStatus nvair_compute_cache_key_and_stage(NVAirCompiler *compiler,
                                              const void *payload,
                                              size_t payload_size,
                                              bool is_metallib,
                                              const NVAirCompileOptions *options,
                                              uint8_t out_key[32],
                                              NVAirStage *out_stage) {
    return nvair_compute_cache_key_and_constraints(
        compiler, payload, payload_size, is_metallib, options, out_key, out_stage, nullptr);
}

static NVAirStatus raw_key(NVAirCompiler *compiler,
                           const uint8_t *&bc,
                           size_t &size,
                           const NVAirCompileOptions *opts,
                           NVAirCompileOptions &effective,
                           uint8_t *key,
                           NVAirStage &declared) {
    if (!compiler || !key)
        return NVAIR_ERR_INVALID_ARG;
    std::string err;
    declared = NVAIR_STAGE_UNKNOWN;
    auto status = nvair::select_library_function(bc, size, opts ? opts->entry_name : nullptr, declared, err);
    if (status != NVAIR_OK)
        return status;
    status = nvair::effective_options(compiler, opts, effective);
    if (status == NVAIR_OK)
        nvair::compute_compile_cache_key(compiler->dev.sm, compiler->dev.chipset, bc, size, &effective, key);
    return status;
}

NVAirStatus nvair_archive_key(NVAirCompiler *compiler,
                              const void *payload,
                              size_t size,
                              const NVAirCompileOptions *options,
                              uint8_t out_key[32],
                              NVAirStage *declared) {
    if (!declared)
        return NVAIR_ERR_INVALID_ARG;
    const auto *bc = static_cast<const uint8_t *>(payload);
    NVAirCompileOptions effective {};
    return raw_key(compiler, bc, size, options, effective, out_key, *declared);
}

static NVAirStatus selected_cache_key(NVAirCompiler *compiler,
                                      const void *payload,
                                      size_t payload_size,
                                      const NVAirCompileOptions *options,
                                      uint8_t out_key[32],
                                      NVAirStage *out_stage,
                                      NVAirMeshWorkgroup *out_group,
                                      NVAirMeshEntry *mesh,
                                      NVAirObjectStorage *storage) {
    const auto *bc = static_cast<const uint8_t *>(payload);
    NVAirStage declared;
    NVAirCompileOptions effective {};
    auto status = raw_key(compiler, bc, payload_size, options, effective, out_key, declared);
    if (status != NVAIR_OK)
        return status;
    NVAirMeshEntry entry {};
    nvair::CacheRecord rec;
    if (nvair::lookup_shader(compiler, out_key, effective, declared, rec)) {
        entry = rec.reflection.entry;
        if (storage)
            *storage = rec.reflection.object_storage;
    } else {
        std::string err;
        std::vector<NVAirLinkedFunction> links;
        std::vector<nvair::LinkedAirUnit> units;
        nvair::AirModule mod;
        nvair::AirEntryPoint chosen;
        status = nvair::decode_program(
            compiler, bc, payload_size, declared, effective, mod, chosen, entry, links, units, err);
        if (status != NVAIR_OK)
            return status;
        if (storage)
            *storage = chosen.object_storage;
    }
    if (mesh) {
        if (!nvair::mesh_stage(entry.stage))
            return NVAIR_ERR_UNSUPPORTED_IR;
        *mesh = entry;
    }
    if (out_group)
        *out_group = entry.group;
    if (out_stage)
        *out_stage = entry.stage;
    return NVAIR_OK;
}

NVAirStatus nvair_compute_cache_key_and_constraints(NVAirCompiler *compiler,
                                                    const void *payload,
                                                    size_t payload_size,
                                                    bool,
                                                    const NVAirCompileOptions *options,
                                                    uint8_t out_key[32],
                                                    NVAirStage *out_stage,
                                                    NVAirMeshWorkgroup *out_group) {
    return selected_cache_key(
        compiler, payload, payload_size, options, out_key, out_stage, out_group, nullptr, nullptr);
}

NVAirStatus nvair_mesh_entry_cache_key(NVAirCompiler *compiler,
                                       const void *payload,
                                       size_t payload_size,
                                       bool,
                                       const NVAirCompileOptions *options,
                                       uint8_t out_key[32],
                                       NVAirMeshEntry *out_entry) {
    if (!out_entry)
        return NVAIR_ERR_INVALID_ARG;
    return selected_cache_key(compiler, payload, payload_size, options, out_key, nullptr, nullptr, out_entry, nullptr);
}

NVAirStatus nvair_mesh_entry_cache_key_and_storage(NVAirCompiler *compiler,
                                                   const void *payload,
                                                   size_t payload_size,
                                                   bool,
                                                   const NVAirCompileOptions *options,
                                                   uint8_t out_key[32],
                                                   NVAirMeshEntry *out_entry,
                                                   NVAirObjectStorage *out_storage) {
    if (!out_entry || !out_storage)
        return NVAIR_ERR_INVALID_ARG;
    return selected_cache_key(
        compiler, payload, payload_size, options, out_key, nullptr, nullptr, out_entry, out_storage);
}

NVAirStatus nvair_result_serialize(const NVAirShaderResult *result,
                                   const uint8_t key[32],
                                   uint8_t **out_data,
                                   size_t *out_size) {
    if (!result || !result->code || result->code_size == 0 || !key || !out_data || !out_size) {
        return NVAIR_ERR_INVALID_ARG;
    }
    *out_data = nullptr;
    *out_size = 0;

    nvair::CacheRecord rec;
    nvair::populate_cache_record(*result, rec);

    std::vector<uint8_t> blob;
    if (!nvair::cache_serialize_record(key, rec, blob) || blob.empty()) {
        return NVAIR_ERR_INVALID_ARG;
    }
    auto *buf = static_cast<uint8_t *>(std::malloc(blob.size()));
    if (!buf) {
        return NVAIR_ERR_OUT_OF_MEMORY;
    }
    std::memcpy(buf, blob.data(), blob.size());
    *out_data = buf;
    *out_size = blob.size();
    return NVAIR_OK;
}

NVAirStatus nvair_result_deserialize(
    const void *data, size_t size, const uint8_t *expected_key, uint8_t expected_sm, NVAirShaderResult **out_result) {
    if (!data || size == 0 || !out_result) {
        return NVAIR_ERR_INVALID_ARG;
    }
    *out_result = nullptr;
    nvair::CacheRecord rec;
    uint8_t key[32] {};
    if (!nvair::cache_deserialize_record(data, size, expected_key, rec, key)) {
        return NVAIR_ERR_INVALID_ARG;
    }
    if (expected_sm != 0 && rec.sm != expected_sm) {
        return NVAIR_ERR_UNSUPPORTED_SM;
    }
    auto *h = new nvair::ResultHolder();
    nvair::fill_pub_from_cache(h, rec, key);
    *out_result = &h->pub;
    return NVAIR_OK;
}

void nvair_free_blob(void *blob) { std::free(blob); }

void nvair_result_destroy(NVAirShaderResult *result) {
    if (!result) {
        return;
    }
    auto *h = reinterpret_cast<nvair::ResultHolder *>(result);
    delete h;
}

uint32_t nvair_qmd_size(const NVAirCompiler *compiler) { return compiler ? compiler->qmd_size : 0; }

bool nvair_qmd_dispatch_size_layout(const NVAirCompiler *compiler,
                                    uint32_t out_byte_offset[3],
                                    uint32_t out_byte_size[3]) {
    if (!compiler || !out_byte_offset || !out_byte_size) {
        return false;
    }
    struct nak_qmd_dispatch_size_layout layout = nak_get_qmd_dispatch_size_layout(&compiler->dev);
    if ((layout.x_start % 8) != 0 ||
        (layout.x_end % 8) != 0 ||
        (layout.y_start % 8) != 0 ||
        (layout.y_end % 8) != 0 ||
        (layout.z_start % 8) != 0 ||
        (layout.z_end % 8) != 0) {
        return false;
    }
    out_byte_offset[0] = layout.x_start / 8u;
    out_byte_offset[1] = layout.y_start / 8u;
    out_byte_offset[2] = layout.z_start / 8u;
    out_byte_size[0] = (layout.x_end - layout.x_start) / 8u;
    out_byte_size[1] = (layout.y_end - layout.y_start) / 8u;
    out_byte_size[2] = (layout.z_end - layout.z_start) / 8u;
    return true;
}

NVAirStatus nvair_fill_qmd(const NVAirCompiler *compiler,
                           const NVAirShaderResult *result,
                           const NVAirQmdDesc *desc,
                           void *qmd_out,
                           size_t qmd_size) {
    if (!compiler || !result || !desc || !qmd_out || reinterpret_cast<uintptr_t>(qmd_out) % alignof(uint32_t)) {
        return NVAIR_ERR_INVALID_ARG;
    }
    if (result->stage != NVAIR_STAGE_COMPUTE) {
        return NVAIR_ERR_INVALID_ARG;
    }
    if (result->sm != compiler->dev.sm || (result->matrix_usage == NVAIR_MATRIX_REQUIRED && !compiler->matrix_k)) {
        return NVAIR_ERR_UNSUPPORTED_SM;
    }
    if (qmd_size != compiler->qmd_size) {
        return NVAIR_ERR_INVALID_ARG;
    }

    struct nak_shader_info info {};
    info.stage = MESA_SHADER_COMPUTE;
    info.num_gprs = result->num_gprs;
    info.num_control_barriers = result->num_control_barriers;
    info.max_warps_per_sm = result->max_warps_per_sm;
    info.slm_size = result->slm_size;
    info.crs_size = result->crs_size;
    info.cs.local_size[0] = desc->local_size[0] ? desc->local_size[0] : result->local_size[0];
    info.cs.local_size[1] = desc->local_size[1] ? desc->local_size[1] : result->local_size[1];
    info.cs.local_size[2] = desc->local_size[2] ? desc->local_size[2] : result->local_size[2];
    const auto &local = info.cs.local_size;
    if (!nvair_workgroup_fits(&result->reflection, local[0], local[1], local[2]))
        return NVAIR_ERR_UNSUPPORTED_IR;
    const uint32_t threads = static_cast<uint32_t>(local[0]) * local[1] * local[2];
    const uint32_t minimum = nvair_workgroup_smem_size(result, threads);
    if (desc->smem_size && desc->smem_size < minimum)
        return NVAIR_ERR_UNSUPPORTED_IR;

    struct nak_qmd_info qi {};
    qi.addr = desc->program_addr;
    qi.smem_size = desc->smem_size ? desc->smem_size : minimum;
    qi.global_size[0] = desc->grid_size[0] ? desc->grid_size[0] : 1;
    qi.global_size[1] = desc->grid_size[1] ? desc->grid_size[1] : 1;
    qi.global_size[2] = desc->grid_size[2] ? desc->grid_size[2] : 1;
    qi.num_cbufs = desc->num_cbufs;
    const uint32_t copy_cbufs = desc->num_cbufs > 8 ? 8 : desc->num_cbufs;
    for (uint32_t i = 0; i < copy_cbufs; ++i) {
        qi.cbufs[i].index = desc->cbufs[i].index;
        qi.cbufs[i].size = desc->cbufs[i].size;
        qi.cbufs[i].addr = desc->cbufs[i].addr;
    }

    const NVAirStatus qst = nvair::nvair_validate_qmd_for_nak(compiler->dev, info, qi);
    if (qst != NVAIR_OK) {
        return qst;
    }

    nak_fill_qmd(&compiler->dev, &info, &qi, qmd_out, qmd_size);
    return NVAIR_OK;
}

NVAirStatus nvair_reflect_arg_buffer(const void *data,
                                     size_t size,
                                     bool is_metallib,
                                     const char *entry_name,
                                     uint32_t buffer_index,
                                     NVAirArgBufferReflection **out_reflection) {
    if (!data || size == 0 || !out_reflection) {
        return NVAIR_ERR_INVALID_ARG;
    }
    *out_reflection = nullptr;

    const uint8_t *bytes = static_cast<const uint8_t *>(data);
    const uint8_t *bc_ptr = bytes;
    size_t bc_size = size;
    std::string err;

    if (is_metallib || (size >= 4 && std::memcmp(bytes, "MTLB", 4) == 0)) {
        std::vector<nvair::MetallibSlice> slices;
        NVAirStatus st = nvair::parse_metallib_container(bytes, size, slices, err);
        if (st != NVAIR_OK) {
            return st;
        }
        const nvair::MetallibSlice *chosen = nullptr;
        for (const auto &s : slices) {
            if (!entry_name || entry_name[0] == '\0' || std::strcmp(s.entry.name, entry_name) == 0) {
                chosen = &s;
                break;
            }
        }
        if (!chosen) {
            return NVAIR_ERR_ENTRY_NOT_FOUND;
        }
        bc_ptr = chosen->bitcode_ptr;
        bc_size = chosen->bitcode_size;
    }

    nvair::AirModule mod;
    NVAirStatus st = nvair::parse_llvm_bitcode(bc_ptr, bc_size, mod, err);
    if (st != NVAIR_OK) {
        return st;
    }

    std::vector<NVAirArgBufferLayout> layouts;
    std::vector<NVAirArgBufferSlot> slots;
    st = nvair::reflect_air_arg_buffer(mod, entry_name, buffer_index, layouts, slots);
    if (st != NVAIR_OK) {
        return st;
    }

    NVAirArgBufferReflection *refl = new (std::nothrow) NVAirArgBufferReflection {};
    if (!refl) {
        return NVAIR_ERR_OUT_OF_MEMORY;
    }
    if (!layouts.empty()) {
        refl->layouts = new (std::nothrow) NVAirArgBufferLayout[layouts.size()];
        if (!refl->layouts) {
            delete refl;
            return NVAIR_ERR_OUT_OF_MEMORY;
        }
        std::memcpy(refl->layouts, layouts.data(), layouts.size() * sizeof(NVAirArgBufferLayout));
        refl->num_layouts = static_cast<uint32_t>(layouts.size());
    }
    if (!slots.empty()) {
        refl->slots = new (std::nothrow) NVAirArgBufferSlot[slots.size()];
        if (!refl->slots) {
            delete[] refl->layouts;
            delete refl;
            return NVAIR_ERR_OUT_OF_MEMORY;
        }
        std::memcpy(refl->slots, slots.data(), slots.size() * sizeof(NVAirArgBufferSlot));
        refl->num_slots = static_cast<uint32_t>(slots.size());
    }
    *out_reflection = refl;
    return NVAIR_OK;
}

void nvair_arg_buffer_reflection_destroy(NVAirArgBufferReflection *refl) {
    if (!refl) {
        return;
    }
    delete[] refl->layouts;
    delete[] refl->slots;
    delete refl;
}
}
