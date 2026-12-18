//
// nvair_nak_pipeline.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_nir_bridge.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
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
#include "util/ralloc.h"

namespace nvair {

static bool nvair_mem_vectorize_cb(unsigned align_mul,
                                   unsigned align_offset,
                                   unsigned bit_size,
                                   unsigned num_components,
                                   int64_t hole_size,
                                   nir_intrinsic_instr *low,
                                   nir_intrinsic_instr *high,
                                   void *cb_data) {
    (void)high;
    if (hole_size > 0 || align_mul == 0u || (align_mul & (align_mul - 1u)) != 0u) {
        return false;
    }
    if (bit_size > 64u || (num_components > 4u && (num_components & (num_components - 1u)) != 0u)) {
        return false;
    }
    if (nir_intrinsic_has_access(low) &&
        (nir_intrinsic_access(low) & (ACCESS_VOLATILE | ACCESS_COHERENT)) != 0u) {
        return false;
    }
    unsigned max_bytes = 16u;
    if (low->intrinsic == nir_intrinsic_ldc_nv || low->intrinsic == nir_intrinsic_ldcx_nv) {
        max_bytes = 8u;
    }
    unsigned combined_align = nir_combined_align(align_mul, align_offset);
    const uint32_t max_buf_align = cb_data ? *static_cast<const uint32_t *>(cb_data) : 0u;
    if (max_buf_align != 0u &&
        (low->intrinsic == nir_intrinsic_load_global || low->intrinsic == nir_intrinsic_load_global_constant ||
         low->intrinsic == nir_intrinsic_store_global || low->intrinsic == nir_intrinsic_load_ssbo ||
         low->intrinsic == nir_intrinsic_store_ssbo)) {
        combined_align = std::min<unsigned>(combined_align, max_buf_align);
    }
    const unsigned byte_load = num_components * (bit_size / 8u);
    return byte_load > 0u && byte_load <= combined_align && byte_load <= max_bytes;
}

static void preprocess_air_nir(nir_shader *nir, const nak_compiler *nak) {
    if (!nir->info.uses_memory_barrier) {
        nak_preprocess_nir(nir, nak);
        return;
    }

    // AIR already addresses memory explicitly. NAK's two deref-based barrier passes must precede explicit I/O.
    nir_function_impl *entry = nir_shader_get_entrypoint(nir);
#ifndef NDEBUG
    nir_validate_ssa_dominance(nir, "before AIR preprocessing");
#endif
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
    nak_nir_lower_cmat(nir, nak);
    nir_split_struct_vars(nir, nir_var_function_temp);
    nak_optimize_nir(nir, nak);
    nir_lower_var_copies(nir);
    nir_lower_system_values(nir);
    nir_lower_compute_system_values(nir, nullptr);
    if (nir->info.stage == MESA_SHADER_FRAGMENT) {
        nir_shader_gather_info(nir, entry);
        nir_opt_move_discards_to_top(nir);
        nir_lower_terminate_to_demote(nir);
    }
}

std::mutex g_glsl_types_mutex;
uint32_t g_glsl_types_refs = 0;

void acquire_glsl_types() {
    std::lock_guard<std::mutex> lock(g_glsl_types_mutex);
    if (g_glsl_types_refs == 0) {
        glsl_type_singleton_init_or_ref();
    }
    ++g_glsl_types_refs;
}

void release_glsl_types() {
    std::lock_guard<std::mutex> lock(g_glsl_types_mutex);
    if (g_glsl_types_refs > 0) {
        --g_glsl_types_refs;
        if (g_glsl_types_refs == 0) {
            glsl_type_singleton_decref();
        }
    }
}

// A per-pipeline option may restrict the device, never enable an absent unit.
// Apply the same effective option before both compilation and archive key generation.
static const NVAirCompileOptions *effective_options(const NVAirCompiler *compiler,
                                                    const NVAirCompileOptions *opts,
                                                    NVAirCompileOptions &storage) {
    if (compiler->matrix_k || (opts && opts->disable_tensor_cores))
        return opts;
    if (opts)
        storage = *opts;
    storage.disable_tensor_cores = true;
    return &storage;
}

ResultHolder *alloc_error_result(NVAirStatus status, uint8_t sm, const std::string &msg) {
    auto *h = new ResultHolder();
    std::memset(&h->pub, 0, sizeof(h->pub));
    h->pub.status = status;
    h->pub.sm = sm;
    h->pub.stage = NVAIR_STAGE_UNKNOWN;
    if (!msg.empty()) {
        std::snprintf(h->pub.error_msg, sizeof(h->pub.error_msg), "%s", msg.c_str());
    }
    return h;
}

void fill_pub_from_cache(ResultHolder *h, const std::shared_ptr<const nvair::CacheRecord> &rec, const uint8_t key[32]) {
    nvair::apply_cache_record(*rec, h->pub);
    std::memcpy(h->pub.cache_key, key, 32);
    h->pub.cache_hit = true;
    h->cached_rec = rec;
    h->pub.code = rec->code.empty() ? nullptr : rec->code.data();
    h->pub.code_size = static_cast<uint32_t>(rec->code.size());
    h->pub.rodata = rec->rodata.empty() ? nullptr : rec->rodata.data();
    h->pub.rodata_size = static_cast<uint32_t>(rec->rodata.size());
    h->pub.asm_str = rec->asm_str.empty() ? nullptr : rec->asm_str.c_str();
}

void fill_pub_from_cache(ResultHolder *h, nvair::CacheRecord &&rec, const uint8_t key[32]) {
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

static bool has_sub4_unaligned_global_access(nir_shader *nir) {
    bool found = false;
    nir_foreach_function_impl(impl, nir) {
        nir_foreach_block(blk, impl) {
            nir_foreach_instr(instr, blk) {
                if (instr->type != nir_instr_type_intrinsic) {
                    continue;
                }
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                unsigned bytes = 0u;
                switch (intr->intrinsic) {
                case nir_intrinsic_load_global:
                case nir_intrinsic_load_global_constant:
                case nir_intrinsic_load_ssbo:
                    bytes = (intr->def.num_components * intr->def.bit_size) / 8u;
                    break;
                case nir_intrinsic_store_global:
                case nir_intrinsic_store_ssbo:
                    bytes = (intr->src[0].ssa->num_components * intr->src[0].ssa->bit_size) / 8u;
                    break;
                default:
                    continue;
                }
                const uint32_t align = nir_combined_align(nir_intrinsic_align_mul(intr),
                                                          nir_intrinsic_align_offset(intr));
                if (align < 4u && bytes > align) {
                    found = true;
                    return true;
                }
            }
        }
    }
    return found;
}

static nir_mem_access_size_align sub4_global_access_size_align_cb(nir_intrinsic_op intrin,
                                                                  uint8_t bytes,
                                                                  uint8_t bit_size,
                                                                  uint32_t align_mul,
                                                                  uint32_t align_offset,
                                                                  bool offset_is_const,
                                                                  enum gl_access_qualifier access,
                                                                  const void *cb_data) {
    (void)offset_is_const;
    (void)access;
    (void)cb_data;
    const uint32_t align = nir_combined_align(align_mul, align_offset);
    nir_mem_access_size_align r {};
    r.shift = nir_mem_access_shift_method_scalar;
    if (align < 4u && bytes > align) {
        const uint32_t bytes_pow2 = nir_intrinsic_infos[intrin].has_dest
                                        ? util_next_power_of_two(bytes)
                                        : (1u << (util_last_bit(bytes) - 1u));
        const uint32_t chunk_bytes = std::min<uint32_t>(std::min<uint32_t>(bytes_pow2, align), 4u);
        r.num_components = 1u;
        r.bit_size = static_cast<uint8_t>(chunk_bytes * 8u);
        r.align = static_cast<uint16_t>(chunk_bytes);
        return r;
    }
    const uint8_t comps = (bit_size >= 8u && (bytes % (bit_size / 8u)) == 0u)
                              ? static_cast<uint8_t>(bytes / (bit_size / 8u))
                              : 1u;
    r.num_components = comps;
    r.bit_size = bit_size;
    r.align = static_cast<uint16_t>(std::min<uint32_t>(align ? align : 1u, 32768u));
    return r;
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
    case nir_intrinsic_load_base_workgroup_id:
    case nir_intrinsic_load_base_global_invocation_id:
        val = nir_imm_zero(b, intrin->def.num_components, intrin->def.bit_size);
        break;
    case nir_intrinsic_load_num_workgroups:
        if (b->shader->info.stage == MESA_SHADER_MESH && has_task) {
            return false;
        }
        val = ldc_root(intrin->def.num_components, 32, NV_ROOT_CBUF_GRID_GROUPS_OFFSET);
        break;
    case nir_intrinsic_load_workgroup_size:
        if (mesa_shader_stage_is_mesh(b->shader->info.stage) ||
            (b->shader->info.stage == MESA_SHADER_COMPUTE && !b->shader->info.workgroup_size_variable)) {
            nir_def *wg = nir_imm_ivec3(b,
                                        b->shader->info.workgroup_size[0],
                                        b->shader->info.workgroup_size[1],
                                        b->shader->info.workgroup_size[2]);
            val = (intrin->def.num_components < 3) ? nir_trim_vector(b, wg, intrin->def.num_components) : wg;
            break;
        }
        val = ldc_root(intrin->def.num_components, 32, NV_ROOT_CBUF_TG_THREADS_OFFSET);
        break;
    case nir_intrinsic_load_num_subgroups:
        if (b->shader->info.stage != MESA_SHADER_COMPUTE) {
            return false;
        }
        if (!b->shader->info.workgroup_size_variable) {
            const uint32_t wg_threads = static_cast<uint32_t>(b->shader->info.workgroup_size[0]) *
                                        static_cast<uint32_t>(b->shader->info.workgroup_size[1]) *
                                        static_cast<uint32_t>(b->shader->info.workgroup_size[2]);
            val = nir_imm_int(b, static_cast<int32_t>((wg_threads + 31u) / 32u));
        } else {
            nir_def *wg = ldc_root(3, 32, NV_ROOT_CBUF_TG_THREADS_OFFSET);
            nir_def *total =
                nir_imul(b, nir_imul(b, nir_channel(b, wg, 0), nir_channel(b, wg, 1)), nir_channel(b, wg, 2));
            val = nir_ushr_imm(b, nir_iadd_imm(b, total, 31), 5);
        }
        break;
    case nir_intrinsic_load_subgroup_id:
        if (b->shader->info.stage != MESA_SHADER_COMPUTE) {
            return false;
        }
        if (!b->shader->info.workgroup_size_variable) {
            const uint32_t wg_threads = static_cast<uint32_t>(b->shader->info.workgroup_size[0]) *
                                        static_cast<uint32_t>(b->shader->info.workgroup_size[1]) *
                                        static_cast<uint32_t>(b->shader->info.workgroup_size[2]);
            if (wg_threads <= 32u) {
                val = nir_imm_int(b, 0);
                break;
            }
            return false;
        } else {
            nir_def *wg = ldc_root(3, 32, NV_ROOT_CBUF_TG_THREADS_OFFSET);
            nir_def *lid = nir_load_local_invocation_id(b);
            nir_def *wx = nir_channel(b, wg, 0);
            nir_def *wy = nir_channel(b, wg, 1);
            nir_def *lin =
                nir_iadd(b,
                         nir_channel(b, lid, 0),
                         nir_imul(b, wx, nir_iadd(b, nir_channel(b, lid, 1), nir_imul(b, wy, nir_channel(b, lid, 2)))));
            val = nir_ushr_imm(b, lin, 5);
        }
        break;
    case nir_intrinsic_load_local_invocation_id:
        if (b->shader->info.stage == MESA_SHADER_COMPUTE &&
            !b->shader->info.workgroup_size_variable &&
            b->shader->info.workgroup_size[1] == 1u &&
            b->shader->info.workgroup_size[2] == 1u &&
            b->shader->info.workgroup_size[0] <= 32u) {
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

void lower_nvair_mesh_task_payload(nir_shader *nir, bool has_task) {
    // Reserve the first 0x20 bytes of ISBE payload space for launch_mesh_workgroups grid dimensions.
    constexpr uint32_t kReservedBytes = 0x20u;
    if (nir->info.stage == MESA_SHADER_TASK) {
        uint32_t off = kReservedBytes;
        nir->info.task_payload_size += kReservedBytes;
        nir_shader_intrinsics_pass(nir, shift_task_payload_base_intrin, nir_metadata_all, &off);
        nir->info.task_payload_size = (nir->info.task_payload_size + 127u) & ~127u;
        nir->info.shared_size += nir->info.task_payload_size;
        uint32_t payload_base = nir->info.task_payload_size;
        nir_shader_intrinsics_pass(nir, shift_shared_base_intrin, nir_metadata_all, &payload_base);
        nir_shader_intrinsics_pass(nir, lower_task_payload_to_shared_intrin, nir_metadata_all, nullptr);
    } else if (nir->info.stage == MESA_SHADER_MESH && has_task) {
        uint32_t off = kReservedBytes;
        nir->info.task_payload_size += kReservedBytes;
        nir_shader_intrinsics_pass(nir, shift_task_payload_base_intrin, nir_metadata_all, &off);
    }
}

mesa_shader_stage to_mesa_stage(NVAirStage st) {
    switch (st) {
    case NVAIR_STAGE_VERTEX:
        return MESA_SHADER_VERTEX;
    case NVAIR_STAGE_FRAGMENT:
        return MESA_SHADER_FRAGMENT;
    case NVAIR_STAGE_COMPUTE:
        return MESA_SHADER_COMPUTE;
    case NVAIR_STAGE_MESH:
        return MESA_SHADER_MESH;
    case NVAIR_STAGE_OBJECT:
        return MESA_SHADER_TASK;
    default:
        return MESA_SHADER_COMPUTE;
    }
}

static uint8_t analyze_grid_only_threadgroups(nir_shader *nir) {
    if (nir->info.stage != MESA_SHADER_COMPUTE ||
        !nir->info.workgroup_size_variable ||
        nir->info.workgroup_size[0] < 64u ||
        nir->info.shared_size != 0u ||
        nir->info.uses_memory_barrier) {
        return 0u;
    }
    // Check before lowering global IDs into group and lane operations. Reject all other group observations.
    // Bit 0 (1): strict pair-up eligible (combineThreadgroups for <=32-thread CTAs).
    // Bit 1 (2): broad grid-only split eligible (splitLargeThreadgroups for oversized >128-thread CTAs).
    bool global_id = false;
    bool strict_pair_ok = true;
    nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
        nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex && nir_tex_instr_has_implicit_derivative(nir_instr_as_tex(instr))) {
                return 0u;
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
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_bindless_image_size:
            case nir_intrinsic_bindless_image_samples:
            case nir_intrinsic_load_scratch:
            case nir_intrinsic_store_scratch:
                strict_pair_ok = false;
                break;
            case nir_intrinsic_load_deref:
            case nir_intrinsic_store_deref: {
                const auto *deref = nir_src_as_deref(intrin->src[0]);
                if (!deref || deref->modes != nir_var_function_temp) {
                    return 0u;
                }
                [[fallthrough]];
            }
            case nir_intrinsic_bindless_image_load:
                strict_pair_ok = false;
                [[fallthrough]];
            case nir_intrinsic_bindless_image_store:
            case nir_intrinsic_load_global:
            case nir_intrinsic_load_global_constant:
            case nir_intrinsic_store_global:
                if (nir_intrinsic_access(intrin) & (ACCESS_COHERENT | ACCESS_VOLATILE)) {
                    return 0u;
                }
                break;
            default:
                return 0u;
            }
        }
    }
    if (!global_id) {
        return 0u;
    }
    return strict_pair_ok ? 3u : 2u;
}

static void group_shared_copies(nir_function_impl *impl) {
    bool progress = false;
    nir_foreach_block(block, impl) {
        nir_instr *stores[4];
        unsigned count = 0;
        auto flush_group = [&]() {
            if (count >= 2u) {
                nir_instr *anchor = stores[count - 1u];
                for (unsigned i = 0; i + 1u < count; ++i) {
                    progress |= nir_instr_move(nir_before_instr(anchor), stores[i]);
                }
            }
            count = 0u;
        };
        // Global and shared addresses are disjoint. Keep both memory orders and stop at any other effect.
        nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_alu || instr->type == nir_instr_type_load_const) {
                continue;
            }
            if (instr->type != nir_instr_type_intrinsic) {
                flush_group();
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
                flush_group();
                continue;
            }
            const auto *load = nir_def_as_intrinsic(intr->src[0].ssa);
            if ((load->intrinsic != nir_intrinsic_load_global &&
                 load->intrinsic != nir_intrinsic_load_global_constant) ||
                (nir_intrinsic_access(load) & (ACCESS_VOLATILE | ACCESS_COHERENT))) {
                flush_group();
                continue;
            }
            stores[count++] = instr;
            if (count == std::size(stores)) {
                flush_group();
            }
        }
        flush_group();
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

static bool resolve_compute_workgroup(AirEntryPoint &entry, const NVAirCompileOptions *opts) {
    if (opts) {
        const uint16_t limit = opts->max_total_threads_per_threadgroup;
        if (limit > 1024u) {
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

NVAirStatus compile_bitcode_impl(NVAirCompiler *compiler,
                                 const uint8_t *bc,
                                 size_t bc_size,
                                 const NVAirCompileOptions *opts,
                                 NVAirShaderResult **out_result) {
    if (!compiler || !bc || bc_size < 4 || !out_result) {
        return NVAIR_ERR_INVALID_ARG;
    }
    *out_result = nullptr;

    NVAirCompileOptions effective {};
    opts = effective_options(compiler, opts, effective);
    const uint8_t matrix_k = opts && opts->disable_tensor_cores ? 0u : compiler->matrix_k;
    uint8_t cache_key[32] {};
    nvair::compute_compile_cache_key(compiler->dev.sm, compiler->dev.chipset, bc, bc_size, opts, cache_key);

    const bool want_mem_cache = !opts || (!opts->skip_cache && !opts->dump_nir);
    const bool want_cache = want_mem_cache && opts && opts->cache_dir && opts->cache_dir[0];
    if (want_mem_cache) {
        if (auto mem_rec = nvair::cache_mem_lookup(cache_key)) {
            if (mem_rec->sm == compiler->dev.sm &&
                (mem_rec->matrix_usage == NVAIR_MATRIX_NONE || matrix_k)) {
                auto *h = new ResultHolder();
                fill_pub_from_cache(h, mem_rec, cache_key);
                *out_result = &h->pub;
                return NVAIR_OK;
            }
        }
    }
    if (want_cache) {
        auto rec = std::make_shared<nvair::CacheRecord>();
        if (nvair::cache_load_record(opts->cache_dir, cache_key, *rec) &&
            rec->sm == compiler->dev.sm &&
            (rec->matrix_usage == NVAIR_MATRIX_NONE || matrix_k)) {
            nvair::cache_mem_insert(cache_key, rec);
            auto *h = new ResultHolder();
            fill_pub_from_cache(h, rec, cache_key);
            *out_result = &h->pub;
            return NVAIR_OK;
        }
    }

    nvair::AirModule mod;
    std::string err;
    NVAirStatus st = nvair::parse_llvm_bitcode(bc, bc_size, mod, err);
    if (st != NVAIR_OK) {
        *out_result = &alloc_error_result(st, compiler->dev.sm, err)->pub;
        return st;
    }

    std::vector<nvair::AirEntryPoint> entries;
    st = nvair::decode_air_entry_points(mod, entries, err);
    if (st != NVAIR_OK) {
        *out_result = &alloc_error_result(st, compiler->dev.sm, err)->pub;
        return st;
    }

    nvair::AirEntryPoint *chosen = &entries[0];
    if (opts && opts->entry_name && opts->entry_name[0]) {
        chosen = nullptr;
        for (auto &ep : entries) {
            if (ep.name == opts->entry_name) {
                chosen = &ep;
                break;
            }
        }
        if (!chosen && entries.size() == 1) {
            chosen = &entries[0];
        }
        if (!chosen) {
            err = std::string("entry point not found: ") + opts->entry_name;
            *out_result = &alloc_error_result(NVAIR_ERR_ENTRY_NOT_FOUND, compiler->dev.sm, err)->pub;
            return NVAIR_ERR_ENTRY_NOT_FOUND;
        }
    }

    if (chosen->stage == NVAIR_STAGE_COMPUTE && !resolve_compute_workgroup(*chosen, opts)) {
        *out_result = &alloc_error_result(
                           NVAIR_ERR_UNSUPPORTED_IR, compiler->dev.sm, "Incompatible compute threadgroup constraints")
                           ->pub;
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    if (opts && opts->opencl_mode && !prepare_opencl_bindings(mod, *chosen)) {
        *out_result =
            &alloc_error_result(NVAIR_ERR_UNSUPPORTED_IR, compiler->dev.sm, "Invalid OpenCL kernel bindings")->pub;
        return NVAIR_ERR_UNSUPPORTED_IR;
    }

    std::vector<nvair::LinkedAirUnit> linked_units;
    if (opts && opts->linked_functions && opts->num_linked_functions > 0) {
        linked_units.reserve(opts->num_linked_functions);
        for (uint32_t i = 0; i < opts->num_linked_functions; ++i) {
            const NVAirLinkedFunction &lf = opts->linked_functions[i];
            if (!lf.bitcode || lf.bitcode_size < 4) {
                continue;
            }
            const auto *lbytes = static_cast<const uint8_t *>(lf.bitcode);
            const uint8_t *lbc = lbytes;
            size_t lbc_size = lf.bitcode_size;
            std::vector<nvair::MetallibSlice> lslices;
            if (lbc_size >= 4 && std::memcmp(lbytes, "MTLB", 4) == 0) {
                std::string lerr;
                if (nvair::parse_metallib_container(lbytes, lbc_size, lslices, lerr) != NVAIR_OK || lslices.empty()) {
                    continue;
                }
                const nvair::MetallibSlice *picked = &lslices[0];
                const char *slice_name = (lf.entry_name && lf.entry_name[0]) ? lf.entry_name : lf.name;
                if (slice_name && slice_name[0]) {
                    for (const auto &sl : lslices) {
                        if (std::strcmp(sl.entry.name, slice_name) == 0) {
                            picked = &sl;
                            break;
                        }
                    }
                }
                lbc = picked->bitcode_ptr;
                lbc_size = picked->bitcode_size;
            }
            nvair::LinkedAirUnit unit;
            if (lf.name && lf.name[0]) {
                unit.name = lf.name;
            }
            if (lf.entry_name && lf.entry_name[0]) {
                unit.entry_name = lf.entry_name;
            }
            unit.opts.function_constants = lf.function_constants;
            unit.opts.num_function_constants = lf.num_function_constants;
            std::string lerr;
            if (nvair::parse_llvm_bitcode(lbc, lbc_size, unit.mod, lerr) == NVAIR_OK) {
                if (unit.name.empty()) {
                    for (const auto &f : unit.mod.functions) {
                        if (!f.is_declaration && !f.blocks.empty()) {
                            unit.name = f.name;
                            break;
                        }
                    }
                }
                unit.function_id =
                    lf.function_id
                        ? lf.function_id
                        : nvair_visible_function_id(
                              unit.name.c_str(), lbc, lbc_size, lf.function_constants, lf.num_function_constants);
                linked_units.push_back(std::move(unit));
            }
        }
    }

    nir_shader *nir = nullptr;
    NVAirReflection refl {};
    std::vector<uint8_t> rodata;
    nvair::ScratchLayoutInfo scratch_layout;
    st = nvair::translate_air_to_nir(mod,
                                     *chosen,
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

    refl.max_threads_per_threadgroup = chosen->max_threads_per_threadgroup;
    if (opts && opts->opencl_mode) {
        nir_lower_convert_alu_types(nir, nullptr);
    }
    refl.can_pair_threadgroups = analyze_grid_only_threadgroups(nir);
    bool prefer_unsplit_single_warp = false;

    struct CompilePolicy {
        bool allow_partial_scratch_promote;
        uint32_t max_if_else_tree_size;
        bool allow_smem_scratch;
        uint32_t max_unroll_override;
        bool sink_loads_and_copies;
    };

    const bool has_loops = nir_has_loops(nir);
    nir_function_impl *init_impl = nir_shader_get_entrypoint(nir);
    const bool has_locals = (init_impl && !exec_list_is_empty(&init_impl->locals));
    const bool has_scratch = (nir->scratch_size > 0u);
    uint32_t init_instrs = 0u;
    if (init_impl && !has_loops && !has_scratch && !has_locals) {
        nir_foreach_block(blk, init_impl) {
            nir_foreach_instr(ins, blk) {
                (void)ins;
                if (++init_instrs >= 128u) {
                    break;
                }
            }
            if (init_instrs >= 128u) {
                break;
            }
        }
    }
    const bool can_retry_occupancy = (has_loops || has_scratch || has_locals || init_instrs >= 128u);
    const mesa_shader_stage initial_stage = nir->info.stage;
    const bool initial_wg_variable = nir->info.workgroup_size_variable;
    nir_shader *backup_nir = nullptr;
    auto ensure_backup_nir = [&]() -> nir_shader * {
        if (backup_nir || !can_retry_occupancy) {
            return backup_nir;
        }
        NVAirReflection tmp_refl {};
        std::vector<uint8_t> tmp_rodata;
        nvair::ScratchLayoutInfo tmp_scratch;
        std::string tmp_err;
        if (nvair::translate_air_to_nir(mod,
                                        *chosen,
                                        compiler->nak,
                                        opts,
                                        linked_units.empty() ? nullptr : &linked_units,
                                        &backup_nir,
                                        tmp_refl,
                                        &tmp_rodata,
                                        tmp_err,
                                        &tmp_scratch,
                                        compiler->dev.sm) != NVAIR_OK) {
            if (backup_nir) {
                ralloc_free(backup_nir);
                backup_nir = nullptr;
            }
            return nullptr;
        }
        if (opts && opts->opencl_mode) {
            nir_lower_convert_alu_types(backup_nir, nullptr);
        }
        return backup_nir;
    };

    NVAirStatus preflight_err_st = NVAIR_OK;
    std::string preflight_err_msg;

    auto scan_root_cbuf_used_bufs = [](nir_shader *s, bool *out_uses_base_draw = nullptr) -> uint32_t {
        uint32_t used = 0u;
        if (out_uses_base_draw) {
            *out_uses_base_draw = false;
        }
        nir_foreach_function_impl(impl, s) {
            nir_foreach_block(block, impl) {
                nir_foreach_instr(instr, block) {
                    if (instr->type != nir_instr_type_intrinsic) {
                        continue;
                    }
                    nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
                    if (intrin->intrinsic != nir_intrinsic_ldc_nv &&
                        intrin->intrinsic != nir_intrinsic_ldcx_nv &&
                        intrin->intrinsic != nir_intrinsic_load_ubo) {
                        continue;
                    }
                    if (!nir_src_is_const(intrin->src[0])) {
                        if (out_uses_base_draw) {
                            *out_uses_base_draw = true;
                        }
                        return 0xffffffffu;
                    }
                    if (nir_src_as_uint(intrin->src[0]) != NV_ROOT_CBUF_INDEX) {
                        continue;
                    }
                    if (!nir_src_is_const(intrin->src[1])) {
                        if (out_uses_base_draw) {
                            *out_uses_base_draw = true;
                        }
                        return 0xffffffffu;
                    }
                    const uint64_t off64 = nir_src_as_uint(intrin->src[1]) +
                                           static_cast<uint64_t>(
                                               nir_intrinsic_has_base(intrin) ? nir_intrinsic_base(intrin) : 0);
                    const uint32_t raw_bytes = (intrin->num_components * intrin->def.bit_size + 7u) / 8u;
                    const uint64_t end64 = off64 + (raw_bytes ? raw_bytes : 4u);
                    if (out_uses_base_draw && off64 < NV_ROOT_CBUF_BASE_DRAW_OFFSET + 8u &&
                        end64 > NV_ROOT_CBUF_BASE_DRAW_OFFSET) {
                        *out_uses_base_draw = true;
                    }
                    if (off64 >= NV_ROOT_CBUF_TEXTURES_OFFSET) {
                        continue;
                    }
                    const uint32_t off = static_cast<uint32_t>(off64);
                    const uint32_t bytes = (intrin->num_components * intrin->def.bit_size + 7u) / 8u;
                    const uint32_t end = std::min<uint32_t>(off + (bytes ? bytes : 4u), NV_ROOT_CBUF_TEXTURES_OFFSET);
                    for (uint32_t b = off; b < end; ++b) {
                        if (b < NV_ROOT_CBUF_BUFFER_SIZES_OFFSET) {
                            const uint32_t slot = b / 8u;
                            if (slot < NV_ROOT_CBUF_MAX_BUFFERS) {
                                used |= (1u << slot);
                            }
                        } else {
                            const uint32_t slot = (b - NV_ROOT_CBUF_BUFFER_SIZES_OFFSET) / 4u;
                            if (slot < NV_ROOT_CBUF_MAX_BUFFERS) {
                                used |= (1u << slot);
                            }
                        }
                    }
                }
            }
        }
        return used;
    };

    auto scan_root_cbuf_same_pixel_tex_mask = [](nir_shader *s, uint64_t out_mask[2]) {
        out_mask[0] = 0ull;
        out_mask[1] = 0ull;
        if (!s || s->info.stage != MESA_SHADER_FRAGMENT) {
            return;
        }
        auto trace_root_tex_slot = [](auto &&self, nir_def *def, uint32_t *out_slot, unsigned depth) -> bool {
            if (!def || depth > 8u) {
                return false;
            }
            if (nir_def_instr(def)->type == nir_instr_type_alu) {
                nir_alu_instr *alu = nir_def_as_alu(def);
                switch (alu->op) {
                case nir_op_mov:
                case nir_op_u2u32:
                case nir_op_u2u64:
                    return alu->src[0].swizzle[0] == 0u && self(self, alu->src[0].src.ssa, out_slot, depth + 1u);
                case nir_op_iand:
                    for (unsigned i = 0u; i < 2u; ++i) {
                        if (nir_src_is_const(alu->src[i].src)) {
                            const uint64_t mask = nir_src_as_uint(alu->src[i].src);
                            if ((mask & NV_TEXTURE_HANDLE_TIC_MASK) == NV_TEXTURE_HANDLE_TIC_MASK) {
                                const unsigned other = 1u - i;
                                return alu->src[other].swizzle[0] == 0u &&
                                       self(self, alu->src[other].src.ssa, out_slot, depth + 1u);
                            }
                        }
                    }
                    return false;
                default:
                    return false;
                }
            }
            if (nir_def_instr(def)->type != nir_instr_type_intrinsic) {
                return false;
            }
            nir_intrinsic_instr *intrin = nir_def_as_intrinsic(def);
            if (intrin->intrinsic != nir_intrinsic_ldc_nv &&
                intrin->intrinsic != nir_intrinsic_ldcx_nv &&
                intrin->intrinsic != nir_intrinsic_load_ubo) {
                return false;
            }
            if (!nir_src_is_const(intrin->src[0]) || nir_src_as_uint(intrin->src[0]) != NV_ROOT_CBUF_INDEX ||
                !nir_src_is_const(intrin->src[1])) {
                return false;
            }
            const uint64_t off64 = nir_src_as_uint(intrin->src[1]) +
                                   static_cast<uint64_t>(nir_intrinsic_has_base(intrin) ? nir_intrinsic_base(intrin) : 0);
            if (off64 < NV_ROOT_CBUF_TEXTURES_OFFSET || ((off64 - NV_ROOT_CBUF_TEXTURES_OFFSET) & 3ull) != 0ull) {
                return false;
            }
            const uint64_t slot = (off64 - NV_ROOT_CBUF_TEXTURES_OFFSET) >> 2;
            if (slot >= NV_ROOT_CBUF_MAX_TEXTURES) {
                return false;
            }
            *out_slot = static_cast<uint32_t>(slot);
            return true;
        };
        auto is_frag_coord_float_comp = [](auto &&self, nir_def *def, unsigned comp, unsigned want_comp, unsigned depth) -> bool {
            if (!def || depth > 8u) {
                return false;
            }
            const nir_scalar sc = nir_scalar_resolved(def, comp);
            if (nir_scalar_is_alu(sc)) {
                nir_alu_instr *alu = nir_def_as_alu(sc.def);
                switch (alu->op) {
                case nir_op_mov:
                case nir_op_ftrunc:
                case nir_op_ffloor:
                case nir_op_f2f32: {
                    const nir_scalar src = nir_scalar_chase_alu_src(sc, 0);
                    return self(self, src.def, src.comp, want_comp, depth + 1u);
                }
                default:
                    return false;
                }
            }
            if (nir_def_instr(sc.def)->type != nir_instr_type_intrinsic) {
                return false;
            }
            nir_intrinsic_instr *intrin = nir_def_as_intrinsic(sc.def);
            if (intrin->intrinsic == nir_intrinsic_load_frag_coord) {
                return sc.comp == want_comp;
            }
            if (intrin->intrinsic == nir_intrinsic_load_deref) {
                nir_deref_instr *d = nir_src_as_deref(intrin->src[0]);
                return d && d->deref_type == nir_deref_type_var && d->var &&
                       d->var->data.mode == nir_var_shader_in &&
                       d->var->data.location == VARYING_SLOT_POS &&
                       (sc.comp + d->var->data.location_frac) == want_comp;
            }
            if (intrin->intrinsic == nir_intrinsic_load_input ||
                intrin->intrinsic == nir_intrinsic_load_interpolated_input) {
                return nir_intrinsic_has_io_semantics(intrin) &&
                       nir_intrinsic_io_semantics(intrin).location == VARYING_SLOT_POS &&
                       (sc.comp + (nir_intrinsic_has_component(intrin) ? nir_intrinsic_component(intrin) : 0u)) == want_comp;
            }
            return false;
        };
        auto is_frag_coord_int_comp = [&](auto &&self, nir_def *def, unsigned comp, unsigned want_comp, unsigned depth) -> bool {
            if (!def || depth > 8u) {
                return false;
            }
            const nir_scalar sc = nir_scalar_resolved(def, comp);
            if (!nir_scalar_is_alu(sc)) {
                return false;
            }
            nir_alu_instr *alu = nir_def_as_alu(sc.def);
            switch (alu->op) {
            case nir_op_mov:
            case nir_op_u2u32:
            case nir_op_i2i32:
            case nir_op_u2u64:
            case nir_op_i2i64: {
                const nir_scalar src = nir_scalar_chase_alu_src(sc, 0);
                return self(self, src.def, src.comp, want_comp, depth + 1u);
            }
            case nir_op_f2u32:
            case nir_op_f2i32: {
                const nir_scalar src = nir_scalar_chase_alu_src(sc, 0);
                return is_frag_coord_float_comp(is_frag_coord_float_comp, src.def, src.comp, want_comp, depth + 1u);
            }
            default:
                return false;
            }
        };

        uint64_t seen_same[2] = {0ull, 0ull};
        uint64_t disq[2] = {0ull, 0ull};
        nir_foreach_function_impl(impl, s) {
            nir_foreach_block(block, impl) {
                nir_foreach_instr(instr, block) {
                    if (instr->type == nir_instr_type_call) {
                        return;
                    }
                    if (instr->type == nir_instr_type_tex) {
                        nir_tex_instr *tex = nir_instr_as_tex(instr);
                        if (tex->op == nir_texop_txs || tex->op == nir_texop_query_levels ||
                            tex->op == nir_texop_texture_samples || tex->op == nir_texop_samples_identical ||
                            tex->op == nir_texop_lod) {
                            continue;
                        }
                        const int h_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
                        uint32_t slot = 0u;
                        if (h_idx < 0 || !trace_root_tex_slot(trace_root_tex_slot, tex->src[h_idx].src.ssa, &slot, 0u)) {
                            return;
                        }
                        bool ok = (tex->op == nir_texop_txf &&
                                   tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
                                   !tex->is_array &&
                                   !tex->is_shadow);
                        bool has_coord = false;
                        for (unsigned si = 0u; si < tex->num_srcs && ok; ++si) {
                            const nir_tex_src &ts = tex->src[si];
                            if (ts.src_type == nir_tex_src_texture_handle) {
                                continue;
                            } else if (ts.src_type == nir_tex_src_coord) {
                                has_coord = true;
                                nir_def *cd = ts.src.ssa;
                                ok = (cd->num_components == 2u &&
                                      is_frag_coord_int_comp(is_frag_coord_int_comp, cd, 0u, 0u, 0u) &&
                                      is_frag_coord_int_comp(is_frag_coord_int_comp, cd, 1u, 1u, 0u));
                            } else if (ts.src_type == nir_tex_src_lod) {
                                ok = (nir_src_is_const(ts.src) && nir_src_as_uint(ts.src) == 0u);
                            } else {
                                ok = false;
                            }
                        }
                        if (ok && has_coord) {
                            seen_same[slot >> 6] |= (1ull << (slot & 63u));
                        } else {
                            disq[slot >> 6] |= (1ull << (slot & 63u));
                        }
                    } else if (instr->type == nir_instr_type_intrinsic) {
                        nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
                        const char *iname = nir_intrinsic_infos[intrin->intrinsic].name;
                        if (iname && std::strstr(iname, "image") &&
                            !std::strstr(iname, "size") &&
                            !std::strstr(iname, "samples") &&
                            !std::strstr(iname, "levels")) {
                            uint32_t slot = 0u;
                            if (std::strncmp(iname, "bindless_image_", 15) == 0 &&
                                nir_intrinsic_infos[intrin->intrinsic].num_srcs > 0 &&
                                trace_root_tex_slot(trace_root_tex_slot, intrin->src[0].ssa, &slot, 0u)) {
                                disq[slot >> 6] |= (1ull << (slot & 63u));
                            } else {
                                return;
                            }
                        }
                    }
                }
            }
        }
        out_mask[0] = seen_same[0] & ~disq[0];
        out_mask[1] = seen_same[1] & ~disq[1];
    };

    // Conservatively include every candidate that reaches NAK, including a register-pressure retry.
    bool requires_matrix = false;
    auto compile_candidate = [&](nir_shader *cand,
                                 const CompilePolicy &pol,
                                 nvair::FixedCbufReads &reads,
                                 bool capture_nir,
                                 std::string *out_nir_dump,
                                 uint16_t *out_smem_scratch,
                                 uint32_t *out_root_buf_used = nullptr,
                                 uint32_t *stack_accesses = nullptr,
                                 bool split_stack = false,
                                 uint64_t *out_same_pixel_tex_mask = nullptr,
                                 std::vector<uint8_t> *out_rodata = nullptr,
                                 bool *out_uses_base_draw = nullptr) -> struct nak_shader_bin * {
        if (out_root_buf_used) {
            *out_root_buf_used = 0xffffffffu;
        }
        if (out_uses_base_draw) {
            *out_uses_base_draw = true;
        }
        if (out_same_pixel_tex_mask) {
            out_same_pixel_tex_mask[0] = 0ull;
            out_same_pixel_tex_mask[1] = 0ull;
        }
        if (stack_accesses) {
            *stack_accesses = 0u;
        }
        if (out_smem_scratch) {
            *out_smem_scratch = 0u;
        }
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

        std::vector<uint8_t> cand_rodata = rodata;
        nvair::ScratchLayoutInfo cand_scratch_layout = scratch_layout;
        nvair_opt_promote_scratch(cand, &cand_scratch_layout, pol.allow_partial_scratch_promote);
        nvair_opt_promote_const_scratch_to_rodata(cand, &cand_scratch_layout, &cand_rodata);

        nir_function_impl *cimpl = nir_shader_get_entrypoint(cand);
        if (cimpl && !exec_list_is_empty(&cimpl->locals)) {
            nir_split_struct_vars(cand, nir_var_function_temp);
            nir_split_array_vars(cand, nir_var_function_temp);
            nir_shrink_vec_array_vars(cand, nir_var_function_temp);
            if (pol.max_if_else_tree_size > 0u) {
                nir_lower_indirect_derefs_to_if_else_trees(cand, nir_var_function_temp, pol.max_if_else_tree_size);
            }
        }

        if (cand->info.stage != MESA_SHADER_COMPUTE) {
            nvair_guard_zero_normalize(cand);
        }
        if (capture_nir && out_nir_dump) {
            char *s = nir_shader_as_str(cand, nullptr);
            if (s) {
                *out_nir_dump = s;
                ralloc_free(s);
            }
        }

        if (cand->info.stage == MESA_SHADER_FRAGMENT) {
            nir_lower_returns(cand);
            if (BITSET_TEST(cand->info.system_values_read, SYSTEM_VALUE_SAMPLE_ID) ||
                BITSET_TEST(cand->info.system_values_read, SYSTEM_VALUE_SAMPLE_POS) ||
                cand->info.fs.uses_sample_qualifier) {
                cand->info.fs.uses_sample_shading = true;
            }
        }

        nvair_mark_dont_unroll_barrier_loops(cand);
        if (cand->info.stage == MESA_SHADER_FRAGMENT || (opts && opts->opencl_mode)) {
            nvair_opt_safe_length_and_sfu_if(cand);
        }
        {
            std::string verr;
            NVAirStatus vst = nvair_validate_nir_for_nak(cand, &compiler->dev, false, verr, matrix_k);
            if (vst != NVAIR_OK) {
                preflight_err_st = vst;
                preflight_err_msg = verr;
                cand->options = orig_opts;
                return nullptr;
            }
        }
        preprocess_air_nir(cand, compiler->nak);

        // Lower fixed-offset constant reads after preprocess_air_nir so unrolled/folded offsets promote.
        if ((!opts || !opts->disable_hw_cbufs) && reads.lower(cand, refl)) {
            nir_opt_dce(cand);
        }

        if (cand->info.stage == MESA_SHADER_COMPUTE) {
            nvair_opt_conditional_accumulations(cand);
            nvair_opt_predicate_zero_loads(cand, refl, reads);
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
        if (cand->scratch_size > 0u &&
            nvair_opt_promote_const_scratch_to_rodata(cand, &cand_scratch_layout, &cand_rodata)) {
            post_promote = true;
        }
        if (cimpl && !exec_list_is_empty(&cimpl->locals)) {
            nir_split_struct_vars(cand, nir_var_function_temp);
            nir_split_array_vars(cand, nir_var_function_temp);
            nir_shrink_vec_array_vars(cand, nir_var_function_temp);
            static const bool sPostIfElse = []() {
                const char *e = std::getenv("NVMTL_POST_IF_ELSE");
                return !(e != nullptr && e[0] == '0');
            }();
            if (sPostIfElse && pol.max_if_else_tree_size > 0u) {
                nir_lower_indirect_derefs_to_if_else_trees(cand, nir_var_function_temp, pol.max_if_else_tree_size);
            }
            post_promote = true;
        }
        if (post_promote) {
            nir_lower_vars_to_ssa(cand);
            nir_opt_copy_prop(cand);
            nir_opt_constant_folding(cand);
            nir_opt_dce(cand);
            nir_remove_dead_variables(cand, nir_var_function_temp, nullptr);
        }

        // Vectorize adjacent global/shared/SSBO accesses exposed by loop unrolling and
        // strip-mining before sink moves address arithmetic apart.
        {
            uint32_t max_buf_align = (opts && opts->max_buffer_align) ? static_cast<uint32_t>(opts->max_buffer_align) : 0u;
            nir_load_store_vectorize_options vopts {};
            vopts.modes = static_cast<nir_variable_mode>(nir_var_mem_global | nir_var_mem_shared | nir_var_mem_ssbo);
            vopts.callback = nvair_mem_vectorize_cb;
            vopts.cb_data = &max_buf_align;
            if (nir_opt_load_store_vectorize(cand, &vopts)) {
                nir_opt_copy_prop(cand);
                nir_opt_dce(cand);
            }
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
        if (cimpl && !pol.sink_loads_and_copies && cand->info.stage == MESA_SHADER_COMPUTE) {
            group_shared_copies(cimpl);
        }

        if (pol.allow_smem_scratch &&
            cand->info.stage == MESA_SHADER_COMPUTE &&
            cand->info.shared_size == 0u &&
            !(opts && (opts->disable_smem_scratch || opts->disable_hw_cbufs))) {
            if (cimpl && !exec_list_is_empty(&cimpl->locals)) {
                nir_lower_vars_to_explicit_types(cand, nir_var_function_temp, glsl_get_natural_size_align_bytes);
                nir_lower_explicit_io(cand, nir_var_function_temp, nir_address_format_32bit_offset);
                nir_remove_dead_variables(cand, nir_var_function_temp, nullptr);
                nir_opt_copy_prop(cand);
                nir_opt_constant_folding(cand);
                nir_opt_dce(cand);
            }
            if (cand->scratch_size > 0u) {
                nvair_opt_lower_scratch_to_smem(
                    cand, compiler->dev, refl, opts, out_smem_scratch, split_stack, stack_accesses);
            }
        }

        if (split_stack && (!stack_accesses || *stack_accesses == 0u)) {
            cand->options = orig_opts;
            return nullptr;
        }

        nvair_opt_canonicalize_disjoint_ior_addr(cand);
        nvair_opt_fuse_dp4a(cand);
        nir_shader *pre_ldsm_nir = nullptr;
        uint32_t ldsm_eliminated = 0u;
        if (matrix_k) {
            nvair_opt_fold_ldsm_movm(cand);
            nvair_opt_fuse_hmma_m16(cand);
            if (matrix_k >= 16u)
                nvair_opt_fuse_hmma_k16(cand);
            bool has_mma = false;
            if (nir_function_impl *mimpl = nir_shader_get_entrypoint(cand)) {
                nir_foreach_block(mblk, mimpl) {
                    nir_foreach_instr(mi, mblk) {
                        if (mi->type == nir_instr_type_intrinsic &&
                            nir_instr_as_intrinsic(mi)->intrinsic == nir_intrinsic_cmat_muladd_nv) {
                            has_mma = true;
                            break;
                        }
                    }
                    if (has_mma)
                        break;
                }
            }
            if (has_mma) {
                pre_ldsm_nir = nir_shader_clone(nullptr, cand);
                ldsm_eliminated = nvair_opt_coalesce_ldsm(cand);
                if (ldsm_eliminated == 0u) {
                    ralloc_free(pre_ldsm_nir);
                    pre_ldsm_nir = nullptr;
                }
            }
        }

        auto finish_candidate = [&](nir_shader *cand,
                                    uint32_t *out_root_buf_used,
                                    uint64_t *out_same_pixel_tex_mask,
                                    bool *out_base_draw) -> struct nak_shader_bin * {

        // Fold uniform tile addresses before subgroup ID becomes arithmetic on the local thread index.
        if (cand->info.stage == MESA_SHADER_COMPUTE &&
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
        if (cand->info.stage == MESA_SHADER_COMPUTE && compiler->dev.max_warps_per_mp <= 48u)
            nvair_opt_pipeline_tiles(cand);

        // Split 64-bit phis into 32-bit halves so late peephole_select inside NAK postprocess
        // cannot synthesize 64-bit bcsel after nir_lower_int64 has already run.
        split_64bit_phis_to_u32(cand);

        nir_lower_compute_system_values_options csv_options {};
        csv_options.has_base_workgroup_id = false;
        csv_options.has_base_global_invocation_id = false;
        csv_options.lower_local_invocation_index = mesa_shader_stage_is_compute(cand->info.stage);
        csv_options.lower_workgroup_id_to_index = mesa_shader_stage_is_mesh(cand->info.stage);
        csv_options.lower_cs_local_id_to_index = mesa_shader_stage_is_mesh(cand->info.stage);
        nir_lower_compute_system_values(cand, &csv_options);

        const bool has_task = opts ? opts->has_object_shader : false;
        bool has_task_cb = has_task;
        if (nir_shader_intrinsics_pass(cand, lower_nvair_sysval_intrin, nir_metadata_control_flow, &has_task_cb)) {
            nir_opt_constant_folding(cand);
            nir_opt_algebraic(cand);
            nir_opt_dce(cand);
        }

        if (out_root_buf_used || out_base_draw) {
            const uint32_t rbu = scan_root_cbuf_used_bufs(cand, out_base_draw);
            if (out_root_buf_used) {
                *out_root_buf_used = rbu;
            }
        }
        if (out_same_pixel_tex_mask) {
            scan_root_cbuf_same_pixel_tex_mask(cand, out_same_pixel_tex_mask);
        }

        if (cand->info.stage == MESA_SHADER_FRAGMENT) {
            bool has_live_fb_fetch = false;
            nir_foreach_function_impl(fbimpl, cand) {
                nir_foreach_block(fbblk, fbimpl) {
                    nir_foreach_instr(fbinstr, fbblk) {
                        if (fbinstr->type == nir_instr_type_intrinsic &&
                            nir_instr_as_intrinsic(fbinstr)->intrinsic == nir_intrinsic_load_output) {
                            has_live_fb_fetch = true;
                            break;
                        }
                    }
                    if (has_live_fb_fetch) {
                        break;
                    }
                }
                if (has_live_fb_fetch) {
                    break;
                }
            }
            if (has_live_fb_fetch) {
                preflight_err_st = NVAIR_ERR_UNSUPPORTED_IR;
                preflight_err_msg = "fragment [[color(n)]] framebuffer-fetch input is not supported";
                cand->options = orig_opts;
                return nullptr;
            }
        }

        nak_lower_nir_before_linking(cand, compiler->nak);
        cand->info.io_lowered = true;
        lower_nvair_mesh_task_payload(cand, has_task);

        {
            std::string verr;
            NVAirStatus vst = nvair_validate_nir_for_nak(cand, &compiler->dev, true, verr, matrix_k, &requires_matrix);
            if (vst == NVAIR_OK && cand->info.stage != MESA_SHADER_COMPUTE) {
                vst = nvair_validate_sph_for_nak(&compiler->dev, cand, verr);
            }
            if (vst != NVAIR_OK) {
                preflight_err_st = vst;
                preflight_err_msg = verr;
                cand->options = orig_opts;
                return nullptr;
            }
        }

        struct nak_fs_key fs_key {};
        if (opts) {
            fs_key.force_sample_shading = opts->force_sample_shading;
        }
        const bool dump_asm = opts ? opts->dump_asm : false;

        // Preserve memory_scope on shared-memory workgroup barriers because nak_compile_shader()
        // runs nak_postprocess_nir() (including nir_opt_load_store_vectorize on nir_var_mem_shared),
        // which ignores barriers whose memory_scope is SCOPE_NONE.

        // Split sub-4-byte aligned wide global/SSBO accesses BEFORE nak_postprocess_nir runs
        // nir_lower_bit_size so any 16-bit/8-bit shifts emitted by nir_extract_bits are cleanly
        // widened to 32-bit instead of panicking in NAK from_nir.rs (late split runs after bit_size).
        if (has_sub4_unaligned_global_access(cand)) {
            nir_lower_mem_access_bit_sizes_options sub4_opts {};
            sub4_opts.modes = static_cast<nir_variable_mode>(nir_var_mem_global | nir_var_mem_ssbo);
            sub4_opts.callback = sub4_global_access_size_align_cb;
            nir_lower_mem_access_bit_sizes(cand, &sub4_opts);
        }

        if (cand->info.stage == MESA_SHADER_FRAGMENT && compiler->dev.sm >= 73u) {
            // Vectorize naturally-aligned 32/64-bit fragment global loads before converting them to
            // predicated load_global_nv (which blocks nak_postprocess_nir's late vectorization pass).
            uint32_t frag_max_buf_align =
                (opts && opts->max_buffer_align) ? static_cast<uint32_t>(opts->max_buffer_align) : 0u;
            nir_load_store_vectorize_options vec_opts {};
            vec_opts.modes = static_cast<nir_variable_mode>(nir_var_mem_global | nir_var_mem_ssbo);
            vec_opts.cb_data = &frag_max_buf_align;
            vec_opts.callback = [](unsigned align_mul,
                                   unsigned align_offset,
                                   unsigned bit_size,
                                   unsigned num_components,
                                   int64_t hole_size,
                                   nir_intrinsic_instr *low,
                                   nir_intrinsic_instr *high,
                                   void *cb_data) -> bool {
                if (hole_size > 0 || !low || !high || low->intrinsic != high->intrinsic) {
                    return false;
                }
                if ((nir_intrinsic_has_access(low) &&
                     (nir_intrinsic_access(low) & (ACCESS_VOLATILE | ACCESS_COHERENT)) != 0u) ||
                    (nir_intrinsic_has_access(high) &&
                     (nir_intrinsic_access(high) & (ACCESS_VOLATILE | ACCESS_COHERENT)) != 0u)) {
                    return false;
                }
                if (low->intrinsic != nir_intrinsic_load_global &&
                    low->intrinsic != nir_intrinsic_load_global_constant) {
                    return false;
                }
                if (bit_size != 8u && bit_size != 16u && bit_size != 32u && bit_size != 64u) {
                    return false;
                }
                if (num_components > 4u || !util_is_power_of_two_nonzero(num_components)) {
                    return false;
                }
                const unsigned byte_load = num_components * (bit_size / 8u);
                if (byte_load > 16u || !util_is_power_of_two_nonzero(byte_load)) {
                    return false;
                }
                unsigned combined_align = nir_combined_align(align_mul, align_offset);
                const uint32_t max_buf_align = cb_data ? *static_cast<const uint32_t *>(cb_data) : 0u;
                if (max_buf_align != 0u) {
                    combined_align = std::min<unsigned>(combined_align, max_buf_align);
                }
                return combined_align >= 2u && byte_load <= combined_align;
            };
            if (nir_opt_load_store_vectorize(cand, &vec_opts)) {
                nir_opt_dce(cand);
            }
            nvair_opt_bounds_check_frag_global_loads(cand, cand_rodata.size());
        }

        // Upstream nak_postprocess_nir's nir_lower_mem_access_bit_sizes does not cover
        // load_global_nv; split any wide, unaligned, or non-power-of-two predicated global
        // loads before entering NAK (while preserving each load's bounds predicate and letting
        // nir_lower_bit_size legalize any sub-32-bit unpacks).
        nir_shader_intrinsics_pass(cand, split_wide_global_nv_load, nir_metadata_control_flow, nullptr);

        struct nak_shader_bin *out_bin =
            nak_compile_shader(cand,
                               dump_asm,
                               compiler->nak,
                               static_cast<nir_variable_mode>(0),
                               (cand->info.stage == MESA_SHADER_FRAGMENT) ? &fs_key : nullptr,
                               has_task);

        cand->options = orig_opts;
        return out_bin;
        };

        struct nak_shader_bin *final_bin =
            finish_candidate(cand, out_root_buf_used, out_same_pixel_tex_mask, out_uses_base_draw);
        if (pre_ldsm_nir) {
            uint32_t base_rbu = out_root_buf_used ? *out_root_buf_used : 0xffffffffu;
            bool base_bd = out_uses_base_draw ? *out_uses_base_draw : true;
            uint64_t base_sptm[2] = {0ull, 0ull};
            struct nak_shader_bin *base_bin = finish_candidate(
                pre_ldsm_nir,
                out_root_buf_used ? &base_rbu : nullptr,
                out_same_pixel_tex_mask ? base_sptm : nullptr,
                out_uses_base_draw ? &base_bd : nullptr);
            ralloc_free(pre_ldsm_nir);
            // Keep LDSM.X2/X4 coalescing only when it preserves occupancy/registers/spills and
            // does not raise static cycles beyond the MIO issue savings (~20 loop-weighted cycles/op).
            constexpr uint64_t kLdsmIssueSaveCycles = 20ull;
            const bool keep_coalesced =
                final_bin &&
                (!base_bin ||
                 (final_bin->info.num_spills_to_mem <= base_bin->info.num_spills_to_mem &&
                  final_bin->info.max_warps_per_sm >= base_bin->info.max_warps_per_sm &&
                  final_bin->info.num_gprs <= base_bin->info.num_gprs &&
                  static_cast<uint64_t>(final_bin->info.num_static_cycles) <=
                      static_cast<uint64_t>(base_bin->info.num_static_cycles) +
                          static_cast<uint64_t>(ldsm_eliminated) * kLdsmIssueSaveCycles));
            if (keep_coalesced) {
                if (base_bin) {
                    nak_shader_bin_destroy(base_bin);
                }
            } else {
                if (final_bin) {
                    nak_shader_bin_destroy(final_bin);
                }
                final_bin = base_bin;
                if (out_root_buf_used) {
                    *out_root_buf_used = base_rbu;
                }
                if (out_uses_base_draw) {
                    *out_uses_base_draw = base_bd;
                }
                if (out_same_pixel_tex_mask) {
                    out_same_pixel_tex_mask[0] = base_sptm[0];
                    out_same_pixel_tex_mask[1] = base_sptm[1];
                }
            }
        }
        if (final_bin && out_rodata) {
            *out_rodata = std::move(cand_rodata);
        }
        return final_bin;
    };

    std::string nir_dump;
    uint16_t smem_scratch_per_thread = 0u;
    uint32_t root_buf_used_mask = 0xffffffffu;
    bool uses_base_draw = true;
    uint64_t same_pixel_tex_mask[2] = {0ull, 0ull};
    uint32_t stack_accesses = 0u;
    nvair::FixedCbufReads reads {};
    std::vector<uint8_t> chosen_rodata;
    const CompilePolicy primary_pol {true, 8u, true, 0u, false};
    struct nak_shader_bin *bin = compile_candidate(nir,
                                                   primary_pol,
                                                   reads,
                                                   (opts && opts->dump_nir),
                                                   &nir_dump,
                                                   &smem_scratch_per_thread,
                                                   &root_buf_used_mask,
                                                   &stack_accesses,
                                                   false,
                                                   same_pixel_tex_mask,
                                                   &chosen_rodata,
                                                   &uses_base_draw);
    ralloc_free(nir);

    // Multi-generation occupancy, spill, and L1I cost model:
    // - Metal compute favors full unroll ILP and load-hiding up to 64 GPRs on 32/48-warp consumer
    //   RTX GPUs (SM75/86/89/120) and 48 GPRs on 64-warp parts (SM80/90/100) so Tensor Core HMMA
    //   and high-ILP compute kernels keep full latency hiding.
    // - OpenCL kernels benefit from 48-warp/SM occupancy (40 GPRs on SM86/89/120); try a
    //   same-unroll sink-only tier first (preserving loop ILP for Photo Filter), then allow
    //   a mild 4x unroll cap (lifting Video Filter, RAW, and Path Tracer).
    const bool is_opencl = (opts && opts->opencl_mode);
    const bool is_loop_frag = (can_retry_occupancy && initial_stage == MESA_SHADER_FRAGMENT && has_loops);
    const uint32_t arch_max_warps = std::max<uint32_t>(1u, compiler->dev.max_warps_per_mp);
    const uint32_t target_gprs =
        (is_opencl || is_loop_frag) ? std::clamp<uint32_t>((65536u / (32u * arch_max_warps)) & ~7u, 32u, 64u)
                                    : ((arch_max_warps >= 64u) ? 48u : 64u);
    const bool primary_needs_rescue =
        bin && (bin->info.num_gprs > 64u || bin->info.num_spills_to_mem > 0u || bin->code_size > 32768u);
    if (bin && can_retry_occupancy &&
        (bin->info.num_gprs > target_gprs || bin->info.num_spills_to_mem > 0u || bin->code_size > 32768u)) {
        const CompilePolicy rescue_tiers[4] {
            {true, 4u, true, has_loops ? 4u : 0u, true},
            {false, 4u, true, has_loops ? 2u : 0u, true},
            {false, 0u, true, has_loops ? 1u : 0u, true},
            {false, 0u, false, has_loops ? 1u : 0u, true},
        };
        const CompilePolicy opencl_occ_tiers[2] {
            {true, 8u, true, 0u, true},
            {true, 4u, true, has_loops ? 4u : 0u, true},
        };
        const CompilePolicy *tiers = primary_needs_rescue ? rescue_tiers : opencl_occ_tiers;
        const uint32_t max_tiers =
            primary_needs_rescue ? ((has_loops || has_scratch || has_locals) ? 4u : 1u)
                                 : (has_loops ? 2u : 1u);
        for (uint32_t ti = 0u; ti < max_tiers; ++ti) {
            if (ti == 3u && (bin->info.num_spills_to_mem == 0u || smem_scratch_per_thread == 0u)) {
                break;
            }
            if (bin->info.num_gprs <= target_gprs &&
                bin->info.num_spills_to_mem == 0u &&
                bin->info.slm_size == 0u &&
                bin->code_size <= 32768u) {
                break;
            }
            if (ti == 2u &&
                bin->info.num_gprs <= target_gprs &&
                bin->info.num_spills_to_mem == 0u &&
                bin->code_size <= 32768u) {
                break;
            }
            nir_shader *base_nir = ensure_backup_nir();
            nir_shader *cand = base_nir ? nir_shader_clone(nullptr, base_nir) : nullptr;
            if (!cand) {
                break;
            }
            uint16_t alt_smem_scratch = 0u;
            uint32_t alt_root_buf_used = 0xffffffffu;
            bool alt_uses_base_draw = true;
            uint64_t alt_same_pixel_tex_mask[2] = {0ull, 0ull};
            std::vector<uint8_t> alt_rodata;
            nvair::FixedCbufReads alt_reads {};
            struct nak_shader_bin *alt_bin = compile_candidate(cand,
                                                               tiers[ti],
                                                               alt_reads,
                                                               false,
                                                               nullptr,
                                                               &alt_smem_scratch,
                                                               &alt_root_buf_used,
                                                               nullptr,
                                                               false,
                                                               alt_same_pixel_tex_mask,
                                                               &alt_rodata,
                                                               &alt_uses_base_draw);
            ralloc_free(cand);
            if (!alt_bin) {
                continue;
            }

            const uint64_t old_warps = std::max<uint32_t>(1u, bin->info.max_warps_per_sm);
            const uint64_t alt_warps = std::max<uint32_t>(1u, alt_bin->info.max_warps_per_sm);
            const uint64_t old_cycles = std::max<uint64_t>(1u, bin->info.num_static_cycles);
            const uint64_t alt_cycles = std::max<uint64_t>(1u, alt_bin->info.num_static_cycles);
            const bool no_new_spills = (alt_bin->info.num_spills_to_mem <= bin->info.num_spills_to_mem);
            const bool fewer_spills = (alt_bin->info.num_spills_to_mem < bin->info.num_spills_to_mem) &&
                                      (alt_bin->info.max_warps_per_sm >= bin->info.max_warps_per_sm) &&
                                      (alt_bin->code_size <= std::max<uint32_t>(32768u, bin->code_size));

            const bool occ_cycle_ok =
                primary_needs_rescue
                    ? (alt_cycles * old_warps <= old_cycles * alt_warps * 110ULL / 100ULL)
                    : (alt_cycles * old_warps <= old_cycles * alt_warps * 90ULL / 100ULL &&
                       alt_cycles <= old_cycles * 120ULL / 100ULL);
            const bool better_occ = no_new_spills &&
                                    (alt_bin->info.max_warps_per_sm > bin->info.max_warps_per_sm) &&
                                    (alt_bin->info.slm_size <= bin->info.slm_size + 32u) &&
                                    occ_cycle_ok;
            const bool fits_l1i = no_new_spills &&
                                  (alt_bin->info.max_warps_per_sm == bin->info.max_warps_per_sm) &&
                                  (bin->code_size > 32768u && alt_bin->code_size <= 32768u) &&
                                  (alt_bin->info.slm_size <= bin->info.slm_size);
            const bool same_occ_tighter = no_new_spills &&
                                          (alt_bin->info.max_warps_per_sm == bin->info.max_warps_per_sm) &&
                                          (alt_bin->info.num_gprs < bin->info.num_gprs) &&
                                          (alt_bin->info.slm_size <= bin->info.slm_size) &&
                                          (alt_bin->info.num_instrs <= bin->info.num_instrs);
            if (fewer_spills || better_occ || fits_l1i || same_occ_tighter) {
                nak_shader_bin_destroy(bin);
                bin = alt_bin;
                reads = alt_reads;
                smem_scratch_per_thread = alt_smem_scratch;
                root_buf_used_mask = alt_root_buf_used;
                uses_base_draw = alt_uses_base_draw;
                chosen_rodata = std::move(alt_rodata);
                same_pixel_tex_mask[0] = alt_same_pixel_tex_mask[0];
                same_pixel_tex_mask[1] = alt_same_pixel_tex_mask[1];
            } else {
                nak_shader_bin_destroy(alt_bin);
            }
        }
    }
    if (bin &&
        can_retry_occupancy &&
        stack_accesses &&
        bin->info.slm_size == 0u &&
        compiler->dev.sm_smem_size_count > 0u) {
        const uint32_t shared_bytes = 1024u * compiler->dev.sm_smem_sizes_kB[compiler->dev.sm_smem_size_count - 1u];
        const bool variable = initial_wg_variable;
        auto resident_warps = [&](const nak_shader_bin *code, uint16_t frame) {
            if (!variable) {
                const auto &size = code->info.cs.local_size;
                const uint32_t warps = (static_cast<uint32_t>(size[0]) * size[1] * size[2] + 31u) / 32u;
                if (!warps) {
                    return 0u;
                }
                const uint32_t bytes = (warps * 32u * frame + 255u) & ~255u;
                return warps * std::min<uint32_t>({compiler->dev.max_blocks_per_mp,
                                                   code->info.max_warps_per_sm / warps,
                                                   shared_bytes / bytes});
            }
            return std::min<uint32_t>(code->info.max_warps_per_sm, shared_bytes / (32u * frame));
        };
        const uint32_t original_warps = smem_scratch_per_thread ? resident_warps(bin, smem_scratch_per_thread) : 0u;
        // A one-warp group cannot benefit from a smaller frame once resident blocks are saturated.
        const bool block_limited =
            smem_scratch_per_thread && variable && compiler->dev.max_blocks_per_mp &&
            original_warps >= compiler->dev.max_blocks_per_mp;
        const bool single_warp =
            opts && opts->max_total_threads_per_threadgroup && opts->max_total_threads_per_threadgroup <= 32u;
        if (smem_scratch_per_thread == 0u ||
            (original_warps < bin->info.max_warps_per_sm && !(block_limited && single_warp))) {
            nir_shader *split_cand = ensure_backup_nir();
            if (split_cand) {
                uint32_t split_accesses = 0u;
                uint16_t split_frame = 0u;
                uint32_t split_root_buf_used = 0xffffffffu;
                bool split_uses_base_draw = true;
                uint64_t split_same_pixel_tex_mask[2] = {0ull, 0ull};
                std::vector<uint8_t> split_rodata;
                nvair::FixedCbufReads split_reads {};
                nak_shader_bin *alt = compile_candidate(split_cand,
                                                        primary_pol,
                                                        split_reads,
                                                        false,
                                                        nullptr,
                                                        &split_frame,
                                                        &split_root_buf_used,
                                                        &split_accesses,
                                                        true,
                                                        split_same_pixel_tex_mask,
                                                        &split_rodata,
                                                        &split_uses_base_draw);
                const bool accept_split =
                    alt && split_frame && alt->info.slm_size == 0u &&
                    alt->info.num_spills_to_mem <= bin->info.num_spills_to_mem &&
                    alt->info.crs_size <= bin->info.crs_size && alt->code_size <= 32768u &&
                    (smem_scratch_per_thread
                         ? (resident_warps(alt, split_frame) > original_warps)
                         : (alt->info.num_spills_to_mem == 0u &&
                            resident_warps(alt, split_frame) >= bin->info.max_warps_per_sm));
                if (accept_split) {
                    std::swap(bin, alt);
                    reads = split_reads;
                    smem_scratch_per_thread = split_frame;
                    root_buf_used_mask = split_root_buf_used;
                    uses_base_draw = split_uses_base_draw;
                    chosen_rodata = std::move(split_rodata);
                    same_pixel_tex_mask[0] = split_same_pixel_tex_mask[0];
                    same_pixel_tex_mask[1] = split_same_pixel_tex_mask[1];
                    prefer_unsplit_single_warp = block_limited;
#ifdef DEBUG
                    if (opts && opts->dump_nir) {
                        nir_dump += "\nprivate_stack_split_accesses=" + std::to_string(split_accesses) + "\n";
                    }
#endif
                }
                if (alt) {
                    nak_shader_bin_destroy(alt);
                }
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

    auto *h = new ResultHolder();
    std::memset(&h->pub, 0, sizeof(h->pub));
    h->pub.status = NVAIR_OK;
    h->pub.sm = bin->info.sm;
    h->pub.stage = chosen->stage;
    h->pub.prefer_unsplit_single_warp = prefer_unsplit_single_warp;
    h->pub.num_gprs = bin->info.num_gprs;
    h->pub.num_control_barriers = bin->info.num_control_barriers;
    h->pub.max_warps_per_sm = bin->info.max_warps_per_sm;
    h->pub.num_instrs = bin->info.num_instrs;
    h->pub.num_static_cycles = bin->info.num_static_cycles;
    h->pub.slm_size = bin->info.slm_size;
    h->pub.crs_size = bin->info.crs_size;

    if (chosen->stage == NVAIR_STAGE_COMPUTE) {
        h->pub.smem_size = bin->info.cs.smem_size;
        h->pub.smem_scratch_per_thread = smem_scratch_per_thread;
        h->pub.local_size[0] = bin->info.cs.local_size[0];
        h->pub.local_size[1] = bin->info.cs.local_size[1];
        h->pub.local_size[2] = bin->info.cs.local_size[2];
    } else if (chosen->stage == NVAIR_STAGE_FRAGMENT) {
        h->pub.writes_depth = bin->info.fs.writes_depth;
        h->pub.z_min_bounded = bin->info.fs.z_min_bounded;
        h->pub.z_max_bounded = bin->info.fs.z_max_bounded;
        h->pub.early_fragment_tests = bin->info.fs.early_fragment_tests;
        h->pub.uses_sample_shading = bin->info.fs.uses_sample_shading;
    } else if (chosen->stage == NVAIR_STAGE_MESH) {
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
    } else if (chosen->stage == NVAIR_STAGE_OBJECT) {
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
    if (chosen->stage == NVAIR_STAGE_FRAGMENT && opts) {
        // Mesh passthrough GS omap_g packs per-primitive generic attributes densely onto PS imap_g_ps;
        // mark written per-primitive components unused by FS as constant so later slots stay aligned.
        for (uint32_t attr = 0u; attr < 128u; ++attr) {
            if ((opts->prev_stage_prim_omap[attr >> 5] & (1u << (attr & 31u))) == 0u) {
                continue;
            }
            const uint32_t bit = 192u + attr * 2u;
            const uint32_t word = bit >> 5;
            const uint32_t shift = bit & 31u;
            if (((h->pub.sph[word] >> shift) & 3u) == 0u) {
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
    h->rodata = std::move(chosen_rodata);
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
    uint8_t only_bits = 0u;
    const uint32_t n_cb = refl.num_hw_cbufs > NV_MAX_HW_CBUFS ? NV_MAX_HW_CBUFS : refl.num_hw_cbufs;
    for (uint32_t k = 0u; k < n_cb; ++k) {
        const uint32_t slot = refl.hw_cbuf_slots[k];
        if (slot < NV_ROOT_CBUF_MAX_BUFFERS && (root_buf_used_mask & (1u << slot)) == 0u) {
            only_bits |= static_cast<uint8_t>(1u << k);
        }
    }
    refl.hw_cbuf_only_bits = only_bits;
    refl.same_pixel_tex_mask[0] = same_pixel_tex_mask[0];
    refl.same_pixel_tex_mask[1] = same_pixel_tex_mask[1];
    refl.uses_base_draw = uses_base_draw;
    h->pub.reflection = refl;

    const bool store_disk_cache = opts && opts->cache_dir && opts->cache_dir[0] && !opts->skip_cache;
    if (want_mem_cache || store_disk_cache) {
        auto rec = std::make_shared<nvair::CacheRecord>();
        nvair::populate_cache_record(h->pub, *rec);
        if (want_mem_cache) {
            nvair::cache_mem_insert(cache_key, rec);
        }
        if (store_disk_cache) {
            nvair::cache_store_record(opts->cache_dir, cache_key, *rec);
        }
    }

    *out_result = &h->pub;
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
    if (!nv_build_device_info(desc, &dev, &matrix_k)) {
        return nullptr;
    }
    nvair::acquire_glsl_types();
    struct nak_compiler *nak = nak_compiler_create(&dev);
    if (!nak) {
        nvair::release_glsl_types();
        return nullptr;
    }
    auto *c = new NVAirCompiler();
    c->dev = dev;
    c->nak = nak;
    c->matrix_k = matrix_k;
    return c;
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
    nvair::release_glsl_types();
}

NVAirStatus nvair_metallib_list(
    const void *data, size_t size, NVAirMetallibEntry *out_entries, uint32_t max_entries, uint32_t *out_total_count) {
    if (!data || size == 0 || !out_total_count) {
        return NVAIR_ERR_INVALID_ARG;
    }
    std::vector<nvair::MetallibSlice> slices;
    std::string err;
    const bool compute_hashes = (out_entries != nullptr && max_entries > 0);
    const NVAirStatus st =
        nvair::parse_metallib_container(static_cast<const uint8_t *>(data), size, slices, err, compute_hashes);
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

NVAirStatus nvair_compile_metallib(NVAirCompiler *compiler,
                                   const void *data,
                                   size_t size,
                                   const NVAirCompileOptions *options,
                                   NVAirShaderResult **out_result) {
    if (!compiler || !data || size < 4 || !out_result) {
        return NVAIR_ERR_INVALID_ARG;
    }
    const auto *bytes = static_cast<const uint8_t *>(data);
    if (bytes[0] == 'M' && bytes[1] == 'T' && bytes[2] == 'L' && bytes[3] == 'B') {
        std::vector<nvair::MetallibSlice> slices;
        std::string err;
        const NVAirStatus st = nvair::parse_metallib_container(bytes, size, slices, err);
        if (st != NVAIR_OK) {
            *out_result = &nvair::alloc_error_result(st, compiler->dev.sm, err)->pub;
            return st;
        }
        const nvair::MetallibSlice *target = &slices[0];
        if (options && options->entry_name && options->entry_name[0]) {
            target = nullptr;
            for (const auto &s : slices) {
                if (std::strcmp(s.entry.name, options->entry_name) == 0) {
                    target = &s;
                    break;
                }
            }
            if (!target) {
                err = std::string("metallib function not found: ") + options->entry_name;
                *out_result = &nvair::alloc_error_result(NVAIR_ERR_ENTRY_NOT_FOUND, compiler->dev.sm, err)->pub;
                return NVAIR_ERR_ENTRY_NOT_FOUND;
            }
        }
        return nvair::compile_bitcode_impl(compiler, target->bitcode_ptr, target->bitcode_size, options, out_result);
    }
    return nvair::compile_bitcode_impl(compiler, bytes, size, options, out_result);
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
    if (!compiler || !payload || payload_size < 4 || !out_key) {
        return NVAIR_ERR_INVALID_ARG;
    }
    const auto *bytes = static_cast<const uint8_t *>(payload);
    const uint8_t *bc = bytes;
    size_t bc_size = payload_size;
    std::vector<nvair::MetallibSlice> slices;
    if ((is_metallib || (bytes[0] == 'M' && bytes[1] == 'T' && bytes[2] == 'L' && bytes[3] == 'B')) &&
        payload_size >= 4 &&
        std::memcmp(bytes, "MTLB", 4) == 0) {
        std::string err;
        const NVAirStatus st = nvair::parse_metallib_container(bytes, payload_size, slices, err);
        if (st != NVAIR_OK || slices.empty()) {
            return (st != NVAIR_OK) ? st : NVAIR_ERR_PARSE_METALLIB;
        }
        const nvair::MetallibSlice *target = &slices[0];
        if (options && options->entry_name && options->entry_name[0]) {
            target = nullptr;
            for (const auto &s : slices) {
                if (std::strcmp(s.entry.name, options->entry_name) == 0) {
                    target = &s;
                    break;
                }
            }
            if (!target) {
                return NVAIR_ERR_ENTRY_NOT_FOUND;
            }
        }
        bc = target->bitcode_ptr;
        bc_size = target->bitcode_size;
    }
    NVAirCompileOptions effective {};
    options = nvair::effective_options(compiler, options, effective);
    nvair::compute_compile_cache_key(compiler->dev.sm, compiler->dev.chipset, bc, bc_size, options, out_key);
    return NVAIR_OK;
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
    nvair::fill_pub_from_cache(h, std::move(rec), key);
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

uint32_t nvair_qmd_size(const NVAirCompiler *compiler) {
    if (!compiler) {
        return 0;
    }
    return nak_qmd_size_B(&compiler->dev);
}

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
    if (!compiler || !result || !desc || !qmd_out) {
        return NVAIR_ERR_INVALID_ARG;
    }
    if (result->stage != NVAIR_STAGE_COMPUTE) {
        return NVAIR_ERR_INVALID_ARG;
    }
    if (result->sm != compiler->dev.sm || (result->matrix_usage == NVAIR_MATRIX_REQUIRED && !compiler->matrix_k)) {
        return NVAIR_ERR_UNSUPPORTED_SM;
    }
    const uint32_t req = nak_qmd_size_B(&compiler->dev);
    if (qmd_size != req) {
        return NVAIR_ERR_INVALID_ARG;
    }

    struct nak_shader_info info {};
    info.stage = nvair::to_mesa_stage(result->stage);
    info.sm = result->sm;
    info.num_gprs = result->num_gprs;
    info.num_control_barriers = result->num_control_barriers;
    info.max_warps_per_sm = result->max_warps_per_sm;
    info.num_instrs = result->num_instrs;
    info.num_static_cycles = result->num_static_cycles;
    info.slm_size = result->slm_size;
    info.crs_size = result->crs_size;
    info.cs.local_size[0] = desc->local_size[0] ? desc->local_size[0] : result->local_size[0];
    info.cs.local_size[1] = desc->local_size[1] ? desc->local_size[1] : result->local_size[1];
    info.cs.local_size[2] = desc->local_size[2] ? desc->local_size[2] : result->local_size[2];
    if (!nvair_workgroup_fits(
            &result->reflection, info.cs.local_size[0], info.cs.local_size[1], info.cs.local_size[2])) {
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    info.cs.smem_size = static_cast<uint16_t>(result->smem_size > UINT16_MAX ? UINT16_MAX : result->smem_size);

    struct nak_qmd_info qi {};
    qi.addr = desc->program_addr;
    qi.smem_size = desc->smem_size ? desc->smem_size : result->smem_size;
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

    std::string qerr;
    NVAirStatus qst = nvair::nvair_validate_qmd_for_nak(&compiler->dev, &info, &qi, qmd_size, qerr);
    if (qst != NVAIR_OK) {
        return qst;
    }

    if (qmd_size <= NVAIR_MAX_QMD_SIZE) {
        alignas(64) uint8_t local_qmd[NVAIR_MAX_QMD_SIZE];
        nak_fill_qmd(&compiler->dev, &info, &qi, local_qmd, qmd_size);
        std::memcpy(qmd_out, local_qmd, qmd_size);
    } else {
        nak_fill_qmd(&compiler->dev, &info, &qi, qmd_out, qmd_size);
    }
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

static void strip_type_qualifiers(std::string &s) {
    auto trim = [&]() {
        while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) {
            s.erase(s.begin());
        }
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '&' || s.back() == '*')) {
            s.pop_back();
        }
    };
    trim();
    static const char *const kPrefixes[] {"const ", "struct.", "class.", "struct ", "class ", "thread ", "device ", "constant ", "threadgroup "};
    bool changed = true;
    while (changed) {
        changed = false;
        for (const char *p : kPrefixes) {
            const size_t n = std::strlen(p);
            if (s.size() > n && s.compare(0, n, p) == 0) {
                s.erase(0, n);
                trim();
                changed = true;
            }
        }
    }
}

static bool apply_type_name_to_stitch_param(const std::string &raw_name, NVAirStitchableParam &out) {
    if (raw_name.empty()) {
        return false;
    }
    std::string t = raw_name;
    strip_type_qualifiers(t);
    if (t.empty()) {
        return false;
    }
    struct TypeMapEntry {
        const char *name;
        uint32_t dt;
    };
    static const TypeMapEntry kMap[] {
        {"void", 0u},
        {"float", 3u},   {"float2", 4u},   {"float3", 5u},   {"float4", 6u},
        {"float2x2", 7u}, {"float2x3", 8u}, {"float2x4", 9u},
        {"float3x2", 10u}, {"float3x3", 11u}, {"float3x4", 12u},
        {"float4x2", 13u}, {"float4x3", 14u}, {"float4x4", 15u},
        {"half", 16u},   {"half2", 17u},   {"half3", 18u},   {"half4", 19u},
        {"half2x2", 20u}, {"half2x3", 21u}, {"half2x4", 22u},
        {"half3x2", 23u}, {"half3x3", 24u}, {"half3x4", 25u},
        {"half4x2", 26u}, {"half4x3", 27u}, {"half4x4", 28u},
        {"int", 29u},    {"int2", 30u},    {"int3", 31u},    {"int4", 32u},
        {"uint", 33u},   {"uint2", 34u},   {"uint3", 35u},   {"uint4", 36u},
        {"short", 37u},  {"short2", 38u},  {"short3", 39u},  {"short4", 40u},
        {"ushort", 41u}, {"ushort2", 42u}, {"ushort3", 43u}, {"ushort4", 44u},
        {"char", 45u},   {"char2", 46u},   {"char3", 47u},   {"char4", 48u},
        {"uchar", 49u},  {"uchar2", 50u},  {"uchar3", 51u},  {"uchar4", 52u},
        {"bool", 53u},   {"bool2", 54u},   {"bool3", 55u},   {"bool4", 56u},
        {"sampler", 59u},
        {"long", 103u},  {"long2", 104u},  {"long3", 105u},  {"long4", 106u},
        {"ulong", 107u}, {"ulong2", 108u}, {"ulong3", 109u}, {"ulong4", 110u},
        {"bfloat", 121u}, {"bfloat2", 122u}, {"bfloat3", 123u}, {"bfloat4", 124u},
    };
    for (const auto &e : kMap) {
        if (t == e.name) {
            out.data_type = e.dt;
            out.struct_name[0] = '\0';
            return true;
        }
    }
    if (t.rfind("texture", 0) == 0 || t.rfind("depth", 0) == 0) {
        out.data_type = 58u;
        out.is_depth_texture = (t.rfind("depth", 0) == 0);
        out.tex_data_type = (t.find("half") != std::string::npos) ? 16u
                            : (t.find("uint") != std::string::npos) ? 33u
                            : (t.find("int") != std::string::npos) ? 29u
                            : 3u;
        if (t.find("cube_array") != std::string::npos) {
            out.tex_type = 6u;
        } else if (t.find("cube") != std::string::npos) {
            out.tex_type = 5u;
        } else if (t.find("3d") != std::string::npos) {
            out.tex_type = 7u;
        } else if (t.find("2d_ms_array") != std::string::npos) {
            out.tex_type = 8u;
        } else if (t.find("2d_ms") != std::string::npos) {
            out.tex_type = 4u;
        } else if (t.find("2d_array") != std::string::npos) {
            out.tex_type = 3u;
        } else if (t.find("1d_array") != std::string::npos) {
            out.tex_type = 1u;
        } else if (t.find("1d") != std::string::npos) {
            out.tex_type = 0u;
        } else if (t.find("buffer") != std::string::npos) {
            out.tex_type = 9u;
        } else {
            out.tex_type = 2u;
        }
        return true;
    }
    out.data_type = 1u; // MTLDataTypeStruct
    std::snprintf(out.struct_name, sizeof(out.struct_name), "%s", t.c_str());
    return true;
}

static void fill_stitch_param_from_air_type(const nvair::AirModule &mod, uint32_t ty_id, NVAirStitchableParam &out) {
    if (ty_id >= mod.types.size()) {
        return;
    }
    const nvair::AirType &t = mod.types[ty_id];
    auto map_scalar = [](nvair::TypeKind k, uint32_t bits, uint32_t vec_n) -> uint32_t {
        const uint32_t off = (vec_n >= 2u && vec_n <= 4u) ? (vec_n - 1u) : 0u;
        if (k == nvair::TypeKind::Float) {
            return 3u + off;
        }
        if (k == nvair::TypeKind::Half) {
            return 16u + off;
        }
        if (k == nvair::TypeKind::BFloat) {
            return 121u + off;
        }
        if (k == nvair::TypeKind::Integer) {
            if (bits == 1u) return 53u + off;
            if (bits == 8u) return 45u + off;
            if (bits == 16u) return 37u + off;
            if (bits == 64u) return 103u + off;
            return 29u + off;
        }
        return 0u;
    };
    switch (t.kind) {
    case nvair::TypeKind::Void:
        out.data_type = 0u;
        break;
    case nvair::TypeKind::Float:
    case nvair::TypeKind::Half:
    case nvair::TypeKind::BFloat:
    case nvair::TypeKind::Integer:
        out.data_type = map_scalar(t.kind, t.bit_width, 1u);
        break;
    case nvair::TypeKind::Vector:
        if (t.elem_type < mod.types.size()) {
            const nvair::AirType &et = mod.types[t.elem_type];
            out.data_type = map_scalar(et.kind, et.bit_width, static_cast<uint32_t>(t.num_elems));
        }
        break;
    case nvair::TypeKind::Struct: {
        out.data_type = 1u;
        if (!t.name.empty()) {
            std::string sn = t.name;
            strip_type_qualifiers(sn);
            std::snprintf(out.struct_name, sizeof(out.struct_name), "%s", sn.c_str());
        }
        break;
    }
    case nvair::TypeKind::Pointer:
    case nvair::TypeKind::OpaquePointer: {
        out.addr_space = t.addrspace;
        if (t.kind == nvair::TypeKind::Pointer && t.elem_type < mod.types.size()) {
            const nvair::AirType &et = mod.types[t.elem_type];
            if (et.kind == nvair::TypeKind::Struct && !et.name.empty()) {
                std::string sn = et.name;
                strip_type_qualifiers(sn);
                if (sn.find("texture") != std::string::npos || sn.find("depth") != std::string::npos) {
                    apply_type_name_to_stitch_param(sn, out);
                    return;
                }
                if (sn.find("sampler") != std::string::npos && sn.find("coreimage") == std::string::npos) {
                    out.data_type = 59u;
                    return;
                }
                if (t.addrspace == 0u) {
                    out.data_type = 1u;
                    std::snprintf(out.struct_name, sizeof(out.struct_name), "%s", sn.c_str());
                    return;
                }
            }
        }
        out.data_type = 60u; // MTLDataTypePointer
        break;
    }
    default:
        break;
    }
}

static const nvair::AirMetadata *stitch_md_1based(const nvair::AirModule &mod, uint32_t ref) {
    if (ref == 0u || ref > mod.metadata.size()) {
        return nullptr;
    }
    return &mod.metadata[ref - 1u];
}

static const nvair::AirMetadata *stitch_md_0based(const nvair::AirModule &mod, uint32_t ref) {
    if (ref >= mod.metadata.size()) {
        return nullptr;
    }
    return &mod.metadata[ref];
}

static bool stitch_md_str(const nvair::AirModule &mod, uint32_t ref_1based, std::string &out) {
    const nvair::AirMetadata *m = stitch_md_1based(mod, ref_1based);
    if (!m || m->kind != nvair::MdKind::String) {
        return false;
    }
    out = m->str;
    return true;
}

static bool stitch_md_u64(const nvair::AirModule &mod, uint32_t ref_1based, uint64_t &out) {
    const nvair::AirMetadata *m = stitch_md_1based(mod, ref_1based);
    if (!m || m->kind != nvair::MdKind::Value) {
        return false;
    }
    const nvair::AirValue *v = nvair::get_value(mod, nullptr, m->value_id);
    if (!v) {
        return false;
    }
    if (v->kind == nvair::ValueKind::ConstInt) {
        out = v->int_val;
        return true;
    }
    if (v->kind == nvair::ValueKind::ConstNull) {
        out = 0ull;
        return true;
    }
    return false;
}

static void overlay_stitch_tuple_md(const nvair::AirModule &mod,
                                    const nvair::AirMetadata &tup,
                                    NVAirStitchableParam &out) {
    for (size_t i = 0; i < tup.operands.size(); ++i) {
        std::string tag;
        if (!stitch_md_str(mod, tup.operands[i], tag)) {
            continue;
        }
        if (tag == "air.arg_name" && i + 1 < tup.operands.size()) {
            std::string nm;
            if (stitch_md_str(mod, tup.operands[i + 1], nm) && !nm.empty()) {
                std::snprintf(out.name, sizeof(out.name), "%s", nm.c_str());
                ++i;
            }
        } else if (tag == "air.arg_type_name" && i + 1 < tup.operands.size()) {
            std::string tn;
            if (stitch_md_str(mod, tup.operands[i + 1], tn) && !tn.empty()) {
                apply_type_name_to_stitch_param(tn, out);
                ++i;
            }
        } else if (tag == "air.struct_type" && i + 1 < tup.operands.size()) {
            std::string sn;
            if (stitch_md_str(mod, tup.operands[i + 1], sn) && !sn.empty()) {
                out.data_type = 1u;
                std::snprintf(out.struct_name, sizeof(out.struct_name), "%s", sn.c_str());
                ++i;
            }
        } else if (tag == "air.read") {
            out.access = 0u;
            out.tex_access = 1u;
        } else if (tag == "air.read_write") {
            out.access = 1u;
            out.tex_access = 3u;
        } else if (tag == "air.write") {
            out.access = 2u;
            out.tex_access = 2u;
        } else if (tag == "air.sample") {
            out.access = 0u;
            out.tex_access = 0u;
        }
    }
}

static void extract_stitch_type_recursive(const nvair::AirModule &mod,
                                          uint32_t ref_1based,
                                          NVAirStitchableParam &out,
                                          int depth) {
    if (depth > 8) {
        return;
    }
    const nvair::AirMetadata *m = stitch_md_1based(mod, ref_1based);
    if (!m || m->kind != nvair::MdKind::Tuple || m->operands.empty()) {
        return;
    }
    overlay_stitch_tuple_md(mod, *m, out);
    std::string head;
    if (stitch_md_str(mod, m->operands[0], head)) {
        if (head == "air.struct_type") {
            for (size_t i = 1; i < m->operands.size(); ++i) {
                std::string sn;
                if (stitch_md_str(mod, m->operands[i], sn) && !sn.empty()) {
                    out.data_type = 1u;
                    std::snprintf(out.struct_name, sizeof(out.struct_name), "%s", sn.c_str());
                    return;
                }
            }
            return;
        }
        if (head == "air.record_field") {
            return;
        }
    }
    for (uint32_t op : m->operands) {
        extract_stitch_type_recursive(mod, op, out, depth + 1);
    }
}

static void apply_stitching_info_tuple(const nvair::AirModule &mod,
                                       const nvair::AirMetadata &ex,
                                       NVAirStitchableReflection &refl) {
    if (ex.operands.size() >= 2) {
        const nvair::AirMetadata *ret_md = stitch_md_1based(mod, ex.operands[1]);
        std::string rhead;
        if (ret_md && ret_md->kind == nvair::MdKind::Tuple && !ret_md->operands.empty() &&
            stitch_md_str(mod, ret_md->operands[0], rhead) && rhead == "air.stitching_type") {
            extract_stitch_type_recursive(mod, ex.operands[1], refl.return_type, 0);
        }
    }
    uint32_t arg_cursor = 0u;
    std::function<void(const nvair::AirMetadata &, int)> walk = [&](const nvair::AirMetadata &node, int depth) {
        if (depth > 6) {
            return;
        }
        std::string head;
        if (!node.operands.empty() && stitch_md_str(mod, node.operands[0], head)) {
            if (head == "air.stitching_argument") {
                uint32_t target_idx = arg_cursor;
                uint64_t explicit_idx = 0;
                if (node.operands.size() >= 2 && stitch_md_u64(mod, node.operands[1], explicit_idx) &&
                    explicit_idx < NVAIR_MAX_STITCHABLE_ARGS) {
                    target_idx = static_cast<uint32_t>(explicit_idx);
                }
                if (target_idx < refl.num_args) {
                    for (size_t m = 1; m < node.operands.size(); ++m) {
                        std::string aname;
                        if (stitch_md_str(mod, node.operands[m], aname) && !aname.empty() &&
                            aname.rfind("air.", 0) != 0) {
                            std::snprintf(refl.args[target_idx].name, sizeof(refl.args[target_idx].name), "%s", aname.c_str());
                        } else {
                            extract_stitch_type_recursive(mod, node.operands[m], refl.args[target_idx], 0);
                        }
                    }
                }
                ++arg_cursor;
                return;
            }
            if (head == "air.stitching_type" || head == "air.struct_type") {
                return;
            }
        }
        for (uint32_t op : node.operands) {
            const nvair::AirMetadata *ch = stitch_md_1based(mod, op);
            if (ch && ch->kind == nvair::MdKind::Tuple) {
                walk(*ch, depth + 1);
            }
        }
    };
    walk(ex, 0);
}

NVAirStatus nvair_reflect_stitchable_function(const void *data,
                                              size_t size,
                                              bool is_metallib,
                                              const char *entry_name,
                                              NVAirStitchableReflection *out_reflection) {
    if (!data || size == 0 || !out_reflection) {
        return NVAIR_ERR_INVALID_ARG;
    }
    std::memset(out_reflection, 0, sizeof(*out_reflection));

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

    uint32_t fn_idx = nvair::kInvalidId;
    if (entry_name && entry_name[0] != '\0') {
        fn_idx = mod.find_function(entry_name);
    }
    if (fn_idx == nvair::kInvalidId) {
        for (uint32_t fi = 0; fi < mod.functions.size(); ++fi) {
            const auto &f = mod.functions[fi];
            if (f.is_declaration) {
                continue;
            }
            if (f.name.rfind("_ZN5metal", 0) == 0 || f.name.rfind("air.", 0) == 0 || f.name.rfind("llvm.", 0) == 0) {
                continue;
            }
            fn_idx = fi;
            break;
        }
    }
    if (fn_idx >= mod.functions.size()) {
        return NVAIR_ERR_ENTRY_NOT_FOUND;
    }

    const nvair::AirFunction &fn = mod.functions[fn_idx];
    if (fn.func_type_id < mod.types.size()) {
        const nvair::AirType &ft = mod.types[fn.func_type_id];
        fill_stitch_param_from_air_type(mod, ft.ret_type, out_reflection->return_type);
        std::snprintf(out_reflection->return_type.name, sizeof(out_reflection->return_type.name), "return");
    }

    const uint32_t nargs = static_cast<uint32_t>(std::min<size_t>(fn.arg_vals.size(), NVAIR_MAX_STITCHABLE_ARGS));
    out_reflection->num_args = nargs;
    for (uint32_t ai = 0; ai < nargs; ++ai) {
        NVAirStitchableParam &ap = out_reflection->args[ai];
        ap.index = ai;
        const nvair::AirValue *av = nvair::get_value(mod, &fn, fn.arg_vals[ai]);
        if (av) {
            if (!av->name.empty()) {
                std::snprintf(ap.name, sizeof(ap.name), "%s", av->name.c_str());
            } else {
                std::snprintf(ap.name, sizeof(ap.name), "arg%u", ai);
            }
            fill_stitch_param_from_air_type(mod, av->type_id, ap);
        } else {
            std::snprintf(ap.name, sizeof(ap.name), "arg%u", ai);
        }
    }

    static const char *const kMetaKeys[] {"air.visible", "air.stitchable", "air.kernel", "air.fragment", "air.vertex"};
    for (const char *mk : kMetaKeys) {
        auto mit = mod.named_metadata.find(mk);
        if (mit == mod.named_metadata.end()) {
            continue;
        }
        for (uint32_t md_id : mit->second) {
            const nvair::AirMetadata *em = stitch_md_0based(mod, md_id);
            if (!em || em->kind != nvair::MdKind::Tuple || em->operands.empty()) {
                continue;
            }
            const nvair::AirMetadata *fm = stitch_md_1based(mod, em->operands[0]);
            if (!fm || fm->kind != nvair::MdKind::Value) {
                continue;
            }
            const nvair::AirValue *fv = nvair::get_value(mod, nullptr, fm->value_id);
            if (!fv || fv->kind != nvair::ValueKind::Function || fv->func_index != fn_idx) {
                continue;
            }
            if (em->operands.size() > 1) {
                const nvair::AirMetadata *olist = stitch_md_1based(mod, em->operands[1]);
                if (olist && olist->kind == nvair::MdKind::Tuple && !olist->operands.empty()) {
                    const nvair::AirMetadata *ot = stitch_md_1based(mod, olist->operands[0]);
                    if (ot && ot->kind == nvair::MdKind::Tuple) {
                        overlay_stitch_tuple_md(mod, *ot, out_reflection->return_type);
                    }
                }
            }
            if (em->operands.size() > 2) {
                const nvair::AirMetadata *ilist = stitch_md_1based(mod, em->operands[2]);
                if (ilist && ilist->kind == nvair::MdKind::Tuple) {
                    const uint32_t m_nargs = static_cast<uint32_t>(
                        std::min<size_t>(ilist->operands.size(), NVAIR_MAX_STITCHABLE_ARGS));
                    if (m_nargs > out_reflection->num_args) {
                        out_reflection->num_args = m_nargs;
                    }
                    for (uint32_t ai = 0; ai < m_nargs; ++ai) {
                        const nvair::AirMetadata *at = stitch_md_1based(mod, ilist->operands[ai]);
                        if (!at || at->kind != nvair::MdKind::Tuple) {
                            continue;
                        }
                        uint32_t target_idx = ai;
                        uint64_t explicit_idx = 0;
                        if (!at->operands.empty() && stitch_md_u64(mod, at->operands[0], explicit_idx) &&
                            explicit_idx < NVAIR_MAX_STITCHABLE_ARGS) {
                            target_idx = static_cast<uint32_t>(explicit_idx);
                        }
                        out_reflection->args[target_idx].index = target_idx;
                        overlay_stitch_tuple_md(mod, *at, out_reflection->args[target_idx]);
                    }
                }
            }
            bool applied_stitch_info = false;
            for (size_t k = 3; k < em->operands.size(); ++k) {
                const nvair::AirMetadata *ex = stitch_md_1based(mod, em->operands[k]);
                if (!ex || ex->kind != nvair::MdKind::Tuple || ex->operands.empty()) {
                    continue;
                }
                std::string tag;
                if (stitch_md_str(mod, ex->operands[0], tag) && tag == "air.stitching_info") {
                    apply_stitching_info_tuple(mod, *ex, *out_reflection);
                    applied_stitch_info = true;
                }
            }
            if (!applied_stitch_info) {
                for (const auto &md_node : mod.metadata) {
                    if (md_node.kind != nvair::MdKind::Tuple || md_node.operands.empty()) {
                        continue;
                    }
                    std::string tag;
                    if (stitch_md_str(mod, md_node.operands[0], tag) && tag == "air.stitching_info") {
                        apply_stitching_info_tuple(mod, md_node, *out_reflection);
                        break;
                    }
                }
            }
            return NVAIR_OK;
        }
    }
    return NVAIR_OK;
}
}
