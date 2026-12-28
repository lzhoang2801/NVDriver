//
// nvair_preflight.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_nir_bridge.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <cstdint>
#include <cstring>
#include <string>

#include "compiler/nir/nir.h"
#include "nouveau/headers/nvidia/classes/clc3c0.h"
#include "nouveau/headers/nvidia/classes/clc597.h"
#include "nouveau/headers/nvidia/classes/clc5c0.h"
#include "nouveau/headers/nvidia/classes/clc6c0.h"
#include "nouveau/headers/nvidia/classes/clcbc0.h"
#include "nouveau/headers/nvidia/classes/clcdc0.h"

#include "nouveau/compiler/nak_private.h"

namespace nvair {

static constexpr uint32_t kCrsAlignMask = 512u - 1;
static constexpr uint32_t kLocalSizeMask = (1u << 24) - 1;
static constexpr uint32_t kGsVertexLimit = (1u << 12) - 1;
static constexpr uint64_t kProgramAlignMask = 256u - 1;
static constexpr uint32_t kSmemAlignMask = 256u - 1;
static constexpr uint64_t kCbufAddressAlignMask = 64u - 1;
static constexpr uint32_t kCbufSizeAlignMask = 16u - 1;
static constexpr uint32_t kSlmAlignMask = 16u - 1;

static bool is_valid_bit_size(unsigned bits) {
    return bits == 1u || bits == 8u || bits == 16u || bits == 32u || bits == 64u;
}

static bool is_valid_nir_stage(mesa_shader_stage stage) {
    switch (stage) {
    case MESA_SHADER_VERTEX:
    case MESA_SHADER_TESS_CTRL:
    case MESA_SHADER_TESS_EVAL:
    case MESA_SHADER_FRAGMENT:
    case MESA_SHADER_COMPUTE:
    case MESA_SHADER_TASK:
    case MESA_SHADER_MESH:
    case MESA_SHADER_GEOMETRY:
        return true;
    default:
        return false;
    }
}

static bool is_supported_atomic_op(nir_atomic_op op) {
    switch (op) {
    case nir_atomic_op_iadd:
    case nir_atomic_op_imin:
    case nir_atomic_op_umin:
    case nir_atomic_op_imax:
    case nir_atomic_op_umax:
    case nir_atomic_op_iand:
    case nir_atomic_op_ior:
    case nir_atomic_op_ixor:
    case nir_atomic_op_xchg:
    case nir_atomic_op_fadd:
    case nir_atomic_op_fmin:
    case nir_atomic_op_fmax:
    case nir_atomic_op_cmpxchg:
        return true;
    default:
        return false;
    }
}

static bool is_supported_texop(nir_texop op) {
    switch (op) {
    case nir_texop_tex:
    case nir_texop_txb:
    case nir_texop_txl:
    case nir_texop_txd:
    case nir_texop_txf:
    case nir_texop_txf_ms:
    case nir_texop_txs:
    case nir_texop_lod:
    case nir_texop_tg4:
    case nir_texop_query_levels:
    case nir_texop_texture_samples:
    case nir_texop_hdr_dim_nv:
    case nir_texop_sample_pos_nv:
    case nir_texop_tex_type_nv:
        return true;
    default:
        return false;
    }
}

static bool is_supported_sampler_dim(enum glsl_sampler_dim dim) {
    switch (dim) {
    case GLSL_SAMPLER_DIM_1D:
    case GLSL_SAMPLER_DIM_2D:
    case GLSL_SAMPLER_DIM_3D:
    case GLSL_SAMPLER_DIM_CUBE:
    case GLSL_SAMPLER_DIM_BUF:
    case GLSL_SAMPLER_DIM_MS:
        return true;
    default:
        return false;
    }
}

static bool validate_atomic_intrinsic(const nir_intrinsic_instr *intrin,
                                      const nir_shader *nir,
                                      uint8_t sm,
                                      bool is_shared,
                                      bool is_swap,
                                      bool is_nv_lowered,
                                      std::string &out_err) {
    const nir_atomic_op aop = nir_intrinsic_atomic_op(intrin);
    if (!is_supported_atomic_op(aop)) {
        out_err = "NAK pre-flight: unsupported NIR atomic op";
        return false;
    }
    if (is_swap && aop != nir_atomic_op_cmpxchg) {
        out_err = "NAK pre-flight: atomic_swap requires cmpxchg op";
        return false;
    }
    if (!is_swap && aop == nir_atomic_op_cmpxchg) {
        out_err = "NAK pre-flight: non-swap atomic forbids cmpxchg op";
        return false;
    }
    if (is_shared) {
        const mesa_shader_stage stage = nir->info.stage;
        if (is_nv_lowered) {
            if (stage != MESA_SHADER_COMPUTE && stage != MESA_SHADER_KERNEL) {
                out_err = "NAK pre-flight: lowered shared_atomic_nv requires compute/kernel stage";
                return false;
            }
        } else if (stage != MESA_SHADER_COMPUTE &&
                   stage != MESA_SHADER_KERNEL &&
                   stage != MESA_SHADER_MESH &&
                   stage != MESA_SHADER_TASK) {
            out_err = "NAK pre-flight: shared atomic unsupported in vertex/fragment/geometry stages";
            return false;
        }
    }
    if (is_shared && (aop == nir_atomic_op_fmin || aop == nir_atomic_op_fmax)) {
        out_err = "NAK pre-flight: shared float min/max atomic unsupported by NAK";
        return false;
    }
    if (!is_shared && sm < 90u && (aop == nir_atomic_op_fmin || aop == nir_atomic_op_fmax)) {
        out_err = "NAK pre-flight: global float min/max atomic requires SM90+";
        return false;
    }
    const unsigned bits = intrin->def.bit_size;
    const unsigned comps = intrin->def.num_components;
    if (aop == nir_atomic_op_fadd || aop == nir_atomic_op_fmin || aop == nir_atomic_op_fmax) {
        const bool ok_float =
            (bits == 16u && comps == 2u) || (bits == 32u && comps == 1u) || (bits == 64u && comps == 1u);
        if (!ok_float) {
            out_err = "NAK pre-flight: invalid float atomic shape (16-bit scalar unsupported)";
            return false;
        }
    } else if (aop == nir_atomic_op_xchg) {
        const unsigned total_bits = bits * comps;
        if (total_bits != 32u && total_bits != 64u) {
            out_err = "NAK pre-flight: invalid xchg atomic width";
            return false;
        }
    } else if (comps != 1u || (bits != 32u && bits != 64u)) {
        out_err = "NAK pre-flight: invalid integer atomic shape";
        return false;
    }
    return true;
}

static bool validate_def_shape(const nir_def *def, std::string &out_err) {
    if (!def) {
        return true;
    }
    if (!is_valid_bit_size(def->bit_size) ||
        def->num_components == 0u ||
        def->num_components > NIR_MAX_VEC_COMPONENTS) {
        out_err = "NAK pre-flight: invalid SSA def bit size or component count";
        return false;
    }
    return true;
}

static bool validate_src_shape(const nir_src &src, std::string &out_err) {
    if (!src.ssa) {
        out_err = "NAK pre-flight: null SSA source";
        return false;
    }
    return validate_def_shape(src.ssa, out_err);
}

static bool validate_alu_instr(const nir_alu_instr *alu, std::string &out_err) {
    if (alu->op >= nir_num_opcodes) {
        out_err = "NAK pre-flight: invalid ALU opcode";
        return false;
    }
    if (!validate_def_shape(&alu->def, out_err)) {
        return false;
    }
    const nir_op_info &op_info = nir_op_infos[alu->op];
    if (nir_alu_type_get_base_type(op_info.output_type) == nir_type_float) {
        const unsigned bits = alu->def.bit_size;
        if (bits != 16u && bits != 32u && bits != 64u) {
            out_err = "NAK pre-flight: unsupported float ALU destination bit size";
            return false;
        }
    }
    const bool word_op = alu->op == nir_op_prmt_nv || alu->op == nir_op_shfr || alu->op == nir_op_urol;
    const unsigned nsrcs = op_info.num_inputs;
    for (unsigned i = 0u; i < nsrcs; ++i) {
        if (!validate_src_shape(alu->src[i].src, out_err)) {
            return false;
        }
        if (word_op && (alu->def.bit_size != 32 || alu->src[i].src.ssa->bit_size != 32)) {
            out_err = "NAK pre-flight: expected 32-bit permute or funnel operands";
            return false;
        }
        if (nir_alu_type_get_base_type(op_info.input_types[i]) == nir_type_float) {
            const unsigned sbits = alu->src[i].src.ssa->bit_size;
            if (sbits != 16u && sbits != 32u && sbits != 64u) {
                out_err = "NAK pre-flight: unsupported float ALU source bit size";
                return false;
            }
        }
    }
    if (alu->op == nir_op_iadd || alu->op == nir_op_iadd3 || alu->op == nir_op_lea_nv) {
        const unsigned bits = alu->def.bit_size;
        if (bits != 8u && bits != 16u && bits != 32u && bits != 64u) {
            out_err = "NAK pre-flight: unsupported bit size for integer add/lea";
            return false;
        }
    }
    return true;
}

static bool validate_intrinsic_instr(const nir_intrinsic_instr *intrin,
                                     const nir_shader *nir,
                                     const struct nv_device_info *dev,
                                     bool post_lower,
                                     std::string &out_err,
                                     uint8_t matrix_k,
                                     bool *requires_matrix) {
    const nir_intrinsic_info &info = nir_intrinsic_infos[intrin->intrinsic];
    if (info.has_dest && !validate_def_shape(&intrin->def, out_err)) {
        return false;
    }
    for (unsigned i = 0u; i < info.num_srcs; ++i) {
        if (!validate_src_shape(intrin->src[i], out_err)) {
            return false;
        }
    }

    if (nir_intrinsic_has_offset_shift_nv(intrin)) {
        constexpr unsigned wordShift = std::countr_zero(sizeof(uint32_t));
        constexpr unsigned vectorShift = std::countr_zero(sizeof(uint32_t) * 4);
        const unsigned shift = nir_intrinsic_offset_shift_nv(intrin);
        if (shift && (shift < wordShift || shift > vectorShift)) {
            out_err = "NAK pre-flight: invalid shared memory offset shift";
            return false;
        }
    }
    if (post_lower &&
        (nir->info.stage == MESA_SHADER_TASK || nir->info.stage == MESA_SHADER_MESH) &&
        (intrin->intrinsic == nir_intrinsic_store_shared || intrin->intrinsic == nir_intrinsic_store_task_payload)) {
        // ISBE stores require complete, aligned words. Partial writes cannot use shared-memory atomics here.
        const unsigned bytes = intrin->src[0].ssa->bit_size / 8u;
        const unsigned mask = nir_intrinsic_write_mask(intrin);
        const unsigned align = nir_intrinsic_align_mul(intrin);
        const unsigned offset = nir_intrinsic_align_offset(intrin);
        for (unsigned i = 0; i < intrin->num_components;) {
            if (!(mask & (1u << i))) {
                ++i;
                continue;
            }
            const unsigned start = i;
            do {
                ++i;
            } while (i < intrin->num_components && (mask & (1u << i)));
            if (!bytes || align < 4u || (offset + start * bytes) % 4u || (i - start) * bytes % 4u) {
                out_err = "NAK pre-flight: mesh shared stores require aligned 32-bit words";
                return false;
            }
        }
    }

    switch (intrin->intrinsic) {
    case nir_intrinsic_load_global_nv:
    case nir_intrinsic_store_global_nv:
    case nir_intrinsic_load_shared_nv:
    case nir_intrinsic_store_shared_nv:
    case nir_intrinsic_load_scratch_nv:
    case nir_intrinsic_store_scratch_nv: {
        const bool global =
            intrin->intrinsic == nir_intrinsic_load_global_nv || intrin->intrinsic == nir_intrinsic_store_global_nv;
        const unsigned addrBits = nir_alu_type_get_type_size(global ? nir_type_uint64 : nir_type_uint32);
        const auto *addr = &intrin->src[info.has_dest ? 0 : 1];
        for (unsigned i = 0; i < 2; ++i) {
            if (addr[i].ssa->num_components != 1 || addr[i].ssa->bit_size != addrBits) {
                out_err = "NAK pre-flight: invalid lowered memory address";
                return false;
            }
        }
        if (intrin->intrinsic == nir_intrinsic_load_global_nv &&
            (intrin->src[2].ssa->num_components != 1 || intrin->src[2].ssa->bit_size != 1)) {
            out_err = "NAK pre-flight: expected scalar global load predicate";
            return false;
        }
        const auto *value = info.has_dest ? &intrin->def : intrin->src[0].ssa;
        const unsigned bytes = value->num_components * (value->bit_size / CHAR_BIT);
        const unsigned mul = nir_intrinsic_align_mul(intrin);
        const unsigned offset = nir_intrinsic_align_offset(intrin);
        if (!std::has_single_bit(bytes) ||
            bytes > sizeof(uint32_t) * 4u ||
            !std::has_single_bit(mul) ||
            offset >= mul ||
            mul < bytes ||
            offset % bytes ||
            nir_intrinsic_base(intrin) % bytes) {
            out_err = "NAK pre-flight: invalid lowered memory width or alignment";
            return false;
        }
        return true;
    }
    case nir_intrinsic_ddx_coarse:
    case nir_intrinsic_ddy_coarse:
        out_err = "NAK pre-flight: coarse derivatives are unsupported";
        return false;
    case nir_intrinsic_ddx:
    case nir_intrinsic_ddy:
    case nir_intrinsic_ddx_fine:
    case nir_intrinsic_ddy_fine:
        if (intrin->def.bit_size != nir_alu_type_get_type_size(nir_type_float32) ||
            intrin->src[0].ssa->bit_size != intrin->def.bit_size ||
            intrin->src[0].ssa->num_components != intrin->def.num_components ||
            (post_lower && intrin->def.num_components != 1)) {
            out_err = "NAK pre-flight: invalid derivative width or shape";
            return false;
        }
        return true;
    case nir_intrinsic_barrier: {
        const auto exec = nir_intrinsic_execution_scope(intrin);
        const auto mem = nir_intrinsic_memory_scope(intrin);
        if ((exec > SCOPE_SUBGROUP &&
             (exec != SCOPE_WORKGROUP || !mesa_shader_stage_uses_workgroup(nir->info.stage))) ||
            mem == SCOPE_SHADER_CALL ||
            mem > SCOPE_DEVICE) {
            out_err = "NAK pre-flight: unsupported barrier scope or stage";
            return false;
        }
        if (mem == SCOPE_NONE && (nir_intrinsic_memory_modes(intrin) & nir_var_mem_shared)) {
            out_err = "NAK pre-flight: shared memory barrier without memory scope";
            return false;
        }
        return true;
    }
    case nir_intrinsic_shared_atomic:
        return validate_atomic_intrinsic(intrin, nir, dev->sm, true, false, false, out_err);
    case nir_intrinsic_shared_atomic_nv:
        return validate_atomic_intrinsic(intrin, nir, dev->sm, true, false, true, out_err);
    case nir_intrinsic_shared_atomic_swap:
        return validate_atomic_intrinsic(intrin, nir, dev->sm, true, true, false, out_err);
    case nir_intrinsic_shared_atomic_swap_nv:
        return validate_atomic_intrinsic(intrin, nir, dev->sm, true, true, true, out_err);
    case nir_intrinsic_global_atomic:
    case nir_intrinsic_global_atomic_nv:
    case nir_intrinsic_ssbo_atomic:
        return validate_atomic_intrinsic(intrin, nir, dev->sm, false, false, false, out_err);
    case nir_intrinsic_global_atomic_swap:
    case nir_intrinsic_global_atomic_swap_nv:
    case nir_intrinsic_ssbo_atomic_swap:
        return validate_atomic_intrinsic(intrin, nir, dev->sm, false, true, false, out_err);

    case nir_intrinsic_bindless_image_atomic:
    case nir_intrinsic_bindless_image_atomic_swap:
    case nir_intrinsic_bindless_image_load:
    case nir_intrinsic_bindless_image_sparse_load:
    case nir_intrinsic_bindless_image_store: {
        const auto dim = nir_intrinsic_image_dim(intrin);
        if (!is_supported_sampler_dim(dim) ||
            (post_lower && dim == GLSL_SAMPLER_DIM_MS) ||
            ((dim == GLSL_SAMPLER_DIM_3D || dim == GLSL_SAMPLER_DIM_BUF) && nir_intrinsic_image_array(intrin))) {
            out_err = "NAK pre-flight: unsupported bindless image dimension";
            return false;
        }
        auto shape = [&](unsigned source, unsigned components, unsigned bits) {
            const auto *v = intrin->src[source].ssa;
            return v->bit_size == bits && v->num_components == components;
        };
        if (!shape(0, 1, 32) || !shape(1, 4, 32) || !shape(2, 1, 32)) {
            out_err = "NAK pre-flight: invalid bindless image address";
            return false;
        }
        const unsigned count = intrin->num_components;
        const bool swap = intrin->intrinsic == nir_intrinsic_bindless_image_atomic_swap;
        if (swap || intrin->intrinsic == nir_intrinsic_bindless_image_atomic) {
            const unsigned bits = intrin->def.bit_size;
            if (count != intrin->def.num_components || !shape(3, count, bits) || (swap && !shape(4, count, bits))) {
                out_err = "NAK pre-flight: invalid bindless atomic operands";
                return false;
            }
            return validate_atomic_intrinsic(intrin, nir, dev->sm, false, swap, false, out_err);
        }
        const bool store = intrin->intrinsic == nir_intrinsic_bindless_image_store;
        const unsigned channels = count - (intrin->intrinsic == nir_intrinsic_bindless_image_sparse_load);
        const unsigned lod = store ? 4 : 3;
        if ((channels != 1 && channels != 2 && channels != 4) ||
            (store ? !shape(3, count, 32) : intrin->def.bit_size != 32 || intrin->def.num_components != count) ||
            !shape(lod, 1, 32) ||
            !nir_src_is_zero(intrin->src[lod])) {
            out_err = "NAK pre-flight: invalid bindless image data or LOD";
            return false;
        }
        return true;
    }

    case nir_intrinsic_cmat_load_shared_nv:
    case nir_intrinsic_cmat_mov_transpose_nv:
    case nir_intrinsic_cmat_muladd_nv: {
        if (!matrix_k) {
            out_err = "NAK pre-flight: matrix instructions disabled on this target";
            return false;
        }
        if (requires_matrix)
            *requires_matrix = true;
        if (intrin->intrinsic == nir_intrinsic_cmat_mov_transpose_nv)
            return true;
        if (intrin->intrinsic == nir_intrinsic_cmat_load_shared_nv) {
            const unsigned count = nir_intrinsic_num_matrices(intrin);
            if (count != 1u && count != 2u && count != 4u) {
                out_err = "NAK pre-flight: invalid LDSM matrix count";
                return false;
            }
            return true;
        }
        const uint32_t raw_flags = nir_intrinsic_flags(intrin);
        nak_nir_cmat_mul_add_flags flags {};
        static_assert(sizeof(flags) == sizeof(raw_flags));
        std::memcpy(&flags, &raw_flags, sizeof(flags));
        const auto cmat_type = flags.cmat_type;
        const auto a_type = flags.a_type;
        const auto b_type = flags.b_type;
        const bool sat = flags.sat;
        if (cmat_type == NAK_CMAT_TYPE_M16N8K16_INT ||
            cmat_type == NAK_CMAT_TYPE_M16N8K32_INT ||
            cmat_type == NAK_CMAT_TYPE_M16N8K16_FLOAT) {
            if (matrix_k < 16u) {
                out_err = "NAK pre-flight: unsupported cooperative matrix layout on this target";
                return false;
            }
        }
        if (cmat_type == NAK_CMAT_TYPE_M16N8K8_FLOAT || cmat_type == NAK_CMAT_TYPE_M16N8K16_FLOAT) {
            const unsigned dst_bits = intrin->def.bit_size;
            if (a_type != GLSL_TYPE_FLOAT16 ||
                b_type != GLSL_TYPE_FLOAT16 ||
                sat ||
                (dst_bits != 16u && dst_bits != 32u)) {
                out_err = "NAK pre-flight: invalid HMMA operand/result types";
                return false;
            }
        } else if (cmat_type == NAK_CMAT_TYPE_M8N8K16_INT ||
                   cmat_type == NAK_CMAT_TYPE_M16N8K16_INT ||
                   cmat_type == NAK_CMAT_TYPE_M16N8K32_INT) {
            const bool a_i8 = (a_type == GLSL_TYPE_INT8 || a_type == GLSL_TYPE_UINT8);
            const bool b_i8 = (b_type == GLSL_TYPE_INT8 || b_type == GLSL_TYPE_UINT8);
            if (!a_i8 || !b_i8) {
                out_err = "NAK pre-flight: invalid IMMA operand types";
                return false;
            }
        } else {
            out_err = "NAK pre-flight: unsupported cmat_muladd_nv layout";
            return false;
        }
        return true;
    }

    case nir_intrinsic_cmat_construct:
    case nir_intrinsic_cmat_load:
    case nir_intrinsic_cmat_store:
    case nir_intrinsic_cmat_length:
    case nir_intrinsic_cmat_muladd:
    case nir_intrinsic_cmat_unary_op:
    case nir_intrinsic_cmat_binary_op:
    case nir_intrinsic_cmat_scalar_op:
    case nir_intrinsic_cmat_bitcast:
    case nir_intrinsic_cmat_extract:
    case nir_intrinsic_cmat_insert:
    case nir_intrinsic_cmat_copy:
    case nir_intrinsic_cmat_convert:
        if (matrix_k < 16u || post_lower) {
            out_err = "NAK pre-flight: high-level cooperative matrix requires SM80+ and pre-lowering";
            return false;
        }
        return true;

    case nir_intrinsic_demote:
    case nir_intrinsic_demote_if:
    case nir_intrinsic_terminate:
    case nir_intrinsic_terminate_if:
        if (nir->info.stage != MESA_SHADER_FRAGMENT) {
            out_err = "NAK pre-flight: fragment kill/demote invalid outside fragment stage";
            return false;
        }
        return true;

    case nir_intrinsic_load_task_payload:
    case nir_intrinsic_store_task_payload:
    case nir_intrinsic_task_payload_atomic:
    case nir_intrinsic_task_payload_atomic_swap:
        if (post_lower && nir->info.stage == MESA_SHADER_TASK) {
            out_err = "NAK pre-flight: unlowered task payload access in task stage";
            return false;
        }
        return true;

    case nir_intrinsic_load_deref:
    case nir_intrinsic_store_deref:
    case nir_intrinsic_copy_deref:
        if (post_lower) {
            const nir_deref_instr *deref = nir_src_as_deref(intrin->src[0]);
            if (deref &&
                (deref->modes & (nir_var_shader_in | nir_var_shader_out | nir_var_mem_shared | nir_var_mem_global))) {
                out_err = "NAK pre-flight: unlowered I/O or memory deref after lowering";
                return false;
            }
        }
        return true;

    case nir_intrinsic_store_output: {
        if (nir->info.stage == MESA_SHADER_FRAGMENT) {
            const nir_io_semantics sem = nir_intrinsic_io_semantics(intrin);
            if (sem.location == FRAG_RESULT_DEPTH || sem.location == FRAG_RESULT_SAMPLE_MASK) {
                if (sem.dual_source_blend_index != 0u) {
                    out_err = "NAK pre-flight: depth/sample_mask output forbids dual-source blend index";
                    return false;
                }
            } else if (sem.location >= FRAG_RESULT_DATA0 && sem.location < FRAG_RESULT_DATA0 + 8) {
                const uint32_t rt = sem.location - FRAG_RESULT_DATA0;
                if (sem.dual_source_blend_index >= 2u || rt + sem.dual_source_blend_index >= 8u) {
                    out_err = "NAK pre-flight: fragment color output or dual-source blend index out of range";
                    return false;
                }
            } else {
                out_err = "NAK pre-flight: invalid fragment output location";
                return false;
            }
        }
        return true;
    }

    case nir_intrinsic_trace_ray:
    case nir_intrinsic_execute_callable:
    case nir_intrinsic_report_ray_intersection:
    case nir_intrinsic_accept_ray_intersection:
    case nir_intrinsic_ignore_ray_intersection:
    case nir_intrinsic_terminate_ray:
    case nir_intrinsic_load_ray_launch_id:
    case nir_intrinsic_load_ray_launch_size:
        out_err = "NAK pre-flight: ray tracing intrinsics unsupported";
        return false;

    default:
        if (nir_intrinsic_is_ray_query(intrin->intrinsic)) {
            out_err = "NAK pre-flight: unlowered ray query intrinsic";
            return false;
        }
        return true;
    }
}

static bool validate_tex_instr(const nir_tex_instr *tex, const nir_shader *nir, std::string &out_err) {
    if (!validate_def_shape(&tex->def, out_err)) {
        return false;
    }
    if (tex->is_sparse) {
        out_err = "NAK pre-flight: sparse textures are unsupported";
        return false;
    }
    if (!is_supported_texop(tex->op)) {
        out_err = "NAK pre-flight: unsupported NIR texture op";
        return false;
    }
    if (!is_supported_sampler_dim(tex->sampler_dim)) {
        out_err = "NAK pre-flight: unsupported NIR texture sampler_dim";
        return false;
    }
    if (tex->sampler_dim == GLSL_SAMPLER_DIM_3D && tex->is_array) {
        out_err = "NAK pre-flight: arrayed 3D texture unsupported by NAK";
        return false;
    }
    if (tex->coord_components > 4u) {
        out_err = "NAK pre-flight: invalid texture coord_components";
        return false;
    }
    if (tex->op == nir_texop_lod) {
        if (nir->info.stage != MESA_SHADER_FRAGMENT) {
            out_err = "NAK pre-flight: nir_texop_lod requires fragment stage";
            return false;
        }
        for (unsigned i = 0u; i < tex->num_srcs; ++i) {
            const nir_tex_src_type st = tex->src[i].src_type;
            if (st == nir_tex_src_lod ||
                st == nir_tex_src_bias ||
                st == nir_tex_src_min_lod ||
                st == nir_tex_src_offset) {
                out_err = "NAK pre-flight: nir_texop_lod forbids explicit lod/bias/min_lod/offset";
                return false;
            }
        }
    }
    for (unsigned i = 0u; i < tex->num_srcs; ++i) {
        if (!validate_src_shape(tex->src[i].src, out_err)) {
            return false;
        }
    }
    return true;
}

NVAirStatus nvair_validate_nir_for_nak(const nir_shader *nir,
                                       const struct nv_device_info *dev,
                                       bool post_lower,
                                       std::string &out_err,
                                       uint8_t matrix_k,
                                       bool *requires_matrix) {
    if (!nir || !dev) {
        out_err = "NAK pre-flight: null NIR shader or device info";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    if (!nv_gpu_profile(dev->sm) || dev->cls_eng3d < TURING_A || dev->cls_compute < TURING_COMPUTE_A) {
        out_err = "NAK pre-flight: unsupported target SM or GPU classes";
        return NVAIR_ERR_UNSUPPORTED_SM;
    }
    if (!is_valid_nir_stage(nir->info.stage)) {
        out_err = "NAK pre-flight: unsupported shader stage";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    if ((nir->info.stage == MESA_SHADER_TESS_CTRL && nir->info.tess.tcs_vertices_out != 1) ||
        (nir->info.stage == MESA_SHADER_TESS_EVAL &&
         nir->info.tess._primitive_mode != TESS_PRIMITIVE_TRIANGLES &&
         nir->info.tess._primitive_mode != TESS_PRIMITIVE_QUADS)) {
        out_err = "Invalid tessellator stage configuration";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    if (post_lower && !nir->info.io_lowered) {
        out_err = "NAK pre-flight: post-lower validation requires io_lowered";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }

    const nir_function_impl *impl = nir_shader_get_entrypoint(const_cast<nir_shader *>(nir));
    if (!impl || exec_list_is_empty(&impl->body)) {
        out_err = "NAK pre-flight: empty shader entrypoint";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }

    // NAK stores CTA shared memory size as u16 in from_nir.rs and enforces per-SM CTA limits.
    const uint32_t sm_max_smem = static_cast<uint32_t>(dev->max_smem_per_wg_kB) * 1024u;
    const uint32_t max_smem = std::min<uint32_t>(UINT16_MAX, sm_max_smem);
    if (nir->info.shared_size > max_smem) {
        out_err = "NAK pre-flight: shared memory size exceeds target SM/u16 limit";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    if (nir->info.task_payload_size > UINT16_MAX) {
        out_err = "NAK pre-flight: task payload size exceeds u16 limit";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    if (nir->scratch_size > kLocalSizeMask - kSlmAlignMask) {
        out_err = "NAK pre-flight: scratch size exceeds safe bound";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }

    if (nir->info.clip_distance_array_size > 8u ||
        nir->info.cull_distance_array_size > 8u ||
        static_cast<uint32_t>(nir->info.clip_distance_array_size) +
                static_cast<uint32_t>(nir->info.cull_distance_array_size) >
            8u) {
        out_err = "NAK pre-flight: clip + cull distance count exceeds 8 planes";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }

    if ((nir->info.stage == MESA_SHADER_COMPUTE ||
         nir->info.stage == MESA_SHADER_TASK ||
         nir->info.stage == MESA_SHADER_MESH) &&
        !nir->info.workgroup_size_variable) {
        const uint32_t wx = nir->info.workgroup_size[0];
        const uint32_t wy = nir->info.workgroup_size[1];
        const uint32_t wz = nir->info.workgroup_size[2];
        if (!nvair_workgroup_threads(wx, wy, wz)) {
            out_err = "NAK pre-flight: invalid fixed workgroup size";
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
    }

    nir_foreach_block(blk, const_cast<nir_function_impl *>(impl)) {
        nir_foreach_instr(instr, blk) {
            switch (instr->type) {
            case nir_instr_type_alu:
                if (!validate_alu_instr(nir_instr_as_alu(instr), out_err)) {
                    return NVAIR_ERR_UNSUPPORTED_IR;
                }
                break;
            case nir_instr_type_intrinsic:
                if (!validate_intrinsic_instr(
                        nir_instr_as_intrinsic(instr), nir, dev, post_lower, out_err, matrix_k, requires_matrix)) {
                    return NVAIR_ERR_UNSUPPORTED_IR;
                }
                break;
            case nir_instr_type_tex:
                if (!validate_tex_instr(nir_instr_as_tex(instr), nir, out_err)) {
                    return NVAIR_ERR_UNSUPPORTED_IR;
                }
                break;
            case nir_instr_type_load_const: {
                const nir_load_const_instr *lc = nir_instr_as_load_const(instr);
                if (!validate_def_shape(&lc->def, out_err)) {
                    return NVAIR_ERR_UNSUPPORTED_IR;
                }
                break;
            }
            case nir_instr_type_undef: {
                const nir_undef_instr *u = nir_instr_as_undef(instr);
                if (!validate_def_shape(&u->def, out_err)) {
                    return NVAIR_ERR_UNSUPPORTED_IR;
                }
                break;
            }
            case nir_instr_type_phi: {
                const nir_phi_instr *phi = nir_instr_as_phi(instr);
                if (!validate_def_shape(&phi->def, out_err)) {
                    return NVAIR_ERR_UNSUPPORTED_IR;
                }
                nir_foreach_phi_src(psrc, const_cast<nir_phi_instr *>(phi)) {
                    if (!validate_src_shape(psrc->src, out_err)) {
                        return NVAIR_ERR_UNSUPPORTED_IR;
                    }
                }
                break;
            }
            case nir_instr_type_deref:
            case nir_instr_type_jump:
                break;
            case nir_instr_type_call:
            default:
                out_err = "NAK pre-flight: unlowered or unsupported NIR instruction type";
                return NVAIR_ERR_UNSUPPORTED_IR;
            }
        }
    }

    return NVAIR_OK;
}

NVAirStatus nvair_validate_sph_for_nak(const struct nv_device_info *dev, const nir_shader *nir, std::string &out_err) {
    if (!dev || !nir) {
        out_err = "NAK SPH pre-flight: null device or shader";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    if (!nv_gpu_profile(dev->sm) || dev->cls_eng3d < TURING_A) {
        out_err = "NAK SPH pre-flight: unsupported target SM";
        return NVAIR_ERR_UNSUPPORTED_SM;
    }
    if (nir->info.stage == MESA_SHADER_COMPUTE || !is_valid_nir_stage(nir->info.stage)) {
        out_err = "NAK SPH pre-flight: invalid graphics stage for SPH";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    if (nir->scratch_size > kLocalSizeMask - kSlmAlignMask) {
        out_err = "NAK SPH pre-flight: scratch size exceeds 24-bit SPH SLM field";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    if (nir->info.clip_distance_array_size > 8u ||
        nir->info.cull_distance_array_size > 8u ||
        static_cast<uint32_t>(nir->info.clip_distance_array_size) +
                static_cast<uint32_t>(nir->info.cull_distance_array_size) >
            8u) {
        out_err = "NAK SPH pre-flight: clip/cull distance mask overflows 8 bits";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }

    const uint32_t max_smem = std::min<uint32_t>(UINT16_MAX, static_cast<uint32_t>(dev->max_smem_per_wg_kB) * 1024u);
    if (nir->info.stage == MESA_SHADER_MESH) {
        const enum mesa_prim ptype = nir->info.mesh.primitive_type;
        if (ptype != MESA_PRIM_POINTS && ptype != MESA_PRIM_LINES && ptype != MESA_PRIM_TRIANGLES) {
            out_err = "NAK SPH pre-flight: invalid mesh output primitive topology";
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
        if (nir->info.mesh.max_vertices_out == 0u ||
            nir->info.mesh.max_vertices_out > 256u ||
            nir->info.mesh.max_primitives_out == 0u ||
            nir->info.mesh.max_primitives_out > 512u) {
            out_err = "NAK SPH pre-flight: mesh max_vertices/max_primitives out of hardware bounds";
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
        if (nir->info.shared_size > max_smem) {
            out_err = "NAK SPH pre-flight: mesh shared memory exceeds hardware/u16 bound";
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
    } else if (nir->info.stage == MESA_SHADER_TASK) {
        if (nir->info.task_payload_size > UINT16_MAX || nir->info.shared_size > max_smem) {
            out_err = "NAK SPH pre-flight: task payload or shared memory exceeds u16/SM bound";
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
    } else if (nir->info.stage == MESA_SHADER_GEOMETRY) {
        const enum mesa_prim ptype = nir->info.gs.output_primitive;
        if (ptype != MESA_PRIM_POINTS && ptype != MESA_PRIM_LINE_STRIP && ptype != MESA_PRIM_TRIANGLE_STRIP) {
            out_err = "NAK SPH pre-flight: invalid GS output topology";
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
        if (nir->info.gs.vertices_out > kGsVertexLimit) {
            out_err = "NAK SPH pre-flight: GS max_output_vertex_count exceeds 12-bit SPH field";
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
    }

    const nir_function_impl *impl = nir_shader_get_entrypoint(const_cast<nir_shader *>(nir));
    if (impl) {
        nir_foreach_block(blk, const_cast<nir_function_impl *>(impl)) {
            nir_foreach_instr(instr, blk) {
                if (instr->type != nir_instr_type_intrinsic) {
                    continue;
                }
                nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
                const bool input = nir_is_input_load(intrin);
                const bool load = input || nir_is_output_load(intrin);
                if (!load &&
                    intrin->intrinsic != nir_intrinsic_store_output &&
                    intrin->intrinsic != nir_intrinsic_store_per_vertex_output &&
                    intrin->intrinsic != nir_intrinsic_store_per_primitive_output &&
                    intrin->intrinsic != nir_intrinsic_store_per_view_output)
                    continue;

                if (load && !input && nir_intrinsic_io_semantics(intrin).fb_fetch_output) {
                    out_err = "NAK SPH pre-flight: framebuffer fetch is unsupported";
                    return NVAIR_ERR_UNSUPPORTED_IR;
                }
                const nir_def *value = load ? &intrin->def : intrin->src[0].ssa;
                if (!value || value->bit_size != nir_alu_type_get_type_size(nir_type_uint32)) {
                    out_err = input ? "NAK SPH pre-flight: stage input must use 32-bit components"
                                    : "NAK SPH pre-flight: stage output must use 32-bit components";
                    return NVAIR_ERR_UNSUPPORTED_IR;
                }
                // Interpolation deltas return three coefficients for one input component.
                const unsigned count =
                    intrin->intrinsic == nir_intrinsic_load_fs_input_interp_deltas ? 1u : value->num_components;
                if (nir_intrinsic_component(intrin) + count > glsl_get_vector_elements(glsl_vec4_type())) {
                    out_err = "NAK SPH pre-flight: I/O component range exceeds vec4 slot";
                    return NVAIR_ERR_UNSUPPORTED_IR;
                }
                const nir_io_semantics sem = nir_intrinsic_io_semantics(intrin);
                if (nir->info.stage == MESA_SHADER_TESS_CTRL) {
                    const bool valid = input ? sem.location == VARYING_SLOT_VAR0
                                             : sem.location == VARYING_SLOT_PATCH0 ||
                                                   sem.location == VARYING_SLOT_TESS_LEVEL_OUTER ||
                                                   sem.location == VARYING_SLOT_TESS_LEVEL_INNER;
                    if (!valid) {
                        out_err = "Invalid tessellation control attribute";
                        return NVAIR_ERR_UNSUPPORTED_IR;
                    }
                    continue;
                }
                if (sem.location == VARYING_SLOT_PATCH0 && input && nir->info.stage == MESA_SHADER_TESS_EVAL)
                    continue;
                if (input) {
                    if (nir->info.stage == MESA_SHADER_VERTEX) {
                        if (sem.location >= VERT_ATTRIB_GENERIC0 && (sem.location - VERT_ATTRIB_GENERIC0) >= 32u) {
                            out_err = "NAK SPH pre-flight: vertex generic input attribute out of 32-slot range";
                            return NVAIR_ERR_UNSUPPORTED_IR;
                        }
                    } else if (sem.location >= VARYING_SLOT_VAR0 && (sem.location - VARYING_SLOT_VAR0) >= 32u) {
                        out_err = "NAK SPH pre-flight: generic varying input out of 32-slot SPH range";
                        return NVAIR_ERR_UNSUPPORTED_IR;
                    }
                } else {
                    if (nir->info.stage == MESA_SHADER_FRAGMENT) {
                        if (sem.location == FRAG_RESULT_DEPTH || sem.location == FRAG_RESULT_SAMPLE_MASK) {
                            if (sem.dual_source_blend_index != 0u) {
                                out_err = "NAK SPH pre-flight: invalid dual-source blend on depth/sample_mask";
                                return NVAIR_ERR_UNSUPPORTED_IR;
                            }
                        } else if (sem.location >= FRAG_RESULT_DATA0 && sem.location < FRAG_RESULT_DATA0 + 8) {
                            const uint32_t rt = sem.location - FRAG_RESULT_DATA0;
                            if (sem.dual_source_blend_index >= 2u || rt + sem.dual_source_blend_index >= 8u) {
                                out_err = "NAK SPH pre-flight: fragment color target exceeds 8-RT SPH omap";
                                return NVAIR_ERR_UNSUPPORTED_IR;
                            }
                        } else {
                            out_err = "NAK SPH pre-flight: invalid fragment output target";
                            return NVAIR_ERR_UNSUPPORTED_IR;
                        }
                    } else if (sem.location >= VARYING_SLOT_VAR0 && (sem.location - VARYING_SLOT_VAR0) >= 32u) {
                        out_err = "NAK SPH pre-flight: generic output attribute out of 32-slot SPH range";
                        return NVAIR_ERR_UNSUPPORTED_IR;
                    }
                }
            }
        }
    }
    return NVAIR_OK;
}

NVAirStatus nvair_validate_qmd_for_nak(const struct nv_device_info *dev,
                                       const struct nak_shader_info *info,
                                       const struct nak_qmd_info *qmd_info,
                                       size_t qmd_size,
                                       std::string &out_err) {
    if (!dev || !info || !qmd_info) {
        out_err = "NAK QMD pre-flight: null argument";
        return NVAIR_ERR_INVALID_ARG;
    }
    if (!nv_gpu_profile(dev->sm) || dev->cls_compute < TURING_COMPUTE_A) {
        out_err = "NAK QMD pre-flight: unsupported compute class or SM";
        return NVAIR_ERR_UNSUPPORTED_SM;
    }
    if (info->stage != MESA_SHADER_COMPUTE) {
        out_err = "NAK QMD pre-flight: QMD requires compute shader";
        return NVAIR_ERR_INVALID_ARG;
    }
    const uint32_t expected_sz = nak_qmd_size_B(dev);
    if (qmd_size != expected_sz) {
        out_err = "NAK QMD pre-flight: QMD buffer size mismatch";
        return NVAIR_ERR_INVALID_ARG;
    }
    // Only Turing accepts a nonzero CRS allocation, rounded within a 24-bit field.
    if (dev->cls_compute >= AMPERE_COMPUTE_A && info->crs_size != 0u) {
        out_err = "NAK QMD pre-flight: non-zero crs_size on Ampere+ QMD";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    if (dev->cls_compute < AMPERE_COMPUTE_A) {
        if (info->crs_size > UINT32_MAX - kCrsAlignMask ||
            ((info->crs_size + kCrsAlignMask) & ~kCrsAlignMask) > kLocalSizeMask) {
            out_err = "NAK QMD pre-flight: crs_size exceeds 24-bit QMD field";
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
    }
    if (info->num_control_barriers > 31u) {
        out_err = "NAK QMD pre-flight: num_control_barriers exceeds 5-bit BARRIER_COUNT field";
        return NVAIR_ERR_INVALID_ARG;
    }
    // NAK rounds slm_size up to a 16-byte multiple before packing (including Blackwell SHIFTED4).
    const uint32_t max_slm_per_lane = nv_max_slm_per_lane(dev->cls_compute);
    if (info->slm_size > UINT32_MAX - kSlmAlignMask) {
        out_err = "NAK QMD pre-flight: slm_size overflows 16-byte alignment";
        return NVAIR_ERR_INVALID_ARG;
    }
    const uint32_t aligned_slm = (info->slm_size + kSlmAlignMask) & ~kSlmAlignMask;
    if (aligned_slm > max_slm_per_lane) {
        out_err = "NAK QMD pre-flight: aligned slm_size exceeds hardware limit";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    const uint32_t lx = info->cs.local_size[0];
    const uint32_t ly = info->cs.local_size[1];
    const uint32_t lz = info->cs.local_size[2];
    const uint32_t total_threads = nvair_workgroup_threads(lx, ly, lz);
    if (!total_threads) {
        out_err = "NAK QMD pre-flight: invalid local workgroup size";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    const uint32_t warps = (total_threads + 31u) / 32u;
    if (info->max_warps_per_sm < warps) {
        out_err = "NAK QMD pre-flight: max_warps_per_sm smaller than CTA warp count";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    if (qmd_info->global_size[0] == 0u || qmd_info->global_size[1] == 0u || qmd_info->global_size[2] == 0u) {
        out_err = "NAK QMD pre-flight: zero grid dimension";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    if (qmd_info->global_size[1] > UINT16_MAX || qmd_info->global_size[2] > UINT16_MAX) {
        out_err = "NAK QMD pre-flight: grid height/depth exceeds 16-bit QMD bitfield";
        return NVAIR_ERR_INVALID_ARG;
    }
    if (dev->sm_smem_size_count == 0u) {
        out_err = "NAK QMD pre-flight: empty SM shared memory config table";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    for (uint8_t i = 0u; i < dev->sm_smem_size_count; ++i) {
        if ((dev->sm_smem_sizes_kB[i] % 4u) != 0u) {
            out_err = "NAK QMD pre-flight: SM shared memory config entry not 4 KiB aligned";
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
    }
    const uint32_t max_smem = static_cast<uint32_t>(dev->max_smem_per_wg_kB) * 1024u;
    const uint32_t highest_hw_smem = static_cast<uint32_t>(dev->sm_smem_sizes_kB[dev->sm_smem_size_count - 1u]) * 1024u;
    const uint32_t rounded_smem = (qmd_info->smem_size + kSmemAlignMask) & ~kSmemAlignMask;
    if (qmd_info->smem_size > max_smem || rounded_smem < qmd_info->smem_size || rounded_smem > highest_hw_smem) {
        out_err = "NAK QMD pre-flight: shared memory exceeds target SM limit";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    // Both address fields span 49 bits on QMD 2.2/3.0 and 57 bits after the distinct shifts on QMD 5.0.
    constexpr uint64_t kQmdAddressLimit = UINT64_C(1) << 49;
    constexpr uint64_t kBlackwellAddressLimit = UINT64_C(1) << 57;
    const uint64_t limit = dev->cls_compute >= BLACKWELL_COMPUTE_A ? kBlackwellAddressLimit : kQmdAddressLimit;
    if (qmd_info->addr >= limit || (qmd_info->addr & kProgramAlignMask) != 0ull) {
        out_err = "NAK QMD pre-flight: invalid program address";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    if (qmd_info->num_cbufs > 8u) {
        out_err = "NAK QMD pre-flight: constant buffer count exceeds 8";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    const uint64_t cb_addr_align_mask = (dev->cls_compute >= HOPPER_COMPUTE_A) ? kCbufAddressAlignMask : 0ull;
    const uint32_t cb_size_align_mask = (dev->cls_compute >= VOLTA_COMPUTE_A) ? kCbufSizeAlignMask : 0u;
    for (uint32_t i = 0u; i < qmd_info->num_cbufs; ++i) {
        const auto &cb = qmd_info->cbufs[i];
        if (cb.size == 0u) {
            continue;
        }
        if (cb.index >= 8u ||
            cb.size > NV_HW_CBUF_MAX_BYTES ||
            cb.addr > limit - cb.size ||
            (cb.addr & cb_addr_align_mask) != 0ull ||
            (cb.size & cb_size_align_mask) != 0u) {
            out_err = "NAK QMD pre-flight: invalid constant buffer descriptor";
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
    }
    return NVAIR_OK;
}

}
