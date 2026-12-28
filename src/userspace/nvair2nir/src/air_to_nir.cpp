//
// air_to_nir.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_to_nir_internal.hpp"

#include <memory>

#include "compiler/nir/nir_range_analysis.h"

namespace nvair {

mesa_shader_stage map_stage(NVAirStage st) {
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

unsigned normalize_nir_components(unsigned n) {
    if (n <= 1)
        return 1;
    if (n <= 5)
        return n;
    if (n <= 8)
        return 8;
    return 16;
}

bool is_handle_pointer_type(const AirModule &mod, uint32_t ty_id) {
    if (ty_id >= mod.types.size()) {
        return false;
    }
    const AirType &t = mod.types[ty_id];
    if (t.kind == TypeKind::Pointer && t.elem_type < mod.types.size()) {
        const std::string &n = mod.types[t.elem_type].name;
        if (n.find("texture") != std::string::npos || n.find("sampler") != std::string::npos) {
            return true;
        }
    }
    return false;
}

unsigned scalar_bit_size(const AirModule &mod, uint32_t ty_id) {
    if (ty_id >= mod.types.size()) {
        return 32;
    }
    const AirType &t = mod.types[ty_id];
    switch (t.kind) {
    case TypeKind::Half:
    case TypeKind::BFloat:
        return 16;
    case TypeKind::Float:
        return 32;
    case TypeKind::Double:
        return 64;
    case TypeKind::Integer:
        if (t.bit_width <= 1)
            return 1;
        if (t.bit_width <= 8)
            return 8;
        if (t.bit_width <= 16)
            return 16;
        if (t.bit_width <= 32)
            return 32;
        return 64;
    case TypeKind::Pointer:
    case TypeKind::OpaquePointer:
        if (is_32bit_addrspace(t.addrspace) || is_handle_pointer_type(mod, ty_id)) {
            return 32;
        }
        return 64;
    case TypeKind::Vector:
        return scalar_bit_size(mod, t.elem_type);
    default:
        return 32;
    }
}

unsigned value_num_components(const AirModule &mod, uint32_t ty_id) {
    if (ty_id >= mod.types.size()) {
        return 1;
    }
    const AirType &t = mod.types[ty_id];
    if (t.kind == TypeKind::Vector) {
        // 8x8 simdgroup_matrix values (<64 x T>) distribute 2 elements per lane across 32-lane warps.
        if (t.num_elems == 64) {
            return 2;
        }
        return normalize_nir_components(static_cast<unsigned>(t.num_elems > 0 && t.num_elems <= 16 ? t.num_elems : 1));
    }
    return 1;
}

bool is_float_type(const AirModule &mod, uint32_t ty_id) {
    if (ty_id >= mod.types.size()) {
        return false;
    }
    if (mod.types[ty_id].kind == TypeKind::Vector)
        ty_id = mod.types[ty_id].elem_type;
    if (ty_id >= mod.types.size())
        return false;
    const auto kind = mod.types[ty_id].kind;
    return kind == TypeKind::Half || kind == TypeKind::Float || kind == TypeKind::Double || kind == TypeKind::BFloat;
}

bool is_aggregate_type(const AirModule &mod, uint32_t ty_id) {
    if (ty_id >= mod.types.size()) {
        return false;
    }
    const TypeKind k = mod.types[ty_id].kind;
    return k == TypeKind::Struct || k == TypeKind::Array;
}

uint32_t normalize_align_mul(uint32_t align, unsigned bit_size) {
    uint32_t a = align ? align : std::max<uint32_t>(1u, bit_size / 8u);
    // Keep the largest power-of-two factor so NIR alignment invariants always hold.
    a &= (~a + 1u);
    if (a == 0u) {
        return 1u;
    }
    return a > 16u ? 16u : a;
}

uint32_t effective_access_align(unsigned comps, unsigned bit_size, uint32_t align) {
    uint32_t a = normalize_align_mul(align, bit_size);
    const uint32_t elem_bytes = std::max<uint32_t>(1u, bit_size / 8u);
    const uint32_t total_bytes = comps * elem_bytes;
    // Prevent NAK from widening non-power-of-two accesses (e.g. float3 -> 128-bit/64-bit) past bounds/alignment.
    if (total_bytes > 0u && (total_bytes & (total_bytes - 1u)) != 0u && a > elem_bytes) {
        a = elem_bytes;
    }
    return a ? a : 1u;
}

uint32_t align_for_byte_offset(uint32_t base_align, uint64_t byte_off) {
    uint32_t a = normalize_align_mul(base_align, 8u);
    if (byte_off != 0ULL) {
        const uint64_t off_pow2 = byte_off & (~byte_off + 1ULL);
        if (off_pow2 < a) {
            a = static_cast<uint32_t>(off_pow2);
        }
    }
    return a ? a : 1u;
}

void flatten_agg_leaves(const AirModule &mod,
                        uint32_t ty_id,
                        std::vector<uint32_t> &out_tys,
                        std::vector<uint64_t> *out_offs,
                        uint64_t base_off,
                        int depth) {
    if (out_tys.size() >= kMaxAggLeaves) {
        return;
    }
    if (depth > kMaxAggregateDepth || ty_id >= mod.types.size()) {
        out_tys.push_back(ty_id);
        if (out_offs) {
            out_offs->push_back(base_off);
        }
        return;
    }
    const AirType &t = mod.types[ty_id];
    if (t.kind == TypeKind::Struct) {
        for (size_t i = 0; i < t.fields.size() && out_tys.size() < kMaxAggLeaves; ++i) {
            const uint64_t foff =
                out_offs ? (base_off + mod.struct_field_offset(ty_id, static_cast<uint32_t>(i))) : 0ULL;
            flatten_agg_leaves(mod, t.fields[i], out_tys, out_offs, foff, depth + 1);
        }
        return;
    }
    if (t.kind == TypeKind::Array) {
        const uint64_t n = std::min<uint64_t>(t.num_elems, kMaxAggLeaves);
        const uint64_t esz = out_offs ? mod.type_size_bytes(t.elem_type) : 0ULL;
        for (uint64_t i = 0; i < n && out_tys.size() < kMaxAggLeaves; ++i) {
            flatten_agg_leaves(mod, t.elem_type, out_tys, out_offs, base_off + i * esz, depth + 1);
        }
        return;
    }
    out_tys.push_back(ty_id);
    if (out_offs) {
        out_offs->push_back(base_off);
    }
}

size_t agg_leaf_count(const AirModule &mod, uint32_t ty_id, int depth) {
    constexpr size_t overflow = kMaxAggLeaves + 1u;
    if (depth > kMaxAggregateDepth || ty_id >= mod.types.size()) {
        return is_aggregate_type(mod, ty_id) ? overflow : 1u;
    }
    const AirType &t = mod.types[ty_id];
    if (t.kind == TypeKind::Struct) {
        size_t total = 0u;
        for (uint32_t fty : t.fields) {
            total += agg_leaf_count(mod, fty, depth + 1);
            if (total >= overflow) {
                return overflow;
            }
        }
        return total;
    }
    if (t.kind == TypeKind::Array) {
        const uint64_t n = std::min<uint64_t>(t.num_elems, overflow);
        const size_t ec = agg_leaf_count(mod, t.elem_type, depth + 1);
        const size_t total = static_cast<size_t>(n) * ec;
        return total > overflow ? overflow : total;
    }
    return 1u;
}

void agg_path_leaf_range(const AirModule &mod,
                         uint32_t root_ty,
                         const std::vector<uint32_t> &indices,
                         size_t &out_start,
                         size_t &out_count,
                         uint32_t &out_sub_ty) {
    size_t start = 0u;
    uint32_t cur_ty = root_ty;
    for (uint32_t idx : indices) {
        if (cur_ty >= mod.types.size()) {
            start += idx;
            cur_ty = kInvalidId;
            break;
        }
        const AirType &t = mod.types[cur_ty];
        if (t.kind == TypeKind::Struct) {
            for (size_t j = 0; j < idx && j < t.fields.size(); ++j) {
                start += agg_leaf_count(mod, t.fields[j]);
            }
            cur_ty = (idx < t.fields.size()) ? t.fields[idx] : kInvalidId;
        } else if (t.kind == TypeKind::Array) {
            start += static_cast<size_t>(idx) * agg_leaf_count(mod, t.elem_type);
            cur_ty = t.elem_type;
        } else {
            break;
        }
    }
    out_start = start;
    out_sub_ty = cur_ty;
    out_count = (cur_ty != kInvalidId) ? agg_leaf_count(mod, cur_ty) : 1u;
}

const glsl_type *make_glsl_type(unsigned num_comps, unsigned bit_size, bool is_fp) {
    const unsigned n = normalize_nir_components(num_comps);
    glsl_base_type base = GLSL_TYPE_UINT;
    if (is_fp) {
        if (bit_size == 16)
            base = GLSL_TYPE_FLOAT16;
        else if (bit_size == 64)
            base = GLSL_TYPE_DOUBLE;
        else
            base = GLSL_TYPE_FLOAT;
    } else {
        if (bit_size == 1)
            base = GLSL_TYPE_BOOL;
        else if (bit_size == 8)
            base = GLSL_TYPE_UINT8;
        else if (bit_size == 16)
            base = GLSL_TYPE_UINT16;
        else if (bit_size == 64)
            base = GLSL_TYPE_UINT64;
        else
            base = GLSL_TYPE_UINT;
    }
    return glsl_vector_type(base, n);
}

const glsl_type *air_type_to_glsl(const AirModule &mod, uint32_t ty_id) {
    return make_glsl_type(value_num_components(mod, ty_id), scalar_bit_size(mod, ty_id), is_float_type(mod, ty_id));
}

const glsl_type *air_type_to_glsl_full(const AirModule &mod, uint32_t ty_id, int depth) {
    if (depth > 8 || ty_id >= mod.types.size()) {
        return nullptr;
    }
    const AirType &t = mod.types[ty_id];
    switch (t.kind) {
    case TypeKind::Half:
    case TypeKind::Float:
    case TypeKind::Double:
    case TypeKind::BFloat:
    case TypeKind::Integer:
    case TypeKind::Pointer:
    case TypeKind::OpaquePointer:
    case TypeKind::Vector:
        return air_type_to_glsl(mod, ty_id);
    case TypeKind::Array: {
        if (t.num_elems == 0 || t.num_elems > 4096) {
            return nullptr;
        }
        const glsl_type *elem = air_type_to_glsl_full(mod, t.elem_type, depth + 1);
        if (!elem) {
            return nullptr;
        }
        return glsl_array_type(elem, static_cast<unsigned>(t.num_elems), 0);
    }
    case TypeKind::Struct: {
        if (t.fields.empty() || t.fields.size() > 128) {
            return nullptr;
        }
        std::vector<glsl_struct_field> fields(t.fields.size());
        std::vector<std::string> names(t.fields.size());
        for (size_t i = 0; i < t.fields.size(); ++i) {
            const glsl_type *ft = air_type_to_glsl_full(mod, t.fields[i], depth + 1);
            if (!ft) {
                return nullptr;
            }
            names[i] = "f" + std::to_string(i);
            glsl_struct_field f {};
            f.type = ft;
            f.name = names[i].c_str();
            f.location = -1;
            f.offset = -1;
            f.xfb_buffer = -1;
            f.xfb_stride = -1;
            fields[i] = f;
        }
        const char *sname = t.name.empty() ? "air_struct" : t.name.c_str();
        return glsl_struct_type(fields.data(), static_cast<unsigned>(fields.size()), sname, t.is_packed);
    }
    default:
        return nullptr;
    }
}

nir_def *emit_ldc(
    nir_builder *b, unsigned comps, unsigned bit_size, uint32_t cbuf_idx, nir_def *byte_off, uint32_t align) {
    const bool is_bool = (bit_size == 1u);
    const unsigned mem_bits = is_bool ? 8u : bit_size;
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_ldc_nv);
    intrin->num_components = static_cast<uint8_t>(comps);
    intrin->src[0] = nir_src_for_ssa(nir_imm_int(b, static_cast<int>(cbuf_idx)));
    intrin->src[1] = nir_src_for_ssa(byte_off);
    nir_intrinsic_set_align_mul(intrin, is_bool ? 1u : effective_access_align(comps, mem_bits, align > 0 ? align : 4u));
    nir_intrinsic_set_align_offset(intrin, 0);
    nir_intrinsic_set_access(intrin, ACCESS_CAN_REORDER);
    nir_def_init(&intrin->instr, &intrin->def, comps, mem_bits);
    nir_builder_instr_insert(b, &intrin->instr);
    return is_bool ? nir_ine_imm(b, &intrin->def, 0) : &intrin->def;
}

nir_def *emit_load_global(nir_builder *b,
                          unsigned comps,
                          unsigned bit_size,
                          nir_def *addr,
                          uint32_t align,
                          bool is_const,
                          bool is_coherent,
                          bool is_volatile) {
    const bool is_bool = (bit_size == 1u);
    const unsigned mem_bits = is_bool ? 8u : bit_size;
    // Another raster-ordered fragment can change memory that this shader only reads.
    const bool ordered = b->shader->info.stage == MESA_SHADER_FRAGMENT && b->shader->info.fs.pixel_interlock_ordered;
    const bool use_const = is_const && !is_coherent && !is_volatile && !ordered;
    const nir_intrinsic_op op = use_const ? nir_intrinsic_load_global_constant : nir_intrinsic_load_global;
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, op);
    intrin->num_components = static_cast<uint8_t>(comps);
    intrin->src[0] = nir_src_for_ssa(addr);
    const bool triple = comps == 3 && bit_size >= 16 && !is_coherent && !is_volatile;
    const auto load_align = triple ? std::min(normalize_align_mul(align, mem_bits), 2 * mem_bits / CHAR_BIT)
                                   : effective_access_align(comps, mem_bits, align);
    nir_intrinsic_set_align_mul(intrin, is_bool ? 1u : load_align);
    nir_intrinsic_set_align_offset(intrin, 0);
    unsigned acc = 0u;
    if (use_const) {
        acc |= ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE;
    } else {
        if (is_coherent || is_volatile || ordered) {
            acc |= ACCESS_COHERENT;
        }
        if (is_volatile) {
            acc |= ACCESS_VOLATILE;
        }
    }
    if (acc != 0u) {
        nir_intrinsic_set_access(intrin, static_cast<gl_access_qualifier>(acc));
    }
    nir_def_init(&intrin->instr, &intrin->def, comps, mem_bits);
    nir_builder_instr_insert(b, &intrin->instr);
    if (is_coherent || is_volatile)
        nir_use(b, &intrin->def);
    return is_bool ? nir_ine_imm(b, &intrin->def, 0) : &intrin->def;
}

void emit_store_global(
    nir_builder *b, nir_def *val, nir_def *addr, uint32_t align, bool is_coherent, bool is_volatile) {
    const bool is_bool = (val->bit_size == 1u);
    nir_def *mval = is_bool ? nir_b2i8(b, val) : val;
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_store_global);
    intrin->num_components = mval->num_components;
    intrin->src[0] = nir_src_for_ssa(mval);
    intrin->src[1] = nir_src_for_ssa(addr);
    nir_intrinsic_set_write_mask(intrin, (1u << mval->num_components) - 1u);
    unsigned store_align = effective_access_align(mval->num_components, mval->bit_size, align);
    if (mval->num_components == 3 &&
        !is_coherent &&
        !is_volatile &&
        nir_def_instr(mval)->type == nir_instr_type_intrinsic) {
        auto *src = nir_def_as_intrinsic(mval);
        if (src->intrinsic == nir_intrinsic_load_global || src->intrinsic == nir_intrinsic_load_global_constant)
            store_align =
                std::max(store_align, std::min(normalize_align_mul(align, mval->bit_size), nir_intrinsic_align(src)));
    }
    nir_intrinsic_set_align_mul(intrin, is_bool ? 1u : store_align);
    nir_intrinsic_set_align_offset(intrin, 0);
    unsigned acc = 0u;
    if (is_coherent || is_volatile) {
        acc |= ACCESS_COHERENT;
    }
    if (is_volatile) {
        acc |= ACCESS_VOLATILE;
    }
    if (acc != 0u) {
        nir_intrinsic_set_access(intrin, static_cast<gl_access_qualifier>(acc));
    }
    nir_builder_instr_insert(b, &intrin->instr);
}

nir_def *emit_load_shared(
    nir_builder *b, unsigned comps, unsigned bit_size, nir_def *offset, uint32_t align, bool is_volatile) {
    const bool is_bool = (bit_size == 1u);
    const unsigned mem_bits = is_bool ? 8u : bit_size;
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_load_shared);
    intrin->num_components = static_cast<uint8_t>(comps);
    intrin->src[0] = nir_src_for_ssa(offset);
    nir_intrinsic_set_base(intrin, 0);
    nir_intrinsic_set_align_mul(intrin, is_bool ? 1u : effective_access_align(comps, mem_bits, align));
    nir_intrinsic_set_align_offset(intrin, 0);
    if (is_volatile) {
        nir_intrinsic_set_access(intrin, static_cast<gl_access_qualifier>(ACCESS_COHERENT | ACCESS_VOLATILE));
    }
    nir_def_init(&intrin->instr, &intrin->def, comps, mem_bits);
    nir_builder_instr_insert(b, &intrin->instr);
    if (is_volatile)
        nir_use(b, &intrin->def);
    return is_bool ? nir_ine_imm(b, &intrin->def, 0) : &intrin->def;
}

void emit_store_shared(nir_builder *b, nir_def *val, nir_def *offset, uint32_t align, bool is_volatile) {
    const bool is_bool = (val->bit_size == 1u);
    nir_def *mval = is_bool ? nir_b2i8(b, val) : val;
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_store_shared);
    intrin->num_components = mval->num_components;
    intrin->src[0] = nir_src_for_ssa(mval);
    intrin->src[1] = nir_src_for_ssa(offset);
    nir_intrinsic_set_base(intrin, 0);
    nir_intrinsic_set_write_mask(intrin, (1u << mval->num_components) - 1u);
    nir_intrinsic_set_align_mul(intrin,
                                is_bool ? 1u : effective_access_align(mval->num_components, mval->bit_size, align));
    nir_intrinsic_set_align_offset(intrin, 0);
    if (is_volatile) {
        nir_intrinsic_set_access(intrin, static_cast<gl_access_qualifier>(ACCESS_COHERENT | ACCESS_VOLATILE));
    }
    nir_builder_instr_insert(b, &intrin->instr);
}

nir_def *emit_load_task_payload(nir_builder *b, unsigned comps, unsigned bit_size, nir_def *offset, uint32_t align) {
    const bool is_bool = (bit_size == 1u);
    const unsigned mem_bits = is_bool ? 8u : bit_size;
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_load_task_payload);
    intrin->num_components = static_cast<uint8_t>(comps);
    intrin->src[0] = nir_src_for_ssa(offset);
    nir_intrinsic_set_base(intrin, 0);
    nir_intrinsic_set_align_mul(intrin, is_bool ? 1u : effective_access_align(comps, mem_bits, align));
    nir_intrinsic_set_align_offset(intrin, 0);
    nir_def_init(&intrin->instr, &intrin->def, comps, mem_bits);
    nir_builder_instr_insert(b, &intrin->instr);
    return is_bool ? nir_ine_imm(b, &intrin->def, 0) : &intrin->def;
}

void emit_store_task_payload(nir_builder *b, nir_def *val, nir_def *offset, uint32_t align) {
    const bool is_bool = (val->bit_size == 1u);
    nir_def *mval = is_bool ? nir_b2i8(b, val) : val;
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_store_task_payload);
    intrin->num_components = mval->num_components;
    intrin->src[0] = nir_src_for_ssa(mval);
    intrin->src[1] = nir_src_for_ssa(offset);
    nir_intrinsic_set_base(intrin, 0);
    nir_intrinsic_set_write_mask(intrin, (1u << mval->num_components) - 1u);
    nir_intrinsic_set_align_mul(intrin,
                                is_bool ? 1u : effective_access_align(mval->num_components, mval->bit_size, align));
    nir_intrinsic_set_align_offset(intrin, 0);
    nir_builder_instr_insert(b, &intrin->instr);
}

nir_def *emit_load_scratch(nir_builder *b, unsigned comps, unsigned bit_size, nir_def *offset, uint32_t align) {
    const bool is_bool = (bit_size == 1u);
    const unsigned mem_bits = is_bool ? 8u : bit_size;
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_load_scratch);
    intrin->num_components = static_cast<uint8_t>(comps);
    intrin->src[0] = nir_src_for_ssa(offset);
    nir_intrinsic_set_align_mul(intrin, is_bool ? 1u : effective_access_align(comps, mem_bits, align));
    nir_intrinsic_set_align_offset(intrin, 0);
    nir_def_init(&intrin->instr, &intrin->def, comps, mem_bits);
    nir_builder_instr_insert(b, &intrin->instr);
    return is_bool ? nir_ine_imm(b, &intrin->def, 0) : &intrin->def;
}

void emit_store_scratch(nir_builder *b, nir_def *val, nir_def *offset, uint32_t align) {
    const bool is_bool = (val->bit_size == 1u);
    nir_def *mval = is_bool ? nir_b2i8(b, val) : val;
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_store_scratch);
    intrin->num_components = mval->num_components;
    intrin->src[0] = nir_src_for_ssa(mval);
    intrin->src[1] = nir_src_for_ssa(offset);
    nir_intrinsic_set_write_mask(intrin, (1u << mval->num_components) - 1u);
    nir_intrinsic_set_align_mul(intrin,
                                is_bool ? 1u : effective_access_align(mval->num_components, mval->bit_size, align));
    nir_intrinsic_set_align_offset(intrin, 0);
    nir_builder_instr_insert(b, &intrin->instr);
}

nir_def *emit_atomic_cmpxchg_space(nir_builder *b, uint32_t aspace, nir_def *addr, nir_def *cmp, nir_def *newv) {
    const nir_intrinsic_op op = (aspace == kAddrSpaceObjectPayload) ? nir_intrinsic_task_payload_atomic_swap
                                : (aspace == kAddrSpaceThreadgroup) ? nir_intrinsic_shared_atomic_swap
                                                                    : nir_intrinsic_global_atomic_swap;
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, op);
    intrin->num_components = 1;
    intrin->src[0] = nir_src_for_ssa(addr);
    intrin->src[1] = nir_src_for_ssa(cmp);
    intrin->src[2] = nir_src_for_ssa(newv);
    nir_intrinsic_set_atomic_op(intrin, nir_atomic_op_cmpxchg);
    if (aspace == kAddrSpaceThreadgroup || aspace == kAddrSpaceObjectPayload) {
        nir_intrinsic_set_base(intrin, 0);
    }
    nir_def_init(&intrin->instr, &intrin->def, 1, newv->bit_size);
    nir_builder_instr_insert(b, &intrin->instr);
    return &intrin->def;
}

nir_def *emit_atomic_cas_loop(nir_builder *b, uint32_t aspace, nir_def *addr, nir_def *rhs, int op_kind) {
    const unsigned bits = rhs->bit_size;
    const uint32_t align = std::max<uint32_t>(1u, bits / 8u);
    const glsl_type *vty = (bits == 64u) ? glsl_uint64_t_type() : glsl_uint_type();
    nir_variable *cur_var = nir_local_variable_create(b->impl, vty, "cas_old");
    nir_def *init_val = (aspace == kAddrSpaceObjectPayload) ? emit_load_task_payload(b, 1, bits, addr, align)
                        : (aspace == kAddrSpaceThreadgroup) ? emit_load_shared(b, 1, bits, addr, align)
                                                            : emit_load_global(b, 1, bits, addr, align, false, true);
    nir_store_var(b, cur_var, init_val, 1);
    nir_push_loop(b);
    {
        nir_def *oldv = nir_load_var(b, cur_var);
        nir_def *nextv = (op_kind == 0)   ? nir_fmin(b, oldv, rhs)
                         : (op_kind == 1) ? nir_fmax(b, oldv, rhs)
                                          : nir_inot(b, nir_iand(b, oldv, rhs));
        nir_def *prev = emit_atomic_cmpxchg_space(b, aspace, addr, oldv, nextv);
        nir_store_var(b, cur_var, prev, 1);
        nir_push_if(b, nir_ieq(b, prev, oldv));
        nir_jump(b, nir_jump_break);
        nir_pop_if(b, nullptr);
    }
    nir_pop_loop(b, nullptr);
    return nir_load_var(b, cur_var);
}

nir_def *emit_atomic_op_space(
    nir_builder *b, uint32_t aspace, nir_atomic_op aop, nir_def *addr, nir_def *val, uint8_t target_sm) {
    const bool is_shared_space = (aspace == kAddrSpaceThreadgroup || aspace == kAddrSpaceObjectPayload);
    // NAK asserts on shared float min/max and pre-Hopper SMs lack native global float min/max.
    if ((aop == nir_atomic_op_fmin || aop == nir_atomic_op_fmax) && (is_shared_space || target_sm < 90u)) {
        return emit_atomic_cas_loop(b, aspace, addr, val, (aop == nir_atomic_op_fmin) ? 0 : 1);
    }
    const nir_intrinsic_op op = (aspace == kAddrSpaceObjectPayload) ? nir_intrinsic_task_payload_atomic
                                : (aspace == kAddrSpaceThreadgroup) ? nir_intrinsic_shared_atomic
                                                                    : nir_intrinsic_global_atomic;
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, op);
    intrin->num_components = 1;
    intrin->src[0] = nir_src_for_ssa(addr);
    intrin->src[1] = nir_src_for_ssa(val);
    nir_intrinsic_set_atomic_op(intrin, aop);
    if (is_shared_space) {
        nir_intrinsic_set_base(intrin, 0);
    }
    nir_def_init(&intrin->instr, &intrin->def, 1, val->bit_size);
    nir_builder_instr_insert(b, &intrin->instr);
    return &intrin->def;
}

void emit_barrier(nir_builder *b,
                  mesa_scope exec_scope,
                  mesa_scope mem_scope,
                  nir_variable_mode mem_modes,
                  nir_memory_semantics sem) {
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_barrier);
    nir_intrinsic_set_execution_scope(intrin, exec_scope);
    if (mem_modes == 0) {
        nir_intrinsic_set_memory_scope(intrin, SCOPE_NONE);
        nir_intrinsic_set_memory_semantics(intrin, static_cast<nir_memory_semantics>(0));
    } else {
        nir_intrinsic_set_memory_scope(intrin, mem_scope);
        nir_intrinsic_set_memory_semantics(intrin, sem);
    }
    nir_intrinsic_set_memory_modes(intrin, mem_modes);
    nir_builder_instr_insert(b, &intrin->instr);
}

void emit_demote(nir_builder *b) {
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_demote);
    nir_builder_instr_insert(b, &intrin->instr);
}

nir_def *emit_shuffle(nir_builder *b, nir_intrinsic_op op, nir_def *val, nir_def *idx) {
    const unsigned orig_bits = val->bit_size;
    nir_def *i32 = (idx->bit_size != 32) ? nir_u2u32(b, idx) : idx;
    auto shfl_32 = [&](nir_def *w) -> nir_def * {
        nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, op);
        intrin->num_components = w->num_components;
        intrin->src[0] = nir_src_for_ssa(w);
        intrin->src[1] = nir_src_for_ssa(i32);
        nir_def_init(&intrin->instr, &intrin->def, w->num_components, 32);
        nir_builder_instr_insert(b, &intrin->instr);
        return &intrin->def;
    };
    if (orig_bits == 64u) {
        nir_def *lo = shfl_32(nir_unpack_64_2x32_split_x(b, val));
        nir_def *hi = shfl_32(nir_unpack_64_2x32_split_y(b, val));
        return nir_pack_64_2x32_split(b, lo, hi);
    }
    if (orig_bits == 1u) {
        return nir_ine_imm(b, shfl_32(nir_b2i32(b, val)), 0);
    }
    nir_def *w = (orig_bits < 32u) ? nir_u2u32(b, val) : val;
    nir_def *res = shfl_32(w);
    if (orig_bits < 32u) {
        res = nir_u2uN(b, res, orig_bits);
    }
    return res;
}

nir_def *resize_vec(nir_builder *b, nir_def *v, unsigned target_comps) {
    if (v->num_components == target_comps) {
        return v;
    }
    if (v->num_components > target_comps) {
        return nir_trim_vector(b, v, target_comps);
    }
    return nir_pad_vector_imm_int(b, v, 0, target_comps);
}

nir_def *coerce_bits(nir_builder *b, nir_def *v, unsigned target_bits, bool is_signed) {
    if (v->bit_size == target_bits) {
        return v;
    }
    if (target_bits == 1) {
        return nir_ine_imm(b, v, 0);
    }
    if (v->bit_size == 1) {
        nir_def *u = nir_b2iN(b, v, target_bits);
        return is_signed ? nir_ineg(b, u) : u;
    }
    return is_signed ? nir_i2iN(b, v, target_bits) : nir_u2uN(b, v, target_bits);
}

nir_def *coerce_for_var(nir_builder *b, nir_variable *var, nir_def *val) {
    const unsigned want_comps = glsl_get_vector_elements(var->type);
    const unsigned want_bits = glsl_get_bit_size(var->type);
    if (val->num_components == want_comps && val->bit_size == want_bits) {
        return val;
    }
    if (val->num_components * val->bit_size == want_comps * want_bits && want_bits != 1 && val->bit_size != 1) {
        return nir_bitcast_vector(b, val, want_bits);
    }
    nir_def *out = resize_vec(b, val, want_comps);
    if (out->bit_size != want_bits) {
        if (glsl_type_is_float(var->type) &&
            (out->bit_size == 16 || out->bit_size == 32 || out->bit_size == 64) &&
            (want_bits == 16 || want_bits == 32 || want_bits == 64)) {
            out = nir_f2fN(b, out, want_bits);
        } else {
            out = coerce_bits(b, out, want_bits, false);
        }
    }
    return out;
}

void store_var_typed(nir_builder *b, nir_variable *var, nir_def *val) {
    nir_def *typed = coerce_for_var(b, var, val);
    nir_store_var(b, var, typed, (1u << typed->num_components) - 1u);
}

nir_def *make_zero_def(nir_builder *b, const AirModule &mod, uint32_t ty_id) {
    const unsigned comps = value_num_components(mod, ty_id);
    const unsigned bits = scalar_bit_size(mod, ty_id);
    nir_const_value cv[16] {};
    return nir_build_imm(b, comps, bits, cv);
}

static bool extract_inline_sampler_bits(const AirModule &mod,
                                        uint32_t init_id,
                                        uint64_t &raw_bits,
                                        unsigned depth = 0u) {
    if (depth > 4u || init_id == kInvalidId) {
        return false;
    }
    const AirValue *iv = get_value(mod, nullptr, init_id);
    if (!iv) {
        return false;
    }
    switch (iv->kind) {
    case ValueKind::ConstInt:
        raw_bits = iv->int_val;
        return true;
    case ValueKind::ConstNull:
        raw_bits = 0ULL;
        return true;
    case ValueKind::ConstData: {
        if (iv->data_elems.empty()) {
            return false;
        }
        if (iv->data_elems.size() == 1u) {
            raw_bits = iv->data_elems[0];
            return true;
        }
        size_t esz = 8u;
        if (iv->type_id < mod.types.size()) {
            const AirType &t = mod.types[iv->type_id];
            const uint32_t ety = (t.kind == TypeKind::Vector || t.kind == TypeKind::Array) ? t.elem_type : iv->type_id;
            const uint64_t bytes = mod.type_size_bytes(ety);
            if (bytes > 0u && bytes <= 8u) {
                esz = static_cast<size_t>(bytes);
            }
        }
        uint8_t buf[8] {};
        for (size_t i = 0; i < iv->data_elems.size() && (i * esz) < sizeof(buf); ++i) {
            const uint64_t raw = iv->data_elems[i];
            const size_t n = std::min<size_t>(esz, sizeof(buf) - i * esz);
            std::memcpy(buf + i * esz, &raw, n);
        }
        std::memcpy(&raw_bits, buf, sizeof(raw_bits));
        return true;
    }
    case ValueKind::ConstAggregate:
        return !iv->elements.empty() && extract_inline_sampler_bits(mod, iv->elements[0], raw_bits, depth + 1u);
    default:
        return false;
    }
}

NVAirInlineSampler decode_air_inline_sampler(uint64_t bits) {
    NVAirInlineSampler s {};
    s.raw_bits = bits;
    auto field = [bits](unsigned shift, unsigned width) { return (bits >> shift) & BITFIELD64_MASK(width); };
    constexpr unsigned kAddressBits = 3;
    s.addr_u = field(0, kAddressBits);
    s.addr_v = field(kAddressBits, kAddressBits);
    s.addr_w = field(2 * kAddressBits, kAddressBits);
    s.mag_filter = field(9, 1);
    s.min_filter = field(11, 1);
    s.mip_filter = field(13, 2);
    s.normalized_coords = !field(15, 1);
    s.max_anisotropy = field(20, 4) + 1;
    s.lod_min_clamp = _mesa_half_to_float(field(24, 16));
    s.lod_max_clamp = _mesa_half_to_float(field(40, 16));
    s.border_color = field(56, 2);
    return s;
}

uint32_t AirToNirConverter::alloc_scratch(uint64_t element_size, uint64_t count, uint64_t align, uint32_t alloca_id) {
    const uint64_t offset = (nir->scratch_size + align - 1) & ~(align - 1);
    uint64_t bytes;
    uint32_t end = 0;
    if (__builtin_mul_overflow(element_size, count, &bytes) ||
        __builtin_add_overflow(offset, std::max<uint64_t>(sizeof(uint32_t), bytes), &end)) {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "AIR allocation exceeds scratch address range";
        return kInvalidId;
    }
    const auto off = static_cast<uint32_t>(offset);
    nir->scratch_size = end;
    if (scratch_layout) {
        const size_t index = scratch_layout->regions.size();
        scratch_layout->regions.push_back({off, end, alloca_id == kInvalidId});
        if (alloca_id != kInvalidId) {
            if (index < sizeof(uint64_t) * CHAR_BIT)
                scratch_ptr_mask[alloca_id] = uint64_t {1} << index;
            else
                mark_scratch_untracked();
        }
    }
    return off;
}

void AirToNirConverter::emit_mem_copy_loop(uint32_t dst_aspace,
                                           nir_def *dst_base,
                                           uint32_t dst_align,
                                           uint32_t src_aspace,
                                           nir_def *src_base,
                                           uint32_t src_align,
                                           bool src_is_ro,
                                           bool src_is_hw_cbuf,
                                           uint8_t src_cbuf_bank,
                                           uint32_t total_bytes,
                                           bool src_volatile,
                                           bool dst_volatile,
                                           nir_def *readable) {
    if (total_bytes == 0u) {
        return;
    }
    const bool use_u32 = (dst_align >= 4u && src_align >= 4u);
    const uint32_t step = use_u32 ? 4u : 1u;
    const unsigned bits = use_u32 ? 32u : 8u;
    const uint32_t main_bytes = total_bytes & ~(step - 1u);
    const bool dst_is_32 = is_32bit_addrspace(dst_aspace);
    const bool src_is_32 = is_32bit_addrspace(src_aspace) || src_is_hw_cbuf;
    auto do_load = [&](nir_def *a, unsigned lbits, uint32_t la) -> nir_def * {
        if (src_is_hw_cbuf)
            return emit_ldc(&b, 1, lbits, src_cbuf_bank, a, la);
        if (src_aspace == kAddrSpaceObjectPayload)
            return emit_load_task_payload(&b, 1, lbits, a, la);
        if (src_aspace == kAddrSpaceThreadgroup) {
            auto *guard = readable ? nir_push_if(&b, readable) : nullptr;
            return end_shared(guard, emit_load_shared(&b, 1, lbits, a, la, src_volatile));
        }
        if (src_aspace == kAddrSpacePrivate)
            return emit_load_scratch(&b, 1, lbits, a, la);
        return emit_load_global(&b, 1, lbits, a, la, src_is_ro, false, src_volatile);
    };
    auto do_store = [&](nir_def *v, nir_def *a, uint32_t sa) {
        if (dst_aspace == kAddrSpaceObjectPayload)
            emit_store_task_payload(&b, v, a, sa);
        else if (dst_aspace == kAddrSpaceThreadgroup)
            emit_store_shared(&b, v, a, sa, dst_volatile);
        else if (dst_aspace == kAddrSpacePrivate)
            emit_store_scratch(&b, v, a, sa);
        else
            emit_store_global(&b, v, a, sa, false, dst_volatile);
    };
    if (main_bytes > 0u) {
        nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "agg_cp_i");
        nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
        nir_push_loop(&b);
        {
            nir_def *off32 = nir_load_var(&b, iv);
            nir_push_if(&b, nir_uge_imm(&b, off32, main_bytes));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, nullptr);
            nir_def *sa = src_base ? nir_iadd(&b, src_base, src_is_32 ? off32 : nir_u2u64(&b, off32)) : nullptr;
            nir_def *da = nir_iadd(&b, dst_base, dst_is_32 ? off32 : nir_u2u64(&b, off32));
            do_store(sa ? do_load(sa, bits, step) : nir_imm_intN_t(&b, 0, bits), da, step);
            nir_store_var(&b, iv, nir_iadd_imm(&b, off32, static_cast<int64_t>(step)), 1);
        }
        nir_pop_loop(&b, nullptr);
    }
    for (uint32_t rem = main_bytes; rem < total_bytes; ++rem) {
        nir_def *sa = src_base ? nir_iadd_imm(&b, src_base, static_cast<int64_t>(rem)) : nullptr;
        nir_def *da = nir_iadd_imm(&b, dst_base, static_cast<int64_t>(rem));
        do_store(sa ? do_load(sa, 8u, 1u) : nir_imm_intN_t(&b, 0, 8u), da, 1u);
    }
}

static void serialize_air_constant(
    const AirModule &mod, uint32_t vid, uint32_t ty_id, uint8_t *dst, size_t dst_sz, uint8_t *missing) {
    if (dst_sz == 0) {
        return;
    }
    const AirValue *v = get_value(mod, nullptr, vid);
    if (!v || v->kind == ValueKind::ConstUndef || v->kind == ValueKind::ConstExpr) {
        if (missing)
            std::fill_n(missing, dst_sz, 1);
        return;
    }
    if (v->kind == ValueKind::ConstNull)
        return;
    const uint32_t eff_ty = (ty_id < mod.types.size()) ? ty_id : v->type_id;
    if (eff_ty >= mod.types.size()) {
        return;
    }
    const AirType &t = mod.types[eff_ty];
    if (v->kind == ValueKind::ConstInt) {
        const uint64_t val = v->int_val;
        const size_t n = std::min<size_t>(dst_sz, sizeof(val));
        std::memcpy(dst, &val, n);
        return;
    }
    if (v->kind == ValueKind::ConstFloat) {
        const uint64_t bits = v->float_bits;
        const size_t n = std::min<size_t>(dst_sz, sizeof(bits));
        std::memcpy(dst, &bits, n);
        return;
    }
    if (v->kind == ValueKind::ConstData) {
        const uint32_t ety = (t.kind == TypeKind::Vector || t.kind == TypeKind::Array) ? t.elem_type : eff_ty;
        const size_t esz = std::max<size_t>(1u, static_cast<size_t>(mod.type_size_bytes(ety)));
        for (size_t i = 0; i < v->data_elems.size() && (i * esz) < dst_sz; ++i) {
            const uint64_t raw = v->data_elems[i];
            const size_t n = std::min<size_t>(esz, dst_sz - i * esz);
            std::memcpy(dst + i * esz, &raw, std::min<size_t>(n, sizeof(raw)));
        }
        return;
    }
    if (v->kind == ValueKind::ConstAggregate) {
        auto emit = [&](size_t index, uint32_t type, size_t offset, size_t size) {
            if (offset < dst_sz)
                serialize_air_constant(mod,
                                       v->elements[index],
                                       type,
                                       dst + offset,
                                       std::min(size, dst_sz - offset),
                                       missing ? missing + offset : nullptr);
        };
        if (t.kind == TypeKind::Struct) {
            for (size_t i = 0; i < t.fields.size() && i < v->elements.size(); ++i)
                emit(i,
                     t.fields[i],
                     mod.struct_field_offset(eff_ty, static_cast<uint32_t>(i)),
                     mod.type_size_bytes(t.fields[i]));
        } else if (t.kind == TypeKind::Array || t.kind == TypeKind::Vector) {
            const size_t esz = std::max<size_t>(1u, mod.type_size_bytes(t.elem_type));
            for (size_t i = 0; i < v->elements.size() && i * esz < dst_sz; ++i)
                emit(i, t.elem_type, i * esz, esz);
        }
    }
}

void AirToNirConverter::init_and_eval_const_globals() {
    if (!evaluate_air_globals(mod, opts, const_global_bytes, defined_func_const_globals, nullptr)) {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "Cannot evaluate AIR global initializer";
    }
}

static nir_def *fold_constructor_expression(AirToNirConverter &folder, const AirInst &ins, const AirValue *callee) {
    switch (ins.op) {
    case InstOp::BinOp:
    case InstOp::UnOp:
    case InstOp::Cast:
    case InstOp::Cmp:
    case InstOp::Select:
    case InstOp::ExtractElt:
    case InstOp::InsertElt:
    case InstOp::ShuffleVec:
        folder.lower_instruction(ins);
        break;
    case InstOp::Call:
        if (!callee)
            return nullptr;
        if (callee->name.starts_with("air.convert."))
            folder.lower_instruction(ins);
        else if (callee->name.starts_with("air.") || callee->name.starts_with("llvm.")) {
            if (!folder.lower_integer_call(ins, callee->name))
                folder.lower_math_call(ins, callee->name);
        } else
            return nullptr;
        break;
    default:
        return nullptr;
    }
    const auto it = folder.ssa_map.find(ins.result_val);
    return it == folder.ssa_map.end() ? nullptr : it->second;
}

struct ConstructorValue {
    nir_def *def = nullptr;
    nir_component_mask_t missing = 0;
};

// Values still come from Mesa. Track only which original lanes contribute to each folded result.
static nir_component_mask_t constructor_missing_lanes(const AirInst &ins,
                                                      std::string_view name,
                                                      const std::vector<ConstructorValue> &args,
                                                      const nir_def &result) {
    const unsigned n = result.num_components;
    const auto all = nir_component_mask(n);
    auto component = [&](size_t arg, unsigned lane = 0) {
        return nir_src_comp_as_uint(nir_src_for_ssa(args[arg].def), lane);
    };
    if (ins.op == InstOp::InsertElt || ins.op == InstOp::ExtractElt) {
        const auto index = args.size() - 1;
        const auto lane = component(index);
        if (args[index].missing || lane >= args[0].def->num_components)
            return all;
        if (ins.op == InstOp::ExtractElt)
            return (args[0].missing >> lane) & 1u;
        return (args[0].missing & ~(1u << lane)) | (args[1].missing << lane);
    }
    nir_component_mask_t missing = 0;
    if (ins.op == InstOp::ShuffleVec) {
        if (args[2].def->num_components != n)
            return all;
        const auto width = args[0].def->num_components;
        const unsigned sources = args[0].missing | (static_cast<unsigned>(args[1].missing) << width);
        missing = args[2].missing;
        for (unsigned i = 0; i < n; ++i) {
            const auto lane = component(2, i);
            if (lane >= width + args[1].def->num_components || (sources & (1u << lane)))
                missing |= 1u << i;
        }
        return missing;
    }
    if (ins.op == InstOp::Select) {
        if (args[0].def->num_components != n)
            return all;
        missing = args[0].missing;
        for (unsigned i = 0; i < n; ++i)
            missing |= args[component(0, i) ? 1 : 2].missing & (1u << i);
        return missing;
    }
    for (auto [def, mask] : args) {
        if (!mask)
            continue;
        if (ins.op == InstOp::Cast && ins.subop == static_cast<uint32_t>(CastKind::BitCast)) {
            for (unsigned i = 0; i < n; ++i) {
                const unsigned first = i * result.bit_size / def->bit_size;
                const unsigned last = ((i + 1) * result.bit_size - 1) / def->bit_size;
                if (last >= def->num_components || (mask & BITFIELD_RANGE(first, last - first + 1)))
                    missing |= 1u << i;
            }
        } else if (def->num_components != n || name.find("normalize.") != std::string_view::npos) {
            // Reductions and broadcasts consume a whole operand. Normalization uses every lane for the length.
            return all;
        } else {
            missing |= mask;
        }
    }
    return missing;
}

using ConstructorBytes = std::unordered_map<uint32_t, std::vector<uint8_t>>;

static bool evaluate_constructor(AirToNirConverter &folder,
                                 ConstructorBytes &globals,
                                 const std::unordered_set<uint32_t> &defined,
                                 ConstructorBytes *missing_bytes) {
    const auto &mod = folder.mod;
    const auto &fn = folder.fn;
    std::unordered_map<uint32_t, nir_component_mask_t> missing;
    bool unknown_branch = false;
    auto read = [&](uint32_t id) -> ConstructorValue {
        const auto *v = get_value(mod, &fn, id);
        if (!v ||
            v->type_id >= mod.types.size() ||
            is_aggregate_type(mod, v->type_id) ||
            is_pointer_type(mod, v->type_id) ||
            v->kind == ValueKind::ConstExpr ||
            (v->kind == ValueKind::Instruction && !folder.ssa_map.count(id)))
            return {};
        auto *def = folder.get_val(id);
        if (!def || !nir_def_is_const(def))
            return {};
        if (v->kind != ValueKind::Instruction)
            folder.bind_val(id, def);
        ConstructorValue value {def};
        if (!missing_bytes)
            return value;
        if (v->kind == ValueKind::ConstUndef)
            value.missing = nir_component_mask(def->num_components);
        else if (v->kind == ValueKind::ConstAggregate) {
            if (v->elements.size() != def->num_components)
                return {};
            for (unsigned i = 0; i < def->num_components; ++i) {
                const auto *lane = get_value(mod, &fn, v->elements[i]);
                if (!lane || lane->kind == ValueKind::ConstUndef)
                    value.missing |= 1u << i;
            }
        } else if (auto it = missing.find(id); it != missing.end())
            value.missing = it->second;
        return value;
    };
    auto bind = [&](uint32_t id, ConstructorValue value) {
        folder.bind_val(id, value.def);
        if (value.missing)
            missing[id] = value.missing;
        else
            missing.erase(id);
    };

    // A backedge may exchange two incoming values. Read all PHIs before overwriting the previous iteration.
    std::vector<std::pair<uint32_t, ConstructorValue>> phis;
    std::vector<ConstructorValue> operands;
    uint32_t block = 0, previous = kInvalidId;
    constexpr uint32_t kMaxConstructorSteps = 4096;
    for (uint32_t step = 0; block < fn.blocks.size() && step < kMaxConstructorSteps; ++step) {
        uint32_t next = kInvalidId;
        for (uint32_t ii : fn.blocks[block].insts) {
            const AirInst &ins = fn.insts[ii];
            const auto &args = ins.operands;
            if (ins.op != InstOp::Phi && !phis.empty()) {
                for (auto [id, value] : phis)
                    bind(id, value);
                phis.clear();
            }
            if (ins.op == InstOp::Ret)
                return true;
            if (ins.op == InstOp::Br || ins.op == InstOp::Switch) {
                next = ins.true_bb;
                if (ins.op == InstOp::Br && ins.false_bb == kInvalidId)
                    break;
                auto cond = args.empty() ? ConstructorValue {} : read(args[0]);
                if (!cond.def || cond.def->num_components != 1)
                    return false;
                const auto value = nir_src_as_uint(nir_src_for_ssa(cond.def));
                unknown_branch |= cond.missing != 0;
                if (ins.op == InstOp::Br) {
                    next = (value & 1u) ? ins.true_bb : ins.false_bb;
                } else {
                    next = ins.switch_default_bb;
                    for (size_t i = 0; i < ins.switch_vals.size() && i < ins.switch_bbs.size(); ++i)
                        if (ins.switch_vals[i] == value) {
                            next = ins.switch_bbs[i];
                            break;
                        }
                }
                break;
            }
            const unsigned bits = scalar_bit_size(mod, ins.type_id);
            const unsigned comps = value_num_components(mod, ins.type_id);
            if (ins.op == InstOp::Load || ins.op == InstOp::Store) {
                const bool store = ins.op == InstOp::Store;
                if (args.size() < (store ? 2u : 1u))
                    return false;
                uint32_t root = args[0];
                uint64_t offset = 0;
                const auto *address = get_value(mod, &fn, root);
                if (address &&
                    address->kind == ValueKind::ConstExpr &&
                    !decode_const_gep(mod, fn, *address, root, offset))
                    return false;
                auto it = globals.find(root);
                const auto *value = store ? get_value(mod, &fn, args[1]) : nullptr;
                const auto type = value ? value->type_id : ins.type_id;
                const uint64_t size = mod.type_size_bytes(type);
                if (!size ||
                    is_aggregate_type(mod, type) ||
                    is_pointer_type(mod, type) ||
                    it == globals.end() ||
                    offset > it->second.size() ||
                    size > it->second.size() - offset)
                    return false;
                auto *bytes = it->second.data() + offset;
                uint8_t *unknown = nullptr;
                if (missing_bytes) {
                    const auto flags = missing_bytes->find(root);
                    if (flags == missing_bytes->end())
                        return false;
                    unknown = flags->second.data() + offset;
                }
                auto data =
                    store ? read(args[1]) : ConstructorValue {folder.bytes_to_nir_imm(bytes, size, comps, bits)};
                if (!data.def)
                    return false;
                const auto *imm = nir_def_as_load_const(data.def);
                const size_t stride = (data.def->bit_size + 7u) / 8u;
                if (stride * data.def->num_components > size)
                    return false;
                for (unsigned i = 0; i < data.def->num_components; ++i) {
                    const auto start = stride * i;
                    if (store) {
                        std::memcpy(bytes + start, &imm->value[i], stride);
                        if (unknown)
                            std::fill_n(unknown + start, stride, unknown_branch || (data.missing & (1u << i)));
                    } else if (unknown && std::memchr(unknown + start, 1, stride)) {
                        data.missing |= 1u << i;
                    }
                }
                if (!store)
                    bind(ins.result_val, data);
                continue;
            }

            ConstructorValue result;
            const auto *condition =
                ins.op == InstOp::Select && args.size() == 3 ? get_value(mod, &fn, args[0]) : nullptr;
            if (ins.op == InstOp::Phi) {
                for (size_t i = 0; i < ins.phi_bbs.size() && i < args.size(); ++i)
                    if (ins.phi_bbs[i] == previous) {
                        result = read(args[i]);
                        break;
                    }
            } else if (condition && value_num_components(mod, condition->type_id) == 1) {
                auto cond = read(args[0]);
                if (!cond.def || cond.def->num_components != 1)
                    return false;
                result = read(args[(nir_src_as_uint(nir_src_for_ssa(cond.def)) & 1u) ? 1 : 2]);
                if (cond.missing)
                    result.missing = nir_component_mask(comps);
            } else {
                const bool call = ins.op == InstOp::Call;
                const auto *callee = call && !args.empty() ? get_value(mod, &fn, args[0]) : nullptr;
                const std::string_view name = callee ? std::string_view(callee->name) : std::string_view {};
                if (name.starts_with("air.is_function_constant_defined")) {
                    result.def = folder.function_constant_defined(ins, defined);
                } else if (name.starts_with("air.normalize_function_constant_predicate") && args.size() == 2) {
                    result = read(args[1]);
                    if (!result.def || result.def->num_components != 1)
                        return false;
                    result.def = nir_imm_intN_t(&folder.b, nir_src_as_uint(nir_src_for_ssa(result.def)) != 0, bits);
                } else if (name.starts_with("air.is_uniform") && args.size() == 2) {
                    result = read(args[1]);
                } else {
                    operands.clear();
                    for (size_t i = call ? 1 : 0; i < args.size(); ++i) {
                        auto operand = read(args[i]);
                        if (!operand.def)
                            return false;
                        if (missing_bytes)
                            operands.push_back(operand);
                    }
                    result.def = fold_constructor_expression(folder, ins, callee);
                    if (missing_bytes && result.def)
                        result.missing = constructor_missing_lanes(ins, name, operands, *result.def);
                }
            }
            if (folder.fatal_status != NVAIR_OK ||
                !result.def ||
                !nir_def_is_const(result.def) ||
                result.def->bit_size != bits ||
                result.def->num_components != comps)
                return false;
            if (unknown_branch)
                result.missing = nir_component_mask(comps);
            if (ins.op == InstOp::Phi)
                phis.emplace_back(ins.result_val, result);
            else
                bind(ins.result_val, result);
        }
        previous = block;
        block = next;
    }
    return false;
}

bool evaluate_air_globals(const AirModule &mod,
                          const NVAirCompileOptions *opts,
                          std::unordered_map<uint32_t, std::vector<uint8_t>> &const_global_bytes,
                          std::unordered_set<uint32_t> &defined_func_const_globals,
                          std::unordered_set<uint32_t> *unresolved) {
    ConstructorBytes missing;
    for (uint32_t gid = 0; gid < mod.values.size(); ++gid) {
        const AirValue &v = mod.values[gid];
        if (v.kind != ValueKind::GlobalVar) {
            continue;
        }
        if (v.addrspace == kAddrSpaceThreadgroup ||
            v.name.find("__air_sampler_state") == 0 ||
            v.name.find("llvm.") == 0) {
            continue;
        }
        const size_t sz = std::max<size_t>(1u, static_cast<size_t>(mod.type_size_bytes(v.global_elem_type)));
        auto fcit = mod.func_const_globals.find(gid);
        if (fcit != mod.func_const_globals.end()) {
            std::vector<uint8_t> bytes(sz, 0u);
            if (opts && opts->function_constants) {
                for (uint32_t i = 0; i < opts->num_function_constants; ++i) {
                    if (opts->function_constants[i].index == fcit->second) {
                        const auto &constant = opts->function_constants[i];
                        if (constant.byte_size != mod.function_constant_size(v.global_elem_type) ||
                            constant.byte_size > sizeof(constant.data) ||
                            constant.byte_size > sz)
                            break;
                        std::memcpy(bytes.data(), constant.data, constant.byte_size);
                        defined_func_const_globals.insert(gid);
                        break;
                    }
                }
            }
            if (unresolved)
                missing[gid].assign(sz, !defined_func_const_globals.count(gid));
            const_global_bytes[gid] = std::move(bytes);
            continue;
        }
        if (v.addrspace == kAddrSpaceConstant || v.is_constant_global) {
            std::vector<uint8_t> bytes(sz, 0u);
            if (unresolved)
                missing[gid].assign(sz, !v.is_constant_global || v.global_init_val == kInvalidId);
            if (v.global_init_val != kInvalidId)
                serialize_air_constant(mod,
                                       v.global_init_val,
                                       v.global_elem_type,
                                       bytes.data(),
                                       sz,
                                       unresolved ? missing[gid].data() : nullptr);
            const_global_bytes[gid] = std::move(bytes);
        }
    }

    for (const AirFunction &ctor : mod.functions) {
        if (ctor.is_declaration || ctor.blocks.empty() || ctor.name.find("_GLOBAL__sub_I_") != 0) {
            continue;
        }
        // Reuse shader arithmetic and Mesa's typed constant folding, including half and bfloat rounding.
        static const nir_shader_compiler_options options {};
        auto builder = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, nullptr);
        std::unique_ptr<nir_shader, decltype(&ralloc_free)> shader(builder.shader, ralloc_free);
        auto reflection = std::make_unique<NVAirReflection>();
        const AirEntryPoint entry {};
        std::string error;
        AirToNirConverter folder(mod, entry, ctor, opts, shader.get(), builder.impl, *reflection, error);
        folder.b.constant_fold_alu = true;
        if (!evaluate_constructor(
                folder, const_global_bytes, defined_func_const_globals, unresolved ? &missing : nullptr))
            return false;
    }
    if (unresolved) {
        for (const auto &[gid, flags] : missing)
            if (std::memchr(flags.data(), 1, flags.size()))
                unresolved->insert(gid);
    }
    return true;
}

nir_def *AirToNirConverter::ensure_const_global_backing(uint32_t gid) {
    auto git = const_global_bytes.find(gid);
    if (git == const_global_bytes.end() || !rodata_pool) {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "Missing constant storage";
        return nir_undef(&b, 1, 64);
    }
    // A pointer can escape through a select, a PHI, a call or memory. Give every materialized address a real VA.
    const auto &bytes = git->second;
    uint32_t off = 0u;
    auto rit = const_global_rodata_offsets.find(gid);
    if (rit == const_global_rodata_offsets.end()) {
        const auto &global = mod.values[gid];
        constexpr size_t word = sizeof(uint32_t);
        const size_t alignment = std::max<size_t>({word, global.align, mod.type_align_bytes(global.global_elem_type)});
        const size_t size = rodata_pool->size();
        if (alignment > NVAIR_SHADER_ALIGNMENT || (alignment & (alignment - 1)) || size > kMaxSectionBytes) {
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            err = "Unsupported constant storage layout";
            return nir_undef(&b, 1, 64);
        }
        const size_t aligned = (size + alignment - 1) & ~(alignment - 1);
        if (aligned > kMaxSectionBytes || bytes.size() > kMaxSectionBytes - aligned) {
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            err = "Constant storage exceeds section limit";
            return nir_undef(&b, 1, 64);
        }
        static_assert(kMaxSectionBytes % word == 0);
        off = static_cast<uint32_t>(aligned);
        rodata_pool->resize((aligned + bytes.size() + word - 1) & ~(word - 1), 0u);
        if (!bytes.empty()) {
            std::memcpy(rodata_pool->data() + aligned, bytes.data(), bytes.size());
        }
        const_global_rodata_offsets[gid] = off;
    } else {
        off = rit->second;
    }
    nir_def *rodata_base =
        emit_ldc(&b, 1, 64, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, static_cast<int>(NV_ROOT_CBUF_RODATA_VA_OFFSET)), 8);
    return (off > 0u) ? nir_iadd_imm(&b, rodata_base, static_cast<int64_t>(off)) : rodata_base;
}

nir_def *AirToNirConverter::const_global_address(uint32_t vid, const ConstGlobalPtr &ptr) {
    nir_def *base = ensure_const_global_backing(ptr.root_gid);
    if (ptr.is_static)
        return nir_iadd_imm(&b, base, ptr.static_byte_off);

    nir_def *addr = get_val(vid);
    if (addr->bit_size == 64u)
        return addr;
    // Private AIR pointers carry only 32 bits. Recover the in-object displacement before adding it to the full VA.
    nir_def *offset = nir_isub(&b, addr, nir_u2u32(&b, base));
    return nir_iadd(&b, base, nir_u2u64(&b, offset));
}

static bool const_gep_base(const AirValue &v, size_t &pos) {
    const auto &ops = v.expr_operands;
    if (v.expr_op == ConstOldGep || v.expr_op == ConstInboundsGep) {
        pos = ops.size() % 2;
    } else if (v.expr_op == ConstGep || v.expr_op == ConstOldInrangeGep) {
        pos = 2;
    } else if (v.expr_op == ConstInrangeGep) {
        // The range prefix carries its bit width followed by the two endpoints.
        if (ops.size() < 5 || ops[2] > 64)
            return false;
        pos = 5;
    } else {
        return false;
    }
    return ops.size() >= pos + 2 && (ops.size() - pos) % 2 == 0;
}

bool decode_const_gep(
    const AirModule &mod, const AirFunction &fn, const AirValue &v, uint32_t &out_base_vid, uint64_t &out_byte_off) {
    out_base_vid = kInvalidId;
    out_byte_off = 0;
    uint32_t cur_ty = kInvalidId;
    size_t pos = 0;
    const auto &ops = v.expr_operands;
    if (!const_gep_base(v, pos))
        return false;
    out_base_vid = ops[pos + 1];
    if (pos)
        cur_ty = ops[0];
    else if (ops[0] < mod.types.size())
        cur_ty = mod.types[ops[0]].elem_type;
    pos += 2;

    const bool shared = v.type_id < mod.types.size() && mod.types[v.type_id].addrspace == kAddrSpaceThreadgroup;
    bool overflow = false;
    auto add_offset = [&](int64_t index, uint64_t stride) {
        if (!shared) {
            out_byte_off += static_cast<uint64_t>(index) * stride;
            return;
        }
        int64_t term, sum;
        if (__builtin_mul_overflow(index, stride, &term) ||
            __builtin_add_overflow(static_cast<int64_t>(out_byte_off), term, &sum))
            overflow = true;
        else
            out_byte_off = static_cast<uint64_t>(sum);
    };
    size_t step = 0;
    while (pos + 1 < ops.size()) {
        const uint32_t idx_vid = ops[pos + 1];
        pos += 2;
        const AirValue *iv = get_value(mod, &fn, idx_vid);
        if (shared && (!iv || (iv->kind != ValueKind::ConstInt && iv->kind != ValueKind::ConstNull))) {
            overflow = true;
            break;
        }
        const int64_t idx = (iv && iv->kind == ValueKind::ConstInt) ? static_cast<int64_t>(iv->int_val) : 0;
        if (step == 0) {
            if (cur_ty < mod.types.size()) {
                add_offset(idx, mod.type_size_bytes(cur_ty));
            }
        } else if (cur_ty < mod.types.size()) {
            const AirType &t = mod.types[cur_ty];
            if (t.kind == TypeKind::Struct) {
                const uint32_t f = static_cast<uint32_t>(idx);
                add_offset(1, mod.struct_field_offset(cur_ty, f));
                cur_ty = (f < t.fields.size()) ? t.fields[f] : kInvalidId;
            } else if (t.kind == TypeKind::Array || t.kind == TypeKind::Vector) {
                add_offset(idx, mod.type_size_bytes(t.elem_type));
                cur_ty = t.elem_type;
            }
        }
        ++step;
    }
    if (overflow)
        out_byte_off = INT64_MIN;
    return out_base_vid != kInvalidId;
}

nir_def *AirToNirConverter::function_constant_defined(const AirInst &inst,
                                                      const std::unordered_set<uint32_t> &defined) {
    const unsigned bits = scalar_bit_size(mod, inst.type_id);
    uint32_t id = inst.operands.size() == 2 ? inst.operands[1] : kInvalidId;
    const auto *v = get_value(mod, &fn, id);
    // Typed AIR passes an i8 pointer via a bitcast or the first lane of a byte vector.
    for (size_t left = mod.values.size() + fn.local_values.size(); v && left; --left) {
        if (!is_pointer_type(mod, v->type_id) || mod.types[v->type_id].addrspace != kAddrSpaceConstant)
            break;
        if (v->kind == ValueKind::GlobalVar)
            return nir_imm_intN_t(&b, defined.contains(id), bits);
        if (v->kind != ValueKind::ConstExpr)
            break;
        const auto &ops = v->expr_operands;
        size_t base = 1;
        if (v->expr_op == ConstCast) {
            if (ops.size() != 3 || ops[0] != static_cast<uint32_t>(CastKind::BitCast))
                break;
        } else if (!const_gep_base(*v, base)) {
            break;
        }
        size_t i = base + 2;
        for (; i < ops.size(); i += 2) {
            const auto *index = get_value(mod, &fn, ops[i + 1]);
            if (!index ||
                (index->kind != ValueKind::ConstNull && index->kind != ValueKind::ConstInt) ||
                index->int_val != 0)
                break;
        }
        if (i != ops.size())
            break;
        id = ops[base + 1];
        v = get_value(mod, &fn, id);
        if (!v || v->type_id != ops[base])
            break;
    }
    fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
    err = "Invalid function constant pointer";
    return nir_undef(&b, 1, bits);
}

uint32_t AirToNirConverter::get_ptr_space(uint32_t vid) const {
    auto it = ptr_addrspace.find(vid);
    if (it != ptr_addrspace.end()) {
        return it->second;
    }
    const AirValue *v = get_value(mod, &fn, vid);
    if (!v) {
        return kAddrSpaceDevice;
    }
    const uint32_t space = is_pointer_type(mod, v->type_id) ? mod.types[v->type_id].addrspace : v->addrspace;
    if (space != kAddrSpaceGeneric)
        return space;
    if (v->kind == ValueKind::ConstExpr) {
        uint32_t base_vid = kInvalidId;
        uint64_t boff = 0;
        if (v->expr_op == ConstCast &&
            v->expr_operands.size() >= 3 &&
            static_cast<CastKind>(v->expr_operands[0]) != CastKind::IntToPtr) {
            return get_ptr_space(v->expr_operands[2]);
        }
        if (decode_const_gep(mod, fn, *v, base_vid, boff)) {
            return get_ptr_space(base_vid);
        }
    }
    return space;
}

bool AirToNirConverter::check_memory_access(uint32_t vid, bool write) {
    const uint32_t space = get_ptr_space(vid);
    if (space == kAddrSpaceGeneric ||
        (write && (space == kAddrSpaceConstant || hw_cbuf_ptrs.count(vid) || write_protected_ptrs.count(vid)))) {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = write ? "store to unresolved or read-only pointer" : "load from unresolved pointer";
        return false;
    }
    return true;
}

SharedRange AirToNirConverter::shared_global(uint32_t gid) {
    const auto key = std::make_pair(&mod, gid);
    if (auto it = shared_globals.find(key); it != shared_globals.end())
        return it->second;
    const auto &v = mod.values[gid];
    const uint64_t bytes = mod.type_size_bytes(v.global_elem_type);
    const uint64_t size = std::max<uint64_t>(4, bytes);
    // LDSM and 128-bit shared operations require 16-byte alignment.
    const uint64_t raw_align =
        std::max<uint64_t>({size >= 16 ? 16u : 4u, mod.type_align_bytes(v.global_elem_type), v.align});
    uint32_t align = 4;
    while (align < raw_align && align < 64)
        align <<= 1;
    const uint64_t offset = (uint64_t {nir->info.shared_size} + align - 1) & ~(uint64_t {align} - 1);
    if (offset > UINT16_MAX || size > UINT16_MAX - offset) {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "Threadgroup global exceeds the shared memory limit";
        return {};
    }
    nir->info.shared_size = static_cast<uint32_t>(offset + size);
    ptr_known_align[gid] = ptr_max_align[gid] = std::min(align, 16u);
    SharedRange range {static_cast<uint32_t>(offset), static_cast<uint32_t>(bytes)};
    shared_globals.emplace(key, range);
    return range;
}

nir_def *AirToNirConverter::materialize_const(const AirValue &v) {
    const unsigned comps = value_num_components(mod, v.type_id);
    const unsigned bits = scalar_bit_size(mod, v.type_id);

    if (v.kind == ValueKind::ConstNull || v.kind == ValueKind::ConstUndef) {
        return make_zero_def(&b, mod, v.type_id);
    }
    if (v.kind == ValueKind::ConstInt) {
        return nir_imm_intN_t(&b, static_cast<int64_t>(v.int_val), bits);
    }
    if (v.kind == ValueKind::ConstFloat) {
        nir_const_value cv {};
        if (bits == 16) {
            cv.u16 = static_cast<uint16_t>(v.float_bits & UINT16_MAX);
        } else if (bits == 32) {
            cv.u32 = static_cast<uint32_t>(v.float_bits & UINT32_MAX);
        } else {
            cv.u64 = v.float_bits;
        }
        return nir_build_imm(&b, 1, bits, &cv);
    }
    if (v.kind == ValueKind::ConstData) {
        nir_const_value cv[16] {};
        const unsigned n = std::min<unsigned>(comps, 16u);
        for (unsigned i = 0; i < n; ++i) {
            const uint64_t raw = (i < v.data_elems.size()) ? v.data_elems[i] : 0ULL;
            if (bits == 1)
                cv[i].b = (raw != 0);
            else if (bits == 8)
                cv[i].u8 = static_cast<uint8_t>(raw);
            else if (bits == 16)
                cv[i].u16 = static_cast<uint16_t>(raw);
            else if (bits == 32)
                cv[i].u32 = static_cast<uint32_t>(raw);
            else
                cv[i].u64 = raw;
        }
        return nir_build_imm(&b, n, bits, cv);
    }
    if (v.kind == ValueKind::ConstAggregate && !v.elements.empty()) {
        nir_def *ch[16] {};
        const unsigned n = std::min<unsigned>(static_cast<unsigned>(v.elements.size()), 16u);
        for (unsigned i = 0; i < n; ++i) {
            ch[i] = get_val(v.elements[i]);
        }
        return nir_vec(&b, ch, n);
    }
    if (v.kind == ValueKind::GlobalVar) {
        const uint32_t gid = static_cast<uint32_t>(&v - mod.values.data());
        if (v.name.find("__air_sampler_state") == 0 && v.global_init_val != kInvalidId) {
            uint64_t raw_bits = 0ULL;
            // Older AIR bitcode emits scalar ConstInt i64 while newer AIR emits ConstData arrays.
            if (extract_inline_sampler_bits(mod, v.global_init_val, raw_bits)) {
                uint32_t slot = NV_ROOT_CBUF_MAX_INLINE_SAMPLERS;
                for (uint32_t i = 0; i < refl.num_inline_samplers; ++i) {
                    if (refl.inline_samplers[i].raw_bits == raw_bits) {
                        slot = i;
                        break;
                    }
                }
                if (slot == NV_ROOT_CBUF_MAX_INLINE_SAMPLERS &&
                    refl.num_inline_samplers < NV_ROOT_CBUF_MAX_INLINE_SAMPLERS) {
                    slot = refl.num_inline_samplers++;
                    refl.inline_samplers[slot] = decode_air_inline_sampler(raw_bits);
                }
                if (slot == NV_ROOT_CBUF_MAX_INLINE_SAMPLERS) {
                    err = "too many inline samplers";
                    fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                    return nir_undef(&b, 1, 32);
                }
                const uint32_t off = NV_ROOT_CBUF_INLINE_SAMPLERS_OFFSET + slot * 4u;
                return emit_ldc(&b, 1, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, static_cast<int>(off)), 4);
            }
        }
        if (v.addrspace == kAddrSpaceThreadgroup) {
            const auto range = shared_global(gid);
            return nir_imm_int(&b, range.offset);
        }
        if (const_global_bytes.count(gid)) {
            nir_def *base = ensure_const_global_backing(gid);
            return coerce_bits(&b, base, bits, false);
        }
        return nir_imm_int64(&b, 0);
    }
    if (v.kind == ValueKind::ConstExpr) {
        if (v.expr_op == ConstCast && v.expr_operands.size() >= 3) {
            nir_def *src = get_val(v.expr_operands[2]);
            return lower_cast(static_cast<CastKind>(v.expr_operands[0]), src, v.type_id);
        }
        uint32_t base_vid = kInvalidId;
        uint64_t byte_off = 0;
        if (decode_const_gep(mod, fn, v, base_vid, byte_off)) {
            const uint32_t aspace = get_ptr_space(base_vid);
            const unsigned ptr_bits = is_32bit_addrspace(aspace) ? 32u : 64u;
            nir_def *base = coerce_bits(&b, get_val(base_vid), ptr_bits, false);
            if (aspace == kAddrSpaceThreadgroup && byte_off) {
                nir_def *sum = nir_iadd_imm(&b, nir_u2u64(&b, base), byte_off);
                nir_def *valid =
                    nir_iand(&b, nir_ult_imm(&b, base, UINT16_MAX + 1u), nir_ult_imm(&b, sum, UINT16_MAX + 1u));
                return nir_bcsel(&b, valid, nir_u2u32(&b, sum), nir_imm_int(&b, -1));
            }
            if (byte_off != 0) {
                base = nir_iadd(&b, base, nir_imm_intN_t(&b, static_cast<int64_t>(byte_off), ptr_bits));
            }
            return coerce_bits(&b, base, bits, false);
        }
    }
    return make_zero_def(&b, mod, v.type_id);
}

nir_def *AirToNirConverter::lookup_function_constant(uint32_t fc_index, uint32_t elem_ty) {
    const unsigned comps = value_num_components(mod, elem_ty);
    const unsigned bits = scalar_bit_size(mod, elem_ty);
    nir_const_value cv[16] {};
    if (opts && opts->function_constants) {
        for (uint32_t i = 0; i < opts->num_function_constants; ++i) {
            if (opts->function_constants[i].index == fc_index) {
                const uint8_t *p = opts->function_constants[i].data;
                const uint32_t sz = opts->function_constants[i].byte_size;
                const unsigned elem_bytes = (bits + 7u) / 8u;
                for (unsigned c = 0; c < comps && c < 16; ++c) {
                    uint64_t raw = 0;
                    if ((c + 1) * elem_bytes <= sz && elem_bytes <= 8) {
                        std::memcpy(&raw, p + c * elem_bytes, elem_bytes);
                    }
                    if (bits == 1)
                        cv[c].b = (raw != 0);
                    else if (bits == 8)
                        cv[c].u8 = static_cast<uint8_t>(raw);
                    else if (bits == 16)
                        cv[c].u16 = static_cast<uint16_t>(raw);
                    else if (bits == 32)
                        cv[c].u32 = static_cast<uint32_t>(raw);
                    else
                        cv[c].u64 = raw;
                }
                break;
            }
        }
    }
    return nir_build_imm(&b, comps, bits, cv);
}

AggLeafMeta AirToNirConverter::capture_leaf_meta(uint32_t vid) {
    AggLeafMeta m;
    if (get_ptr_space(vid) == kAddrSpaceThreadgroup)
        m.shared = shared_range(vid);
    auto alit = ptr_known_align.find(vid);
    if (alit != ptr_known_align.end()) {
        m.known_align = alit->second;
    }
    auto malit = ptr_max_align.find(vid);
    if (malit != ptr_max_align.end()) {
        m.max_align = malit->second;
    }
    m.is_readonly = (readonly_ptrs.count(vid) > 0);
    auto tit = handle_tex_slot.find(vid);
    if (tit != handle_tex_slot.end()) {
        m.tex_slot = tit->second;
    }
    auto sit = handle_samp_slot.find(vid);
    if (sit != handle_samp_slot.end()) {
        m.samp_slot = sit->second;
    }
    auto svit = stage_in_vars.find(vid);
    if (svit != stage_in_vars.end()) {
        m.stage_in = svit->second;
    }
    return m;
}

void AirToNirConverter::materialize_const_agg(const AirValue *v, uint32_t ty_id, AggValue &out, int depth) {
    if (out.fields.size() >= kMaxAggLeaves) {
        return;
    }
    if (depth > kMaxAggregateDepth || ty_id >= mod.types.size()) {
        out.fields.push_back(make_zero_def(&b, mod, ty_id));
        out.meta.emplace_back();
        return;
    }
    const AirType &t = mod.types[ty_id];
    if (t.kind == TypeKind::Struct) {
        for (size_t i = 0; i < t.fields.size() && out.fields.size() < kMaxAggLeaves; ++i) {
            const uint32_t fty = t.fields[i];
            if (v && v->kind == ValueKind::ConstAggregate && i < v->elements.size()) {
                const uint32_t ev_id = v->elements[i];
                if (is_aggregate_type(mod, fty)) {
                    materialize_const_agg(get_value(mod, &fn, ev_id), fty, out, depth + 1);
                } else {
                    out.fields.push_back(get_val(ev_id));
                    out.meta.push_back(capture_leaf_meta(ev_id));
                }
            } else {
                materialize_const_agg(nullptr, fty, out, depth + 1);
            }
        }
        return;
    }
    if (t.kind == TypeKind::Array) {
        if (v && v->kind == ValueKind::ConstData) {
            if (v->data_elems.size() != t.num_elems ||
                t.elem_type >= mod.types.size() ||
                is_aggregate_type(mod, t.elem_type) ||
                mod.types[t.elem_type].kind == TypeKind::Vector ||
                t.num_elems > kMaxAggLeaves - out.fields.size()) {
                fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                err = "Invalid constant array layout";
                return;
            }
            const unsigned bits = scalar_bit_size(mod, t.elem_type);
            for (uint64_t raw : v->data_elems) {
                out.fields.push_back(nir_imm_intN_t(&b, raw, bits));
                out.meta.emplace_back();
            }
            return;
        }
        const uint64_t n = std::min<uint64_t>(t.num_elems, kMaxAggLeaves);
        for (uint64_t i = 0; i < n && out.fields.size() < kMaxAggLeaves; ++i) {
            if (v && v->kind == ValueKind::ConstAggregate && i < v->elements.size()) {
                const uint32_t ev_id = v->elements[static_cast<size_t>(i)];
                if (is_aggregate_type(mod, t.elem_type)) {
                    materialize_const_agg(get_value(mod, &fn, ev_id), t.elem_type, out, depth + 1);
                } else {
                    out.fields.push_back(get_val(ev_id));
                    out.meta.push_back(capture_leaf_meta(ev_id));
                }
            } else {
                materialize_const_agg(nullptr, t.elem_type, out, depth + 1);
            }
        }
        return;
    }
    out.fields.push_back(make_zero_def(&b, mod, ty_id));
    out.meta.emplace_back();
}

AirToNirConverter::OversizedAggSlot AirToNirConverter::allocate_scratch_agg(uint32_t type) {
    const uint64_t bytes = mod.type_size_bytes(type);
    const uint32_t offset = alloc_scratch(bytes);
    if (offset == kInvalidId)
        return {};
    return {offset, static_cast<uint32_t>(bytes), type};
}

AggValue AirToNirConverter::load_scratch_agg(uint32_t type, uint32_t offset) {
    if (agg_leaf_count(mod, type) > kMaxAggLeaves) {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "aggregate exceeds the dense SSA limit";
        return {};
    }
    std::vector<uint32_t> types;
    std::vector<uint64_t> offsets;
    flatten_agg_leaves(mod, type, types, &offsets);
    AggValue result;
    result.fields.reserve(types.size());
    result.meta.resize(types.size());
    for (size_t i = 0; i < types.size(); ++i) {
        const auto address = offset + static_cast<uint32_t>(offsets[i]);
        result.fields.push_back(emit_load_scratch(&b,
                                                  value_num_components(mod, types[i]),
                                                  scalar_bit_size(mod, types[i]),
                                                  nir_imm_int(&b, static_cast<int>(address)),
                                                  align_for_byte_offset(4u, address)));
    }
    return result;
}

AggValue AirToNirConverter::get_agg_val(uint32_t vid) {
    if (fatal_status != NVAIR_OK)
        return {};
    const AirValue *v = get_value(mod, &fn, vid);
    // Oversized values must stay in scratch. A truncated field list can lose a live pointer.
    if (v && agg_leaf_count(mod, v->type_id) > kMaxAggLeaves) {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "Cannot flatten oversized AIR aggregate";
        return {};
    }
    if (auto it = oversized_agg_slots.find(vid); it != oversized_agg_slots.end())
        return load_scratch_agg(it->second.type_id, it->second.scratch_off);
    auto it = agg_map.find(vid);
    if (it != agg_map.end()) {
        return it->second;
    }
    auto vit = cross_agg_vars.find(vid);
    if (vit != cross_agg_vars.end()) {
        AggValue av;
        av.fields.reserve(vit->second.size());
        for (nir_variable *var : vit->second) {
            av.fields.push_back(nir_load_var(&b, var));
        }
        auto mit = cross_agg_meta.find(vid);
        if (mit != cross_agg_meta.end()) {
            av.meta = mit->second;
        }
        if (av.meta.size() < av.fields.size()) {
            av.meta.resize(av.fields.size());
        }
        return av;
    }
    AggValue av;
    if (v && is_aggregate_type(mod, v->type_id)) {
        materialize_const_agg(v, v->type_id, av);
        return av;
    }
    av.fields.push_back(get_val(vid));
    av.meta.push_back(capture_leaf_meta(vid));
    return av;
}

void AirToNirConverter::create_cross_var(uint32_t vid,
                                         uint32_t ty_id,
                                         bool init_zero,
                                         std::vector<std::pair<nir_variable *, uint32_t>> *deferred_zero) {
    if (ty_id >= mod.types.size()) {
        return;
    }
    const AirType &t = mod.types[ty_id];
    if (t.kind == TypeKind::Void) {
        return;
    }
    if (is_aggregate_type(mod, ty_id)) {
        if (cross_agg_vars.count(vid)) {
            return;
        }
        std::vector<uint32_t> leaf_tys;
        flatten_agg_leaves(mod, ty_id, leaf_tys);
        std::vector<nir_variable *> vars;
        vars.reserve(leaf_tys.size());
        for (uint32_t lty : leaf_tys) {
            nir_variable *v = nir_local_variable_create(b.impl, air_type_to_glsl(mod, lty), "agg_tmp");
            nir_def *z = make_zero_def(&b, mod, lty);
            store_var_typed(&b, v, z);
            vars.push_back(v);
        }
        cross_agg_vars[vid] = std::move(vars);
        return;
    }
    if (cross_vars.count(vid)) {
        return;
    }
    nir_variable *v = nir_local_variable_create(b.impl, air_type_to_glsl(mod, ty_id), "ssa_tmp");
    if (init_zero) {
        nir_def *z = make_zero_def(&b, mod, ty_id);
        store_var_typed(&b, v, z);
    } else if (deferred_zero) {
        deferred_zero->push_back({v, ty_id});
    }
    cross_vars[vid] = v;
}

nir_def *AirToNirConverter::lower_binop(BinOpKind op, nir_def *lhs, nir_def *rhs, uint32_t flags) {
    const bool is_fp = (op == BinOpKind::FAdd ||
                        op == BinOpKind::FSub ||
                        op == BinOpKind::FMul ||
                        op == BinOpKind::FDiv ||
                        op == BinOpKind::FRem);
    if (lhs->num_components != rhs->num_components) {
        rhs = resize_vec(&b, rhs, lhs->num_components);
    }
    if (lhs->bit_size != rhs->bit_size && op != BinOpKind::Shl && op != BinOpKind::LShr && op != BinOpKind::AShr) {
        rhs = is_fp ? nir_f2fN(&b, rhs, lhs->bit_size) : coerce_bits(&b, rhs, lhs->bit_size, false);
    }
    const uint32_t saved_fp = b.fp_math_ctrl;
    if (is_fp) {
        b.fp_math_ctrl = air_fmf_to_nir_fp_ctrl(flags);
    }
    nir_def *res = lhs;
    switch (op) {
    case BinOpKind::Add:
        res = nir_iadd(&b, lhs, rhs);
        if (nir_def_is_alu(res)) {
            auto *add = nir_def_as_alu(res);
            add->no_unsigned_wrap = flags & 1u;
            add->no_signed_wrap = flags & 2u;
        }
        break;
    case BinOpKind::Sub:
        res = nir_isub(&b, lhs, rhs);
        break;
    case BinOpKind::Mul:
        res = nir_imul(&b, lhs, rhs);
        break;
    case BinOpKind::UDiv:
        res = nir_udiv(&b, lhs, rhs);
        break;
    case BinOpKind::SDiv:
        res = nir_idiv(&b, lhs, rhs);
        break;
    case BinOpKind::URem:
        res = nir_umod(&b, lhs, rhs);
        break;
    case BinOpKind::SRem:
        res = nir_irem(&b, lhs, rhs);
        break;
    case BinOpKind::Shl:
        res = nir_ishl(&b, lhs, coerce_bits(&b, rhs, 32, false));
        break;
    case BinOpKind::LShr:
        if (lhs->bit_size == 64 &&
            lhs->num_components == 1 &&
            nir_src_is_const(nir_src_for_ssa(rhs)) &&
            nir_src_as_uint(nir_src_for_ssa(rhs)) == 32) {
            res = nir_u2u64(&b, nir_unpack_64_2x32_split_y(&b, lhs));
        } else {
            res = nir_ushr(&b, lhs, coerce_bits(&b, rhs, 32, false));
        }
        break;
    case BinOpKind::AShr:
        res = nir_ishr(&b, lhs, coerce_bits(&b, rhs, 32, false));
        break;
    case BinOpKind::And:
        res = nir_iand(&b, lhs, rhs);
        break;
    case BinOpKind::Or:
        res = nir_ior(&b, lhs, rhs);
        break;
    case BinOpKind::Xor:
        res = nir_ixor(&b, lhs, rhs);
        break;
    case BinOpKind::FAdd:
        res = nir_fadd(&b, lhs, rhs);
        break;
    case BinOpKind::FSub:
        res = nir_fsub(&b, lhs, rhs);
        break;
    case BinOpKind::FMul:
        res = nir_fmul(&b, lhs, rhs);
        break;
    case BinOpKind::FDiv:
        res = divide(lhs, rhs, flags & (Fast | AllowReciprocal));
        break;
    case BinOpKind::FRem:
        res = nir_frem(&b, lhs, rhs);
        break;
    default:
        break;
    }
    b.fp_math_ctrl = saved_fp;
    return res;
}

nir_def *AirToNirConverter::divide(nir_def *num, nir_def *den, bool reciprocal) {
    // NAK lowers division to a reciprocal that can overflow even when the half quotient is finite.
    const unsigned bits = num->bit_size;
    const unsigned workBits = std::max<unsigned>(bits, nir_alu_type_get_type_size(nir_type_float32));
    num = convert_float_width(num, workBits);
    den = convert_float_width(den, workBits);
    nir_def *quotient = reciprocal && workBits == 32u ? nir_fmul(&b, num, nir_frcp(&b, den)) : nir_fdiv(&b, num, den);
    return convert_float_width(quotient, bits);
}

nir_def *AirToNirConverter::convert_float_width(nir_def *src, unsigned bits) {
    if (src->bit_size == bits)
        return src;

    // Widening a half must preserve the rounding performed when its value was produced.
    const unsigned half_bits = nir_alu_type_get_type_size(nir_type_float16);
    const uint32_t saved = b.fp_math_ctrl;
    if (src->bit_size == half_bits || bits == half_bits)
        b.fp_math_ctrl = nir_fp_no_fast_math;
    nir_def *result = nir_f2fN(&b, src, bits);
    b.fp_math_ctrl = saved;
    return result;
}

nir_def *AirToNirConverter::lower_cast(CastKind ck, nir_def *src, uint32_t dst_ty, uint32_t src_ty) {
    const unsigned dst_bits = scalar_bit_size(mod, dst_ty);
    const unsigned dst_comps = value_num_components(mod, dst_ty);
    const bool src_bf16 = is_bfloat_type(src_ty);
    const bool dst_bf16 = is_bfloat_type(dst_ty);
    switch (ck) {
    case CastKind::Trunc:
        if (dst_bits == 1 && src->bit_size > 1) {
            return nir_ine_imm(&b, nir_iand_imm(&b, src, 1), 0);
        }
        return coerce_bits(&b, src, dst_bits, false);
    case CastKind::ZExt:
        return coerce_bits(&b, src, dst_bits, false);
    case CastKind::SExt:
        return coerce_bits(&b, src, dst_bits, true);
    case CastKind::FPToUI: {
        nir_def *fsrc = src_bf16 ? bf16_to_f32(src) : src;
        return (dst_bits == 1) ? nir_fneu_imm(&b, fsrc, 0.0) : nir_f2uN(&b, fsrc, dst_bits);
    }
    case CastKind::FPToSI: {
        nir_def *fsrc = src_bf16 ? bf16_to_f32(src) : src;
        return (dst_bits == 1) ? nir_fneu_imm(&b, fsrc, 0.0) : nir_f2iN(&b, fsrc, dst_bits);
    }
    case CastKind::UIToFP: {
        const unsigned fbits = dst_bf16 ? 32u : dst_bits;
        nir_def *f = (src->bit_size == 1) ? nir_b2fN(&b, src, fbits) : nir_u2fN(&b, src, fbits);
        return dst_bf16 ? f32_to_bf16(f) : f;
    }
    case CastKind::SIToFP: {
        const unsigned fbits = dst_bf16 ? 32u : dst_bits;
        nir_def *f = (src->bit_size == 1)
                         ? nir_bcsel(&b, src, nir_imm_floatN_t(&b, -1.0, fbits), nir_imm_floatN_t(&b, 0.0, fbits))
                         : nir_i2fN(&b, src, fbits);
        return dst_bf16 ? f32_to_bf16(f) : f;
    }
    case CastKind::FPTrunc:
    case CastKind::FPExt: {
        nir_def *fsrc = src_bf16 ? bf16_to_f32(src) : src;
        const auto valid_fp_bits = [](unsigned bits) { return bits == 16u || bits == 32u || bits == 64u; };
        const unsigned target_bits = dst_bf16 ? 32u : dst_bits;
        if (!valid_fp_bits(fsrc->bit_size) || !valid_fp_bits(target_bits)) {
            err = "unsupported floating-point cast bit width";
            fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
            return make_zero_def(&b, mod, dst_ty);
        }
        if (dst_bf16) {
            nir_def *f32 = (fsrc->bit_size == 32u) ? fsrc : nir_f2f32(&b, fsrc);
            return f32_to_bf16(f32);
        }
        return convert_float_width(fsrc, dst_bits);
    }
    case CastKind::PtrToInt:
    case CastKind::IntToPtr:
    case CastKind::AddrSpaceCast:
        return coerce_bits(&b, src, dst_bits, false);
    case CastKind::BitCast: {
        if (src->num_components * src->bit_size == dst_comps * dst_bits) {
            return nir_bitcast_vector(&b, src, dst_bits);
        }
        return coerce_bits(&b, src, dst_bits, false);
    }
    default:
        return src;
    }
}

nir_def *AirToNirConverter::lower_cmp(uint32_t pred, bool is_fcmp, nir_def *lhs, nir_def *rhs) {
    if (lhs->num_components != rhs->num_components) {
        rhs = resize_vec(&b, rhs, lhs->num_components);
    }
    if (lhs->bit_size != rhs->bit_size) {
        rhs = is_fcmp ? nir_f2fN(&b, rhs, lhs->bit_size) : coerce_bits(&b, rhs, lhs->bit_size, false);
    }
    if (!is_fcmp) {
        switch (pred) {
        case ICmpEq:
            return nir_ieq(&b, lhs, rhs);
        case ICmpNe:
            return nir_ine(&b, lhs, rhs);
        case ICmpUgt:
            return nir_ult(&b, rhs, lhs);
        case ICmpUge:
            return nir_uge(&b, lhs, rhs);
        case ICmpUlt:
            return nir_ult(&b, lhs, rhs);
        case ICmpUle:
            return nir_uge(&b, rhs, lhs);
        case ICmpSgt:
            return nir_ilt(&b, rhs, lhs);
        case ICmpSge:
            return nir_ige(&b, lhs, rhs);
        case ICmpSlt:
            return nir_ilt(&b, lhs, rhs);
        case ICmpSle:
            return nir_ige(&b, rhs, lhs);
        default:
            return nir_ieq(&b, lhs, rhs);
        }
    }
    switch (pred) {
    case FCmpFalse:
        return nir_imm_bool(&b, false);
    case FCmpOeq:
        return nir_feq(&b, lhs, rhs);
    case FCmpOgt:
        return nir_flt(&b, rhs, lhs);
    case FCmpOge:
        return nir_fge(&b, lhs, rhs);
    case FCmpOlt:
        return nir_flt(&b, lhs, rhs);
    case FCmpOle:
        return nir_fge(&b, rhs, lhs);
    case FCmpOne:
        return nir_iand(&b, nir_iand(&b, nir_feq(&b, lhs, lhs), nir_feq(&b, rhs, rhs)), nir_fneu(&b, lhs, rhs));
    case FCmpOrd:
        return nir_iand(&b, nir_feq(&b, lhs, lhs), nir_feq(&b, rhs, rhs));
    case FCmpUno:
        return nir_ior(&b, nir_fneu(&b, lhs, lhs), nir_fneu(&b, rhs, rhs));
    case FCmpUeq:
        return nir_fequ(&b, lhs, rhs);
    case FCmpUgt:
        return nir_fltu(&b, rhs, lhs);
    case FCmpUge:
        return nir_fgeu(&b, lhs, rhs);
    case FCmpUlt:
        return nir_fltu(&b, lhs, rhs);
    case FCmpUle:
        return nir_fgeu(&b, rhs, lhs);
    case FCmpUne:
        return nir_fneu(&b, lhs, rhs);
    case FCmpTrue:
        return nir_imm_bool(&b, true);
    default:
        return nir_feq(&b, lhs, rhs);
    }
}

bool AirToNirConverter::resolve_const_global_ptr(uint32_t vid, ConstGlobalPtr &out) const {
    auto it = const_global_ptrs.find(vid);
    if (it != const_global_ptrs.end()) {
        out = it->second;
        return true;
    }
    if (const_global_bytes.count(vid)) {
        out.root_gid = vid;
        out.static_byte_off = 0;
        out.is_static = true;
        return true;
    }
    const AirValue *v = get_value(mod, &fn, vid);
    if (v && v->kind == ValueKind::ConstExpr) {
        if (v->expr_op == ConstCast && v->expr_operands.size() >= 3) {
            return resolve_const_global_ptr(v->expr_operands[2], out);
        }
        uint32_t base_vid = kInvalidId;
        uint64_t boff = 0;
        if (decode_const_gep(mod, fn, *v, base_vid, boff)) {
            ConstGlobalPtr base_info;
            if (resolve_const_global_ptr(base_vid, base_info)) {
                out = base_info;
                if (out.is_static) {
                    out.static_byte_off += boff;
                }
                return true;
            }
        }
    }
    return false;
}

nir_def *AirToNirConverter::shared_condition(uint32_t vid, nir_def *&addr, nir_def *bytes, bool whole) {
    const auto range = shared_range(vid);
    nir_def *size;
    nir_def *relative;
    if (range.offset != kInvalidId) {
        size = nir_imm_int64(&b, range.size);
        // A direct GEP still has its wide displacement. Only the guarded memory instruction needs the narrow address.
        if (auto it = shared_displacements.find(addr); it != shared_displacements.end()) {
            relative = it->second;
            addr = nir_iadd_imm(&b, nir_u2u32(&b, relative), range.offset);
        } else {
            // A merged pointer carries a 32-bit offset. Any borrow exceeds the 16-bit allocation limit.
            relative = nir_u2u64(&b, nir_iadd_imm(&b, addr, -static_cast<int64_t>(range.offset)));
        }
    } else {
        // Ordinary opaque accesses are checked after SSA folding. Composite operations need one decision.
        if (!whole || dynamic_shared)
            return nullptr;
        if (!shared_capacity)
            shared_capacity = nir_local_variable_create(b.impl, glsl_uint_type(), nullptr);
        size = nir_u2u64(&b, nir_load_var(&b, shared_capacity));
        relative = nir_u2u64(&b, addr);
    }
    bytes = coerce_bits(&b, bytes, 64, false);
    nir_def *last = nir_isub(&b, size, bytes);
    return nir_iand(&b, nir_uge(&b, size, bytes), nir_ult(&b, relative, nir_iadd_imm(&b, last, 1)));
}

nir_if *AirToNirConverter::begin_shared(uint32_t vid, nir_def *&addr, uint64_t bytes, bool whole) {
    nir_def *valid = shared_condition(vid, addr, nir_imm_int64(&b, bytes), whole);
    return valid ? nir_push_if(&b, valid) : nullptr;
}

nir_def *AirToNirConverter::end_shared(nir_if *guard, nir_def *value) {
    if (!guard)
        return value;
    nir_def *zero = nullptr;
    if (value) {
        nir_push_else(&b, guard);
        zero = nir_imm_zero(&b, value->num_components, value->bit_size);
    }
    nir_pop_if(&b, guard);
    if (!dynamic_shared) {
        nir_foreach_block_in_cf_node(block, &guard->cf_node) {
            nir_foreach_instr(ins, block) {
                if (ins->type != nir_instr_type_intrinsic)
                    continue;
                auto *op = nir_instr_as_intrinsic(ins);
                if (is_shared_access(op->intrinsic))
                    nir_intrinsic_set_access(
                        op, static_cast<gl_access_qualifier>(nir_intrinsic_access(op) | ACCESS_IN_BOUNDS));
            }
        }
    }
    return value ? nir_if_phi(&b, value, zero) : nullptr;
}

nir_def *AirToNirConverter::lower_gep(const AirInst &inst) {
    const uint32_t base_vid = inst.operands[0];
    const uint32_t aspace = get_ptr_space(base_vid);
    auto smit = scratch_ptr_mask.find(base_vid);
    const uint64_t smask = (smit != scratch_ptr_mask.end()) ? smit->second : 0ULL;
    bool gep_has_dynamic_idx = false;
    ConstGlobalPtr cg_info;
    const bool is_const_global = resolve_const_global_ptr(base_vid, cg_info);
    auto hcit = hw_cbuf_ptrs.find(base_vid);
    const bool is_hw_cbuf = (hcit != hw_cbuf_ptrs.end());
    const unsigned ptr_bits = (is_32bit_addrspace(aspace) || is_hw_cbuf) ? 32u : 64u;

    nir_def *addr = coerce_bits(&b, get_val(base_vid), ptr_bits, false);
    uint32_t cur_ty = inst.explicit_type_id;
    uint64_t total_const_off = 0;
    const auto range = aspace == kAddrSpaceThreadgroup ? shared_range(base_vid) : SharedRange {};
    const bool check_shared = aspace == kAddrSpaceThreadgroup && (!dynamic_shared || range.offset != kInvalidId);
    const uint32_t origin = range.offset == kInvalidId ? 0 : range.offset;
    nir_def *valid = nullptr;
    if (check_shared) {
        valid = nir_ult_imm(&b, addr, UINT16_MAX + 1u);
        addr = nir_iadd_imm(&b, nir_u2u64(&b, addr), -static_cast<int64_t>(origin));
    }
    auto shared_term = [&](nir_def *index, uint64_t stride) {
        index = coerce_bits(&b, index, 64, true);
        if (stride > INT64_MAX) {
            valid = nir_iand(&b, valid, nir_ieq_imm(&b, index, 0));
        } else if (stride > 1) {
            nir_def *positive = nir_ult_imm(&b, index, INT64_MAX / stride + 1);
            nir_def *negative = nir_uge_imm(&b, index, INT64_MIN / static_cast<int64_t>(stride));
            valid = nir_iand(&b, valid, nir_ior(&b, positive, negative));
        }
        nir_def *term = nir_imul_imm(&b, index, stride);
        nir_def *sum = nir_iadd(&b, addr, term);
        // A signed sum overflows only if its sign differs from both operands.
        nir_def *changed = nir_iand(&b, nir_ixor(&b, addr, sum), nir_ixor(&b, term, sum));
        valid = nir_iand(&b, valid, nir_ige_imm(&b, changed, 0));
        addr = sum;
    };

    auto peel_index_offset = [ptr_bits](nir_def *v32, bool is_zext, uint64_t &out_const) -> nir_def * {
        if (!v32 || v32->bit_size != 32u || v32->num_components != 1u) {
            return v32;
        }
        nir_instr *ins = nir_def_instr(v32);
        if (ins->type != nir_instr_type_alu) {
            return v32;
        }
        nir_alu_instr *alu = nir_instr_as_alu(ins);
        const bool no_wrap =
            ptr_bits == 64u && alu->op == nir_op_iadd && (is_zext ? alu->no_unsigned_wrap : alu->no_signed_wrap);
        if (alu->op != nir_op_ior && !no_wrap) {
            return v32;
        }
        nir_def *var_side = nullptr;
        uint64_t cval = 0;
        if (nir_src_is_const(alu->src[1].src)) {
            var_side = alu->src[0].src.ssa;
            cval = nir_src_as_uint(alu->src[1].src);
        } else if (nir_src_is_const(alu->src[0].src)) {
            var_side = alu->src[1].src.ssa;
            cval = nir_src_as_uint(alu->src[0].src);
        } else {
            return v32;
        }
        if (!var_side || var_side->bit_size != 32u || var_side->num_components != 1u || !nir_def_is_alu(var_side)) {
            return v32;
        }
        nir_alu_instr *valu = nir_def_as_alu(var_side);
        if (no_wrap) {
            // Share a scaled record base only when the addition commutes with the index extension.
            if (valu->op != nir_op_imul && valu->op != nir_op_ishl) {
                return v32;
            }
            out_const = is_zext ? cval : static_cast<int32_t>(cval);
            return var_side;
        }
        // Bit 31 must stay clear so signed and unsigned extensions agree without carry.
        if (cval == 0 || (cval & (uint64_t {1} << 31)) != 0ULL) {
            return v32;
        }
        if (valu->op == nir_op_ishl && nir_src_is_const(valu->src[1].src)) {
            const uint64_t sh = nir_src_as_uint(valu->src[1].src) & 31u;
            if (sh > 0 && sh < 32 && cval < (1ULL << sh)) {
                out_const = cval;
                return var_side;
            }
        } else if (valu->op == nir_op_iand) {
            uint64_t mask = 0;
            bool has_mask = false;
            if (nir_src_is_const(valu->src[1].src)) {
                mask = nir_src_as_uint(valu->src[1].src);
                has_mask = true;
            } else if (nir_src_is_const(valu->src[0].src)) {
                mask = nir_src_as_uint(valu->src[0].src);
                has_mask = true;
            }
            if (has_mask && (mask & cval) == 0ULL) {
                out_const = cval;
                return var_side;
            }
        }
        return v32;
    };

    auto add_dynamic_gep_term = [&](uint32_t idx_vid, uint64_t stride) {
        if (ptr_bits == 64u) {
            nir_def *raw = get_val(idx_vid);
            nir_def *src32 = nullptr;
            bool is_zext = false;
            if (raw->bit_size == 64u && raw->num_components == 1u) {
                nir_instr *rins = nir_def_instr(raw);
                if (rins->type == nir_instr_type_alu) {
                    nir_alu_instr *ralu = nir_instr_as_alu(rins);
                    if (ralu->op == nir_op_u2u64 && ralu->src[0].src.ssa->bit_size <= 32u) {
                        nir_def *s = nir_channel(&b, ralu->src[0].src.ssa, ralu->src[0].swizzle[0]);
                        src32 = (s->bit_size < 32u) ? nir_u2u32(&b, s) : s;
                        is_zext = true;
                    } else if (ralu->op == nir_op_i2i64 && ralu->src[0].src.ssa->bit_size <= 32u) {
                        nir_def *s = nir_channel(&b, ralu->src[0].src.ssa, ralu->src[0].swizzle[0]);
                        src32 = (s->bit_size < 32u) ? nir_i2i32(&b, s) : s;
                        is_zext = false;
                    }
                }
            } else if (raw->bit_size <= 32u && raw->num_components == 1u) {
                // LLVM GEP indices narrower than pointer size are sign-extended.
                src32 = (raw->bit_size < 32u) ? nir_i2i32(&b, raw) : raw;
                is_zext = false;
            }

            if (src32) {
                uint64_t peeled_c = 0;
                nir_def *base32 = peel_index_offset(src32, is_zext, peeled_c);
                if (peeled_c != 0) {
                    total_const_off += peeled_c * stride;
                    src32 = base32;
                }
                const bool is_pow2 = (stride & (stride - 1ULL)) == 0ULL;
                nir_def *byte_off = nullptr;
                if (stride == 1ULL) {
                    byte_off = is_zext ? nir_u2u64(&b, src32) : nir_i2i64(&b, src32);
                } else if (is_pow2) {
                    const unsigned sh = static_cast<unsigned>(__builtin_ctzll(stride));
                    nir_def *ext = is_zext ? nir_u2u64(&b, src32) : nir_i2i64(&b, src32);
                    byte_off = nir_ishl_imm(&b, ext, sh);
                } else if (is_zext && stride <= UINT32_MAX) {
                    byte_off = nir_umul_2x32_64(&b, src32, nir_imm_int(&b, static_cast<int>(stride)));
                } else if (!is_zext && stride <= INT32_MAX) {
                    byte_off = nir_imul_2x32_64(&b, src32, nir_imm_int(&b, static_cast<int>(stride)));
                } else {
                    nir_def *ext = is_zext ? nir_u2u64(&b, src32) : nir_i2i64(&b, src32);
                    byte_off = nir_imul(&b, ext, nir_imm_int64(&b, static_cast<int64_t>(stride)));
                }
                addr = nir_iadd(&b, addr, byte_off);
                return;
            }
        }
        nir_def *idx = coerce_bits(&b, get_val(idx_vid), ptr_bits, true);
        if (ptr_bits == 32u) {
            uint64_t peeled_c = 0;
            nir_def *base32 = peel_index_offset(idx, false, peeled_c);
            if (peeled_c != 0) {
                total_const_off += peeled_c * stride;
                idx = base32;
            }
        }
        nir_def *byte_off =
            (stride == 1ULL) ? idx : nir_imul(&b, idx, nir_imm_intN_t(&b, static_cast<int64_t>(stride), ptr_bits));
        addr = nir_iadd(&b, addr, byte_off);
    };

    for (size_t i = 1; i < inst.operands.size(); ++i) {
        const uint32_t idx_vid = inst.operands[i];
        const AirValue *iv = get_value(mod, &fn, idx_vid);
        const bool idx_is_const = (iv && (iv->kind == ValueKind::ConstInt || iv->kind == ValueKind::ConstNull));
        const int64_t const_idx = (iv && iv->kind == ValueKind::ConstInt) ? static_cast<int64_t>(iv->int_val) : 0;
        if (!idx_is_const) {
            gep_has_dynamic_idx = true;
        }

        if (i == 1) {
            const uint64_t stride = mod.type_size_bytes(cur_ty);
            if (stride > 0) {
                if (is_const_global) {
                    if (idx_is_const && cg_info.is_static) {
                        cg_info.static_byte_off += static_cast<uint64_t>(const_idx) * stride;
                    } else {
                        cg_info.is_static = false;
                    }
                }
                if (check_shared) {
                    shared_term(get_val(idx_vid), stride);
                } else if (idx_is_const) {
                    total_const_off += static_cast<uint64_t>(const_idx) * stride;
                } else {
                    add_dynamic_gep_term(idx_vid, stride);
                }
            }
        } else if (cur_ty < mod.types.size()) {
            const AirType &t = mod.types[cur_ty];
            if (t.kind == TypeKind::Struct) {
                uint32_t field = idx_is_const ? static_cast<uint32_t>(const_idx) : 0u;
                const uint64_t foff = mod.struct_field_offset(cur_ty, field);
                if (is_const_global && cg_info.is_static) {
                    cg_info.static_byte_off += foff;
                }
                if (check_shared)
                    shared_term(nir_imm_int64(&b, 1), foff);
                else
                    total_const_off += foff;
                cur_ty = (field < t.fields.size()) ? t.fields[field] : kInvalidId;
            } else if (t.kind == TypeKind::Array || t.kind == TypeKind::Vector) {
                const uint64_t stride = mod.type_size_bytes(t.elem_type);
                if (stride > 0) {
                    if (is_const_global) {
                        if (idx_is_const && cg_info.is_static) {
                            cg_info.static_byte_off += static_cast<uint64_t>(const_idx) * stride;
                        } else {
                            cg_info.is_static = false;
                        }
                    }
                    if (check_shared) {
                        shared_term(get_val(idx_vid), stride);
                    } else if (idx_is_const) {
                        total_const_off += static_cast<uint64_t>(const_idx) * stride;
                    } else {
                        add_dynamic_gep_term(idx_vid, stride);
                    }
                }
                cur_ty = t.elem_type;
            }
        }
    }
    if (total_const_off != 0) {
        addr = nir_iadd_imm(&b, addr, static_cast<int64_t>(total_const_off));
    }
    if (check_shared) {
        nir_def *relative = nir_bcsel(&b, valid, addr, nir_imm_int64(&b, -1));
        nir_def *fits = nir_ult_imm(&b, relative, UINT16_MAX + 1u - origin);
        addr = nir_bcsel(&b, fits, nir_iadd_imm(&b, nir_u2u32(&b, relative), origin), nir_imm_int(&b, -1));
        if (range.offset != kInvalidId)
            shared_displacements[addr] = relative;
    }
    propagate_gep_alignment(inst);
    if (is_const_global) {
        const_global_ptrs[inst.result_val] = cg_info;
        if (multi_block) {
            auto vit = cross_vars.find(inst.result_val);
            if (vit != cross_vars.end()) {
                addr = coerce_bits(&b, addr, glsl_get_bit_size(vit->second->type), false);
            }
        }
    }
    if (is_hw_cbuf) {
        hw_cbuf_ptrs[inst.result_val] = hcit->second;
        if (multi_block) {
            auto vit = cross_vars.find(inst.result_val);
            if (vit != cross_vars.end()) {
                addr = coerce_bits(&b, addr, glsl_get_bit_size(vit->second->type), false);
            }
        }
    }
    if (smask != 0ULL) {
        scratch_ptr_mask[inst.result_val] = smask;
        if (gep_has_dynamic_idx) {
            mark_scratch_regions_dynamic(smask);
        }
    }
    return addr;
}

static bool extend_load_guard(nir_builder &b, nir_if *guard, nir_def *aligned) {
    nir_block *join = nir_cursor_current_block(b.cursor);
    if (!guard ||
        nir_cf_node_prev(&join->cf_node) != &guard->cf_node ||
        !nir_cursors_equal(b.cursor, nir_after_block(join))) {
        return false;
    }

    // Only independent address calculations may move above the preceding load. Keep local writes after the join.
    constexpr unsigned limit = 4u;
    nir_variable *written[limit];
    unsigned writes = 0u, loads = 0u;
    nir_foreach_instr(instr, join) {
        if (instr->type == nir_instr_type_phi) {
            if (++loads >= limit) {
                return false;
            }
            continue;
        }
        if (instr->type == nir_instr_type_intrinsic) {
            auto *op = nir_instr_as_intrinsic(instr);
            if ((op->intrinsic != nir_intrinsic_load_deref && op->intrinsic != nir_intrinsic_store_deref) ||
                nir_intrinsic_access(op)) {
                return false;
            }
            auto *var = nir_intrinsic_get_var(op, 0);
            if (!var || var->data.mode != nir_var_function_temp) {
                return false;
            }
            if (op->intrinsic == nir_intrinsic_store_deref) {
                if (writes == limit) {
                    return false;
                }
                written[writes++] = var;
                continue;
            }
            if (std::find(written, written + writes, var) != written + writes) {
                return false;
            }
        } else if (instr->type != nir_instr_type_alu &&
                   instr->type != nir_instr_type_load_const &&
                   instr->type != nir_instr_type_deref) {
            return false;
        }
        if (!nir_foreach_src(
                instr,
                [](nir_src *src, void *data) {
                    nir_instr *def = nir_def_instr(src->ssa);
                    return def->block != data || def->type != nir_instr_type_phi;
                },
                join)) {
            return false;
        }
    }
    nir_foreach_instr_safe(instr, join) {
        if (instr->type != nir_instr_type_phi &&
            !(instr->type == nir_instr_type_intrinsic &&
              nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_deref)) {
            nir_instr_move(nir_before_cf_node(&guard->cf_node), instr);
        }
    }
    b.cursor = nir_before_cf_node(&guard->cf_node);
    nir_src_rewrite(&guard->condition, nir_iand(&b, guard->condition.ssa, aligned));
    return true;
}

void AirToNirConverter::store_value(
    uint32_t ptr_vid, nir_def *val, uint32_t alignment, uint32_t ordering, bool is_vol) {
    const bool is_atomic_st = ordering != 0u;
    auto ap = alloca_paths.find(ptr_vid);
    if (ap != alloca_paths.end()) {
        if (constant_tables.count(ap->second.root_alloca))
            return;
        nir_deref_instr *deref = materialize_alloca_deref(ap->second);
        if (deref) {
            if (ap->second.is_counted_array && (glsl_type_is_array_or_matrix(deref->type) ||
                                                (glsl_type_is_vector(deref->type) && val->num_components == 1u))) {
                deref = nir_build_deref_array_imm(&b, deref, 0);
            }
            const unsigned dst_comps = glsl_get_vector_elements(deref->type);
            const unsigned dst_bits = glsl_get_bit_size(deref->type);
            nir_def *sv_def = resize_vec(&b, val, dst_comps);
            if (sv_def->bit_size != dst_bits) {
                sv_def = glsl_type_is_float(deref->type) ? nir_f2fN(&b, sv_def, dst_bits)
                                                         : coerce_bits(&b, sv_def, dst_bits, false);
            }
            nir_store_deref(&b, deref, sv_def, (1u << dst_comps) - 1u);
            return;
        }
    }
    const uint32_t aspace = get_ptr_space(ptr_vid);
    if (is_atomic_st) {
        emit_atomic_ordering_pre_barrier(ordering, aspace);
    }
    const uint32_t known_align = get_known_ptr_align(ptr_vid);
    const uint32_t max_align = get_ptr_max_align(ptr_vid);
    const uint32_t align = alignment ? std::min<uint32_t>(alignment, max_align)
                                     : (known_align ? std::min<uint32_t>(known_align, max_align) : 1u);
    nir_def *addr = get_val(ptr_vid);
    if (aspace == kAddrSpaceObjectPayload) {
        emit_store_task_payload(&b, val, coerce_bits(&b, addr, 32, false), align);
    } else if (aspace == kAddrSpaceThreadgroup) {
        addr = coerce_bits(&b, addr, 32, false);
        auto *guard = begin_shared(ptr_vid, addr, val->num_components * std::max(1u, val->bit_size / 8u));
        emit_store_shared(&b, val, addr, align, is_vol || is_atomic_st);
        end_shared(guard);
    } else if (aspace == kAddrSpacePrivate) {
        emit_store_scratch(&b, val, coerce_bits(&b, addr, 32, false), align);
    } else {
        emit_store_global(&b, val, coerce_bits(&b, addr, 64, false), align, is_atomic_st, is_vol);
    }
    if (ordering == kSequentiallyConsistent) {
        emit_atomic_ordering_post_barrier(ordering, aspace);
    }
}

void AirToNirConverter::lower_instruction(const AirInst &inst) {
    if (auto it = stage_in_vars.find(inst.result_val);
        it != stage_in_vars.end() && !is_aggregate_type(mod, inst.type_id)) {
        switch (inst.op) {
        case InstOp::Gep:
        case InstOp::Cast:
        case InstOp::Select:
        case InstOp::Phi:
        case InstOp::Freeze:
        case InstOp::Load:
            // Inline returns and extracted fields can acquire a binding during lowering.
            if (!it->second.var)
                it->second = stage_input_alias(inst);
            if (!it->second.var)
                reject_stage_input();
            return;
        default:
            break;
        }
    }
    switch (inst.op) {
    case InstOp::Nop:
    case InstOp::Ret:
    case InstOp::Br:
    case InstOp::Switch:
    case InstOp::Unreachable:
    case InstOp::Phi:
        break;
    case InstOp::BinOp: {
        const auto bk = static_cast<BinOpKind>(inst.subop);
        nir_def *lhs = get_val(inst.operands[0]);
        nir_def *rhs = get_val(inst.operands[1]);
        const bool bf16_fp = is_bfloat_type(inst.type_id) && (bk == BinOpKind::FAdd ||
                                                              bk == BinOpKind::FSub ||
                                                              bk == BinOpKind::FMul ||
                                                              bk == BinOpKind::FDiv ||
                                                              bk == BinOpKind::FRem);
        if (bf16_fp) {
            lhs = bf16_to_f32(lhs);
            rhs = bf16_to_f32(rhs);
        }
        nir_def *r = lower_binop(bk, lhs, rhs, inst.fast_math);
        if (bf16_fp) {
            r = f32_to_bf16(r);
        }
        bind_val(inst.result_val, r);
        break;
    }
    case InstOp::UnOp: {
        const uint32_t saved_fp = b.fp_math_ctrl;
        b.fp_math_ctrl = air_fmf_to_nir_fp_ctrl(inst.fast_math);
        nir_def *src = get_val(inst.operands[0]);
        nir_def *r =
            is_bfloat_type(inst.type_id) ? nir_ixor(&b, src, nir_imm_intN_t(&b, 1u << 15, 16u)) : nir_fneg(&b, src);
        b.fp_math_ctrl = saved_fp;
        bind_val(inst.result_val, r);
        break;
    }
    case InstOp::Cast: {
        if (alloca_paths.count(inst.result_val)) {
            bind_val(inst.result_val, nir_imm_int(&b, 0));
            break;
        }
        const uint32_t src_vid = inst.operands[0];
        if (lifetime_only_casts.count(inst.result_val)) {
            bind_val(inst.result_val, nir_imm_int(&b, 0));
            break;
        }
        const auto ck = static_cast<CastKind>(inst.subop);
        if (ck == CastKind::AddrSpaceCast && !check_memory_access(src_vid, false))
            return;
        if (ck == CastKind::BitCast || ck == CastKind::AddrSpaceCast) {
            const uint32_t ka = get_known_ptr_align(src_vid);
            if (ka > 0u) {
                ptr_known_align[inst.result_val] = ka;
            }
            const uint32_t ma = get_ptr_max_align(src_vid);
            if (ma < 16u) {
                ptr_max_align[inst.result_val] = ma;
            }
            if (readonly_ptrs.count(src_vid)) {
                readonly_ptrs.insert(inst.result_val);
            }
            ConstGlobalPtr cgp;
            if (resolve_const_global_ptr(src_vid, cgp)) {
                const_global_ptrs[inst.result_val] = cgp;
            }
            auto smit = scratch_ptr_mask.find(src_vid);
            if (smit != scratch_ptr_mask.end()) {
                scratch_ptr_mask[inst.result_val] = smit->second;
            }
            auto hcit = hw_cbuf_ptrs.find(src_vid);
            if (hcit != hw_cbuf_ptrs.end()) {
                hw_cbuf_ptrs[inst.result_val] = hcit->second;
            }
        } else if (ck == CastKind::IntToPtr) {
            const uint32_t ka = compute_int_align(src_vid);
            if (ka > 0u) {
                ptr_known_align[inst.result_val] = ka;
            }
            if (ka > 0u && ka < 16u && int_derives_from_ptrtoint(src_vid)) {
                auto mait = ptr_max_align.find(inst.result_val);
                if (mait == ptr_max_align.end() || ka < mait->second) {
                    ptr_max_align[inst.result_val] = ka;
                }
            }
        } else if (scratch_ptr_mask.count(src_vid)) {
            mark_scratch_untracked();
        }
        const AirValue *src_av = get_value(mod, &fn, src_vid);
        nir_def *r = lower_cast(ck, get_val(src_vid), inst.type_id, src_av ? src_av->type_id : kInvalidId);
        bind_val(inst.result_val, r);
        break;
    }
    case InstOp::Gep: {
        if (stage_in_vars.count(inst.operands.front())) {
            reject_stage_input();
            break;
        }
        if (alloca_paths.count(inst.result_val)) {
            bind_val(inst.result_val, nir_imm_int(&b, 0));
            break;
        }
        if (!inst.operands.empty() && readonly_ptrs.count(inst.operands[0])) {
            readonly_ptrs.insert(inst.result_val);
        }
        nir_def *r = lower_gep(inst);
        bind_val(inst.result_val, r);
        break;
    }
    case InstOp::Select: {
        if (inst.operands.size() >= 3) {
            if (readonly_ptrs.count(inst.operands[1]) && readonly_ptrs.count(inst.operands[2])) {
                readonly_ptrs.insert(inst.result_val);
            }
            auto hc1 = hw_cbuf_ptrs.find(inst.operands[1]);
            auto hc2 = hw_cbuf_ptrs.find(inst.operands[2]);
            if (hc1 != hw_cbuf_ptrs.end() && hc2 != hw_cbuf_ptrs.end() && hc1->second.bank == hc2->second.bank) {
                hw_cbuf_ptrs[inst.result_val] = hc1->second;
            }
            auto sm1 = scratch_ptr_mask.find(inst.operands[1]);
            auto sm2 = scratch_ptr_mask.find(inst.operands[2]);
            if (sm1 != scratch_ptr_mask.end() && sm2 != scratch_ptr_mask.end()) {
                const uint64_t combined = sm1->second | sm2->second;
                scratch_ptr_mask[inst.result_val] = combined;
                mark_scratch_regions_dynamic(combined);
            } else if (sm1 != scratch_ptr_mask.end() || sm2 != scratch_ptr_mask.end()) {
                mark_scratch_untracked();
            }
        }
        nir_def *cond = coerce_bits(&b, get_val(inst.operands[0]), 1, false);
        // Specialization may select a constructor-built config instead of a runtime buffer.
        if (cond->num_components == 1 && nir_def_is_alu(cond)) {
            auto *cmp = nir_def_as_alu(cond);
            if ((cmp->op == nir_op_ieq || cmp->op == nir_op_ine) &&
                nir_src_is_const(cmp->src[0].src) &&
                nir_src_is_const(cmp->src[1].src)) {
                const bool equal = nir_alu_src_as_uint(cmp->src[0]) == nir_alu_src_as_uint(cmp->src[1]);
                const auto selected = inst.operands[equal == (cmp->op == nir_op_ieq) ? 1 : 2];
                ConstGlobalPtr global;
                if (resolve_const_global_ptr(selected, global))
                    const_global_ptrs[inst.result_val] = global;
            }
        }
        if (is_aggregate_type(mod, inst.type_id)) {
            auto lhs = oversized_agg_slots.find(inst.operands[1]);
            auto rhs = oversized_agg_slots.find(inst.operands[2]);
            if (lhs != oversized_agg_slots.end() && rhs != oversized_agg_slots.end()) {
                const auto slot = allocate_scratch_agg(inst.type_id);
                if (fatal_status != NVAIR_OK)
                    return;
                auto *src = nir_bcsel(&b,
                                      cond,
                                      nir_imm_int(&b, static_cast<int>(lhs->second.scratch_off)),
                                      nir_imm_int(&b, static_cast<int>(rhs->second.scratch_off)));
                emit_mem_copy_loop(kAddrSpacePrivate,
                                   nir_imm_int(&b, static_cast<int>(slot.scratch_off)),
                                   4u,
                                   kAddrSpacePrivate,
                                   src,
                                   std::min(lhs->second.alignment(), rhs->second.alignment()),
                                   false,
                                   false,
                                   0u,
                                   slot.byte_size);
                oversized_agg_slots[inst.result_val] = slot;
                break;
            }
            AggValue tav = get_agg_val(inst.operands[1]);
            AggValue fav = get_agg_val(inst.operands[2]);
            std::vector<uint32_t> leaf_tys;
            flatten_agg_leaves(mod, inst.type_id, leaf_tys);
            AggValue rav;
            rav.fields.reserve(leaf_tys.size());
            rav.meta.resize(leaf_tys.size());
            for (size_t i = 0; i < leaf_tys.size(); ++i) {
                nir_def *tv =
                    (i < tav.fields.size() && tav.fields[i]) ? tav.fields[i] : make_zero_def(&b, mod, leaf_tys[i]);
                nir_def *fv =
                    (i < fav.fields.size() && fav.fields[i]) ? fav.fields[i] : make_zero_def(&b, mod, leaf_tys[i]);
                if (tv->num_components != fv->num_components) {
                    fv = resize_vec(&b, fv, tv->num_components);
                }
                if (tv->bit_size != fv->bit_size) {
                    fv = is_float_type(mod, leaf_tys[i]) ? nir_f2fN(&b, fv, tv->bit_size)
                                                         : coerce_bits(&b, fv, tv->bit_size, false);
                }
                rav.fields.push_back(nir_bcsel(&b, cond, tv, fv));
                if (i < tav.meta.size() && i < fav.meta.size()) {
                    rav.meta[i] = merge_leaf_meta(tav.meta[i], fav.meta[i]);
                }
            }
            bind_agg(inst.result_val, rav);
            break;
        }
        const uint32_t ta = get_known_ptr_align(inst.operands[1]);
        const uint32_t fa = get_known_ptr_align(inst.operands[2]);
        if (ta > 0u && fa > 0u) {
            ptr_known_align[inst.result_val] = std::min(ta, fa);
        }
        const uint32_t tma = get_ptr_max_align(inst.operands[1]);
        const uint32_t fma = get_ptr_max_align(inst.operands[2]);
        if (std::min(tma, fma) < 16u) {
            ptr_max_align[inst.result_val] = std::min(tma, fma);
        }
        nir_def *tval = get_val(inst.operands[1]);
        nir_def *fval = get_val(inst.operands[2]);
        if (tval->num_components != fval->num_components) {
            fval = resize_vec(&b, fval, tval->num_components);
        }
        if (tval->bit_size != fval->bit_size) {
            fval = is_float_type(mod, inst.type_id) ? nir_f2fN(&b, fval, tval->bit_size)
                                                    : coerce_bits(&b, fval, tval->bit_size, false);
        }
        if (cond->num_components != 1 && cond->num_components != tval->num_components) {
            cond = resize_vec(&b, cond, tval->num_components);
        }
        nir_def *r = nir_bcsel(&b, cond, tval, fval);
        bind_val(inst.result_val, r);
        break;
    }
    case InstOp::ExtractElt: {
        nir_def *vec = get_val(inst.operands[0]);
        const AirValue *iv = get_value(mod, &fn, inst.operands[1]);
        if (iv && (iv->kind == ValueKind::ConstInt || iv->kind == ValueKind::ConstNull)) {
            const unsigned idx = static_cast<unsigned>(iv->kind == ValueKind::ConstInt ? iv->int_val : 0);
            bind_val(inst.result_val, nir_channel(&b, vec, idx < vec->num_components ? idx : 0));
        } else {
            bind_val(inst.result_val,
                     nir_vector_extract(&b, vec, coerce_bits(&b, get_val(inst.operands[1]), 32, false)));
        }
        break;
    }
    case InstOp::InsertElt: {
        nir_def *vec = get_val(inst.operands[0]);
        nir_def *elt = get_val(inst.operands[1]);
        if (elt->num_components != 1) {
            elt = nir_channel(&b, elt, 0);
        }
        if (elt->bit_size != vec->bit_size) {
            elt = is_float_type(mod, inst.type_id) ? nir_f2fN(&b, elt, vec->bit_size)
                                                   : coerce_bits(&b, elt, vec->bit_size, false);
        }
        const AirValue *iv = get_value(mod, &fn, inst.operands[2]);
        if (iv && (iv->kind == ValueKind::ConstInt || iv->kind == ValueKind::ConstNull)) {
            const unsigned idx = static_cast<unsigned>(iv->kind == ValueKind::ConstInt ? iv->int_val : 0);
            bind_val(inst.result_val, nir_vector_insert_imm(&b, vec, elt, idx < vec->num_components ? idx : 0));
        } else {
            bind_val(inst.result_val,
                     nir_vector_insert(&b, vec, elt, coerce_bits(&b, get_val(inst.operands[2]), 32, false)));
        }
        break;
    }
    case InstOp::ShuffleVec: {
        nir_def *v1 = get_val(inst.operands[0]);
        nir_def *v2 = get_val(inst.operands[1]);
        const AirValue *mv = get_value(mod, &fn, inst.operands[2]);
        const unsigned n1 = v1->num_components;
        const unsigned out_n = value_num_components(mod, inst.type_id);
        nir_def *ch[16] {};
        for (unsigned i = 0; i < out_n && i < 16; ++i) {
            uint64_t lane = 0;
            if (mv) {
                if (mv->kind == ValueKind::ConstData && i < mv->data_elems.size()) {
                    lane = mv->data_elems[i];
                } else if (mv->kind == ValueKind::ConstAggregate && i < mv->elements.size()) {
                    const AirValue *ev = get_value(mod, &fn, mv->elements[i]);
                    if (ev && ev->kind == ValueKind::ConstInt) {
                        lane = ev->int_val;
                    }
                }
            }
            if (lane < n1) {
                ch[i] = nir_channel(&b, v1, static_cast<unsigned>(lane));
            } else if (lane < static_cast<uint64_t>(n1) + v2->num_components) {
                ch[i] = nir_channel(&b, v2, static_cast<unsigned>(lane - n1));
            } else {
                ch[i] = nir_channel(&b, v1, 0);
            }
        }
        bind_val(inst.result_val, nir_vec(&b, ch, out_n));
        break;
    }
    case InstOp::Cmp: {
        const uint32_t saved_fp = b.fp_math_ctrl;
        if (inst.is_fcmp) {
            b.fp_math_ctrl = air_fmf_to_nir_fp_ctrl(inst.fast_math);
        }
        nir_def *lhs = get_val(inst.operands[0]);
        nir_def *rhs = get_val(inst.operands[1]);
        if (inst.is_fcmp) {
            const AirValue *lv = get_value(mod, &fn, inst.operands[0]);
            const AirValue *rv = get_value(mod, &fn, inst.operands[1]);
            if ((lv && is_bfloat_type(lv->type_id)) || (rv && is_bfloat_type(rv->type_id))) {
                if (lhs->bit_size == 16u)
                    lhs = bf16_to_f32(lhs);
                if (rhs->bit_size == 16u)
                    rhs = bf16_to_f32(rhs);
            }
        }
        nir_def *r = lower_cmp(inst.subop, inst.is_fcmp, lhs, rhs);
        b.fp_math_ctrl = saved_fp;
        bind_val(inst.result_val, r);
        break;
    }
    case InstOp::Alloca: {
        const uint32_t elem_ty = inst.explicit_type_id;
        uint64_t count = 1;
        if (!inst.operands.empty()) {
            const AirValue *cv = get_value(mod, &fn, inst.operands[0]);
            if (cv && cv->kind == ValueKind::ConstInt && cv->int_val > 0) {
                count = cv->int_val;
            }
        }
        auto pt = promotable_alloca_types.find(inst.result_val);
        if (constant_tables.count(inst.result_val)) {
            bind_val(inst.result_val, nir_imm_int(&b, 0));
        } else if (pt != promotable_alloca_types.end()) {
            nir_variable *lv = nir_local_variable_create(b.impl, pt->second, "alloca");
            if (count == 1 && !is_aggregate_type(mod, elem_ty)) {
                nir_def *z = make_zero_def(&b, mod, elem_ty);
                store_var_typed(&b, lv, z);
            }
            local_alloca_vars[inst.result_val] = lv;
            bind_val(inst.result_val, nir_imm_int(&b, 0));
        } else {
            uint64_t raw_align =
                std::max<uint64_t>({4ULL, mod.type_align_bytes(elem_ty), static_cast<uint64_t>(inst.align)});
            uint64_t align = 4ULL;
            while (align < raw_align && align < 64ULL) {
                align <<= 1;
            }
            const uint32_t off = alloc_scratch(mod.type_size_bytes(elem_ty), count, align, inst.result_val);
            if (off == kInvalidId)
                return;
            const uint32_t clamped_align = static_cast<uint32_t>(align > 16ULL ? 16ULL : align);
            ptr_known_align[inst.result_val] = clamped_align;
            ptr_max_align[inst.result_val] = clamped_align;
            bind_val(inst.result_val, nir_imm_int(&b, static_cast<int>(off)));
        }
        break;
    }
    case InstOp::Load: {
        const uint32_t ptr_vid = inst.operands[0];
        const bool is_vol = inst.is_volatile;
        const bool is_atomic_ld = (inst.atomic_ordering != 0u);
        auto stage_it = stage_in_vars.find(ptr_vid);
        if (stage_it != stage_in_vars.end()) {
            const auto &ref = stage_it->second;
            const unsigned count = ref.checked_components(mod, inst.type_id);
            if (!count || is_atomic_ld || is_vol) {
                reject_stage_input();
                break;
            }
            nir_def *loaded = nir_load_var(&b, ref.var);
            const auto mask = nir_component_mask(count) << ref.comp_offset;
            nir_def *value = nir_channels(&b, loaded, mask);
            const unsigned bits = scalar_bit_size(mod, inst.type_id);
            if (value->bit_size != bits)
                value = is_float_type(mod, inst.type_id) ? convert_float_width(value, bits)
                                                         : coerce_bits(&b, value, bits, false);
            bind_val(inst.result_val, value);
            break;
        }
        if (!check_memory_access(ptr_vid, false))
            return;
        if (is_aggregate_type(mod, inst.type_id)) {
            if (is_atomic_ld) {
                fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                err = "Atomic aggregate access cannot be split";
                return;
            }
            auto ap = alloca_paths.find(ptr_vid);
            if (ap != alloca_paths.end()) {
                nir_deref_instr *deref = materialize_alloca_deref(ap->second);
                if (deref) {
                    if (ap->second.is_counted_array && glsl_type_is_array_or_matrix(deref->type)) {
                        deref = nir_build_deref_array_imm(&b, deref, 0);
                    }
                    AggValue av;
                    load_alloca_agg(deref, inst.type_id, av);
                    av.meta.resize(av.fields.size());
                    bind_agg(inst.result_val, av);
                    break;
                }
            }
            const uint32_t aspace = get_ptr_space(ptr_vid);
            auto hcit = hw_cbuf_ptrs.find(ptr_vid);
            const bool is_hw_cbuf = (hcit != hw_cbuf_ptrs.end()) && !is_vol && !is_atomic_ld;
            const bool is_ro =
                !is_vol && !is_atomic_ld && ((aspace == kAddrSpaceConstant) || (readonly_ptrs.count(ptr_vid) > 0));
            const unsigned pbits = (is_32bit_addrspace(aspace) || is_hw_cbuf) ? 32u : 64u;
            nir_def *base = coerce_bits(&b, get_val(ptr_vid), pbits, false);
            const uint32_t base_align = inst.align ? std::min<uint32_t>(inst.align, get_ptr_max_align(ptr_vid)) : 1u;
            nir_def *readable =
                aspace == kAddrSpaceThreadgroup
                    ? shared_condition(ptr_vid, base, nir_imm_int64(&b, mod.type_size_bytes(inst.type_id)), true)
                    : nullptr;
            if (agg_leaf_count(mod, inst.type_id) >= kMaxAggLeaves) {
                if (aspace == kAddrSpacePrivate)
                    mark_dynamic_scratch_access(ptr_vid);
                const auto slot = allocate_scratch_agg(inst.type_id);
                if (fatal_status != NVAIR_OK)
                    return;
                emit_mem_copy_loop(kAddrSpacePrivate,
                                   nir_imm_int(&b, static_cast<int>(slot.scratch_off)),
                                   4u,
                                   aspace,
                                   base,
                                   base_align,
                                   is_ro,
                                   is_hw_cbuf,
                                   is_hw_cbuf ? hcit->second.bank : 0u,
                                   slot.byte_size,
                                   is_vol,
                                   false,
                                   readable);
                oversized_agg_slots[inst.result_val] = slot;
                break;
            }
            auto *guard = readable ? nir_push_if(&b, readable) : nullptr;
            std::vector<uint32_t> leaf_tys;
            std::vector<uint64_t> leaf_offs;
            flatten_agg_leaves(mod, inst.type_id, leaf_tys, &leaf_offs);
            AggValue av;
            av.fields.reserve(leaf_tys.size());
            av.meta.resize(leaf_tys.size());
            for (size_t i = 0; i < leaf_tys.size(); ++i) {
                const unsigned lcomps = value_num_components(mod, leaf_tys[i]);
                const unsigned lbits = scalar_bit_size(mod, leaf_tys[i]);
                const uint32_t lalign = align_for_byte_offset(base_align, leaf_offs[i]);
                nir_def *laddr =
                    (leaf_offs[i] > 0ULL) ? nir_iadd_imm(&b, base, static_cast<int64_t>(leaf_offs[i])) : base;
                nir_def *lv = nullptr;
                if (is_hw_cbuf) {
                    lv = emit_ldc(&b, lcomps, lbits, hcit->second.bank, laddr, lalign);
                } else if (aspace == kAddrSpaceObjectPayload) {
                    lv = emit_load_task_payload(&b, lcomps, lbits, laddr, lalign);
                } else if (aspace == kAddrSpaceThreadgroup) {
                    lv = emit_load_shared(&b, lcomps, lbits, laddr, lalign, is_vol || is_atomic_ld);
                } else if (aspace == kAddrSpacePrivate) {
                    lv = emit_load_scratch(&b, lcomps, lbits, laddr, lalign);
                } else {
                    lv = emit_load_global(&b, lcomps, lbits, laddr, lalign, is_ro, is_atomic_ld, is_vol);
                }
                av.fields.push_back(lv);
            }
            if (guard) {
                nir_push_else(&b, guard);
                std::vector<nir_def *> zeros;
                for (auto *field : av.fields)
                    zeros.push_back(nir_imm_zero(&b, field->num_components, field->bit_size));
                end_shared(guard);
                for (size_t i = 0; i < av.fields.size(); ++i)
                    av.fields[i] = nir_if_phi(&b, av.fields[i], zeros[i]);
            }
            bind_agg(inst.result_val, av);
            break;
        }
        const unsigned comps = value_num_components(mod, inst.type_id);
        const unsigned bits = scalar_bit_size(mod, inst.type_id);
        const uint32_t known_align = get_known_ptr_align(ptr_vid);
        const uint32_t max_align = get_ptr_max_align(ptr_vid);
        const uint32_t align = inst.align ? std::min<uint32_t>(inst.align, max_align)
                                          : (known_align ? std::min<uint32_t>(known_align, max_align) : 1u);

        ConstGlobalPtr cgp;
        if (!is_vol && !is_atomic_ld && resolve_const_global_ptr(ptr_vid, cgp)) {
            auto git = const_global_bytes.find(cgp.root_gid);
            if (git != const_global_bytes.end()) {
                if (cgp.is_static) {
                    const size_t boff = static_cast<size_t>(cgp.static_byte_off);
                    nir_def *v =
                        (boff < git->second.size())
                            ? bytes_to_nir_imm(git->second.data() + boff, git->second.size() - boff, comps, bits)
                            : make_zero_def(&b, mod, inst.type_id);
                    bind_val(inst.result_val, v);
                    break;
                }
                nir_def *addr = const_global_address(ptr_vid, cgp);
                nir_def *v = emit_load_global(&b, comps, bits, addr, align, true);
                bind_val(inst.result_val, v);
                break;
            }
        }
        auto ap = alloca_paths.find(ptr_vid);
        if (ap != alloca_paths.end()) {
            const auto root = ap->second.root_alloca;
            if (auto table = constant_tables.find(root); table != constant_tables.end()) {
                auto *index = coerce_bits(&b, get_val(ap->second.steps.front().idx), 32, false);
                index = nir_umin(&b, index, nir_imm_int(&b, table->second.length - 1));
                auto *base = emit_ldc(&b, 1, 64, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, NV_ROOT_CBUF_RODATA_VA_OFFSET), 8);
                auto *offset = nir_iadd_imm(&b, nir_imul_imm(&b, index, sizeof(uint32_t)), table->second.offset);
                auto *addr = nir_iadd(&b, base, nir_u2u64(&b, offset));
                bind_val(inst.result_val, emit_load_global(&b, 1, 32, addr, sizeof(uint32_t), true));
                break;
            }
            nir_deref_instr *deref = materialize_alloca_deref(ap->second);
            if (deref) {
                if (ap->second.is_counted_array &&
                    (glsl_type_is_array_or_matrix(deref->type) ||
                     (glsl_type_is_vector(deref->type) && value_num_components(mod, inst.type_id) == 1u))) {
                    deref = nir_build_deref_array_imm(&b, deref, 0);
                }
                bind_val(inst.result_val, nir_load_deref(&b, deref));
                break;
            }
        }
        const uint32_t aspace = get_ptr_space(ptr_vid);
        if (inst.atomic_ordering == kSequentiallyConsistent) {
            emit_atomic_ordering_pre_barrier(inst.atomic_ordering, aspace);
        }
        nir_def *addr = get_val(ptr_vid);
        nir_def *val = nullptr;
        auto hcit = hw_cbuf_ptrs.find(ptr_vid);
        if (hcit != hw_cbuf_ptrs.end() && !is_vol && !is_atomic_ld) {
            addr = coerce_bits(&b, addr, 32, false);
            const auto &cbuf = hcit->second;
            if (cbuf.bank == NV_ROOT_CBUF_INDEX) {
                // AIR indexes 64-bit pointers, while CB0 packs one 32-bit handle per slot.
                auto *index = nir_udiv_imm(&b, addr, sizeof(uint64_t));
                auto *valid = nir_ult_imm(&b, addr, cbuf.max_bytes);
                auto *safe = nir_bcsel(&b, valid, index, nir_imm_int(&b, 0));
                auto *off = nir_iadd_imm(&b, nir_imul_imm(&b, safe, sizeof(uint32_t)), cbuf.root_offset);
                auto *handle = emit_ldc(&b, 1, 32, NV_ROOT_CBUF_INDEX, off, sizeof(uint32_t));
                val = nir_u2uN(&b, nir_bcsel(&b, valid, handle, nir_imm_int(&b, 0)), bits);
            } else {
                val = emit_ldc(&b, comps, bits, cbuf.bank, addr, align);
            }
        } else if (aspace == kAddrSpaceObjectPayload) {
            val = emit_load_task_payload(&b, comps, bits, coerce_bits(&b, addr, 32, false), align);
        } else if (aspace == kAddrSpaceThreadgroup) {
            addr = coerce_bits(&b, addr, 32, false);
            auto *guard = begin_shared(ptr_vid, addr, comps * std::max(1u, bits / 8u));
            val = end_shared(guard, emit_load_shared(&b, comps, bits, addr, align, is_vol || is_atomic_ld));
        } else if (aspace == kAddrSpacePrivate) {
            val = emit_load_scratch(&b, comps, bits, coerce_bits(&b, addr, 32, false), align);
        } else {
            const bool is_ro =
                !is_vol && !is_atomic_ld && ((aspace == kAddrSpaceConstant) || (readonly_ptrs.count(ptr_vid) > 0));
            addr = coerce_bits(&b, addr, 64, false);
            const unsigned bytes = comps * bits / 8u;
            if (aspace == kAddrSpaceDevice &&
                !is_vol &&
                !is_atomic_ld &&
                comps == 4u &&
                (bits == 16u || bits == 32u) &&
                inst.align >= bytes &&
                align <= bits / 8u) {
                // A dynamic element offset can weaken the alignment promised by a vector cast.
                nir_def *mask = nir_iand_imm(&b, nir_u2u32(&b, addr), bytes - 1u);
                nir_def *aligned = nir_ieq_imm(&b, mask, 0);
                const bool merged =
                    nir->info.stage == MESA_SHADER_COMPUTE && extend_load_guard(b, last_load_guard, aligned);
                if (!merged) {
                    last_load_guard = nir_push_if(&b, aligned);
                }
                // A reorderable constant load could escape the alignment guard.
                b.cursor = nir_after_block(nir_if_last_then_block(last_load_guard));
                nir_def *wide = emit_load_global(&b, comps, bits, addr, bytes, false);
                b.cursor = nir_after_block(nir_if_last_else_block(last_load_guard));
                nir_def *narrow = emit_load_global(&b, comps, bits, addr, align, is_ro);
                b.cursor = nir_after_cf_node_and_phis(&last_load_guard->cf_node);
                val = nir_if_phi(&b, wide, narrow);
                if (merged) {
                    b.cursor = nir_after_block(nir_cursor_current_block(b.cursor));
                }
            } else {
                val = emit_load_global(&b, comps, bits, addr, align, is_ro, is_atomic_ld, is_vol);
            }
        }
        if (is_atomic_ld) {
            emit_atomic_ordering_post_barrier(inst.atomic_ordering, aspace);
        }
        bind_val(inst.result_val, val);
        break;
    }
    case InstOp::Store: {
        if (stage_in_vars.count(inst.operands[1]))
            break;
        const uint32_t ptr_vid = inst.operands[0];
        if (!check_memory_access(ptr_vid, true))
            return;
        const bool is_vol = inst.is_volatile;
        const bool is_atomic_st = (inst.atomic_ordering != 0u);
        if (scratch_ptr_mask.count(inst.operands[1])) {
            mark_scratch_untracked();
        }
        const AirValue *sv = get_value(mod, &fn, inst.operands[1]);
        if (sv && is_aggregate_type(mod, sv->type_id)) {
            if (is_atomic_st) {
                fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                err = "Atomic aggregate access cannot be split";
                return;
            }
            auto ap = alloca_paths.find(ptr_vid);
            if (ap != alloca_paths.end()) {
                nir_deref_instr *deref = materialize_alloca_deref(ap->second);
                if (deref) {
                    if (ap->second.is_counted_array && glsl_type_is_array_or_matrix(deref->type)) {
                        deref = nir_build_deref_array_imm(&b, deref, 0);
                    }
                    AggValue av = get_agg_val(inst.operands[1]);
                    size_t cursor = 0u;
                    store_alloca_agg(deref, sv->type_id, av, cursor);
                    break;
                }
            }
            const uint32_t aspace = get_ptr_space(ptr_vid);
            const unsigned pbits = is_32bit_addrspace(aspace) ? 32u : 64u;
            nir_def *base = coerce_bits(&b, get_val(ptr_vid), pbits, false);
            const uint32_t base_align = inst.align ? std::min<uint32_t>(inst.align, get_ptr_max_align(ptr_vid)) : 1u;
            auto *guard = aspace == kAddrSpaceThreadgroup
                              ? begin_shared(ptr_vid, base, mod.type_size_bytes(sv->type_id), true)
                              : nullptr;
            auto oit = oversized_agg_slots.find(inst.operands[1]);
            if (oit != oversized_agg_slots.end()) {
                if (aspace == kAddrSpacePrivate)
                    mark_dynamic_scratch_access(ptr_vid);
                emit_mem_copy_loop(aspace,
                                   base,
                                   base_align,
                                   kAddrSpacePrivate,
                                   nir_imm_int(&b, static_cast<int>(oit->second.scratch_off)),
                                   oit->second.alignment(),
                                   false,
                                   false,
                                   0u,
                                   oit->second.byte_size,
                                   false,
                                   is_vol);
                end_shared(guard);
                break;
            }
            std::vector<uint32_t> leaf_tys;
            std::vector<uint64_t> leaf_offs;
            flatten_agg_leaves(mod, sv->type_id, leaf_tys, &leaf_offs);
            AggValue av = get_agg_val(inst.operands[1]);
            for (size_t i = 0; i < leaf_tys.size() && i < av.fields.size(); ++i) {
                nir_def *lv = av.fields[i] ? av.fields[i] : make_zero_def(&b, mod, leaf_tys[i]);
                const uint32_t lalign = align_for_byte_offset(base_align, leaf_offs[i]);
                nir_def *laddr =
                    (leaf_offs[i] > 0ULL) ? nir_iadd_imm(&b, base, static_cast<int64_t>(leaf_offs[i])) : base;
                if (aspace == kAddrSpaceObjectPayload) {
                    emit_store_task_payload(&b, lv, laddr, lalign);
                } else if (aspace == kAddrSpaceThreadgroup) {
                    emit_store_shared(&b, lv, laddr, lalign, is_vol || is_atomic_st);
                } else if (aspace == kAddrSpacePrivate) {
                    emit_store_scratch(&b, lv, laddr, lalign);
                } else {
                    emit_store_global(&b, lv, laddr, lalign, is_atomic_st, is_vol);
                }
            }
            end_shared(guard);
            break;
        }
        store_value(ptr_vid, get_val(inst.operands[1]), inst.align, inst.atomic_ordering, is_vol);
        break;
    }
    case InstOp::ExtractVal: {
        const uint32_t agg_vid = inst.operands[0];
        const AirValue *agg_v = get_value(mod, &fn, agg_vid);
        const uint32_t agg_ty = agg_v ? agg_v->type_id : kInvalidId;
        auto oit = oversized_agg_slots.find(agg_vid);
        if (oit != oversized_agg_slots.end()) {
            uint64_t boff = 0ULL;
            uint32_t cur_ty = agg_ty;
            for (uint32_t idx : inst.indices) {
                if (cur_ty >= mod.types.size())
                    break;
                const AirType &t = mod.types[cur_ty];
                if (t.kind == TypeKind::Struct && idx < t.fields.size()) {
                    boff += mod.struct_field_offset(cur_ty, idx);
                    cur_ty = t.fields[idx];
                } else if (t.kind == TypeKind::Array) {
                    boff += static_cast<uint64_t>(idx) * mod.type_size_bytes(t.elem_type);
                    cur_ty = t.elem_type;
                }
            }
            const uint32_t soff = oit->second.scratch_off + static_cast<uint32_t>(boff);
            if (is_aggregate_type(mod, inst.type_id)) {
                if (agg_leaf_count(mod, inst.type_id) >= kMaxAggLeaves) {
                    oversized_agg_slots[inst.result_val] =
                        OversizedAggSlot {soff, static_cast<uint32_t>(mod.type_size_bytes(inst.type_id)), inst.type_id};
                } else {
                    bind_agg(inst.result_val, load_scratch_agg(inst.type_id, soff));
                }
            } else {
                bind_val(inst.result_val,
                         emit_load_scratch(&b,
                                           value_num_components(mod, inst.type_id),
                                           scalar_bit_size(mod, inst.type_id),
                                           nir_imm_int(&b, static_cast<int>(soff)),
                                           align_for_byte_offset(4u, soff)));
            }
            break;
        }
        AggValue av = get_agg_val(agg_vid);
        size_t start = 0u, count = 1u;
        uint32_t sub_ty = inst.type_id;
        agg_path_leaf_range(mod, agg_ty, inst.indices, start, count, sub_ty);
        if (is_aggregate_type(mod, inst.type_id)) {
            AggValue sub_av;
            sub_av.fields.reserve(count);
            sub_av.meta.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                const size_t si = start + i;
                sub_av.fields.push_back(si < av.fields.size() ? av.fields[si] : nir_imm_int(&b, 0));
                sub_av.meta.push_back(si < av.meta.size() ? av.meta[si] : AggLeafMeta {});
            }
            bind_agg(inst.result_val, sub_av);
        } else {
            nir_def *r = (start < av.fields.size() && av.fields[start]) ? av.fields[start]
                                                                        : make_zero_def(&b, mod, inst.type_id);
            if (start < av.meta.size()) {
                apply_leaf_meta(inst.result_val, av.meta[start]);
            }
            bind_val(inst.result_val, r);
        }
        break;
    }
    case InstOp::InsertVal: {
        const auto base_id = inst.operands[0];
        const auto oit = oversized_agg_slots.find(base_id);
        const auto *base = get_value(mod, &fn, base_id);
        const bool empty = base && (base->kind == ValueKind::ConstUndef || base->kind == ValueKind::ConstNull);
        // Dense leaf counts saturate, so distinct fields beyond the limit need byte addressing.
        if (oit != oversized_agg_slots.end() || agg_leaf_count(mod, inst.type_id) > kMaxAggLeaves) {
            if (oit == oversized_agg_slots.end() && !empty) {
                fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
                err = "unsupported oversized aggregate source";
                return;
            }
            const auto slot = allocate_scratch_agg(inst.type_id);
            if (fatal_status != NVAIR_OK)
                return;
            if (!empty || base->kind == ValueKind::ConstNull) {
                auto *src = empty ? nullptr : nir_imm_int(&b, static_cast<int>(oit->second.scratch_off));
                emit_mem_copy_loop(kAddrSpacePrivate,
                                   nir_imm_int(&b, static_cast<int>(slot.scratch_off)),
                                   4u,
                                   kAddrSpacePrivate,
                                   src,
                                   empty ? slot.alignment() : oit->second.alignment(),
                                   false,
                                   false,
                                   0u,
                                   slot.byte_size);
            }
            uint64_t boff = 0ULL;
            uint32_t cur_ty = inst.type_id;
            for (uint32_t idx : inst.indices) {
                if (cur_ty >= mod.types.size())
                    break;
                const AirType &t = mod.types[cur_ty];
                if (t.kind == TypeKind::Struct && idx < t.fields.size()) {
                    boff += mod.struct_field_offset(cur_ty, idx);
                    cur_ty = t.fields[idx];
                } else if (t.kind == TypeKind::Array) {
                    boff += static_cast<uint64_t>(idx) * mod.type_size_bytes(t.elem_type);
                    cur_ty = t.elem_type;
                }
            }
            const uint32_t elt_vid = inst.operands[1];
            const uint32_t target_off = slot.scratch_off + static_cast<uint32_t>(boff);
            auto eoit = oversized_agg_slots.find(elt_vid);
            if (eoit != oversized_agg_slots.end()) {
                emit_mem_copy_loop(kAddrSpacePrivate,
                                   nir_imm_int(&b, static_cast<int>(target_off)),
                                   align_for_byte_offset(4u, target_off),
                                   kAddrSpacePrivate,
                                   nir_imm_int(&b, static_cast<int>(eoit->second.scratch_off)),
                                   eoit->second.alignment(),
                                   false,
                                   false,
                                   0u,
                                   eoit->second.byte_size);
            } else {
                const AirValue *elt_v = get_value(mod, &fn, elt_vid);
                const uint32_t elt_ty = (elt_v && elt_v->type_id != kInvalidId) ? elt_v->type_id : cur_ty;
                if (is_aggregate_type(mod, elt_ty)) {
                    std::vector<uint32_t> ltys;
                    std::vector<uint64_t> loffs;
                    flatten_agg_leaves(mod, elt_ty, ltys, &loffs);
                    AggValue sub_av = get_agg_val(elt_vid);
                    for (size_t i = 0; i < ltys.size() && i < sub_av.fields.size(); ++i) {
                        nir_def *lv = sub_av.fields[i] ? sub_av.fields[i] : make_zero_def(&b, mod, ltys[i]);
                        const uint32_t eo = target_off + static_cast<uint32_t>(loffs[i]);
                        emit_store_scratch(
                            &b, lv, nir_imm_int(&b, static_cast<int>(eo)), align_for_byte_offset(4u, eo));
                    }
                } else {
                    emit_store_scratch(&b,
                                       get_val(elt_vid),
                                       nir_imm_int(&b, static_cast<int>(target_off)),
                                       align_for_byte_offset(4u, target_off));
                }
            }
            oversized_agg_slots[inst.result_val] = slot;
            break;
        }
        AggValue av = get_agg_val(inst.operands[0]);
        if (fatal_status != NVAIR_OK)
            return;
        std::vector<uint32_t> leaf_tys;
        flatten_agg_leaves(mod, inst.type_id, leaf_tys);
        if (av.fields.size() < leaf_tys.size()) {
            const size_t old_sz = av.fields.size();
            av.fields.reserve(leaf_tys.size());
            for (size_t i = old_sz; i < leaf_tys.size(); ++i) {
                av.fields.push_back(make_zero_def(&b, mod, leaf_tys[i]));
            }
        }
        if (av.meta.size() < av.fields.size()) {
            av.meta.resize(av.fields.size());
        }
        size_t start = 0u, count = 1u;
        uint32_t sub_ty = kInvalidId;
        agg_path_leaf_range(mod, inst.type_id, inst.indices, start, count, sub_ty);
        const uint32_t elt_vid = inst.operands[1];
        if (scratch_ptr_mask.count(elt_vid)) {
            mark_scratch_untracked();
        }
        const AirValue *elt_v = get_value(mod, &fn, elt_vid);
        const uint32_t elt_ty = (elt_v && elt_v->type_id != kInvalidId) ? elt_v->type_id : sub_ty;
        if (is_aggregate_type(mod, elt_ty)) {
            AggValue sub_av = get_agg_val(elt_vid);
            if (start + count > av.fields.size()) {
                av.fields.resize(start + count, nir_imm_int(&b, 0));
                av.meta.resize(av.fields.size());
            }
            for (size_t i = 0; i < count; ++i) {
                if (i < sub_av.fields.size()) {
                    av.fields[start + i] = sub_av.fields[i];
                }
                if (i < sub_av.meta.size()) {
                    av.meta[start + i] = sub_av.meta[i];
                }
            }
        } else {
            nir_def *elt = get_carried_val(elt_vid);
            if (start >= av.fields.size()) {
                av.fields.resize(start + 1u, elt);
                av.meta.resize(av.fields.size());
            }
            av.fields[start] = elt;
            av.meta[start] = capture_leaf_meta(elt_vid);
        }
        bind_agg(inst.result_val, av);
        break;
    }
    case InstOp::Call:
        lower_call(inst);
        break;
    case InstOp::AtomicRmw: {
        const uint32_t ptr_vid = inst.operands[0];
        if (!check_memory_access(ptr_vid, true))
            return;
        auto smit = scratch_ptr_mask.find(ptr_vid);
        if (smit != scratch_ptr_mask.end()) {
            mark_scratch_regions_dynamic(smit->second);
        }
        const uint32_t aspace = get_ptr_space(ptr_vid);
        const bool is_32 = (aspace == kAddrSpaceThreadgroup || aspace == kAddrSpaceObjectPayload);
        nir_def *addr = coerce_bits(&b, get_val(ptr_vid), is_32 ? 32 : 64, false);
        nir_def *rhs = get_val(inst.operands[1]);
        emit_atomic_ordering_pre_barrier(inst.atomic_ordering, aspace);
        const auto aok = static_cast<AtomicOpKind>(inst.subop);
        auto *guard = aspace == kAddrSpaceThreadgroup ? begin_shared(ptr_vid, addr, rhs->bit_size / 8u, true) : nullptr;
        nir_def *oldv = nullptr;
        if (aok == AtomicOpKind::Nand) {
            oldv = emit_atomic_cas_loop(&b, aspace, addr, rhs, 2);
        } else {
            nir_atomic_op aop = nir_atomic_op_iadd;
            switch (aok) {
            case AtomicOpKind::Xchg:
                aop = nir_atomic_op_xchg;
                break;
            case AtomicOpKind::Add:
                aop = nir_atomic_op_iadd;
                break;
            case AtomicOpKind::Sub:
                aop = nir_atomic_op_iadd;
                rhs = nir_ineg(&b, rhs);
                break;
            case AtomicOpKind::And:
                aop = nir_atomic_op_iand;
                break;
            case AtomicOpKind::Or:
                aop = nir_atomic_op_ior;
                break;
            case AtomicOpKind::Xor:
                aop = nir_atomic_op_ixor;
                break;
            case AtomicOpKind::Max:
                aop = nir_atomic_op_imax;
                break;
            case AtomicOpKind::Min:
                aop = nir_atomic_op_imin;
                break;
            case AtomicOpKind::UMax:
                aop = nir_atomic_op_umax;
                break;
            case AtomicOpKind::UMin:
                aop = nir_atomic_op_umin;
                break;
            case AtomicOpKind::FAdd:
                aop = nir_atomic_op_fadd;
                break;
            case AtomicOpKind::FSub:
                aop = nir_atomic_op_fadd;
                rhs = nir_fneg(&b, rhs);
                break;
            case AtomicOpKind::FMax:
                aop = nir_atomic_op_fmax;
                break;
            case AtomicOpKind::FMin:
                aop = nir_atomic_op_fmin;
                break;
            default:
                break;
            }
            oldv = emit_atomic_op_space(&b, aspace, aop, addr, rhs, target_sm);
        }
        oldv = end_shared(guard, oldv);
        emit_atomic_ordering_post_barrier(inst.atomic_ordering, aspace);
        bind_val(inst.result_val, oldv);
        break;
    }
    case InstOp::CmpXchg: {
        const uint32_t ptr_vid = inst.operands[0];
        if (!check_memory_access(ptr_vid, true))
            return;
        auto smit = scratch_ptr_mask.find(ptr_vid);
        if (smit != scratch_ptr_mask.end()) {
            mark_scratch_regions_dynamic(smit->second);
        }
        const uint32_t aspace = get_ptr_space(ptr_vid);
        const bool is_32 = (aspace == kAddrSpaceThreadgroup || aspace == kAddrSpaceObjectPayload);
        nir_def *addr = coerce_bits(&b, get_val(ptr_vid), is_32 ? 32 : 64, false);
        nir_def *cmp = get_val(inst.operands[1]);
        nir_def *newv = get_val(inst.operands[2]);
        emit_atomic_ordering_pre_barrier(inst.atomic_ordering, aspace);
        auto *guard =
            aspace == kAddrSpaceThreadgroup ? begin_shared(ptr_vid, addr, newv->bit_size / 8u, true) : nullptr;
        nir_def *oldv = end_shared(guard, emit_atomic_cmpxchg_space(&b, aspace, addr, cmp, newv));
        emit_atomic_ordering_post_barrier(inst.atomic_ordering, aspace);
        AggValue av;
        nir_def *matched = nir_ieq(&b, oldv, cmp);
        av.fields.assign({oldv, guard ? nir_iand(&b, guard->condition.ssa, matched) : matched});
        bind_agg(inst.result_val, av);
        break;
    }
    case InstOp::Fence:
        emit_barrier(
            &b, SCOPE_NONE, SCOPE_DEVICE, static_cast<nir_variable_mode>(nir_var_mem_shared | nir_var_mem_global));
        break;
    case InstOp::Freeze:
        if (auto it = oversized_agg_slots.find(inst.operands[0]); it != oversized_agg_slots.end())
            oversized_agg_slots[inst.result_val] = it->second;
        else if (is_aggregate_type(mod, inst.type_id))
            bind_agg(inst.result_val, get_agg_val(inst.operands[0]));
        else {
            apply_leaf_meta(inst.result_val, capture_leaf_meta(inst.operands[0]));
            bind_val(inst.result_val, get_val(inst.operands[0]));
        }
        break;
    }
}

void AirToNirConverter::store_alloca_agg(nir_deref_instr *d, uint32_t ty_id, const AggValue &av, size_t &cursor) {
    if (ty_id < mod.types.size()) {
        const AirType &t = mod.types[ty_id];
        if (t.kind == TypeKind::Struct) {
            for (uint32_t i = 0u; i < t.fields.size(); ++i) {
                store_alloca_agg(nir_build_deref_struct(&b, d, i), t.fields[i], av, cursor);
            }
            return;
        }
        if (t.kind == TypeKind::Array) {
            for (uint32_t i = 0u; i < t.num_elems; ++i) {
                store_alloca_agg(nir_build_deref_array_imm(&b, d, i), t.elem_type, av, cursor);
            }
            return;
        }
    }
    nir_def *lv = (cursor < av.fields.size() && av.fields[cursor]) ? av.fields[cursor] : make_zero_def(&b, mod, ty_id);
    ++cursor;
    const unsigned dst_comps = glsl_get_vector_elements(d->type);
    const unsigned dst_bits = glsl_get_bit_size(d->type);
    nir_def *sv_def = resize_vec(&b, lv, dst_comps);
    if (sv_def->bit_size != dst_bits) {
        sv_def =
            glsl_type_is_float(d->type) ? nir_f2fN(&b, sv_def, dst_bits) : coerce_bits(&b, sv_def, dst_bits, false);
    }
    nir_store_deref(&b, d, sv_def, (1u << dst_comps) - 1u);
}

static bool supported_memory_types(const AirModule &mod, const AirFunction &fn) {
    std::vector<uint32_t> pending;
    std::unordered_set<uint32_t> aggregates;
    for (const auto &inst : fn.insts) {
        if (inst.op == InstOp::Alloca)
            pending.push_back(inst.explicit_type_id);
        else if (inst.op == InstOp::Load)
            pending.push_back(inst.type_id);
        else if (inst.op == InstOp::Store || inst.op == InstOp::AtomicRmw || inst.op == InstOp::CmpXchg) {
            const auto *value = inst.operands.size() > 1 ? get_value(mod, &fn, inst.operands[1]) : nullptr;
            if (!value)
                return false;
            pending.push_back(value->type_id);
        }
    }
    while (!pending.empty()) {
        const auto type = pending.back();
        pending.pop_back();
        if (type >= mod.types.size())
            return false;
        const auto &t = mod.types[type];
        // Boolean storage has a byte conversion. Other integers must exactly match their memory transactions.
        if (t.kind == TypeKind::Integer &&
            t.bit_width != 1 &&
            t.bit_width != 8 &&
            t.bit_width != 16 &&
            t.bit_width != 32 &&
            t.bit_width != 64)
            return false;
        if ((t.kind == TypeKind::Array || t.kind == TypeKind::Vector) && aggregates.insert(type).second)
            pending.push_back(t.elem_type);
        if (t.kind == TypeKind::Struct && aggregates.insert(type).second)
            pending.insert(pending.end(), t.fields.begin(), t.fields.end());
    }
    return true;
}

void AirToNirConverter::run_body() {
    if (!supported_memory_types(mod, fn)) {
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
        err = "Unsupported AIR memory access width";
        return;
    }
    find_escaped_allocas(opencl_pointers && !is_inlined);
    promote_constant_tables();
    if (!is_inlined) {
        init_and_eval_const_globals();
        if (fatal_status != NVAIR_OK)
            return;
        populate_entry_args();
        if (fatal_status != NVAIR_OK) {
            return;
        }
    }
    propagate_pointer_provenance();
    if (fatal_status != NVAIR_OK)
        return;
    if (!propagate_stage_inputs()) {
        reject_stage_input();
        return;
    }

    if (opencl_pointers && !is_inlined)
        propagate_opencl_pointers();
    else if (ep.stage == NVAIR_STAGE_FRAGMENT)
        propagate_pointer_spills();
    if (!multi_block) {
        if (!fn.blocks.empty()) {
            for (uint32_t ii : fn.blocks[0].insts) {
                const AirInst &inst = fn.insts[ii];
                if (inst.op == InstOp::Ret) {
                    if (is_inlined) {
                        emit_inline_return(inst);
                    } else {
                        emit_return_outputs(inst);
                    }
                } else {
                    lower_instruction(inst);
                }
            }
        }
    } else {
        // Promote all PHI nodes and cross-block SSA values to function_temp vars so
        // nir_lower_vars_to_ssa reconstructs valid pruned NIR SSA across arbitrary CFGs.
        // Defer zero-init of scalar/vector cross_vars to the dispatch-tree fallback so
        // structured CFGs do not pin phantom zero live-ranges across early exits.
        std::vector<std::pair<nir_variable *, uint32_t>> deferred_zero_vars;
        std::unordered_map<uint32_t, uint32_t> def_bb;
        for (uint32_t bi = 0; bi < fn.blocks.size(); ++bi) {
            for (uint32_t ii : fn.blocks[bi].insts) {
                const AirInst &inst = fn.insts[ii];
                if (inst.result_val != kInvalidId) {
                    def_bb[inst.result_val] = bi;
                    if (inst.op == InstOp::Phi) {
                        create_cross_var(inst.result_val, inst.type_id, false, &deferred_zero_vars);
                    }
                }
            }
        }
        for (uint32_t bi = 0; bi < fn.blocks.size(); ++bi) {
            for (uint32_t ii : fn.blocks[bi].insts) {
                const AirInst &inst = fn.insts[ii];
                for (size_t oi = 0; oi < inst.operands.size(); ++oi) {
                    const uint32_t opv = inst.operands[oi];
                    // Phi incoming values are read at the end of their predecessor block, not in bi.
                    const uint32_t use_bb =
                        (inst.op == InstOp::Phi && oi < inst.phi_bbs.size()) ? inst.phi_bbs[oi] : bi;
                    auto ap = alloca_paths.find(opv);
                    if (ap != alloca_paths.end()) {
                        // Promote dynamic GEP indices referenced by re-materialized derefs across blocks.
                        for (const auto &step : ap->second.steps) {
                            if (step.kind == AllocaStep::ArrayDyn) {
                                auto dit = def_bb.find(step.idx);
                                if (dit != def_bb.end() && dit->second != use_bb) {
                                    const AirValue *iv = get_value(mod, &fn, step.idx);
                                    if (iv) {
                                        create_cross_var(step.idx, iv->type_id, false, &deferred_zero_vars);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    if (lifetime_only_casts.count(opv)) {
                        continue;
                    }
                    auto it = def_bb.find(opv);
                    if (it != def_bb.end() && it->second != use_bb) {
                        const AirValue *v = get_value(mod, &fn, opv);
                        if (v) {
                            create_cross_var(opv, v->type_id, false, &deferred_zero_vars);
                        }
                    }
                }
            }
        }
        cross_var_def_bb.clear();
        for (const auto &kv : cross_vars) {
            auto dit = def_bb.find(kv.first);
            if (dit != def_bb.end()) {
                cross_var_def_bb[kv.first] = dit->second;
            }
        }
        nir_variable *pc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "cfg_pc");
        if (!try_emit_structured_cfg(pc_var)) {
            for (const auto &dz : deferred_zero_vars) {
                store_var_typed(&b, dz.first, make_zero_def(&b, mod, dz.second));
            }
            nir_variable *done_var = nir_local_variable_create(b.impl, glsl_bool_type(), "cfg_done");
            nir_store_var(&b, pc_var, nir_imm_int(&b, 0), 1);
            nir_store_var(&b, done_var, nir_imm_bool(&b, false), 1);

            nir_push_loop(&b);
            nir_def *pc = nir_load_var(&b, pc_var);
            emit_dispatch_tree(pc, 0, static_cast<uint32_t>(fn.blocks.size() - 1), pc_var, done_var);
            nir_push_if(&b, nir_load_var(&b, done_var));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, nullptr);
            nir_pop_loop(&b, nullptr);
        }
    }
    if (scratch_layout && !scratch_layout->has_untracked_ptr) {
        for (const auto &inst : fn.insts) {
            if (inst.op == InstOp::Phi &&
                inst.type_id < mod.types.size() &&
                (mod.types[inst.type_id].kind == TypeKind::Pointer ||
                 mod.types[inst.type_id].kind == TypeKind::OpaquePointer) &&
                mod.types[inst.type_id].addrspace == kAddrSpacePrivate) {
                scratch_layout->has_untracked_ptr = true;
                break;
            }
        }
    }
}

struct FixedReadState {
    FixedCbufReads &reads;
    uint8_t used;
    bool eligible[NV_ROOT_CBUF_MAX_BUFFERS];
};

// A constant pointer may escape. Keep its VA intact and promote only proven fixed-offset reads.
static bool promote_constant_read(nir_builder *b, nir_intrinsic_instr *load, void *data) {
    if (load->intrinsic != nir_intrinsic_load_global_constant ||
        nir_intrinsic_access(load) != (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)) {
        return false;
    }

    nir_def *base = load->src[0].ssa;
    uint64_t offset = 0;
    if (const nir_alu_instr *add = nir_def_as_alu_or_null(base)) {
        if (add->op != nir_op_iadd || add->def.bit_size != 64u || !nir_src_is_const(add->src[1].src)) {
            return false;
        }
        offset = nir_alu_src_as_uint(add->src[1]);
        base = add->src[0].src.ssa;
    }
    const uint32_t bytes = load->def.num_components * load->def.bit_size / 8u;
    if (!bytes ||
        bytes > 16u ||
        (bytes & (bytes - 1u)) ||
        offset > NV_HW_CBUF_MAX_BYTES - bytes ||
        offset % bytes ||
        nir_intrinsic_align(load) < bytes ||
        base->bit_size != 64u ||
        base->num_components != 1u ||
        !nir_def_is_intrinsic(base)) {
        return false;
    }

    const nir_intrinsic_instr *root = nir_def_as_intrinsic(base);
    if (root->intrinsic != nir_intrinsic_ldc_nv ||
        nir_intrinsic_base(root) != 0u ||
        !nir_src_is_const(root->src[0]) ||
        nir_src_as_uint(root->src[0]) != NV_ROOT_CBUF_INDEX ||
        !nir_src_is_const(root->src[1])) {
        return false;
    }
    const uint64_t field = nir_src_as_uint(root->src[1]) - NV_ROOT_CBUF_BUFFERS_OFFSET;
    if (field % 8u || field / 8u >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return false;
    }
    const uint32_t slot = static_cast<uint32_t>(field / 8u);
    auto &state = *static_cast<FixedReadState *>(data);
    if (!state.eligible[slot]) {
        return false;
    }

    uint8_t &bank = state.reads.bank[slot];
    if (!bank) {
        if (state.used == NV_MAX_HW_CBUFS) {
            return false;
        }
        bank = ++state.used;
    }
    uint32_t &span = state.reads.span[slot];
    span = std::max(span, static_cast<uint32_t>(offset) + bytes);
    b->cursor = nir_before_instr(&load->instr);
    nir_def *v = emit_ldc(
        b, load->def.num_components, load->def.bit_size, bank, nir_imm_int(b, static_cast<int>(offset)), bytes);
    nir_def_replace(&load->def, v);
    return true;
}

void FixedCbufReads::lower(nir_shader *nir, const NVAirReflection &refl) {
    if (refl.num_hw_cbufs >= NV_MAX_HW_CBUFS) {
        return;
    }
    // After inlining, a coherent or volatile use may share a root with an ordinary fixed read.
    nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
        nir_foreach_instr(ins, block) {
            if (ins->type != nir_instr_type_intrinsic)
                continue;
            auto *op = nir_instr_as_intrinsic(ins);
            if (op->intrinsic == nir_intrinsic_load_global &&
                (nir_intrinsic_access(op) & (ACCESS_COHERENT | ACCESS_VOLATILE)))
                return;
        }
    }
    FixedReadState state {*this, refl.num_hw_cbufs, {}};
    bool seen[NV_ROOT_CBUF_MAX_BUFFERS] {};
    for (uint32_t i = 0; i < refl.num_hw_cbufs; ++i) {
        if (refl.hw_cbuf_slots[i] >= NV_ROOT_CBUF_MAX_BUFFERS) {
            return;
        }
        seen[refl.hw_cbuf_slots[i]] = true;
    }
    for (uint32_t i = 0; i < refl.num_bindings; ++i) {
        const NVAirBinding &arg = refl.bindings[i];
        if (arg.kind != NVAIR_BINDING_BUFFER && !nvair_is_indirect_binding(arg.kind)) {
            continue;
        }
        if (arg.slot >= NV_ROOT_CBUF_MAX_BUFFERS || arg.array_size != 1u) {
            return;
        }
        state.eligible[arg.slot] = !seen[arg.slot] &&
                                   arg.kind == NVAIR_BINDING_BUFFER &&
                                   arg.address_space == kAddrSpaceConstant &&
                                   arg.access == NVAIR_ACCESS_READ;
        seen[arg.slot] = true;
    }
    if (std::find(std::begin(state.eligible), std::end(state.eligible), true) != std::end(state.eligible)) {
        nir_shader_intrinsics_pass(nir, promote_constant_read, nir_metadata_control_flow, &state);
    }
}

void FixedCbufReads::apply(NVAirReflection &refl) const {
    for (uint32_t slot = 0; slot < NV_ROOT_CBUF_MAX_BUFFERS; ++slot) {
        if (bank[slot]) {
            refl.hw_cbuf_slots[bank[slot] - 1u] = static_cast<uint8_t>(slot);
            refl.hw_cbuf_max_bytes[bank[slot] - 1u] = span[slot];
            ++refl.num_hw_cbufs;
        }
    }
}

// NAK has no stencil export. Each face must have a single eight-bit reference on every surviving path.
static bool lower_stencil_reference(nir_shader *nir, NVAirStencilReference &ref) {
    auto *var = nir_find_variable_with_location(nir, nir_var_shader_out, FRAG_RESULT_STENCIL);
    if (!var)
        return false;
    auto *impl = nir_shader_get_entrypoint(nir);
    auto *zeros = _mesa_pointer_hash_table_create(nir);
    if (!zeros)
        return false;
    auto lowByte = [&](nir_scalar value) {
        // A term with no low bits cannot affect the stencil byte of a sum, OR or XOR.
        while (nir_scalar_is_alu(value)) {
            const auto op = nir_scalar_alu_op(value);
            if (op != nir_op_iadd && op != nir_op_ior && op != nir_op_ixor)
                break;
            const auto x = nir_scalar_chase_alu_src(value, 0);
            const auto y = nir_scalar_chase_alu_src(value, 1);
            if (nir_def_num_lsb_zero(zeros, x) >= CHAR_BIT)
                value = y;
            else if (nir_def_num_lsb_zero(zeros, y) >= CHAR_BIT)
                value = x;
            else
                break;
        }
        return value;
    };
    auto constant = [&](nir_scalar value) -> std::optional<uint8_t> {
        if (nir_scalar_is_const(value))
            return static_cast<uint8_t>(nir_scalar_as_uint(value));
        if (nir_def_num_lsb_zero(zeros, value) >= CHAR_BIT)
            return 0;
        return std::nullopt;
    };
    auto frontOnTrue = [](nir_scalar cond) -> std::optional<bool> {
        if (cond.def->bit_size != 1)
            return std::nullopt;
        bool front = true;
        if (nir_scalar_is_alu(cond) && nir_scalar_alu_op(cond) == nir_op_inot) {
            cond = nir_scalar_chase_alu_src(cond, 0);
            front = false;
        } else if (nir_scalar_is_alu(cond) && nir_scalar_alu_op(cond) == nir_op_ixor) {
            auto x = nir_scalar_chase_alu_src(cond, 0);
            auto y = nir_scalar_chase_alu_src(cond, 1);
            if (nir_scalar_is_const(x))
                std::swap(x, y);
            if (!nir_scalar_is_const(y))
                return std::nullopt;
            cond = x;
            front = nir_scalar_is_zero(y);
        }
        if (!nir_scalar_is_intrinsic(cond) || nir_scalar_intrinsic_op(cond) != nir_intrinsic_load_front_face)
            return std::nullopt;
        return front;
    };
    std::optional<uint8_t> front, back;
    nir_foreach_block(block, impl) {
        nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
                continue;
            auto *store = nir_instr_as_intrinsic(instr);
            if (store->intrinsic != nir_intrinsic_store_deref || nir_intrinsic_get_var(store, 0) != var)
                continue;
            auto value = lowByte(nir_scalar_resolved(store->src[1].ssa, 0));
            std::optional<uint8_t> fv, bv;
            if (nir_scalar_is_alu(value) &&
                (nir_scalar_alu_op(value) == nir_op_bcsel || nir_scalar_alu_op(value) == nir_op_b2i32)) {
                const auto face = frontOnTrue(nir_scalar_chase_alu_src(value, 0));
                if (nir_scalar_alu_op(value) == nir_op_bcsel) {
                    fv = constant(lowByte(nir_scalar_chase_alu_src(value, 1)));
                    bv = constant(lowByte(nir_scalar_chase_alu_src(value, 2)));
                } else {
                    fv = 1;
                    bv = 0;
                }
                if (!face && fv != bv)
                    return false;
                if (face && !*face)
                    std::swap(fv, bv);
            } else {
                fv = bv = constant(value);
            }
            std::optional<bool> onFront;
            for (auto *node = &block->cf_node; node->parent; node = node->parent) {
                if (node->parent->type != nir_cf_node_if)
                    continue;
                auto *branch = nir_cf_node_as_if(node->parent);
                const auto face = frontOnTrue(nir_scalar_resolved(branch->condition.ssa, 0));
                if (!face)
                    continue;
                while (!nir_cf_node_is_first(node))
                    node = nir_cf_node_prev(node);
                onFront = *face == (nir_cf_node_as_block(node) == nir_if_first_then_block(branch));
                break;
            }
            if (!onFront || *onFront) {
                if (!fv || (front && front != fv))
                    return false;
                front = fv;
            }
            if (!onFront || !*onFront) {
                if (!bv || (back && back != bv))
                    return false;
                back = bv;
            }
            nir_instr_remove(instr);
        }
    }
    if (!front && !back)
        return false;
    ref = NVAirStencilReference {true, front ? *front : *back, back ? *back : *front};
    nir_progress(true, impl, nir_metadata_control_flow);
    nir_opt_dce(nir);
    exec_node_remove(&var->node);
    nir_shader_gather_info(nir, impl);
    return true;
}

NVAirStatus translate_air_to_nir(const AirModule &mod,
                                 const AirEntryPoint &ep,
                                 const struct nak_compiler *nak,
                                 const NVAirCompileOptions *opts,
                                 const std::vector<LinkedAirUnit> *linked_units,
                                 nir_shader **out_nir,
                                 NVAirReflection &out_reflection,
                                 std::vector<uint8_t> *out_rodata,
                                 std::string &out_err,
                                 ScratchLayoutInfo *out_scratch_layout,
                                 uint8_t target_sm) {
    *out_nir = nullptr;
    std::memset(&out_reflection, 0, sizeof(out_reflection));
    if (out_rodata) {
        out_rodata->clear();
    }
    if (out_scratch_layout) {
        out_scratch_layout->regions.clear();
        out_scratch_layout->has_untracked_ptr = false;
    }

    if (ep.func_index >= mod.functions.size()) {
        out_err = "entry function index out of bounds";
        return NVAIR_ERR_ENTRY_NOT_FOUND;
    }
    const AirFunction &fn = mod.functions[ep.func_index];
    if (fn.is_declaration) {
        out_err = "entry function has no definition body";
        return NVAIR_ERR_ENTRY_NOT_FOUND;
    }

    const mesa_shader_stage stage = ep.patch_enabled ? MESA_SHADER_TESS_EVAL : map_stage(ep.stage);
    bool hasStencil = false;
    for (size_t i = 0; i < ep.outputs.size(); ++i) {
        const auto &out = ep.outputs[i];
        if (out.disabled || out.semantic != OutSemantic::Stencil)
            continue;
        auto type = fn.func_type_id < mod.types.size() ? mod.types[fn.func_type_id].ret_type : kInvalidId;
        if (type < mod.types.size() && mod.types[type].kind == TypeKind::Struct) {
            const auto &fields = mod.types[type].fields;
            type = fields.size() == ep.outputs.size() ? fields[i] : kInvalidId;
        } else if (ep.outputs.size() != 1) {
            type = kInvalidId;
        }
        if (hasStencil ||
            stage != MESA_SHADER_FRAGMENT ||
            ep.early_fragment_tests ||
            type >= mod.types.size() ||
            mod.types[type].kind != TypeKind::Integer ||
            mod.types[type].bit_width != 32 ||
            (!out.type_name.empty() && out.type_name != "uint")) {
            out_err = "Stencil output requires a single uint and late fragment tests";
            return NVAIR_ERR_UNSUPPORTED_IR;
        }
        hasStencil = true;
    }
    nir_shader *nir = nir_shader_create(nullptr, stage, nak_nir_options(nak));
    if (!nir) {
        out_err = "failed to allocate nir_shader";
        return NVAIR_ERR_OUT_OF_MEMORY;
    }

    if (ep.patch_enabled) {
        nir->info.tess._primitive_mode = ep.patch_quad ? TESS_PRIMITIVE_QUADS : TESS_PRIMITIVE_TRIANGLES;
    }
    nir->info.name = ralloc_strdup(nir, ep.name.c_str());
    nir->info.next_stage = MESA_SHADER_NONE;
    nir->info.api_subgroup_size = NAK_SUBGROUP_SIZE;
    nir->info.min_subgroup_size = NAK_SUBGROUP_SIZE;
    nir->info.max_subgroup_size = NAK_SUBGROUP_SIZE;

    if (stage == MESA_SHADER_COMPUTE || stage == MESA_SHADER_MESH || stage == MESA_SHADER_TASK) {
        uint16_t wg[3] {32, 1, 1};
        bool variable_wg = false;
        if (stage != MESA_SHADER_COMPUTE || ep.has_fixed_workgroup_size) {
            wg[0] = ep.workgroup_size[0] ? ep.workgroup_size[0] : 1;
            wg[1] = ep.workgroup_size[1] ? ep.workgroup_size[1] : 1;
            wg[2] = ep.workgroup_size[2] ? ep.workgroup_size[2] : 1;
        } else if (stage == MESA_SHADER_COMPUTE) {
            // The compile target controls register allocation. The PSO publishes the resulting residency limit.
            wg[0] = ep.max_threads_per_threadgroup ? ep.max_threads_per_threadgroup : 512u;
            wg[1] = 1;
            wg[2] = 1;
            variable_wg = true;
        }
        nir->info.workgroup_size[0] = wg[0];
        nir->info.workgroup_size[1] = wg[1];
        nir->info.workgroup_size[2] = wg[2];
        nir->info.workgroup_size_variable = variable_wg;
    }
    if (stage == MESA_SHADER_FRAGMENT) {
        nir->info.fs.early_fragment_tests = ep.early_fragment_tests;
    }
    if (stage == MESA_SHADER_TASK) {
        nir->info.next_stage = MESA_SHADER_MESH;
    } else if (stage == MESA_SHADER_MESH) {
        nir->info.next_stage = MESA_SHADER_FRAGMENT;
        nir->info.mesh.max_vertices_out = ep.max_vertices ? ep.max_vertices : 64;
        nir->info.mesh.max_primitives_out = ep.max_primitives ? ep.max_primitives : 64;
        if (ep.mesh_topology == 0) {
            nir->info.mesh.primitive_type = MESA_PRIM_POINTS;
        } else if (ep.mesh_topology == 1) {
            nir->info.mesh.primitive_type = MESA_PRIM_LINES;
        } else {
            nir->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
        }
    }

    nir_function *entry = nir_function_create(nir, ep.name.c_str());
    entry->is_entrypoint = true;
    nir_function_impl *impl = nir_function_impl_create(entry);

    std::vector<uint8_t> local_rodata;
    ScratchLayoutInfo local_scratch_layout;
    AirToNirConverter conv(mod, ep, fn, opts, nir, impl, out_reflection, out_err);
    conv.target_sm = target_sm;
    conv.linked_units = linked_units;
    conv.rodata_pool = out_rodata ? out_rodata : &local_rodata;
    conv.scratch_layout = out_scratch_layout ? out_scratch_layout : &local_scratch_layout;
    const NVAirStatus st = conv.run();
    if (st != NVAIR_OK) {
        ralloc_free(nir);
        return st;
    }

    if (hasStencil && !lower_stencil_reference(nir, out_reflection.stencil_reference)) {
        ralloc_free(nir);
        out_err = "Stencil output requires a fixed reference per face";
        return NVAIR_ERR_UNSUPPORTED_IR;
    }
    nir_validate_shader(nir, "after air_to_nir");
    *out_nir = nir;
    return NVAIR_OK;
}

}
