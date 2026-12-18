//
// air_to_nir.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_to_nir_internal.hpp"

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
        if (n.find("texture") != std::string::npos ||
            n.find("sampler") != std::string::npos ||
            n.find("depth2d") != std::string::npos ||
            n.find("depthcube") != std::string::npos ||
            n.find("_depth_") != std::string::npos) {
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
    const AirType &t = mod.types[ty_id];
    if (t.kind == TypeKind::Vector) {
        return is_float_type(mod, t.elem_type);
    }
    return t.kind == TypeKind::Half ||
           t.kind == TypeKind::Float ||
           t.kind == TypeKind::Double ||
           t.kind == TypeKind::BFloat;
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
    // Allow wider sub-chunks (e.g. 16B-aligned float3 -> 8B+4B, half3 -> 4B+2B) while capping
    // alignment so nak_mem_access_size_align's next-pow2 read rounding can never over-fetch
    // past total_bytes on any chunk (including sizes like 14B where 8+4+2 must cap at 4B).
    if (total_bytes > 0u && (total_bytes & (total_bytes - 1u)) != 0u && a > elem_bytes) {
        auto overfetches = [&](uint32_t cand) -> bool {
            uint32_t off = 0u;
            while (off < total_bytes) {
                const uint32_t rem = total_bytes - off;
                const uint32_t mask = cand | off;
                const uint32_t cur_align = mask & (~mask + 1u);
                uint32_t next_p2 = 1u;
                while (next_p2 < rem) {
                    next_p2 <<= 1u;
                }
                const uint32_t chunk = std::min<uint32_t>(std::min<uint32_t>(next_p2, cur_align), 16u);
                if (chunk > rem) {
                    return true;
                }
                off += chunk;
            }
            return false;
        };
        while (a > elem_bytes && overfetches(a)) {
            a >>= 1u;
        }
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
    if (depth > 16 || ty_id >= mod.types.size()) {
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
    if (depth > 16 || ty_id >= mod.types.size()) {
        return 1u;
    }
    const AirType &t = mod.types[ty_id];
    if (t.kind == TypeKind::Struct) {
        size_t total = 0u;
        for (uint32_t fty : t.fields) {
            total += agg_leaf_count(mod, fty, depth + 1);
            if (total >= kMaxAggLeaves) {
                return kMaxAggLeaves;
            }
        }
        return total;
    }
    if (t.kind == TypeKind::Array) {
        const uint64_t n = std::min<uint64_t>(t.num_elems, 64ULL);
        const size_t ec = agg_leaf_count(mod, t.elem_type, depth + 1);
        const size_t total = static_cast<size_t>(n) * ec;
        return total > kMaxAggLeaves ? kMaxAggLeaves : total;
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
    const bool use_const = is_const && !is_coherent && !is_volatile;
    const nir_intrinsic_op op = use_const ? nir_intrinsic_load_global_constant : nir_intrinsic_load_global;
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, op);
    intrin->num_components = static_cast<uint8_t>(comps);
    intrin->src[0] = nir_src_for_ssa(addr);
    nir_intrinsic_set_align_mul(intrin, is_bool ? 1u : effective_access_align(comps, mem_bits, align));
    nir_intrinsic_set_align_offset(intrin, 0);
    unsigned acc = 0u;
    if (use_const) {
        acc |= ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE | ACCESS_RESTRICT;
    } else {
        if (is_coherent || is_volatile) {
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
    nir_intrinsic_set_align_mul(intrin,
                                is_bool ? 1u : effective_access_align(mval->num_components, mval->bit_size, align));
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
    nir_store_var(b, cur_var, init_val, 0x1);
    nir_push_loop(b);
    {
        nir_def *oldv = nir_load_var(b, cur_var);
        nir_def *nextv = (op_kind == 0)   ? nir_fmin(b, oldv, rhs)
                         : (op_kind == 1) ? nir_fmax(b, oldv, rhs)
                                          : nir_inot(b, nir_iand(b, oldv, rhs));
        nir_def *prev = emit_atomic_cmpxchg_space(b, aspace, addr, oldv, nextv);
        nir_store_var(b, cur_var, prev, 0x1);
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

nir_def *emit_subgroup_scan_reduce(nir_builder *b, nir_intrinsic_op op, nir_op red_op, nir_def *src) {
    // NAK scan/reduce supports 32/64-bit integer and 16/32-bit float; widen 8/16-bit ints.
    const unsigned orig_bits = src->bit_size;
    const bool is_int_narrow = (orig_bits < 32) && (red_op == nir_op_iadd ||
                                                    red_op == nir_op_imul ||
                                                    red_op == nir_op_imin ||
                                                    red_op == nir_op_imax ||
                                                    red_op == nir_op_umin ||
                                                    red_op == nir_op_umax ||
                                                    red_op == nir_op_iand ||
                                                    red_op == nir_op_ior ||
                                                    red_op == nir_op_ixor);
    nir_def *work = src;
    if (is_int_narrow) {
        const bool is_signed = (red_op == nir_op_imin || red_op == nir_op_imax);
        work = is_signed ? nir_i2i32(b, src) : nir_u2u32(b, src);
    }

    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, op);
    intrin->num_components = work->num_components;
    intrin->src[0] = nir_src_for_ssa(work);
    nir_intrinsic_set_reduction_op(intrin, red_op);
    if (op == nir_intrinsic_reduce) {
        nir_intrinsic_set_cluster_size(intrin, 0);
    }
    nir_def_init(&intrin->instr, &intrin->def, work->num_components, work->bit_size);
    nir_builder_instr_insert(b, &intrin->instr);

    nir_def *res = &intrin->def;
    if (is_int_narrow) {
        res = nir_u2uN(b, res, orig_bits);
    }
    return res;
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
        if ((var->type->base_type == GLSL_TYPE_FLOAT16 || var->type->base_type == GLSL_TYPE_FLOAT ||
             var->type->base_type == GLSL_TYPE_DOUBLE) &&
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

float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    uint32_t fbits = 0;
    if (exp == 0) {
        if (frac == 0) {
            fbits = sign;
        } else {
            uint32_t f = frac;
            int32_t e = -14;
            while ((f & 0x400u) == 0) {
                f <<= 1;
                --e;
            }
            f &= 0x3FFu;
            fbits = sign | (static_cast<uint32_t>(e + 127) << 23) | (f << 13);
        }
    } else if (exp == 31) {
        fbits = sign | 0x7F800000u | (frac << 13);
    } else {
        fbits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &fbits, sizeof(out));
    return out;
}

NVAirInlineSampler decode_air_inline_sampler(uint64_t bits) {
    NVAirInlineSampler s {};
    s.raw_bits = bits;
    s.addr_u = static_cast<uint8_t>(bits & 0x7u);
    s.addr_v = static_cast<uint8_t>((bits >> 3) & 0x7u);
    s.addr_w = static_cast<uint8_t>((bits >> 6) & 0x7u);
    s.mag_filter = static_cast<uint8_t>((bits >> 9) & 0x3u);
    s.min_filter = static_cast<uint8_t>((bits >> 11) & 0x3u);
    s.mip_filter = static_cast<uint8_t>((bits >> 13) & 0x3u);
    s.normalized_coords = ((bits >> 15) & 0x1u) == 0u;
    // Apple AIR @__air_sampler_state layout:
    //   bits[19:16] = compare_func (0=never, 1=less, 2=less_equal, 3=greater,
    //                               4=greater_equal, 5=equal, 6=not_equal, 7=always, 8=none)
    //   bits[23:20] = max_anisotropy - 1 (0..15 -> 1..16)
    s.compare_func = static_cast<uint8_t>((bits >> 16) & 0xFu);
    s.max_anisotropy = static_cast<uint8_t>(((bits >> 20) & 0xFu) + 1u);
    s.lod_min_clamp = fp16_to_f32(static_cast<uint16_t>((bits >> 24) & 0xFFFFu));
    s.lod_max_clamp = fp16_to_f32(static_cast<uint16_t>((bits >> 40) & 0xFFFFu));
    s.border_color = static_cast<uint8_t>((bits >> 56) & 0x3u);
    return s;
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
                                           uint32_t total_bytes) {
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
        if (src_aspace == kAddrSpaceThreadgroup)
            return emit_load_shared(&b, 1, lbits, a, la);
        if (src_aspace == kAddrSpacePrivate)
            return emit_load_scratch(&b, 1, lbits, a, la);
        return emit_load_global(&b, 1, lbits, a, la, src_is_ro);
    };
    auto do_store = [&](nir_def *v, nir_def *a, uint32_t sa) {
        if (dst_aspace == kAddrSpaceObjectPayload)
            emit_store_task_payload(&b, v, a, sa);
        else if (dst_aspace == kAddrSpaceThreadgroup)
            emit_store_shared(&b, v, a, sa);
        else if (dst_aspace == kAddrSpacePrivate)
            emit_store_scratch(&b, v, a, sa);
        else
            emit_store_global(&b, v, a, sa);
    };
    if (main_bytes > 0u) {
        nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "agg_cp_i");
        nir_store_var(&b, iv, nir_imm_int(&b, 0), 0x1);
        nir_push_loop(&b);
        {
            nir_def *off32 = nir_load_var(&b, iv);
            nir_push_if(&b, nir_uge_imm(&b, off32, main_bytes));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, nullptr);
            nir_def *sa = nir_iadd(&b, src_base, src_is_32 ? off32 : nir_u2u64(&b, off32));
            nir_def *da = nir_iadd(&b, dst_base, dst_is_32 ? off32 : nir_u2u64(&b, off32));
            do_store(do_load(sa, bits, step), da, step);
            nir_store_var(&b, iv, nir_iadd_imm(&b, off32, static_cast<int64_t>(step)), 0x1);
        }
        nir_pop_loop(&b, nullptr);
    }
    for (uint32_t rem = main_bytes; rem < total_bytes; ++rem) {
        nir_def *sa = nir_iadd_imm(&b, src_base, static_cast<int64_t>(rem));
        nir_def *da = nir_iadd_imm(&b, dst_base, static_cast<int64_t>(rem));
        do_store(do_load(sa, 8u, 1u), da, 1u);
    }
}

void AirToNirConverter::serialize_const_val(uint32_t vid, uint32_t ty_id, uint8_t *dst, size_t dst_sz) const {
    if (dst_sz == 0) {
        return;
    }
    const AirValue *v = get_value(mod, nullptr, vid);
    if (!v || v->kind == ValueKind::ConstNull || v->kind == ValueKind::ConstUndef) {
        return;
    }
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
        if (t.kind == TypeKind::Struct) {
            for (size_t i = 0; i < t.fields.size() && i < v->elements.size(); ++i) {
                const size_t foff = static_cast<size_t>(mod.struct_field_offset(eff_ty, static_cast<uint32_t>(i)));
                const size_t fsz = static_cast<size_t>(mod.type_size_bytes(t.fields[i]));
                if (foff < dst_sz) {
                    serialize_const_val(v->elements[i], t.fields[i], dst + foff, std::min(fsz, dst_sz - foff));
                }
            }
        } else if (t.kind == TypeKind::Array || t.kind == TypeKind::Vector) {
            const size_t esz = std::max<size_t>(1u, static_cast<size_t>(mod.type_size_bytes(t.elem_type)));
            for (size_t i = 0; i < v->elements.size() && (i * esz) < dst_sz; ++i) {
                serialize_const_val(v->elements[i], t.elem_type, dst + i * esz, std::min(esz, dst_sz - i * esz));
            }
        }
    }
}

void AirToNirConverter::init_and_eval_const_globals() {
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
            auto fnit = mod.func_const_names.find(gid);
            if (opts && opts->function_constants) {
                for (uint32_t i = 0; i < opts->num_function_constants; ++i) {
                    const NVAirFunctionConstant &fc = opts->function_constants[i];
                    const bool matched = fc.is_named
                                             ? (fnit != mod.func_const_names.end() &&
                                                fnit->second.size() == strnlen(fc.name, sizeof(fc.name)) &&
                                                std::memcmp(fnit->second.data(), fc.name, fnit->second.size()) == 0)
                                             : (fc.index == fcit->second);
                    if (matched) {
                        const size_t copy_n = std::min<size_t>({sz, fc.byte_size, sizeof(fc.data)});
                        if (copy_n > 0) {
                            std::memcpy(bytes.data(), fc.data, copy_n);
                        }
                        defined_func_const_globals.insert(gid);
                        break;
                    }
                }
            }
            const_global_bytes[gid] = std::move(bytes);
            continue;
        }
        if (v.addrspace == kAddrSpaceConstant || v.is_constant_global) {
            std::vector<uint8_t> bytes(sz, 0u);
            if (v.global_init_val != kInvalidId) {
                serialize_const_val(v.global_init_val, v.global_elem_type, bytes.data(), sz);
            }
            const_global_bytes[gid] = std::move(bytes);
        }
    }

    // Evaluate global constructors (_GLOBAL__sub_I_*) that compute derived function-constant globals.
    struct EvalPtr {
        uint32_t root_id = kInvalidId;
        uint64_t byte_off = 0;
        bool is_alloca = false;
    };
    auto eval_ctor_fn = [&](auto &&self,
                            const AirFunction &cur_fn,
                            const std::vector<std::vector<uint8_t>> &arg_vals,
                            const std::vector<std::pair<bool, EvalPtr>> &arg_ptrs,
                            std::unordered_map<uint32_t, std::vector<uint8_t>> &alloca_mem,
                            uint32_t &next_alloca_id,
                            uint32_t depth,
                            std::vector<uint8_t> &ret_bytes,
                            bool &ret_has_ptr,
                            EvalPtr &ret_ptr) -> void {
        if (cur_fn.is_declaration || cur_fn.blocks.empty() || depth > 8u) {
            return;
        }
        std::unordered_map<uint32_t, std::vector<uint8_t>> regs;
        std::unordered_map<uint32_t, EvalPtr> ptr_regs;
        for (size_t ai = 0; ai < cur_fn.arg_vals.size(); ++ai) {
            if (ai < arg_vals.size() && !arg_vals[ai].empty()) {
                regs[cur_fn.arg_vals[ai]] = arg_vals[ai];
            }
            if (ai < arg_ptrs.size() && arg_ptrs[ai].first) {
                ptr_regs[cur_fn.arg_vals[ai]] = arg_ptrs[ai].second;
            }
        }
        auto resolve_ptr = [&](auto &&rself, uint32_t vid, EvalPtr &out) -> bool {
            auto pit = ptr_regs.find(vid);
            if (pit != ptr_regs.end()) {
                out = pit->second;
                return true;
            }
            if (vid < mod.values.size() && mod.values[vid].kind == ValueKind::GlobalVar) {
                out = EvalPtr {vid, 0ULL, false};
                return true;
            }
            const AirValue *av = get_value(mod, &cur_fn, vid);
            if (av && av->kind == ValueKind::ConstExpr) {
                if (av->expr_op == 11 && av->expr_operands.size() >= 3) {
                    return rself(rself, av->expr_operands[2], out);
                }
                uint32_t base_vid = kInvalidId;
                uint64_t boff = 0ULL;
                if (decode_const_gep(*av, base_vid, boff)) {
                    if (rself(rself, base_vid, out)) {
                        out.byte_off += boff;
                        return true;
                    }
                }
            }
            return false;
        };
        auto get_bytes = [&](uint32_t vid, size_t want_sz) -> std::vector<uint8_t> {
            auto it = regs.find(vid);
            if (it != regs.end()) {
                std::vector<uint8_t> out = it->second;
                if (out.size() < want_sz)
                    out.resize(want_sz, 0u);
                return out;
            }
            std::vector<uint8_t> out(want_sz, 0u);
            const AirValue *av = get_value(mod, &cur_fn, vid);
            if (av) {
                serialize_const_val(vid, av->type_id, out.data(), want_sz);
            }
            return out;
        };
        auto read_u64 = [&](uint32_t vid, unsigned bits, bool sign_ext) -> uint64_t {
            auto buf = get_bytes(vid, 8u);
            uint64_t val = 0;
            std::memcpy(&val, buf.data(), 8u);
            if (bits < 64u) {
                const uint64_t mask = (1ULL << bits) - 1ULL;
                val &= mask;
                if (sign_ext && bits > 0 && (val & (1ULL << (bits - 1u)))) {
                    val |= ~mask;
                }
            }
            return val;
        };
        auto write_u64 = [&](uint32_t dst_vid, uint64_t val, size_t nbytes) {
            std::vector<uint8_t> out(std::max<size_t>(1u, nbytes), 0u);
            std::memcpy(out.data(), &val, std::min<size_t>(out.size(), sizeof(val)));
            regs[dst_vid] = std::move(out);
        };
        auto get_mem_for_read = [&](const EvalPtr &ep) -> const std::vector<uint8_t> * {
            if (ep.is_alloca) {
                auto ait = alloca_mem.find(ep.root_id);
                return (ait != alloca_mem.end()) ? &ait->second : nullptr;
            }
            auto git = const_global_bytes.find(ep.root_id);
            return (git != const_global_bytes.end()) ? &git->second : nullptr;
        };
        auto get_mem_for_write = [&](const EvalPtr &ep, size_t min_end) -> std::vector<uint8_t> * {
            if (ep.is_alloca) {
                auto &buf = alloca_mem[ep.root_id];
                if (buf.size() < min_end) {
                    buf.resize(min_end, 0u);
                }
                return &buf;
            }
            if (ep.root_id < mod.values.size() && mod.values[ep.root_id].kind == ValueKind::GlobalVar) {
                auto git = const_global_bytes.find(ep.root_id);
                if (git == const_global_bytes.end()) {
                    const size_t gsz = std::max<size_t>(
                        min_end, static_cast<size_t>(mod.type_size_bytes(mod.values[ep.root_id].global_elem_type)));
                    git = const_global_bytes.emplace(ep.root_id, std::vector<uint8_t>(std::max<size_t>(1u, gsz), 0u))
                              .first;
                }
                if (git->second.size() < min_end) {
                    git->second.resize(min_end, 0u);
                }
                return &git->second;
            }
            return nullptr;
        };

        uint32_t cur_bb = 0;
        uint32_t prev_bb = kInvalidId;
        for (uint32_t step = 0; step < 8192u && cur_bb < cur_fn.blocks.size(); ++step) {
            uint32_t next_bb = kInvalidId;
            for (uint32_t ii : cur_fn.blocks[cur_bb].insts) {
                const AirInst &ins = cur_fn.insts[ii];
                const unsigned rbits = scalar_bit_size(mod, ins.type_id);
                const unsigned rcomps = value_num_components(mod, ins.type_id);
                const uint64_t type_sz = (ins.type_id < mod.types.size()) ? mod.type_size_bytes(ins.type_id) : 0ULL;
                const size_t rbytes = std::max<size_t>(
                    1u,
                    type_sz > 0ULL ? static_cast<size_t>(type_sz)
                                   : static_cast<size_t>(rcomps) * ((rbits + 7u) / 8u));
                if (ins.op == InstOp::Ret || ins.op == InstOp::Unreachable) {
                    if (ins.op == InstOp::Ret && !ins.operands.empty()) {
                        const AirValue *rv = get_value(mod, &cur_fn, ins.operands[0]);
                        const size_t rsz =
                            rv ? std::max<size_t>(1u, static_cast<size_t>(mod.type_size_bytes(rv->type_id))) : 8u;
                        ret_bytes = get_bytes(ins.operands[0], rsz);
                        ret_has_ptr = resolve_ptr(resolve_ptr, ins.operands[0], ret_ptr);
                    }
                    next_bb = kInvalidId;
                    break;
                } else if (ins.op == InstOp::Br) {
                    if (ins.false_bb == kInvalidId) {
                        next_bb = ins.true_bb;
                    } else {
                        const uint64_t c = read_u64(ins.operands[0], 1u, false);
                        next_bb = c ? ins.true_bb : ins.false_bb;
                    }
                    break;
                } else if (ins.op == InstOp::Switch) {
                    const uint64_t c = read_u64(ins.operands[0], 64u, false);
                    next_bb = ins.switch_default_bb;
                    for (size_t ci = 0; ci < ins.switch_vals.size() && ci < ins.switch_bbs.size(); ++ci) {
                        if (ins.switch_vals[ci] == c) {
                            next_bb = ins.switch_bbs[ci];
                            break;
                        }
                    }
                    break;
                } else if (ins.op == InstOp::Phi) {
                    for (size_t k = 0; k < ins.phi_bbs.size() && k < ins.operands.size(); ++k) {
                        if (ins.phi_bbs[k] == prev_bb) {
                            EvalPtr ep;
                            if (resolve_ptr(resolve_ptr, ins.operands[k], ep)) {
                                ptr_regs[ins.result_val] = ep;
                            }
                            regs[ins.result_val] = get_bytes(ins.operands[k], rbytes);
                            break;
                        }
                    }
                } else if (ins.op == InstOp::Alloca) {
                    uint64_t count = 1ULL;
                    if (!ins.operands.empty()) {
                        const uint64_t cnt = read_u64(ins.operands[0], 64u, false);
                        if (cnt > 0ULL && cnt < 4096ULL) {
                            count = cnt;
                        }
                    }
                    const size_t asz =
                        std::max<size_t>(1u, static_cast<size_t>(mod.type_size_bytes(ins.explicit_type_id) * count));
                    const uint32_t aid = next_alloca_id++;
                    alloca_mem[aid] = std::vector<uint8_t>(asz, 0u);
                    ptr_regs[ins.result_val] = EvalPtr {aid, 0ULL, true};
                } else if (ins.op == InstOp::Gep && !ins.operands.empty()) {
                    EvalPtr base;
                    if (resolve_ptr(resolve_ptr, ins.operands[0], base)) {
                        uint32_t cur_ty = ins.explicit_type_id;
                        if (cur_ty >= mod.types.size()) {
                            const AirValue *bv = get_value(mod, &cur_fn, ins.operands[0]);
                            if (bv && bv->type_id < mod.types.size() &&
                                mod.types[bv->type_id].kind == TypeKind::Pointer) {
                                cur_ty = mod.types[bv->type_id].elem_type;
                            }
                        }
                        uint64_t boff = 0ULL;
                        for (size_t oi = 1; oi < ins.operands.size(); ++oi) {
                            const AirValue *iv = get_value(mod, &cur_fn, ins.operands[oi]);
                            const unsigned ibits = iv ? scalar_bit_size(mod, iv->type_id) : 64u;
                            const int64_t idx = static_cast<int64_t>(read_u64(ins.operands[oi], ibits, true));
                            if (oi == 1) {
                                if (cur_ty < mod.types.size()) {
                                    boff += static_cast<uint64_t>(idx) * mod.type_size_bytes(cur_ty);
                                }
                            } else if (cur_ty < mod.types.size()) {
                                const AirType &t = mod.types[cur_ty];
                                if (t.kind == TypeKind::Struct) {
                                    const uint32_t f = static_cast<uint32_t>(idx);
                                    boff += mod.struct_field_offset(cur_ty, f);
                                    cur_ty = (f < t.fields.size()) ? t.fields[f] : kInvalidId;
                                } else if (t.kind == TypeKind::Array || t.kind == TypeKind::Vector) {
                                    boff += static_cast<uint64_t>(idx) * mod.type_size_bytes(t.elem_type);
                                    cur_ty = t.elem_type;
                                }
                            }
                        }
                        base.byte_off += boff;
                        ptr_regs[ins.result_val] = base;
                    }
                } else if (ins.op == InstOp::Load && !ins.operands.empty()) {
                    EvalPtr ep;
                    std::vector<uint8_t> out(rbytes, 0u);
                    if (resolve_ptr(resolve_ptr, ins.operands[0], ep)) {
                        const std::vector<uint8_t> *mem = get_mem_for_read(ep);
                        if (mem && ep.byte_off < mem->size()) {
                            const size_t avail = mem->size() - static_cast<size_t>(ep.byte_off);
                            const size_t n = std::min(rbytes, avail);
                            if (n > 0u) {
                                std::memcpy(out.data(), mem->data() + ep.byte_off, n);
                            }
                        }
                    }
                    regs[ins.result_val] = std::move(out);
                } else if (ins.op == InstOp::Store && ins.operands.size() >= 2) {
                    EvalPtr ep;
                    if (resolve_ptr(resolve_ptr, ins.operands[0], ep)) {
                        const AirValue *sv = get_value(mod, &cur_fn, ins.operands[1]);
                        const size_t ssz =
                            sv ? std::max<size_t>(1u, static_cast<size_t>(mod.type_size_bytes(sv->type_id))) : 4u;
                        auto val_bytes = get_bytes(ins.operands[1], ssz);
                        if (ep.byte_off <= 65536ULL) {
                            std::vector<uint8_t> *mem =
                                get_mem_for_write(ep, static_cast<size_t>(ep.byte_off) + val_bytes.size());
                            if (mem) {
                                std::memcpy(mem->data() + ep.byte_off, val_bytes.data(), val_bytes.size());
                            }
                        }
                    }
                } else if (ins.op == InstOp::BinOp && ins.operands.size() >= 2) {
                    const auto bop = static_cast<BinOpKind>(ins.subop);
                    const bool is_fp = (bop == BinOpKind::FAdd || bop == BinOpKind::FSub ||
                                        bop == BinOpKind::FMul || bop == BinOpKind::FDiv);
                    const size_t ebytes = std::max<size_t>(1u, (rbits + 7u) / 8u);
                    if (is_fp && (rbits == 32u || rbits == 64u)) {
                        auto ba = get_bytes(ins.operands[0], rbytes);
                        auto bb = get_bytes(ins.operands[1], rbytes);
                        std::vector<uint8_t> out(rbytes, 0u);
                        for (unsigned c = 0; c < rcomps; ++c) {
                            const size_t co = static_cast<size_t>(c) * ebytes;
                            if (rbits == 32u) {
                                float fa = 0.0f, fb = 0.0f, fr = 0.0f;
                                std::memcpy(&fa, ba.data() + co, 4u);
                                std::memcpy(&fb, bb.data() + co, 4u);
                                if (bop == BinOpKind::FAdd)
                                    fr = fa + fb;
                                else if (bop == BinOpKind::FSub)
                                    fr = fa - fb;
                                else if (bop == BinOpKind::FMul)
                                    fr = fa * fb;
                                else if (bop == BinOpKind::FDiv)
                                    fr = fa / fb;
                                std::memcpy(out.data() + co, &fr, 4u);
                            } else {
                                double da = 0.0, db = 0.0, dr = 0.0;
                                std::memcpy(&da, ba.data() + co, 8u);
                                std::memcpy(&db, bb.data() + co, 8u);
                                if (bop == BinOpKind::FAdd)
                                    dr = da + db;
                                else if (bop == BinOpKind::FSub)
                                    dr = da - db;
                                else if (bop == BinOpKind::FMul)
                                    dr = da * db;
                                else if (bop == BinOpKind::FDiv)
                                    dr = da / db;
                                std::memcpy(out.data() + co, &dr, 8u);
                            }
                        }
                        regs[ins.result_val] = std::move(out);
                    } else if (rcomps > 1u && ebytes <= 8u) {
                        auto ba = get_bytes(ins.operands[0], rbytes);
                        auto bb = get_bytes(ins.operands[1], rbytes);
                        std::vector<uint8_t> out(rbytes, 0u);
                        const uint64_t mask = (rbits < 64u) ? ((1ULL << rbits) - 1ULL) : ~0ULL;
                        for (unsigned c = 0; c < rcomps; ++c) {
                            const size_t co = static_cast<size_t>(c) * ebytes;
                            uint64_t a = 0, bv = 0;
                            std::memcpy(&a, ba.data() + co, ebytes);
                            std::memcpy(&bv, bb.data() + co, ebytes);
                            a &= mask;
                            bv &= mask;
                            int64_t sa = static_cast<int64_t>(a);
                            int64_t sb = static_cast<int64_t>(bv);
                            if (rbits < 64u && rbits > 0u) {
                                if (a & (1ULL << (rbits - 1u)))
                                    sa = static_cast<int64_t>(a | ~mask);
                                if (bv & (1ULL << (rbits - 1u)))
                                    sb = static_cast<int64_t>(bv | ~mask);
                            }
                            uint64_t res = 0;
                            switch (bop) {
                            case BinOpKind::Add: res = a + bv; break;
                            case BinOpKind::Sub: res = a - bv; break;
                            case BinOpKind::Mul: res = a * bv; break;
                            case BinOpKind::UDiv: res = bv ? (a / bv) : 0ULL; break;
                            case BinOpKind::SDiv: res = sb ? static_cast<uint64_t>(sa / sb) : 0ULL; break;
                            case BinOpKind::URem: res = bv ? (a % bv) : 0ULL; break;
                            case BinOpKind::SRem: res = sb ? static_cast<uint64_t>(sa % sb) : 0ULL; break;
                            case BinOpKind::Shl: res = (bv < 64u) ? (a << bv) : 0ULL; break;
                            case BinOpKind::LShr: res = (bv < 64u) ? (a >> bv) : 0ULL; break;
                            case BinOpKind::AShr: res = (bv < 64u) ? static_cast<uint64_t>(sa >> bv) : 0ULL; break;
                            case BinOpKind::And: res = a & bv; break;
                            case BinOpKind::Or: res = a | bv; break;
                            case BinOpKind::Xor: res = a ^ bv; break;
                            default: break;
                            }
                            std::memcpy(out.data() + co, &res, ebytes);
                        }
                        regs[ins.result_val] = std::move(out);
                    } else {
                        const uint64_t a = read_u64(ins.operands[0], rbits, false);
                        const uint64_t bv = read_u64(ins.operands[1], rbits, false);
                        const int64_t sa = static_cast<int64_t>(read_u64(ins.operands[0], rbits, true));
                        const int64_t sb = static_cast<int64_t>(read_u64(ins.operands[1], rbits, true));
                        uint64_t res = 0;
                        switch (bop) {
                        case BinOpKind::Add: res = a + bv; break;
                        case BinOpKind::Sub: res = a - bv; break;
                        case BinOpKind::Mul: res = a * bv; break;
                        case BinOpKind::UDiv: res = bv ? (a / bv) : 0ULL; break;
                        case BinOpKind::SDiv: res = sb ? static_cast<uint64_t>(sa / sb) : 0ULL; break;
                        case BinOpKind::URem: res = bv ? (a % bv) : 0ULL; break;
                        case BinOpKind::SRem: res = sb ? static_cast<uint64_t>(sa % sb) : 0ULL; break;
                        case BinOpKind::Shl: res = (bv < 64u) ? (a << bv) : 0ULL; break;
                        case BinOpKind::LShr: res = (bv < 64u) ? (a >> bv) : 0ULL; break;
                        case BinOpKind::AShr: res = (bv < 64u) ? static_cast<uint64_t>(sa >> bv) : 0ULL; break;
                        case BinOpKind::And: res = a & bv; break;
                        case BinOpKind::Or: res = a | bv; break;
                        case BinOpKind::Xor: res = a ^ bv; break;
                        default: break;
                        }
                        write_u64(ins.result_val, res, rbytes);
                    }
                } else if (ins.op == InstOp::Cast && !ins.operands.empty()) {
                    const auto ck = static_cast<CastKind>(ins.subop);
                    EvalPtr ep;
                    if ((ck == CastKind::BitCast || ck == CastKind::AddrSpaceCast) &&
                        resolve_ptr(resolve_ptr, ins.operands[0], ep)) {
                        ptr_regs[ins.result_val] = ep;
                    }
                    if (ck == CastKind::BitCast) {
                        regs[ins.result_val] = get_bytes(ins.operands[0], rbytes);
                    } else if (ck == CastKind::UIToFP || ck == CastKind::SIToFP) {
                        const AirValue *sv = get_value(mod, &cur_fn, ins.operands[0]);
                        const unsigned sbits = sv ? scalar_bit_size(mod, sv->type_id) : 32u;
                        const double dv = (ck == CastKind::SIToFP)
                                              ? static_cast<double>(static_cast<int64_t>(read_u64(ins.operands[0], sbits, true)))
                                              : static_cast<double>(read_u64(ins.operands[0], sbits, false));
                        if (rbits == 32u) {
                            const float fv = static_cast<float>(dv);
                            uint32_t raw = 0;
                            std::memcpy(&raw, &fv, 4u);
                            write_u64(ins.result_val, raw, 4u);
                        } else if (rbits == 64u) {
                            uint64_t raw = 0;
                            std::memcpy(&raw, &dv, 8u);
                            write_u64(ins.result_val, raw, 8u);
                        } else {
                            write_u64(ins.result_val, 0ULL, rbytes);
                        }
                    } else if (ck == CastKind::FPToUI || ck == CastKind::FPToSI) {
                        const AirValue *sv = get_value(mod, &cur_fn, ins.operands[0]);
                        const unsigned sbits = sv ? scalar_bit_size(mod, sv->type_id) : 32u;
                        double dv = 0.0;
                        if (sbits == 32u) {
                            uint32_t raw = static_cast<uint32_t>(read_u64(ins.operands[0], 32u, false));
                            float fv = 0.0f;
                            std::memcpy(&fv, &raw, 4u);
                            dv = static_cast<double>(fv);
                        } else if (sbits == 64u) {
                            uint64_t raw = read_u64(ins.operands[0], 64u, false);
                            std::memcpy(&dv, &raw, 8u);
                        }
                        const uint64_t iv = (ck == CastKind::FPToSI) ? static_cast<uint64_t>(static_cast<int64_t>(dv))
                                                                     : static_cast<uint64_t>(dv);
                        write_u64(ins.result_val, iv, rbytes);
                    } else if (ck == CastKind::FPTrunc || ck == CastKind::FPExt) {
                        const AirValue *sv = get_value(mod, &cur_fn, ins.operands[0]);
                        const unsigned sbits = sv ? scalar_bit_size(mod, sv->type_id) : 32u;
                        double dv = 0.0;
                        if (sbits == 32u) {
                            uint32_t raw = static_cast<uint32_t>(read_u64(ins.operands[0], 32u, false));
                            float fv = 0.0f;
                            std::memcpy(&fv, &raw, 4u);
                            dv = static_cast<double>(fv);
                        } else if (sbits == 64u) {
                            uint64_t raw = read_u64(ins.operands[0], 64u, false);
                            std::memcpy(&dv, &raw, 8u);
                        }
                        if (rbits == 32u) {
                            const float fv = static_cast<float>(dv);
                            uint32_t raw = 0;
                            std::memcpy(&raw, &fv, 4u);
                            write_u64(ins.result_val, raw, 4u);
                        } else if (rbits == 64u) {
                            uint64_t raw = 0;
                            std::memcpy(&raw, &dv, 8u);
                            write_u64(ins.result_val, raw, 8u);
                        } else {
                            write_u64(ins.result_val, 0ULL, rbytes);
                        }
                    } else {
                        const AirValue *sv = get_value(mod, &cur_fn, ins.operands[0]);
                        const unsigned sbits = sv ? scalar_bit_size(mod, sv->type_id) : 32u;
                        const bool sext = (ck == CastKind::SExt);
                        const uint64_t v = read_u64(ins.operands[0], sbits, sext);
                        write_u64(ins.result_val, v, rbytes);
                    }
                } else if (ins.op == InstOp::Cmp && ins.operands.size() >= 2) {
                    const AirValue *sv = get_value(mod, &cur_fn, ins.operands[0]);
                    const unsigned sbits = sv ? scalar_bit_size(mod, sv->type_id) : 32u;
                    bool c = false;
                    if (!ins.is_fcmp) {
                        const uint64_t ua = read_u64(ins.operands[0], sbits, false);
                        const uint64_t ub = read_u64(ins.operands[1], sbits, false);
                        const int64_t sa = static_cast<int64_t>(read_u64(ins.operands[0], sbits, true));
                        const int64_t sb = static_cast<int64_t>(read_u64(ins.operands[1], sbits, true));
                        switch (ins.subop) {
                        case 32: c = (ua == ub); break;
                        case 33: c = (ua != ub); break;
                        case 34: c = (ua > ub); break;
                        case 35: c = (ua >= ub); break;
                        case 36: c = (ua < ub); break;
                        case 37: c = (ua <= ub); break;
                        case 38: c = (sa > sb); break;
                        case 39: c = (sa >= sb); break;
                        case 40: c = (sa < sb); break;
                        case 41: c = (sa <= sb); break;
                        default: break;
                        }
                    } else if (sbits == 32u || sbits == 64u) {
                        double da = 0.0, db = 0.0;
                        if (sbits == 32u) {
                            uint32_t ra = static_cast<uint32_t>(read_u64(ins.operands[0], 32u, false));
                            uint32_t rb = static_cast<uint32_t>(read_u64(ins.operands[1], 32u, false));
                            float fa = 0.0f, fb = 0.0f;
                            std::memcpy(&fa, &ra, 4u);
                            std::memcpy(&fb, &rb, 4u);
                            da = fa;
                            db = fb;
                        } else {
                            uint64_t ra = read_u64(ins.operands[0], 64u, false);
                            uint64_t rb = read_u64(ins.operands[1], 64u, false);
                            std::memcpy(&da, &ra, 8u);
                            std::memcpy(&db, &rb, 8u);
                        }
                        const bool unord = (da != da) || (db != db);
                        switch (ins.subop) {
                        case 1: c = !unord && (da == db); break;
                        case 2: c = !unord && (da > db); break;
                        case 3: c = !unord && (da >= db); break;
                        case 4: c = !unord && (da < db); break;
                        case 5: c = !unord && (da <= db); break;
                        case 6: c = !unord && (da != db); break;
                        case 7: c = !unord; break;
                        case 8: c = unord; break;
                        case 9: c = unord || (da == db); break;
                        case 10: c = unord || (da > db); break;
                        case 11: c = unord || (da >= db); break;
                        case 12: c = unord || (da < db); break;
                        case 13: c = unord || (da <= db); break;
                        case 14: c = unord || (da != db); break;
                        case 15: c = true; break;
                        default: break;
                        }
                    }
                    write_u64(ins.result_val, c ? 1ULL : 0ULL, rbytes);
                } else if (ins.op == InstOp::Select && ins.operands.size() >= 3) {
                    const uint64_t c = read_u64(ins.operands[0], 1u, false);
                    const uint32_t chosen = c ? ins.operands[1] : ins.operands[2];
                    EvalPtr ep;
                    if (resolve_ptr(resolve_ptr, chosen, ep)) {
                        ptr_regs[ins.result_val] = ep;
                    }
                    regs[ins.result_val] = get_bytes(chosen, rbytes);
                } else if (ins.op == InstOp::ExtractElt && ins.operands.size() >= 2) {
                    const AirValue *vv = get_value(mod, &cur_fn, ins.operands[0]);
                    const size_t vsz =
                        vv ? std::max<size_t>(1u, static_cast<size_t>(mod.type_size_bytes(vv->type_id))) : 16u;
                    auto vb = get_bytes(ins.operands[0], vsz);
                    const uint64_t idx = read_u64(ins.operands[1], 32u, false);
                    const size_t off = static_cast<size_t>(idx) * rbytes;
                    std::vector<uint8_t> out(rbytes, 0u);
                    if (off + rbytes <= vb.size()) {
                        std::memcpy(out.data(), vb.data() + off, rbytes);
                    }
                    regs[ins.result_val] = std::move(out);
                } else if (ins.op == InstOp::InsertElt && ins.operands.size() >= 3) {
                    const size_t ebytes = std::max<size_t>(1u, (rbits + 7u) / 8u);
                    auto vb = get_bytes(ins.operands[0], rbytes);
                    auto eb = get_bytes(ins.operands[1], ebytes);
                    const uint64_t idx = read_u64(ins.operands[2], 32u, false);
                    const size_t off = static_cast<size_t>(idx) * ebytes;
                    if (off + ebytes <= vb.size()) {
                        std::memcpy(vb.data() + off, eb.data(), ebytes);
                    }
                    regs[ins.result_val] = std::move(vb);
                } else if (ins.op == InstOp::ShuffleVec && ins.operands.size() >= 3) {
                    const size_t ebytes = std::max<size_t>(1u, (rbits + 7u) / 8u);
                    const AirValue *v0 = get_value(mod, &cur_fn, ins.operands[0]);
                    const AirValue *v1 = get_value(mod, &cur_fn, ins.operands[1]);
                    const unsigned n0 = v0 ? value_num_components(mod, v0->type_id) : rcomps;
                    const unsigned n1 = v1 ? value_num_components(mod, v1->type_id) : rcomps;
                    auto b0 = get_bytes(ins.operands[0], static_cast<size_t>(n0) * ebytes);
                    auto b1 = get_bytes(ins.operands[1], static_cast<size_t>(n1) * ebytes);
                    const AirValue *mv = get_value(mod, &cur_fn, ins.operands[2]);
                    std::vector<uint8_t> out(static_cast<size_t>(rcomps) * ebytes, 0u);
                    for (unsigned i = 0; i < rcomps; ++i) {
                        uint64_t lane = 0;
                        if (mv) {
                            if (mv->kind == ValueKind::ConstData && i < mv->data_elems.size()) {
                                lane = mv->data_elems[i];
                            } else if (mv->kind == ValueKind::ConstAggregate && i < mv->elements.size()) {
                                const AirValue *ev = get_value(mod, &cur_fn, mv->elements[i]);
                                if (ev && ev->kind == ValueKind::ConstInt) {
                                    lane = ev->int_val;
                                }
                            }
                        }
                        if (lane < n0 && (lane + 1u) * ebytes <= b0.size()) {
                            std::memcpy(out.data() + i * ebytes, b0.data() + lane * ebytes, ebytes);
                        } else if (lane >= n0 && lane < static_cast<uint64_t>(n0) + n1 &&
                                   (lane - n0 + 1u) * ebytes <= b1.size()) {
                            std::memcpy(out.data() + i * ebytes, b1.data() + (lane - n0) * ebytes, ebytes);
                        }
                    }
                    regs[ins.result_val] = std::move(out);
                } else if (ins.op == InstOp::ExtractVal && !ins.operands.empty()) {
                    const AirValue *av = get_value(mod, &cur_fn, ins.operands[0]);
                    uint32_t cur_ty = av ? av->type_id : kInvalidId;
                    const size_t asz =
                        cur_ty < mod.types.size() ? std::max<size_t>(1u, static_cast<size_t>(mod.type_size_bytes(cur_ty))) : rbytes;
                    auto ab = get_bytes(ins.operands[0], asz);
                    uint64_t boff = 0ULL;
                    for (uint32_t idx : ins.indices) {
                        if (cur_ty >= mod.types.size())
                            break;
                        const AirType &t = mod.types[cur_ty];
                        if (t.kind == TypeKind::Struct && idx < t.fields.size()) {
                            boff += mod.struct_field_offset(cur_ty, idx);
                            cur_ty = t.fields[idx];
                        } else if (t.kind == TypeKind::Array || t.kind == TypeKind::Vector) {
                            boff += static_cast<uint64_t>(idx) * mod.type_size_bytes(t.elem_type);
                            cur_ty = t.elem_type;
                        }
                    }
                    std::vector<uint8_t> out(rbytes, 0u);
                    if (boff < ab.size()) {
                        std::memcpy(out.data(), ab.data() + boff, std::min(rbytes, ab.size() - static_cast<size_t>(boff)));
                    }
                    regs[ins.result_val] = std::move(out);
                } else if (ins.op == InstOp::InsertVal && ins.operands.size() >= 2) {
                    auto ab = get_bytes(ins.operands[0], rbytes);
                    uint32_t cur_ty = ins.type_id;
                    uint64_t boff = 0ULL;
                    for (uint32_t idx : ins.indices) {
                        if (cur_ty >= mod.types.size())
                            break;
                        const AirType &t = mod.types[cur_ty];
                        if (t.kind == TypeKind::Struct && idx < t.fields.size()) {
                            boff += mod.struct_field_offset(cur_ty, idx);
                            cur_ty = t.fields[idx];
                        } else if (t.kind == TypeKind::Array || t.kind == TypeKind::Vector) {
                            boff += static_cast<uint64_t>(idx) * mod.type_size_bytes(t.elem_type);
                            cur_ty = t.elem_type;
                        }
                    }
                    const AirValue *ev = get_value(mod, &cur_fn, ins.operands[1]);
                    const size_t esz =
                        ev ? std::max<size_t>(1u, static_cast<size_t>(mod.type_size_bytes(ev->type_id))) : 4u;
                    auto eb = get_bytes(ins.operands[1], esz);
                    if (boff + esz <= ab.size()) {
                        std::memcpy(ab.data() + boff, eb.data(), esz);
                    }
                    regs[ins.result_val] = std::move(ab);
                } else if (ins.op == InstOp::Call && !ins.operands.empty()) {
                    const AirValue *cv = get_value(mod, &cur_fn, ins.operands[0]);
                    const std::string cname = cv ? cv->name : "";
                    if (cname.find("air.is_function_constant_defined") == 0 && ins.operands.size() >= 2) {
                        bool def = defined_func_const_globals.count(ins.operands[1]) > 0;
                        if (!def) {
                            EvalPtr ep;
                            if (resolve_ptr(resolve_ptr, ins.operands[1], ep) && !ep.is_alloca) {
                                def = defined_func_const_globals.count(ep.root_id) > 0;
                            }
                        }
                        write_u64(ins.result_val, def ? 1ULL : 0ULL, rbytes);
                    } else if (cname.find("air.normalize_function_constant_predicate") == 0 &&
                               ins.operands.size() >= 2) {
                        const uint64_t v = read_u64(ins.operands[1], 8u, false);
                        write_u64(ins.result_val, v != 0 ? 1ULL : 0ULL, rbytes);
                    } else if ((cname.find("air.is_uniform") == 0 || cname.find("llvm.expect.") == 0) &&
                               ins.operands.size() >= 2) {
                        EvalPtr ep;
                        if (resolve_ptr(resolve_ptr, ins.operands[1], ep)) {
                            ptr_regs[ins.result_val] = ep;
                        }
                        regs[ins.result_val] = get_bytes(ins.operands[1], rbytes);
                    } else if ((cname.find("llvm.memcpy.") == 0 || cname.find("llvm.memmove.") == 0) &&
                               ins.operands.size() >= 4) {
                        EvalPtr dst_p, src_p;
                        const uint64_t len = read_u64(ins.operands[3], 64u, false);
                        if (len > 0ULL && len <= 65536ULL &&
                            resolve_ptr(resolve_ptr, ins.operands[1], dst_p) &&
                            resolve_ptr(resolve_ptr, ins.operands[2], src_p) &&
                            dst_p.byte_off <= 65536ULL) {
                            std::vector<uint8_t> tmp(static_cast<size_t>(len), 0u);
                            const std::vector<uint8_t> *smem = get_mem_for_read(src_p);
                            if (smem && src_p.byte_off < smem->size()) {
                                const size_t avail = smem->size() - static_cast<size_t>(src_p.byte_off);
                                std::memcpy(tmp.data(), smem->data() + src_p.byte_off, std::min<size_t>(tmp.size(), avail));
                            }
                            std::vector<uint8_t> *dmem =
                                get_mem_for_write(dst_p, static_cast<size_t>(dst_p.byte_off) + tmp.size());
                            if (dmem) {
                                std::memcpy(dmem->data() + dst_p.byte_off, tmp.data(), tmp.size());
                            }
                        }
                    } else if (cname.find("llvm.memset.") == 0 && ins.operands.size() >= 4) {
                        EvalPtr dst_p;
                        const uint8_t fill = static_cast<uint8_t>(read_u64(ins.operands[2], 8u, false));
                        const uint64_t len = read_u64(ins.operands[3], 64u, false);
                        if (len > 0ULL && len <= 65536ULL &&
                            resolve_ptr(resolve_ptr, ins.operands[1], dst_p) &&
                            dst_p.byte_off <= 65536ULL) {
                            std::vector<uint8_t> *dmem =
                                get_mem_for_write(dst_p, static_cast<size_t>(dst_p.byte_off + len));
                            if (dmem) {
                                std::memset(dmem->data() + dst_p.byte_off, fill, static_cast<size_t>(len));
                            }
                        }
                    } else if (cv && cv->kind == ValueKind::Function && cv->func_index < mod.functions.size() &&
                               !mod.functions[cv->func_index].is_declaration) {
                        const AirFunction &callee = mod.functions[cv->func_index];
                        std::vector<std::vector<uint8_t>> cargs;
                        std::vector<std::pair<bool, EvalPtr>> cptrs;
                        for (size_t oi = 1; oi < ins.operands.size(); ++oi) {
                            const AirValue *av = get_value(mod, &cur_fn, ins.operands[oi]);
                            const size_t asz =
                                av ? std::max<size_t>(1u, static_cast<size_t>(mod.type_size_bytes(av->type_id))) : 8u;
                            cargs.push_back(get_bytes(ins.operands[oi], asz));
                            EvalPtr ap;
                            const bool has_p = resolve_ptr(resolve_ptr, ins.operands[oi], ap);
                            cptrs.push_back({has_p, ap});
                        }
                        std::vector<uint8_t> sub_ret;
                        bool sub_ret_has_ptr = false;
                        EvalPtr sub_ret_ptr;
                        self(self,
                             callee,
                             cargs,
                             cptrs,
                             alloca_mem,
                             next_alloca_id,
                             depth + 1u,
                             sub_ret,
                             sub_ret_has_ptr,
                             sub_ret_ptr);
                        if (ins.result_val != kInvalidId) {
                            if (!sub_ret.empty()) {
                                regs[ins.result_val] = std::move(sub_ret);
                            }
                            if (sub_ret_has_ptr) {
                                ptr_regs[ins.result_val] = sub_ret_ptr;
                            }
                        }
                    }
                }
            }
            if (next_bb == kInvalidId) {
                break;
            }
            prev_bb = cur_bb;
            cur_bb = next_bb;
        }
    };
    for (const AirFunction &ctor : mod.functions) {
        if (ctor.is_declaration || ctor.blocks.empty() || ctor.name.find("_GLOBAL__sub_I_") != 0) {
            continue;
        }
        std::unordered_map<uint32_t, std::vector<uint8_t>> alloca_mem;
        uint32_t next_alloca_id = 1u;
        std::vector<uint8_t> ret_bytes;
        bool ret_has_ptr = false;
        EvalPtr ret_ptr;
        eval_ctor_fn(eval_ctor_fn, ctor, {}, {}, alloca_mem, next_alloca_id, 0u, ret_bytes, ret_has_ptr, ret_ptr);
    }
}

nir_def *AirToNirConverter::ensure_const_global_backing(uint32_t gid, bool &out_is_temp_var) {
    out_is_temp_var = false;
    auto git = const_global_bytes.find(gid);
    if (git == const_global_bytes.end()) {
        return nir_imm_int(&b, 0);
    }
    const auto &bytes = git->second;
    // Keep temp-var LUTs within the 8-word if-else-tree limit (32 B) so larger dynamically-indexed
    // constant arrays (e.g. 48-64 B) go to shared rodata instead of spilling to per-thread SLM.
    if (!const_global_force_rodata.count(gid) && bytes.size() <= 32u) {
        out_is_temp_var = true;
        if (!const_global_temp_vars.count(gid)) {
            const unsigned nwords = static_cast<unsigned>((bytes.size() + 3u) / 4u);
            const glsl_type *arr_ty = glsl_array_type(glsl_uint_type(), std::max<unsigned>(1u, nwords), 4);
            nir_variable *var = nir_local_variable_create(b.impl, arr_ty, "const_lut");
            nir_cursor saved = b.cursor;
            b.cursor = nir_before_block(nir_start_block(b.impl));
            nir_deref_instr *base_deref = nir_build_deref_var(&b, var);
            for (unsigned w = 0; w < nwords; ++w) {
                uint32_t word = 0;
                const size_t off = static_cast<size_t>(w) * 4u;
                const size_t n = std::min<size_t>(4u, bytes.size() - off);
                std::memcpy(&word, bytes.data() + off, n);
                nir_deref_instr *elem = nir_build_deref_array_imm(&b, base_deref, w);
                nir_store_deref(&b, elem, nir_imm_int(&b, static_cast<int>(word)), 1u);
            }
            b.cursor = saved;
            const_global_temp_vars[gid] = var;
        }
        return nir_imm_int(&b, 0);
    }

    // Back larger constant globals in shared read-only GPU rodata instead of per-thread SLM.
    uint32_t off = 0u;
    auto rit = const_global_rodata_offsets.find(gid);
    if (rit == const_global_rodata_offsets.end()) {
        if (rodata_pool) {
            const size_t aligned = (rodata_pool->size() + 15u) & ~size_t(15u);
            off = static_cast<uint32_t>(aligned);
            const size_t sz = (bytes.size() + 3u) & ~size_t(3u);
            rodata_pool->resize(aligned + sz, 0u);
            if (!bytes.empty()) {
                std::memcpy(rodata_pool->data() + aligned, bytes.data(), bytes.size());
            }
        }
        const_global_rodata_offsets[gid] = off;
    } else {
        off = rit->second;
    }
    nir_def *rodata_base =
        emit_ldc(&b, 1, 64, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, static_cast<int>(NV_ROOT_CBUF_RODATA_VA_OFFSET)), 8);
    return (off > 0u) ? nir_iadd_imm(&b, rodata_base, static_cast<int64_t>(off)) : rodata_base;
}

nir_def *AirToNirConverter::const_global_address(uint32_t vid, const ConstGlobalPtr &ptr, nir_variable *&lut) {
    bool temp = false;
    nir_def *base = ensure_const_global_backing(ptr.root_gid, temp);
    lut = temp ? const_global_temp_vars[ptr.root_gid] : nullptr;
    if (ptr.is_static)
        return nir_iadd_imm(&b, base, ptr.static_byte_off);

    nir_def *addr = get_val(vid);
    if (temp || addr->bit_size == 64u)
        return addr;
    // Private AIR pointers carry only 32 bits. Recover the in-object displacement before adding it to the full VA.
    nir_def *offset = nir_isub(&b, addr, nir_u2u32(&b, base));
    return nir_iadd(&b, base, nir_u2u64(&b, offset));
}

nir_def *AirToNirConverter::load_from_const_temp_var(
    nir_variable *var, nir_def *byte_off, unsigned comps, unsigned bits, uint32_t align) {
    nir_deref_instr *base_deref = nir_build_deref_var(&b, var);
    nir_def *off32 = coerce_bits(&b, byte_off, 32u, false);
    const unsigned nwords = std::max<unsigned>(1u, glsl_get_length(var->type));
    auto read_u32 = [&](nir_def *boff) -> nir_def * {
        // Clamp word index so speculative or unaligned tail reads cannot fault past the LUT bounds.
        nir_def *widx = nir_umin(&b, nir_ushr_imm(&b, boff, 2), nir_imm_int(&b, static_cast<int>(nwords - 1u)));
        return nir_load_deref(&b, nir_build_deref_array(&b, base_deref, widx));
    };
    auto read_unaligned_u32 = [&](nir_def *boff) -> nir_def * {
        nir_def *sub = nir_iand_imm(&b, boff, 3);
        nir_def *w0 = read_u32(boff);
        nir_def *w1 = read_u32(nir_iadd_imm(&b, boff, 4));
        nir_def *sh_lo = nir_ishl_imm(&b, sub, 3);
        nir_def *sh_hi = nir_isub_imm(&b, 32, sh_lo);
        nir_def *comb = nir_ior(&b, nir_ushr(&b, w0, sh_lo), nir_ishl(&b, w1, sh_hi));
        return nir_bcsel(&b, nir_ieq_imm(&b, sub, 0), w0, comb);
    };
    nir_def *ch[16] {};
    const unsigned n = std::min<unsigned>(comps, 16u);
    const uint32_t stride = (bits == 1) ? 1u : (bits / 8u);
    for (unsigned c = 0; c < n; ++c) {
        nir_def *co = (c == 0) ? off32 : nir_iadd_imm(&b, off32, static_cast<int64_t>(c * stride));
        if (bits == 64u) {
            nir_def *lo = (align >= 4u) ? read_u32(co) : read_unaligned_u32(co);
            nir_def *co_hi = nir_iadd_imm(&b, co, 4);
            nir_def *hi = (align >= 4u) ? read_u32(co_hi) : read_unaligned_u32(co_hi);
            ch[c] = nir_pack_64_2x32_split(&b, lo, hi);
        } else if (bits == 32u) {
            ch[c] = (align >= 4u) ? read_u32(co) : read_unaligned_u32(co);
        } else if (bits == 16u) {
            if (align >= 2u) {
                nir_def *w = read_u32(co);
                nir_def *shift = nir_ishl_imm(&b, nir_iand_imm(&b, co, 2), 3);
                ch[c] = coerce_bits(&b, nir_ushr(&b, w, shift), 16, false);
            } else {
                ch[c] = coerce_bits(&b, read_unaligned_u32(co), 16, false);
            }
        } else {
            nir_def *w = read_u32(co);
            nir_def *shift = nir_ishl_imm(&b, nir_iand_imm(&b, co, 3), 3);
            nir_def *shifted = nir_ushr(&b, w, shift);
            ch[c] = coerce_bits(&b, shifted, bits, false);
        }
    }
    return (n == 1) ? ch[0] : nir_vec(&b, ch, n);
}

bool AirToNirConverter::decode_const_gep(const AirValue &v, uint32_t &out_base_vid, uint64_t &out_byte_off) const {
    out_base_vid = kInvalidId;
    out_byte_off = 0;
    uint32_t cur_ty = kInvalidId;
    size_t pos = 0;
    if (v.expr_op == 12 || v.expr_op == 20) { // CE_GEP / CE_INBOUNDS_GEP
        if (v.expr_operands.size() < 3)
            return false;
        cur_ty = v.expr_operands[0];
        out_base_vid = v.expr_operands[2];
        pos = 3;
    } else if (v.expr_op == 24) { // CE_GEP_WITH_INRANGE_INDEX
        if (v.expr_operands.size() < 4)
            return false;
        cur_ty = v.expr_operands[1];
        out_base_vid = v.expr_operands[3];
        pos = 4;
    } else if (v.expr_op == 26) { // CE_GEP_OLD
        if (v.expr_operands.size() < 2)
            return false;
        out_base_vid = v.expr_operands[1];
        const AirValue *bv = get_value(mod, nullptr, out_base_vid);
        if (bv && bv->type_id < mod.types.size() && mod.types[bv->type_id].kind == TypeKind::Pointer) {
            cur_ty = mod.types[bv->type_id].elem_type;
        }
        pos = 2;
    } else {
        return false;
    }

    size_t step = 0;
    while (pos + 1 < v.expr_operands.size()) {
        const uint32_t idx_vid = v.expr_operands[pos + 1];
        pos += 2;
        const AirValue *iv = get_value(mod, nullptr, idx_vid);
        int64_t idx = (iv && iv->kind == ValueKind::ConstInt) ? static_cast<int64_t>(iv->int_val) : 0;
        if (step == 0) {
            if (cur_ty < mod.types.size()) {
                out_byte_off += static_cast<uint64_t>(idx) * mod.type_size_bytes(cur_ty);
            }
        } else if (cur_ty < mod.types.size()) {
            const AirType &t = mod.types[cur_ty];
            if (t.kind == TypeKind::Struct) {
                const uint32_t f = static_cast<uint32_t>(idx);
                out_byte_off += mod.struct_field_offset(cur_ty, f);
                cur_ty = (f < t.fields.size()) ? t.fields[f] : kInvalidId;
            } else if (t.kind == TypeKind::Array || t.kind == TypeKind::Vector) {
                out_byte_off += static_cast<uint64_t>(idx) * mod.type_size_bytes(t.elem_type);
                cur_ty = t.elem_type;
            }
        }
        ++step;
    }
    return out_base_vid != kInvalidId;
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
    if (v->kind == ValueKind::ConstExpr) {
        uint32_t base_vid = kInvalidId;
        uint64_t boff = 0;
        if (v->expr_op == 11 && v->expr_operands.size() >= 3) {
            return get_ptr_space(v->expr_operands[2]);
        }
        if (decode_const_gep(*v, base_vid, boff)) {
            return get_ptr_space(base_vid);
        }
    }
    if (v->type_id < mod.types.size()) {
        const AirType &t = mod.types[v->type_id];
        if (t.kind == TypeKind::Pointer || t.kind == TypeKind::OpaquePointer) {
            return t.addrspace;
        }
    }
    return v->addrspace;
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
            cv.u16 = static_cast<uint16_t>(v.float_bits & 0xFFFFu);
        } else if (bits == 32) {
            cv.u32 = static_cast<uint32_t>(v.float_bits & 0xFFFFFFFFu);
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
            const AirValue *iv = get_value(mod, nullptr, v.global_init_val);
            if (iv && iv->kind == ValueKind::ConstData && !iv->data_elems.empty()) {
                const uint64_t raw_bits = iv->data_elems[0];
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
            auto sit = shared_global_offsets.find(gid);
            if (sit == shared_global_offsets.end()) {
                const uint64_t sz = std::max<uint64_t>(4, mod.type_size_bytes(v.global_elem_type));
                // Align >= 16 B threadgroup allocations to 16 B for LDSM and 128-bit shared ops.
                const uint64_t raw_align = std::max<uint64_t>({sz >= 16ULL ? 16ULL : 4ULL,
                                                               mod.type_align_bytes(v.global_elem_type),
                                                               static_cast<uint64_t>(v.align)});
                uint64_t align = 4ULL;
                while (align < raw_align && align < 64ULL) {
                    align <<= 1;
                }
                const uint32_t off = static_cast<uint32_t>((nir->info.shared_size + align - 1) & ~(align - 1));
                nir->info.shared_size = off + static_cast<uint32_t>(sz);
                shared_global_offsets[gid] = off;
                const uint32_t clamped_align = static_cast<uint32_t>(align > 16ULL ? 16ULL : align);
                ptr_known_align[gid] = clamped_align;
                ptr_max_align[gid] = clamped_align;
                return nir_imm_int(&b, static_cast<int>(off));
            }
            return nir_imm_int(&b, static_cast<int>(sit->second));
        }
        if (const_global_bytes.count(gid)) {
            bool is_temp = false;
            nir_def *base = ensure_const_global_backing(gid, is_temp);
            return coerce_bits(&b, base, bits, false);
        }
        return nir_imm_int64(&b, 0);
    }
    if (v.kind == ValueKind::ConstExpr) {
        if (v.expr_op == 11 && v.expr_operands.size() >= 3) { // CE_CAST
            nir_def *src = get_val(v.expr_operands[2]);
            return lower_cast(static_cast<CastKind>(v.expr_operands[0]), src, v.type_id);
        }
        uint32_t base_vid = kInvalidId;
        uint64_t byte_off = 0;
        if (decode_const_gep(v, base_vid, byte_off)) {
            const uint32_t aspace = get_ptr_space(base_vid);
            const unsigned ptr_bits = is_32bit_addrspace(aspace) ? 32u : 64u;
            nir_def *base = coerce_bits(&b, get_val(base_vid), ptr_bits, false);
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
        std::string idx_name;
        for (const auto &kv : mod.func_const_globals) {
            if (kv.second == fc_index) {
                auto nit = mod.func_const_names.find(kv.first);
                if (nit != mod.func_const_names.end()) {
                    idx_name = nit->second;
                    break;
                }
            }
        }
        for (uint32_t i = 0; i < opts->num_function_constants; ++i) {
            const NVAirFunctionConstant &fc = opts->function_constants[i];
            const bool matched = fc.is_named
                                     ? (!idx_name.empty() &&
                                        idx_name.size() == strnlen(fc.name, sizeof(fc.name)) &&
                                        std::memcmp(idx_name.data(), fc.name, idx_name.size()) == 0)
                                     : (fc.index == fc_index);
            if (matched) {
                const uint8_t *p = fc.data;
                const uint32_t sz = fc.byte_size;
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

AggLeafMeta AirToNirConverter::capture_leaf_meta(uint32_t vid) const {
    AggLeafMeta m;
    auto asit = ptr_addrspace.find(vid);
    if (asit != ptr_addrspace.end()) {
        m.addrspace = asit->second;
        m.has_addrspace = true;
    }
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
    auto rhait = root_handle_array_ptrs.find(vid);
    if (rhait != root_handle_array_ptrs.end()) {
        m.is_root_handle_array = true;
        m.root_handle_array_is_sampler = rhait->second.is_sampler;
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
    if (depth > 16 || ty_id >= mod.types.size()) {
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
        const uint64_t n = std::min<uint64_t>(t.num_elems, 64ULL);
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

AggValue AirToNirConverter::get_agg_val(uint32_t vid) {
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
    const AirValue *v = get_value(mod, &fn, vid);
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
        // Promote f16 FDiv through f32: NIR's lower_fdiv=true otherwise lowers 16-bit fdiv back
        // to 16-bit fmul(a, frcp(b)), where |rhs| < 1.53e-5 overflows half frcp to +INF (0 * +INF = NaN).
        if (lhs->bit_size == 16u) {
            nir_def *l32 = nir_f2f32(&b, lhs);
            nir_def *r32 = nir_f2f32(&b, rhs);
            nir_def *q32 = ((flags & (0x01u | 0x10u)) != 0u) ? nir_fmul(&b, l32, nir_frcp(&b, r32))
                                                             : nir_fdiv(&b, l32, r32);
            res = nir_f2f16(&b, q32);
        } else if (((flags & (0x01u | 0x10u)) != 0u) && lhs->bit_size == 32u) {
            res = nir_fmul(&b, lhs, nir_frcp(&b, rhs));
        } else {
            res = nir_fdiv(&b, lhs, rhs);
        }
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
        if (fsrc->bit_size == dst_bits) {
            return fsrc;
        }
        // Preserve explicit narrowing+widening quantization (e.g. float(half(x))) against
        // nir_opt_algebraic's (~f2f32 (f2f a)) -> a fold.
        const uint32_t saved_fp = b.fp_math_ctrl;
        if (fsrc->bit_size < dst_bits) {
            b.fp_math_ctrl |= nir_fp_exact;
        }
        nir_def *conv = nir_f2fN(&b, fsrc, dst_bits);
        b.fp_math_ctrl = saved_fp;
        return conv;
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
        case 32:
            return nir_ieq(&b, lhs, rhs);
        case 33:
            return nir_ine(&b, lhs, rhs);
        case 34:
            return nir_ult(&b, rhs, lhs);
        case 35:
            return nir_uge(&b, lhs, rhs);
        case 36:
            return nir_ult(&b, lhs, rhs);
        case 37:
            return nir_uge(&b, rhs, lhs);
        case 38:
            return nir_ilt(&b, rhs, lhs);
        case 39:
            return nir_ige(&b, lhs, rhs);
        case 40:
            return nir_ilt(&b, lhs, rhs);
        case 41:
            return nir_ige(&b, rhs, lhs);
        default:
            return nir_ieq(&b, lhs, rhs);
        }
    }
    switch (pred) {
    case 0:
        return nir_imm_bool(&b, false);
    case 1:
        return nir_feq(&b, lhs, rhs);
    case 2:
        return nir_flt(&b, rhs, lhs);
    case 3:
        return nir_fge(&b, lhs, rhs);
    case 4:
        return nir_flt(&b, lhs, rhs);
    case 5:
        return nir_fge(&b, rhs, lhs);
    case 6:
        return nir_iand(&b, nir_iand(&b, nir_feq(&b, lhs, lhs), nir_feq(&b, rhs, rhs)), nir_fneu(&b, lhs, rhs));
    case 7:
        return nir_iand(&b, nir_feq(&b, lhs, lhs), nir_feq(&b, rhs, rhs));
    case 8:
        return nir_ior(&b, nir_fneu(&b, lhs, lhs), nir_fneu(&b, rhs, rhs));
    case 9:
        return nir_fequ(&b, lhs, rhs);
    case 10:
        return nir_fltu(&b, rhs, lhs);
    case 11:
        return nir_fgeu(&b, lhs, rhs);
    case 12:
        return nir_fltu(&b, lhs, rhs);
    case 13:
        return nir_fgeu(&b, rhs, lhs);
    case 14:
        return nir_fneu(&b, lhs, rhs);
    case 15:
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
        if (v->expr_op == 11 && v->expr_operands.size() >= 3) {
            return resolve_const_global_ptr(v->expr_operands[2], out);
        }
        uint32_t base_vid = kInvalidId;
        uint64_t boff = 0;
        if (decode_const_gep(*v, base_vid, boff)) {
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

nir_def *AirToNirConverter::emit_load_root_handle_array(const RootHandleArrayPtr &ha,
                                                        nir_def *llvm_off,
                                                        unsigned comps,
                                                        unsigned bits,
                                                        uint32_t result_val,
                                                        uint32_t *out_const_slot) {
    const uint32_t max_slot = ha.is_sampler ? (NV_ROOT_CBUF_MAX_SAMPLERS - 1u) : (NV_ROOT_CBUF_MAX_TEXTURES - 1u);
    const uint32_t cbuf_base = ha.is_sampler ? NV_ROOT_CBUF_SAMPLERS_OFFSET : NV_ROOT_CBUF_TEXTURES_OFFSET;
    nir_def *off32 = coerce_bits(&b, llvm_off, 32u, false);
    nir_def *cbuf_off = nullptr;
    nir_instr *oi = nir_def_instr(off32);
    if (oi && oi->type == nir_instr_type_load_const) {
        const uint32_t cslot =
            std::min<uint32_t>(static_cast<uint32_t>(nir_instr_as_load_const(oi)->value[0].u32 >> 3u), max_slot);
        cbuf_off = nir_imm_int(&b, static_cast<int>(cbuf_base + cslot * 4u));
        if (out_const_slot) {
            *out_const_slot = cslot;
        }
        if (result_val != kInvalidId) {
            if (ha.is_sampler) {
                handle_samp_slot[result_val] = cslot;
            } else {
                handle_tex_slot[result_val] = cslot;
            }
        }
    } else {
        nir_def *slot = nir_umin(&b, nir_ushr_imm(&b, off32, 3), nir_imm_int(&b, static_cast<int>(max_slot)));
        cbuf_off = nir_iadd_imm(&b, nir_ishl_imm(&b, slot, 2), static_cast<int>(cbuf_base));
    }
    nir_def *h32 = emit_ldc(&b, 1u, 32u, NV_ROOT_CBUF_INDEX, cbuf_off, 4u);
    nir_def *res = (bits == 32u) ? h32 : coerce_bits(&b, h32, bits, false);
    return (comps == 1u) ? res : resize_vec(&b, res, comps);
}

nir_def *AirToNirConverter::lower_gep(const AirInst &inst) {
    const uint32_t base_vid = inst.operands[0];
    const uint32_t aspace = get_ptr_space(base_vid);
    ptr_addrspace[inst.result_val] = aspace;
    auto smit = scratch_ptr_mask.find(base_vid);
    const ScratchRegionMask smask = (smit != scratch_ptr_mask.end()) ? smit->second : ScratchRegionMask {};
    bool gep_has_dynamic_idx = false;
    ConstGlobalPtr cg_info;
    const bool is_const_global = resolve_const_global_ptr(base_vid, cg_info);
    const bool is_const_temp = is_const_global && is_const_global_temp(cg_info.root_gid);
    auto hcit = hw_cbuf_ptrs.find(base_vid);
    const bool is_hw_cbuf = (hcit != hw_cbuf_ptrs.end());
    auto rhait = root_handle_array_ptrs.find(base_vid);
    const bool is_root_ha = (rhait != root_handle_array_ptrs.end());
    const unsigned ptr_bits = (is_32bit_addrspace(aspace) || is_const_temp || is_hw_cbuf || is_root_ha) ? 32u : 64u;

    nir_def *addr = coerce_bits(&b, get_val(base_vid), ptr_bits, false);
    uint32_t cur_ty = inst.explicit_type_id;
    uint64_t total_const_off = 0;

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
        if (cval == 0 || (cval & 0x80000000ULL) != 0ULL) {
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
                } else if (is_zext && stride <= 0xFFFFFFFFULL) {
                    byte_off = nir_umul_2x32_64(&b, src32, nir_imm_int(&b, static_cast<int>(stride)));
                } else if (!is_zext && stride <= 0x7FFFFFFFULL) {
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
                if (idx_is_const) {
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
                    if (idx_is_const) {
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
    const uint32_t known_al = compute_gep_known_align(inst);
    if (known_al > 0u) {
        auto kait = ptr_known_align.find(inst.result_val);
        if (kait == ptr_known_align.end() || known_al < kait->second) {
            ptr_known_align[inst.result_val] = known_al;
        }
    }
    const uint32_t max_al = compute_gep_max_align(inst);
    if (max_al < 16u) {
        auto mait = ptr_max_align.find(inst.result_val);
        if (mait == ptr_max_align.end() || max_al < mait->second) {
            ptr_max_align[inst.result_val] = max_al;
        }
    }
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
    if (is_root_ha) {
        root_handle_array_ptrs[inst.result_val] = rhait->second;
        if (multi_block) {
            auto vit = cross_vars.find(inst.result_val);
            if (vit != cross_vars.end()) {
                addr = coerce_bits(&b, addr, glsl_get_bit_size(vit->second->type), false);
            }
        }
    }
    if (!smask.empty()) {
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

void AirToNirConverter::lower_instruction(const AirInst &inst) {
    switch (inst.op) {
    case InstOp::Nop:
    case InstOp::Ret:
    case InstOp::Br:
    case InstOp::Switch:
    case InstOp::Unreachable:
        break;
    case InstOp::Phi:
        // PHI values are pre-populated into cross_vars by predecessor edge copies.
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
            is_bfloat_type(inst.type_id) ? nir_ixor(&b, src, nir_imm_intN_t(&b, 0x8000, 16u)) : nir_fneg(&b, src);
        b.fp_math_ctrl = saved_fp;
        bind_val(inst.result_val, r);
        break;
    }
    case InstOp::Cast: {
        if (alloca_paths.count(inst.result_val)) {
            ptr_addrspace[inst.result_val] = kAddrSpacePrivate;
            bind_val(inst.result_val, nir_imm_int(&b, 0));
            break;
        }
        const uint32_t src_vid = inst.operands[0];
        if (lifetime_only_casts.count(inst.result_val)) {
            ptr_addrspace[inst.result_val] = get_ptr_space(src_vid);
            bind_val(inst.result_val, nir_imm_int(&b, 0));
            break;
        }
        const auto ck = static_cast<CastKind>(inst.subop);
        if (ck == CastKind::BitCast || ck == CastKind::AddrSpaceCast) {
            uint32_t sp = get_ptr_space(src_vid);
            if (ck == CastKind::AddrSpaceCast && inst.type_id < mod.types.size()) {
                const AirType &dt = mod.types[inst.type_id];
                if ((dt.kind == TypeKind::Pointer || dt.kind == TypeKind::OpaquePointer) && dt.addrspace != 0u) {
                    sp = dt.addrspace;
                }
            }
            ptr_addrspace[inst.result_val] = sp;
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
            auto rhait = root_handle_array_ptrs.find(src_vid);
            if (rhait != root_handle_array_ptrs.end()) {
                root_handle_array_ptrs[inst.result_val] = rhait->second;
            }
            auto tit = handle_tex_slot.find(src_vid);
            if (tit != handle_tex_slot.end()) {
                handle_tex_slot[inst.result_val] = tit->second;
            }
            auto sit = handle_samp_slot.find(src_vid);
            if (sit != handle_samp_slot.end()) {
                handle_samp_slot[inst.result_val] = sit->second;
            }
        } else if (ck == CastKind::IntToPtr) {
            uint32_t dst_as = kAddrSpaceDevice;
            if (inst.type_id < mod.types.size()) {
                const AirType &dt = mod.types[inst.type_id];
                if ((dt.kind == TypeKind::Pointer || dt.kind == TypeKind::OpaquePointer) && dt.addrspace != 0u) {
                    dst_as = dt.addrspace;
                }
            }
            ptr_addrspace[inst.result_val] = dst_as;
            auto tit = handle_tex_slot.find(src_vid);
            if (tit != handle_tex_slot.end()) {
                handle_tex_slot[inst.result_val] = tit->second;
            }
            auto sit = handle_samp_slot.find(src_vid);
            if (sit != handle_samp_slot.end()) {
                handle_samp_slot[inst.result_val] = sit->second;
            }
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
        if (alloca_paths.count(inst.result_val)) {
            ptr_addrspace[inst.result_val] = kAddrSpacePrivate;
            bind_val(inst.result_val, nir_imm_int(&b, 0));
            break;
        }
        if (!inst.operands.empty() && stage_in_vars.count(inst.operands[0])) {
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
        nir_def *cond = coerce_bits(&b, get_val(inst.operands[0]), 1, false);
        if (inst.operands.size() >= 3 && cond->num_components == 1u &&
            nir_def_instr(cond)->type == nir_instr_type_load_const) {
            const bool cval = nir_instr_as_load_const(nir_def_instr(cond))->value[0].b;
            const uint32_t chosen = cval ? inst.operands[1] : inst.operands[2];
            ptr_addrspace[inst.result_val] = get_ptr_space(chosen);
            if (readonly_ptrs.count(chosen)) {
                readonly_ptrs.insert(inst.result_val);
            }
            auto hcit = hw_cbuf_ptrs.find(chosen);
            if (hcit != hw_cbuf_ptrs.end()) {
                hw_cbuf_ptrs[inst.result_val] = hcit->second;
            }
            auto rhait = root_handle_array_ptrs.find(chosen);
            if (rhait != root_handle_array_ptrs.end()) {
                root_handle_array_ptrs[inst.result_val] = rhait->second;
            }
            ConstGlobalPtr cgp;
            if (resolve_const_global_ptr(chosen, cgp)) {
                const_global_ptrs[inst.result_val] = cgp;
            }
            auto smit = scratch_ptr_mask.find(chosen);
            if (smit != scratch_ptr_mask.end()) {
                scratch_ptr_mask[inst.result_val] = smit->second;
            }
            const uint32_t ka = get_known_ptr_align(chosen);
            if (ka > 0u) {
                ptr_known_align[inst.result_val] = ka;
            }
            const uint32_t ma = get_ptr_max_align(chosen);
            if (ma < 16u) {
                ptr_max_align[inst.result_val] = ma;
            }
            auto tit = handle_tex_slot.find(chosen);
            if (tit != handle_tex_slot.end()) {
                handle_tex_slot[inst.result_val] = tit->second;
            }
            auto sit = handle_samp_slot.find(chosen);
            if (sit != handle_samp_slot.end()) {
                handle_samp_slot[inst.result_val] = sit->second;
            }
            if (is_aggregate_type(mod, inst.type_id)) {
                bind_agg(inst.result_val, get_agg_val(chosen));
            } else {
                bind_val(inst.result_val, get_val(chosen));
            }
            break;
        }
        if (inst.operands.size() >= 3) {
            if (readonly_ptrs.count(inst.operands[1]) && readonly_ptrs.count(inst.operands[2])) {
                readonly_ptrs.insert(inst.result_val);
            }
            auto hc1 = hw_cbuf_ptrs.find(inst.operands[1]);
            auto hc2 = hw_cbuf_ptrs.find(inst.operands[2]);
            if (hc1 != hw_cbuf_ptrs.end() && hc2 != hw_cbuf_ptrs.end() && hc1->second.bank == hc2->second.bank) {
                hw_cbuf_ptrs[inst.result_val] = hc1->second;
            }
            auto rha1 = root_handle_array_ptrs.find(inst.operands[1]);
            auto rha2 = root_handle_array_ptrs.find(inst.operands[2]);
            if (rha1 != root_handle_array_ptrs.end() &&
                rha2 != root_handle_array_ptrs.end() &&
                rha1->second.is_sampler == rha2->second.is_sampler) {
                root_handle_array_ptrs[inst.result_val] = rha1->second;
            }
            ConstGlobalPtr cg1, cg2;
            const bool has_cg1 = resolve_const_global_ptr(inst.operands[1], cg1);
            const bool has_cg2 = resolve_const_global_ptr(inst.operands[2], cg2);
            if (has_cg1 && has_cg2 && cg1.root_gid == cg2.root_gid) {
                cg1.is_static = false;
                const_global_ptrs[inst.result_val] = cg1;
            }
            auto sm1 = scratch_ptr_mask.find(inst.operands[1]);
            auto sm2 = scratch_ptr_mask.find(inst.operands[2]);
            if (sm1 != scratch_ptr_mask.end() && sm2 != scratch_ptr_mask.end()) {
                const ScratchRegionMask combined = sm1->second | sm2->second;
                scratch_ptr_mask[inst.result_val] = combined;
                mark_scratch_regions_dynamic(combined);
            } else if (sm1 != scratch_ptr_mask.end() || sm2 != scratch_ptr_mask.end()) {
                mark_scratch_untracked();
            }
        }
        if (is_aggregate_type(mod, inst.type_id)) {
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
        ptr_addrspace[inst.result_val] = kAddrSpacePrivate;
        const uint32_t elem_ty = inst.explicit_type_id;
        uint64_t count = 1;
        if (!inst.operands.empty()) {
            const AirValue *cv = get_value(mod, &fn, inst.operands[0]);
            if (cv && cv->kind == ValueKind::ConstInt && cv->int_val > 0) {
                count = cv->int_val;
            }
        }
        auto pt = promotable_alloca_types.find(inst.result_val);
        if (pt != promotable_alloca_types.end()) {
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
            const uint64_t sz = std::max<uint64_t>(4, mod.type_size_bytes(elem_ty) * count);
            const uint32_t off = static_cast<uint32_t>((scratch_cursor + align - 1) & ~(align - 1));
            scratch_cursor = off + static_cast<uint32_t>(sz);
            nir->scratch_size = scratch_cursor;
            if (scratch_layout) {
                const size_t ridx = scratch_layout->regions.size();
                scratch_layout->regions.push_back({off, scratch_cursor, false});
                scratch_ptr_mask[inst.result_val].set(ridx);
            }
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
        if (stage_it != stage_in_vars.end() && stage_it->second.var) {
            nir_def *loaded = nir_load_var(&b, stage_it->second.var);
            const uint32_t coff = stage_it->second.comp_offset;
            if (is_aggregate_type(mod, inst.type_id)) {
                std::vector<uint32_t> leaf_tys;
                flatten_agg_leaves(mod, inst.type_id, leaf_tys);
                AggValue av;
                av.fields.reserve(leaf_tys.size());
                av.meta.resize(leaf_tys.size());
                for (size_t i = 0; i < leaf_tys.size(); ++i) {
                    const unsigned lcomps = value_num_components(mod, leaf_tys[i]);
                    const unsigned lbits = scalar_bit_size(mod, leaf_tys[i]);
                    nir_def *lv = resize_vec(&b, loaded, lcomps);
                    if (lv->bit_size != lbits) {
                        lv = is_float_type(mod, leaf_tys[i]) ? nir_f2fN(&b, lv, lbits)
                                                             : coerce_bits(&b, lv, lbits, false);
                    }
                    av.fields.push_back(lv);
                    av.meta[i].stage_in = stage_it->second;
                }
                bind_agg(inst.result_val, av);
            } else {
                const unsigned comps = value_num_components(mod, inst.type_id);
                const unsigned bits = scalar_bit_size(mod, inst.type_id);
                nir_def *val = loaded;
                if (coff > 0u && coff < loaded->num_components) {
                    nir_def *ch[4] {};
                    const unsigned avail = loaded->num_components - coff;
                    const unsigned take = std::min<unsigned>(comps, std::min<unsigned>(avail, 4u));
                    for (unsigned c = 0u; c < take; ++c) {
                        ch[c] = nir_channel(&b, loaded, coff + c);
                    }
                    val = (take == 1u) ? ch[0] : nir_vec(&b, ch, take);
                }
                val = resize_vec(&b, val, comps);
                if (val->bit_size != bits) {
                    val =
                        is_float_type(mod, inst.type_id) ? nir_f2fN(&b, val, bits) : coerce_bits(&b, val, bits, false);
                }
                bind_val(inst.result_val, val);
            }
            break;
        }
        if (is_aggregate_type(mod, inst.type_id)) {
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
            ConstGlobalPtr agg_cgp;
            if (resolve_const_global_ptr(ptr_vid, agg_cgp)) {
                auto git = const_global_bytes.find(agg_cgp.root_gid);
                if (git != const_global_bytes.end()) {
                    nir_variable *lut = nullptr;
                    nir_def *base = agg_cgp.is_static ? nullptr : const_global_address(ptr_vid, agg_cgp, lut);
                    const uint32_t base_align =
                        inst.align ? std::min<uint32_t>(inst.align, get_ptr_max_align(ptr_vid)) : 1u;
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
                        nir_def *lv = nullptr;
                        if (agg_cgp.is_static) {
                            const size_t boff = static_cast<size_t>(agg_cgp.static_byte_off + leaf_offs[i]);
                            lv = (boff < git->second.size())
                                     ? bytes_to_nir_imm(
                                           git->second.data() + boff, git->second.size() - boff, lcomps, lbits)
                                     : make_zero_def(&b, mod, leaf_tys[i]);
                        } else {
                            nir_def *laddr = (leaf_offs[i] > 0ULL)
                                                 ? nir_iadd_imm(&b, base, static_cast<int64_t>(leaf_offs[i]))
                                                 : base;
                            lv = lut ? load_from_const_temp_var(lut, laddr, lcomps, lbits, lalign)
                                     : emit_load_global(
                                           &b, lcomps, lbits, coerce_bits(&b, laddr, 64u, false), lalign, true);
                        }
                        av.fields.push_back(lv);
                    }
                    bind_agg(inst.result_val, av);
                    break;
                }
            }
            const uint32_t aspace = get_ptr_space(ptr_vid);
            auto hcit = hw_cbuf_ptrs.find(ptr_vid);
            const bool is_hw_cbuf = (hcit != hw_cbuf_ptrs.end());
            auto rhait = root_handle_array_ptrs.find(ptr_vid);
            const bool is_root_ha = (rhait != root_handle_array_ptrs.end());
            const bool is_ro =
                !is_vol && !is_atomic_ld && ((aspace == kAddrSpaceConstant) || (readonly_ptrs.count(ptr_vid) > 0));
            const unsigned pbits = (is_32bit_addrspace(aspace) || is_hw_cbuf || is_root_ha) ? 32u : 64u;
            nir_def *base = coerce_bits(&b, get_val(ptr_vid), pbits, false);
            const uint32_t base_align = inst.align ? std::min<uint32_t>(inst.align, get_ptr_max_align(ptr_vid)) : 1u;
            if (!is_root_ha && agg_leaf_count(mod, inst.type_id) >= kMaxAggLeaves) {
                const uint32_t sz = static_cast<uint32_t>(mod.type_size_bytes(inst.type_id));
                const uint32_t soff = alloc_scratch_temp(sz, 4u);
                emit_mem_copy_loop(kAddrSpacePrivate,
                                   nir_imm_int(&b, static_cast<int>(soff)),
                                   4u,
                                   aspace,
                                   base,
                                   base_align,
                                   is_ro,
                                   is_hw_cbuf,
                                   is_hw_cbuf ? hcit->second.bank : 0u,
                                   sz);
                oversized_agg_slots[inst.result_val] = OversizedAggSlot {soff, sz, inst.type_id};
                break;
            }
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
                if (is_root_ha) {
                    uint32_t cslot = kInvalidId;
                    lv = emit_load_root_handle_array(rhait->second, laddr, lcomps, lbits, kInvalidId, &cslot);
                    if (cslot != kInvalidId) {
                        if (rhait->second.is_sampler) {
                            av.meta[i].samp_slot = cslot;
                        } else {
                            av.meta[i].tex_slot = cslot;
                        }
                    }
                } else if (is_hw_cbuf) {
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
            bind_agg(inst.result_val, av);
            break;
        }
        const unsigned comps = value_num_components(mod, inst.type_id);
        const unsigned bits = scalar_bit_size(mod, inst.type_id);
        const uint32_t known_align = get_known_ptr_align(ptr_vid);
        const uint32_t max_align = get_ptr_max_align(ptr_vid);
        const uint32_t align = inst.align ? std::min<uint32_t>(inst.align, max_align)
                                          : (known_align ? std::min<uint32_t>(known_align, max_align) : 1u);

        // Constant globals (const_global_bytes) are immutable read-only data and may be backed by a
        // local temp var whose pointer value is a 0-based byte offset (not a GPU VA). Always resolve
        // them here, including volatile loads emitted by Tint/MSL workarounds, so we never emit
        // load_global(0x0).
        ConstGlobalPtr cgp;
        if (resolve_const_global_ptr(ptr_vid, cgp)) {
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
                nir_variable *lut = nullptr;
                nir_def *addr = const_global_address(ptr_vid, cgp, lut);
                nir_def *v = lut ? load_from_const_temp_var(lut, addr, comps, bits, align)
                                 : emit_load_global(&b, comps, bits, addr, align, true);
                bind_val(inst.result_val, v);
                break;
            }
        }
        auto ap = alloca_paths.find(ptr_vid);
        if (ap != alloca_paths.end()) {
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
        if (inst.atomic_ordering == 7u) {
            emit_atomic_ordering_pre_barrier(inst.atomic_ordering, aspace);
        }
        nir_def *addr = get_val(ptr_vid);
        nir_def *val = nullptr;
        auto rhait = root_handle_array_ptrs.find(ptr_vid);
        auto hcit = hw_cbuf_ptrs.find(ptr_vid);
        if (rhait != root_handle_array_ptrs.end()) {
            val = emit_load_root_handle_array(rhait->second, addr, comps, bits, inst.result_val);
        } else if (hcit != hw_cbuf_ptrs.end()) {
            val = emit_ldc(&b, comps, bits, hcit->second.bank, coerce_bits(&b, addr, 32, false), align);
        } else if (aspace == kAddrSpaceObjectPayload) {
            val = emit_load_task_payload(&b, comps, bits, coerce_bits(&b, addr, 32, false), align);
        } else if (aspace == kAddrSpaceThreadgroup) {
            val = emit_load_shared(&b, comps, bits, coerce_bits(&b, addr, 32, false), align, is_vol || is_atomic_ld);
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
        const uint32_t ptr_vid = inst.operands[0];
        const bool is_vol = inst.is_volatile;
        const bool is_atomic_st = (inst.atomic_ordering != 0u);
        if (scratch_ptr_mask.count(inst.operands[1])) {
            mark_scratch_untracked();
        }
        const AirValue *sv = get_value(mod, &fn, inst.operands[1]);
        if (sv && is_aggregate_type(mod, sv->type_id)) {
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
            auto oit = oversized_agg_slots.find(inst.operands[1]);
            if (oit != oversized_agg_slots.end()) {
                emit_mem_copy_loop(aspace,
                                   base,
                                   base_align,
                                   kAddrSpacePrivate,
                                   nir_imm_int(&b, static_cast<int>(oit->second.scratch_off)),
                                   4u,
                                   false,
                                   false,
                                   0u,
                                   oit->second.byte_size);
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
            break;
        }
        nir_def *val = get_val(inst.operands[1]);
        auto ap = alloca_paths.find(ptr_vid);
        if (ap != alloca_paths.end()) {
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
                    const bool deref_fp = (deref->type->base_type == GLSL_TYPE_FLOAT16 ||
                                           deref->type->base_type == GLSL_TYPE_FLOAT ||
                                           deref->type->base_type == GLSL_TYPE_DOUBLE);
                    sv_def = deref_fp ? nir_f2fN(&b, sv_def, dst_bits) : coerce_bits(&b, sv_def, dst_bits, false);
                }
                nir_store_deref(&b, deref, sv_def, (1u << dst_comps) - 1u);
                if (deref->deref_type == nir_deref_type_var && deref->var &&
                    deref->var->data.mode == nir_var_function_temp && dst_comps == 1u && dst_bits == 32u &&
                    !escaped_allocas.count(ap->second.root_alloca)) {
                    local_var_last_def[deref->var] = {nir_cursor_current_block(b.cursor), sv_def};
                } else if (deref->var) {
                    local_var_last_def.erase(deref->var);
                }
                break;
            }
        }
        const uint32_t aspace = get_ptr_space(ptr_vid);
        if (is_atomic_st) {
            emit_atomic_ordering_pre_barrier(inst.atomic_ordering, aspace);
        }
        const uint32_t known_align = get_known_ptr_align(ptr_vid);
        const uint32_t max_align = get_ptr_max_align(ptr_vid);
        const uint32_t align = inst.align ? std::min<uint32_t>(inst.align, max_align)
                                          : (known_align ? std::min<uint32_t>(known_align, max_align) : 1u);
        nir_def *addr = get_val(ptr_vid);
        if (aspace == kAddrSpaceObjectPayload) {
            emit_store_task_payload(&b, val, coerce_bits(&b, addr, 32, false), align);
        } else if (aspace == kAddrSpaceThreadgroup) {
            emit_store_shared(&b, val, coerce_bits(&b, addr, 32, false), align, is_vol || is_atomic_st);
        } else if (aspace == kAddrSpacePrivate) {
            local_var_last_def.clear();
            emit_store_scratch(&b, val, coerce_bits(&b, addr, 32, false), align);
        } else {
            emit_store_global(&b, val, coerce_bits(&b, addr, 64, false), align, is_atomic_st, is_vol);
        }
        if (inst.atomic_ordering == 7u) {
            emit_atomic_ordering_post_barrier(inst.atomic_ordering, aspace);
        }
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
                    std::vector<uint32_t> ltys;
                    std::vector<uint64_t> loffs;
                    flatten_agg_leaves(mod, inst.type_id, ltys, &loffs);
                    AggValue sub_av;
                    sub_av.fields.reserve(ltys.size());
                    sub_av.meta.resize(ltys.size());
                    for (size_t i = 0; i < ltys.size(); ++i) {
                        const uint32_t eo = soff + static_cast<uint32_t>(loffs[i]);
                        sub_av.fields.push_back(emit_load_scratch(&b,
                                                                  value_num_components(mod, ltys[i]),
                                                                  scalar_bit_size(mod, ltys[i]),
                                                                  nir_imm_int(&b, static_cast<int>(eo)),
                                                                  align_for_byte_offset(4u, eo)));
                    }
                    bind_agg(inst.result_val, sub_av);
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
        auto oit = oversized_agg_slots.find(inst.operands[0]);
        if (oit != oversized_agg_slots.end()) {
            const uint32_t dst_off = alloc_scratch_temp(oit->second.byte_size, 4u);
            emit_mem_copy_loop(kAddrSpacePrivate,
                               nir_imm_int(&b, static_cast<int>(dst_off)),
                               4u,
                               kAddrSpacePrivate,
                               nir_imm_int(&b, static_cast<int>(oit->second.scratch_off)),
                               4u,
                               false,
                               false,
                               0u,
                               oit->second.byte_size);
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
            const uint32_t target_off = dst_off + static_cast<uint32_t>(boff);
            auto eoit = oversized_agg_slots.find(elt_vid);
            if (eoit != oversized_agg_slots.end()) {
                emit_mem_copy_loop(kAddrSpacePrivate,
                                   nir_imm_int(&b, static_cast<int>(target_off)),
                                   align_for_byte_offset(4u, target_off),
                                   kAddrSpacePrivate,
                                   nir_imm_int(&b, static_cast<int>(eoit->second.scratch_off)),
                                   4u,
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
            oversized_agg_slots[inst.result_val] = OversizedAggSlot {dst_off, oit->second.byte_size, inst.type_id};
            break;
        }
        AggValue av = get_agg_val(inst.operands[0]);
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
            nir_def *elt = get_val(elt_vid);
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
        emit_atomic_ordering_post_barrier(inst.atomic_ordering, aspace);
        bind_val(inst.result_val, oldv);
        break;
    }
    case InstOp::CmpXchg: {
        const uint32_t ptr_vid = inst.operands[0];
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
        nir_def *oldv = emit_atomic_cmpxchg_space(&b, aspace, addr, cmp, newv);
        emit_atomic_ordering_post_barrier(inst.atomic_ordering, aspace);
        AggValue av;
        av.fields.assign({oldv, nir_ieq(&b, oldv, cmp)});
        bind_agg(inst.result_val, av);
        break;
    }
    case InstOp::Fence:
        emit_barrier(
            &b, SCOPE_NONE, SCOPE_DEVICE, static_cast<nir_variable_mode>(nir_var_mem_shared | nir_var_mem_global));
        break;
    case InstOp::Freeze:
        bind_val(inst.result_val, get_val(inst.operands[0]));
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
        const bool dst_fp = (d->type->base_type == GLSL_TYPE_FLOAT16 || d->type->base_type == GLSL_TYPE_FLOAT ||
                             d->type->base_type == GLSL_TYPE_DOUBLE);
        sv_def = dst_fp ? nir_f2fN(&b, sv_def, dst_bits) : coerce_bits(&b, sv_def, dst_bits, false);
    }
    nir_store_deref(&b, d, sv_def, (1u << dst_comps) - 1u);
}

void AirToNirConverter::run_body() {
    find_escaped_allocas();
    if (!is_inlined) {
        init_and_eval_const_globals();
        populate_entry_args();
        if (fatal_status != NVAIR_OK) {
            return;
        }
    }
    propagate_pointer_provenance();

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
                !root_handle_array_ptrs.count(inst.result_val) &&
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
        (nir_intrinsic_access(load) &
         (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_VOLATILE | ACCESS_COHERENT)) !=
            (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)) {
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

bool FixedCbufReads::lower(nir_shader *nir, const NVAirReflection &refl) {
    if (refl.num_hw_cbufs >= NV_MAX_HW_CBUFS) {
        return false;
    }
    FixedReadState state {*this, refl.num_hw_cbufs, {}};
    bool seen[NV_ROOT_CBUF_MAX_BUFFERS] {};
    for (uint32_t i = 0; i < refl.num_hw_cbufs; ++i) {
        if (refl.hw_cbuf_slots[i] >= NV_ROOT_CBUF_MAX_BUFFERS) {
            return false;
        }
        seen[refl.hw_cbuf_slots[i]] = true;
    }
    for (uint32_t i = 0; i < refl.num_bindings; ++i) {
        const NVAirBinding &arg = refl.bindings[i];
        if (arg.kind != NVAIR_BINDING_BUFFER && arg.kind != NVAIR_BINDING_INDIRECT_BUFFER) {
            continue;
        }
        if (arg.slot >= NV_ROOT_CBUF_MAX_BUFFERS || arg.array_size != 1u) {
            const uint32_t cnt = (arg.array_size > 0u) ? arg.array_size : NV_ROOT_CBUF_MAX_BUFFERS;
            for (uint32_t k = 0u; k < cnt && arg.slot < NV_ROOT_CBUF_MAX_BUFFERS && k < NV_ROOT_CBUF_MAX_BUFFERS - arg.slot; ++k) {
                seen[arg.slot + k] = true;
                state.eligible[arg.slot + k] = false;
            }
            continue;
        }
        state.eligible[arg.slot] = !seen[arg.slot] &&
                                   arg.kind == NVAIR_BINDING_BUFFER &&
                                   arg.address_space == kAddrSpaceConstant &&
                                   arg.access == NVAIR_ACCESS_READ;
        seen[arg.slot] = true;
    }
    if (std::find(std::begin(state.eligible), std::end(state.eligible), true) != std::end(state.eligible)) {
        return nir_shader_intrinsics_pass(nir, promote_constant_read, nir_metadata_control_flow, &state);
    }
    return false;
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

    const mesa_shader_stage stage = map_stage(ep.stage);
    nir_shader *nir = nir_shader_create(nullptr, stage, nak_nir_options(nak));
    if (!nir) {
        out_err = "failed to allocate nir_shader";
        return NVAIR_ERR_OUT_OF_MEMORY;
    }

    nir->info.name = ralloc_strdup(nir, ep.name.c_str());
    nir->info.next_stage = MESA_SHADER_NONE;
    nir->info.api_subgroup_size = NAK_SUBGROUP_SIZE;
    nir->info.min_subgroup_size = NAK_SUBGROUP_SIZE;
    nir->info.max_subgroup_size = NAK_SUBGROUP_SIZE;
    {
        bool denorms_disable = (mod.named_metadata.find("air.compile.denorms_disable") != mod.named_metadata.end());
        if (!denorms_disable) {
            auto co_it = mod.named_metadata.find("air.compile_options");
            if (co_it != mod.named_metadata.end()) {
                for (uint32_t md_id : co_it->second) {
                    if (md_id < mod.metadata.size()) {
                        const AirMetadata &m = mod.metadata[md_id];
                        if (m.kind == MdKind::String && m.str == "air.compile.denorms_disable") {
                            denorms_disable = true;
                            break;
                        }
                        if (m.kind == MdKind::Tuple) {
                            for (uint32_t op : m.operands) {
                                if (op > 0u && (op - 1u) < mod.metadata.size()) {
                                    const AirMetadata &sub = mod.metadata[op - 1u];
                                    if (sub.kind == MdKind::String && sub.str == "air.compile.denorms_disable") {
                                        denorms_disable = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if (denorms_disable) {
                        break;
                    }
                }
            }
        }
        if (denorms_disable) {
            nir->info.float_controls_execution_mode |=
                FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32 | FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
        }
    }

    if (stage == MESA_SHADER_COMPUTE || stage == MESA_SHADER_MESH || stage == MESA_SHADER_TASK) {
        uint16_t wg[3] {32, 1, 1};
        bool variable_wg = false;
        if (stage != MESA_SHADER_COMPUTE && opts && opts->workgroup_size_override[0] > 0) {
            wg[0] = opts->workgroup_size_override[0];
            wg[1] = opts->workgroup_size_override[1] ? opts->workgroup_size_override[1] : 1;
            wg[2] = opts->workgroup_size_override[2] ? opts->workgroup_size_override[2] : 1;
        } else if (ep.has_fixed_workgroup_size) {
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

#ifndef NDEBUG
    nir_validate_shader(nir, "after air_to_nir");
#endif
    *out_nir = nir;
    return NVAIR_OK;
}

}
