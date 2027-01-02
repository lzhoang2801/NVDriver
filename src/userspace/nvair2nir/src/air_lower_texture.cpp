//
// air_lower_texture.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_to_nir_internal.hpp"

#include <string_view>

namespace nvair {

bool parse_air_texture_call(const std::string &cname, AirTexCallInfo &out) {
    using Op = AirTexCallOp;
    out = AirTexCallInfo {};
    std::string_view name(cname);
    auto consume = [&](std::string_view prefix) {
        if (!name.starts_with(prefix))
            return false;
        name.remove_prefix(prefix.size());
        return true;
    };
    if (!consume("air."))
        return false;

    std::string_view atomic;
    if (consume("atomic_")) {
        constexpr std::string_view suffix = "_explicit_";
        const auto end = name.find(suffix);
        if (end == name.npos)
            return false;
        atomic = name.substr(0, end);
        name.remove_prefix(end + suffix.size());
        out.op = Op::Atomic;
    } else if (consume("sample_compare_"))
        out.op = Op::SampleCompare;
    else if (consume("sample_"))
        out.op = Op::Sample;
    else if (consume("gather_compare_offsets_"))
        out.op = Op::GatherCompareOffsets;
    else if (consume("gather_compare_"))
        out.op = Op::GatherCompare;
    else if (consume("gather_offsets_"))
        out.op = Op::GatherOffsets;
    else if (consume("gather_"))
        out.op = Op::Gather;
    else if (consume("read_"))
        out.op = Op::Read;
    else if (consume("write_"))
        out.op = Op::Write;
    else if (consume("calculate_clamped_lod_") || consume("calculate_unclamped_lod_") || consume("compute_lod_"))
        out.op = Op::QueryLod;
    else if (consume("get_width_"))
        out.op = Op::Width;
    else if (consume("get_height_"))
        out.op = Op::Height;
    else if (consume("get_depth_"))
        out.op = Op::Depth;
    else if (consume("get_array_size_"))
        out.op = Op::ArraySize;
    else if (consume("get_num_mip_levels_"))
        out.op = Op::Levels;
    else if (consume("get_num_samples_"))
        out.op = Op::Samples;
    else if (consume("get_null_"))
        out.op = Op::GetNull;
    else if (consume("is_null_"))
        out.op = Op::IsNull;
    else if (consume("fence_"))
        out.op = Op::Fence;
    else
        return false;

    out.is_depth = consume("depth_");
    // GL-AIR also spells the four-offset gather without a texture qualifier.
    if (!out.is_depth && !consume("texture_") && !(out.op == Op::GatherOffsets && name.starts_with("2d")))
        return false;
    if (consume("2d")) {
        out.is_ms = consume("_ms");
        out.dim = out.is_ms ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D;
    } else if (consume("cube")) {
        out.dim = GLSL_SAMPLER_DIM_CUBE;
    } else if (!out.is_depth && consume("3d")) {
        out.dim = GLSL_SAMPLER_DIM_3D;
    } else if (!out.is_depth && consume("1d")) {
        out.dim = GLSL_SAMPLER_DIM_1D;
    } else if (!out.is_depth && consume("buffer_1d")) {
        out.dim = GLSL_SAMPLER_DIM_BUF;
    } else {
        return false;
    }
    const bool buffer = out.dim == GLSL_SAMPLER_DIM_BUF;
    const bool volume = out.dim == GLSL_SAMPLER_DIM_3D;
    const bool line = out.dim == GLSL_SAMPLER_DIM_1D;
    out.is_array = !volume && !buffer && consume("_array");
    switch (out.op) {
    case Op::Width:
    case Op::GetNull:
    case Op::IsNull:
        return name.empty();
    case Op::Height:
        return !line && !buffer && name.empty();
    case Op::Depth:
        return volume && name.empty();
    case Op::ArraySize:
        return out.is_array && name.empty();
    case Op::Levels:
        return !buffer && !out.is_ms && name.empty();
    case Op::Samples:
        return out.is_ms && name.empty();
    case Op::QueryLod:
        return !line && !buffer && !out.is_ms && name.empty();
    case Op::Fence:
        return !out.is_depth && !out.is_ms && name.empty();
    case Op::Atomic: {
        if (out.is_depth || out.is_ms || out.dim == GLSL_SAMPLER_DIM_CUBE)
            return false;
        out.short_coords = consume(".i16");
        if (atomic == "min" || atomic == "max") {
            out.texel_type = nir_type_uint64;
            out.atomic_op = atomic == "min" ? nir_atomic_op_umin : nir_atomic_op_umax;
            return name == ".u.v4i64";
        }
        const bool sign = name == ".s.v4i32";
        if (!sign && name != ".u.v4i32")
            return false;
        out.texel_type = sign ? nir_type_int32 : nir_type_uint32;
        if (atomic == "load")
            out.atomic = AirTexCallInfo::Atomic::Load;
        else if (atomic == "store")
            out.atomic = AirTexCallInfo::Atomic::Store;
        else if (atomic == "compare_exchange_weak")
            out.atomic_op = nir_atomic_op_cmpxchg;
        else if (atomic == "exchange")
            out.atomic_op = nir_atomic_op_xchg;
        else if (atomic == "fetch_add")
            out.atomic_op = nir_atomic_op_iadd;
        else if (atomic == "fetch_sub")
            out.atomic = AirTexCallInfo::Atomic::Sub;
        else if (atomic == "fetch_min")
            out.atomic_op = sign ? nir_atomic_op_imin : nir_atomic_op_umin;
        else if (atomic == "fetch_max")
            out.atomic_op = sign ? nir_atomic_op_imax : nir_atomic_op_umax;
        else if (atomic == "fetch_and")
            out.atomic_op = nir_atomic_op_iand;
        else if (atomic == "fetch_or")
            out.atomic_op = nir_atomic_op_ior;
        else if (atomic == "fetch_xor")
            out.atomic_op = nir_atomic_op_ixor;
        else
            return false;
        return true;
    }
    case Op::Write:
        if (out.is_depth || out.is_ms)
            return false;
        [[fallthrough]];
    case Op::Read:
        out.short_coords = consume(".i16");
        break;
    case Op::Sample:
    case Op::SampleCompare:
        if (out.is_ms || buffer || (out.op == Op::SampleCompare && !out.is_depth))
            return false;
        out.is_grad = !line && consume("_grad");
        break;
    case Op::Gather:
    case Op::GatherCompare:
        if (out.dim != GLSL_SAMPLER_DIM_2D && out.dim != GLSL_SAMPLER_DIM_CUBE)
            return false;
        if (out.op == Op::GatherCompare && !out.is_depth)
            return false;
        break;
    case Op::GatherOffsets:
    case Op::GatherCompareOffsets:
        if (out.dim != GLSL_SAMPLER_DIM_2D || (out.op == Op::GatherCompareOffsets && !out.is_depth))
            return false;
        break;
    default:
        return false;
    }

    if (out.is_depth) {
        // Depth comparisons can name the scalar depth type even when the gather returns four lanes.
        const bool vector = out.op == Op::Gather ||
                            out.op == Op::GatherCompare ||
                            out.op == Op::GatherOffsets ||
                            out.op == Op::GatherCompareOffsets;
        out.texel_type = nir_type_float32;
        return name == (vector ? ".v4f32" : ".f32") || (out.op == Op::GatherCompare && name == ".f32");
    }
    if (name == ".v4f32")
        out.texel_type = nir_type_float32;
    else if (name == ".v4f16")
        out.texel_type = nir_type_float16;
    else if (name == ".s.v4i32")
        out.texel_type = nir_type_int32;
    else if (name == ".u.v4i32" || (out.op == Op::Read && name == ".v4i32"))
        out.texel_type = nir_type_uint32;
    else if (name == ".u.v4i64" &&
             !out.is_ms &&
             out.dim != GLSL_SAMPLER_DIM_CUBE &&
             (out.op == Op::Read || out.op == Op::Write))
        out.texel_type = nir_type_uint64;
    else if (name == ".s.v4i16")
        out.texel_type = nir_type_int16;
    else if (name == ".u.v4i16")
        out.texel_type = nir_type_uint16;
    else
        return false;
    return true;
}

// NIR normalizes integer widths and vector lengths. Check the original AIR shape first.
static bool texture_type(const AirModule &mod, uint32_t type, nir_alu_type scalar, unsigned lanes = 1) {
    if (type >= mod.types.size())
        return false;
    if (lanes != 1) {
        const AirType &vec = mod.types[type];
        if (vec.kind != TypeKind::Vector || vec.num_elems != lanes || vec.elem_type >= mod.types.size())
            return false;
        type = vec.elem_type;
    }
    const AirType &t = mod.types[type];
    if (scalar == nir_type_float32)
        return t.kind == TypeKind::Float;
    if (scalar == nir_type_float16)
        return t.kind == TypeKind::Half;
    return t.kind == TypeKind::Integer && t.bit_width == nir_alu_type_get_type_size(scalar);
}

struct TextureOperands {
    uint32_t coord = kInvalidId;
    uint32_t layer = kInvalidId;
    uint32_t cube = kInvalidId;
    uint32_t texel = kInvalidId;
    uint32_t offset = kInvalidId;
    uint32_t sample = kInvalidId;
    uint32_t expected_index = kInvalidId;
    uint32_t compare = kInvalidId;
    uint32_t dx = kInvalidId;
    uint32_t dy = kInvalidId;
    uint32_t level = kInvalidId;
    uint32_t bias = kInvalidId;
    uint32_t minimum = kInvalidId;
    bool has_residency = false;
    bool read_write = false;
    unsigned component = 0;
    size_t offsets_start = 0;
    enum class Offsets { None, Aggregate, Packed, Pairs, Scalars } offsets = Offsets::None;
};

static bool decode_texture_operands(const AirModule &mod,
                                    const AirFunction &fn,
                                    const AirInst &inst,
                                    const std::string &cname,
                                    const AirTexCallInfo &tc,
                                    unsigned axes,
                                    TextureOperands &in) {
    using Op = AirTexCallOp;
    const auto &args = inst.operands;
    auto type_at = [&](size_t index) {
        const auto *v = index < args.size() ? get_value(mod, &fn, args[index]) : nullptr;
        return v ? v->type_id : kInvalidId;
    };
    auto pointer = [&](uint32_t type, uint32_t space) {
        if (type >= mod.types.size())
            return false;
        const auto &t = mod.types[type];
        return (t.kind == TypeKind::Pointer || t.kind == TypeKind::OpaquePointer) && t.addrspace == space;
    };
    if (tc.op == Op::GetNull)
        return args.size() == 1 && pointer(inst.type_id, kAddrSpaceDevice);
    if (!pointer(type_at(1), kAddrSpaceDevice))
        return false;

    size_t next = 2;
    auto take = [&](uint32_t &id, nir_alu_type type, unsigned lanes = 1) {
        if (!texture_type(mod, type_at(next), type, lanes))
            return false;
        id = args[next++];
        return true;
    };
    uint32_t control;
    const bool buffer = tc.dim == GLSL_SAMPLER_DIM_BUF;
    const bool returns_void = inst.type_id < mod.types.size() && mod.types[inst.type_id].kind == TypeKind::Void;
    switch (tc.op) {
    case Op::Fence:
        return args.size() == 2 && returns_void;
    case Op::IsNull:
        return args.size() == 2 && texture_type(mod, inst.type_id, nir_type_bool1);
    case Op::Levels:
    case Op::Samples:
    case Op::ArraySize:
        return args.size() == 2 && texture_type(mod, inst.type_id, nir_type_uint32);
    case Op::Width:
    case Op::Height:
    case Op::Depth:
        return texture_type(mod, inst.type_id, nir_type_uint32) &&
               (buffer || tc.is_ms || take(in.level, nir_type_uint32)) &&
               next == args.size();
    case Op::Atomic: {
        using A = AirTexCallInfo::Atomic;
        const auto index = tc.short_coords ? nir_type_uint16 : nir_type_uint32;
        const bool load = tc.atomic == A::Load, store = tc.atomic == A::Store;
        const bool cas = tc.atomic_op == nir_atomic_op_cmpxchg;
        if ((store && !take(in.texel, tc.texel_type, 4)) ||
            !take(in.coord, index, axes) ||
            (tc.is_array && !take(in.layer, index)))
            return false;
        // Newer AIR adds a coordinate-width offset before the pointer, four-lane texel or scalar order.
        if (axes > 1)
            take(in.offset, index, axes);
        if (cas) {
            if (!pointer(type_at(next), kAddrSpacePrivate))
                return false;
            in.expected_index = static_cast<uint32_t>(next++);
        }
        if (!load && !store && !take(in.texel, tc.texel_type, 4))
            return false;
        // MSL texture atomics use relaxed order, with a second order for CAS failure.
        auto scalar = [&]() -> uint64_t {
            if (!take(control, nir_type_uint32))
                return UINT64_MAX;
            const auto *v = get_value(mod, &fn, control);
            return v->kind == ValueKind::ConstNull ? 0 : v->kind == ValueKind::ConstInt ? v->int_val : UINT64_MAX;
        };
        if (scalar() != 0 || (cas && scalar() != 0))
            return false;
        const auto access = scalar();
        if (next != args.size() || !(access == NVAIR_ACCESS_READ_WRITE ||
                                     (load && access <= NVAIR_ACCESS_READ) ||
                                     (store && access == NVAIR_ACCESS_WRITE)))
            return false;
        if (store || tc.texel_type == nir_type_uint64)
            return returns_void;
        return cas ? texture_type(mod, inst.type_id, nir_type_bool1)
                   : texture_type(mod, inst.type_id, tc.texel_type, 4);
    }
    case Op::QueryLod:
        if (!pointer(type_at(next), kAddrSpaceConstant))
            return false;
        ++next;
        return take(in.coord, nir_type_float32, axes) &&
               take(control, nir_type_uint32) &&
               next == args.size() &&
               (texture_type(mod, inst.type_id, nir_type_float32) ||
                (cname.starts_with("air.compute_lod_") && texture_type(mod, inst.type_id, nir_type_float32, 2)));
    default:
        break;
    }

    const bool is_write = tc.op == Op::Write;
    const bool is_read = tc.op == Op::Read;
    const bool multi_offset = tc.op == Op::GatherOffsets || tc.op == Op::GatherCompareOffsets;
    const bool is_gather = multi_offset || tc.op == Op::Gather || tc.op == Op::GatherCompare;
    const bool is_shadow =
        tc.op == Op::SampleCompare || tc.op == Op::GatherCompare || tc.op == Op::GatherCompareOffsets;
    bool has_depth_mode = false;
    if (!is_write) {
        uint32_t texel = inst.type_id;
        if (texel < mod.types.size() && mod.types[texel].kind == TypeKind::Struct) {
            const auto &fields = mod.types[texel].fields;
            if (fields.size() != 2 || !texture_type(mod, fields[1], nir_type_uint8))
                return false;
            in.has_residency = true;
            texel = fields[0];
        }
        if (!texture_type(mod, texel, tc.texel_type, tc.is_depth && !is_gather ? 1u : 4u))
            return false;
        // GL-AIR also has a samplerless read form.
        if (pointer(type_at(next), kAddrSpaceConstant))
            ++next;
        else if (!is_read)
            return false;
        has_depth_mode = tc.is_depth && take(control, nir_type_uint32);
    }
    if (is_read || is_write) {
        const bool face_access = tc.dim == GLSL_SAMPLER_DIM_CUBE;
        const auto index = tc.short_coords ? nir_type_uint16 : nir_type_uint32;
        if (!take(in.coord, index, axes) ||
            ((tc.is_array || face_access) && !take(in.layer, index)) ||
            (face_access && tc.is_array && !take(in.cube, index)))
            return false;
        if (is_write) {
            if (!returns_void || !take(in.texel, tc.texel_type, 4))
                return false;
        } else if (axes > 1 && !tc.is_ms && !face_access && args.size() - next == 3 && !take(in.offset, index, axes)) {
            return false;
        }
        if (!buffer && !take(tc.is_ms ? in.sample : in.level, index))
            return false;
        if (!take(control, nir_type_uint32))
            return false;
        const auto *access = get_value(mod, &fn, control);
        in.read_write = access->kind == ValueKind::ConstInt && access->int_val == NVAIR_ACCESS_READ_WRITE;
    } else {
        if (!take(in.coord, nir_type_float32, axes) ||
            (tc.is_array && !take(in.layer, nir_type_uint32)) ||
            (is_shadow && !take(in.compare, nir_type_float32)))
            return false;
        if (tc.is_grad) {
            if (!take(in.dx, nir_type_float32, axes) || !take(in.dy, nir_type_float32, axes))
                return false;
            take(in.minimum, nir_type_float32);
        }
        // Compact GL-AIR four-offset gathers omit the offset flag, depth mode and access control together.
        const bool has_controls = !multi_offset || take(control, nir_type_bool1);
        if (tc.is_depth && has_depth_mode != has_controls)
            return false;
        if (multi_offset) {
            using Offsets = TextureOperands::Offsets;
            in.offsets_start = next;
            const auto type = type_at(next);
            if (is_aggregate_type(mod, type)) {
                std::vector<uint32_t> leaves;
                flatten_agg_leaves(mod, type, leaves);
                if (leaves.size() != 4)
                    return false;
                for (auto leaf : leaves)
                    if (!texture_type(mod, leaf, nir_type_int32, 2))
                        return false;
                in.offsets = Offsets::Aggregate;
                ++next;
            } else if (take(control, nir_type_int32, 8)) {
                in.offsets = Offsets::Packed;
            } else {
                const bool pairs = texture_type(mod, type, nir_type_int32, 2);
                in.offsets = pairs ? Offsets::Pairs : Offsets::Scalars;
                for (unsigned i = 0; i < (pairs ? 4u : 8u); ++i)
                    if (!take(control, nir_type_int32, pairs ? 2u : 1u))
                        return false;
            }
        } else if (tc.dim != GLSL_SAMPLER_DIM_CUBE) {
            if (!take(control, nir_type_bool1) || !take(in.offset, nir_type_int32, axes))
                return false;
        }
        if (is_gather && !tc.is_depth) {
            if (!take(control, nir_type_uint32))
                return false;
            const auto *component = get_value(mod, &fn, control);
            if (component->kind == ValueKind::ConstInt && component->int_val < 4)
                in.component = static_cast<unsigned>(component->int_val);
            else if (component->kind != ValueKind::ConstNull)
                return false;
        }
        if (!is_gather && !tc.is_grad) {
            if (!take(control, nir_type_bool1))
                return false;
            const auto *flag = get_value(mod, &fn, control);
            if (flag->kind != ValueKind::ConstInt && flag->kind != ValueKind::ConstNull)
                return false;
            const bool explicit_level = flag->kind == ValueKind::ConstInt && flag->int_val;
            if (!take(explicit_level ? in.level : in.bias, nir_type_float32))
                return false;
            // Older AIR places the access control directly after the bias or level.
            take(in.minimum, nir_type_float32);
        }
        if (has_controls && !take(control, nir_type_uint32))
            return false;
    }
    return next == args.size();
}

void AirToNirConverter::lower_texture_call(const AirInst &inst, const std::string &cname, const AirTexCallInfo &tc) {
    const bool is_sample_cmp = (tc.op == AirTexCallOp::SampleCompare);
    const bool is_gather_cmp = (tc.op == AirTexCallOp::GatherCompare || tc.op == AirTexCallOp::GatherCompareOffsets);
    const bool is_gather_offsets =
        (tc.op == AirTexCallOp::GatherOffsets || tc.op == AirTexCallOp::GatherCompareOffsets);
    const bool is_lod = (tc.op == AirTexCallOp::QueryLod);
    const bool is_read = (tc.op == AirTexCallOp::Read);
    const bool is_write = (tc.op == AirTexCallOp::Write);
    const bool is_gather = (tc.op == AirTexCallOp::Gather || tc.op == AirTexCallOp::GatherOffsets || is_gather_cmp);
    const bool is_grad = tc.is_grad;
    const bool is_shadow = is_sample_cmp || is_gather_cmp;
    const bool is_levels = tc.op == AirTexCallOp::Levels;
    const bool is_samples = tc.op == AirTexCallOp::Samples;
    const bool is_get_dim = is_levels ||
                            is_samples ||
                            tc.op == AirTexCallOp::Width ||
                            tc.op == AirTexCallOp::Height ||
                            tc.op == AirTexCallOp::Depth ||
                            tc.op == AirTexCallOp::ArraySize;

    auto reject = [&] {
        err = "Unsupported AIR texture signature: " + cname;
        fatal_status = NVAIR_ERR_UNSUPPORTED_IR;
    };
    const bool face_access = tc.dim == GLSL_SAMPLER_DIM_CUBE && (is_read || is_write);
    const auto dim = face_access ? GLSL_SAMPLER_DIM_2D : tc.dim;
    const bool is_array = tc.is_array || face_access;
    const bool is_ms = tc.is_ms;
    const bool buffer = dim == GLSL_SAMPLER_DIM_BUF;
    const unsigned axes = dim == GLSL_SAMPLER_DIM_1D || buffer                         ? 1u
                          : dim == GLSL_SAMPLER_DIM_3D || dim == GLSL_SAMPLER_DIM_CUBE ? 3u
                                                                                       : 2u;
    TextureOperands in;
    if (!decode_texture_operands(mod, fn, inst, cname, tc, axes, in))
        return reject();
    if (tc.op == AirTexCallOp::GetNull) {
        bind_val(inst.result_val, make_zero_def(&b, mod, inst.type_id));
        return;
    }
    if (tc.op == AirTexCallOp::Fence) {
        emit_barrier(&b, SCOPE_NONE, SCOPE_DEVICE, nir_var_image);
        return;
    }

    const auto &args = inst.operands;
    nir_def *texture_handle = coerce_bits(&b, get_val(args[1]), 32, false);
    if (tc.op == AirTexCallOp::IsNull) {
        bind_val(inst.result_val, nir_ieq_imm(&b, texture_handle, 0));
        return;
    }
    nir_def *tex_h = nir_iand_imm(&b, texture_handle, NV_TEXTURE_HANDLE_TIC_MASK);
    if (face_access) {
        // The adjacent 2D array TIC addresses individual faces. Keep the null handle null.
        tex_h =
            nir_bcsel(&b, nir_ieq_imm(&b, tex_h, 0), tex_h, nir_iadd_imm(&b, tex_h, NV_TEXTURE_CUBE_FACE_TIC_OFFSET));
    }
    auto layer = [&]() {
        auto *slice = coerce_bits(&b, get_val(in.layer), 32, false);
        if (in.cube != kInvalidId) {
            auto *cube = coerce_bits(&b, get_val(in.cube), 32, false);
            // The last 16-bit layer cannot belong to a full six-face cube. Preserve out-of-bounds format defaults.
            constexpr unsigned maxCubes = (UINT16_MAX + 1u) / NV_TEXTURE_CUBE_FACES;
            auto *valid = nir_iand(&b, nir_ult_imm(&b, slice, NV_TEXTURE_CUBE_FACES), nir_ult_imm(&b, cube, maxCubes));
            auto *index = nir_iadd(&b, slice, nir_imul_imm(&b, cube, NV_TEXTURE_CUBE_FACES));
            slice = nir_bcsel(&b, valid, index, nir_imm_int(&b, UINT16_MAX));
        }
        return slice;
    };
    const unsigned dst_comps = tc.is_depth && !is_gather ? 1u : 4u;
    const unsigned dst_bits = nir_alu_type_get_type_size(tc.texel_type);
    const bool dst_fp = nir_alu_type_get_base_type(tc.texel_type) == nir_type_float;

    auto bind_texel = [&](nir_def *tex_result) {
        nir_def *texel = resize_vec(&b, tex_result, dst_comps);
        if (tc.texel_type == nir_type_uint64) {
            auto *red = nir_pack_64_2x32(&b, nir_channels(&b, texel, 3));
            auto *zero = nir_imm_int64(&b, 0);
            texel = nir_vec4(&b, red, zero, zero, nir_u2u64(&b, nir_channel(&b, texel, 3)));
        } else if (dst_bits != 32)
            texel = dst_fp ? convert_float_width(texel, dst_bits) : coerce_bits(&b, texel, dst_bits, false);
        if (in.has_residency) {
            AggValue av;
            // Ordinary reads also return a NACK field. Only a live residency query requires sparse support.
            av.fields.assign({texel, unavailable_input(1, 8)});
            bind_agg(inst.result_val, av);
        } else {
            bind_val(inst.result_val, texel);
        }
    };

    if (is_write || tc.op == AirTexCallOp::Atomic || (is_read && in.read_write)) {
        if (!is_read && (is_write || tc.atomic != AirTexCallInfo::Atomic::Load) && !check_call_output(inst, 1))
            return;
        nir_def *coord = coerce_bits(&b, get_val(in.coord), 32, false);
        if (in.offset != kInvalidId)
            coord = nir_iadd(&b, coord, coerce_bits(&b, get_val(in.offset), 32, true));
        if (is_array)
            coord = axes == 1 ? nir_vec2(&b, coord, layer())
                              : nir_vec3(&b, nir_channel(&b, coord, 0), nir_channel(&b, coord, 1), layer());
        coord = nir_pad_vector_imm_int(&b, coord, 0, 4);
        if (tc.op == AirTexCallOp::Atomic) {
            using A = AirTexCallInfo::Atomic;
            const bool sign = tc.texel_type == nir_type_int32;
            const bool wide = tc.texel_type == nir_type_uint64;
            const auto format = wide ? PIPE_FORMAT_R64_UINT : sign ? PIPE_FORMAT_R32_SINT : PIPE_FORMAT_R32_UINT;
            constexpr auto access = static_cast<gl_access_qualifier>(ACCESS_COHERENT | ACCESS_VOLATILE);
            auto *zero = nir_imm_int(&b, 0);
            if (tc.atomic == A::Load) {
                auto *value = nir_bindless_image_load(
                    &b, 4, 32, tex_h, coord, zero, zero, dim, is_array, format, access, tc.texel_type);
                bind_val(inst.result_val, value);
                return;
            }
            nir_def *data = nir_channel(&b, get_val(in.texel), 0);
            if (tc.atomic == A::Store) {
                nir_bindless_image_store(
                    &b, tex_h, coord, zero, data, zero, dim, is_array, format, access, tc.texel_type);
                return;
            }
            auto texel = [&](nir_def *red) {
                auto *alpha = nir_b2i32(&b, nir_ine_imm(&b, tex_h, 0));
                return nir_vec4(&b, red, zero, zero, alpha);
            };
            if (tc.atomic_op == nir_atomic_op_cmpxchg) {
                // Metal's thread-local expected vector escapes through the call, so it lives in scratch.
                const auto expected = args[in.expected_index];
                if (!check_call_output(inst, in.expected_index))
                    return;
                if (get_ptr_space(expected) != kAddrSpacePrivate || alloca_paths.count(expected))
                    return reject();
                auto *ptr = coerce_bits(&b, get_val(expected), 32, false);
                const auto align = get_ptr_max_align(expected);
                auto *cmp = emit_load_scratch(&b, 1, 32, ptr, align);
                auto *old = nir_bindless_image_atomic_swap(
                    &b, 32, tex_h, coord, zero, cmp, data, dim, is_array, format, access, nir_atomic_op_cmpxchg);
                auto *success = nir_ieq(&b, old, cmp);
                nir_push_if(&b, nir_inot(&b, success));
                emit_store_scratch(&b, texel(old), ptr, align);
                nir_pop_if(&b, nullptr);
                bind_val(inst.result_val, success);
                return;
            }
            if (tc.atomic == A::Sub)
                data = nir_ineg(&b, data);
            auto *old = nir_bindless_image_atomic(
                &b, data->bit_size, tex_h, coord, zero, data, dim, is_array, format, access, tc.atomic_op);
            if (!wide)
                bind_val(inst.result_val, texel(old));
            return;
        }
        if (in.level != kInvalidId) {
            // Surface operations have no LOD operand. The view's storage TICs follow its base or cube-face TIC.
            auto *level = coerce_bits(&b, get_val(in.level), 32, false);
            auto *max_level = nir_iand_imm(
                &b, nir_ushr_imm(&b, texture_handle, NV_TEXTURE_HANDLE_TIC_BITS), NV_TEXTURE_HANDLE_MAX_LOD_MASK);
            auto *valid = nir_uge(&b, max_level, level);
            // An out-of-range read needs the view's missing-channel defaults. A null descriptor zeros every lane.
            if (is_read)
                coord = nir_bcsel(&b, valid, coord, nir_imm_ivec4(&b, -1, 0, 0, 0));
            tex_h = nir_bcsel(&b, valid, nir_iadd(&b, tex_h, level), is_read ? tex_h : nir_imm_int(&b, 0));
        }
        const bool wide = tc.texel_type == nir_type_uint64;
        const auto base = nir_alu_type_get_base_type(tc.texel_type);
        const bool val_fp = base == nir_type_float;
        const bool val_signed = base == nir_type_int;
        const auto format = wide         ? PIPE_FORMAT_R32G32_UINT
                            : val_fp     ? PIPE_FORMAT_R32G32B32A32_FLOAT
                            : val_signed ? PIPE_FORMAT_R32G32B32A32_SINT
                                         : PIPE_FORMAT_R32G32B32A32_UINT;
        auto *zero = nir_imm_int(&b, 0);
        const auto type = val_fp ? nir_type_float32 : val_signed ? nir_type_int32 : nir_type_uint32;
        // A texture fetch can be reused across a fence. Mutable reads share the storage view and ordering of writes.
        if (is_read) {
            if (is_ms || tc.is_depth)
                return reject();
            auto *value = nir_bindless_image_load(
                &b, 4, 32, tex_h, coord, zero, zero, dim, is_array, format, ACCESS_COHERENT, type);
            bind_texel(value);
            return;
        }
        auto *val4 = get_val(in.texel);
        if (wide)
            val4 = nir_unpack_64_2x32(&b, nir_channel(&b, val4, 0));
        else if (val4->bit_size != 32)
            val4 = val_fp ? convert_float_width(val4, 32) : coerce_bits(&b, val4, 32, val_signed);
        if (opts && opts->opencl_mode && !wide) {
            constexpr uint32_t clRA = 0x10b3, clUNorm8 = 0x10d2, clUNorm16 = 0x10d3, clHalf = 0x10dd;
            nir_def *order = opencl_channel(inst.operands[1], true);
            // The formatted store applies the view permutation, except for RA backed by RG.
            constexpr unsigned raChannels[] {0, 3, 2, 1};
            nir_def *ra = nir_swizzle(&b, val4, raChannels, 4);
            val4 = nir_bcsel(&b, nir_ieq_imm(&b, order, clRA), ra, val4);
            if (val_fp) {
                nir_def *type = opencl_channel(inst.operands[1], false);
                const uint32_t saved_fp = b.fp_math_ctrl;
                b.fp_math_ctrl = nir_fp_no_fast_math;
                nir_def *u8 = nir_ieq_imm(&b, type, clUNorm8);
                nir_def *u16 = nir_ieq_imm(&b, type, clUNorm16);
                nir_def *scale = nir_bcsel(&b, u8, nir_imm_float(&b, 255.0f), nir_imm_float(&b, 65535.0f));
                nir_def *inverse =
                    nir_bcsel(&b, u8, nir_imm_float(&b, 1.0f / 255.0f), nir_imm_float(&b, 1.0f / 65535.0f));
                nir_def *code = nir_fround_even(&b, nir_fmul(&b, nir_fsat(&b, val4), scale));
                // A quarter step stays inside the same code for both truncating and nearest UNORM stores.
                nir_def *unorm = nir_fsat(&b, nir_fmul(&b, nir_fadd_imm(&b, code, 0.25f), inverse));
                nir_def *half = nir_f2f32(&b, nir_f2f16_rtne(&b, val4));
                val4 = nir_bcsel(&b, nir_ieq_imm(&b, type, clHalf), half, val4);
                val4 = nir_bcsel(&b, nir_ior(&b, u8, u16), unorm, val4);
                b.fp_math_ctrl = saved_fp;
            }
        }
        if (val_fp) {
            // Packed BGR uses the RGB storage conversion. Its sampled TIC swizzle applies only to fetches.
            nir_def *swap_rb = nir_ine_imm(&b, nir_iand_imm(&b, texture_handle, NV_TEXTURE_HANDLE_SWAP_STORE_RB), 0);
            val4 = nir_bcsel(&b,
                             swap_rb,
                             nir_vec4(&b,
                                      nir_channel(&b, val4, 2),
                                      nir_channel(&b, val4, 1),
                                      nir_channel(&b, val4, 0),
                                      nir_channel(&b, val4, 3)),
                             val4);
        }
        nir_bindless_image_store(
            &b, tex_h, coord, zero, val4, zero, dim, is_array, format, static_cast<gl_access_qualifier>(0), type);
        return;
    }

    if (is_get_dim) {
        nir_tex_instr *txq = nir_tex_instr_create(nir, is_levels || is_samples ? 1 : 2);
        txq->op = is_levels ? nir_texop_query_levels : (is_samples ? nir_texop_texture_samples : nir_texop_txs);
        txq->sampler_dim = dim;
        txq->is_array = is_array;
        txq->dest_type = nir_type_uint32;
        txq->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
        if (!is_levels && !is_samples) {
            nir_def *lod = in.level == kInvalidId ? nir_imm_int(&b, 0) : get_val(in.level);
            txq->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
        }
        const unsigned out_c = nir_tex_instr_dest_size(txq);
        nir_def_init(&txq->instr, &txq->def, out_c, 32);
        nir_builder_instr_insert(&b, &txq->instr);
        unsigned ch = 0;
        if (tc.op == AirTexCallOp::Height)
            ch = 1;
        else if (tc.op == AirTexCallOp::Depth)
            ch = 2;
        else if (tc.op == AirTexCallOp::ArraySize)
            ch = out_c - 1;
        nir_def *res = (out_c == 1) ? &txq->def : nir_channel(&b, &txq->def, ch);
        bind_val(inst.result_val, res);
        return;
    }

    if (is_lod) {
        if (ep.stage != NVAIR_STAGE_FRAGMENT) {
            bind_val(inst.result_val, make_zero_def(&b, mod, inst.type_id));
            return;
        }
        nir_def *samp_h = coerce_bits(&b, get_val(args[2]), 32, false);
        nir_def *coord = get_val(in.coord);
        nir_tex_instr *lod_tx = nir_tex_instr_create(nir, 3);
        lod_tx->op = nir_texop_lod;
        lod_tx->sampler_dim = dim;
        lod_tx->is_array = is_array;
        lod_tx->coord_components = axes;
        lod_tx->dest_type = nir_type_float32;
        lod_tx->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
        lod_tx->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h);
        lod_tx->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
        nir_def_init(&lod_tx->instr, &lod_tx->def, 2, 32);
        nir_builder_instr_insert(&b, &lod_tx->instr);

        nir_def *out_lod = &lod_tx->def;
        if (value_num_components(mod, inst.type_id) == 1)
            out_lod = nir_channel(&b, out_lod, cname.starts_with("air.calculate_unclamped_lod_") ? 1 : 0);
        bind_val(inst.result_val, out_lod);
        return;
    }

    auto is_known_zero_float = [&](uint32_t vid) -> bool {
        const AirValue *ov = get_value(mod, &fn, vid);
        if (!ov) {
            return true;
        }
        if (ov->kind == ValueKind::ConstNull || ov->kind == ValueKind::ConstUndef) {
            return true;
        }
        if (ov->kind == ValueKind::ConstFloat) {
            return (ov->float_bits & 0x7FFFFFFFFFFFFFFFULL) == 0ULL;
        }
        if (ov->kind == ValueKind::ConstInt) {
            return ov->int_val == 0ULL;
        }
        return false;
    };

    auto is_known_zero_int = [&](uint32_t vid) -> bool {
        const AirValue *ov = get_value(mod, &fn, vid);
        if (!ov) {
            return true;
        }
        if (ov->kind == ValueKind::ConstNull || ov->kind == ValueKind::ConstUndef) {
            return true;
        }
        if (ov->kind == ValueKind::ConstInt) {
            return ov->int_val == 0;
        }
        if (ov->kind == ValueKind::ConstData) {
            for (uint64_t e : ov->data_elems) {
                if (e != 0)
                    return false;
            }
            return true;
        }
        if (ov->kind == ValueKind::ConstAggregate) {
            for (uint32_t eid : ov->elements) {
                const AirValue *ev = get_value(mod, &fn, eid);
                if (!ev)
                    continue;
                if (ev->kind == ValueKind::ConstNull || ev->kind == ValueKind::ConstUndef)
                    continue;
                if (ev->kind == ValueKind::ConstInt && ev->int_val == 0)
                    continue;
                return false;
            }
            return true;
        }
        return false;
    };

    nir_def *samp_h = is_read ? nullptr : coerce_bits(&b, get_val(args[2]), 32, false);
    nir_def *coord = get_val(in.coord);
    nir_def *lod = in.level == kInvalidId ? nullptr : get_val(in.level);
    nir_def *bias = in.bias == kInvalidId || is_known_zero_float(in.bias) ? nullptr : get_val(in.bias);
    nir_def *min_lod = in.minimum == kInvalidId || is_known_zero_float(in.minimum) ? nullptr : get_val(in.minimum);
    nir_def *ddx = is_grad ? get_val(in.dx) : nullptr;
    nir_def *ddy = is_grad ? get_val(in.dy) : nullptr;
    nir_def *comparator = is_shadow ? get_val(in.compare) : nullptr;
    nir_def *ms_idx = is_ms ? coerce_bits(&b, get_val(in.sample), 32, false) : nullptr;
    nir_def *offset = in.offset == kInvalidId || is_known_zero_int(in.offset) ? nullptr : get_val(in.offset);
    if (is_read) {
        coord = coerce_bits(&b, coord, 32, false);
        if (lod)
            lod = coerce_bits(&b, lod, 32, false);
        if (offset) {
            coord = nir_iadd(&b, coord, coerce_bits(&b, offset, 32, true));
            offset = nullptr;
        }
    }
    if (is_array) {
        nir_def *ch[4] {};
        for (unsigned c = 0; c < axes; ++c)
            ch[c] = nir_channel(&b, coord, c);
        ch[axes] = is_read ? layer() : nir_u2f32(&b, get_val(in.layer));
        coord = nir_vec(&b, ch, axes + 1);
    }

    bool tg4_offsets_all_const = true;
    int8_t tg4_const_offsets[4][2] {};
    nir_def *tg4_dyn_offsets[4] {};
    if (is_gather_offsets) {
        using Offsets = TextureOperands::Offsets;
        const size_t first = in.offsets_start;
        const uint32_t id = args[first];
        AggValue aggregate;
        if (in.offsets == Offsets::Aggregate) {
            aggregate = get_agg_val(id);
            if (aggregate.fields.size() != 4)
                return reject();
        }
        nir_def *packed = in.offsets == Offsets::Packed ? get_val(id) : nullptr;
        for (unsigned k = 0; k < 4; ++k) {
            nir_def *pair = nullptr;
            switch (in.offsets) {
            case Offsets::Aggregate:
                pair = aggregate.fields[k];
                break;
            case Offsets::Packed:
                pair = nir_vec2(&b, nir_channel(&b, packed, 2 * k), nir_channel(&b, packed, 2 * k + 1));
                break;
            case Offsets::Pairs:
                pair = get_val(args[first + k]);
                break;
            case Offsets::Scalars:
                pair = nir_vec2(&b, get_val(args[first + 2 * k]), get_val(args[first + 2 * k + 1]));
                break;
            case Offsets::None:
                return reject();
            }
            if (!pair || pair->num_components != 2 || pair->bit_size != 32)
                return reject();
            tg4_dyn_offsets[k] = pair;
            for (unsigned axis = 0; axis < 2; ++axis) {
                const auto lane = nir_scalar_resolved(pair, axis);
                if (!nir_scalar_is_const(lane)) {
                    tg4_offsets_all_const = false;
                    break;
                }
                const auto value = nir_scalar_as_int(lane);
                if (value < INT8_MIN || value > INT8_MAX) {
                    tg4_offsets_all_const = false;
                    break;
                }
                tg4_const_offsets[k][axis] = static_cast<int8_t>(value);
            }
        }
    }

    nir_texop tex_op = nir_texop_tex;
    if (is_read) {
        tex_op = is_ms ? nir_texop_txf_ms : nir_texop_txf;
    } else if (is_gather) {
        tex_op = nir_texop_tg4;
    } else if (is_grad) {
        tex_op = nir_texop_txd;
    } else if (lod || ep.stage != NVAIR_STAGE_FRAGMENT) {
        tex_op = nir_texop_txl;
        if (!lod) {
            lod = bias ? bias : nir_imm_float(&b, 0.0f);
        }
        if (min_lod) {
            lod = nir_fmax(&b, lod, min_lod);
            min_lod = nullptr;
        }
    } else if (bias) {
        tex_op = nir_texop_txb;
    } else {
        tex_op = nir_texop_tex;
    }

    std::vector<nir_tex_src> srcs;
    srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h));
    if (samp_h) {
        srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h));
    }
    srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_coord, coord));
    if (offset) {
        srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_offset, offset));
    }
    if (is_shadow && comparator) {
        srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_comparator, comparator));
    }
    if (tex_op == nir_texop_txf_ms && ms_idx) {
        srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_ms_index, ms_idx));
    } else if (tex_op == nir_texop_txf && dim != GLSL_SAMPLER_DIM_BUF) {
        srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_lod, lod ? lod : nir_imm_int(&b, 0)));
    } else if (tex_op == nir_texop_txl) {
        srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_lod, lod ? lod : nir_imm_float(&b, 0.0f)));
    } else if (tex_op == nir_texop_txb) {
        srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_bias, bias));
        if (min_lod) {
            srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_min_lod, min_lod));
        }
    } else if (tex_op == nir_texop_tex) {
        if (min_lod) {
            srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_min_lod, min_lod));
        }
    } else if (tex_op == nir_texop_txd) {
        srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_ddx, ddx));
        srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_ddy, ddy));
        if (min_lod)
            srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_min_lod, min_lod));
    }

    nir_def *tex_result = nullptr;
    if (tex_op == nir_texop_tg4 && is_gather_offsets && !tg4_offsets_all_const) {
        nir_def *ch[4] {};
        for (unsigned k = 0u; k < 4u; ++k) {
            nir_tex_instr *tg = nir_tex_instr_create(nir, static_cast<unsigned>(srcs.size() + 1u));
            tg->op = nir_texop_tg4;
            tg->sampler_dim = dim;
            tg->is_array = is_array;
            tg->is_shadow = is_shadow && (comparator != nullptr);
            tg->component = !tg->is_shadow ? in.component : 0u;
            tg->coord_components = coord->num_components;
            tg->dest_type = dst_fp ? nir_type_float32 : nir_type_uint32;
            for (size_t i = 0; i < srcs.size(); ++i) {
                tg->src[i] = srcs[i];
            }
            tg->src[srcs.size()] = nir_tex_src_for_ssa(nir_tex_src_offset, tg4_dyn_offsets[k]);
            nir_def_init(&tg->instr, &tg->def, 4u, 32u);
            nir_builder_instr_insert(&b, &tg->instr);
            ch[k] = nir_channel(&b, &tg->def, 3u);
        }
        tex_result = nir_vec(&b, ch, 4u);
    } else {
        nir_tex_instr *tex = nir_tex_instr_create(nir, static_cast<unsigned>(srcs.size()));
        tex->op = tex_op;
        tex->sampler_dim = dim;
        tex->is_array = is_array;
        tex->is_shadow = is_shadow;
        tex->is_new_style_shadow = is_sample_cmp;
        tex->component = (tex_op == nir_texop_tg4 && !tex->is_shadow) ? in.component : 0u;
        if (tex_op == nir_texop_tg4 && is_gather_offsets && tg4_offsets_all_const) {
            std::memcpy(tex->tg4_offsets, tg4_const_offsets, sizeof(tex->tg4_offsets));
        }
        tex->coord_components = coord->num_components;
        tex->dest_type = dst_fp ? nir_type_float32 : nir_type_uint32;
        for (size_t i = 0; i < srcs.size(); ++i) {
            tex->src[i] = srcs[i];
        }
        const unsigned tex_out_comps = (tex->is_shadow && tex->op != nir_texop_tg4) ? 1u : 4u;
        nir_def_init(&tex->instr, &tex->def, tex_out_comps, 32);
        nir_builder_instr_insert(&b, &tex->instr);
        tex_result = &tex->def;
    }

    bind_texel(tex_result);
}

}
