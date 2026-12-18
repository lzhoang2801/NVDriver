//
// air_lower_texture.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_to_nir_internal.hpp"

namespace nvair {

static bool starts_with(const std::string &s, const char *prefix) {
    const size_t n = std::strlen(prefix);
    return s.size() >= n && s.compare(0, n, prefix) == 0;
}

static bool has_air_token(const std::string &s, const char *tok) {
    const size_t tlen = std::strlen(tok);
    size_t pos = 0;
    while ((pos = s.find(tok, pos)) != std::string::npos) {
        const bool left_ok = (pos == 0) || s[pos - 1] == '_' || s[pos - 1] == '.';
        const size_t end = pos + tlen;
        const bool right_ok = (end == s.size()) || s[end] == '_' || s[end] == '.';
        if (left_ok && right_ok) {
            return true;
        }
        pos += 1;
    }
    return false;
}

bool parse_air_texture_call(const std::string &cname, AirTexCallInfo &out) {
    out = AirTexCallInfo {};
    if (!starts_with(cname, "air.")) {
        return false;
    }

    if (starts_with(cname, "air.sample_compare_")) {
        out.op = AirTexCallOp::SampleCompare;
    } else if (starts_with(cname, "air.sample_texture_") || starts_with(cname, "air.sample_depth_")) {
        out.op = AirTexCallOp::Sample;
    } else if (starts_with(cname, "air.gather_compare_offsets_")) {
        out.op = AirTexCallOp::GatherCompareOffsets;
    } else if (starts_with(cname, "air.gather_compare_")) {
        out.op = AirTexCallOp::GatherCompare;
    } else if (starts_with(cname, "air.gather_offsets_")) {
        out.op = AirTexCallOp::GatherOffsets;
    } else if (starts_with(cname, "air.gather_texture_") ||
               starts_with(cname, "air.gather_depth_") ||
               starts_with(cname, "air.gather_")) {
        out.op = AirTexCallOp::Gather;
    } else if (starts_with(cname, "air.read_texture_") || starts_with(cname, "air.read_depth_")) {
        out.op = AirTexCallOp::Read;
    } else if (starts_with(cname, "air.write_texture_")) {
        out.op = AirTexCallOp::Write;
    } else if (starts_with(cname, "air.calculate_clamped_lod_") ||
               starts_with(cname, "air.calculate_unclamped_lod_") ||
               starts_with(cname, "air.compute_lod_")) {
        out.op = AirTexCallOp::QueryLod;
    } else if (starts_with(cname, "air.get_width") ||
               starts_with(cname, "air.get_height") ||
               starts_with(cname, "air.get_depth") ||
               starts_with(cname, "air.get_array_size") ||
               starts_with(cname, "air.get_num_mip_levels") ||
               starts_with(cname, "air.get_num_samples")) {
        out.op = AirTexCallOp::QueryDim;
    } else {
        return false;
    }

    out.is_depth = has_air_token(cname, "depth") && out.op != AirTexCallOp::QueryDim;
    out.is_grad = has_air_token(cname, "grad");
    out.is_array = has_air_token(cname, "array");
    out.is_ms = has_air_token(cname, "ms");

    // Match buffer textures (including texture_buffer_1d) before 1D textures.
    if (has_air_token(cname, "buffer")) {
        out.dim = GLSL_SAMPLER_DIM_BUF;
    } else if (out.is_ms) {
        out.dim = GLSL_SAMPLER_DIM_MS;
    } else if (has_air_token(cname, "cube")) {
        out.dim = GLSL_SAMPLER_DIM_CUBE;
    } else if (has_air_token(cname, "3d")) {
        out.dim = GLSL_SAMPLER_DIM_3D;
    } else if (has_air_token(cname, "1d")) {
        out.dim = GLSL_SAMPLER_DIM_1D;
    } else {
        out.dim = GLSL_SAMPLER_DIM_2D;
    }
    return true;
}

void AirToNirConverter::lower_texture_call(const AirInst &inst, const std::string &cname, const AirTexCallInfo &tc) {
    const bool is_sample_cmp = (tc.op == AirTexCallOp::SampleCompare);
    const bool is_gather_cmp = (tc.op == AirTexCallOp::GatherCompare || tc.op == AirTexCallOp::GatherCompareOffsets);
    const bool is_gather_offsets =
        (tc.op == AirTexCallOp::GatherOffsets || tc.op == AirTexCallOp::GatherCompareOffsets);
    const bool is_lod = (tc.op == AirTexCallOp::QueryLod);
    const bool is_sample = (tc.op == AirTexCallOp::Sample || is_sample_cmp);
    const bool is_read = (tc.op == AirTexCallOp::Read);
    const bool is_write = (tc.op == AirTexCallOp::Write);
    const bool is_gather = (tc.op == AirTexCallOp::Gather || tc.op == AirTexCallOp::GatherOffsets || is_gather_cmp);
    const bool is_depth_tex = tc.is_depth;
    const bool is_grad = tc.is_grad;
    const bool is_shadow = is_sample_cmp || is_gather_cmp;
    const bool is_get_dim = (tc.op == AirTexCallOp::QueryDim);

    const enum glsl_sampler_dim dim = tc.dim;
    const bool is_array = tc.is_array;
    const bool is_ms = tc.is_ms;

    nir_def *texture_handle = inst.operands.size() >= 2
                                  ? resize_vec(&b, coerce_bits(&b, get_val(inst.operands[1]), 32, false), 1)
                                  : nir_imm_int(&b, 0);
    nir_def *tex_h = nir_iand_imm(&b, texture_handle, NV_TEXTURE_HANDLE_TIC_MASK);
    if (is_write && inst.operands.size() >= 4) {
        nir_def *coord = coerce_bits(&b, get_val(inst.operands[2]), 32, false);
        uint32_t val_vid = inst.operands[3];
        nir_def *val = get_val(val_vid);
        size_t lod_op = 4u;
        if (dim == GLSL_SAMPLER_DIM_CUBE && is_array && inst.operands.size() >= 6) {
            nir_def *face = resize_vec(&b, coerce_bits(&b, get_val(inst.operands[3]), 32, false), 1);
            nir_def *arr = resize_vec(&b, coerce_bits(&b, get_val(inst.operands[4]), 32, false), 1);
            nir_def *layer = nir_iadd(&b, nir_imul_imm(&b, arr, 6), face);
            val_vid = inst.operands[5];
            val = get_val(val_vid);
            lod_op = 6u;
            nir_def *c[4] {
                nir_channel(&b, coord, 0),
                coord->num_components > 1 ? nir_channel(&b, coord, 1) : nir_imm_int(&b, 0),
                layer,
                nir_imm_int(&b, 0),
            };
            coord = nir_vec(&b, c, 4);
        } else if (dim == GLSL_SAMPLER_DIM_CUBE && !is_array && inst.operands.size() >= 5) {
            nir_def *face = resize_vec(&b, coerce_bits(&b, get_val(inst.operands[3]), 32, false), 1);
            val_vid = inst.operands[4];
            val = get_val(val_vid);
            lod_op = 5u;
            nir_def *c[4] {
                nir_channel(&b, coord, 0),
                coord->num_components > 1 ? nir_channel(&b, coord, 1) : nir_imm_int(&b, 0),
                face,
                nir_imm_int(&b, 0),
            };
            coord = nir_vec(&b, c, 4);
        } else if (is_array && inst.operands.size() >= 5) {
            nir_def *slice = resize_vec(&b, coerce_bits(&b, get_val(inst.operands[3]), 32, false), 1);
            val_vid = inst.operands[4];
            val = get_val(val_vid);
            lod_op = 5u;
            nir_def *c[4] {
                nir_channel(&b, coord, 0),
                coord->num_components > 1 ? nir_channel(&b, coord, 1) : slice,
                coord->num_components > 1 ? slice : nir_imm_int(&b, 0),
                nir_imm_int(&b, 0),
            };
            coord = nir_vec(&b, c, 4);
        } else {
            coord = nir_pad_vector_imm_int(&b, coord, 0, 4);
        }
        const AirValue *vv = get_value(mod, &fn, val_vid);
        const bool val_fp = (vv && is_float_type(mod, vv->type_id)) ||
                            (cname.find(".f.") != std::string::npos) ||
                            (cname.find("f16") != std::string::npos) ||
                            (cname.find("f32") != std::string::npos);
        const bool val_signed = !val_fp && (cname.find(".s.") != std::string::npos ||
                                            cname.find("i32") != std::string::npos ||
                                            cname.find("i16") != std::string::npos ||
                                            cname.find("i8") != std::string::npos);
        if (val->bit_size != 32) {
            val = val_fp ? nir_f2f32(&b, val) : coerce_bits(&b, val, 32, val_signed);
        }
        nir_def *lod = nir_imm_int(&b, 0);
        if (dim != GLSL_SAMPLER_DIM_BUF && lod_op + 1u < inst.operands.size()) {
            lod = resize_vec(&b, coerce_bits(&b, get_val(inst.operands[lod_op]), 32, false), 1);
        }
        nir_def *val4 = resize_vec(&b, val, 4);
        if (opts && opts->opencl_mode) {
            uint8_t fmt_code = NVAIR_CL_IMG_FMT_GENERIC;
            if (auto hit = handle_tex_slot.find(inst.operands[1]); hit != handle_tex_slot.end() && hit->second < 16u) {
                refl.opencl_write_img_mask |= static_cast<uint16_t>(1u << hit->second);
                fmt_code = static_cast<uint8_t>((opts->opencl_write_fmt_bits >> (hit->second * 4u)) & 0xfu);
            }
            if (fmt_code == NVAIR_CL_IMG_FMT_PASSTHROUGH || !val_fp) {
                if (fmt_code == NVAIR_CL_IMG_FMT_GENERIC) {
                    constexpr uint32_t clRA = 0x10b3;
                    nir_def *order = opencl_channel(inst.operands[1], true);
                    constexpr unsigned raChannels[] {0, 3, 2, 1};
                    val4 = nir_bcsel(&b, nir_ieq_imm(&b, order, clRA), nir_swizzle(&b, val4, raChannels, 4), val4);
                }
            } else if (fmt_code == NVAIR_CL_IMG_FMT_UNORM8 || fmt_code == NVAIR_CL_IMG_FMT_UNORM16) {
                const float scale_v = (fmt_code == NVAIR_CL_IMG_FMT_UNORM8) ? 255.0f : 65535.0f;
                const uint32_t saved_fp = b.fp_math_ctrl;
                b.fp_math_ctrl = nir_fp_no_fast_math;
                nir_def *code = nir_fround_even(&b, nir_fmul_imm(&b, nir_fsat(&b, val4), scale_v));
                // A quarter step stays inside the same code for both truncating and nearest UNORM stores.
                val4 = nir_fsat(&b, nir_fmul_imm(&b, nir_fadd_imm(&b, code, 0.25f), 1.0f / scale_v));
                b.fp_math_ctrl = saved_fp;
            } else if (fmt_code == NVAIR_CL_IMG_FMT_HALF) {
                const uint32_t saved_fp = b.fp_math_ctrl;
                b.fp_math_ctrl = nir_fp_no_fast_math;
                val4 = nir_f2f32(&b, nir_f2f16_rtne(&b, val4));
                b.fp_math_ctrl = saved_fp;
            } else {
                constexpr uint32_t clRA = 0x10b3, clUNorm8 = 0x10d2, clUNorm16 = 0x10d3, clHalf = 0x10dd;
                nir_def *order = opencl_channel(inst.operands[1], true);
                // The formatted store applies the view permutation, except for RA backed by RG.
                constexpr unsigned raChannels[] {0, 3, 2, 1};
                nir_def *ra = nir_swizzle(&b, val4, raChannels, 4);
                val4 = nir_bcsel(&b, nir_ieq_imm(&b, order, clRA), ra, val4);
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
            // Packed BGR uses the RGB storage conversion; its sampled TIC swizzle applies only to fetches.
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
        nir_intrinsic_instr *st = nir_intrinsic_instr_create(b.shader, nir_intrinsic_bindless_image_store);
        st->num_components = 4;
        st->src[0] = nir_src_for_ssa(tex_h);
        st->src[1] = nir_src_for_ssa(coord);
        st->src[2] = nir_src_for_ssa(nir_imm_int(&b, 0));
        st->src[3] = nir_src_for_ssa(val4);
        st->src[4] = nir_src_for_ssa(lod);
        nir_intrinsic_set_image_dim(st, dim);
        nir_intrinsic_set_image_array(st, is_array);
        nir_intrinsic_set_format(st,
                                 val_fp ? PIPE_FORMAT_R32G32B32A32_FLOAT
                                        : (val_signed ? PIPE_FORMAT_R32G32B32A32_SINT : PIPE_FORMAT_R32G32B32A32_UINT));
        nir_builder_instr_insert(&b, &st->instr);
        return;
    }

    if (is_get_dim && inst.operands.size() >= 2) {
        const bool is_levels = cname.find("num_mip_levels") != std::string::npos;
        const bool is_samples = cname.find("num_samples") != std::string::npos;
        nir_tex_instr *txq = nir_tex_instr_create(nir, is_levels || is_samples ? 1 : 2);
        txq->op = is_levels ? nir_texop_query_levels : (is_samples ? nir_texop_texture_samples : nir_texop_txs);
        txq->sampler_dim = dim;
        txq->is_array = is_array;
        txq->dest_type = nir_type_uint32;
        txq->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
        if (!is_levels && !is_samples) {
            nir_def *lod = (inst.operands.size() >= 3) ? coerce_bits(&b, get_val(inst.operands[2]), 32, false)
                                                       : nir_imm_int(&b, 0);
            txq->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
        }
        const unsigned out_c = nir_tex_instr_dest_size(txq);
        nir_def_init(&txq->instr, &txq->def, out_c, 32);
        nir_builder_instr_insert(&b, &txq->instr);
        unsigned ch = 0;
        if (cname.find("height") != std::string::npos)
            ch = 1;
        else if (cname.find("depth") != std::string::npos || cname.find("array_size") != std::string::npos)
            ch = 2;
        if (ch >= out_c)
            ch = out_c - 1;
        nir_def *res = (out_c == 1) ? &txq->def : nir_channel(&b, &txq->def, ch);
        bind_val(inst.result_val, coerce_bits(&b, res, scalar_bit_size(mod, inst.type_id), false));
        return;
    }

    if (is_lod && inst.operands.size() >= 4) {
        const unsigned lod_dst_comps = value_num_components(mod, inst.type_id);
        const unsigned lod_dst_bits = scalar_bit_size(mod, inst.type_id);
        if (ep.stage != NVAIR_STAGE_FRAGMENT) {
            bind_val(inst.result_val, make_zero_def(&b, mod, inst.type_id));
            return;
        }
        unsigned lod_coord_comps = 2u;
        if (dim == GLSL_SAMPLER_DIM_1D || dim == GLSL_SAMPLER_DIM_BUF)
            lod_coord_comps = 1u;
        else if (dim == GLSL_SAMPLER_DIM_3D || dim == GLSL_SAMPLER_DIM_CUBE)
            lod_coord_comps = 3u;

        nir_def *samp_h = resize_vec(&b, coerce_bits(&b, get_val(inst.operands[2]), 32, false), 1);
        nir_def *coord = get_val(inst.operands[3]);
        if (coord->bit_size != 32u) {
            coord = nir_f2f32(&b, coord);
        }
        coord = resize_vec(&b, coord, lod_coord_comps);

        nir_tex_instr *lod_tx = nir_tex_instr_create(nir, 3);
        lod_tx->op = nir_texop_lod;
        lod_tx->sampler_dim = dim;
        lod_tx->is_array = is_array;
        lod_tx->coord_components = lod_coord_comps;
        lod_tx->dest_type = nir_type_float32;
        lod_tx->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
        lod_tx->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h);
        lod_tx->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
        nir_def_init(&lod_tx->instr, &lod_tx->def, 2, 32);
        nir_builder_instr_insert(&b, &lod_tx->instr);

        nir_def *out_lod = nullptr;
        if (lod_dst_comps >= 2u) {
            out_lod = resize_vec(&b, &lod_tx->def, lod_dst_comps);
        } else if (cname.find("unclamped") != std::string::npos) {
            out_lod = nir_channel(&b, &lod_tx->def, 1);
        } else {
            out_lod = nir_channel(&b, &lod_tx->def, 0);
        }
        if (lod_dst_bits != 32u) {
            out_lod = nir_f2fN(&b, out_lod, lod_dst_bits);
        }
        bind_val(inst.result_val, out_lod);
        return;
    }

    // Sample / Read / Gather
    uint32_t texel_ty = inst.type_id;
    bool returns_sparse_struct = false;
    if (inst.type_id < mod.types.size() &&
        mod.types[inst.type_id].kind == TypeKind::Struct &&
        !mod.types[inst.type_id].fields.empty()) {
        returns_sparse_struct = true;
        texel_ty = mod.types[inst.type_id].fields[0];
    }
    const unsigned dst_comps = value_num_components(mod, texel_ty);
    const unsigned dst_bits = scalar_bit_size(mod, texel_ty);
    const bool dst_fp = is_float_type(mod, texel_ty);

    nir_def *samp_h = nullptr;
    nir_def *coord = nullptr;
    nir_def *slice = nullptr;
    nir_def *lod = nullptr;
    nir_def *bias = nullptr;
    nir_def *min_lod = nullptr;
    nir_def *ddx = nullptr;
    nir_def *ddy = nullptr;
    nir_def *comparator = nullptr;
    nir_def *ms_idx = nullptr;
    nir_def *offset = nullptr;
    bool explicit_lod = false;
    unsigned gather_comp = 0u;
    bool has_tg4_offsets = false;
    bool tg4_offsets_all_const = false;
    int8_t tg4_const_offsets[4][2] {};
    nir_def *tg4_dyn_offsets[4] {};

    unsigned base_coord_comps = 2;
    if (dim == GLSL_SAMPLER_DIM_1D || dim == GLSL_SAMPLER_DIM_BUF)
        base_coord_comps = 1;
    else if (dim == GLSL_SAMPLER_DIM_3D || dim == GLSL_SAMPLER_DIM_CUBE)
        base_coord_comps = 3;
    const unsigned total_coord_comps = base_coord_comps + (is_array ? 1u : 0u);

    auto is_ptr_operand = [&](uint32_t vid) -> bool {
        const AirValue *ov = get_value(mod, &fn, vid);
        if (!ov || ov->type_id >= mod.types.size()) {
            return false;
        }
        const TypeKind k = mod.types[ov->type_id].kind;
        return k == TypeKind::Pointer || k == TypeKind::OpaquePointer;
    };

    auto is_int_offset_operand = [&](uint32_t vid) -> bool {
        const AirValue *ov = get_value(mod, &fn, vid);
        if (!ov || ov->type_id >= mod.types.size()) {
            return false;
        }
        const AirType &t = mod.types[ov->type_id];
        if (base_coord_comps == 1u) {
            return t.kind == TypeKind::Integer && t.bit_width > 1u;
        }
        return t.kind == TypeKind::Vector &&
               t.elem_type < mod.types.size() &&
               mod.types[t.elem_type].kind == TypeKind::Integer;
    };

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

    auto parse_optional_offset = [&](size_t &next_arg) {
        // Cube / cube-array sample intrinsics never take an integer texel offset; only consume
        // a leading i1 flag if it is actually followed by an integer offset operand (otherwise
        // it is is_lvl preceding the float lod/bias operand).
        if (dim == GLSL_SAMPLER_DIM_CUBE) {
            return;
        }
        if (next_arg + 1u < inst.operands.size()) {
            const AirValue *flag0 = get_value(mod, &fn, inst.operands[next_arg]);
            if (flag0 &&
                flag0->type_id < mod.types.size() &&
                mod.types[flag0->type_id].kind == TypeKind::Integer &&
                mod.types[flag0->type_id].bit_width == 1 &&
                is_int_offset_operand(inst.operands[next_arg + 1u])) {
                ++next_arg;
            }
        }
        if (next_arg < inst.operands.size() && is_int_offset_operand(inst.operands[next_arg])) {
            if (!is_known_zero_int(inst.operands[next_arg])) {
                offset = resize_vec(&b, coerce_bits(&b, get_val(inst.operands[next_arg]), 32, true), base_coord_comps);
            }
            ++next_arg;
        }
    };

    auto get_f32_scalar = [&](uint32_t vid) -> nir_def * {
        nir_def *v = get_val(vid);
        if (v->bit_size != 32u) {
            v = is_bfloat_type(get_value(mod, &fn, vid) ? get_value(mod, &fn, vid)->type_id : kInvalidId)
                    ? bf16_to_f32(v)
                    : nir_f2f32(&b, v);
        }
        return resize_vec(&b, v, 1);
    };

    auto try_extract_const_i32 = [&](uint32_t vid, int32_t &out_val) -> bool {
        const AirValue *ov = get_value(mod, &fn, vid);
        if (!ov) {
            return false;
        }
        if (ov->kind == ValueKind::ConstNull || ov->kind == ValueKind::ConstUndef) {
            out_val = 0;
            return true;
        }
        if (ov->kind == ValueKind::ConstInt) {
            out_val = static_cast<int32_t>(ov->int_val);
            return true;
        }
        return false;
    };

    auto try_extract_const_ivec2 = [&](uint32_t vid, int32_t &out_x, int32_t &out_y) -> bool {
        const AirValue *ov = get_value(mod, &fn, vid);
        if (!ov) {
            return false;
        }
        if (ov->kind == ValueKind::ConstNull || ov->kind == ValueKind::ConstUndef) {
            out_x = 0;
            out_y = 0;
            return true;
        }
        if (ov->kind == ValueKind::ConstData && ov->data_elems.size() >= 2u) {
            out_x = static_cast<int32_t>(ov->data_elems[0]);
            out_y = static_cast<int32_t>(ov->data_elems[1]);
            return true;
        }
        if (ov->kind == ValueKind::ConstAggregate && ov->elements.size() >= 2u) {
            return try_extract_const_i32(ov->elements[0], out_x) && try_extract_const_i32(ov->elements[1], out_y);
        }
        return false;
    };

    auto try_extract_nir_const_ivec2 = [&](nir_def *d, int32_t &out_x, int32_t &out_y) -> bool {
        if (!d || d->num_components < 2u) {
            return false;
        }
        nir_instr *ins = nir_def_instr(d);
        if (ins->type != nir_instr_type_load_const) {
            return false;
        }
        nir_load_const_instr *lc = nir_instr_as_load_const(ins);
        out_x = static_cast<int32_t>(nir_const_value_as_int(lc->value[0], d->bit_size));
        out_y = static_cast<int32_t>(nir_const_value_as_int(lc->value[1], d->bit_size));
        return true;
    };

    auto is_scalar_nonbool_int = [&](uint32_t vid) -> bool {
        const AirValue *ov = get_value(mod, &fn, vid);
        if (!ov || ov->type_id >= mod.types.size()) {
            return false;
        }
        const AirType &t = mod.types[ov->type_id];
        return t.kind == TypeKind::Integer && t.bit_width > 1u;
    };

    auto parse_gather_four_offsets = [&](size_t &next_arg) {
        if (next_arg < inst.operands.size()) {
            const AirValue *flag0 = get_value(mod, &fn, inst.operands[next_arg]);
            if (flag0 &&
                flag0->type_id < mod.types.size() &&
                mod.types[flag0->type_id].kind == TypeKind::Integer &&
                mod.types[flag0->type_id].bit_width == 1u) {
                ++next_arg;
            }
        }
        if (next_arg >= inst.operands.size()) {
            return;
        }

        auto record_pair =
            [&](unsigned idx, nir_def *dyn_v, bool is_c, int32_t cx, int32_t cy, bool &all_c, bool &any_nz) {
                if (!is_c && dyn_v) {
                    is_c = try_extract_nir_const_ivec2(dyn_v, cx, cy);
                }
                if (is_c && cx >= -128 && cx <= 127 && cy >= -128 && cy <= 127) {
                    tg4_const_offsets[idx][0] = static_cast<int8_t>(cx);
                    tg4_const_offsets[idx][1] = static_cast<int8_t>(cy);
                    if (cx != 0 || cy != 0) {
                        any_nz = true;
                    }
                } else {
                    all_c = false;
                    any_nz = true;
                }
                tg4_dyn_offsets[idx] = dyn_v ? dyn_v : nir_imm_ivec2(&b, cx, cy);
            };

        const uint32_t first_vid = inst.operands[next_arg];
        const AirValue *fv = get_value(mod, &fn, first_vid);
        if (fv && fv->type_id < mod.types.size()) {
            const AirType &ft = mod.types[fv->type_id];
            if (is_aggregate_type(mod, fv->type_id) && agg_leaf_count(mod, fv->type_id) == 4u) {
                bool all_c = true;
                bool any_nz = false;
                AggValue av = get_agg_val(first_vid);
                for (unsigned k = 0u; k < 4u; ++k) {
                    int32_t cx = 0, cy = 0;
                    bool is_c = false;
                    if (fv->kind == ValueKind::ConstNull || fv->kind == ValueKind::ConstUndef) {
                        is_c = true;
                    } else if (fv->kind == ValueKind::ConstAggregate && k < fv->elements.size()) {
                        is_c = try_extract_const_ivec2(fv->elements[k], cx, cy);
                    }
                    nir_def *dv = (k < av.fields.size() && av.fields[k])
                                      ? resize_vec(&b, coerce_bits(&b, av.fields[k], 32, true), 2)
                                      : nullptr;
                    record_pair(k, dv, is_c, cx, cy, all_c, any_nz);
                }
                ++next_arg;
                if (any_nz) {
                    has_tg4_offsets = true;
                    tg4_offsets_all_const = all_c;
                }
                return;
            }
            if (ft.kind == TypeKind::Vector &&
                ft.num_elems == 8u &&
                ft.elem_type < mod.types.size() &&
                mod.types[ft.elem_type].kind == TypeKind::Integer) {
                bool all_c = true;
                bool any_nz = false;
                nir_def *v8 = coerce_bits(&b, get_val(first_vid), 32, true);
                for (unsigned k = 0u; k < 4u; ++k) {
                    int32_t cx = 0, cy = 0;
                    bool is_c = false;
                    if (fv->kind == ValueKind::ConstNull || fv->kind == ValueKind::ConstUndef) {
                        is_c = true;
                    } else if (fv->kind == ValueKind::ConstData && fv->data_elems.size() >= 8u) {
                        cx = static_cast<int32_t>(fv->data_elems[k * 2u]);
                        cy = static_cast<int32_t>(fv->data_elems[k * 2u + 1u]);
                        is_c = true;
                    } else if (fv->kind == ValueKind::ConstAggregate && fv->elements.size() >= 8u) {
                        is_c = try_extract_const_i32(fv->elements[k * 2u], cx) &&
                               try_extract_const_i32(fv->elements[k * 2u + 1u], cy);
                    }
                    nir_def *dv = nir_vec2(&b, nir_channel(&b, v8, k * 2u), nir_channel(&b, v8, k * 2u + 1u));
                    record_pair(k, dv, is_c, cx, cy, all_c, any_nz);
                }
                ++next_arg;
                if (any_nz) {
                    has_tg4_offsets = true;
                    tg4_offsets_all_const = all_c;
                }
                return;
            }
        }

        if (next_arg + 3u < inst.operands.size() &&
            is_int_offset_operand(inst.operands[next_arg]) &&
            is_int_offset_operand(inst.operands[next_arg + 1u]) &&
            is_int_offset_operand(inst.operands[next_arg + 2u]) &&
            is_int_offset_operand(inst.operands[next_arg + 3u])) {
            bool all_c = true;
            bool any_nz = false;
            for (unsigned k = 0u; k < 4u; ++k) {
                const uint32_t ovid = inst.operands[next_arg + k];
                int32_t cx = 0, cy = 0;
                const bool is_c = try_extract_const_ivec2(ovid, cx, cy);
                nir_def *dv = is_c ? nullptr : resize_vec(&b, coerce_bits(&b, get_val(ovid), 32, true), 2);
                record_pair(k, dv, is_c, cx, cy, all_c, any_nz);
            }
            next_arg += 4u;
            if (any_nz) {
                has_tg4_offsets = true;
                tg4_offsets_all_const = all_c;
            }
            return;
        }

        if (next_arg + 7u < inst.operands.size()) {
            bool all_scalar_i = true;
            for (unsigned k = 0u; k < 8u; ++k) {
                if (!is_scalar_nonbool_int(inst.operands[next_arg + k])) {
                    all_scalar_i = false;
                    break;
                }
            }
            if (all_scalar_i) {
                bool all_c = true;
                bool any_nz = false;
                for (unsigned k = 0u; k < 4u; ++k) {
                    const uint32_t xvid = inst.operands[next_arg + k * 2u];
                    const uint32_t yvid = inst.operands[next_arg + k * 2u + 1u];
                    int32_t cx = 0, cy = 0;
                    const bool is_c = try_extract_const_i32(xvid, cx) && try_extract_const_i32(yvid, cy);
                    nir_def *dv = is_c ? nullptr
                                       : nir_vec2(&b,
                                                  resize_vec(&b, coerce_bits(&b, get_val(xvid), 32, true), 1),
                                                  resize_vec(&b, coerce_bits(&b, get_val(yvid), 32, true), 1));
                    record_pair(k, dv, is_c, cx, cy, all_c, any_nz);
                }
                next_arg += 8u;
                if (any_nz) {
                    has_tg4_offsets = true;
                    tg4_offsets_all_const = all_c;
                }
                return;
            }
        }

        parse_optional_offset(next_arg);
    };

    if (is_sample || is_gather) {
        if (inst.operands.size() >= 4) {
            samp_h = resize_vec(&b, coerce_bits(&b, get_val(inst.operands[2]), 32, false), 1);
            size_t next_arg = 3;
            // Depth and shadow AIR calls prepend an i32 compare/mode flag before float coord.
            if ((is_shadow || is_depth_tex) && next_arg < inst.operands.size()) {
                const AirValue *fv = get_value(mod, &fn, inst.operands[next_arg]);
                if (fv && fv->type_id < mod.types.size() && mod.types[fv->type_id].kind == TypeKind::Integer) {
                    ++next_arg;
                }
            }
            if (next_arg < inst.operands.size()) {
                coord = get_val(inst.operands[next_arg++]);
                if (coord->bit_size != 32) {
                    coord = nir_f2f32(&b, coord);
                }
            }
            if (is_array && next_arg < inst.operands.size()) {
                slice =
                    resize_vec(&b, nir_u2f32(&b, coerce_bits(&b, get_val(inst.operands[next_arg++]), 32, false)), 1);
            }
            if (is_shadow && next_arg < inst.operands.size()) {
                comparator = get_f32_scalar(inst.operands[next_arg++]);
            }
            if (is_grad) {
                if (next_arg + 1 < inst.operands.size()) {
                    ddx = get_val(inst.operands[next_arg++]);
                    ddy = get_val(inst.operands[next_arg++]);
                    if (ddx->bit_size != 32)
                        ddx = nir_f2f32(&b, ddx);
                    if (ddy->bit_size != 32)
                        ddy = nir_f2f32(&b, ddy);
                    ddx = resize_vec(&b, ddx, base_coord_comps);
                    ddy = resize_vec(&b, ddy, base_coord_comps);
                }
                if (next_arg < inst.operands.size()) {
                    const AirValue *mlv = get_value(mod, &fn, inst.operands[next_arg]);
                    if (mlv && is_float_type(mod, mlv->type_id)) {
                        if (!is_known_zero_float(inst.operands[next_arg])) {
                            min_lod = get_f32_scalar(inst.operands[next_arg]);
                        }
                        ++next_arg;
                    }
                }
                parse_optional_offset(next_arg);
            } else if (is_gather) {
                if (is_gather_offsets) {
                    parse_gather_four_offsets(next_arg);
                } else {
                    parse_optional_offset(next_arg);
                }
                if (!is_gather_cmp) {
                    while (next_arg < inst.operands.size()) {
                        const AirValue *cv = get_value(mod, &fn, inst.operands[next_arg]);
                        if (cv &&
                            cv->type_id < mod.types.size() &&
                            mod.types[cv->type_id].kind == TypeKind::Integer &&
                            mod.types[cv->type_id].bit_width == 1u) {
                            ++next_arg;
                            continue;
                        }
                        if (cv && (cv->kind == ValueKind::ConstInt || cv->kind == ValueKind::ConstNull)) {
                            gather_comp =
                                (cv->kind == ValueKind::ConstInt) ? static_cast<unsigned>(cv->int_val & 3ULL) : 0u;
                        }
                        break;
                    }
                }
            } else {
                parse_optional_offset(next_arg);
                if (next_arg + 1 < inst.operands.size()) {
                    const AirValue *is_lvl_v = get_value(mod, &fn, inst.operands[next_arg]);
                    const bool is_i1_flag = is_lvl_v &&
                                            is_lvl_v->type_id < mod.types.size() &&
                                            mod.types[is_lvl_v->type_id].kind == TypeKind::Integer &&
                                            mod.types[is_lvl_v->type_id].bit_width == 1u;
                    if (is_i1_flag) {
                        const bool is_lvl = (is_lvl_v->kind == ValueKind::ConstInt && is_lvl_v->int_val != 0ULL);
                        const uint32_t lb_vid = inst.operands[next_arg + 1];
                        const AirValue *lb_v = get_value(mod, &fn, lb_vid);
                        if (lb_v && is_float_type(mod, lb_v->type_id)) {
                            if (is_lvl) {
                                lod = get_f32_scalar(lb_vid);
                                explicit_lod = true;
                            } else if (!is_known_zero_float(lb_vid)) {
                                bias = get_f32_scalar(lb_vid);
                            }
                        }
                        next_arg += 2;
                        if (next_arg < inst.operands.size()) {
                            const AirValue *mlv = get_value(mod, &fn, inst.operands[next_arg]);
                            if (mlv &&
                                is_float_type(mod, mlv->type_id) &&
                                !is_known_zero_float(inst.operands[next_arg])) {
                                min_lod = get_f32_scalar(inst.operands[next_arg]);
                            }
                        }
                    }
                }
            }
        }
    }
    const bool read_cube_as_2d_array = (is_read && dim == GLSL_SAMPLER_DIM_CUBE);
    const enum glsl_sampler_dim effective_dim = read_cube_as_2d_array ? GLSL_SAMPLER_DIM_2D : dim;
    const bool effective_is_array = read_cube_as_2d_array ? true : is_array;
    if (is_read) {
        size_t next_arg = 2;
        // AIR 2.x passes ptr(as2) @air.get_read_sampler() before coord.
        if (next_arg < inst.operands.size() && is_ptr_operand(inst.operands[next_arg])) {
            ++next_arg;
        }
        if (next_arg < inst.operands.size()) {
            coord = coerce_bits(&b, get_val(inst.operands[next_arg++]), 32, false);
            if (read_cube_as_2d_array) {
                nir_def *face = (next_arg < inst.operands.size())
                                    ? resize_vec(&b, coerce_bits(&b, get_val(inst.operands[next_arg++]), 32, false), 1)
                                    : nir_imm_int(&b, 0);
                if (is_array && next_arg < inst.operands.size()) {
                    nir_def *arr = resize_vec(&b, coerce_bits(&b, get_val(inst.operands[next_arg++]), 32, false), 1);
                    slice = nir_iadd(&b, nir_imul_imm(&b, arr, 6), face);
                } else {
                    slice = face;
                }
            } else if (is_array && next_arg < inst.operands.size()) {
                slice = resize_vec(&b, coerce_bits(&b, get_val(inst.operands[next_arg++]), 32, false), 1);
            }
            if (is_ms && next_arg < inst.operands.size()) {
                ms_idx = resize_vec(&b, coerce_bits(&b, get_val(inst.operands[next_arg++]), 32, false), 1);
            } else if (dim != GLSL_SAMPLER_DIM_BUF) {
                // For 1D textures, scalar i32 lod is indistinguishable by type from a 1D int offset;
                // only consume an int offset when either coord is >= 2D or both offset and lod precede sparse.
                if ((base_coord_comps > 1u ? (next_arg + 1 < inst.operands.size())
                                           : (next_arg + 2 < inst.operands.size())) &&
                    is_int_offset_operand(inst.operands[next_arg])) {
                    if (!is_known_zero_int(inst.operands[next_arg])) {
                        const unsigned off_comps = read_cube_as_2d_array ? 2u : base_coord_comps;
                        nir_def *off_v =
                            resize_vec(&b, coerce_bits(&b, get_val(inst.operands[next_arg]), 32, true), off_comps);
                        coord = nir_iadd(&b, resize_vec(&b, coord, off_comps), off_v);
                    }
                    ++next_arg;
                }
                // Final trailing i32 operand is the sparse/mode flag; lod precedes it when present.
                if (next_arg + 1 < inst.operands.size()) {
                    lod = resize_vec(&b, coerce_bits(&b, get_val(inst.operands[next_arg++]), 32, false), 1);
                }
            }
        }
    }

    const unsigned eff_base_coord_comps = read_cube_as_2d_array ? 2u : base_coord_comps;
    const unsigned eff_total_coord_comps = eff_base_coord_comps + (effective_is_array ? 1u : 0u);
    if (!coord) {
        coord = nir_imm_zero(&b, eff_base_coord_comps, 32);
    }
    coord = resize_vec(&b, coord, eff_base_coord_comps);
    if (effective_is_array) {
        nir_def *ch[4] {};
        for (unsigned c = 0; c < eff_base_coord_comps && c < 3; ++c) {
            ch[c] = nir_channel(&b, coord, c);
        }
        ch[eff_base_coord_comps] = slice ? slice : nir_imm_int(&b, 0);
        coord = nir_vec(&b, ch, eff_total_coord_comps);
    }

    // NAK TXD handles <= 2D non-shadow gradients without min_lod; lower unsupported
    // gradient forms (3D/Cube, shadow compare, or min_lod clamp) to isotropic TXL via TXS.
    const bool use_hw_txd =
        is_grad && ddx && ddy && !is_shadow && !min_lod && base_coord_comps <= 2u && dim != GLSL_SAMPLER_DIM_CUBE;
    if (is_grad && !use_hw_txd && ddx && ddy) {
        nir_tex_instr *txs = nir_tex_instr_create(nir, 2);
        txs->op = nir_texop_txs;
        txs->sampler_dim = dim;
        txs->is_array = is_array;
        txs->dest_type = nir_type_uint32;
        txs->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
        txs->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
        const unsigned txs_c = nir_tex_instr_dest_size(txs);
        nir_def_init(&txs->instr, &txs->def, txs_c, 32);
        nir_builder_instr_insert(&b, &txs->instr);

        nir_def *dims_ch[3] {};
        for (unsigned c = 0; c < base_coord_comps; ++c) {
            const unsigned sc = (c < txs_c) ? c : 0u;
            nir_def *dc = (txs_c == 1u) ? &txs->def : nir_channel(&b, &txs->def, sc);
            dims_ch[c] = nir_u2f32(&b, nir_umax(&b, dc, nir_imm_int(&b, 1)));
        }
        nir_def *dims_f = (base_coord_comps == 1u) ? dims_ch[0] : nir_vec(&b, dims_ch, base_coord_comps);
        nir_def *sx = nir_fmul(&b, ddx, dims_f);
        nir_def *sy = nir_fmul(&b, ddy, dims_f);
        nir_def *rho2 = nir_fmax(&b, nir_fdot(&b, sx, sx), nir_fdot(&b, sy, sy));
        lod = nir_fmul_imm(&b, nir_flog2(&b, nir_fmax(&b, rho2, nir_imm_float(&b, 1e-12f))), 0.5);
        explicit_lod = true;
    }

    nir_texop tex_op = nir_texop_tex;
    if (is_read) {
        tex_op = is_ms ? nir_texop_txf_ms : nir_texop_txf;
    } else if (is_gather) {
        tex_op = nir_texop_tg4;
    } else if (use_hw_txd) {
        tex_op = nir_texop_txd;
    } else if (explicit_lod || ep.stage != NVAIR_STAGE_FRAGMENT) {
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
    }

    nir_def *tex_result = nullptr;
    if (tex_op == nir_texop_tg4 && has_tg4_offsets && !tg4_offsets_all_const) {
        nir_def *ch[4] {};
        for (unsigned k = 0u; k < 4u; ++k) {
            nir_tex_instr *tg = nir_tex_instr_create(nir, static_cast<unsigned>(srcs.size() + 1u));
            tg->op = nir_texop_tg4;
            tg->sampler_dim = dim;
            tg->is_array = is_array;
            tg->is_shadow = is_shadow && (comparator != nullptr);
            tg->component = !tg->is_shadow ? gather_comp : 0u;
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
        tex->sampler_dim = effective_dim;
        tex->is_array = effective_is_array;
        tex->is_shadow = is_shadow && (comparator != nullptr);
        tex->component = (tex_op == nir_texop_tg4 && !tex->is_shadow) ? gather_comp : 0u;
        if (tex_op == nir_texop_tg4 && has_tg4_offsets && tg4_offsets_all_const) {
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

    nir_def *texel = resize_vec(&b, tex_result, dst_comps);
    if (dst_bits != 32) {
        texel = is_bfloat_type(texel_ty)
                    ? f32_to_bf16(texel)
                    : (dst_fp ? nir_f2fN(&b, texel, dst_bits) : coerce_bits(&b, texel, dst_bits, false));
    }
    if (returns_sparse_struct) {
        AggValue av;
        av.fields.assign({texel, nir_imm_intN_t(&b, 1, 8)});
        bind_agg(inst.result_val, av);
    } else {
        bind_val(inst.result_val, texel);
    }
}

}
