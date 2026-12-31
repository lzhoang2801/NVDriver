//
// nvair_builtins.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_nir_bridge.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "nouveau/headers/drf.h"
#include "nouveau/headers/nvidia/classes/cl9097.h"
#include "util/ralloc.h"

// For explicit pipelines a nonzero default constrains the slot to the inherited table owner.
static nir_def *icb_pipeline(nir_builder *b, nir_def *inherit, nir_def *has_pipe, nir_def *slot, nir_def *required) {
    nir_def *compatible = nir_ior(b, nir_ieq_imm(b, required, 0), nir_ieq(b, required, slot));
    nir_def *selected = nir_bcsel(b, nir_iand(b, has_pipe, compatible), slot, nir_imm_int64(b, 0));
    return nir_bcsel(b, inherit, required, selected);
}

extern "C" {

NVAirStatus nvair_compile_builtin_shader(NVAirCompiler *compiler,
                                         NVAirBuiltinShader kind,
                                         NVAirShaderResult **out_result) {
    if (!compiler || !out_result) {
        return NVAIR_ERR_INVALID_ARG;
    }
    *out_result = nullptr;

    mesa_shader_stage stage = MESA_SHADER_COMPUTE;
    NVAirStage air_stage = NVAIR_STAGE_COMPUTE;
    const char *name = "nvmtl_builtin";
    switch (kind) {
    case NVAIR_BUILTIN_PATCH_VS:
        stage = MESA_SHADER_VERTEX;
        air_stage = NVAIR_STAGE_VERTEX;
        name = "nvmtl_patch_vs";
        break;
    case NVAIR_BUILTIN_TRIANGLE_TCS:
    case NVAIR_BUILTIN_QUAD_TCS:
        stage = MESA_SHADER_TESS_CTRL;
        air_stage = NVAIR_STAGE_VERTEX;
        name = "nvmtl_patch_tcs";
        break;
    case NVAIR_BUILTIN_FULLSCREEN_VS:
        stage = MESA_SHADER_VERTEX;
        air_stage = NVAIR_STAGE_VERTEX;
        name = "nvmtl_fullscreen_vs";
        break;
    case NVAIR_BUILTIN_MIPGEN_2D_FS:
        stage = MESA_SHADER_FRAGMENT;
        air_stage = NVAIR_STAGE_FRAGMENT;
        name = "nvmtl_mipgen_2d_fs";
        break;
    case NVAIR_BUILTIN_MIPGEN_3D_FS:
        stage = MESA_SHADER_FRAGMENT;
        air_stage = NVAIR_STAGE_FRAGMENT;
        name = "nvmtl_mipgen_3d_fs";
        break;
    case NVAIR_BUILTIN_MSAA_RESOLVE_FS:
        stage = MESA_SHADER_FRAGMENT;
        air_stage = NVAIR_STAGE_FRAGMENT;
        name = "nvmtl_msaa_resolve_fs";
        break;
    case NVAIR_BUILTIN_MSAA_DEPTH_RESOLVE_FS:
        stage = MESA_SHADER_FRAGMENT;
        air_stage = NVAIR_STAGE_FRAGMENT;
        name = "nvmtl_msaa_depth_resolve_fs";
        break;
    case NVAIR_BUILTIN_MSAA_STENCIL_RESOLVE_FS:
        stage = MESA_SHADER_FRAGMENT;
        air_stage = NVAIR_STAGE_FRAGMENT;
        name = "nvmtl_msaa_stencil_resolve_fs";
        break;
    case NVAIR_BUILTIN_INDIRECT_DISPATCH_PREP_CS:
        stage = MESA_SHADER_COMPUTE;
        air_stage = NVAIR_STAGE_COMPUTE;
        name = "nvmtl_indirect_dispatch_prep_cs";
        break;
    case NVAIR_BUILTIN_ICB_COMPUTE_PREP_CS:
        stage = MESA_SHADER_COMPUTE;
        air_stage = NVAIR_STAGE_COMPUTE;
        name = "nvmtl_icb_compute_prep_cs";
        break;
    case NVAIR_BUILTIN_ICB_RENDER_PREP_CS:
        stage = MESA_SHADER_COMPUTE;
        air_stage = NVAIR_STAGE_COMPUTE;
        name = "nvmtl_icb_render_prep_cs";
        break;
    case NVAIR_BUILTIN_BUFFER_COPY_CS:
        stage = MESA_SHADER_COMPUTE;
        air_stage = NVAIR_STAGE_COMPUTE;
        name = "nvmtl_buffer_copy_cs";
        break;
    case NVAIR_BUILTIN_BUFFER_FILL_CS:
        stage = MESA_SHADER_COMPUTE;
        air_stage = NVAIR_STAGE_COMPUTE;
        name = "nvmtl_buffer_fill_cs";
        break;
    default:
        return NVAIR_ERR_INVALID_ARG;
    }

    nir_builder b = nir_builder_init_simple_shader(stage, nak_nir_options(compiler->nak), "%s", name);
    nir_shader *nir = b.shader;

    auto ldc_root = [&](unsigned comps, unsigned bits, uint32_t off, unsigned index = NV_ROOT_CBUF_INDEX) {
        _nir_ldc_nv_indices idx {};
        idx.access = ACCESS_CAN_REORDER;
        idx.align_mul = 16;
        idx.align_offset = off & 15u;
        return _nir_build_ldc_nv(&b, comps, bits, nir_imm_int(&b, index), nir_imm_int(&b, off), idx);
    };

    auto store_glob = [&](nir_def *val, nir_def *addr, uint32_t align) {
        _nir_store_global_indices idx {};
        idx.align_mul = align;
        _nir_build_store_global(&b, val, addr, idx);
    };

    auto load_glob = [&](unsigned comps, unsigned bits, nir_def *addr, uint32_t align) {
        _nir_load_global_indices idx {};
        idx.align_mul = align;
        return _nir_build_load_global(&b, comps, bits, addr, idx);
    };

    // A blit transfers only the slot. Recheck its command and every bound index against the destination header.
    auto icb_field = [&](nir_def *icb, uint32_t offset) { return load_glob(1, 32, nir_iadd_imm(&b, icb, offset), 4); };
    auto icb_command = [&](nir_def *types, nir_def *type, uint32_t kind, uint32_t mask) {
        return nir_iand(&b, nir_ieq_imm(&b, type, kind), nir_ine_imm(&b, nir_iand_imm(&b, types, mask), 0));
    };
    auto icb_bindings = [&](nir_def *icb, nir_def *mask, uint32_t offset) {
        static_assert(NV_ROOT_CBUF_MAX_BUFFERS < std::numeric_limits<uint32_t>::digits);
        auto *limit = icb_field(icb, offset);
        return nir_iand(
            &b, nir_ult_imm(&b, limit, NV_ROOT_CBUF_MAX_BUFFERS + 1), nir_ieq_imm(&b, nir_ushr(&b, mask, limit), 0));
    };
    auto is_buffer_word = [&](nir_def *i) {
        return nir_ior(&b,
                       nir_ult_imm(&b, i, NV_ROOT_CBUF_TEXTURES_OFFSET / sizeof(uint32_t)),
                       nir_uge_imm(&b, i, NV_ROOT_CBUF_ATTRIBUTE_STRIDES_OFFSET / sizeof(uint32_t)));
    };
    auto copy_icb_input = [&](nir_def *slot, nir_def *root, nir_def *i, nir_def *flags, bool render) {
        auto *offset = nir_ishl_imm(&b, nir_u2u64(&b, i), 2);
        auto copy_word = [&](unsigned src, unsigned dst) {
            auto *word = load_glob(1, 32, nir_iadd(&b, nir_iadd_imm(&b, slot, src), offset), 4);
            store_glob(word, nir_iadd(&b, nir_iadd_imm(&b, root, dst), offset), 4);
        };
        auto *address = nir_ishl_imm(&b, nir_u2u64(&b, i), 3);
        auto *base = load_glob(1, 64, nir_iadd(&b, nir_iadd_imm(&b, slot, NV_ICB_OFF_BUFS_A), address), 8);
        store_glob(base, nir_iadd(&b, root, address), 8);
        copy_word(render ? NV_ICB_OFF_VTX_SIZES : NV_ICB_OFF_KERNEL_SIZES, NV_ROOT_CBUF_BUFFER_SIZES_OFFSET);
        const unsigned dynamic =
            render ? unsigned(NV_ICB_RENDER_DYNAMIC_STRIDE) : unsigned(NV_ICB_COMPUTE_DYNAMIC_STRIDE);
        nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, dynamic), 0));
        copy_word(NV_ICB_OFF_VTX_STRIDES, NV_ROOT_CBUF_ATTRIBUTE_STRIDES_OFFSET);
        nir_pop_if(&b, nullptr);
    };

    if (kind == NVAIR_BUILTIN_PATCH_VS) {
        // A single hardware vertex carries the draw index and instance through each patch.
        nir_variable *ids = nir_variable_create(nir, nir_var_shader_out, glsl_uvec2_type(), "ids");
        ids->data.location = VARYING_SLOT_VAR0;
        nir_def *instance = nir_iadd(&b, nir_load_instance_id(&b), nir_load_base_instance(&b));
        nir_store_var(&b, ids, nir_vec2(&b, nir_load_vertex_id(&b), instance), BITFIELD_MASK(2));
    } else if (stage == MESA_SHADER_TESS_CTRL) {
        nir->info.tess.tcs_vertices_out = 1;
        const bool quad = kind == NVAIR_BUILTIN_QUAD_TCS;
        const unsigned edges = quad ? 4 : 3;
        const unsigned inside = quad ? 2 : 1;
        const unsigned bytes = (edges + inside) * sizeof(uint16_t);
        auto root = [&](unsigned offset, unsigned bits = 32) {
            return ldc_root(1, bits, NV_ROOT_CBUF_TG_OFFSETS_OFFSET + offset);
        };
        auto *input = nir_variable_create(nir, nir_var_shader_in, glsl_array_type(glsl_uvec2_type(), 1, 0), "ids");
        input->data.location = VARYING_SLOT_VAR0;
        nir_def *ids = nir_load_array_var_imm(&b, input, 0);
        nir_def *draw = nir_channel(&b, ids, 0);
        nir_def *instance = nir_channel(&b, ids, 1);
        auto *output = nir_variable_create(nir, nir_var_shader_out, glsl_uvec2_type(), "patch_ids");
        output->data.location = VARYING_SLOT_PATCH0;
        output->data.patch = true;
        nir_store_var(&b, output, ids, BITFIELD_MASK(2));

        // The factor stream uses the draw index, before optional patch remapping.
        nir_def *patchOffset = nir_umul_2x32_64(&b, draw, root(offsetof(NVAirPatchDraw, patch_stride)));
        nir_def *instanceOffset = nir_umul_2x32_64(&b, instance, root(offsetof(NVAirPatchDraw, instance_stride)));
        nir_def *offset = nir_iadd(&b, patchOffset, instanceOffset);
        nir_def *available = nir_u2u64(&b, root(offsetof(NVAirPatchDraw, factor_bytes)));
        nir_def *valid = nir_iand(
            &b, nir_uge(&b, available, instanceOffset), nir_uge(&b, available, nir_iadd_imm(&b, offset, bytes)));
        nir_def *base = root(offsetof(NVAirPatchDraw, factors), 64);
        nir_def *addr = nir_iadd(&b, base, nir_bcsel(&b, valid, offset, nir_imm_int64(&b, 0)));
        nir_def *scale = root(offsetof(NVAirPatchDraw, scale));
        nir_def *limit = root(offsetof(NVAirPatchDraw, max_factor));
        nir_def *pow2 = nir_ine_imm(&b, root(offsetof(NVAirPatchDraw, power_of_two)), 0);
        nir_def *levels[6] {};
        for (unsigned i = 0; i < edges + inside; i += 2) {
            nir_def *pair = nir_unpack_half_2x16(&b, load_glob(1, 32, nir_iadd_imm(&b, addr, i * sizeof(uint16_t)), 4));
            for (unsigned j = 0; j < 2; ++j) {
                nir_def *factor = nir_channel(&b, pair, j);
                nir_def *scaled = nir_fmax(&b, nir_imm_float(&b, 1.0f), nir_fmul(&b, factor, scale));
                nir_def *rounded = nir_fexp2(&b, nir_fceil(&b, nir_flog2(&b, scaled)));
                nir_def *level = nir_fmin(&b, limit, nir_bcsel(&b, pow2, rounded, scaled));
                if (i + j < edges) {
                    nir_def *positive = nir_flt(&b, nir_imm_float(&b, 0.0f), factor);
                    level = nir_bcsel(&b, nir_iand(&b, valid, positive), level, nir_imm_float(&b, 0.0f));
                }
                levels[i + j] = level;
            }
        }
        auto write = [&](gl_varying_slot slot, nir_def **values, unsigned count) {
            auto *var =
                nir_variable_create(nir, nir_var_shader_out, glsl_array_type(glsl_float_type(), count, 0), "levels");
            var->data.location = slot;
            var->data.patch = true;
            // All factors of one array occupy components of a single SPH attribute.
            var->data.compact = true;
            for (unsigned i = 0; i < count; ++i)
                nir_store_array_var_imm(&b, var, i, values[i], 1);
        };
        write(VARYING_SLOT_TESS_LEVEL_OUTER, levels, edges);
        write(VARYING_SLOT_TESS_LEVEL_INNER, levels + edges, inside);
    } else if (kind == NVAIR_BUILTIN_FULLSCREEN_VS) {
        nir_def *vid = nir_load_vertex_id(&b);
        nir_def *is1 = nir_ieq_imm(&b, vid, 1);
        nir_def *is2 = nir_ieq_imm(&b, vid, 2);
        nir_def *x = nir_bcsel(&b, is1, nir_imm_float(&b, 3.0f), nir_imm_float(&b, -1.0f));
        nir_def *y = nir_bcsel(&b, is2, nir_imm_float(&b, -3.0f), nir_imm_float(&b, 1.0f));
        nir_def *u = nir_bcsel(&b, is1, nir_imm_float(&b, 2.0f), nir_imm_float(&b, 0.0f));
        nir_def *v = nir_bcsel(&b, is2, nir_imm_float(&b, 2.0f), nir_imm_float(&b, 0.0f));

        nir_variable *pos = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "pos");
        pos->data.location = VARYING_SLOT_POS;
        nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)), BITFIELD_MASK(4));

        nir_variable *uv = nir_variable_create(nir, nir_var_shader_out, glsl_vec2_type(), "uv");
        uv->data.location = VARYING_SLOT_VAR0;
        nir_store_var(&b, uv, nir_vec2(&b, u, v), BITFIELD_MASK(2));
    } else if (kind == NVAIR_BUILTIN_MIPGEN_2D_FS || kind == NVAIR_BUILTIN_MIPGEN_3D_FS) {
        nir_variable *uv_in = nir_variable_create(nir, nir_var_shader_in, glsl_vec2_type(), "uv");
        uv_in->data.location = VARYING_SLOT_VAR0;
        uv_in->data.interpolation = INTERP_MODE_SMOOTH;
        nir_def *uv = nir_load_var(&b, uv_in);

        nir_def *tex_h = nir_iand_imm(&b, ldc_root(1, 32, NV_ROOT_CBUF_TEXTURES_OFFSET), NV_TEXTURE_HANDLE_TIC_MASK);
        nir_def *samp_h = ldc_root(1, 32, NV_ROOT_CBUF_SAMPLERS_OFFSET);
        nir_def *coord = uv;
        if (kind == NVAIR_BUILTIN_MIPGEN_3D_FS) {
            nir_def *w = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET);
            coord = nir_vec3(&b, nir_channel(&b, uv, 0), nir_channel(&b, uv, 1), w);
        }

        nir_tex_instr *tex = nir_tex_instr_create(nir, 4);
        tex->op = nir_texop_txl;
        tex->sampler_dim = (kind == NVAIR_BUILTIN_MIPGEN_3D_FS) ? GLSL_SAMPLER_DIM_3D : GLSL_SAMPLER_DIM_2D;
        tex->is_array = false;
        tex->coord_components = coord->num_components;
        tex->dest_type = nir_type_float32;
        tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
        tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h);
        tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
        tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
        nir_def_init(&tex->instr, &tex->def, 4, 32);
        nir_builder_instr_insert(&b, &tex->instr);

        nir_variable *out = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "color");
        out->data.location = FRAG_RESULT_DATA0;
        nir_store_var(&b, out, &tex->def, BITFIELD_MASK(4));
    } else if (kind == NVAIR_BUILTIN_MSAA_RESOLVE_FS ||
               kind == NVAIR_BUILTIN_MSAA_DEPTH_RESOLVE_FS ||
               kind == NVAIR_BUILTIN_MSAA_STENCIL_RESOLVE_FS) {
        nir_variable *fpos = nir_variable_create(nir, nir_var_shader_in, glsl_vec4_type(), "frag_pos");
        fpos->data.location = VARYING_SLOT_POS;
        fpos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
        nir_def *fp = nir_load_var(&b, fpos);
        nir_def *icoord_raw = nir_f2i32(&b, nir_ffloor(&b, nir_trim_vector(&b, fp, 2)));

        nir_def *tex_h = nir_iand_imm(&b, ldc_root(1, 32, NV_ROOT_CBUF_TEXTURES_OFFSET), NV_TEXTURE_HANDLE_TIC_MASK);
        nir_def *scount = nir_umax(&b, ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET), nir_imm_int(&b, 1));
        nir_def *y_inv_h = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 8u);
        nir_def *cx = nir_channel(&b, icoord_raw, 0);
        nir_def *cy = nir_channel(&b, icoord_raw, 1);
        nir_def *cy_flip = nir_isub(&b, nir_isub(&b, y_inv_h, nir_imm_int(&b, 1)), cy);
        nir_def *icoord = nir_vec2(&b, cx, nir_bcsel(&b, nir_ine_imm(&b, y_inv_h, 0), cy_flip, cy));

        auto fetch = [&](nir_def *handle, nir_def *sample_idx, nir_alu_type type) -> nir_def * {
            nir_tex_instr *tex = nir_tex_instr_create(nir, 3);
            tex->op = nir_texop_txf_ms;
            tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
            tex->is_array = false;
            tex->coord_components = 2;
            tex->dest_type = type;
            tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
            tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, icoord);
            tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_ms_index, sample_idx);
            nir_def_init(&tex->instr, &tex->def, 4, 32);
            nir_builder_instr_insert(&b, &tex->instr);
            return &tex->def;
        };

        if (kind == NVAIR_BUILTIN_MSAA_RESOLVE_FS) {
            nir_variable *idx_var = nir_local_variable_create(b.impl, glsl_uint_type(), "s_idx");
            nir_variable *sum_var = nir_local_variable_create(b.impl, glsl_vec4_type(), "s_sum");
            nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 1);
            nir_store_var(&b, sum_var, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f), BITFIELD_MASK(4));

            nir_push_loop(&b);
            nir_def *s = nir_load_var(&b, idx_var);
            nir_push_if(&b, nir_uge(&b, s, scount));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, nullptr);

            nir_def *value = fetch(tex_h, s, nir_type_float32);
            nir_store_var(&b, sum_var, nir_fadd(&b, nir_load_var(&b, sum_var), value), BITFIELD_MASK(4));
            nir_store_var(&b, idx_var, nir_iadd_imm(&b, s, 1), 1);
            nir_pop_loop(&b, nullptr);

            nir_def *avg = nir_fdiv(&b, nir_load_var(&b, sum_var), nir_u2f32(&b, scount));
            nir_variable *out = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "color");
            out->data.location = FRAG_RESULT_DATA0;
            nir_store_var(&b, out, avg, BITFIELD_MASK(4));
        } else {
            const bool stencil = kind == NVAIR_BUILTIN_MSAA_STENCIL_RESOLVE_FS;
            nir_def *filter = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + sizeof(uint32_t));
            nir_variable *acc = nir_local_variable_create(b.impl, glsl_float_type(), "depth");
            nir_variable *selected = nir_local_variable_create(b.impl, glsl_uint_type(), "sample");
            nir_store_var(&b, selected, nir_imm_int(&b, 0), 1);

            // Sample-zero stencil resolves do not need a depth attachment.
            nir_def *filtered = nir_ine_imm(&b, filter, 0);
            if (stencil)
                nir_push_if(&b, filtered);
            nir_def *depth_h = stencil ? ldc_root(1, 32, NV_ROOT_CBUF_TEXTURES_OFFSET + sizeof(uint32_t)) : tex_h;
            auto depth_at = [&](nir_def *idx) { return nir_channel(&b, fetch(depth_h, idx, nir_type_float32), 0); };
            nir_store_var(&b, acc, depth_at(nir_imm_int(&b, 0)), 1);
            if (!stencil)
                nir_push_if(&b, filtered);
            nir_variable *index = nir_local_variable_create(b.impl, glsl_uint_type(), "index");
            nir_store_var(&b, index, nir_imm_int(&b, 1), 1);
            nir_def *is_min = nir_ieq_imm(&b, filter, 1);
            nir_push_loop(&b);
            nir_def *i = nir_load_var(&b, index);
            nir_push_if(&b, nir_uge(&b, i, scount));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, nullptr);
            nir_def *d = depth_at(i);
            nir_def *cur = nir_load_var(&b, acc);
            nir_def *next = nir_bcsel(&b, is_min, nir_fmin(&b, cur, d), nir_fmax(&b, cur, d));
            if (stencil) {
                nir_def *prev = nir_load_var(&b, selected);
                nir_store_var(&b, selected, nir_bcsel(&b, nir_ine(&b, next, cur), i, prev), 1);
            }
            nir_store_var(&b, acc, next, 1);
            nir_store_var(&b, index, nir_iadd_imm(&b, i, 1), 1);
            nir_pop_loop(&b, nullptr);
            nir_pop_if(&b, nullptr);

            if (stencil) {
                nir_def *value = fetch(tex_h, nir_load_var(&b, selected), nir_type_uint32);
                nir_def *bit = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 3u * sizeof(uint32_t));
                nir_demote_if(&b, nir_ieq_imm(&b, nir_iand(&b, nir_channel(&b, value, 0), bit), 0));
            } else {
                nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;
                nir_variable *out = nir_variable_create(nir, nir_var_shader_out, glsl_float_type(), "depth");
                out->data.location = FRAG_RESULT_DEPTH;
                nir_store_var(&b, out, nir_load_var(&b, acc), 1);
            }
        }
    } else if (kind == NVAIR_BUILTIN_INDIRECT_DISPATCH_PREP_CS) {
        nir->info.workgroup_size[0] = 1;
        nir->info.workgroup_size[1] = 1;
        nir->info.workgroup_size[2] = 1;

        uint32_t offsets[3] {}, widths[3] {};
        if (!nvair_qmd_dispatch_size_layout(compiler, offsets, widths) ||
            widths[0] != sizeof(uint32_t) ||
            widths[1] != widths[2] ||
            (widths[1] != sizeof(uint16_t) && widths[1] != sizeof(uint32_t))) {
            ralloc_free(nir);
            return NVAIR_ERR_UNSUPPORTED_SM;
        }
        using Params = NVAirIndirectDispatchParams;
        nir_def *ind_va = ldc_root(1, 64, offsetof(Params, indirect_va));
        nir_def *qmd_va = ldc_root(1, 64, offsetof(Params, qmd_va));
        nir_def *cb_va = ldc_root(1, 64, offsetof(Params, cbuf_va));
        nir_def *out_push_va = ldc_root(1, 64, offsetof(Params, out_push_va));
        nir_def *tg = ldc_root(3, 32, offsetof(Params, tg_threads));
        nir_def *push = ldc_root(4, 32, offsetof(Params, push));
        nir_def *hw_nop = nir_channel(&b, push, 3);

        nir_def *g = load_glob(3, 32, ind_va, 4);
        nir_def *gx = nir_channel(&b, g, 0);
        nir_def *gy = nir_channel(&b, g, 1);
        nir_def *gz = nir_channel(&b, g, 2);
        nir_def *valid = nir_ine_imm(&b, gx, 0);
        valid = nir_iand(&b, valid, nir_ult_imm(&b, nir_iadd_imm(&b, gy, -1), UINT16_MAX));
        valid = nir_iand(&b, valid, nir_ult_imm(&b, nir_iadd_imm(&b, gz, -1), UINT16_MAX));
        valid = nir_iand(&b, valid, nir_ieq_imm(&b, nir_umul_high(&b, gx, nir_channel(&b, tg, 0)), 0));
        nir_push_if(&b, valid);
        store_glob(g, nir_iadd_imm(&b, cb_va, NV_ROOT_CBUF_GRID_GROUPS_OFFSET), 4);
        store_glob(nir_imul(&b, g, tg), nir_iadd_imm(&b, cb_va, NV_ROOT_CBUF_GRID_THREADS_OFFSET), 4);
        for (unsigned i = 0; i < 3; ++i) {
            nir_def *value = nir_u2uN(&b, nir_channel(&b, g, i), widths[i] * 8u);
            store_glob(value, nir_iadd_imm(&b, qmd_va, offsets[i]), widths[i]);
        }
        nir_pop_if(&b, nullptr);
        store_glob(nir_bcsel(&b, valid, push, nir_replicate(&b, hw_nop, 4)), out_push_va, 16);
    } else if (kind == NVAIR_BUILTIN_ICB_COMPUTE_PREP_CS) {
        nir->info.workgroup_size[0] = NVAIR_WARP_SIZE;
        nir->info.workgroup_size[1] = 1;
        nir->info.workgroup_size[2] = 1;

        constexpr uint32_t vecBytes = 4 * sizeof(uint32_t);
        static_assert(NV_ROOT_CBUF_TOTAL_SIZE % vecBytes == 0);
        static_assert(NV_ROOT_CBUF_MAX_INLINE_SAMPLERS % 4 == 0);
        static_assert(NV_ICB_COMPUTE_PUSH_DWORDS % 4 == 0);
        const uint32_t qmdBytes = nvair_qmd_size(compiler);
        constexpr uint32_t batchBytes = 4 * vecBytes;
        if (qmdBytes % batchBytes || qmdBytes > sizeof(NVAirIcbComputeTemplate::qmd)) {
            ralloc_free(nir);
            return NVAIR_ERR_UNSUPPORTED_SM;
        }

        auto p64 = [&](uint32_t off) { return ldc_root(1, 64, off); };
        auto p32 = [&](uint32_t off) { return ldc_root(1, 32, off); };

        auto admitComputeTemplate = [&](nir_def *candidate, nir_def *inherit) {
            auto *selected = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "compute_template");
            nir_store_var(&b, selected, nir_bcsel(&b, inherit, candidate, nir_imm_int64(&b, 0)), 1);
            nir_push_if(&b, nir_iand(&b, nir_inot(&b, inherit), nir_ine_imm(&b, candidate, 0)));
            // The aligned CB0 tail points to {ranges, count, stride mask, error VA} fixed at native seal.
            auto *admission = p64(sizeof(NVAirIcbComputePrepParams));
            auto *header = load_glob(4, 32, admission, vecBytes);
            auto *ranges = nir_pack_64_2x32(&b, nir_channels(&b, header, 0x3));
            auto *mask = nir_channel(&b, header, 3);
            auto *remaining = nir_local_variable_create(b.impl, glsl_uint_type(), "remaining_slabs");
            nir_store_var(&b, remaining, nir_channel(&b, header, 2), 1);
            nir_push_loop(&b);
            auto *count = nir_load_var(&b, remaining);
            nir_push_if(&b, nir_ieq_imm(&b, count, 0));
            auto *error = load_glob(1, 64, nir_iadd_imm(&b, admission, vecBytes), alignof(uint64_t));
            nir_global_atomic(&b, 32, error, nir_imm_int(&b, 1), ACCESS_COHERENT, nir_atomic_op_ior);
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, nullptr);
            auto *index = nir_iadd_imm(&b, count, -1);
            auto *offset = nir_imul_imm(&b, nir_u2u64(&b, index), vecBytes);
            auto *range = load_glob(4, 32, nir_iadd(&b, ranges, offset), vecBytes);
            auto *base = nir_pack_64_2x32(&b, nir_channels(&b, range, 0x3));
            auto *bytes = nir_pack_64_2x32(&b, nir_channels(&b, range, 0xc));
            auto *delta = nir_isub(&b, candidate, base);
            auto *aligned = nir_ieq_imm(&b, nir_iand(&b, nir_u2u32(&b, delta), mask), 0);
            nir_push_if(&b, nir_iand(&b, aligned, nir_ult(&b, delta, bytes)));
            nir_store_var(&b, selected, candidate, 1);
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, nullptr);
            nir_store_var(&b, remaining, index, 1);
            nir_pop_loop(&b, nullptr);
            nir_pop_if(&b, nullptr);
            return nir_load_var(&b, selected);
        };

        nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
        nir_def *max_range = p32(offsetof(NVAirIcbComputePrepParams, max_range));

        nir_def *shift = p32(offsetof(NVAirIcbComputePrepParams, box_shift));
        nir_def *cmd = nir_ushr(&b, tid, shift);
        nir_def *box = nir_isub(&b, tid, nir_ishl(&b, cmd, shift));
        nir_push_if(&b, nir_ult(&b, cmd, max_range));
        {
            nir_def *icb_va = p64(offsetof(NVAirIcbComputePrepParams, icb_va));
            nir_def *ind_range_va = p64(offsetof(NVAirIcbComputePrepParams, indirect_range_va));
            nir_def *def_qmd_va = p64(offsetof(NVAirIcbComputePrepParams, default_qmd_va));
            nir_def *out_push_va = p64(offsetof(NVAirIcbComputePrepParams, out_push_va));
            nir_def *out_qmd_pool = p64(offsetof(NVAirIcbComputePrepParams, out_qmd_pool_va));
            nir_def *out_cbuf_pool = p64(offsetof(NVAirIcbComputePrepParams, out_cbuf_pool_va));
            nir_def *range_start = p32(offsetof(NVAirIcbComputePrepParams, range_start));
            nir_def *range_len = p32(offsetof(NVAirIcbComputePrepParams, range_len));
            nir_def *max_icb_cmds = p32(offsetof(NVAirIcbComputePrepParams, max_icb_cmds));
            nir_def *pflags = p32(offsetof(NVAirIcbComputePrepParams, flags));
            nir_def *qmd_stride = p32(offsetof(NVAirIcbComputePrepParams, qmd_stride));
            nir_def *hw_nop = p32(offsetof(NVAirIcbComputePrepParams, hw_nop));

            nir_variable *loc_v = nir_local_variable_create(b.impl, glsl_uint_type(), "loc");
            nir_variable *len_v = nir_local_variable_create(b.impl, glsl_uint_type(), "len");
            nir_store_var(&b, loc_v, range_start, 1);
            nir_store_var(&b, len_v, range_len, 1);
            nir_push_if(&b, nir_ine_imm(&b, ind_range_va, 0));
            {
                nir_def *rl = load_glob(2, 32, ind_range_va, 4);
                nir_store_var(&b, loc_v, nir_channel(&b, rl, 0), 1);
                nir_store_var(&b, len_v, nir_umin(&b, nir_channel(&b, rl, 1), max_range), 1);
            }
            nir_pop_if(&b, nullptr);

            nir_def *push_slot_va =
                nir_iadd(&b, out_push_va, nir_imul_imm(&b, nir_u2u64(&b, tid), NV_ICB_COMPUTE_PUSH_DWORDS * 4u));
            nir_def *nops = nir_replicate(&b, hw_nop, 4);
            for (uint32_t d = 0; d < NV_ICB_COMPUTE_PUSH_DWORDS; d += 4)
                store_glob(nops, nir_iadd_imm(&b, push_slot_va, d * sizeof(uint32_t)), vecBytes);

            nir_def *loc = nir_load_var(&b, loc_v);
            nir_def *len = nir_load_var(&b, len_v);
            nir_def *cmd_idx = nir_iadd(&b, loc, cmd);
            nir_def *in_bounds = nir_iand(
                &b, nir_iand(&b, nir_ult(&b, cmd, len), nir_uge(&b, cmd_idx, loc)), nir_ult(&b, cmd_idx, max_icb_cmds));

            nir_push_if(&b, in_bounds);
            {
                nir_def *slot_va = nir_iadd(
                    &b,
                    icb_va,
                    nir_iadd_imm(&b, nir_ishl_imm(&b, nir_u2u64(&b, cmd_idx), NV_ICB_SLOT_SHIFT), NV_ICB_HEADER_BYTES));
                static_assert(NV_ICB_OFF_CMD_TYPE == 0 && NV_ICB_OFF_FLAGS == 4 && NV_ICB_OFF_PIPELINE_ID == 8);
                auto *header = load_glob(4, 32, slot_va, vecBytes);
                auto *cmd_type = nir_channel(&b, header, 0);
                auto *types = icb_field(icb_va, offsetof(NVAirIcbHeader, command_types));
                auto *is_groups =
                    icb_command(types, cmd_type, NV_ICB_CMD_DISPATCH_GROUPS, NV_ICB_ALLOW_DISPATCH_GROUPS);
                auto *is_threads =
                    icb_command(types, cmd_type, NV_ICB_CMD_DISPATCH_THREADS, NV_ICB_ALLOW_DISPATCH_THREADS);
                auto *bmask = icb_field(slot_va, NV_ICB_OFF_BUF_MASK_A);
                auto *allowed = nir_ior(&b, is_groups, nir_iand(&b, is_threads, nir_ine_imm(&b, shift, 0)));
                nir_push_if(
                    &b,
                    nir_iand(&b, allowed, icb_bindings(icb_va, bmask, offsetof(NVAirIcbHeader, max_kernel_bindings))));
                {
                    auto *sflags = nir_channel(&b, header, 1);
                    auto *pipe_id = nir_pack_64_2x32(&b, nir_channels(&b, header, 0xc));
                    nir_def *inherit_pipe =
                        nir_ine_imm(&b, nir_iand_imm(&b, pflags, NV_ICB_COMPUTE_INHERIT_PIPELINE), 0);
                    nir_def *has_pipe = nir_iand(&b,
                                                 nir_ine_imm(&b, nir_iand_imm(&b, sflags, NV_ICB_FLAG_HAS_PIPELINE), 0),
                                                 nir_ine_imm(&b, pipe_id, 0));
                    auto *candidate = icb_pipeline(&b, inherit_pipe, has_pipe, pipe_id, def_qmd_va);
                    auto *src_qmd_va = admitComputeTemplate(candidate, inherit_pipe);
                    nir_def *aligned = nir_ieq_imm(&b, nir_iand_imm(&b, src_qmd_va, vecBytes - 1u), 0);
                    nir_push_if(&b, nir_iand(&b, nir_ine_imm(&b, src_qmd_va, 0), aligned));
                    // Published compute templates are immutable. Slot and range loads remain ordered.
                    auto load_template = [&](unsigned n, unsigned bits, size_t off) {
                        _nir_load_global_indices idx {};
                        idx.align_mul = vecBytes;
                        idx.align_offset = off % vecBytes;
                        idx.access = ACCESS_CAN_REORDER;
                        return _nir_build_load_global(&b, n, bits, nir_iadd_imm(&b, src_qmd_va, off), idx);
                    };
                    auto field = [&](size_t offset) { return load_template(1, 32, offset); };
                    nir_def *tg[3], *grid[3], *logical[3], *groups[3], *local[3], *origin[3];
                    auto *bound = icb_field(slot_va, NV_ICB_OFF_TG_MEM_MASK);
                    auto *required_tg = field(offsetof(NVAirIcbComputeTemplate, tg_mask));
                    static_assert(NV_ROOT_CBUF_MAX_TG_BUFFERS == NV_ROOT_CBUF_MAX_BUFFERS);
                    auto *valid = icb_bindings(icb_va, bound, offsetof(NVAirIcbHeader, max_tg_bindings));
                    valid = nir_iand(&b, valid, nir_ieq(&b, nir_iand(&b, bound, required_tg), required_tg));
                    auto *requires_full =
                        nir_ine_imm(&b, field(offsetof(NVAirIcbComputeTemplate, requires_full_groups)), 0);
                    // One bit per axis picks the short group. A short-only axis stays in box zero.
                    for (unsigned i = 0; i < 3; ++i) {
                        nir_def *n = load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_P0 + i * 4), 4);
                        tg[i] = load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_P3 + i * 4), 4);
                        nir_def *width = nir_umax(&b, tg[i], nir_imm_int(&b, 1));
                        nir_def *full = nir_bcsel(&b, is_threads, nir_udiv(&b, n, width), n);
                        nir_def *tail = nir_bcsel(&b, is_threads, nir_umod(&b, n, width), nir_imm_int(&b, 0));
                        nir_def *extra = nir_ine_imm(&b, nir_iand_imm(&b, box, 1u << i), 0);
                        nir_def *short_only = nir_ieq_imm(&b, full, 0);
                        nir_def *edge = nir_ior(&b, extra, short_only);
                        nir_def *partial = nir_ine_imm(&b, tail, 0);
                        grid[i] = nir_bcsel(&b, is_threads, n, nir_imul(&b, n, width));
                        logical[i] = nir_iadd(&b, full, nir_b2i32(&b, partial));
                        groups[i] = nir_bcsel(&b, edge, nir_imm_int(&b, 1), full);
                        local[i] = nir_bcsel(&b, edge, tail, width);
                        origin[i] = nir_bcsel(&b, edge, full, nir_imm_int(&b, 0));
                        valid = nir_iand(
                            &b,
                            valid,
                            nir_bcsel(
                                &b, extra, nir_iand(&b, partial, nir_inot(&b, short_only)), nir_ine_imm(&b, n, 0)));
                        valid = nir_iand(&b,
                                         valid,
                                         nir_ult_imm(&b,
                                                     nir_iadd_imm(&b, tg[i], -1),
                                                     i == 2 ? NVAIR_MAX_WORKGROUP_DEPTH : NVAIR_MAX_WORKGROUP_THREADS));
                        nir_def *required = field(offsetof(NVAirIcbComputeTemplate, fixed_size) + 4 * i);
                        valid = nir_iand(
                            &b, valid, nir_ior(&b, nir_ieq_imm(&b, required, 0), nir_ieq(&b, required, tg[i])));
                        valid = nir_iand(&b, valid, nir_inot(&b, nir_iand(&b, requires_full, partial)));
                        if (i)
                            valid = nir_iand(&b, valid, nir_ult_imm(&b, full, UINT16_MAX + 1u));
                        else
                            valid = nir_iand(
                                &b, valid, nir_ior(&b, is_threads, nir_ieq_imm(&b, nir_umul_high(&b, n, width), 0)));
                    }
                    nir_def *threads = nir_imul(&b, tg[0], nir_imul(&b, tg[1], tg[2]));
                    valid = nir_iand(
                        &b, valid, nir_uge(&b, field(offsetof(NVAirIcbComputeTemplate, max_threads)), threads));
                    nir_push_if(&b, valid);
                    {
                        nir_def *dst_cbuf_va =
                            nir_iadd(&b, out_cbuf_pool, nir_imul_imm(&b, nir_u2u64(&b, tid), NV_ROOT_CBUF_TOTAL_SIZE));
                        nir_def *dst_qmd_va =
                            nir_iadd(&b, out_qmd_pool, nir_imul(&b, nir_u2u64(&b, tid), nir_u2u64(&b, qmd_stride)));

                        for (uint32_t off = 0; off < NV_ROOT_CBUF_TOTAL_SIZE; off += vecBytes) {
                            // Dispatch dimensions and inline samplers are replaced in full below.
                            if ((off >= NV_ROOT_CBUF_GRID_THREADS_OFFSET && off <= NV_ROOT_CBUF_DISPATCH_TG_OFFSET) ||
                                (off >= NV_ROOT_CBUF_INLINE_SAMPLERS_OFFSET &&
                                 off < NV_ROOT_CBUF_INLINE_SAMPLERS_OFFSET + NV_ROOT_CBUF_MAX_INLINE_SAMPLERS * 4u))
                                continue;
                            nir_def *data = ldc_root(4, 32, off, NV_ICB_COMPUTE_DEFAULT_CBUF_INDEX);
                            store_glob(data, nir_iadd_imm(&b, dst_cbuf_va, off), vecBytes);
                        }

                        nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, sflags, NV_ICB_FLAG_HAS_STAGE_IN), 0));
                        {
                            // Metal stores two uint3 values. The stage fetch uses their X and Y components.
                            auto *xy = load_glob(2, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_P6), 4);
                            auto *wh = load_glob(2, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_P9), 4);
                            store_glob(nir_imm_int64(&b, 0),
                                       nir_iadd_imm(&b, dst_cbuf_va, NV_ROOT_CBUF_STAGE_REGION_VA_OFFSET),
                                       8);
                            store_glob(xy, nir_iadd_imm(&b, dst_cbuf_va, NV_ROOT_CBUF_STAGE_REGION_OFFSET), 8);
                            store_glob(
                                wh,
                                nir_iadd_imm(&b, dst_cbuf_va, NV_ROOT_CBUF_STAGE_REGION_OFFSET + 2 * sizeof(uint32_t)),
                                8);
                        }
                        nir_pop_if(&b, nullptr);

                        nir_def *inherit_bufs =
                            nir_ine_imm(&b, nir_iand_imm(&b, pflags, NV_ICB_COMPUTE_INHERIT_BUFFERS), 0);
                        bmask = nir_bcsel(&b, inherit_bufs, nir_imm_int(&b, 0), bmask);
                        nir_variable *bindings = nir_local_variable_create(b.impl, glsl_uint_type(), "bindings");
                        nir_store_var(&b, bindings, bmask, 1);
                        nir_push_loop(&b);
                        {
                            nir_def *bits = nir_load_var(&b, bindings);
                            nir_push_if(&b, nir_ieq_imm(&b, bits, 0));
                            nir_jump(&b, nir_jump_break);
                            nir_pop_if(&b, nullptr);
                            copy_icb_input(slot_va, dst_cbuf_va, nir_find_lsb(&b, bits), pflags, false);
                            nir_store_var(&b, bindings, nir_iand(&b, bits, nir_iadd_imm(&b, bits, -1)), 1);
                        }
                        nir_pop_loop(&b, nullptr);

                        auto *rodata = load_template(1, 64, offsetof(NVAirIcbComputeTemplate, rodata));
                        store_glob(rodata, nir_iadd_imm(&b, dst_cbuf_va, NV_ROOT_CBUF_RODATA_VA_OFFSET), 8);
                        nir_def *samplers[NV_ROOT_CBUF_MAX_INLINE_SAMPLERS / 4];
                        for (unsigned i = 0; i < NV_ROOT_CBUF_MAX_INLINE_SAMPLERS; i += 4)
                            samplers[i / 4] =
                                load_template(4, 32, offsetof(NVAirIcbComputeTemplate, inline_samplers) + i * 4);
                        for (unsigned i = 0; i < NV_ROOT_CBUF_MAX_INLINE_SAMPLERS; i += 4)
                            store_glob(samplers[i / 4],
                                       nir_iadd_imm(&b, dst_cbuf_va, NV_ROOT_CBUF_INLINE_SAMPLERS_OFFSET + i * 4),
                                       vecBytes);
                        auto store_size = [&](uint32_t offset, nir_def **v) {
                            store_glob(nir_vec4(&b, v[0], v[1], v[2], nir_imm_int(&b, 0)),
                                       nir_iadd_imm(&b, dst_cbuf_va, offset),
                                       16);
                        };
                        store_size(NV_ROOT_CBUF_GRID_THREADS_OFFSET, grid);
                        store_size(NV_ROOT_CBUF_GRID_GROUPS_OFFSET, logical);
                        store_size(NV_ROOT_CBUF_TG_THREADS_OFFSET, local);
                        store_size(NV_ROOT_CBUF_GROUP_ORIGIN_OFFSET, origin);
                        store_size(NV_ROOT_CBUF_DISPATCH_TG_OFFSET, tg);

                        nir_def *limit = field(offsetof(NVAirIcbComputeTemplate, smem_limit));
                        nir_variable *mask = nir_local_variable_create(b.impl, glsl_uint_type(), "mask");
                        nir_variable *cursor = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "cursor");
                        nir_store_var(&b, mask, required_tg, 1);
                        nir_store_var(&b, cursor, nir_u2u64(&b, field(offsetof(NVAirIcbComputeTemplate, smem))), 1);
                        nir_push_loop(&b);
                        {
                            nir_def *bits = nir_load_var(&b, mask);
                            nir_push_if(&b, nir_ieq_imm(&b, bits, 0));
                            nir_jump(&b, nir_jump_break);
                            nir_pop_if(&b, nullptr);
                            nir_def *idx = nir_find_lsb(&b, bits);
                            nir_def *off = nir_ishl_imm(&b, nir_u2u64(&b, idx), 2);
                            nir_def *length = load_glob(
                                1, 32, nir_iadd(&b, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_TG_MEM_LENS), off), 4);
                            nir_def *start = nir_iand_imm(&b, nir_iadd_imm(&b, nir_load_var(&b, cursor), 15), -16);
                            store_glob(nir_u2u32(&b, start),
                                       nir_iadd(&b, nir_iadd_imm(&b, dst_cbuf_va, NV_ROOT_CBUF_TG_OFFSETS_OFFSET), off),
                                       4);
                            nir_def *bytes = nir_bcsel(&b, nir_ine_imm(&b, length, 0), length, nir_imm_int(&b, -1));
                            nir_store_var(&b, cursor, nir_iadd(&b, start, nir_u2u64(&b, bytes)), 1);
                            nir_store_var(&b, mask, nir_iand(&b, bits, nir_iadd_imm(&b, bits, -1)), 1);
                        }
                        nir_pop_loop(&b, nullptr);
                        nir_push_if(&b, nir_uge(&b, nir_u2u64(&b, limit), nir_load_var(&b, cursor)));

                        const auto dl = nak_get_qmd_dispatch_size_layout(&compiler->dev);
                        const auto cbl = nak_get_qmd_cbuf_desc_layout(&compiler->dev, 0);
                        nir_def *cb0_shifted = nir_ushr_imm(&b, dst_cbuf_va, cbl.addr_shift);

                        auto *cb_lo = nir_unpack_64_2x32_split_x(&b, cb0_shifted);
                        auto *cb_hi = nir_unpack_64_2x32_split_y(&b, cb0_shifted);
                        // Keep several reads in flight without holding the entire QMD in registers.
                        for (uint32_t base = 0; base < qmdBytes; base += batchBytes) {
                            nir_def *qmd[batchBytes / vecBytes];
                            for (uint32_t i = 0; i < batchBytes; i += vecBytes)
                                qmd[i / vecBytes] = load_template(4, 32, base + i);
                            for (uint32_t i = 0; i < batchBytes; i += vecBytes) {
                                const uint32_t off = base + i;
                                nir_def *v = qmd[i / vecBytes];
                                auto patch = [&](uint16_t start, uint16_t end, nir_def *value) {
                                    if (start / 8u < off || start / 8u >= off + vecBytes)
                                        return;
                                    const unsigned idx = start / 32u % 4u;
                                    auto *word = nir_channel(&b, v, idx);
                                    word = nir_bitfield_insert_imm(&b, word, value, start % 32u, end - start);
                                    v = nir_vector_insert_imm(&b, v, word, idx);
                                };
                                patch(dl.x_start, dl.x_end, groups[0]);
                                patch(dl.y_start, dl.y_end, groups[1]);
                                patch(dl.z_start, dl.z_end, groups[2]);
                                patch(dl.local_x_start, dl.local_x_end, local[0]);
                                patch(dl.local_y_start, dl.local_y_end, local[1]);
                                patch(dl.local_z_start, dl.local_z_end, local[2]);
                                patch(cbl.addr_lo_start, cbl.addr_lo_end, cb_lo);
                                patch(cbl.addr_hi_start, cbl.addr_hi_end, cb_hi);
                                store_glob(v, nir_iadd_imm(&b, dst_qmd_va, off), vecBytes);
                            }
                        }

                        // Only the first box of a command can need a barrier.
                        nir_def *want_bar =
                            nir_ior(&b,
                                    nir_ine_imm(&b, nir_iand_imm(&b, sflags, NV_ICB_FLAG_BARRIER), 0),
                                    nir_iand(&b,
                                             nir_ine_imm(&b, nir_iand_imm(&b, pflags, NV_ICB_COMPUTE_SERIAL), 0),
                                             nir_ine_imm(&b, cmd, 0)));
                        want_bar = nir_iand(&b, want_bar, nir_ieq_imm(&b, box, 0));
                        nir_def *hw_wfi = p32(offsetof(NVAirIcbComputePrepParams, hw_wfi));
                        nir_def *hw_inv = p32(offsetof(NVAirIcbComputePrepParams, hw_inv_cache));
                        nir_def *hw_pcas_a = p32(offsetof(NVAirIcbComputePrepParams, hw_pcas_a_hdr));
                        nir_def *hw_pcas_b = p32(offsetof(NVAirIcbComputePrepParams, hw_pcas_b_immd));

                        nir_def *push = nir_vec4(&b,
                                                 nir_bcsel(&b, want_bar, hw_wfi, hw_nop),
                                                 nir_bcsel(&b, want_bar, hw_inv, hw_nop),
                                                 hw_pcas_a,
                                                 nir_u2u32(&b, nir_ushr_imm(&b, dst_qmd_va, 8)));
                        store_glob(push, push_slot_va, vecBytes);
                        store_glob(hw_pcas_b, nir_iadd_imm(&b, push_slot_va, vecBytes), 4);
                        nir_pop_if(&b, nullptr);
                    }
                    nir_pop_if(&b, nullptr);
                    nir_pop_if(&b, nullptr);
                }
                nir_pop_if(&b, nullptr);
            }
            nir_pop_if(&b, nullptr);
        }
        nir_pop_if(&b, nullptr);
    } else if (kind == NVAIR_BUILTIN_ICB_RENDER_PREP_CS) {
        static_assert(NV_ICB_OFF_BUFS_A + NV_ROOT_CBUF_MAX_BUFFERS * 8 <= NV_ICB_OFF_BUFS_B);
        static_assert(NV_ICB_OFF_BUFS_B + NV_ROOT_CBUF_MAX_BUFFERS * 8 <= NV_ICB_OFF_TG_MEM_LENS);
        static_assert(NV_ICB_OFF_TG_MEM_LENS + NV_ROOT_CBUF_MAX_TG_BUFFERS * 4 <= NV_ICB_OFF_VTX_STRIDES);
        static_assert(NV_ICB_OFF_VTX_SIZES + NV_ROOT_CBUF_MAX_BUFFERS * sizeof(uint32_t) <= NV_ICB_OFF_VTX_STRIDES);
        static_assert(NV_ICB_OFF_VTX_STRIDES + NV_ROOT_CBUF_MAX_BUFFERS * 4 <= NV_ICB_OFF_PATCH);
        static_assert(NV_ICB_OFF_PATCH + sizeof(NVAirPatchDraw) <= NV_ICB_SLOT_BYTES);
        // Barrier, stencil references, stream bindings, two root buffers, draw setup and indexed draw.
        constexpr unsigned maxWords = 2 + 2 + 8 * NV_ROOT_CBUF_MAX_BUFFERS + 13 + 7 + 16;
        static_assert(maxWords <= NV_ICB_RENDER_PUSH_INHERIT_DW);
        static_assert(maxWords + NV_ICB_RENDER_TMPL_MAX_DWORDS <= NV_ICB_RENDER_PUSH_SWITCH_DW);
        nir->info.workgroup_size[0] = NVAIR_WARP_SIZE;
        nir->info.workgroup_size[1] = 1;
        nir->info.workgroup_size[2] = 1;

        nir_def *p_va = ldc_root(1, 64, NV_ROOT_CBUF_BUFFERS_OFFSET);
        auto p64 = [&](size_t off) { return load_glob(1, 64, nir_iadd_imm(&b, p_va, off), 8); };
        auto p32 = [&](size_t off) { return load_glob(1, 32, nir_iadd_imm(&b, p_va, off), 4); };

        nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
        nir_def *max_range = p32(offsetof(NVAirIcbRenderPrepParams, max_range));

        auto admittedTemplate = [&](nir_def *candidate, nir_def *inherit) {
            nir_def *table = p64(offsetof(NVAirIcbRenderPrepParams, admitted_templates_va));
            nir_def *entries = p32(offsetof(NVAirIcbRenderPrepParams, admitted_template_count));
            auto *match = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "admitted_template");
            auto *lo = nir_local_variable_create(b.impl, glsl_uint_type(), "lower");
            auto *hi = nir_local_variable_create(b.impl, glsl_uint_type(), "upper");
            nir_store_var(&b, match, nir_imm_int64(&b, 0), 1);
            nir_store_var(&b, lo, nir_imm_int(&b, 0), 1);
            nir_store_var(&b, hi, entries, 1);
            nir_push_if(&b, nir_iand(&b, nir_ine_imm(&b, table, 0), nir_ine_imm(&b, candidate, 0)));
            nir_push_loop(&b);
            nir_def *left = nir_load_var(&b, lo);
            nir_def *right = nir_load_var(&b, hi);
            nir_push_if(&b, nir_uge(&b, left, right));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, nullptr);
            nir_def *mid = nir_iadd(&b, left, nir_ushr_imm(&b, nir_isub(&b, right, left), 1));
            nir_def *offset = nir_imul_imm(&b, nir_u2u64(&b, mid), sizeof(uint64_t));
            nir_def *value = load_glob(1, 64, nir_iadd(&b, table, offset), alignof(uint64_t));
            // Inherited tables contain one exact address. Explicit IDs must name a whole registered slot.
            static_assert((NV_ICB_RENDER_TMPL_BYTES & (NV_ICB_RENDER_TMPL_BYTES - 1)) == 0);
            auto *delta = nir_isub(&b, candidate, value);
            auto *aligned = nir_ieq_imm(&b, nir_iand_imm(&b, delta, NV_ICB_RENDER_TMPL_BYTES - 1), 0);
            auto *inSlab = nir_iand(&b, aligned, nir_ult_imm(&b, delta, NV_ICB_TEMPLATE_SLAB_BYTES));
            nir_push_if(&b, nir_bcsel(&b, inherit, nir_ieq(&b, candidate, value), inSlab));
            auto *publication = load_glob(
                1, 64, nir_iadd_imm(&b, candidate, offsetof(NVAirIcbRenderTemplate, publication)), alignof(uint64_t));
            auto *shaders = nir_unpack_64_2x32_split_x(&b, publication);
            auto *scratch = nir_unpack_64_2x32_split_y(&b, publication);
            auto *ready =
                nir_iand(&b,
                         nir_ine_imm(&b, scratch, 0),
                         nir_uge(&b, p32(offsetof(NVAirIcbRenderPrepParams, scratch_bytes_per_warp)), scratch));
            ready =
                nir_iand(&b, ready, nir_uge(&b, p32(offsetof(NVAirIcbRenderPrepParams, shader_slab_count)), shaders));
            nir_store_var(&b, match, nir_bcsel(&b, nir_ior(&b, inherit, ready), candidate, nir_imm_int64(&b, 0)), 1);
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, nullptr);
            nir_def *below = nir_ult(&b, value, candidate);
            nir_store_var(&b, lo, nir_bcsel(&b, below, nir_iadd_imm(&b, mid, 1), left), 1);
            nir_store_var(&b, hi, nir_bcsel(&b, below, right, mid), 1);
            nir_pop_loop(&b, nullptr);
            nir_pop_if(&b, nullptr);
            return nir_load_var(&b, match);
        };

        nir_push_if(&b, nir_ult(&b, tid, max_range));
        {
            nir_def *icb_va = p64(offsetof(NVAirIcbRenderPrepParams, icb_va));
            nir_def *ind_range_va = p64(offsetof(NVAirIcbRenderPrepParams, indirect_range_va));
            nir_def *def_pipe_va = p64(offsetof(NVAirIcbRenderPrepParams, default_pipe_va));
            nir_def *def_vs_cb = p64(offsetof(NVAirIcbRenderPrepParams, default_vs_cbuf_va));
            nir_def *def_fs_cb = p64(offsetof(NVAirIcbRenderPrepParams, default_fs_cbuf_va));
            nir_def *out_push_va = p64(offsetof(NVAirIcbRenderPrepParams, out_push_va));
            nir_def *out_vs_pool = p64(offsetof(NVAirIcbRenderPrepParams, out_vs_cbuf_pool_va));
            nir_def *out_fs_pool = p64(offsetof(NVAirIcbRenderPrepParams, out_fs_cbuf_pool_va));
            nir_def *range_start = p32(offsetof(NVAirIcbRenderPrepParams, range_start));
            nir_def *range_len = p32(offsetof(NVAirIcbRenderPrepParams, range_len));
            nir_def *max_icb_cmds = p32(offsetof(NVAirIcbRenderPrepParams, max_icb_cmds));
            nir_def *pflags = p32(offsetof(NVAirIcbRenderPrepParams, flags));
            nir_def *slot_dws = p32(offsetof(NVAirIcbRenderPrepParams, slot_push_dwords));
            nir_def *hw_nop = p32(offsetof(NVAirIcbRenderPrepParams, hw_nop));

            nir_variable *loc_v = nir_local_variable_create(b.impl, glsl_uint_type(), "loc");
            nir_variable *len_v = nir_local_variable_create(b.impl, glsl_uint_type(), "len");
            nir_store_var(&b, loc_v, range_start, 1);
            nir_store_var(&b, len_v, range_len, 1);
            nir_push_if(&b, nir_ine_imm(&b, ind_range_va, 0));
            {
                nir_def *rl = load_glob(2, 32, ind_range_va, 4);
                nir_store_var(&b, loc_v, nir_channel(&b, rl, 0), 1);
                nir_store_var(&b, len_v, nir_umin(&b, nir_channel(&b, rl, 1), max_range), 1);
            }
            nir_pop_if(&b, nullptr);

            nir_def *push_slot_va = nir_iadd(
                &b, out_push_va, nir_imul(&b, nir_u2u64(&b, tid), nir_ishl_imm(&b, nir_u2u64(&b, slot_dws), 2)));

            // Pre-fill entire slot pushbuffer with NO_OPERATION so empty/shorter slots execute cleanly.
            nir_variable *ni = nir_local_variable_create(b.impl, glsl_uint_type(), "ni");
            nir_store_var(&b, ni, nir_imm_int(&b, 0), 1);
            nir_push_loop(&b);
            {
                nir_def *i = nir_load_var(&b, ni);
                nir_push_if(&b, nir_uge(&b, i, slot_dws));
                nir_jump(&b, nir_jump_break);
                nir_pop_if(&b, nullptr);
                store_glob(hw_nop, nir_iadd(&b, push_slot_va, nir_ishl_imm(&b, nir_u2u64(&b, i), 2)), 4);
                nir_store_var(&b, ni, nir_iadd_imm(&b, i, 1), 1);
            }
            nir_pop_loop(&b, nullptr);

            nir_def *loc = nir_load_var(&b, loc_v);
            nir_def *len = nir_load_var(&b, len_v);
            nir_def *cmd_idx = nir_iadd(&b, loc, tid);
            nir_def *in_bounds = nir_iand(
                &b,
                nir_ult(&b, tid, len),
                nir_iand(&b, nir_ult(&b, loc, max_icb_cmds), nir_ult(&b, tid, nir_isub(&b, max_icb_cmds, loc))));

            nir_push_if(&b, in_bounds);
            {
                nir_def *slot_va = nir_iadd(
                    &b,
                    icb_va,
                    nir_iadd_imm(&b, nir_ishl_imm(&b, nir_u2u64(&b, cmd_idx), NV_ICB_SLOT_SHIFT), NV_ICB_HEADER_BYTES));
                auto *cmd_type = icb_field(slot_va, NV_ICB_OFF_CMD_TYPE);
                auto *types = icb_field(icb_va, offsetof(NVAirIcbHeader, command_types));
                auto *indexed_patch =
                    icb_command(types, cmd_type, NV_ICB_CMD_PATCH_INDEXED, NV_ICB_ALLOW_PATCH_INDEXED);
                auto *patch =
                    nir_ior(&b, indexed_patch, icb_command(types, cmd_type, NV_ICB_CMD_PATCH, NV_ICB_ALLOW_PATCH));
                // Patch indexing is a TES fetch. The hardware draws one non-indexed vertex per patch.
                auto *is_draw = nir_ior(&b, patch, icb_command(types, cmd_type, NV_ICB_CMD_DRAW, NV_ICB_ALLOW_DRAW));
                auto *is_draw_idx = icb_command(types, cmd_type, NV_ICB_CMD_DRAW_INDEXED, NV_ICB_ALLOW_DRAW_INDEXED);
                auto *bmask_a = icb_field(slot_va, NV_ICB_OFF_BUF_MASK_A);
                auto *bmask_b = icb_field(slot_va, NV_ICB_OFF_BUF_MASK_B);
                auto *bindings =
                    nir_iand(&b,
                             icb_bindings(icb_va, bmask_a, offsetof(NVAirIcbHeader, max_vertex_bindings)),
                             icb_bindings(icb_va, bmask_b, offsetof(NVAirIcbHeader, max_fragment_bindings)));
                nir_push_if(&b, nir_iand(&b, bindings, nir_ior(&b, is_draw, is_draw_idx)));
                {
                    nir_def *sflags = load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_FLAGS), 4);
                    nir_def *pipe_id = load_glob(1, 64, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_PIPELINE_ID), 8);
                    nir_def *prim_type = load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_P0), 4);
                    nir_def *idx_type = load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_P1), 4);
                    nir_def *p2 = load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_P2), 4);
                    nir_def *p3 = load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_P3), 4);
                    nir_def *inst_cnt = load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_P4), 4);
                    nir_def *base_vtx = load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_P5), 4);
                    nir_def *base_inst = load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_P6), 4);
                    nir_def *idx_va = load_glob(1, 64, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_INDEX_VA), 8);
                    nir_def *idx_sz = load_glob(1, 64, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_INDEX_SIZE), 8);

                    nir_def *cnt = nir_bcsel(&b, is_draw_idx, p2, p3);
                    nir_def *valid_draw = nir_iand(&b,
                                                   nir_iand(&b, nir_ine_imm(&b, cnt, 0), nir_ine_imm(&b, inst_cnt, 0)),
                                                   nir_ior(&b, is_draw, nir_ine_imm(&b, idx_va, 0)));

                    nir_def *inherit_pipe =
                        nir_ine_imm(&b, nir_iand_imm(&b, pflags, NV_ICB_RENDER_INHERIT_PIPELINE), 0);
                    nir_def *inherit_bufs = nir_ine_imm(&b, nir_iand_imm(&b, pflags, NV_ICB_RENDER_INHERIT_BUFFERS), 0);
                    nir_def *has_pipe = nir_iand(&b,
                                                 nir_ine_imm(&b, nir_iand_imm(&b, sflags, NV_ICB_FLAG_HAS_PIPELINE), 0),
                                                 nir_ine_imm(&b, pipe_id, 0));
                    nir_def *do_switch_pipe = nir_iand(&b, nir_inot(&b, inherit_pipe), has_pipe);
                    auto *candidate = icb_pipeline(&b, inherit_pipe, has_pipe, pipe_id, def_pipe_va);
                    nir_def *active_pipe = admittedTemplate(candidate, inherit_pipe);
                    // A late ID can exceed the registered backing or scratch of this segment.
                    auto *miss = nir_iand(&b, nir_ine_imm(&b, candidate, 0), nir_ieq_imm(&b, active_pipe, 0));
                    nir_push_if(&b, nir_iand(&b, valid_draw, nir_iand(&b, do_switch_pipe, miss)));
                    auto *error = p64(offsetof(NVAirIcbRenderPrepParams, admission_error_va));
                    nir_global_atomic(&b, 32, error, nir_imm_int(&b, 1), ACCESS_COHERENT, nir_atomic_op_ior);
                    nir_pop_if(&b, nullptr);

                    nir_variable *count = nir_local_variable_create(b.impl, glsl_uint_type(), "template_count");
                    nir_store_var(&b, count, nir_imm_int(&b, 0), 1);
                    nir_push_if(&b, nir_ine_imm(&b, active_pipe, 0));
                    auto fieldMatches = [&](nir_def *requested, nir_def *attachment) {
                        return nir_ior(&b, nir_ieq_imm(&b, requested, 0), nir_ieq(&b, requested, attachment));
                    };
                    auto templateWord = [&](size_t offset) {
                        return load_glob(1, 32, nir_iadd_imm(&b, active_pipe, offset), sizeof(uint32_t));
                    };
                    nir_def *matches = nir_ieq(&b,
                                               templateWord(offsetof(NVAirIcbRenderTemplate, sample_count)),
                                               p32(offsetof(NVAirIcbRenderPrepParams, sample_count)));
                    static_assert(sizeof(NVAirRenderTargetFormats) == (NVAIR_MAX_COLOR_TARGETS + 2) * sizeof(uint16_t));
                    static_assert(sizeof(NVAirRenderTargetFormats) % sizeof(uint32_t) == 0);
                    for (size_t off = 0; off < sizeof(NVAirRenderTargetFormats); off += sizeof(uint32_t)) {
                        nir_def *formats = templateWord(offsetof(NVAirIcbRenderTemplate, formats) + off);
                        nir_def *pass = p32(offsetof(NVAirIcbRenderPrepParams, formats) + off);
                        nir_def *lo =
                            fieldMatches(nir_unpack_32_2x16_split_x(&b, formats), nir_unpack_32_2x16_split_x(&b, pass));
                        nir_def *hi =
                            fieldMatches(nir_unpack_32_2x16_split_y(&b, formats), nir_unpack_32_2x16_split_y(&b, pass));
                        matches = nir_iand(&b, matches, nir_iand(&b, lo, hi));
                    }
                    auto patchWord = [&](size_t offset) {
                        return load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_PATCH + offset), sizeof(uint32_t));
                    };
                    auto *is_tess = nir_ine_imm(&b, templateWord(offsetof(NVAirIcbRenderTemplate, patch_enabled)), 0);
                    matches = nir_iand(&b, matches, nir_ieq(&b, is_tess, patch));
                    auto *index_bytes = templateWord(offsetof(NVAirIcbRenderTemplate, patch.index_bytes));
                    auto *compatible =
                        nir_iand(&b,
                                 nir_ieq(&b, idx_type, templateWord(offsetof(NVAirIcbRenderTemplate, patch.points))),
                                 nir_ieq(&b, indexed_patch, nir_ine_imm(&b, index_bytes, 0)));
                    auto patchScale = [&] {
                        auto *enabled = templateWord(offsetof(NVAirIcbRenderTemplate, patch.scale_enabled));
                        auto *encoded = nir_ine_imm(&b, nir_iand_imm(&b, sflags, NV_ICB_FLAG_HAS_PATCH_SCALE), 0);
                        auto *value = nir_bcsel(&b,
                                                encoded,
                                                patchWord(offsetof(NVAirPatchDraw, scale)),
                                                p32(offsetof(NVAirIcbRenderPrepParams, factor_scale)));
                        return nir_bcsel(&b, nir_ine_imm(&b, enabled, 0), value, nir_imm_float(&b, 1));
                    };
                    auto *scale = patchScale();
                    compatible = nir_iand(
                        &b,
                        compatible,
                        nir_iand(&b,
                                 nir_flt(&b, nir_imm_float(&b, 0), scale),
                                 nir_flt(&b, scale, nir_imm_float(&b, std::numeric_limits<float>::infinity()))));
                    // Check the last record before emitting any draw. Both products can exceed 32 bits.
                    auto *last_patch = nir_iadd(&b, p2, nir_iadd_imm(&b, p3, -1));
                    auto *last_instance = nir_iadd(&b, base_inst, nir_iadd_imm(&b, inst_cnt, -1));
                    compatible =
                        nir_iand(&b,
                                 compatible,
                                 nir_iand(&b, nir_uge(&b, last_patch, p2), nir_uge(&b, last_instance, base_inst)));
                    auto *patch_offset = nir_umul_2x32_64(
                        &b, last_patch, templateWord(offsetof(NVAirIcbRenderTemplate, patch.patch_stride)));
                    auto *instance_stride = nir_bcsel(
                        &b,
                        nir_ine_imm(&b, templateWord(offsetof(NVAirIcbRenderTemplate, patch.per_instance)), 0),
                        patchWord(offsetof(NVAirPatchDraw, instance_stride)),
                        nir_imm_int(&b, 0));
                    auto *instance_offset = nir_umul_2x32_64(&b, last_instance, instance_stride);
                    auto *available = nir_u2u64(&b, patchWord(offsetof(NVAirPatchDraw, factor_bytes)));
                    auto *record_bytes =
                        nir_u2u64(&b, templateWord(offsetof(NVAirIcbRenderTemplate, patch.factor_bytes)));
                    auto *end = nir_iadd(&b, patch_offset, record_bytes);
                    compatible = nir_iand(&b,
                                          compatible,
                                          nir_iand(&b,
                                                   nir_uge(&b, available, end),
                                                   nir_uge(&b, nir_isub(&b, available, end), instance_offset)));
                    // Remapped point indices are checked at the TES fetch.
                    auto *remapped = nir_ine_imm(&b, patchWord(offsetof(NVAirPatchDraw, patch_count)), 0);
                    auto *point_stride = nir_imul(&b, idx_type, index_bytes);
                    auto *point_offset =
                        nir_umul_2x32_64(&b, nir_bcsel(&b, remapped, nir_imm_int(&b, 0), last_patch), point_stride);
                    auto *point_end = nir_iadd(&b, point_offset, nir_u2u64(&b, point_stride));
                    compatible = nir_iand(
                        &b,
                        compatible,
                        nir_uge(&b, nir_u2u64(&b, patchWord(offsetof(NVAirPatchDraw, point_count))), point_end));
                    auto *misaligned =
                        nir_iand(&b, patchWord(offsetof(NVAirPatchDraw, points)), nir_iadd_imm(&b, index_bytes, -1));
                    compatible = nir_iand(&b, compatible, nir_ieq_imm(&b, misaligned, 0));
                    matches = nir_iand(&b, matches, nir_ior(&b, nir_inot(&b, patch), compatible));
                    // A rejected template leaves the prefilled NOP slot untouched.
                    nir_def *words = load_glob(1, 32, active_pipe, sizeof(uint32_t));
                    nir_store_var(&b, count, nir_bcsel(&b, matches, words, nir_imm_int(&b, 0)), 1);
                    nir_pop_if(&b, nullptr);
                    nir_def *dw_cnt = nir_load_var(&b, count);
                    nir_def *valid_template = nir_iand(
                        &b, nir_ine_imm(&b, dw_cnt, 0), nir_ult_imm(&b, dw_cnt, NV_ICB_RENDER_TMPL_MAX_DWORDS + 1));
                    nir_def *needed =
                        nir_iadd_imm(&b, nir_bcsel(&b, do_switch_pipe, dw_cnt, nir_imm_int(&b, 0)), maxWords);
                    valid_draw = nir_iand(
                        &b,
                        valid_draw,
                        nir_iand(&b,
                                 valid_template,
                                 nir_iand(&b, nir_ior(&b, inherit_pipe, has_pipe), nir_uge(&b, slot_dws, needed))));
                    nir_push_if(&b, valid_draw);
                    {
                        nir_def *dst_vs_cb =
                            nir_iadd(&b, out_vs_pool, nir_imul_imm(&b, nir_u2u64(&b, tid), NV_ROOT_CBUF_TOTAL_SIZE));
                        nir_def *dst_fs_cb =
                            nir_iadd(&b, out_fs_pool, nir_imul_imm(&b, nir_u2u64(&b, tid), NV_ROOT_CBUF_TOTAL_SIZE));

                        // Copy VS and FS root cbufs.
                        nir_variable *ci = nir_local_variable_create(b.impl, glsl_uint_type(), "ci");
                        nir_store_var(&b, ci, nir_imm_int(&b, 0), 1);
                        nir_push_loop(&b);
                        {
                            nir_def *i = nir_load_var(&b, ci);
                            nir_push_if(&b, nir_uge_imm(&b, i, NV_ROOT_CBUF_TOTAL_SIZE / 4u));
                            nir_jump(&b, nir_jump_break);
                            nir_pop_if(&b, nullptr);
                            nir_def *boff = nir_ishl_imm(&b, nir_u2u64(&b, i), 2);
                            nir_def *is_buf_region = is_buffer_word(i);
                            nir_def *clear_buf = nir_iand(&b, nir_inot(&b, inherit_bufs), is_buf_region);
                            nir_def *vdw = load_glob(1, 32, nir_iadd(&b, def_vs_cb, boff), 4);
                            nir_def *fdw = load_glob(1, 32, nir_iadd(&b, def_fs_cb, boff), 4);
                            store_glob(
                                nir_bcsel(&b, clear_buf, nir_imm_int(&b, 0), vdw), nir_iadd(&b, dst_vs_cb, boff), 4);
                            store_glob(
                                nir_bcsel(&b, clear_buf, nir_imm_int(&b, 0), fdw), nir_iadd(&b, dst_fs_cb, boff), 4);
                            nir_store_var(&b, ci, nir_iadd_imm(&b, i, 1), 1);
                        }
                        nir_pop_loop(&b, nullptr);

                        auto copyField = [&](nir_def *dst, size_t dstOff, size_t srcOff, unsigned n) {
                            for (unsigned k = 0; k < n; k += 4)
                                store_glob(templateWord(srcOff + k), nir_iadd_imm(&b, dst, dstOff + k), 4);
                        };
                        nir_push_if(&b, patch);
                        {
                            auto storePatch = [&](size_t offset, nir_def *value) {
                                store_glob(value,
                                           nir_iadd_imm(&b, dst_vs_cb, NV_ROOT_CBUF_TG_OFFSETS_OFFSET + offset),
                                           sizeof(uint32_t));
                            };
                            for (size_t off = 0; off < offsetof(NVAirPatchDraw, point_count); off += sizeof(uint32_t))
                                storePatch(off, patchWord(off));
                            auto *bytes = templateWord(offsetof(NVAirIcbRenderTemplate, patch.index_bytes));
                            auto *shift = nir_bcsel(
                                &b, nir_ieq_imm(&b, bytes, sizeof(uint32_t)), nir_imm_int(&b, 2), nir_imm_int(&b, 1));
                            storePatch(offsetof(NVAirPatchDraw, point_count),
                                       nir_ushr(&b, patchWord(offsetof(NVAirPatchDraw, point_count)), shift));
                            storePatch(offsetof(NVAirPatchDraw, patch_stride),
                                       templateWord(offsetof(NVAirIcbRenderTemplate, patch.patch_stride)));
                            auto *per_instance = templateWord(offsetof(NVAirIcbRenderTemplate, patch.per_instance));
                            storePatch(offsetof(NVAirPatchDraw, instance_stride),
                                       nir_bcsel(&b,
                                                 nir_ine_imm(&b, per_instance, 0),
                                                 patchWord(offsetof(NVAirPatchDraw, instance_stride)),
                                                 nir_imm_int(&b, 0)));
                            storePatch(offsetof(NVAirPatchDraw, scale), patchScale());
                            storePatch(offsetof(NVAirPatchDraw, max_factor),
                                       templateWord(offsetof(NVAirIcbRenderTemplate, patch.max_factor)));
                            storePatch(offsetof(NVAirPatchDraw, power_of_two),
                                       templateWord(offsetof(NVAirIcbRenderTemplate, patch.power_of_two)));
                        }
                        nir_pop_if(&b, nullptr);
                        nir_def *samples = templateWord(offsetof(NVAirIcbRenderTemplate, sample_count));
                        store_glob(nir_umax(&b, samples, nir_imm_int(&b, 1)),
                                   nir_iadd_imm(&b, dst_fs_cb, NV_ROOT_CBUF_SAMPLE_COUNT_OFFSET),
                                   sizeof(uint32_t));
                        copyField(dst_fs_cb,
                                  NV_ROOT_CBUF_SAMPLE_MASKS_OFFSET,
                                  offsetof(NVAirIcbRenderTemplate, sample_masks),
                                  16);
                        nir_push_if(&b, nir_ior(&b, do_switch_pipe, nir_inot(&b, inherit_bufs)));
                        copyField(
                            dst_vs_cb, NV_ROOT_CBUF_RODATA_VA_OFFSET, offsetof(NVAirIcbRenderTemplate, vs_rodata), 8);
                        copyField(
                            dst_fs_cb, NV_ROOT_CBUF_RODATA_VA_OFFSET, offsetof(NVAirIcbRenderTemplate, fs_rodata), 8);
                        copyField(dst_vs_cb,
                                  NV_ROOT_CBUF_INLINE_SAMPLERS_OFFSET,
                                  offsetof(NVAirIcbRenderTemplate, vs_inline),
                                  sizeof(NVAirIcbRenderTemplate::vs_inline));
                        copyField(dst_fs_cb,
                                  NV_ROOT_CBUF_INLINE_SAMPLERS_OFFSET,
                                  offsetof(NVAirIcbRenderTemplate, fs_inline),
                                  sizeof(NVAirIcbRenderTemplate::fs_inline));
                        nir_pop_if(&b, nullptr);
                        // Apply vertex (bufs_a) and fragment (bufs_b) buffer overrides.
                        bmask_a = nir_bcsel(&b, inherit_bufs, nir_imm_int(&b, 0), bmask_a);
                        bmask_b = nir_bcsel(&b, inherit_bufs, nir_imm_int(&b, 0), bmask_b);
                        nir_variable *bi = nir_local_variable_create(b.impl, glsl_uint_type(), "bi");
                        nir_store_var(&b, bi, nir_imm_int(&b, 0), 1);
                        nir_push_loop(&b);
                        {
                            nir_def *i = nir_load_var(&b, bi);
                            nir_push_if(&b, nir_uge_imm(&b, i, NV_ROOT_CBUF_MAX_BUFFERS));
                            nir_jump(&b, nir_jump_break);
                            nir_pop_if(&b, nullptr);
                            nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, nir_ushr(&b, bmask_a, i), 1u), 0));
                            {
                                copy_icb_input(slot_va, dst_vs_cb, i, pflags, true);
                            }
                            nir_pop_if(&b, nullptr);
                            nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, nir_ushr(&b, bmask_b, i), 1u), 0));
                            {
                                nir_def *bva = load_glob(1,
                                                         64,
                                                         nir_iadd(&b,
                                                                  nir_iadd_imm(&b, slot_va, NV_ICB_OFF_BUFS_B),
                                                                  nir_ishl_imm(&b, nir_u2u64(&b, i), 3)),
                                                         8);
                                store_glob(bva, nir_iadd(&b, dst_fs_cb, nir_ishl_imm(&b, nir_u2u64(&b, i), 3)), 8);
                                store_glob(
                                    nir_bcsel(
                                        &b, nir_ine_imm(&b, bva, 0), nir_imm_int(&b, UINT32_MAX), nir_imm_int(&b, 0)),
                                    nir_iadd(&b,
                                             nir_iadd_imm(&b, dst_fs_cb, NV_ROOT_CBUF_BUFFER_SIZES_OFFSET),
                                             nir_ishl_imm(&b, nir_u2u64(&b, i), 2)),
                                    4);
                            }
                            nir_pop_if(&b, nullptr);
                            nir_store_var(&b, bi, nir_iadd_imm(&b, i, 1), 1);
                        }
                        nir_pop_loop(&b, nullptr);

                        store_glob(nir_bcsel(&b, is_draw_idx, base_vtx, p2),
                                   nir_iadd_imm(&b, dst_vs_cb, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 0),
                                   4);
                        store_glob(base_inst, nir_iadd_imm(&b, dst_vs_cb, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 4), 4);
                        store_glob(tid, nir_iadd_imm(&b, dst_vs_cb, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 8), 4);
                        store_glob(tid, nir_iadd_imm(&b, dst_fs_cb, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 8), 4);

                        nir_variable *pcur = nir_local_variable_create(b.impl, glsl_uint_type(), "pcur");
                        nir_store_var(&b, pcur, nir_imm_int(&b, 0), 1);
                        auto emit_dw = [&](nir_def *dw) {
                            nir_def *c = nir_load_var(&b, pcur);

                            store_glob(dw, nir_iadd(&b, push_slot_va, nir_ishl_imm(&b, nir_u2u64(&b, c), 2)), 4);
                            nir_store_var(&b, pcur, nir_iadd_imm(&b, c, 1), 1);
                        };

                        // Optional per-command render barrier.
                        nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, sflags, NV_ICB_FLAG_BARRIER), 0));
                        {
                            emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_wfi)));
                            emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_inv_cache)));
                        }
                        nir_pop_if(&b, nullptr);

                        // Optional render pipeline state switch from pre-encoded template.
                        nir_push_if(&b, do_switch_pipe);
                        {
                            // A preceding template may have supplied its own stencil reference.
                            emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_stencil_front)));
                            emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_stencil_back)));
                            nir_variable *pi = nir_local_variable_create(b.impl, glsl_uint_type(), "pi");
                            nir_store_var(&b, pi, nir_imm_int(&b, 0), 1);
                            nir_push_loop(&b);
                            {
                                nir_def *i = nir_load_var(&b, pi);
                                nir_push_if(&b, nir_uge(&b, i, dw_cnt));
                                nir_jump(&b, nir_jump_break);
                                nir_pop_if(&b, nullptr);
                                nir_def *dw =
                                    load_glob(1,
                                              32,
                                              nir_iadd(&b,
                                                       nir_iadd_imm(&b, active_pipe, NV_ICB_RENDER_TMPL_DWORDS_OFF),
                                                       nir_ishl_imm(&b, nir_u2u64(&b, i), 2)),
                                              4);
                                emit_dw(dw);
                                nir_store_var(&b, pi, nir_iadd_imm(&b, i, 1), 1);
                            }
                            nir_pop_loop(&b, nullptr);
                        }
                        nir_pop_if(&b, nullptr);

                        // Update hardware vertex streams for any vertex buffer bound in slot or switched pipeline.
                        nir_push_if(&b, nir_ine_imm(&b, active_pipe, 0));
                        {
                            nir_def *smask =
                                load_glob(1, 32, nir_iadd_imm(&b, active_pipe, NV_ICB_RENDER_TMPL_STRM_MASK_OFF), 4);
                            nir_def *upd_mask =
                                nir_bcsel(&b, nir_iand(&b, inherit_pipe, inherit_bufs), nir_imm_int(&b, 0), smask);
                            nir_push_if(&b, nir_ine_imm(&b, upd_mask, 0));
                            {
                                nir_variable *si = nir_local_variable_create(b.impl, glsl_uint_type(), "si");
                                nir_store_var(&b, si, nir_imm_int(&b, 0), 1);
                                nir_push_loop(&b);
                                {
                                    nir_def *i = nir_load_var(&b, si);
                                    nir_push_if(&b, nir_uge_imm(&b, i, NV_ROOT_CBUF_MAX_BUFFERS));
                                    nir_jump(&b, nir_jump_break);
                                    nir_pop_if(&b, nullptr);
                                    nir_push_if(&b,
                                                nir_ine_imm(&b, nir_iand_imm(&b, nir_ushr(&b, upd_mask, i), 1u), 0));
                                    {
                                        nir_def *bva = load_glob(
                                            1, 64, nir_iadd(&b, dst_vs_cb, nir_ishl_imm(&b, nir_u2u64(&b, i), 3)), 8);

                                        nir_def *i4 = nir_ishl_imm(&b, nir_u2u64(&b, i), 2);
                                        auto *layout = load_glob(
                                            1,
                                            32,
                                            nir_iadd(
                                                &b, nir_iadd_imm(&b, active_pipe, NV_ICB_RENDER_TMPL_STRIDES_OFF), i4),
                                            4);
                                        auto *binding = load_glob(
                                            1,
                                            32,
                                            nir_iadd(&b,
                                                     nir_iadd_imm(&b, dst_vs_cb, NV_ROOT_CBUF_ATTRIBUTE_STRIDES_OFFSET),
                                                     i4),
                                            4);
                                        auto *stride =
                                            nir_bcsel(&b,
                                                      nir_ieq_imm(&b, layout, NVAIR_ATTRIBUTE_STRIDE_DYNAMIC),
                                                      binding,
                                                      layout);
                                        nir_def *raw_sz = load_glob(
                                            1,
                                            32,
                                            nir_iadd(
                                                &b, nir_iadd_imm(&b, dst_vs_cb, NV_ROOT_CBUF_BUFFER_SIZES_OFFSET), i4),
                                            4);
                                        nir_def *enabled =
                                            nir_iand(&b, nir_ine_imm(&b, bva, 0), nir_ine_imm(&b, raw_sz, 0));
                                        enabled = nir_iand(
                                            &b,
                                            enabled,
                                            nir_uge(&b,
                                                    nir_imm_int(&b, DRF_MASK(NV9097_SET_VERTEX_STREAM_A_FORMAT_STRIDE)),
                                                    stride));
                                        auto *fmt_val = nir_bcsel(
                                            &b,
                                            enabled,
                                            nir_ior_imm(
                                                &b, stride, DRF_SMASK(NV9097_SET_VERTEX_STREAM_A_FORMAT_ENABLE)),
                                            nir_imm_int(&b, 0));
                                        emit_dw(load_glob(
                                            1,
                                            32,
                                            nir_iadd(&b,
                                                     nir_iadd_imm(
                                                         &b, p_va, offsetof(NVAirIcbRenderPrepParams, hw_vs_fmt_hdr)),
                                                     i4),
                                            4));
                                        emit_dw(fmt_val);
                                        emit_dw(load_glob(
                                            1,
                                            32,
                                            nir_iadd(&b,
                                                     nir_iadd_imm(
                                                         &b, p_va, offsetof(NVAirIcbRenderPrepParams, hw_vs_loc_hdr)),
                                                     i4),
                                            4));
                                        emit_dw(nir_unpack_64_2x32_split_y(&b, bva));
                                        emit_dw(nir_unpack_64_2x32_split_x(&b, bva));
                                        emit_dw(load_glob(
                                            1,
                                            32,
                                            nir_iadd(&b,
                                                     nir_iadd_imm(
                                                         &b, p_va, offsetof(NVAirIcbRenderPrepParams, hw_vs_lim_hdr)),
                                                     i4),
                                            4));
                                        emit_dw(nir_imm_int(&b, 0));
                                        emit_dw(raw_sz);
                                    }
                                    nir_pop_if(&b, nullptr);
                                    nir_store_var(&b, si, nir_iadd_imm(&b, i, 1), 1);
                                }
                                nir_pop_loop(&b, nullptr);
                            }
                            nir_pop_if(&b, nullptr);
                        }
                        nir_pop_if(&b, nullptr);

                        // Bind per-slot VS and FS root cbufs (direct GPU VA, no inline copy).
                        nir_def *cb_sel_hdr = p32(offsetof(NVAirIcbRenderPrepParams, hw_cb_sel_hdr));
                        nir_def *cb_sz = p32(offsetof(NVAirIcbRenderPrepParams, hw_cb_size));
                        emit_dw(cb_sel_hdr);
                        emit_dw(cb_sz);
                        emit_dw(nir_unpack_64_2x32_split_y(&b, dst_vs_cb));
                        emit_dw(nir_unpack_64_2x32_split_x(&b, dst_vs_cb));
                        emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_cb_bind_vs)));
                        nir_push_if(&b, patch);
                        emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_cb_bind_tcs)));
                        emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_cb_bind_tes)));
                        nir_pop_if(&b, nullptr);

                        emit_dw(cb_sel_hdr);
                        emit_dw(cb_sz);
                        emit_dw(nir_unpack_64_2x32_split_y(&b, dst_fs_cb));
                        emit_dw(nir_unpack_64_2x32_split_x(&b, dst_fs_cb));
                        emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_cb_bind_fs)));
                        emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_cb_inv_nowfi)));

                        // Topology + global base vertex / base instance.
                        nir_def *pt_clamped = nir_umin(&b, prim_type, nir_imm_int(&b, 4u));
                        nir_def *topo_dw =
                            load_glob(1,
                                      32,
                                      nir_iadd(&b,
                                               nir_iadd_imm(&b, p_va, offsetof(NVAirIcbRenderPrepParams, hw_topo)),
                                               nir_ishl_imm(&b, nir_u2u64(&b, pt_clamped), 2)),
                                      4);
                        emit_dw(nir_bcsel(&b, patch, p32(offsetof(NVAirIcbRenderPrepParams, hw_topo[5])), topo_dw));
                        emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_base_vtx_hdr)));
                        nir_def *hw_base = nir_bcsel(&b, is_draw_idx, base_vtx, nir_imm_int(&b, 0));
                        emit_dw(hw_base);
                        emit_dw(ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET));
                        emit_dw(hw_base);
                        emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_base_inst_hdr)));
                        emit_dw(base_inst);

                        nir_push_if(&b, is_draw_idx);
                        {
                            emit_dw(ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 4));
                            emit_dw(ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 8));
                            nir_def *restart = nir_bcsel(
                                &b, nir_ieq_imm(&b, idx_type, 0), nir_imm_int(&b, UINT16_MAX), nir_imm_int(&b, -1));
                            emit_dw(
                                nir_bcsel(&b,
                                          nir_ine_imm(&b, nir_iand_imm(&b, pflags, NV_ICB_RENDER_RESTART_OVERRIDE), 0),
                                          ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 12),
                                          restart));
                            emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_idx_va_hdr)));
                            emit_dw(nir_unpack_64_2x32_split_y(&b, idx_va));
                            emit_dw(nir_unpack_64_2x32_split_x(&b, idx_va));
                            emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_idx_sz_hdr)));
                            emit_dw(nir_unpack_64_2x32_split_y(&b, idx_sz));
                            emit_dw(nir_unpack_64_2x32_split_x(&b, idx_sz));
                            nir_def *ie_dw = nir_bcsel(&b,
                                                       nir_ieq_imm(&b, idx_type, 0u),
                                                       p32(offsetof(NVAirIcbRenderPrepParams, hw_idx_u16)),
                                                       p32(offsetof(NVAirIcbRenderPrepParams, hw_idx_u32)));
                            emit_dw(ie_dw);
                            emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_draw_ctrl_hdr)));
                            emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_draw_ctrl_a)));
                            emit_dw(inst_cnt);
                            emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_draw_idx_be_hdr)));
                            emit_dw(nir_imm_int(&b, 0));
                            emit_dw(p2);
                        }
                        nir_push_else(&b, nullptr);
                        {
                            emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_draw_ctrl_hdr)));
                            emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_draw_ctrl_a)));
                            emit_dw(inst_cnt);
                            emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_draw_vtx_be_hdr)));
                            emit_dw(p2);
                            emit_dw(p3);
                        }
                        nir_pop_if(&b, nullptr);
                    }
                    nir_pop_if(&b, nullptr);
                }
                nir_pop_if(&b, nullptr);
            }
            nir_pop_if(&b, nullptr);
        }
        nir_pop_if(&b, nullptr);
    } else if (kind == NVAIR_BUILTIN_BUFFER_COPY_CS || kind == NVAIR_BUILTIN_BUFFER_FILL_CS) {
        nir->info.workgroup_size[0] = NVAIR_BLIT_WORKGROUP_THREADS;
        nir->info.workgroup_size[1] = 1;
        nir->info.workgroup_size[2] = 1;

        using Params = NVAirBufferBlitParams;
        nir_def *dst_va = ldc_root(1, 64, offsetof(Params, dst_va));
        nir_def *count = ldc_root(1, 32, offsetof(Params, vec4_count));
        nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
        nir_push_if(&b, nir_ult(&b, gid, count));
        {
            nir_def *off = nir_ishl_imm(&b, nir_u2u64(&b, gid), 4);
            nir_def *val;
            if (kind == NVAIR_BUILTIN_BUFFER_COPY_CS) {
                nir_def *src_va = ldc_root(1, 64, offsetof(Params, src_va));
                val = load_glob(4, 32, nir_iadd(&b, src_va, off), 16);
            } else {
                val = nir_replicate(&b, ldc_root(1, 32, offsetof(Params, fill)), 4);
            }
            store_glob(val, nir_iadd(&b, dst_va, off), 16);
        }
        nir_pop_if(&b, nullptr);
    }

    nir_lower_vars_to_ssa(nir);
    nir_opt_copy_prop(nir);
    nir_opt_constant_folding(nir);
    nir_opt_dce(nir);
    nir_shader_gather_info(nir, b.impl);

    if (nir->info.stage == MESA_SHADER_FRAGMENT) {
        if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_ID) ||
            BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_POS) ||
            nir->info.fs.uses_sample_qualifier) {
            nir->info.fs.uses_sample_shading = true;
        }
    }

    std::string verr;
    NVAirStatus vst = nvair::nvair_validate_nir_for_nak(nir, &compiler->dev, false, verr, compiler->matrix_k);
    if (vst != NVAIR_OK) {
        ralloc_free(nir);
        *out_result = &nvair::alloc_error_result(vst, compiler->dev.sm, verr)->pub;
        return vst;
    }

    nak_preprocess_nir(nir, compiler->nak);

    // Split 64-bit phis into 32-bit halves so late peephole_select inside NAK postprocess
    // cannot synthesize 64-bit bcsel after nir_lower_int64 has already run.
    nvair::split_64bit_phis_to_u32(nir);
    nir_lower_compute_system_values_options csv_options {};
    csv_options.lower_local_invocation_index = mesa_shader_stage_is_compute(nir->info.stage);
    nir_lower_compute_system_values(nir, &csv_options);
    nir_shader_intrinsics_pass(nir, nvair::lower_nvair_sysval_intrin, nir_metadata_control_flow, nullptr);
    nak_lower_nir_before_linking(nir, compiler->nak);
    nir->info.io_lowered = true;

    struct nak_shader_bin *bin = nullptr;
    vst = nvair::compile_checked(compiler, nir, nullptr, bin, verr);
    ralloc_free(nir);
    if (vst != NVAIR_OK) {
        *out_result = &nvair::alloc_error_result(vst, compiler->dev.sm, verr)->pub;
        return vst;
    }

    auto *h = new nvair::ResultHolder();
    std::memset(&h->pub, 0, sizeof(h->pub));
    h->pub.status = NVAIR_OK;
    h->pub.sm = bin->info.sm;
    h->pub.stage = air_stage;
    h->pub.num_gprs = bin->info.num_gprs;
    h->pub.num_control_barriers = bin->info.num_control_barriers;
    h->pub.max_warps_per_sm = bin->info.max_warps_per_sm;
    h->pub.num_instrs = bin->info.num_instrs;
    h->pub.num_static_cycles = bin->info.num_static_cycles;
    h->pub.slm_size = bin->info.slm_size;
    h->pub.crs_size = bin->info.crs_size;
    if (air_stage == NVAIR_STAGE_COMPUTE) {
        h->pub.smem_size = bin->info.cs.smem_size;
        h->pub.local_size[0] = bin->info.cs.local_size[0];
        h->pub.local_size[1] = bin->info.cs.local_size[1];
        h->pub.local_size[2] = bin->info.cs.local_size[2];
    } else if (air_stage == NVAIR_STAGE_FRAGMENT) {
        h->pub.writes_depth = bin->info.fs.writes_depth;
    }
    std::memcpy(h->pub.sph, bin->info.hdr, sizeof(h->pub.sph));
    if (bin->code && bin->code_size > 0) {
        h->code.resize(bin->code_size);
        std::memcpy(h->code.data(), bin->code, bin->code_size);
    }
    nak_shader_bin_destroy(bin);

    h->pub.code = h->code.empty() ? nullptr : h->code.data();
    h->pub.code_size = static_cast<uint32_t>(h->code.size());
    *out_result = &h->pub;
    return NVAIR_OK;
}
}
