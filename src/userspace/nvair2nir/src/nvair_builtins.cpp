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
#include <string>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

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
    case NVAIR_BUILTIN_TEX_COPY_F32_FS:
        stage = MESA_SHADER_FRAGMENT;
        air_stage = NVAIR_STAGE_FRAGMENT;
        name = "nvmtl_tex_copy_f32_fs";
        break;
    case NVAIR_BUILTIN_TEX_COPY_U32_FS:
        stage = MESA_SHADER_FRAGMENT;
        air_stage = NVAIR_STAGE_FRAGMENT;
        name = "nvmtl_tex_copy_u32_fs";
        break;
    case NVAIR_BUILTIN_TEX_COPY_I32_FS:
        stage = MESA_SHADER_FRAGMENT;
        air_stage = NVAIR_STAGE_FRAGMENT;
        name = "nvmtl_tex_copy_i32_fs";
        break;
    case NVAIR_BUILTIN_XR_UNPACK_FS:
        stage = MESA_SHADER_FRAGMENT;
        air_stage = NVAIR_STAGE_FRAGMENT;
        name = "nvmtl_xr_unpack_fs";
        break;
    case NVAIR_BUILTIN_XR_PACK_FS:
        stage = MESA_SHADER_FRAGMENT;
        air_stage = NVAIR_STAGE_FRAGMENT;
        name = "nvmtl_xr_pack_fs";
        break;
    case NVAIR_BUILTIN_TEX_COPY_2D_F32_CS:
        stage = MESA_SHADER_COMPUTE;
        air_stage = NVAIR_STAGE_COMPUTE;
        name = "nvmtl_tex_copy_2d_f32_cs";
        break;
    case NVAIR_BUILTIN_TEX_COPY_2D_U32_CS:
        stage = MESA_SHADER_COMPUTE;
        air_stage = NVAIR_STAGE_COMPUTE;
        name = "nvmtl_tex_copy_2d_u32_cs";
        break;
    case NVAIR_BUILTIN_TEX_COPY_2D_I32_CS:
        stage = MESA_SHADER_COMPUTE;
        air_stage = NVAIR_STAGE_COMPUTE;
        name = "nvmtl_tex_copy_2d_i32_cs";
        break;
    default:
        return NVAIR_ERR_INVALID_ARG;
    }

    nir_builder b = nir_builder_init_simple_shader(stage, nak_nir_options(compiler->nak), "%s", name);
    nir_shader *nir = b.shader;

    auto ldc_root = [&](unsigned comps, unsigned bits, uint32_t off) -> nir_def * {
        _nir_ldc_nv_indices idx {};
        idx.access = static_cast<gl_access_qualifier>(ACCESS_CAN_REORDER);
        idx.align_mul = 16;
        idx.align_offset = off & 15u;
        return _nir_build_ldc_nv(&b, comps, bits, nir_imm_int(&b, NV_ROOT_CBUF_INDEX), nir_imm_int(&b, off), idx);
    };

    auto store_glob = [&](nir_def *val, nir_def *addr, uint32_t align) {
        nir_intrinsic_instr *st = nir_intrinsic_instr_create(nir, nir_intrinsic_store_global);
        st->src[0] = nir_src_for_ssa(val);
        st->src[1] = nir_src_for_ssa(addr);
        st->num_components = val->num_components;
        nir_intrinsic_set_write_mask(st, (1u << val->num_components) - 1u);
        nir_intrinsic_set_align(st, align, 0);
        nir_builder_instr_insert(&b, &st->instr);
    };

    auto load_glob = [&](unsigned comps, unsigned bits, nir_def *addr, uint32_t align) -> nir_def * {
        nir_intrinsic_instr *ld = nir_intrinsic_instr_create(nir, nir_intrinsic_load_global);
        ld->src[0] = nir_src_for_ssa(addr);
        ld->num_components = comps;
        nir_intrinsic_set_align(ld, align, 0);
        nir_def_init(&ld->instr, &ld->def, comps, bits);
        nir_builder_instr_insert(&b, &ld->instr);
        return &ld->def;
    };

    if (kind == NVAIR_BUILTIN_FULLSCREEN_VS) {
        nir_def *vid = nir_load_vertex_id(&b);
        nir_def *is1 = nir_ieq_imm(&b, vid, 1);
        nir_def *is2 = nir_ieq_imm(&b, vid, 2);
        nir_def *x = nir_bcsel(&b, is1, nir_imm_float(&b, 3.0f), nir_imm_float(&b, -1.0f));
        nir_def *y = nir_bcsel(&b, is2, nir_imm_float(&b, -3.0f), nir_imm_float(&b, 1.0f));
        nir_def *u = nir_bcsel(&b, is1, nir_imm_float(&b, 2.0f), nir_imm_float(&b, 0.0f));
        nir_def *v = nir_bcsel(&b, is2, nir_imm_float(&b, 2.0f), nir_imm_float(&b, 0.0f));

        nir_variable *pos = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "pos");
        pos->data.location = VARYING_SLOT_POS;
        nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)), 0xf);

        nir_variable *uv = nir_variable_create(nir, nir_var_shader_out, glsl_vec2_type(), "uv");
        uv->data.location = VARYING_SLOT_VAR0;
        nir_store_var(&b, uv, nir_vec2(&b, u, v), 0x3);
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
        nir_store_var(&b, out, &tex->def, 0xf);
    } else if (kind == NVAIR_BUILTIN_MSAA_RESOLVE_FS) {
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

        nir_variable *idx_var = nir_local_variable_create(b.impl, glsl_uint_type(), "s_idx");
        nir_variable *sum_var = nir_local_variable_create(b.impl, glsl_vec4_type(), "s_sum");
        nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 0x1);
        nir_store_var(&b, sum_var, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f), 0xf);

        nir_push_loop(&b);
        nir_def *s = nir_load_var(&b, idx_var);
        nir_push_if(&b, nir_uge(&b, s, scount));
        nir_jump(&b, nir_jump_break);
        nir_pop_if(&b, nullptr);

        nir_tex_instr *tex = nir_tex_instr_create(nir, 3);
        tex->op = nir_texop_txf_ms;
        tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
        tex->is_array = false;
        tex->coord_components = 2;
        tex->dest_type = nir_type_float32;
        tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
        tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, icoord);
        tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_ms_index, s);
        nir_def_init(&tex->instr, &tex->def, 4, 32);
        nir_builder_instr_insert(&b, &tex->instr);

        nir_store_var(&b, sum_var, nir_fadd(&b, nir_load_var(&b, sum_var), &tex->def), 0xf);
        nir_store_var(&b, idx_var, nir_iadd_imm(&b, s, 1), 0x1);
        nir_pop_loop(&b, nullptr);

        nir_def *avg = nir_fdiv(&b, nir_load_var(&b, sum_var), nir_u2f32(&b, scount));
        nir_variable *out = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "color");
        out->data.location = FRAG_RESULT_DATA0;
        nir_store_var(&b, out, avg, 0xf);
    } else if (kind == NVAIR_BUILTIN_MSAA_DEPTH_RESOLVE_FS) {
        nir_variable *fpos = nir_variable_create(nir, nir_var_shader_in, glsl_vec4_type(), "frag_pos");
        fpos->data.location = VARYING_SLOT_POS;
        fpos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
        nir_def *fp = nir_load_var(&b, fpos);
        nir_def *icoord_raw = nir_f2i32(&b, nir_ffloor(&b, nir_trim_vector(&b, fp, 2)));

        nir_def *tex_h = nir_iand_imm(&b, ldc_root(1, 32, NV_ROOT_CBUF_TEXTURES_OFFSET), NV_TEXTURE_HANDLE_TIC_MASK);
        nir_def *scount = nir_umax(&b, ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET), nir_imm_int(&b, 1));
        nir_def *filter = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 4u);
        nir_def *y_inv_h = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 8u);
        nir_def *cx = nir_channel(&b, icoord_raw, 0);
        nir_def *cy = nir_channel(&b, icoord_raw, 1);
        nir_def *cy_flip = nir_isub(&b, nir_isub(&b, y_inv_h, nir_imm_int(&b, 1)), cy);
        nir_def *icoord = nir_vec2(&b, cx, nir_bcsel(&b, nir_ine_imm(&b, y_inv_h, 0), cy_flip, cy));

        auto fetch_depth = [&](nir_def *sample_idx) -> nir_def * {
            nir_tex_instr *tex = nir_tex_instr_create(nir, 3);
            tex->op = nir_texop_txf_ms;
            tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
            tex->is_array = false;
            tex->coord_components = 2;
            tex->dest_type = nir_type_float32;
            tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
            tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, icoord);
            tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_ms_index, sample_idx);
            nir_def_init(&tex->instr, &tex->def, 4, 32);
            nir_builder_instr_insert(&b, &tex->instr);
            return nir_channel(&b, &tex->def, 0);
        };

        nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "d_acc");
        nir_store_var(&b, acc_var, fetch_depth(nir_imm_int(&b, 0)), 0x1);

        // filter: 0 = Sample0, 1 = Min, 2 = Max.
        nir_push_if(&b, nir_ine_imm(&b, filter, 0));
        {
            nir_variable *idx_var = nir_local_variable_create(b.impl, glsl_uint_type(), "d_idx");
            nir_store_var(&b, idx_var, nir_imm_int(&b, 1), 0x1);
            nir_def *is_min = nir_ieq_imm(&b, filter, 1);

            nir_push_loop(&b);
            nir_def *s = nir_load_var(&b, idx_var);
            nir_push_if(&b, nir_uge(&b, s, scount));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, nullptr);

            nir_def *d = fetch_depth(s);
            nir_def *cur = nir_load_var(&b, acc_var);
            nir_def *next = nir_bcsel(&b, is_min, nir_fmin(&b, cur, d), nir_fmax(&b, cur, d));
            nir_store_var(&b, acc_var, next, 0x1);
            nir_store_var(&b, idx_var, nir_iadd_imm(&b, s, 1), 0x1);
            nir_pop_loop(&b, nullptr);
        }
        nir_pop_if(&b, nullptr);

        nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;
        nir_variable *out = nir_variable_create(nir, nir_var_shader_out, glsl_float_type(), "depth");
        out->data.location = FRAG_RESULT_DEPTH;
        nir_store_var(&b, out, nir_load_var(&b, acc_var), 0x1);
    } else if (kind == NVAIR_BUILTIN_INDIRECT_DISPATCH_PREP_CS) {
        nir->info.workgroup_size[0] = 1;
        nir->info.workgroup_size[1] = 1;
        nir->info.workgroup_size[2] = 1;

        nir_def *ind_va = ldc_root(1, 64, NV_ROOT_CBUF_BUFFERS_OFFSET + 0u * 8u);
        nir_def *qx_va = ldc_root(1, 64, NV_ROOT_CBUF_BUFFERS_OFFSET + 1u * 8u);
        nir_def *qy_va = ldc_root(1, 64, NV_ROOT_CBUF_BUFFERS_OFFSET + 2u * 8u);
        nir_def *qz_va = ldc_root(1, 64, NV_ROOT_CBUF_BUFFERS_OFFSET + 3u * 8u);
        nir_def *cb_va = ldc_root(1, 64, NV_ROOT_CBUF_BUFFERS_OFFSET + 4u * 8u);
        nir_def *out_push_va = ldc_root(1, 64, NV_ROOT_CBUF_BUFFERS_OFFSET + 5u * 8u);
        nir_def *tg = ldc_root(3, 32, NV_ROOT_CBUF_TG_THREADS_OFFSET);
        nir_def *qmd_shr8 = ldc_root(1, 32, NV_ROOT_CBUF_TG_THREADS_OFFSET + 12u);
        nir_def *hw_nop = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 4u);
        nir_def *hw_pcas_a = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 8u);
        nir_def *hw_pcas_b = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 12u);

        nir_def *g = load_glob(3, 32, ind_va, 4);
        nir_def *gx = nir_channel(&b, g, 0);
        nir_def *gy = nir_channel(&b, g, 1);
        nir_def *gz = nir_channel(&b, g, 2);
        nir_def *valid = nir_ine_imm(&b, gx, 0);
        valid = nir_iand(&b, valid, nir_ult_imm(&b, nir_iadd_imm(&b, gy, -1), 65535));
        valid = nir_iand(&b, valid, nir_ult_imm(&b, nir_iadd_imm(&b, gz, -1), 65535));
        valid = nir_iand(&b, valid, nir_ieq_imm(&b, nir_umul_high(&b, gx, nir_channel(&b, tg, 0)), 0));
        nir_push_if(&b, valid);
        store_glob(g, nir_iadd_imm(&b, cb_va, NV_ROOT_CBUF_GRID_GROUPS_OFFSET), 4);
        store_glob(nir_imul(&b, g, tg), nir_iadd_imm(&b, cb_va, NV_ROOT_CBUF_GRID_THREADS_OFFSET), 4);
        store_glob(gx, qx_va, 4);
        const auto layout = nak_get_qmd_dispatch_size_layout(&compiler->dev);
        if (layout.y_end - layout.y_start == 16) {
            store_glob(nir_u2u16(&b, gy), qy_va, 2);
            store_glob(nir_u2u16(&b, gz), qz_va, 2);
        } else {
            store_glob(gy, qy_va, 4);
            store_glob(gz, qz_va, 4);
        }
        nir_pop_if(&b, nullptr);
        store_glob(nir_bcsel(&b, valid, hw_pcas_a, hw_nop), out_push_va, 4);
        store_glob(nir_bcsel(&b, valid, qmd_shr8, hw_nop), nir_iadd_imm(&b, out_push_va, 4), 4);
        store_glob(nir_bcsel(&b, valid, hw_pcas_b, hw_nop), nir_iadd_imm(&b, out_push_va, 8), 4);
        store_glob(hw_nop, nir_iadd_imm(&b, out_push_va, 12), 4);
    } else if (kind == NVAIR_BUILTIN_ICB_COMPUTE_PREP_CS) {
        nir->info.workgroup_size[0] = 32;
        nir->info.workgroup_size[1] = 1;
        nir->info.workgroup_size[2] = 1;

        nir_def *p_va = ldc_root(1, 64, NV_ROOT_CBUF_BUFFERS_OFFSET);
        auto p64 = [&](size_t off) { return load_glob(1, 64, nir_iadd_imm(&b, p_va, off), 8); };
        auto p32 = [&](size_t off) { return load_glob(1, 32, nir_iadd_imm(&b, p_va, off), 4); };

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
            nir_def *def_cbuf_va = p64(offsetof(NVAirIcbComputePrepParams, default_cbuf_va));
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
            nir_store_var(&b, loc_v, range_start, 0x1);
            nir_store_var(&b, len_v, range_len, 0x1);
            nir_push_if(&b, nir_ine_imm(&b, ind_range_va, 0));
            {
                nir_def *rl = load_glob(2, 32, ind_range_va, 4);
                nir_store_var(&b, loc_v, nir_channel(&b, rl, 0), 0x1);
                nir_store_var(&b, len_v, nir_umin(&b, nir_channel(&b, rl, 1), max_range), 0x1);
            }
            nir_pop_if(&b, nullptr);

            nir_def *push_slot_va =
                nir_iadd(&b, out_push_va, nir_imul_imm(&b, nir_u2u64(&b, tid), NV_ICB_COMPUTE_PUSH_DWORDS * 4u));
            for (uint32_t d = 0; d < NV_ICB_COMPUTE_PUSH_DWORDS; ++d) {
                store_glob(hw_nop, nir_iadd_imm(&b, push_slot_va, d * 4u), 4);
            }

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
                nir_def *cmd_type = load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_CMD_TYPE), 4);
                nir_def *is_groups = nir_ieq_imm(&b, cmd_type, NV_ICB_CMD_DISPATCH_GROUPS);
                nir_def *is_threads = nir_ieq_imm(&b, cmd_type, NV_ICB_CMD_DISPATCH_THREADS);
                nir_push_if(&b, nir_ior(&b, is_groups, nir_iand(&b, is_threads, nir_ine_imm(&b, shift, 0))));
                {
                    nir_def *sflags = load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_FLAGS), 4);
                    nir_def *pipe_id = load_glob(1, 64, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_PIPELINE_ID), 8);
                    nir_def *inherit_pipe = nir_ine_imm(&b, nir_iand_imm(&b, pflags, 1u), 0);
                    nir_def *has_pipe = nir_iand(&b,
                                                 nir_ine_imm(&b, nir_iand_imm(&b, sflags, NV_ICB_FLAG_HAS_PIPELINE), 0),
                                                 nir_ine_imm(&b, pipe_id, 0));
                    nir_def *src_qmd_va =
                        nir_bcsel(&b, inherit_pipe, def_qmd_va, nir_bcsel(&b, has_pipe, pipe_id, nir_imm_int64(&b, 0)));
                    nir_push_if(&b, nir_ine_imm(&b, src_qmd_va, 0));
                    auto field = [&](size_t offset) {
                        return load_glob(1, 32, nir_iadd_imm(&b, src_qmd_va, offset), 4);
                    };
                    nir_def *tg[3], *grid[3], *logical[3], *groups[3], *local[3], *origin[3];
                    nir_def *valid = nir_imm_true(&b);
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
                        valid = nir_iand(&b, valid, nir_ult_imm(&b, nir_iadd_imm(&b, tg[i], -1), i == 2 ? 64 : 1024));
                        nir_def *required = field(offsetof(NVAirIcbComputeTemplate, fixed_size) + 4 * i);
                        valid = nir_iand(&b,
                                         valid,
                                         nir_ior(&b,
                                                 nir_ieq_imm(&b, required, 0),
                                                 nir_iand(&b, nir_ieq(&b, required, tg[i]), nir_inot(&b, partial))));
                        if (i)
                            valid = nir_iand(&b, valid, nir_ult_imm(&b, full, 65536));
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

                        // Copy inherited root cbuf, clearing buffer slots when inheritBuffers is false.
                        nir_def *inherit_bufs = nir_ine_imm(&b, nir_iand_imm(&b, pflags, 2u), 0);
                        nir_variable *ci = nir_local_variable_create(b.impl, glsl_uint_type(), "ci");
                        nir_store_var(&b, ci, nir_imm_int(&b, 0), 0x1);
                        nir_push_loop(&b);
                        {
                            nir_def *i = nir_load_var(&b, ci);
                            nir_push_if(&b, nir_uge_imm(&b, i, NV_ROOT_CBUF_TOTAL_SIZE / 4u));
                            nir_jump(&b, nir_jump_break);
                            nir_pop_if(&b, nullptr);
                            nir_def *boff = nir_ishl_imm(&b, nir_u2u64(&b, i), 2);
                            nir_def *dw = load_glob(1, 32, nir_iadd(&b, def_cbuf_va, boff), 4);
                            nir_def *is_buf_region = nir_ult_imm(&b, i, (NV_ROOT_CBUF_TEXTURES_OFFSET / 4u));
                            dw = nir_bcsel(
                                &b, nir_iand(&b, nir_inot(&b, inherit_bufs), is_buf_region), nir_imm_int(&b, 0), dw);
                            store_glob(dw, nir_iadd(&b, dst_cbuf_va, boff), 4);
                            nir_store_var(&b, ci, nir_iadd_imm(&b, i, 1), 0x1);
                        }
                        nir_pop_loop(&b, nullptr);

                        // Apply kernel buffer overrides from slot.bufs_a[0..30].
                        nir_def *bmask = load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_BUF_MASK_A), 4);
                        nir_variable *bi = nir_local_variable_create(b.impl, glsl_uint_type(), "bi");
                        nir_store_var(&b, bi, nir_imm_int(&b, 0), 0x1);
                        nir_push_loop(&b);
                        {
                            nir_def *i = nir_load_var(&b, bi);
                            nir_push_if(&b, nir_uge_imm(&b, i, NV_ROOT_CBUF_MAX_BUFFERS));
                            nir_jump(&b, nir_jump_break);
                            nir_pop_if(&b, nullptr);
                            nir_def *bit = nir_iand_imm(&b, nir_ushr(&b, bmask, i), 1u);
                            nir_push_if(&b, nir_ine_imm(&b, bit, 0));
                            {
                                nir_def *bva = load_glob(1,
                                                         64,
                                                         nir_iadd(&b,
                                                                  nir_iadd_imm(&b, slot_va, NV_ICB_OFF_BUFS_A),
                                                                  nir_ishl_imm(&b, nir_u2u64(&b, i), 3)),
                                                         8);
                                store_glob(bva, nir_iadd(&b, dst_cbuf_va, nir_ishl_imm(&b, nir_u2u64(&b, i), 3)), 8);
                                store_glob(nir_bcsel(&b,
                                                     nir_ine_imm(&b, bva, 0),
                                                     nir_imm_int(&b, 0xffffffffu),
                                                     nir_imm_int(&b, 0u)),
                                           nir_iadd(&b,
                                                    nir_iadd_imm(&b, dst_cbuf_va, NV_ROOT_CBUF_BUFFER_SIZES_OFFSET),
                                                    nir_ishl_imm(&b, nir_u2u64(&b, i), 2)),
                                           4);
                            }
                            nir_pop_if(&b, nullptr);
                            nir_store_var(&b, bi, nir_iadd_imm(&b, i, 1), 0x1);
                        }
                        nir_pop_loop(&b, nullptr);

                        nir_def *rodata = load_glob(
                            1, 64, nir_iadd_imm(&b, src_qmd_va, offsetof(NVAirIcbComputeTemplate, rodata)), 8);
                        store_glob(rodata, nir_iadd_imm(&b, dst_cbuf_va, NV_ROOT_CBUF_RODATA_VA_OFFSET), 8);
                        for (unsigned i = 0; i < NV_ROOT_CBUF_MAX_INLINE_SAMPLERS; i += 4) {
                            nir_def *samplers = load_glob(
                                4,
                                32,
                                nir_iadd_imm(
                                    &b, src_qmd_va, offsetof(NVAirIcbComputeTemplate, inline_samplers) + i * 4),
                                16);
                            store_glob(samplers,
                                       nir_iadd_imm(&b, dst_cbuf_va, NV_ROOT_CBUF_INLINE_SAMPLERS_OFFSET + i * 4),
                                       16);
                        }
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

                        nir_def *required = field(offsetof(NVAirIcbComputeTemplate, tg_mask));
                        nir_def *bound = load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_TG_MEM_MASK), 4);
                        nir_def *limit = field(offsetof(NVAirIcbComputeTemplate, smem_limit));
                        nir_variable *mask = nir_local_variable_create(b.impl, glsl_uint_type(), "mask");
                        nir_variable *cursor = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "cursor");
                        nir_store_var(&b, mask, required, 1);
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
                        nir_push_if(&b,
                                    nir_iand(&b,
                                             nir_ieq(&b, nir_iand(&b, bound, required), required),
                                             nir_uge(&b, nir_u2u64(&b, limit), nir_load_var(&b, cursor))));

                        // Copy template QMD and patch grid_size, local_size, and CB0 using nak layout metadata.
                        const uint32_t qmd_dws = nak_qmd_size_B(&compiler->dev) / 4u;
                        const struct nak_qmd_dispatch_size_layout dl = nak_get_qmd_dispatch_size_layout(&compiler->dev);
                        const struct nak_qmd_cbuf_desc_layout cbl = nak_get_qmd_cbuf_desc_layout(&compiler->dev, 0);
                        nir_variable *qi = nir_local_variable_create(b.impl, glsl_uint_type(), "qi");
                        nir_store_var(&b, qi, nir_imm_int(&b, 0), 0x1);
                        nir_push_loop(&b);
                        {
                            nir_def *i = nir_load_var(&b, qi);
                            nir_push_if(&b, nir_uge_imm(&b, i, qmd_dws));
                            nir_jump(&b, nir_jump_break);
                            nir_pop_if(&b, nullptr);
                            nir_def *qoff = nir_ishl_imm(&b, nir_u2u64(&b, i), 2);
                            store_glob(
                                load_glob(1, 32, nir_iadd(&b, src_qmd_va, qoff), 4), nir_iadd(&b, dst_qmd_va, qoff), 4);
                            nir_store_var(&b, qi, nir_iadd_imm(&b, i, 1), 0x1);
                        }
                        nir_pop_loop(&b, nullptr);

                        auto patch_qmd_bits = [&](uint16_t bit_start, uint16_t bit_end, nir_def *val) {
                            const uint32_t dw_idx = bit_start / 32u;
                            const uint32_t shift = bit_start % 32u;
                            const uint32_t width = bit_end - bit_start;
                            nir_def *addr = nir_iadd_imm(&b, dst_qmd_va, dw_idx * 4u);
                            if (shift == 0u && width == 32u) {
                                store_glob(val, addr, 4);
                            } else {
                                const uint32_t mask = ((1u << width) - 1u) << shift;
                                nir_def *old_dw = load_glob(1, 32, addr, 4);
                                nir_def *new_dw = nir_ior(&b,
                                                          nir_iand_imm(&b, old_dw, ~mask),
                                                          nir_iand_imm(&b, nir_ishl_imm(&b, val, shift), mask));
                                store_glob(new_dw, addr, 4);
                            }
                        };

                        patch_qmd_bits(dl.x_start, dl.x_end, groups[0]);
                        patch_qmd_bits(dl.y_start, dl.y_end, groups[1]);
                        patch_qmd_bits(dl.z_start, dl.z_end, groups[2]);
                        patch_qmd_bits(dl.local_x_start, dl.local_x_end, local[0]);
                        patch_qmd_bits(dl.local_y_start, dl.local_y_end, local[1]);
                        patch_qmd_bits(dl.local_z_start, dl.local_z_end, local[2]);

                        nir_def *cb0_shifted = nir_ushr_imm(&b, dst_cbuf_va, cbl.addr_shift);
                        patch_qmd_bits(cbl.addr_lo_start, cbl.addr_lo_end, nir_unpack_64_2x32_split_x(&b, cb0_shifted));
                        patch_qmd_bits(cbl.addr_hi_start, cbl.addr_hi_end, nir_unpack_64_2x32_split_y(&b, cb0_shifted));

                        // Emit compute barrier (if requested) + SEND_PCAS_A/B into out_push[tid].
                        nir_def *want_bar = nir_ior(
                            &b,
                            nir_ine_imm(&b, nir_iand_imm(&b, sflags, NV_ICB_FLAG_BARRIER), 0),
                            nir_iand(&b, nir_ine_imm(&b, nir_iand_imm(&b, pflags, 4u), 0), nir_ine_imm(&b, cmd, 0)));
                        want_bar = nir_iand(&b, want_bar, nir_ieq_imm(&b, box, 0));
                        nir_def *hw_wfi = p32(offsetof(NVAirIcbComputePrepParams, hw_wfi));
                        nir_def *hw_inv = p32(offsetof(NVAirIcbComputePrepParams, hw_inv_cache));
                        nir_def *hw_pcas_a = p32(offsetof(NVAirIcbComputePrepParams, hw_pcas_a_hdr));
                        nir_def *hw_pcas_b = p32(offsetof(NVAirIcbComputePrepParams, hw_pcas_b_immd));

                        store_glob(nir_bcsel(&b, want_bar, hw_wfi, hw_nop), nir_iadd_imm(&b, push_slot_va, 0), 4);
                        store_glob(nir_bcsel(&b, want_bar, hw_inv, hw_nop), nir_iadd_imm(&b, push_slot_va, 4), 4);
                        store_glob(hw_pcas_a, nir_iadd_imm(&b, push_slot_va, 8), 4);
                        store_glob(
                            nir_u2u32(&b, nir_ushr_imm(&b, dst_qmd_va, 8)), nir_iadd_imm(&b, push_slot_va, 12), 4);
                        store_glob(hw_pcas_b, nir_iadd_imm(&b, push_slot_va, 16), 4);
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
        nir->info.workgroup_size[0] = 32;
        nir->info.workgroup_size[1] = 1;
        nir->info.workgroup_size[2] = 1;

        nir_def *p_va = ldc_root(1, 64, NV_ROOT_CBUF_BUFFERS_OFFSET);
        auto p64 = [&](size_t off) { return load_glob(1, 64, nir_iadd_imm(&b, p_va, off), 8); };
        auto p32 = [&](size_t off) { return load_glob(1, 32, nir_iadd_imm(&b, p_va, off), 4); };

        nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
        nir_def *max_range = p32(offsetof(NVAirIcbRenderPrepParams, max_range));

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
            nir_store_var(&b, loc_v, range_start, 0x1);
            nir_store_var(&b, len_v, range_len, 0x1);
            nir_push_if(&b, nir_ine_imm(&b, ind_range_va, 0));
            {
                nir_def *rl = load_glob(2, 32, ind_range_va, 4);
                nir_store_var(&b, loc_v, nir_channel(&b, rl, 0), 0x1);
                nir_store_var(&b, len_v, nir_umin(&b, nir_channel(&b, rl, 1), max_range), 0x1);
            }
            nir_pop_if(&b, nullptr);

            nir_def *push_slot_va = nir_iadd(
                &b, out_push_va, nir_imul(&b, nir_u2u64(&b, tid), nir_ishl_imm(&b, nir_u2u64(&b, slot_dws), 2)));

            // Pre-fill entire slot pushbuffer with NO_OPERATION so empty/shorter slots execute cleanly.
            nir_variable *ni = nir_local_variable_create(b.impl, glsl_uint_type(), "ni");
            nir_store_var(&b, ni, nir_imm_int(&b, 0), 0x1);
            nir_push_loop(&b);
            {
                nir_def *i = nir_load_var(&b, ni);
                nir_push_if(&b, nir_uge(&b, i, slot_dws));
                nir_jump(&b, nir_jump_break);
                nir_pop_if(&b, nullptr);
                store_glob(hw_nop, nir_iadd(&b, push_slot_va, nir_ishl_imm(&b, nir_u2u64(&b, i), 2)), 4);
                nir_store_var(&b, ni, nir_iadd_imm(&b, i, 1), 0x1);
            }
            nir_pop_loop(&b, nullptr);

            nir_def *loc = nir_load_var(&b, loc_v);
            nir_def *len = nir_load_var(&b, len_v);
            nir_def *cmd_idx = nir_iadd(&b, loc, tid);
            nir_def *in_bounds = nir_iand(&b, nir_ult(&b, tid, len), nir_ult(&b, cmd_idx, max_icb_cmds));

            nir_push_if(&b, in_bounds);
            {
                nir_def *slot_va = nir_iadd(
                    &b,
                    icb_va,
                    nir_iadd_imm(&b, nir_ishl_imm(&b, nir_u2u64(&b, cmd_idx), NV_ICB_SLOT_SHIFT), NV_ICB_HEADER_BYTES));
                nir_def *cmd_type = load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_CMD_TYPE), 4);
                nir_def *is_draw = nir_ieq_imm(&b, cmd_type, NV_ICB_CMD_DRAW);
                nir_def *is_draw_idx = nir_ieq_imm(&b, cmd_type, NV_ICB_CMD_DRAW_INDEXED);
                nir_push_if(&b, nir_ior(&b, is_draw, is_draw_idx));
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

                    nir_push_if(&b, valid_draw);
                    {
                        nir_def *dst_vs_cb =
                            nir_iadd(&b, out_vs_pool, nir_imul_imm(&b, nir_u2u64(&b, tid), NV_ROOT_CBUF_TOTAL_SIZE));
                        nir_def *dst_fs_cb =
                            nir_iadd(&b, out_fs_pool, nir_imul_imm(&b, nir_u2u64(&b, tid), NV_ROOT_CBUF_TOTAL_SIZE));

                        nir_def *inherit_pipe = nir_ine_imm(&b, nir_iand_imm(&b, pflags, 1u), 0);
                        nir_def *inherit_bufs = nir_ine_imm(&b, nir_iand_imm(&b, pflags, 2u), 0);
                        nir_def *has_pipe =
                            nir_iand(&b,
                                     nir_ine_imm(&b, nir_iand_imm(&b, sflags, NV_ICB_FLAG_HAS_PIPELINE), 0),
                                     nir_ine_imm(&b, pipe_id, 0));
                        nir_def *do_switch_pipe = nir_iand(&b, nir_inot(&b, inherit_pipe), has_pipe);
                        nir_def *active_pipe = nir_bcsel(&b, do_switch_pipe, pipe_id, def_pipe_va);

                        // Copy VS and FS root cbufs.
                        nir_variable *ci = nir_local_variable_create(b.impl, glsl_uint_type(), "ci");
                        nir_store_var(&b, ci, nir_imm_int(&b, 0), 0x1);
                        nir_push_loop(&b);
                        {
                            nir_def *i = nir_load_var(&b, ci);
                            nir_push_if(&b, nir_uge_imm(&b, i, NV_ROOT_CBUF_TOTAL_SIZE / 4u));
                            nir_jump(&b, nir_jump_break);
                            nir_pop_if(&b, nullptr);
                            nir_def *boff = nir_ishl_imm(&b, nir_u2u64(&b, i), 2);
                            nir_def *is_buf_region = nir_ult_imm(&b, i, (NV_ROOT_CBUF_TEXTURES_OFFSET / 4u));
                            nir_def *clear_buf = nir_iand(&b, nir_inot(&b, inherit_bufs), is_buf_region);
                            nir_def *vdw = load_glob(1, 32, nir_iadd(&b, def_vs_cb, boff), 4);
                            nir_def *fdw = load_glob(1, 32, nir_iadd(&b, def_fs_cb, boff), 4);
                            store_glob(
                                nir_bcsel(&b, clear_buf, nir_imm_int(&b, 0), vdw), nir_iadd(&b, dst_vs_cb, boff), 4);
                            store_glob(
                                nir_bcsel(&b, clear_buf, nir_imm_int(&b, 0), fdw), nir_iadd(&b, dst_fs_cb, boff), 4);
                            nir_store_var(&b, ci, nir_iadd_imm(&b, i, 1), 0x1);
                        }
                        nir_pop_loop(&b, nullptr);

                        // Apply vertex (bufs_a) and fragment (bufs_b) buffer overrides.
                        nir_def *bmask_a = load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_BUF_MASK_A), 4);
                        nir_def *bmask_b = load_glob(1, 32, nir_iadd_imm(&b, slot_va, NV_ICB_OFF_BUF_MASK_B), 4);
                        nir_variable *bi = nir_local_variable_create(b.impl, glsl_uint_type(), "bi");
                        nir_store_var(&b, bi, nir_imm_int(&b, 0), 0x1);
                        nir_push_loop(&b);
                        {
                            nir_def *i = nir_load_var(&b, bi);
                            nir_push_if(&b, nir_uge_imm(&b, i, NV_ROOT_CBUF_MAX_BUFFERS));
                            nir_jump(&b, nir_jump_break);
                            nir_pop_if(&b, nullptr);
                            nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, nir_ushr(&b, bmask_a, i), 1u), 0));
                            {
                                nir_def *bva = load_glob(1,
                                                         64,
                                                         nir_iadd(&b,
                                                                  nir_iadd_imm(&b, slot_va, NV_ICB_OFF_BUFS_A),
                                                                  nir_ishl_imm(&b, nir_u2u64(&b, i), 3)),
                                                         8);
                                store_glob(bva, nir_iadd(&b, dst_vs_cb, nir_ishl_imm(&b, nir_u2u64(&b, i), 3)), 8);
                                store_glob(nir_bcsel(&b,
                                                     nir_ine_imm(&b, bva, 0),
                                                     nir_imm_int(&b, 0xffffffffu),
                                                     nir_imm_int(&b, 0u)),
                                           nir_iadd(&b,
                                                    nir_iadd_imm(&b, dst_vs_cb, NV_ROOT_CBUF_BUFFER_SIZES_OFFSET),
                                                    nir_ishl_imm(&b, nir_u2u64(&b, i), 2)),
                                           4);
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
                                store_glob(nir_bcsel(&b,
                                                     nir_ine_imm(&b, bva, 0),
                                                     nir_imm_int(&b, 0xffffffffu),
                                                     nir_imm_int(&b, 0u)),
                                           nir_iadd(&b,
                                                    nir_iadd_imm(&b, dst_fs_cb, NV_ROOT_CBUF_BUFFER_SIZES_OFFSET),
                                                    nir_ishl_imm(&b, nir_u2u64(&b, i), 2)),
                                           4);
                            }
                            nir_pop_if(&b, nullptr);
                            nir_store_var(&b, bi, nir_iadd_imm(&b, i, 1), 0x1);
                        }
                        nir_pop_loop(&b, nullptr);

                        store_glob(base_vtx, nir_iadd_imm(&b, dst_vs_cb, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 0), 4);
                        store_glob(base_inst, nir_iadd_imm(&b, dst_vs_cb, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 4), 4);
                        store_glob(tid, nir_iadd_imm(&b, dst_vs_cb, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 8), 4);
                        store_glob(tid, nir_iadd_imm(&b, dst_fs_cb, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 8), 4);

                        nir_variable *pcur = nir_local_variable_create(b.impl, glsl_uint_type(), "pcur");
                        nir_store_var(&b, pcur, nir_imm_int(&b, 0), 0x1);
                        auto emit_dw = [&](nir_def *dw) {
                            nir_def *c = nir_load_var(&b, pcur);
                            nir_push_if(&b, nir_ult(&b, c, slot_dws));
                            store_glob(dw, nir_iadd(&b, push_slot_va, nir_ishl_imm(&b, nir_u2u64(&b, c), 2)), 4);
                            nir_store_var(&b, pcur, nir_iadd_imm(&b, c, 1), 0x1);
                            nir_pop_if(&b, nullptr);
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
                            nir_def *dw_cnt = nir_umin(
                                &b,
                                load_glob(1, 32, nir_iadd_imm(&b, pipe_id, NV_ICB_RENDER_TMPL_DW_COUNT_OFF), 4),
                                nir_imm_int(&b, NV_ICB_RENDER_TMPL_MAX_DWORDS));
                            nir_variable *pi = nir_local_variable_create(b.impl, glsl_uint_type(), "pi");
                            nir_store_var(&b, pi, nir_imm_int(&b, 0), 0x1);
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
                                                       nir_iadd_imm(&b, pipe_id, NV_ICB_RENDER_TMPL_DWORDS_OFF),
                                                       nir_ishl_imm(&b, nir_u2u64(&b, i), 2)),
                                              4);
                                emit_dw(dw);
                                nir_store_var(&b, pi, nir_iadd_imm(&b, i, 1), 0x1);
                            }
                            nir_pop_loop(&b, nullptr);
                        }
                        nir_pop_if(&b, nullptr);

                        // Update hardware vertex streams for any vertex buffer bound in slot or switched pipeline.
                        nir_push_if(&b, nir_ine_imm(&b, active_pipe, 0));
                        {
                            nir_def *smask =
                                load_glob(1, 32, nir_iadd_imm(&b, active_pipe, NV_ICB_RENDER_TMPL_STRM_MASK_OFF), 4);
                            nir_def *upd_mask = nir_bcsel(&b, do_switch_pipe, smask, nir_iand(&b, smask, bmask_a));
                            nir_push_if(&b, nir_ine_imm(&b, upd_mask, 0));
                            {
                                nir_variable *si = nir_local_variable_create(b.impl, glsl_uint_type(), "si");
                                nir_store_var(&b, si, nir_imm_int(&b, 0), 0x1);
                                nir_push_loop(&b);
                                {
                                    nir_def *i = nir_load_var(&b, si);
                                    nir_push_if(&b, nir_uge_imm(&b, i, 16u));
                                    nir_jump(&b, nir_jump_break);
                                    nir_pop_if(&b, nullptr);
                                    nir_push_if(&b,
                                                nir_ine_imm(&b, nir_iand_imm(&b, nir_ushr(&b, upd_mask, i), 1u), 0));
                                    {
                                        nir_def *bva = load_glob(
                                            1, 64, nir_iadd(&b, dst_vs_cb, nir_ishl_imm(&b, nir_u2u64(&b, i), 3)), 8);
                                        nir_push_if(&b, nir_ine_imm(&b, bva, 0));
                                        {
                                            nir_def *ov_stride =
                                                load_glob(1,
                                                          32,
                                                          nir_iadd(&b,
                                                                   nir_iadd_imm(&b, slot_va, NV_ICB_OFF_VTX_STRIDES),
                                                                   nir_ishl_imm(&b, nir_u2u64(&b, i), 2)),
                                                          4);
                                            nir_def *def_stride = load_glob(
                                                1,
                                                32,
                                                nir_iadd(&b,
                                                         nir_iadd_imm(&b, active_pipe, NV_ICB_RENDER_TMPL_STRIDES_OFF),
                                                         nir_ishl_imm(&b, nir_u2u64(&b, i), 2)),
                                                4);
                                            nir_def *stride =
                                                nir_bcsel(&b, nir_ine_imm(&b, ov_stride, 0), ov_stride, def_stride);
                                            // SET_VERTEX_STREAM_A_FORMAT: ENABLE_TRUE (bit 12) | STRIDE (bits 11:0).
                                            nir_def *fmt_val =
                                                nir_ior_imm(&b, nir_iand_imm(&b, stride, 0xfffu), 0x1000u);
                                            nir_def *i4 = nir_ishl_imm(&b, nir_u2u64(&b, i), 2);
                                            nir_def *raw_sz = load_glob(
                                                1,
                                                32,
                                                nir_iadd(&b,
                                                         nir_iadd_imm(&b, dst_vs_cb, NV_ROOT_CBUF_BUFFER_SIZES_OFFSET),
                                                         i4),
                                                4);
                                            nir_def *vs_sz = nir_bcsel(
                                                &b, nir_ine_imm(&b, raw_sz, 0), raw_sz, nir_imm_int(&b, 0xffffffffu));
                                            emit_dw(load_glob(
                                                1,
                                                32,
                                                nir_iadd(
                                                    &b,
                                                    nir_iadd_imm(
                                                        &b, p_va, offsetof(NVAirIcbRenderPrepParams, hw_vs_fmt_hdr)),
                                                    i4),
                                                4));
                                            emit_dw(fmt_val);
                                            emit_dw(load_glob(
                                                1,
                                                32,
                                                nir_iadd(
                                                    &b,
                                                    nir_iadd_imm(
                                                        &b, p_va, offsetof(NVAirIcbRenderPrepParams, hw_vs_loc_hdr)),
                                                    i4),
                                                4));
                                            emit_dw(nir_unpack_64_2x32_split_y(&b, bva));
                                            emit_dw(nir_unpack_64_2x32_split_x(&b, bva));
                                            emit_dw(load_glob(
                                                1,
                                                32,
                                                nir_iadd(
                                                    &b,
                                                    nir_iadd_imm(
                                                        &b, p_va, offsetof(NVAirIcbRenderPrepParams, hw_vs_lim_hdr)),
                                                    i4),
                                                4));
                                            emit_dw(nir_imm_int(&b, 0));
                                            emit_dw(vs_sz);
                                        }
                                        nir_pop_if(&b, nullptr);
                                    }
                                    nir_pop_if(&b, nullptr);
                                    nir_store_var(&b, si, nir_iadd_imm(&b, i, 1), 0x1);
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
                        emit_dw(topo_dw);
                        emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_base_vtx_hdr)));
                        emit_dw(base_vtx);
                        emit_dw(p32(offsetof(NVAirIcbRenderPrepParams, hw_base_inst_hdr)));
                        emit_dw(base_inst);

                        nir_push_if(&b, is_draw_idx);
                        {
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
    } else if (kind == NVAIR_BUILTIN_BUFFER_COPY_CS) {
        nir->info.workgroup_size[0] = 256;
        nir->info.workgroup_size[1] = 1;
        nir->info.workgroup_size[2] = 1;

        nir_def *src_va = ldc_root(1, 64, NV_ROOT_CBUF_BUFFERS_OFFSET + 0u * 8u);
        nir_def *dst_va = ldc_root(1, 64, NV_ROOT_CBUF_BUFFERS_OFFSET + 1u * 8u);
        nir_def *count = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 0u);
        nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

        nir_push_if(&b, nir_ult(&b, gid, count));
        {
            nir_def *off = nir_ishl_imm(&b, nir_u2u64(&b, gid), 4);
            nir_def *val = load_glob(4, 32, nir_iadd(&b, src_va, off), 16);
            store_glob(val, nir_iadd(&b, dst_va, off), 16);
        }
        nir_pop_if(&b, nullptr);
    } else if (kind == NVAIR_BUILTIN_BUFFER_FILL_CS) {
        nir->info.workgroup_size[0] = 256;
        nir->info.workgroup_size[1] = 1;
        nir->info.workgroup_size[2] = 1;

        nir_def *dst_va = ldc_root(1, 64, NV_ROOT_CBUF_BUFFERS_OFFSET + 0u * 8u);
        nir_def *count = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 0u);
        nir_def *fill32 = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 4u);
        nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

        nir_push_if(&b, nir_ult(&b, gid, count));
        {
            nir_def *off = nir_ishl_imm(&b, nir_u2u64(&b, gid), 4);
            nir_def *val = nir_vec4(&b, fill32, fill32, fill32, fill32);
            store_glob(val, nir_iadd(&b, dst_va, off), 16);
        }
        nir_pop_if(&b, nullptr);
    } else if (kind == NVAIR_BUILTIN_TEX_COPY_F32_FS ||
               kind == NVAIR_BUILTIN_TEX_COPY_U32_FS ||
               kind == NVAIR_BUILTIN_TEX_COPY_I32_FS) {
        nir_variable *fpos = nir_variable_create(nir, nir_var_shader_in, glsl_vec4_type(), "frag_pos");
        fpos->data.location = VARYING_SLOT_POS;
        fpos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
        nir_def *fp = nir_load_var(&b, fpos);
        nir_def *dst_xy = nir_f2i32(&b, nir_ffloor(&b, nir_trim_vector(&b, fp, 2)));
        nir_def *dx = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 0u);
        nir_def *dy = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 4u);
        nir_def *icoord = nir_vec2(&b,
                                   nir_iadd(&b, nir_channel(&b, dst_xy, 0), dx),
                                   nir_iadd(&b, nir_channel(&b, dst_xy, 1), dy));
        nir_def *tex_h = nir_iand_imm(&b, ldc_root(1, 32, NV_ROOT_CBUF_TEXTURES_OFFSET), NV_TEXTURE_HANDLE_TIC_MASK);

        nir_tex_instr *tex = nir_tex_instr_create(nir, 3);
        tex->op = nir_texop_txf;
        tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
        tex->is_array = false;
        tex->coord_components = 2;
        tex->dest_type = (kind == NVAIR_BUILTIN_TEX_COPY_U32_FS)
                             ? nir_type_uint32
                             : ((kind == NVAIR_BUILTIN_TEX_COPY_I32_FS) ? nir_type_int32 : nir_type_float32);
        tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
        tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, icoord);
        tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
        nir_def_init(&tex->instr, &tex->def, 4, 32);
        nir_builder_instr_insert(&b, &tex->instr);

        const struct glsl_type *out_ty = (kind == NVAIR_BUILTIN_TEX_COPY_U32_FS)
                                             ? glsl_uvec4_type()
                                             : ((kind == NVAIR_BUILTIN_TEX_COPY_I32_FS) ? glsl_ivec4_type()
                                                                                        : glsl_vec4_type());
        nir_variable *out = nir_variable_create(nir, nir_var_shader_out, out_ty, "color");
        out->data.location = FRAG_RESULT_DATA0;
        nir_store_var(&b, out, &tex->def, 0xf);
    } else if (kind == NVAIR_BUILTIN_TEX_COPY_2D_F32_CS ||
               kind == NVAIR_BUILTIN_TEX_COPY_2D_U32_CS ||
               kind == NVAIR_BUILTIN_TEX_COPY_2D_I32_CS) {
        nir->info.workgroup_size[0] = 16;
        nir->info.workgroup_size[1] = 16;
        nir->info.workgroup_size[2] = 1;

        nir_def *gid = nir_load_global_invocation_id(&b, 32);
        nir_def *gx = nir_channel(&b, gid, 0);
        nir_def *gy = nir_channel(&b, gid, 1);
        nir_def *w = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 0u);
        nir_def *h = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 4u);
        nir_def *in_bounds = nir_iand(&b, nir_ult(&b, gx, w), nir_ult(&b, gy, h));

        nir_push_if(&b, in_bounds);
        {
            nir_def *src_h =
                nir_iand_imm(&b, ldc_root(1, 32, NV_ROOT_CBUF_TEXTURES_OFFSET + 0u), NV_TEXTURE_HANDLE_TIC_MASK);
            nir_def *dst_raw = ldc_root(1, 32, NV_ROOT_CBUF_TEXTURES_OFFSET + 4u);
            nir_def *dst_h = nir_iand_imm(&b, dst_raw, NV_TEXTURE_HANDLE_TIC_MASK);
            nir_def *icoord2 = nir_vec2(&b, gx, gy);

            nir_tex_instr *tex = nir_tex_instr_create(nir, 3);
            tex->op = nir_texop_txf;
            tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
            tex->is_array = false;
            tex->coord_components = 2;
            tex->dest_type = (kind == NVAIR_BUILTIN_TEX_COPY_2D_U32_CS)
                                 ? nir_type_uint32
                                 : ((kind == NVAIR_BUILTIN_TEX_COPY_2D_I32_CS) ? nir_type_int32 : nir_type_float32);
            tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, src_h);
            tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, icoord2);
            tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
            nir_def_init(&tex->instr, &tex->def, 4, 32);
            nir_builder_instr_insert(&b, &tex->instr);

            nir_def *val4 = &tex->def;
            if (kind == NVAIR_BUILTIN_TEX_COPY_2D_F32_CS) {
                nir_def *swap_rb = nir_ine_imm(&b, nir_iand_imm(&b, dst_raw, NV_TEXTURE_HANDLE_SWAP_STORE_RB), 0);
                val4 = nir_bcsel(&b,
                                 swap_rb,
                                 nir_vec4(&b,
                                          nir_channel(&b, val4, 2),
                                          nir_channel(&b, val4, 1),
                                          nir_channel(&b, val4, 0),
                                          nir_channel(&b, val4, 3)),
                                 val4);
            }

            nir_intrinsic_instr *st = nir_intrinsic_instr_create(nir, nir_intrinsic_bindless_image_store);
            st->num_components = 4;
            st->src[0] = nir_src_for_ssa(dst_h);
            st->src[1] = nir_src_for_ssa(nir_vec4(&b, gx, gy, nir_imm_int(&b, 0), nir_imm_int(&b, 0)));
            st->src[2] = nir_src_for_ssa(nir_imm_int(&b, 0));
            st->src[3] = nir_src_for_ssa(val4);
            st->src[4] = nir_src_for_ssa(nir_imm_int(&b, 0));
            nir_intrinsic_set_image_dim(st, GLSL_SAMPLER_DIM_2D);
            nir_intrinsic_set_image_array(st, false);
            nir_intrinsic_set_format(st,
                                     (kind == NVAIR_BUILTIN_TEX_COPY_2D_U32_CS)
                                         ? PIPE_FORMAT_R32G32B32A32_UINT
                                         : ((kind == NVAIR_BUILTIN_TEX_COPY_2D_I32_CS)
                                                ? PIPE_FORMAT_R32G32B32A32_SINT
                                                : PIPE_FORMAT_R32G32B32A32_FLOAT));
            nir_builder_instr_insert(&b, &st->instr);
        }
        nir_pop_if(&b, nullptr);
    } else if (kind == NVAIR_BUILTIN_XR_UNPACK_FS || kind == NVAIR_BUILTIN_XR_PACK_FS) {
        // Apple extended-range 10-bit fixed point:
        //   encoded_unorm = (val * 510.0 + 384.0) / 1023.0   (10-bit BGR10_XR)
        //   or 16-bit lane (BGRA10_XR): 10-bit value in upper bits [15:6] -> (val * 510.0 + 384.0) * 64.0 / 65535.0
        // base_draw[0] flags: bit0 = is_srgb (extended sRGB EOTF/OETF), bit1 = is_16bit_bgra10_xr
        nir_variable *fpos = nir_variable_create(nir, nir_var_shader_in, glsl_vec4_type(), "frag_pos");
        fpos->data.location = VARYING_SLOT_POS;
        fpos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
        nir_def *fp = nir_load_var(&b, fpos);
        nir_def *icoord = nir_f2i32(&b, nir_ffloor(&b, nir_trim_vector(&b, fp, 2)));
        nir_def *tex_h = nir_iand_imm(&b, ldc_root(1, 32, NV_ROOT_CBUF_TEXTURES_OFFSET), NV_TEXTURE_HANDLE_TIC_MASK);
        nir_def *flags = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 0u);
        nir_def *is_srgb = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0);
        nir_def *is_16bit = nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0);

        nir_tex_instr *tex = nir_tex_instr_create(nir, 3);
        tex->op = nir_texop_txf;
        tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
        tex->is_array = false;
        tex->coord_components = 2;
        tex->dest_type = nir_type_float32;
        tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
        tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, icoord);
        tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
        nir_def_init(&tex->instr, &tex->def, 4, 32);
        nir_builder_instr_insert(&b, &tex->instr);

        auto ext_srgb_to_linear = [&](nir_def *x) -> nir_def * {
            nir_def *ax = nir_fabs(&b, x);
            nir_def *lin_lo = nir_fdiv(&b, ax, nir_imm_float(&b, 12.92f));
            nir_def *base = nir_fdiv(&b, nir_fadd_imm(&b, ax, 0.055f), nir_imm_float(&b, 1.055f));
            nir_def *lin_hi = nir_fexp2(&b, nir_fmul_imm(&b, nir_flog2(&b, nir_fmax(&b, base, nir_imm_float(&b, 1e-7f))), 2.4f));
            nir_def *mag = nir_bcsel(&b, nir_fle_imm(&b, ax, 0.04045f), lin_lo, lin_hi);
            return nir_bcsel(&b, nir_flt_imm(&b, x, 0.0f), nir_fneg(&b, mag), mag);
        };
        auto linear_to_ext_srgb = [&](nir_def *x) -> nir_def * {
            nir_def *ax = nir_fabs(&b, x);
            nir_def *sr_lo = nir_fmul_imm(&b, ax, 12.92f);
            nir_def *sr_hi = nir_fadd_imm(
                &b,
                nir_fmul_imm(&b,
                             nir_fexp2(&b, nir_fmul_imm(&b, nir_flog2(&b, nir_fmax(&b, ax, nir_imm_float(&b, 1e-7f))), 1.0f / 2.4f)),
                             1.055f),
                -0.055f);
            nir_def *mag = nir_bcsel(&b, nir_fle_imm(&b, ax, 0.0031308f), sr_lo, sr_hi);
            return nir_bcsel(&b, nir_flt_imm(&b, x, 0.0f), nir_fneg(&b, mag), mag);
        };

        nir_def *c = &tex->def;
        nir_def *res = nullptr;
        if (kind == NVAIR_BUILTIN_XR_UNPACK_FS) {
            nir_def *scale10 = nir_bcsel(&b, is_16bit, nir_imm_float(&b, 65535.0f / 64.0f), nir_imm_float(&b, 1023.0f));
            nir_def *c_r = nir_bcsel(&b, is_16bit, nir_channel(&b, c, 2), nir_channel(&b, c, 0));
            nir_def *c_g = nir_channel(&b, c, 1);
            nir_def *c_b = nir_bcsel(&b, is_16bit, nir_channel(&b, c, 0), nir_channel(&b, c, 2));
            nir_def *c_a = nir_channel(&b, c, 3);
            auto dec_ch = [&](nir_def *v) -> nir_def * {
                nir_def *scaled = nir_fmul(&b, v, scale10);
                nir_def *code = nir_bcsel(&b,
                                          is_16bit,
                                          nir_ffloor(&b, nir_fadd_imm(&b, scaled, 0.0078125f)),
                                          nir_fround_even(&b, scaled));
                nir_def *xr = nir_fmul_imm(&b, nir_fadd_imm(&b, code, -384.0f), 1.0f / 510.0f);
                return nir_bcsel(&b, is_srgb, ext_srgb_to_linear(xr), xr);
            };
            nir_def *r = dec_ch(c_r);
            nir_def *g = dec_ch(c_g);
            nir_def *bl = dec_ch(c_b);
            nir_def *a_code = nir_ffloor(&b, nir_fadd_imm(&b, nir_fmul(&b, c_a, scale10), 0.0078125f));
            nir_def *a_xr = nir_fmul_imm(&b, nir_fadd_imm(&b, a_code, -384.0f), 1.0f / 510.0f);
            nir_def *a = nir_bcsel(&b, is_16bit, a_xr, nir_imm_float(&b, 1.0f));
            res = nir_vec4(&b, r, g, bl, a);
        } else {
            auto enc_ch = [&](nir_def *v, bool apply_srgb) -> nir_def * {
                nir_def *ev = apply_srgb ? nir_bcsel(&b, is_srgb, linear_to_ext_srgb(v), v) : v;
                nir_def *code = nir_fclamp(&b, nir_fround_even(&b, nir_fadd_imm(&b, nir_fmul_imm(&b, ev, 510.0f), 384.0f)),
                                           nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1023.0f));
                nir_def *u10 = nir_fmul_imm(&b, code, 1.0f / 1023.0f);
                nir_def *u16 = nir_fmul_imm(&b, nir_fmul_imm(&b, code, 64.0f), 1.0f / 65535.0f);
                return nir_bcsel(&b, is_16bit, u16, u10);
            };
            nir_def *er = enc_ch(nir_channel(&b, c, 0), true);
            nir_def *eg = enc_ch(nir_channel(&b, c, 1), true);
            nir_def *eb = enc_ch(nir_channel(&b, c, 2), true);
            nir_def *ea = nir_bcsel(&b, is_16bit, enc_ch(nir_channel(&b, c, 3), false), nir_imm_float(&b, 1.0f));
            nir_def *o0 = nir_bcsel(&b, is_16bit, eb, er);
            nir_def *o2 = nir_bcsel(&b, is_16bit, er, eb);
            res = nir_vec4(&b, o0, eg, o2, ea);
        }
        nir_variable *out = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "color");
        out->data.location = FRAG_RESULT_DATA0;
        nir_store_var(&b, out, res, 0xf);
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

    vst = nvair::nvair_validate_nir_for_nak(nir, &compiler->dev, true, verr, compiler->matrix_k);
    if (vst == NVAIR_OK && nir->info.stage != MESA_SHADER_COMPUTE) {
        vst = nvair::nvair_validate_sph_for_nak(&compiler->dev, nir, verr);
    }
    if (vst != NVAIR_OK) {
        ralloc_free(nir);
        *out_result = &nvair::alloc_error_result(vst, compiler->dev.sm, verr)->pub;
        return vst;
    }

    struct nak_fs_key fs_key {};
    struct nak_shader_bin *bin = nak_compile_shader(nir,
                                                    false,
                                                    compiler->nak,
                                                    static_cast<nir_variable_mode>(0),
                                                    (stage == MESA_SHADER_FRAGMENT) ? &fs_key : nullptr,
                                                    false);
    ralloc_free(nir);

    if (!bin) {
        *out_result =
            &nvair::alloc_error_result(NVAIR_ERR_NAK_COMPILE, compiler->dev.sm, "builtin shader compile failed")->pub;
        return NVAIR_ERR_NAK_COMPILE;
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
