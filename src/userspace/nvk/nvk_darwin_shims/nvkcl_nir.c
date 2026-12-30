//
// nvkcl_nir.c
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

/* SPDX-License-Identifier: MIT */
/* Pure-NIR builder implementations of NVK's 3 small compute helpers:
 *   1. nvk_clear_r32g32b32
 *   2. nvk_copy_queries
 *   3. nvk_copy_indirect
 */

#include "nvkcl.h"

#include "cl/nvk_copy_indirect.h"
#include "nv_push.h"
#include "nv_push_cl90b5.h"
#include "vulkan/vulkan_core.h"

void nvk_clear_r32g32b32(nir_builder *b, nir_def *out, nir_def *row_stride_components, nir_def *width, nir_def *color) {
    nir_def *gid = nir_load_global_invocation_id(b, 32);
    nir_def *x = nir_channel(b, gid, 0);
    nir_def *y = nir_channel(b, gid, 1);

    nir_push_if(b, nir_ult(b, x, width));
    {
        nir_def *elem = nir_iadd(b, nir_imul(b, row_stride_components, nir_u2u64(b, y)), nir_u2u64(b, x));
        nir_def *addr = nir_iadd(b, out, nir_ishl_imm(b, elem, 2));

        nir_def *mod3 = nir_umod(b, x, nir_imm_int(b, 3));
        nir_def *c0 = nir_channel(b, color, 0);
        nir_def *c1 = nir_channel(b, color, 1);
        nir_def *c2 = nir_channel(b, color, 2);
        nir_def *val = nir_bcsel(b, nir_ieq_imm(b, mod3, 0), c0, nir_bcsel(b, nir_ieq_imm(b, mod3, 1), c1, c2));

        nir_store_global(b, val, addr, .align_mul = 4);
    }
    nir_pop_if(b, NULL);
}

static void emit_write_query(nir_builder *b, nir_def *dst_base, nir_def *idx, nir_def *is_64, nir_def *val64) {
    nir_push_if(b, is_64);
    {
        nir_def *addr64 = nir_iadd(b, dst_base, nir_ishl_imm(b, nir_u2u64(b, idx), 3));
        nir_store_global(b, val64, addr64, .align_mul = 8);
    }
    nir_push_else(b, NULL);
    {
        nir_def *addr32 = nir_iadd(b, dst_base, nir_ishl_imm(b, nir_u2u64(b, idx), 2));
        nir_store_global(b, nir_u2u32(b, val64), addr32, .align_mul = 4);
    }
    nir_pop_if(b, NULL);
}

void nvk_copy_queries(nir_builder *b,
                      nir_def *pool_addr,
                      nir_def *available_stride,
                      nir_def *reports_start,
                      nir_def *report_count,
                      nir_def *query_stride,
                      nir_def *first_query,
                      nir_def *query_count,
                      nir_def *dst_addr,
                      nir_def *dst_stride,
                      nir_def *flags) {
    nir_def *i = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);

    nir_push_if(b, nir_ult(b, i, query_count));
    {
        nir_def *query = nir_iadd(b, first_query, i);
        nir_def *avail_offs = nir_imul(b, nir_u2u64(b, query), nir_u2u64(b, available_stride));
        nir_def *avail_u32 = nir_load_global(b, 1, 32, nir_iadd(b, pool_addr, avail_offs), .align_mul = 4);
        nir_def *available = nir_ine_imm(b, avail_u32, 0);

        nir_def *partial = nir_ine_imm(b, nir_iand_imm(b, flags, VK_QUERY_RESULT_PARTIAL_BIT), 0);
        nir_def *write_results = nir_ior(b, available, partial);
        nir_def *is_64 = nir_ine_imm(b, nir_iand_imm(b, flags, VK_QUERY_RESULT_64_BIT), 0);

        nir_def *report_base = nir_iadd(b,
                                        nir_iadd(b, pool_addr, nir_u2u64(b, reports_start)),
                                        nir_imul(b, nir_u2u64(b, query), nir_u2u64(b, query_stride)));
        nir_def *dst_base = nir_iadd(b, dst_addr, nir_imul(b, dst_stride, nir_u2u64(b, i)));

        nir_push_if(b, write_results);
        {
            nir_variable *r_var = nir_local_variable_create(b->impl, glsl_uint_type(), "r");
            nir_store_var(b, r_var, nir_imm_int(b, 0), 1);

            nir_push_loop(b);
            {
                nir_def *r = nir_load_var(b, r_var);
                nir_push_if(b, nir_uge(b, r, report_count));
                {
                    nir_jump(b, nir_jump_break);
                }
                nir_pop_if(b, NULL);

                nir_def *rep_addr = nir_iadd(b, report_base, nir_ishl_imm(b, nir_u2u64(b, r), 4));
                nir_def *rep_val = nir_load_global(b, 1, 64, rep_addr, .align_mul = 8);
                emit_write_query(b, dst_base, r, is_64, rep_val);

                nir_store_var(b, r_var, nir_iadd_imm(b, r, 1), 1);
            }
            nir_pop_loop(b, NULL);
        }
        nir_pop_if(b, NULL);

        nir_def *with_avail = nir_ine_imm(b, nir_iand_imm(b, flags, VK_QUERY_RESULT_WITH_AVAILABILITY_BIT), 0);
        nir_push_if(b, with_avail);
        {
            nir_def *avail64 = nir_b2i64(b, available);
            emit_write_query(b, dst_base, report_count, is_64, avail64);
        }
        nir_pop_if(b, NULL);
    }
    nir_pop_if(b, NULL);
}

void nvk_copy_indirect(nir_builder *b, nir_def *in, nir_def *in_stride, nir_def *out, nir_def *count) {
    uint32_t tmpl[NVK_COPY_INDIRECT_CMD_WORDS] = {0};
    struct nv_push push;
    nv_push_init(&push, tmpl, ARRAY_SIZE(tmpl), BITFIELD_BIT(SUBC_NV90B5));
    P_MTHD(&push, NV90B5, OFFSET_IN_UPPER);
    P_NV90B5_OFFSET_IN_UPPER(&push, 0);
    P_NV90B5_OFFSET_IN_LOWER(&push, 0);
    P_NV90B5_OFFSET_OUT_UPPER(&push, 0);
    P_NV90B5_OFFSET_OUT_LOWER(&push, 0);
    P_MTHD(&push, NV90B5, LINE_LENGTH_IN);
    P_NV90B5_LINE_LENGTH_IN(&push, 0);
    P_IMMD_WORD(&push,
                NV90B5,
                LAUNCH_DMA,
                {
                    .data_transfer_type = DATA_TRANSFER_TYPE_PIPELINED,
                    .multi_line_enable = MULTI_LINE_ENABLE_FALSE,
                    .flush_enable = FLUSH_ENABLE_TRUE,
                    .src_memory_layout = SRC_MEMORY_LAYOUT_PITCH,
                    .dst_memory_layout = DST_MEMORY_LAYOUT_PITCH,
                    .remap_enable = REMAP_ENABLE_FALSE,
                });
    _Static_assert(NVK_COPY_INDIRECT_CMD_WORDS == 8, "The indirect template uses two four-word stores");

    nir_def *i = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);

    nir_push_if(b, nir_ult(b, i, count));
    {
        nir_def *cmd_addr = nir_iadd(b, in, nir_imul(b, nir_u2u64(b, i), in_stride));
        nir_def *src_addr = nir_load_global(b, 1, 64, cmd_addr, .align_mul = 8);
        nir_def *dst_addr = nir_load_global(b, 1, 64, nir_iadd_imm(b, cmd_addr, 8), .align_mul = 8);
        nir_def *copy_sz = nir_load_global(b, 1, 64, nir_iadd_imm(b, cmd_addr, 16), .align_mul = 8);

        nir_def *src_lo = nir_unpack_64_2x32_split_x(b, src_addr);
        nir_def *src_hi = nir_unpack_64_2x32_split_y(b, src_addr);
        nir_def *dst_lo = nir_unpack_64_2x32_split_x(b, dst_addr);
        nir_def *dst_hi = nir_unpack_64_2x32_split_y(b, dst_addr);
        nir_def *sz_lo = nir_unpack_64_2x32_split_x(b, copy_sz);

        nir_def *w0_3 = nir_vec4(b, nir_imm_int(b, tmpl[0]), src_hi, src_lo, dst_hi);
        nir_def *w4_7 = nir_vec4(b, dst_lo, nir_imm_int(b, tmpl[5]), sz_lo, nir_imm_int(b, tmpl[7]));

        nir_def *out_addr = nir_iadd(b, out, nir_ishl_imm(b, nir_u2u64(b, i), 5));
        nir_store_global(b, w0_3, out_addr, .align_mul = 16);
        nir_store_global(b, w4_7, nir_iadd_imm(b, out_addr, 16), .align_mul = 16);
    }
    nir_pop_if(b, NULL);
}
