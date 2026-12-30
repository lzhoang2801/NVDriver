//
// nvkcl.h
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

/* SPDX-License-Identifier: MIT */
/* Pure-NIR implementations of NVK's 3 small compute helpers (zero LLVM/OpenCL dependency). */
#ifndef NVKCL_H
#define NVKCL_H

#include "nir_builder.h"

#ifdef __cplusplus
extern "C" {
#endif

void nvk_clear_r32g32b32(nir_builder *b, nir_def *out, nir_def *row_stride_components, nir_def *width, nir_def *color);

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
                      nir_def *flags);

void nvk_copy_indirect(nir_builder *b, nir_def *in, nir_def *in_stride, nir_def *out, nir_def *count);

#ifdef __cplusplus
}
#endif

#endif /* NVKCL_H */
