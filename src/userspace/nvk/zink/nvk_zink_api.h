//
// nvk_zink_api.h
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

// SPDX-License-Identifier: MIT
#ifndef NVK_ZINK_API_H
#define NVK_ZINK_API_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define NVK_ZINK_EXPORT __attribute__((visibility("default")))
#else
#define NVK_ZINK_EXPORT
#endif

typedef struct nvk_zink_screen nvk_zink_screen_t;
typedef struct nvk_zink_context nvk_zink_context_t;

typedef struct nvk_zink_context_desc {
    bool core_profile;
    int major_version;
    int minor_version;
    int color_bits;
    int alpha_bits;
    int depth_bits;
    int stencil_bits;
    int samples;
    bool double_buffered;
    int swap_interval;
    uint32_t width;
    uint32_t height;
    void *metal_layer;         // Optional CAMetalLayer for presentation
    nvk_zink_context_t *share; // Optional shared OpenGL context
} nvk_zink_context_desc_t;

NVK_ZINK_EXPORT nvk_zink_screen_t *nvk_zink_screen_acquire(void);
NVK_ZINK_EXPORT void nvk_zink_screen_release(nvk_zink_screen_t *screen);

NVK_ZINK_EXPORT nvk_zink_context_t *nvk_zink_context_create(nvk_zink_screen_t *screen,
                                                            const nvk_zink_context_desc_t *desc);
NVK_ZINK_EXPORT void nvk_zink_context_destroy(nvk_zink_context_t *ctx);

NVK_ZINK_EXPORT bool nvk_zink_context_make_current(nvk_zink_context_t *ctx);
NVK_ZINK_EXPORT void nvk_zink_context_set_layer(
    nvk_zink_context_t *ctx, void *metal_layer, uint32_t width, uint32_t height, int swap_interval);
NVK_ZINK_EXPORT bool nvk_zink_context_swap_buffers(nvk_zink_context_t *ctx);

NVK_ZINK_EXPORT void *nvk_zink_get_proc_address(const char *func_name);
NVK_ZINK_EXPORT const char *nvk_zink_last_error(void);

#ifdef __cplusplus
}
#endif

#endif
