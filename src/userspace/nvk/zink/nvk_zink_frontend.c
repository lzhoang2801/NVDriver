//
// nvk_zink_frontend.c
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

// SPDX-License-Identifier: MIT

#include "nvk_zink_api.h"
#include "../wsi/nvk_darwin_wsi.h"

#include "util/os_time.h"
#include "util/macros.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "util/u_dl.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/simple_mtx.h"

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "frontend/api.h"
#include "frontend/sw_winsys.h"
#include "sw/null/null_sw_winsys.h"

#include "zink_public.h"
#include "zink_types.h"
#include "zink_resource.h"
#include "zink_screen.h"

#include "main/glthread.h"
#include "state_tracker/st_context.h"
#include "glapi/glapi.h"

#include <vulkan/vulkan.h>

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef __typeof__(&nvk_wsi_present_zink) present_image_fn;

struct nvk_zink_screen {
    struct pipe_frontend_screen fscreen;
    struct sw_winsys *sw_winsys;
    int refcnt;

    present_image_fn present;
};

struct nvk_zink_drawable {
    struct pipe_frontend_drawable base;
    struct st_visual visual;
    struct nvk_zink_screen *zscreen_wrap;
    struct pipe_screen *screen;
    struct pipe_resource *textures[ST_ATTACHMENT_COUNT];
    struct pipe_resource *msaa_textures[ST_ATTACHMENT_COUNT];

    void *metal_layer;
    uint32_t width;
    uint32_t height;
    uint32_t new_width;
    uint32_t new_height;
    int swap_interval;
    bool flushing;
};

struct nvk_zink_context {
    struct nvk_zink_screen *screen;
    struct st_context *st;
    struct nvk_zink_drawable *drawable;
    bool double_buffered;
};

static simple_mtx_t g_screen_mtx = SIMPLE_MTX_INITIALIZER;
static struct nvk_zink_screen *g_shared_screen = NULL;
static uint32_t g_drawable_id = 0;

static __thread char t_last_error[256] = "";

static void set_last_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(t_last_error, sizeof(t_last_error), fmt, ap);
    va_end(ap);
}

static inline struct nvk_zink_drawable *as_drawable(struct pipe_frontend_drawable *d) {
    return (struct nvk_zink_drawable *)d;
}

static void drawable_release_textures(struct nvk_zink_drawable *dr) {
    for (int i = 0; i < ST_ATTACHMENT_COUNT; i++) {
        pipe_resource_reference(&dr->textures[i], NULL);
        pipe_resource_reference(&dr->msaa_textures[i], NULL);
    }
}

static void drawable_resolve_msaa(struct pipe_context *pipe, struct pipe_resource *dst, struct pipe_resource *src) {
    if (!pipe || !dst || !src)
        return;
    struct pipe_blit_info blit;
    memset(&blit, 0, sizeof(blit));
    blit.dst.resource = dst;
    blit.dst.box.width = dst->width0;
    blit.dst.box.height = dst->height0;
    blit.dst.box.depth = 1;
    blit.dst.format = dst->format;
    blit.src.resource = src;
    blit.src.box.width = src->width0;
    blit.src.box.height = src->height0;
    blit.src.box.depth = 1;
    blit.src.format = src->format;
    blit.mask = PIPE_MASK_RGBA;
    blit.filter = PIPE_TEX_FILTER_NEAREST;
    pipe->blit(pipe, &blit);
}

static bool present_attachment(struct st_context *st, struct nvk_zink_drawable *dr, enum st_attachment_type att) {
    struct pipe_resource *tex = dr->textures[att];
    if (!dr->metal_layer || !tex) {
        st_context_flush(st, ST_FLUSH_END_OF_FRAME, NULL, NULL, NULL);
        return true;
    }
    if (!dr->zscreen_wrap->present) {
        set_last_error("The active Vulkan library has no Metal presenter");
        return false;
    }

    if (dr->msaa_textures[att])
        drawable_resolve_msaa(st->pipe, tex, dr->msaa_textures[att]);
    struct pipe_fence_handle *fence = NULL;
    st_context_flush(st, ST_FLUSH_END_OF_FRAME, &fence, NULL, NULL);
    bool done = fence && dr->screen->fence_finish(dr->screen, st->pipe, fence, OS_TIMEOUT_INFINITE);
    dr->screen->fence_reference(dr->screen, &fence, NULL);
    if (!done) {
        set_last_error("Zink framebuffer flush failed");
        return false;
    }
    struct zink_resource *res = zink_resource(tex);
    if (!res->obj || !res->obj->image || res->layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        set_last_error("Zink framebuffer is not ready to present");
        return false;
    }
    struct zink_screen *zs = zink_screen(dr->screen);
    VkResult result = dr->zscreen_wrap->present(zs->queue,
                                                zs->queue_lock,
                                                dr->metal_layer,
                                                res->obj->image,
                                                res->layout,
                                                tex->width0,
                                                tex->height0,
                                                dr->swap_interval);
    if (result != VK_SUCCESS)
        set_last_error("Metal presentation failed (%d)", result);
    return result == VK_SUCCESS;
}

static bool drawable_flush_front(struct st_context *st,
                                 struct pipe_frontend_drawable *drawable,
                                 enum st_attachment_type statt) {
    struct nvk_zink_drawable *dr = as_drawable(drawable);
    if (!st || !dr->metal_layer || statt != ST_ATTACHMENT_FRONT_LEFT)
        return true;
    if (dr->flushing)
        return true;

    dr->flushing = true;
    bool success = present_attachment(st, dr, statt);
    dr->flushing = false;
    return success;
}

static bool drawable_validate(struct st_context *st,
                              struct pipe_frontend_drawable *drawable,
                              const enum st_attachment_type *statts,
                              unsigned count,
                              struct pipe_resource **out,
                              struct pipe_resource **resolve) {
    (void)st;
    if (resolve)
        *resolve = NULL;

    struct nvk_zink_drawable *dr = as_drawable(drawable);
    uint32_t w = dr->new_width ? dr->new_width : 1u;
    uint32_t h = dr->new_height ? dr->new_height : 1u;

    if (dr->width != w || dr->height != h) {
        drawable_release_textures(dr);
        dr->width = w;
        dr->height = h;
    }
    struct pipe_resource templ;
    memset(&templ, 0, sizeof(templ));
    templ.target = PIPE_TEXTURE_2D;
    templ.width0 = w;
    templ.height0 = h;
    templ.depth0 = 1;
    templ.array_size = 1;
    templ.last_level = 0;

    for (unsigned i = 0; i < count; ++i) {
        enum st_attachment_type att = statts[i];
        if (att >= ST_ATTACHMENT_COUNT)
            return false;
        bool depth = att == ST_ATTACHMENT_DEPTH_STENCIL;
        templ.format = depth ? dr->visual.depth_stencil_format : dr->visual.color_format;
        templ.bind = depth ? PIPE_BIND_DEPTH_STENCIL : (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
        templ.nr_samples = depth && dr->visual.samples > 1 ? dr->visual.samples : 0;
        templ.nr_storage_samples = templ.nr_samples;
        if (!dr->textures[att])
            dr->textures[att] = dr->screen->resource_create(dr->screen, &templ);
        if (!dr->textures[att]) {
            set_last_error("Failed to allocate attachment %d (%ux%u)", att, w, h);
            return false;
        }
        if (!depth && dr->visual.samples > 1 && !dr->msaa_textures[att]) {
            templ.bind = PIPE_BIND_RENDER_TARGET;
            templ.nr_samples = templ.nr_storage_samples = dr->visual.samples;
            dr->msaa_textures[att] = dr->screen->resource_create(dr->screen, &templ);
            if (!dr->msaa_textures[att]) {
                set_last_error("Failed to allocate %u-sample framebuffer", dr->visual.samples);
                return false;
            }
        }
    }
    for (unsigned i = 0; i < count; i++) {
        enum st_attachment_type att = statts[i];
        struct pipe_resource *ret_tex =
            (dr->visual.samples > 1 && dr->msaa_textures[att]) ? dr->msaa_textures[att] : dr->textures[att];
        pipe_resource_reference(&out[i], ret_tex);
    }

    return true;
}

static struct nvk_zink_drawable *drawable_create(struct nvk_zink_screen *screen,
                                                 const struct st_visual *visual,
                                                 void *metal_layer,
                                                 uint32_t width,
                                                 uint32_t height,
                                                 int swap_interval) {
    struct nvk_zink_drawable *dr = CALLOC_STRUCT(nvk_zink_drawable);
    if (!dr)
        return NULL;

    dr->visual = *visual;
    dr->zscreen_wrap = screen;
    dr->screen = screen->fscreen.screen;
    dr->new_width = width ? width : 1280u;
    dr->new_height = height ? height : 720u;

    dr->base.visual = &dr->visual;
    dr->base.flush_front = drawable_flush_front;
    dr->base.validate = drawable_validate;
    dr->base.fscreen = &screen->fscreen;
    dr->base.ID = p_atomic_inc_return(&g_drawable_id);
    p_atomic_set(&dr->base.stamp, 1);

    dr->metal_layer = metal_layer;
    dr->swap_interval = MAX2(0, swap_interval);
    return dr;
}

static void drawable_destroy(struct nvk_zink_drawable *dr) {
    if (!dr)
        return;
    st_api_destroy_drawable(&dr->base);
    drawable_release_textures(dr);
    FREE(dr);
}

static void screen_set_background_context(struct st_context *st, struct util_queue_monitoring *queue_info) {
    (void)st;
    (void)queue_info;
}

NVK_ZINK_EXPORT nvk_zink_screen_t *nvk_zink_screen_acquire(void) {
    simple_mtx_lock(&g_screen_mtx);
    if (g_shared_screen) {
        g_shared_screen->refcnt++;
        simple_mtx_unlock(&g_screen_mtx);
        return g_shared_screen;
    }

    struct nvk_zink_screen *s = CALLOC_STRUCT(nvk_zink_screen);
    if (!s) {
        simple_mtx_unlock(&g_screen_mtx);
        set_last_error("Out of memory allocating nvk_zink_screen");
        return NULL;
    }

    s->sw_winsys = null_sw_create();

    struct pipe_screen *pscreen = zink_create_screen(s->sw_winsys, NULL);
    if (!pscreen) {
        if (s->sw_winsys && s->sw_winsys->destroy)
            s->sw_winsys->destroy(s->sw_winsys);
        FREE(s);
        simple_mtx_unlock(&g_screen_mtx);
        set_last_error("zink_create_screen() failed");
        return NULL;
    }

    s->fscreen.screen = pscreen;
    s->fscreen.broken_invalidate = true;
    s->fscreen.set_background_context = screen_set_background_context;

    struct zink_screen *zs = zink_screen(pscreen);

    if (zs->loader_lib)
        s->present = (present_image_fn)util_dl_get_proc_address(zs->loader_lib, "nvk_wsi_present_zink");

    s->refcnt = 1;
    g_shared_screen = s;
    simple_mtx_unlock(&g_screen_mtx);
    return s;
}

NVK_ZINK_EXPORT void nvk_zink_screen_release(nvk_zink_screen_t *screen) {
    if (!screen)
        return;
    simple_mtx_lock(&g_screen_mtx);
    if (--screen->refcnt > 0) {
        simple_mtx_unlock(&g_screen_mtx);
        return;
    }
    if (g_shared_screen == screen)
        g_shared_screen = NULL;
    simple_mtx_unlock(&g_screen_mtx);

    st_screen_destroy(&screen->fscreen);
    if (screen->fscreen.screen)
        screen->fscreen.screen->destroy(screen->fscreen.screen);
    if (screen->sw_winsys && screen->sw_winsys->destroy)
        screen->sw_winsys->destroy(screen->sw_winsys);
    FREE(screen);
}

NVK_ZINK_EXPORT nvk_zink_context_t *nvk_zink_context_create(nvk_zink_screen_t *screen,
                                                            const nvk_zink_context_desc_t *desc) {
    if (!screen) {
        screen = nvk_zink_screen_acquire();
        if (!screen)
            return NULL;
    } else {
        simple_mtx_lock(&g_screen_mtx);
        screen->refcnt++;
        simple_mtx_unlock(&g_screen_mtx);
    }

    struct nvk_zink_context *ctx = CALLOC_STRUCT(nvk_zink_context);
    if (!ctx) {
        nvk_zink_screen_release(screen);
        set_last_error("Out of memory allocating nvk_zink_context");
        return NULL;
    }
    ctx->screen = screen;

    bool core = desc ? desc->core_profile : true;
    bool dbl = desc ? desc->double_buffered : true;
    int depth_bits = desc ? desc->depth_bits : 24;
    int stencil_bits = desc ? desc->stencil_bits : 8;
    int samples = (desc && desc->samples > 1) ? desc->samples : 1;
    uint32_t w = (desc && desc->width) ? desc->width : 1280u;
    uint32_t h = (desc && desc->height) ? desc->height : 720u;
    int swap_interval = desc ? desc->swap_interval : 0;
    void *metal_layer = desc ? desc->metal_layer : NULL;

    struct st_visual vis;
    memset(&vis, 0, sizeof(vis));
    vis.color_format = PIPE_FORMAT_BGRA8888_UNORM;
    if (depth_bits > 0 || stencil_bits > 0)
        vis.depth_stencil_format = PIPE_FORMAT_Z24_UNORM_S8_UINT;
    else
        vis.depth_stencil_format = PIPE_FORMAT_NONE;
    vis.accum_format = PIPE_FORMAT_NONE;
    vis.samples = samples;
    vis.buffer_mask = ST_ATTACHMENT_FRONT_LEFT_MASK;
    if (dbl)
        vis.buffer_mask |= ST_ATTACHMENT_BACK_LEFT_MASK;
    if (vis.depth_stencil_format != PIPE_FORMAT_NONE)
        vis.buffer_mask |= ST_ATTACHMENT_DEPTH_STENCIL_MASK;

    struct st_context_attribs attribs;
    memset(&attribs, 0, sizeof(attribs));
    attribs.profile = core ? API_OPENGL_CORE : API_OPENGL_COMPAT;
    attribs.major = (desc && desc->major_version > 0) ? desc->major_version : (core ? 4 : 2);
    attribs.minor = (desc && desc->major_version > 0) ? desc->minor_version : 1;
    if (__normal_user() && debug_get_bool_option("MESA_NO_ERROR", false))
        attribs.flags |= ST_CONTEXT_FLAG_NO_ERROR;
    attribs.visual = vis;
    attribs.options.force_glsl_extensions_warn = false;
    attribs.options.allow_glsl_extension_directive_midshader = true;
    attribs.options.allow_glsl_120_subset_in_110 = true;
    attribs.options.glsl_zero_init = false;

    enum st_context_error err = ST_CONTEXT_SUCCESS;
    struct st_context *share_st = (desc && desc->share) ? desc->share->st : NULL;
    ctx->st = st_api_create_context(&screen->fscreen, &attribs, &err, share_st);
    if (!ctx->st) {
        FREE(ctx);
        nvk_zink_screen_release(screen);
        set_last_error("st_api_create_context failed (err=%d core=%d)", (int)err, (int)core);
        return NULL;
    }
    ctx->st->frontend_context = ctx;
    ctx->double_buffered = dbl;

    ctx->drawable = drawable_create(screen, &vis, metal_layer, w, h, swap_interval);
    if (!ctx->drawable) {
        st_destroy_context(ctx->st);
        FREE(ctx);
        nvk_zink_screen_release(screen);
        set_last_error("Failed to create Zink drawable");
        return NULL;
    }

    if (debug_get_bool_option("mesa_glthread", false))
        _mesa_glthread_init(ctx->st->ctx);

    return ctx;
}

NVK_ZINK_EXPORT void nvk_zink_context_destroy(nvk_zink_context_t *ctx) {
    if (!ctx)
        return;
    if (ctx->st) {
        if (ctx->st->ctx)
            _mesa_glthread_finish(ctx->st->ctx);
        st_context_flush(ctx->st, 0, NULL, NULL, NULL);
        if (st_api_get_current() == ctx->st)
            st_api_make_current(NULL, NULL, NULL);
        st_destroy_context(ctx->st);
        ctx->st = NULL;
    }
    if (ctx->drawable) {
        drawable_destroy(ctx->drawable);
        ctx->drawable = NULL;
    }
    struct nvk_zink_screen *s = ctx->screen;
    FREE(ctx);
    nvk_zink_screen_release(s);
}

NVK_ZINK_EXPORT bool nvk_zink_context_make_current(nvk_zink_context_t *ctx) {
    struct st_context *cur = st_api_get_current();
    if (cur && cur->ctx && (!ctx || cur != ctx->st))
        _mesa_glthread_finish(cur->ctx);
    if (!ctx)
        return st_api_make_current(NULL, NULL, NULL);
    if (!ctx->st || !ctx->drawable) {
        set_last_error("Invalid nvk_zink_context");
        return false;
    }
    return st_api_make_current(ctx->st, &ctx->drawable->base, &ctx->drawable->base);
}

NVK_ZINK_EXPORT void nvk_zink_context_set_layer(
    nvk_zink_context_t *ctx, void *metal_layer, uint32_t width, uint32_t height, int swap_interval) {
    if (!ctx || !ctx->drawable)
        return;
    struct nvk_zink_drawable *dr = ctx->drawable;
    const bool resize = width && height && (width != dr->new_width || height != dr->new_height);
    const bool rebind = dr->metal_layer != metal_layer;
    if (!resize && !rebind && dr->swap_interval == swap_interval)
        return;
    if (ctx->st->ctx)
        _mesa_glthread_finish(ctx->st->ctx);
    if (rebind)
        st_context_flush(ctx->st, 0, NULL, NULL, NULL);
    if (resize) {
        dr->new_width = width;
        dr->new_height = height;
    }
    dr->swap_interval = swap_interval;
    if (rebind || resize) {
        dr->metal_layer = metal_layer;
        p_atomic_inc(&dr->base.stamp);
        st_context_invalidate_state(ctx->st, ST_INVALIDATE_FB_STATE);
    }
}

NVK_ZINK_EXPORT bool nvk_zink_context_swap_buffers(nvk_zink_context_t *ctx) {
    if (!ctx || !ctx->st || !ctx->drawable) {
        set_last_error("swap_buffers called on invalid context");
        return false;
    }
    struct nvk_zink_drawable *dr = ctx->drawable;
    struct gl_context *glctx = ctx->st->ctx;

    if (glctx)
        _mesa_glthread_finish(glctx);
    if (dr->flushing)
        return true;
    enum st_attachment_type att = ctx->double_buffered ? ST_ATTACHMENT_BACK_LEFT : ST_ATTACHMENT_FRONT_LEFT;
    dr->flushing = true;
    bool success = present_attachment(ctx->st, dr, att);
    dr->flushing = false;
    if (!success)
        return false;
    if (ctx->double_buffered && dr->textures[ST_ATTACHMENT_BACK_LEFT]) {
        SWAP(dr->textures[ST_ATTACHMENT_BACK_LEFT], dr->textures[ST_ATTACHMENT_FRONT_LEFT]);
        SWAP(dr->msaa_textures[ST_ATTACHMENT_BACK_LEFT], dr->msaa_textures[ST_ATTACHMENT_FRONT_LEFT]);
        p_atomic_inc(&dr->base.stamp);
        st_context_invalidate_state(ctx->st, ST_INVALIDATE_FB_STATE);
    }

    return true;
}

NVK_ZINK_EXPORT void *nvk_zink_get_proc_address(const char *func_name) {
    if (!func_name || !func_name[0])
        return NULL;
    return (void *)_mesa_glapi_get_proc_address(func_name);
}

NVK_ZINK_EXPORT const char *nvk_zink_last_error(void) { return t_last_error; }
