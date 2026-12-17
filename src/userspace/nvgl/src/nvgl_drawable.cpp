//
// nvgl_drawable.cpp
// NVGLDriver - Native macOS WindowServer / IOAccelGLDrawable + IOSurface presentation
// Directly through NVGeForce.kext (ZERO Metal.framework)
//

#include "nvgl/nvgl_internal.h"

#include <cstring>

static inline uint32_t rd_u32(const void *p, size_t off) {
    uint32_t v = 0;
    memcpy(&v, (const uint8_t *)p + off, sizeof(v));
    return v;
}
static inline void wr_u32(void *p, size_t off, uint32_t v) {
    memcpy((uint8_t *)p + off, &v, sizeof(v));
}
static inline void *rd_ptr(const void *p, size_t off) {
    void *v = nullptr;
    memcpy(&v, (const uint8_t *)p + off, sizeof(v));
    return v;
}

// Forward declarations from nvgl_context.cpp
extern "C" void gldUpdateDrawFramebuffer(void *ctx_raw, uint32_t dirty_mask);
extern "C" void gldUpdateReadFramebuffer(void *ctx_raw, uint32_t dirty_mask);

static void register_device_drawable(NVGLDeviceRec *dev,
                                     uint32_t sid,
                                     uint32_t gl_format,
                                     uint32_t gl_type,
                                     uint32_t width,
                                     uint32_t height,
                                     IOSurfaceRef front_surf) {
    if (!dev || sid == 0) return;
    pthread_mutex_lock(&dev->drawable_lock);
    int free_slot = -1;
    for (int i = 0; i < NVGL_MAX_REG_DRAWABLES; ++i) {
        if (dev->reg_drawables[i].in_use && dev->reg_drawables[i].sid == sid) {
            dev->reg_drawables[i].gl_format = gl_format;
            dev->reg_drawables[i].gl_type = gl_type;
            dev->reg_drawables[i].width = width;
            dev->reg_drawables[i].height = height;
            if (dev->reg_drawables[i].front_iosurf != front_surf) {
                if (front_surf) CFRetain(front_surf);
                if (dev->reg_drawables[i].front_iosurf) CFRelease(dev->reg_drawables[i].front_iosurf);
                dev->reg_drawables[i].front_iosurf = front_surf;
            }
            pthread_mutex_unlock(&dev->drawable_lock);
            return;
        }
        if (!dev->reg_drawables[i].in_use && free_slot < 0) {
            free_slot = i;
        }
    }
    if (free_slot >= 0) {
        dev->reg_drawables[free_slot].sid = sid;
        dev->reg_drawables[free_slot].gl_format = gl_format;
        dev->reg_drawables[free_slot].gl_type = gl_type;
        dev->reg_drawables[free_slot].width = width;
        dev->reg_drawables[free_slot].height = height;
        if (front_surf) CFRetain(front_surf);
        dev->reg_drawables[free_slot].front_iosurf = front_surf;
        dev->reg_drawables[free_slot].in_use = true;
    }
    pthread_mutex_unlock(&dev->drawable_lock);
}

static void update_device_drawable_front(NVGLDeviceRec *dev, uint32_t sid, IOSurfaceRef front_surf) {
    if (!dev || sid == 0 || !front_surf) return;
    pthread_mutex_lock(&dev->drawable_lock);
    for (int i = 0; i < NVGL_MAX_REG_DRAWABLES; ++i) {
        if (dev->reg_drawables[i].in_use && dev->reg_drawables[i].sid == sid) {
            if (dev->reg_drawables[i].front_iosurf != front_surf) {
                CFRetain(front_surf);
                if (dev->reg_drawables[i].front_iosurf) CFRelease(dev->reg_drawables[i].front_iosurf);
                dev->reg_drawables[i].front_iosurf = front_surf;
            }
            break;
        }
    }
    pthread_mutex_unlock(&dev->drawable_lock);
}

static void unregister_device_drawable(NVGLDeviceRec *dev, uint32_t sid) {
    if (!dev || sid == 0) return;
    pthread_mutex_lock(&dev->drawable_lock);
    for (int i = 0; i < NVGL_MAX_REG_DRAWABLES; ++i) {
        if (dev->reg_drawables[i].in_use && dev->reg_drawables[i].sid == sid) {
            if (dev->reg_drawables[i].front_iosurf) {
                CFRelease(dev->reg_drawables[i].front_iosurf);
                dev->reg_drawables[i].front_iosurf = nullptr;
            }
            dev->reg_drawables[i].in_use = false;
            dev->reg_drawables[i].sid = 0;
        }
    }
    pthread_mutex_unlock(&dev->drawable_lock);
}

extern "C" void nvgl_drawable_release_resources(NVGLContextRec *ctx) {
    if (!ctx) return;
    NVGLAttachedDrawable *d = &ctx->drawable;
    for (int i = 0; i < 2; ++i) {
        if (d->color_valid[i]) {
            nvgl_buffer_free(&d->color_buf[i]);
            d->color_valid[i] = false;
        }
        if (d->color_iosurf[i]) {
            CFRelease(d->color_iosurf[i]);
            d->color_iosurf[i] = nullptr;
        }
    }
    if (d->render_color_valid) {
        nvgl_buffer_free(&d->render_color_buf);
        d->render_color_valid = false;
    }
    if (d->fallback_color_valid) {
        nvgl_buffer_free(&d->fallback_color_buf);
        d->fallback_color_valid = false;
    }
    if (d->ds_valid) {
        nvgl_buffer_free(&d->ds_buf);
        d->ds_valid = false;
        d->ds_width = 0;
        d->ds_height = 0;
    }
}

extern "C" bool nvgl_drawable_ensure_depth_stencil(NVGLContextRec *ctx, uint32_t w, uint32_t h) {
    if (!ctx || !ctx->dev || w == 0 || h == 0) {
        return false;
    }
    NVGLAttachedDrawable *d = &ctx->drawable;
    if (d->ds_valid && d->ds_width == w && d->ds_height == h) {
        return true;
    }
    if (d->ds_valid) {
        nvgl_buffer_free(&d->ds_buf);
        d->ds_valid = false;
    }

    NVMTLTextureDesc td = {};
    td.mtl_pixel_format = 255u; // Depth24Unorm_Stencil8
    td.dim = NVMTL_TEX_DIM_2D;
    td.width = w;
    td.height = h;
    td.depth = 1;
    td.array_len = 1;
    td.mip_levels = 1;
    td.sample_count = 1;
    td.linear = false;

    if (!nvmtl_texture_layout_init(&ctx->dev->hw_info, &td, &d->ds_layout)) {
        return false;
    }
    size_t sz = (size_t)d->ds_layout.size_bytes;
    if (sz < 4096) sz = 4096;
    // NVIDIA Turing+ hardware requires block-linear depth/stencil surfaces in VRAM with Z24S8 PTE kind.
    if (!nvgl_buffer_alloc_ex(ctx->dev->ioaccel_dev, sz, true, false, NVGL_RES_FLAG_DEPTH_Z24S8, &d->ds_buf)) {
        return false;
    }
    d->ds_valid = true;
    d->ds_width = w;
    d->ds_height = h;
    return true;
}

static bool wrap_drawable_iosurfaces(NVGLContextRec *ctx, uint32_t width, uint32_t height) {
    NVGLAttachedDrawable *d = &ctx->drawable;
    if (!d->ioaccel_drawable || !ctx->dev) {
        return false;
    }

    int num_bufs = d->double_buffered ? 2 : 1;
    bool any_wrapped = false;

    for (int i = 0; i < num_bufs; ++i) {
        IOSurfaceRef surf = nvgl_drawable_lookup_iosurface(d->ioaccel_drawable, (uint32_t)i);
        if (!surf) {
            NVGL_LOG("wrap_drawable_iosurfaces: lookup index %d returned NULL", i);
            continue;
        }

        uint32_t sw = (uint32_t)IOSurfaceGetWidth(surf);
        uint32_t sh = (uint32_t)IOSurfaceGetHeight(surf);
        uint32_t bpr = (uint32_t)IOSurfaceGetBytesPerRow(surf);
        OSType pfmt = IOSurfaceGetPixelFormat(surf);
        uint64_t mtl_fmt = 80u; // BGRA8Unorm (WindowServer default 'BGRA')
        if (pfmt == 'RGBA' || pfmt == 'ABGR') {
            mtl_fmt = 70u;
        } else if (pfmt == 'RGhA') {
            mtl_fmt = 115u; // RGBA16Float
        }

        if (!nvgl_buffer_from_iosurface(ctx->dev->ioaccel_dev, surf, 0, &d->color_buf[i])) {
            NVGL_LOG("wrap_drawable_iosurfaces: nvgl_buffer_from_iosurface failed idx=%d id=%u",
                     i,
                     (unsigned)IOSurfaceGetID(surf));
            CFRelease(surf);
            continue;
        }

        NVMTLTextureDesc td = {};
        td.mtl_pixel_format = mtl_fmt;
        td.dim = NVMTL_TEX_DIM_2D;
        td.width = sw ? sw : width;
        td.height = sh ? sh : height;
        td.depth = 1;
        td.array_len = 1;
        td.mip_levels = 1;
        td.sample_count = 1;
        if (d->color_buf[i].is_vram && d->color_buf[i].is_block_linear) {
            td.linear = false;
            td.explicit_row_stride_bytes = 0;
        } else {
            td.linear = true;
            td.explicit_row_stride_bytes = bpr;
        }

        if (!nvmtl_texture_layout_init(&ctx->dev->hw_info, &td, &d->color_layout[i])) {
            NVGL_LOG("wrap_drawable_iosurfaces: nvmtl_texture_layout failed idx=%d (%ux%u bpr=%u fmt=0x%x)",
                     i,
                     td.width,
                     td.height,
                     bpr,
                     (unsigned)pfmt);
            nvgl_buffer_free(&d->color_buf[i]);
            CFRelease(surf);
            continue;
        }

        d->color_iosurf[i] = surf; // Keep retained ref
        d->color_valid[i] = true;
        any_wrapped = true;

        NVGL_LOG("Wrapped WindowServer IOSurface[%d] id=%u %ux%u bpr=%u vram=%d bl=%d gpu_va=0x%llx res_id=%u",
                 i,
                 (unsigned)IOSurfaceGetID(surf),
                 td.width,
                 td.height,
                 bpr,
                 d->color_buf[i].is_vram ? 1 : 0,
                 d->color_buf[i].is_block_linear ? 1 : 0,
                 (unsigned long long)d->color_buf[i].gpu_va,
                 d->color_buf[i].resource_id);
    }

    // If double-buffered requested but WindowServer only handed back 1 IOSurface, alias back=front=0.
    // Match AppleMetalOpenGLRenderer's initial [1, 0] ring order so the first present flushes index 0.
    if (d->double_buffered && d->color_valid[0] && !d->color_valid[1]) {
        d->front_idx = 0;
        d->back_idx = 0;
    } else if (d->double_buffered && d->color_valid[0] && d->color_valid[1]) {
        d->front_idx = 1;
        d->back_idx = 0;
    } else {
        d->front_idx = 0;
        d->back_idx = 0;
    }

    // Allocate block-linear backing color buffer so NVIDIA 3D engine can pair it with HW depth/stencil
    if (any_wrapped) {
        NVMTLTextureDesc rtd = {};
        rtd.mtl_pixel_format = d->color_layout[0].mtl_pixel_format;
        rtd.dim = NVMTL_TEX_DIM_2D;
        rtd.width = d->color_layout[0].width;
        rtd.height = d->color_layout[0].height;
        rtd.depth = 1;
        rtd.array_len = 1;
        rtd.mip_levels = 1;
        rtd.sample_count = 1;
        rtd.linear = false;
        if (nvmtl_texture_layout_init(&ctx->dev->hw_info, &rtd, &d->render_color_layout)) {
            size_t rsz = (size_t)d->render_color_layout.size_bytes;
            if (rsz < 4096) rsz = 4096;
            // Allocate block-linear render color target in GDDR6 VRAM (336 GB/s) for full GPU fillrate
            if (nvgl_buffer_alloc(ctx->dev->ioaccel_dev, rsz, true, false, &d->render_color_buf)) {
                d->render_color_valid = true;
            } else if (nvgl_buffer_alloc(ctx->dev->ioaccel_dev, rsz, false, false, &d->render_color_buf)) {
                memset(d->render_color_buf.cpu_ptr, 0, rsz);
                d->render_color_valid = true;
            }
        }
    }

    return any_wrapped;
}

static bool ensure_fallback_color_buffer(NVGLContextRec *ctx, uint32_t width, uint32_t height) {
    NVGLAttachedDrawable *d = &ctx->drawable;
    if (width == 0) width = 64;
    if (height == 0) height = 64;
    if (d->fallback_color_valid && d->fallback_color_layout.width == width &&
        d->fallback_color_layout.height == height) {
        return true;
    }
    if (d->fallback_color_valid) {
        nvgl_buffer_free(&d->fallback_color_buf);
        d->fallback_color_valid = false;
    }

    NVMTLTextureDesc td = {};
    td.mtl_pixel_format = 80u; // BGRA8Unorm
    td.dim = NVMTL_TEX_DIM_2D;
    td.width = width;
    td.height = height;
    td.depth = 1;
    td.array_len = 1;
    td.mip_levels = 1;
    td.sample_count = 1;
    td.linear = true;

    if (!nvmtl_texture_layout_init(&ctx->dev->hw_info, &td, &d->fallback_color_layout)) {
        return false;
    }
    size_t sz = (size_t)d->fallback_color_layout.size_bytes;
    if (sz < 4096) sz = 4096;
    if (!nvgl_buffer_alloc(ctx->dev->ioaccel_dev, sz, false, false, &d->fallback_color_buf)) {
        return false;
    }
    memset(d->fallback_color_buf.cpu_ptr, 0, sz);
    d->fallback_color_valid = true;
    return true;
}

// ============================================================================
// gldAttachDrawable & gldPresentFramebufferData
// ============================================================================

extern "C" NVGL_EXPORT int gldAttachDrawable(void *ctx_raw,
                                             uint32_t type,
                                             void *drawable_rec,
                                             uint32_t options,
                                             GLTDimensionsRec *dimensions_out) {
    NVGLContextRec *ctx = (NVGLContextRec *)ctx_raw;
    if (!ctx) {
        return NVGL_CGL_BAD_CONTEXT_GLD;
    }

    NVGLAttachedDrawable *d = &ctx->drawable;

    // Detach / Clear drawable (type 0 or 0x35, or NULL drawable_rec)
    if (type == 0u || type == 0x35u || drawable_rec == nullptr) {
        NVGL_LOG("gldAttachDrawable: detach (type=0x%x rec=%p)", type, drawable_rec);
        nvgl_context_flush_batch(ctx);
        if (d->sid != 0) {
            unregister_device_drawable(ctx->dev, d->sid);
        }
        if (d->ioaccel_drawable) {
            nvgl_drawable_clear(d->ioaccel_drawable);
        }
        nvgl_drawable_release_resources(ctx);
        d->attached = false;
        d->cid = 0;
        d->wid = 0;
        d->sid = 0;
        d->width = 0;
        d->height = 0;
        if (dimensions_out) {
            dimensions_out->width = 0;
            dimensions_out->height = 0;
        }
        return (drawable_rec == nullptr) ? 1 : 0;
    }

    if (type == 0x36u) {
        // Verify pixel format supports window mode (bit 0x2)
        if ((ctx->pf.mode_flags & 0x2u) == 0) {
            return 0x271c;
        }
    }

    uint32_t cid = rd_u32(drawable_rec, 0x00);
    uint32_t wid = rd_u32(drawable_rec, 0x04);
    uint32_t sid = rd_u32(drawable_rec, 0x08);
    uint32_t prev_cid = d->cid;
    uint32_t prev_wid = d->wid;
    uint32_t prev_sid = d->sid;
    uint32_t prev_w = d->width;
    uint32_t prev_h = d->height;
    bool was_attached = d->attached;

    NVGL_LOG("gldAttachDrawable(type=0x%x cid=0x%x wid=0x%x sid=0x%x opts=0x%x)", type, cid, wid, sid, options);

    if (type == 0x36u || type == 0x50u) {
        // 1. Ensure IOAccelGLDrawable exists and configure swap rect/interval before set_surface_cb
        if (!d->ioaccel_drawable && ctx->dev) {
            d->ioaccel_drawable = nvgl_drawable_create(ctx->dev->ioaccel_dev);
        }
        if (d->ioaccel_drawable) {
            if (ctx->swap_rect_enabled) {
                nvgl_drawable_set_swap_rect(d->ioaccel_drawable,
                                            ctx->swap_rect[0], ctx->swap_rect[1],
                                            ctx->swap_rect[2], ctx->swap_rect[3]);
            } else {
                nvgl_drawable_set_swap_rect(d->ioaccel_drawable, 0, 0, 0, 0);
            }
            nvgl_drawable_set_swap_interval(d->ioaccel_drawable, ctx->swap_interval, ctx->swap_limit);
        }

        // 2. Compute exact Apple CGS/IOAccel surface mode bits (verified from GLRDrawable::initWithShareGroup)
        uint32_t cgs_color_depth = 0x4u; // 32-bit BGRA8 (pf.color_mode == 0x8000)
        if (ctx->pf.color_mode == 0x40000u) cgs_color_depth = 0xfu;
        else if (ctx->pf.color_mode == 0x2000000u) cgs_color_depth = 0xcu;
        else if (ctx->pf.color_mode == 0x800000u) cgs_color_depth = 0xbu;
        bool is_double = ((ctx->pf.aux_flags & 0x18u) != 0);
        uint32_t surf_mode = (is_double ? 0xc00u : 0x800u) | 0x20u | cgs_color_depth;

        if (cid != 0 && wid != 0 && sid != 0 && g_nvgl_lib.set_surface_cb) {
            uint32_t accel_service = ctx->dev ? (uint32_t)ctx->dev->accelerator_port : 0u;
            int cb_ret = g_nvgl_lib.set_surface_cb(cid, wid, &sid, (surf_mode & 0x8c3fu) | 0x4000u, accel_service);
            NVGL_LOG("  set_surface_cb(cid=0x%x wid=0x%x mode=0x%x accel=0x%x) -> ret=%d sid=0x%x",
                     cid, wid, (surf_mode & 0x8c3fu) | 0x4000u, accel_service, cb_ret, sid);
            wr_u32(drawable_rec, 0x08, sid);
        }

        uint32_t new_w = 0, new_h = 0, surf_w = 0, surf_h = 0;
        bool ioaccel_ok = false;

        if (d->ioaccel_drawable && sid != 0) {
            NVGLDrawableInfo info = {};
            uint32_t fixed_src = ctx->surface_backing_size_enabled ? 1u : 0u;
            uint32_t scaled_w = ctx->surface_backing_size_enabled ? (uint32_t)ctx->surface_backing_size[0] : 0u;
            uint32_t scaled_h = ctx->surface_backing_size_enabled ? (uint32_t)ctx->surface_backing_size[1] : 0u;

            int32_t kr = nvgl_drawable_set_surface(d->ioaccel_drawable,
                                                   sid,
                                                   (uint64_t)(surf_mode & 0x3ff807fc0ull),
                                                   cgs_color_depth,
                                                   0u,
                                                   0u,
                                                   0u,
                                                   fixed_src,
                                                   0u,
                                                   scaled_w,
                                                   scaled_h,
                                                   &info);
            NVGL_LOG("  IOAccelGLDrawableSetDrawable(sid=0x%x) -> kr=%d w=%u h=%u sw=%u sh=%u wmode=0x%x",
                     sid,
                     kr,
                     info.width,
                     info.height,
                     info.surface_width,
                     info.surface_height,
                     info.window_mode);
            if (kr == 0 && info.width > 0 && info.height > 0) {
                new_w = info.width;
                new_h = info.height;
                surf_w = info.surface_width ? info.surface_width : info.width;
                surf_h = info.surface_height ? info.surface_height : info.height;
                ioaccel_ok = true;
            }
        }

        if (!ioaccel_ok) {
            // Fallback dimensions if running headless / offscreen without WindowServer surface
            new_w = ctx->surface_backing_size_enabled && ctx->surface_backing_size[0] > 0
                        ? (uint32_t)ctx->surface_backing_size[0]
                        : (prev_w ? prev_w : 256u);
            new_h = ctx->surface_backing_size_enabled && ctx->surface_backing_size[1] > 0
                        ? (uint32_t)ctx->surface_backing_size[1]
                        : (prev_h ? prev_h : 256u);
            surf_w = new_w;
            surf_h = new_h;
        }

        bool same_surface = was_attached && prev_cid == cid && prev_wid == wid && prev_sid == sid;
        bool same_size = same_surface && prev_w == new_w && prev_h == new_h;

        d->type = type;
        d->cid = cid;
        d->wid = wid;
        d->sid = sid;
        d->options = options;
        d->width = new_w;
        d->height = new_h;
        d->surface_width = surf_w;
        d->surface_height = surf_h;
        d->double_buffered = is_double;
        d->attached = true;

        if (!same_size || (!d->color_valid[0] && !d->fallback_color_valid)) {
            nvgl_context_flush_batch(ctx);
            nvgl_drawable_release_resources(ctx);
            bool wrapped = ioaccel_ok && wrap_drawable_iosurfaces(ctx, surf_w, surf_h);
            if (!wrapped) {
                ensure_fallback_color_buffer(ctx, new_w, new_h);
            }
            if (ctx->pf.depth_mode > 1u || ctx->pf.stencil_mode > 1u) {
                nvgl_drawable_ensure_depth_stencil(ctx, surf_w, surf_h);
            }
        }

        if (dimensions_out) {
            dimensions_out->width = new_w;
            dimensions_out->height = new_h;
        }

        if (sid != 0 && ctx->dev) {
            uint32_t gl_fmt = 0x80E1u;  // GL_BGRA
            uint32_t gl_type = 0x8367u; // GL_UNSIGNED_INT_8_8_8_8_REV
            if (ctx->pf.color_mode == 0x2000000u) {
                gl_fmt = 0x1908u;  // GL_RGBA
                gl_type = 0x140Bu; // GL_HALF_FLOAT
            } else if (ctx->pf.color_mode == 0x800000u) {
                gl_fmt = 0x80E1u;  // GL_BGRA
                gl_type = 0x8368u; // GL_UNSIGNED_INT_2_10_10_10_REV
            }
            IOSurfaceRef init_front = d->color_iosurf[d->front_idx] ? d->color_iosurf[d->front_idx] : d->color_iosurf[0];
            register_device_drawable(ctx->dev, sid, gl_fmt, gl_type, surf_w, surf_h, init_front);
        }

        if (ctx->gl_plugin_state) {
            if (rd_ptr(ctx->gl_plugin_state, 0x4a0) == nullptr) {
                gldUpdateDrawFramebuffer(ctx, 0x44200000u);
            }
            if (rd_ptr(ctx->gl_plugin_state, 0x4a8) == nullptr) {
                gldUpdateReadFramebuffer(ctx, 0x80000000u);
            }
        }

        if (!was_attached || !same_surface) {
            return 2; // newly attached / changed
        }
        if (!same_size) {
            return 3; // resized
        }
        return 0; // unchanged
    }

    // Texture drawable (type == 0x5a)
    if (type == 0x5au) {
        uint32_t w = rd_u32(drawable_rec, 0x18);
        uint32_t h = rd_u32(drawable_rec, 0x1c);
        if (w == 0 || w > 16384 || h == 0 || h > 16384) {
            return NVGL_CGL_BAD_DRAWABLE;
        }
        d->type = type;
        d->width = w;
        d->height = h;
        d->surface_width = w;
        d->surface_height = h;
        d->attached = true;
        ensure_fallback_color_buffer(ctx, w, h);
        if (dimensions_out) {
            dimensions_out->width = w;
            dimensions_out->height = h;
        }
        return 2;
    }

    return NVGL_CGL_BAD_DRAWABLE;
}

extern "C" NVGL_EXPORT int gldPresentFramebufferData(void *ctx_raw, uint32_t swap_flag) {
    NVGLContextRec *ctx = (NVGLContextRec *)ctx_raw;
    if (!ctx || !ctx->drawable.attached) {
        return NVGL_CGL_NO_ERROR;
    }

    NVGLAttachedDrawable *d = &ctx->drawable;
    // Note: GLEngine calls gldPresentFramebufferData(ctx, swap_flag) on both glFinish (swap_flag==0 or flush)
    // and CGLFlushDrawable (swap_flag != 0).
    uint32_t presented_idx = d->back_idx;

    // Single-submit frame pipeline: append Copy Engine blit (VRAM render_color_buf -> linear WindowServer IOSurface)
    // directly at the end of ctx->batch_pb and flush the ENTIRE frame in ONE GPU submission!
    if (d->render_color_valid && d->color_valid[presented_idx] && ctx->gpu_ready) {
        uint32_t cw = d->render_color_layout.width;
        uint32_t ch = d->render_color_layout.height;
        bool copy_sub = nvgl_batch_append_present_copy(ctx,
                                                       &d->render_color_buf,
                                                       &d->render_color_layout,
                                                       &d->color_buf[presented_idx],
                                                       &d->color_layout[presented_idx],
                                                       cw,
                                                       ch);
        if (__builtin_expect(g_nvgl_debug_cached > 0 && nvgl_debug_enabled() && d->color_iosurf[presented_idx], 0)) {
            nvgl_context_wait_all_inflight(ctx);
            IOSurfaceLock(d->color_iosurf[presented_idx], kIOSurfaceLockReadOnly, nullptr);
            const uint8_t *p = (const uint8_t *)IOSurfaceGetBaseAddress(d->color_iosurf[presented_idx]);
            uint32_t bpr = (uint32_t)IOSurfaceGetBytesPerRow(d->color_iosurf[presented_idx]);
            uint8_t px[4] = {0, 0, 0, 0};
            if (p && ch > 0 && cw > 0) {
                memcpy(px, p + (size_t)(ch / 2) * bpr + (size_t)(cw / 2) * 4u, 4);
            }
            IOSurfaceUnlock(d->color_iosurf[presented_idx], kIOSurfaceLockReadOnly, nullptr);
            NVGL_LOG("  Present single-submit copy_sub=%d IOSurf[%u] mid_bgra=(%u,%u,%u,%u)",
                     copy_sub ? 1 : 0, presented_idx, px[0], px[1], px[2], px[3]);
        }
    } else {
        nvgl_context_flush_batch_async(ctx);
    }

    if (d->double_buffered && d->color_valid[0] && d->color_valid[1]) {
        uint32_t tmp = d->front_idx;
        d->front_idx = d->back_idx;
        d->back_idx = tmp;
    }
    if (d->sid != 0 && d->color_iosurf[presented_idx]) {
        update_device_drawable_front(ctx->dev, d->sid, d->color_iosurf[presented_idx]);
    }

    // Notify WindowServer via flush_surface_cb to composite the IOSurface directly to the screen!
    if (d->cid != 0 && d->wid != 0 && d->sid != 0 && g_nvgl_lib.flush_surface_cb) {
        const int32_t *rect = ctx->swap_rect_enabled ? ctx->swap_rect : nullptr;
        int rect_h = ctx->swap_rect_enabled ? (int)d->height : 0;
        int cb_ret = g_nvgl_lib.flush_surface_cb(d->cid,
                                                 d->wid,
                                                 d->sid,
                                                 rect,
                                                 rect_h,
                                                 ctx->swap_interval,
                                                 presented_idx);
        NVGL_LOG("gldPresentFramebufferData(swap_flag=0x%x cid=0x%x wid=0x%x sid=0x%x buf=%u iv=%d) -> %d",
                 swap_flag,
                 d->cid,
                 d->wid,
                 d->sid,
                 presented_idx,
                 ctx->swap_interval,
                 cb_ret);
    }

    return NVGL_CGL_NO_ERROR;
}

// ============================================================================
// Active Draw / Read Target Resolution (Default Window Drawable vs User FBO)
// ============================================================================

static inline bool is_depth_stencil_mtl_format(uint64_t fmt) {
    return fmt == 250u || fmt == 252u || fmt == 253u || fmt == 255u || fmt == 260u;
}

static inline void read_fbo_att_level_slice(const NVGLFramebufferRec *fbo,
                                            uint32_t att_idx,
                                            const NVGLTextureRec *tex,
                                            uint32_t *out_level,
                                            uint32_t *out_slice) {
    uint32_t level = 0u;
    uint32_t slice = 0u;
    if (fbo && fbo->gl_state && att_idx < 10u) {
        size_t off = (size_t)att_idx * 0x10u;
        uint32_t face = rd_u32(fbo->gl_state, off + 0x04u);
        uint32_t lvl = rd_u32(fbo->gl_state, off + 0x08u);
        uint32_t layer = rd_u32(fbo->gl_state, off + 0x0cu);
        level = lvl;
        if (tex) {
            if (tex->target_kind == 0u) {
                slice = face; // Cubemap face 0..5
            } else if (tex->target_kind == 1u || tex->target_kind == 5u ||
                       tex->target_kind == 6u || tex->target_kind == 9u || tex->target_kind == 10u) {
                slice = layer; // 2D_ARRAY / 1D_ARRAY / CUBE_ARRAY / 3D layer
            }
        }
    }
    if (tex) {
        uint32_t max_mips = tex->mip_levels ? tex->mip_levels : 1u;
        if (level >= max_mips) level = 0u;
        uint32_t max_slices = tex->layout.array_len ? tex->layout.array_len : 1u;
        if (tex->target_kind == 1u && tex->depth > max_slices) max_slices = tex->depth;
        if (slice >= max_slices) slice = 0u;
    }
    if (out_level) *out_level = level;
    if (out_slice) *out_slice = slice;
}

static bool resolve_fbo_target(NVGLFramebufferRec *fbo, bool for_read, NVGLResolvedTarget *out) {
    memset(out, 0, sizeof(*out));
    if (!fbo || !fbo->gl_state || !fbo->gl_attachments) {
        return false;
    }
    uint32_t att_mask = rd_u32(fbo->gl_state, 0xc0);
    bool has_dim = false;

    auto bind_color_slot = [&](uint32_t out_slot, uint32_t att_idx) {
        if (att_idx >= NVMTL_MAX_COLOR_TARGETS || !(att_mask & (1u << att_idx))) return;
        NVGLTextureRec *tex = (NVGLTextureRec *)rd_ptr(fbo->gl_attachments, att_idx * 8u);
        if (!tex) return;
        nvgl_texture_ensure_loaded(tex);
        if (!tex->gpu_valid) return;
        // Promote pure FBO color render targets (no CPU texSubImage uploads) to GDDR6 VRAM for full GPU bandwidth!
        if (!tex->gpu_buf.is_vram && !tex->is_iosurface && !tex->has_cpu_upload && !tex->layout.is_linear &&
            tex->sg && tex->sg->dev && tex->sg->dev->ioaccel_dev && tex->layout.size_bytes >= 4096) {
            NVGLBuffer vram_buf = {};
            if (nvgl_buffer_alloc(tex->sg->dev->ioaccel_dev, (size_t)tex->layout.size_bytes, true, false, &vram_buf)) {
                nvgl_device_flush_resource(tex->sg->dev, tex->gpu_buf.resource_id);
                nvgl_buffer_free(&tex->gpu_buf);
                tex->gpu_buf = vram_buf;
            }
        }
        uint32_t level = 0u, slice = 0u;
        read_fbo_att_level_slice(fbo, att_idx, tex, &level, &slice);
        out->color_layout[out_slot] = &tex->layout;
        out->color_buf[out_slot] = &tex->gpu_buf;
        out->color_mip[out_slot] = level;
        out->color_slice[out_slot] = slice;
        if (out_slot + 1u > out->color_count) {
            out->color_count = out_slot + 1u;
        }
        if (!has_dim) {
            out->width = (tex->width >> level) ? (tex->width >> level) : 1u;
            out->height = (tex->height >> level) ? (tex->height >> level) : 1u;
            has_dim = true;
        }
    };

    if (for_read) {
        uint16_t rbuf = 0u;
        memcpy(&rbuf, (const uint8_t *)fbo->gl_state + 0xb0u, sizeof(rbuf));
        if (rbuf >= 0x8CE0u && rbuf <= 0x8CE7u) {
            bind_color_slot(0u, (uint32_t)(rbuf - 0x8CE0u));
        }
        if (out->color_count == 0u) {
            for (uint32_t i = 0; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
                bind_color_slot(0u, i);
                if (out->color_count > 0u) break;
            }
        }
    } else {
        bool any_db = false;
        for (uint32_t i = 0; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
            uint16_t db = 0u;
            memcpy(&db, (const uint8_t *)fbo->gl_state + 0xa0u + i * 2u, sizeof(db));
            if (db >= 0x8CE0u && db <= 0x8CE7u) {
                any_db = true;
                bind_color_slot(i, (uint32_t)(db - 0x8CE0u));
            }
        }
        if (!any_db) {
            for (uint32_t i = 0; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
                bind_color_slot(i, i);
            }
        }
    }

    NVGLTextureRec *dtex = (NVGLTextureRec *)rd_ptr(fbo->gl_attachments, 0x40);
    if (dtex && (att_mask & (1u << 8))) {
        nvgl_texture_ensure_loaded(dtex);
        if (dtex->gpu_valid && is_depth_stencil_mtl_format(dtex->mtl_pixel_format)) {
            uint32_t dlvl = 0u, dslice = 0u;
            read_fbo_att_level_slice(fbo, 8u, dtex, &dlvl, &dslice);
            out->has_depth = true;
            out->ds_layout = &dtex->layout;
            out->ds_buf = &dtex->gpu_buf;
            out->ds_mip = dlvl;
            out->ds_slice = dslice;
            if (!has_dim) {
                out->width = (dtex->width >> dlvl) ? (dtex->width >> dlvl) : 1u;
                out->height = (dtex->height >> dlvl) ? (dtex->height >> dlvl) : 1u;
                has_dim = true;
            }
        }
    }
    NVGLTextureRec *stex = (NVGLTextureRec *)rd_ptr(fbo->gl_attachments, 0x48);
    if (stex && (att_mask & (1u << 9))) {
        nvgl_texture_ensure_loaded(stex);
        if (stex->gpu_valid && is_depth_stencil_mtl_format(stex->mtl_pixel_format)) {
            uint32_t slvl = 0u, sslice = 0u;
            read_fbo_att_level_slice(fbo, 9u, stex, &slvl, &sslice);
            out->has_stencil = true;
            if (!out->ds_buf) {
                out->ds_layout = &stex->layout;
                out->ds_buf = &stex->gpu_buf;
                out->ds_mip = slvl;
                out->ds_slice = sslice;
            }
            if (!has_dim) {
                out->width = (stex->width >> slvl) ? (stex->width >> slvl) : 1u;
                out->height = (stex->height >> slvl) ? (stex->height >> slvl) : 1u;
                has_dim = true;
            }
        }
    }

    out->is_default_window = false;
    out->valid = has_dim && out->width > 0 && out->height > 0;
    return out->valid;
}

static bool resolve_default_drawable(NVGLContextRec *ctx, bool for_read, NVGLResolvedTarget *out) {
    memset(out, 0, sizeof(*out));
    NVGLAttachedDrawable *d = &ctx->drawable;
    if (!d->attached) {
        return false;
    }

    uint32_t buf_idx = d->back_idx;
    if (for_read && ctx->gl_state) {
        uint16_t read_buf = 0;
        memcpy(&read_buf, (const uint8_t *)ctx->gl_state + 0x3c08, sizeof(read_buf));
        if (read_buf == GL_FRONT || read_buf == GL_FRONT_LEFT) {
            buf_idx = d->front_idx;
        }
    } else if (!for_read && ctx->gl_state) {
        uint16_t draw_buf0 = 0;
        memcpy(&draw_buf0, (const uint8_t *)ctx->gl_state + 0x3c0c, sizeof(draw_buf0));
        if (draw_buf0 == GL_FRONT || draw_buf0 == GL_FRONT_LEFT) {
            buf_idx = d->front_idx;
        }
    }

    if (d->render_color_valid) {
        out->color_count = 1;
        out->color_layout[0] = &d->render_color_layout;
        out->color_buf[0] = &d->render_color_buf;
        out->width = d->render_color_layout.width;
        out->height = d->render_color_layout.height;
    } else if (d->color_valid[buf_idx]) {
        out->color_count = 1;
        out->color_layout[0] = &d->color_layout[buf_idx];
        out->color_buf[0] = &d->color_buf[buf_idx];
        out->width = d->color_layout[buf_idx].width;
        out->height = d->color_layout[buf_idx].height;
    } else if (d->fallback_color_valid) {
        out->color_count = 1;
        out->color_layout[0] = &d->fallback_color_layout;
        out->color_buf[0] = &d->fallback_color_buf;
        out->width = d->fallback_color_layout.width;
        out->height = d->fallback_color_layout.height;
    } else {
        return false;
    }

    if (d->ds_valid) {
        out->has_depth = true;
        out->has_stencil = true;
        out->ds_layout = &d->ds_layout;
        out->ds_buf = &d->ds_buf;
    }

    out->is_default_window = true;
    out->valid = (out->width > 0 && out->height > 0);
    return out->valid;
}

extern "C" bool nvgl_resolve_draw_target(NVGLContextRec *ctx, NVGLResolvedTarget *out) {
    if (!ctx || !out) return false;
    NVGLFramebufferRec *fbo = nullptr;
    if (ctx->gl_plugin_state) {
        fbo = (NVGLFramebufferRec *)rd_ptr(ctx->gl_plugin_state, 0x4a0);
    }
    if (fbo) {
        return resolve_fbo_target(fbo, false, out);
    }
    return resolve_default_drawable(ctx, false, out);
}

extern "C" bool nvgl_resolve_read_target(NVGLContextRec *ctx, NVGLResolvedTarget *out) {
    if (!ctx || !out) return false;
    NVGLFramebufferRec *fbo = nullptr;
    if (ctx->gl_plugin_state) {
        fbo = (NVGLFramebufferRec *)rd_ptr(ctx->gl_plugin_state, 0x4a8);
    }
    if (fbo) {
        return resolve_fbo_target(fbo, true, out);
    }
    return resolve_default_drawable(ctx, true, out);
}
