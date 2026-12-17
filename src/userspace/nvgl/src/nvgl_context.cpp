//
// nvgl_context.cpp
// NVGLDriver - Context lifecycle, GLDContextConfigRec (OpenGL 4.1 Core + 2.1 Legacy),
// GPU channel & descriptor pools init, parameters, dispatch table wiring.
//

#include "nvgl/nvgl_internal.h"

#include <cstring>

static inline void wr_u8(uint8_t *p, size_t off, uint8_t v) {
    p[off] = v;
}
static inline void wr_u16(uint8_t *p, size_t off, uint16_t v) {
    memcpy(p + off, &v, sizeof(v));
}
static inline void wr_u32(uint8_t *p, size_t off, uint32_t v) {
    memcpy(p + off, &v, sizeof(v));
}
static inline void wr_u64(uint8_t *p, size_t off, uint64_t v) {
    memcpy(p + off, &v, sizeof(v));
}

// ============================================================================
// GPU Channel & Permanent Pool Initialization (Direct NVGeForce.kext)
// ============================================================================

extern "C" bool nvgl_context_ensure_channel_init(NVGLContextRec *ctx) {
    if (!ctx || !ctx->gpu_ready) {
        return false;
    }
    uint32_t cur_gen = nvgl_device_get_channel_reset_gen(ctx->dev->ioaccel_dev);
    if (ctx->channel_initialized && ctx->channel_reset_gen == cur_gen) {
        return true;
    }
    if (ctx->channel_initialized && ctx->channel_reset_gen != cur_gen) {
        nvgl_context_wait_all_inflight(ctx);
        for (uint32_t i = 0; i < ctx->batch_retired_count; ++i) {
            nvgl_device_pool_recycle(ctx->dev, ctx->batch_retired_bufs[i]);
        }
        ctx->batch_retired_count = 0;
        ctx->batch_active = false;
        ctx->batch_has_target = false;
        ctx->batch_state_valid = false;
        ctx->batch_draw_count = 0;
        ctx->batch_read_count = 0;
        ctx->batch_write_count = 0;
        ctx->batch_dirty_write_count = 0;
        NVGLCommandQueue *fresh_q = nvgl_queue_create(ctx->dev->ioaccel_dev);
        if (fresh_q) {
            nvgl_queue_destroy(ctx->queue);
            ctx->queue = fresh_q;
        }
    }

    NVMTLPushBuf pb = {};
    nvmtl_push_init(&pb,
                    (uint32_t *)ctx->push_buf.cpu_ptr,
                    ctx->push_buf.size / sizeof(uint32_t),
                    ctx->push_buf.gpu_va);

    if (!nvmtl_emit_channel_init(&ctx->dev->hw_info,
                                 &pb,
                                 ctx->tic_pool.gpu_va,
                                 4096u,
                                 ctx->tsc_pool.gpu_va,
                                 2048u,
                                 ctx->zero_page.gpu_va,
                                 ctx->draw_cb0.gpu_va,
                                 ctx->slm_buf.gpu_va,
                                 ctx->slm_buf.size)) {
        NVGL_LOG("nvmtl_emit_channel_init FAILED");
        return false;
    }

    NVMTLGpfifoWireEntry entry = {};
    entry.gpu_va = ctx->push_buf.gpu_va;
    entry.dword_count = (uint32_t)nvmtl_push_dwords(&pb);
    entry.flags = NVMTL_GPFIFO_FLAG_SYNC;

    const NVGLBuffer *reads[] = {
        &ctx->push_buf,
        &ctx->tic_pool,
        &ctx->tsc_pool,
        &ctx->zero_page,
        &ctx->draw_cb0,
    };
    const NVGLBuffer *writes[] = {
        &ctx->slm_buf,
    };

    if (!nvgl_queue_submit_and_wait(ctx->queue,
                                    &entry,
                                    1u,
                                    reads,
                                    5u,
                                    writes,
                                    1u,
                                    NVMTL_SUBMIT_FLAG_SYSMEM_READ | NVMTL_SUBMIT_FLAG_SYSMEM_WRITE)) {
        NVGL_LOG("channel_init GPU submit FAILED");
        return false;
    }

    ctx->channel_initialized = true;
    ctx->channel_reset_gen = cur_gen;
    ctx->slm_bound = false;
    ctx->last_shader_gen = 0u;
    ctx->batch_need_tic_inval = true;
    ctx->batch_need_tsc_inval = true;
    NVGL_LOG("NVIDIA 3D hardware channel initialized (3D class 0x%04x, sm_%u, reset_gen=%u)",
             ctx->dev->hw_info.cls_eng3d,
             ctx->dev->hw_info.sm,
             cur_gen);
    return true;
}

extern "C" bool nvgl_context_ensure_slm(NVGLContextRec *ctx, uint32_t slm_bytes_per_lane, bool *out_need_emit) {
    if (out_need_emit) *out_need_emit = false;
    if (!ctx || !ctx->gpu_ready || !ctx->dev) {
        return false;
    }
    uint64_t per_warp = 0u, per_tpc = 0u, total = 0u;
    if (!nvmtl_compute_slm_layout(&ctx->dev->hw_info, slm_bytes_per_lane, 0u, &per_warp, &per_tpc, &total)) {
        return false;
    }
    bool grew = false;
    if (total > ctx->slm_buf.size) {
        nvgl_context_flush_batch(ctx);
        size_t alloc_bytes = (size_t)((total + (2u * 1024u * 1024u - 1u)) & ~((uint64_t)(2u * 1024u * 1024u - 1u)));
        NVGLBuffer next_slm = {};
        if (!nvgl_buffer_alloc(ctx->dev->ioaccel_dev, alloc_bytes, true, false, &next_slm)) {
            return false;
        }
        nvgl_buffer_free(&ctx->slm_buf);
        ctx->slm_buf = next_slm;
        grew = true;
    }
    bool need_emit = grew || !ctx->slm_bound || per_warp > ctx->slm_per_warp || per_tpc > ctx->slm_per_tpc;
    if (per_warp > ctx->slm_per_warp) ctx->slm_per_warp = per_warp;
    if (per_tpc > ctx->slm_per_tpc) ctx->slm_per_tpc = per_tpc;
    if (out_need_emit) *out_need_emit = need_emit;
    return true;
}

// ============================================================================
// Populate GLDContextConfigRec (0x260 bytes, exact verified macOS OpenGL 4.1 ABI)
// ============================================================================

static void populate_context_config(NVGLContextRec *ctx, void *config_raw) {
    if (!config_raw) {
        return;
    }
    uint8_t *c = (uint8_t *)config_raw;
    memset(c, 0, 0x260);

    // Core OpenGL 4.1 limits matching AppleMetalOpenGLRenderer GLDContextRec::populateConfigData
    wr_u32(c, 0x00, 8u);                     // max draw buffers
    wr_u64(c, 0x04, 0x0000400000004000ull);  // max viewport dims (16384 x 16384)
    wr_u64(c, 0x0c, 0x0000000100000001ull);
    wr_u8(c, 0x14, 4u);
    wr_u16(c, 0x15, 0x0808u);
    wr_u16(c, 0x18, 0x40u);
    wr_u16(c, 0x1a, 0x18c7u);

    // Color/Depth/Stencil channel bits
    wr_u8(c, 0x30, 8u);
    wr_u8(c, 0x31, 8u);
    wr_u8(c, 0x32, 8u);
    wr_u8(c, 0x33, 8u);
    wr_u8(c, 0x38, 24u);
    wr_u8(c, 0x39, 8u);

    // Line / Point size granularity & range
    wr_u32(c, 0x4c, 0x38d1b717u); // 0.0001f
    wr_u32(c, 0x50, 0x3f800000u); // 1.0f

    wr_u64(c, 0x64, 0x0100000000010101ull);
    wr_u16(c, 0x6e, 0x0101u);
    wr_u64(c, 0x70, 0x0000000400000000ull);
    wr_u64(c, 0x7c, 0x0000008000000080ull);
    wr_u32(c, 0x84, 0x20u); // max vertex attribs = 16/32
    wr_u32(c, 0x88, 0x3f800000u); // 1.0f
    wr_u32(c, 0x8c, 0x33800008u);
    wr_u32(c, 0x90, 0x41800000u); // 16.0f (max aniso)
    wr_u32(c, 0x94, 0x41800000u); // 16.0f
    wr_u32(c, 0x98, 0x00800008u);
    wr_u16(c, 0x9c, 0x10u);
    wr_u64(c, 0x9e, 0x0800080040000008ull);
    wr_u32(c, 0xa6, 0x40004000u);
    wr_u8(c, 0xaa, 8u);            // max color/depth/int samples
    wr_u8(c, 0xab, 8u);
    wr_u8(c, 0xac, 8u);
    wr_u8(c, 0xad, 1u);
    wr_u8(c, 0xae, 1u);
    wr_u8(c, 0xaf, 0x10u);
    wr_u32(c, 0xb0, 0x4000u);      // max texture size = 16384
    wr_u32(c, 0xb4, 0x10000000u);  // max texture buffer size = 256MB

    // Per-stage shader capability blocks (VS @ 0xb8, GS @ 0xd0, TCS @ 0xe8, TES @ 0x100, FS @ 0x118)
    wr_u64(c, 0xb8, 0x0400001000040000ull);
    wr_u32(c, 0xc0, 0xffffu);
    wr_u16(c, 0xc4, 4u);
    wr_u64(c, 0xc8, 0x0000001000010000ull);

    wr_u64(c, 0xd0, 0x0400002000040000ull);
    wr_u32(c, 0xd8, 0xffffu);
    wr_u16(c, 0xdc, 0u);
    wr_u64(c, 0xe0, 0x0000001000000000ull);

    wr_u64(c, 0xe8, 0x0400002000040000ull);
    wr_u32(c, 0xf0, 0xffffu);
    wr_u16(c, 0xf4, 0u);
    wr_u64(c, 0xf8, 0x0000001000000000ull);

    wr_u64(c, 0x100, 0x0400002000040000ull);
    wr_u32(c, 0x108, 0xffffu);
    wr_u16(c, 0x10c, 0u);
    wr_u64(c, 0x110, 0x0000001000000000ull);

    wr_u64(c, 0x118, 0x0400002000040000ull);
    wr_u32(c, 0x120, 0xffffu);
    wr_u16(c, 0x124, 4u);
    wr_u64(c, 0x128, 0x0000001000010000ull);

    // Subpixel / texel offset bounds & general limits
    wr_u32(c, 0x130, 0xbf000000u); // -0.5f
    wr_u32(c, 0x134, 0x3f000000u); // +0.5f
    wr_u64(c, 0x138, 0x0004000000040000ull);
    wr_u64(c, 0x140, 0x0004003000040000ull);
    wr_u32(c, 0x148, 0xffu);
    wr_u32(c, 0x14c, 0x00101000u);
    wr_u8(c, 0x150, 4u);
    wr_u16(c, 0x154, 1u);
    wr_u64(c, 0x158, 0x0000004000001000ull);
    wr_u16(c, 0x160, 0x10u);

    // Exact macOS OpenGL 4.1 Core limits (uniforms, UBOs, varyings, textures, tess/geom/TF)
    wr_u32(c, 0x164, 0x80u);
    wr_u32(c, 0x168, 0x80u);
    wr_u32(c, 0x16c, 0x1000u);
    wr_u32(c, 0x170, 0x400u);
    wr_u64(c, 0x174, 0x0020001000000400ull);
    wr_u32(c, 0x17c, 0x80u);
    wr_u32(c, 0x180, 0x80u);
    wr_u32(c, 0x184, 0x80u);
    wr_u32(c, 0x188, 0x1078u);
    wr_u32(c, 0x18c, 0x1000u);
    wr_u32(c, 0x190, 0x10u);
    wr_u32(c, 0x194, 0x80u);
    wr_u32(c, 0x198, 0x80u);
    wr_u32(c, 0x19c, 0x80u);
    wr_u32(c, 0x1a0, 0x1000u);
    wr_u32(c, 0x1a4, 0x10u);
    wr_u32(c, 0x1a8, 0x10000u);    // max uniform block size = 65536
    wr_u32(c, 0x1ac, 0xfffffff8u); // min program texel offset = -8
    wr_u32(c, 0x1b0, 7u);          // max program texel offset = +7
    wr_u32(c, 0x1b4, 0xfffffff8u);
    wr_u32(c, 0x1b8, 7u);
    wr_u32(c, 0x1bc, 0x00500004u);
    wr_u32(c, 0x1c0, 0x7cu);
    wr_u32(c, 0x1c4, 0x10000u);
    wr_u32(c, 0x1c8, 0x1000u);
    wr_u32(c, 0x1cc, 0x1000u);
    wr_u32(c, 0x1d0, 4u);
    wr_u32(c, 0x1d4, 4u);
    wr_u32(c, 0x1d8, 64u);
    wr_u32(c, 0x1dc, 32u);
    wr_u64(c, 0x1e0, 0x0000000400000020ull);
    wr_u16(c, 0x1e8, 256u);        // GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT = 256
    wr_u8(c, 0x1ea, 80u);          // GL_MAX_UNIFORM_BUFFER_BINDINGS = 80
    wr_u8(c, 0x1eb, 1u);
    wr_u32(c, 0x1ec, 0x7fffu);
    wr_u64(c, 0x1f0, 0x82608260ffff8000ull);
    wr_u8(c, 0x1f8, 0x10u);
    wr_u64(c, 0x1fc, 0x0000002000000040ull);
    wr_u32(c, 0x204, 0x78u);

    // Two 0x80-byte primitive-buffer vertex submit descriptors required by GLEngine (+0x208, +0x210)
    memset(&ctx->prim_desc0, 0, sizeof(ctx->prim_desc0));
    memset(&ctx->prim_desc1, 0, sizeof(ctx->prim_desc1));
    ctx->prim_desc0.num_attribs = 1u;
    ctx->prim_desc0.stride_dwords = 3u;
    ctx->prim_desc1.num_attribs = 1u;
    ctx->prim_desc1.stride_dwords = 3u;
    ctx->prim_stride_bytes = 12u;
    ctx->prim_attrib_count = 1u;
    ctx->prim_hw_loc[0] = 0u;
    ctx->prim_comps[0] = 3u;
    ctx->prim_byte_off[0] = 0u;
    wr_u64(c, 0x208, (uint64_t)(uintptr_t)&ctx->prim_desc0);
    wr_u64(c, 0x210, (uint64_t)(uintptr_t)&ctx->prim_desc1);

    // Extension enable bitmasks (full OpenGL 4.1 Core + Legacy extensions)
    wr_u32(c, 0x220, 0xffffffffu);
    wr_u32(c, 0x224, 0xffffffffu);
    wr_u32(c, 0x228, 0xffffffffu);
    wr_u32(c, 0x22c, 0x0fffffffu);

    wr_u32(c, 0x258, 0x4000u);
}

// ============================================================================
// Context Lifecycle
// ============================================================================

extern "C" NVGL_EXPORT int gldCreateContext(void *sg_raw,
                                            void **out_ctx,
                                            const void *pf_raw,
                                            void *config_raw,
                                            void *gl_state,
                                            void *plugin_state) {
    if (!sg_raw || !out_ctx) {
        return NVGL_CGL_BAD_VALUE;
    }
    *out_ctx = nullptr;

    NVGLShareGroupRec *sg = (NVGLShareGroupRec *)sg_raw;
    NVGLDeviceRec *dev = sg->dev;
    if (!dev || !dev->ioaccel_dev) {
        return NVGL_CGL_BAD_CONTEXT;
    }

    // Validate pixel format constraints matching AppleMetalOpenGLRenderer
    NVGLPixelFormatNode pf = {};
    if (pf_raw) {
        memcpy(&pf, pf_raw, sizeof(pf));
        if ((pf.aux_flags & 0xfffffff2u) != 0 || (pf.stencil_mode & 0xffffff7eu) != 0 || pf.sample_buffers > 2) {
            NVGL_LOG("gldCreateContext: invalid pixel format aux=0x%x stencil=0x%x sb=%u",
                     pf.aux_flags,
                     pf.stencil_mode,
                     pf.sample_buffers);
            return NVGL_CGL_BAD_PIXELFMT;
        }
    } else {
        pf.mode_flags = 0x0017c515u;
        pf.color_mode = 0x00008000u;
        pf.depth_mode = 0x00001000u;
        pf.stencil_mode = 0x00000080u;
    }

    NVGLContextRec *ctx = (NVGLContextRec *)calloc(1, sizeof(NVGLContextRec));
    if (!ctx) {
        return NVGL_CGL_BAD_ALLOC;
    }

    ctx->sg = sg;
    ctx->dev = dev;
    ctx->pf = pf;
    ctx->gl_state = gl_state;
    ctx->gl_plugin_state = plugin_state;
    ctx->swap_interval = 1;
    ctx->surface_opacity = 1;

    // Allocate hardware command queue + permanent descriptor/pushbuffer pools directly on NVGeForce.kext
    uint64_t init_slm_warp = 0u, init_slm_tpc = 0u, init_slm_total = 0u;
    size_t slm_alloc_bytes = 2u * 1024u * 1024u;
    if (nvmtl_compute_slm_layout(&dev->hw_info, 0u, 0u, &init_slm_warp, &init_slm_tpc, &init_slm_total) &&
        init_slm_total > slm_alloc_bytes) {
        slm_alloc_bytes = (size_t)((init_slm_total + (2u * 1024u * 1024u - 1u)) & ~((uint64_t)(2u * 1024u * 1024u - 1u)));
    }
    ctx->slm_per_warp = init_slm_warp;
    ctx->slm_per_tpc = init_slm_tpc;

    ctx->queue = nvgl_queue_create(dev->ioaccel_dev);
    bool pools_ok = (ctx->queue != nullptr) &&
                    nvgl_buffer_alloc(dev->ioaccel_dev, 4096u * NVMTL_TIC_SIZE, false, false, &ctx->tic_pool) &&
                    nvgl_buffer_alloc(dev->ioaccel_dev, 2048u * NVMTL_TSC_SIZE, false, false, &ctx->tsc_pool) &&
                    nvgl_buffer_alloc(dev->ioaccel_dev, 4096u, false, false, &ctx->zero_page) &&
                    nvgl_buffer_alloc(dev->ioaccel_dev, NVGL_FRAME_SLOTS * NVGL_CB0_SLOT_SIZE, false, false, &ctx->draw_cb0) &&
                    nvgl_buffer_alloc(dev->ioaccel_dev, slm_alloc_bytes, true, false, &ctx->slm_buf) &&
                    nvgl_buffer_alloc(dev->ioaccel_dev, NVGL_FRAME_SLOTS * NVGL_PUSH_SLOT_SIZE, false, false, &ctx->push_buf) &&
                    nvgl_buffer_alloc(dev->ioaccel_dev, NVGL_FRAME_SLOTS * NVGL_UNIFORM_SLOT_SIZE, false, false, &ctx->uniform_buf) &&
                    nvgl_buffer_alloc(dev->ioaccel_dev, NVGL_FRAME_SLOTS * NVGL_SCRATCH_SLOT_SIZE, false, false, &ctx->scratch_vbo);

    if (!pools_ok) {
        NVGL_LOG("gldCreateContext FAILED: GPU pool/queue allocation failed");
        nvgl_buffer_free(&ctx->scratch_vbo);
        nvgl_buffer_free(&ctx->uniform_buf);
        nvgl_buffer_free(&ctx->push_buf);
        nvgl_buffer_free(&ctx->slm_buf);
        nvgl_buffer_free(&ctx->draw_cb0);
        nvgl_buffer_free(&ctx->zero_page);
        nvgl_buffer_free(&ctx->tsc_pool);
        nvgl_buffer_free(&ctx->tic_pool);
        if (ctx->queue) nvgl_queue_destroy(ctx->queue);
        free(ctx);
        return NVGL_CGL_BAD_ALLOC;
    }

    memset(ctx->tic_pool.cpu_ptr, 0, ctx->tic_pool.size);
    memset(ctx->tsc_pool.cpu_ptr, 0, ctx->tsc_pool.size);
    memset(ctx->zero_page.cpu_ptr, 0, ctx->zero_page.size);
    memset(ctx->draw_cb0.cpu_ptr, 0, ctx->draw_cb0.size);
    memset(ctx->uniform_buf.cpu_ptr, 0, ctx->uniform_buf.size);

    // Populate null TIC at slot 0
    NVMTLTicDesc null_tic = {};
    nvmtl_null_pack_tic(&dev->hw_info, ctx->zero_page.gpu_va, &null_tic);
    memcpy(ctx->tic_pool.cpu_ptr, &null_tic, sizeof(null_tic));

    // Populate default linear/nearest TSC at slots 0..1
    NVMTLSamplerDesc def_samp = {};
    def_samp.addr_u = NVMTL_ADDR_CLAMP_TO_EDGE;
    def_samp.addr_v = NVMTL_ADDR_CLAMP_TO_EDGE;
    def_samp.addr_w = NVMTL_ADDR_CLAMP_TO_EDGE;
    def_samp.mag_filter = NVMTL_FILTER_LINEAR;
    def_samp.min_filter = NVMTL_FILTER_LINEAR;
    def_samp.mip_filter = NVMTL_MIP_FILTER_NONE;
    def_samp.max_anisotropy = 1;
    def_samp.lod_min_clamp = 0.0f;
    def_samp.lod_max_clamp = 1000.0f;
    def_samp.normalized_coords = true;
    NVMTLTscDesc def_tsc = {};
    nvmtl_sampler_pack_tsc(&dev->hw_info, &def_samp, &def_tsc);
    memcpy(ctx->tsc_pool.cpu_ptr, &def_tsc, sizeof(def_tsc));

    ctx->gpu_ready = true;
    ctx->tic_pool_next = 1u;
    ctx->tsc_pool_next = 1u;
    ctx->batch_need_tic_inval = true;
    ctx->batch_need_tsc_inval = true;
    memset(&ctx->root_cb_template, 0, sizeof(ctx->root_cb_template));
    for (uint32_t u = 0; u < NV_ROOT_CBUF_MAX_BUFFERS; ++u) {
        ctx->root_cb_template.buffers[u] = ctx->zero_page.gpu_va;
        ctx->root_cb_template.buffer_sizes[u] = (uint32_t)ctx->zero_page.size;
    }
    pthread_mutex_lock(&dev->ctx_lock);
    for (int i = 0; i < 32; ++i) {
        if (dev->active_ctxs[i] == nullptr) {
            dev->active_ctxs[i] = ctx;
            __atomic_fetch_add(&dev->active_ctx_count, 1u, __ATOMIC_RELEASE);
            break;
        }
    }
    pthread_mutex_unlock(&dev->ctx_lock);
    populate_context_config(ctx, config_raw);

    *out_ctx = ctx;
    NVGL_LOG("gldCreateContext OK ctx=%p (gl_state=%p plugin_state=%p)", (void *)ctx, gl_state, plugin_state);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldDestroyContext(void *ctx_raw) {
    NVGLContextRec *ctx = (NVGLContextRec *)ctx_raw;
    if (!ctx) {
        return NVGL_CGL_NO_ERROR;
    }
    NVGL_LOG("gldDestroyContext(%p)", ctx_raw);

    nvgl_context_flush_batch(ctx);
    if (ctx->dev) {
        pthread_mutex_lock(&ctx->dev->ctx_lock);
        for (int i = 0; i < 32; ++i) {
            if (ctx->dev->active_ctxs[i] == ctx) {
                ctx->dev->active_ctxs[i] = nullptr;
                __atomic_fetch_sub(&ctx->dev->active_ctx_count, 1u, __ATOMIC_RELEASE);
                break;
            }
        }
        pthread_mutex_unlock(&ctx->dev->ctx_lock);
    }

    nvgl_drawable_release_resources(ctx);
    if (ctx->drawable.ioaccel_drawable) {
        nvgl_drawable_destroy(ctx->drawable.ioaccel_drawable);
        ctx->drawable.ioaccel_drawable = nullptr;
    }

    nvgl_buffer_free(&ctx->scratch_vbo);
    nvgl_buffer_free(&ctx->uniform_buf);
    nvgl_buffer_free(&ctx->push_buf);
    nvgl_buffer_free(&ctx->slm_buf);
    nvgl_buffer_free(&ctx->draw_cb0);
    nvgl_buffer_free(&ctx->zero_page);
    nvgl_buffer_free(&ctx->tsc_pool);
    nvgl_buffer_free(&ctx->tic_pool);
    if (ctx->queue) {
        nvgl_queue_destroy(ctx->queue);
        ctx->queue = nullptr;
    }
    free(ctx);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT void gldReclaimContext(void *ctx_raw) {
    (void)ctx_raw;
}

// ============================================================================
// Context Parameters, Sync & Dispatch Wiring
// ============================================================================

extern "C" NVGL_EXPORT int gldGetInteger(void *ctx_raw, uint32_t pname, int32_t *params) {
    NVGLContextRec *ctx = (NVGLContextRec *)ctx_raw;
    if (!ctx || !params) {
        return NVGL_CGL_BAD_VALUE;
    }
    switch (pname) {
        case 0xc8: // kCGLCPSwapRectangle
            params[0] = ctx->swap_rect[0];
            params[1] = ctx->swap_rect[1];
            params[2] = ctx->swap_rect[2];
            params[3] = ctx->swap_rect[3];
            return NVGL_CGL_NO_ERROR;
        case 0xc9: // swap rect enable
            *params = ctx->swap_rect_enabled ? 1 : 0;
            return NVGL_CGL_NO_ERROR;
        case 0xcb: // swap limit
            *params = ctx->swap_limit;
            return NVGL_CGL_NO_ERROR;
        case 0xde: // kCGLCPSwapInterval
            *params = ctx->swap_interval;
            return NVGL_CGL_NO_ERROR;
        case 0x13c: // kCGLCPSurfaceOpacity
            *params = ctx->surface_opacity;
            return NVGL_CGL_NO_ERROR;
        case 0x13d: // kCGLCPSurfaceOrder
            *params = ctx->surface_order;
            return NVGL_CGL_NO_ERROR;
        case 0x13f: // kCGLCPSurfaceBackingSize
            params[0] = ctx->surface_backing_size[0];
            params[1] = ctx->surface_backing_size[1];
            return NVGL_CGL_NO_ERROR;
        case 0x1f6: { // 502: query drawable front-surface GL format/type/dimensions by sid (used by AppKit/CA layer compositing)
            uint32_t sid = (uint32_t)params[0];
            bool found = false;
            if (ctx->dev && sid != 0) {
                pthread_mutex_lock(&ctx->dev->drawable_lock);
                for (int i = 0; i < NVGL_MAX_REG_DRAWABLES; ++i) {
                    if (ctx->dev->reg_drawables[i].in_use && ctx->dev->reg_drawables[i].sid == sid) {
                        params[0] = (int32_t)ctx->dev->reg_drawables[i].gl_format;
                        params[1] = (int32_t)ctx->dev->reg_drawables[i].gl_type;
                        params[2] = (int32_t)ctx->dev->reg_drawables[i].width;
                        params[3] = (int32_t)ctx->dev->reg_drawables[i].height;
                        found = true;
                        break;
                    }
                }
                pthread_mutex_unlock(&ctx->dev->drawable_lock);
            }
            if (!found && ctx->drawable.attached && (sid == 0 || ctx->drawable.sid == sid)) {
                params[0] = 0x80E1; // GL_BGRA
                params[1] = 0x8367; // GL_UNSIGNED_INT_8_8_8_8_REV
                params[2] = (int32_t)ctx->drawable.surface_width;
                params[3] = (int32_t)ctx->drawable.surface_height;
                found = true;
            }
            NVGL_LOG("gldGetInteger(0x1f6 sid=0x%x) -> found=%d [0x%x, 0x%x, %d, %d]",
                     sid,
                     found ? 1 : 0,
                     params[0],
                     params[1],
                     params[2],
                     params[3]);
            return found ? NVGL_CGL_NO_ERROR : 0x2722;
        }
        case 0x260: // backing size enabled
            *params = ctx->surface_backing_size_enabled ? 1 : 0;
            return NVGL_CGL_NO_ERROR;
        default:
            *params = 0;
            return NVGL_CGL_NO_ERROR;
    }
}

extern "C" NVGL_EXPORT int gldSetInteger(void *ctx_raw, uint32_t pname, const int32_t *params) {
    NVGLContextRec *ctx = (NVGLContextRec *)ctx_raw;
    if (!ctx || !params) {
        return NVGL_CGL_BAD_VALUE;
    }
    switch (pname) {
        case 0xc8: // kCGLCPSwapRectangle
            ctx->swap_rect[0] = params[0];
            ctx->swap_rect[1] = params[1];
            ctx->swap_rect[2] = params[2];
            ctx->swap_rect[3] = params[3];
            if (ctx->drawable.ioaccel_drawable) {
                nvgl_drawable_set_swap_rect(ctx->drawable.ioaccel_drawable,
                                            params[0],
                                            params[1],
                                            params[2],
                                            params[3]);
            }
            break;
        case 0xc9:
            ctx->swap_rect_enabled = (params[0] != 0);
            break;
        case 0xcb:
            ctx->swap_limit = params[0];
            if (ctx->drawable.ioaccel_drawable) {
                nvgl_drawable_set_swap_interval(ctx->drawable.ioaccel_drawable, ctx->swap_interval, ctx->swap_limit);
            }
            break;
        case 0xde: // kCGLCPSwapInterval
            ctx->swap_interval = params[0];
            if (ctx->drawable.ioaccel_drawable) {
                nvgl_drawable_set_swap_interval(ctx->drawable.ioaccel_drawable, ctx->swap_interval, ctx->swap_limit);
            }
            break;
        case 0x13c:
            ctx->surface_opacity = params[0];
            break;
        case 0x13d:
            ctx->surface_order = params[0];
            break;
        case 0x13f:
            ctx->surface_backing_size[0] = params[0];
            ctx->surface_backing_size[1] = params[1];
            ctx->surface_backing_size_enabled = (params[0] > 0 && params[1] > 0);
            break;
        case 0x260:
            ctx->surface_backing_size_enabled = (params[0] != 0);
            break;
        default:
            break;
    }
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT uint32_t gldGetError(void *ctx_raw) {
    NVGLContextRec *ctx = (NVGLContextRec *)ctx_raw;
    if (!ctx) return 0;
    uint32_t err = ctx->last_error;
    ctx->last_error = 0;
    return err;
}

extern "C" NVGL_EXPORT int gldFlushContext(void *ctx_raw) {
    nvgl_context_flush_batch_async((NVGLContextRec *)ctx_raw);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldFinishContext(void *ctx_raw) {
    NVGLContextRec *ctx = (NVGLContextRec *)ctx_raw;
    nvgl_context_flush_batch(ctx);
    nvgl_context_wait_all_inflight(ctx);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldWaitForContext(void *ctx_raw) {
    NVGLContextRec *ctx = (NVGLContextRec *)ctx_raw;
    nvgl_context_flush_batch(ctx);
    nvgl_context_wait_all_inflight(ctx);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT void gldPopulateContextDispatch(void *ctx_raw, void **table) {
    (void)ctx_raw;
    if (!table) return;
    nvgl_populate_dispatch_table(table);
    NVGL_LOG("gldPopulateContextDispatch(%p, table=%p) populated 25 entries", ctx_raw, (void *)table);
}

extern "C" NVGL_EXPORT uint32_t gldUpdateDispatch(void *ctx_raw, void *unused, uint32_t *dirty_bits) {
    (void)unused;
    (void)dirty_bits;
    NVGLContextRec *ctx = (NVGLContextRec *)ctx_raw;
    bool prim_changed = false;
    if (ctx) {
        prim_changed = nvgl_update_prim_buf_desc(ctx);
    }
    // Bit 0 (0x1) = HW vertex array, Bit 2 (0x4) = HW fragment.
    // When prim_desc changes, return 0x187 so GLEngine rebuilds its gleRunVertexSubmitImmediate packer!
    return prim_changed ? 0x187u : 0x5u;
}

extern "C" NVGL_EXPORT void gldUpdateDrawFramebuffer(void *ctx_raw, uint32_t dirty_mask) {
    NVGLContextRec *ctx = (NVGLContextRec *)ctx_raw;
    if (ctx) {
        ctx->draw_dirty |= dirty_mask;
    }
}

extern "C" NVGL_EXPORT void gldUpdateReadFramebuffer(void *ctx_raw, uint32_t dirty_mask) {
    NVGLContextRec *ctx = (NVGLContextRec *)ctx_raw;
    if (ctx) {
        ctx->read_dirty |= dirty_mask;
    }
}

extern "C" NVGL_EXPORT void gldUpdateTransformFeedbackState(void *ctx_raw, uint32_t dirty_mask) {
    (void)ctx_raw;
    (void)dirty_mask;
}
