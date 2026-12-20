//
// nvgl_draw.cpp
// NVGLDriver - Native NVIDIA Turing+ 3D Hardware Rendering Engine for OpenGL
// Clear, DrawArrays/DrawElements/Instanced, ReadPixels, BlitFramebuffer
// Directly through NVGeForce.kext via IOAccelerator.framework (ZERO Metal)
//

#include "nvgl/nvgl_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

static inline uint8_t rd_u8(const void *p, size_t off) {
    return *((const uint8_t *)p + off);
}
static inline int8_t rd_i8(const void *p, size_t off) {
    return *((const int8_t *)p + off);
}
static inline uint16_t rd_u16(const void *p, size_t off) {
    uint16_t v = 0;
    memcpy(&v, (const uint8_t *)p + off, sizeof(v));
    return v;
}
static inline uint32_t rd_u32(const void *p, size_t off) {
    uint32_t v = 0;
    memcpy(&v, (const uint8_t *)p + off, sizeof(v));
    return v;
}
static inline int32_t rd_i32(const void *p, size_t off) {
    int32_t v = 0;
    memcpy(&v, (const uint8_t *)p + off, sizeof(v));
    return v;
}
static inline uint64_t rd_u64(const void *p, size_t off) {
    uint64_t v = 0;
    memcpy(&v, (const uint8_t *)p + off, sizeof(v));
    return v;
}
static inline float rd_f32(const void *p, size_t off) {
    float v = 0.0f;
    memcpy(&v, (const uint8_t *)p + off, sizeof(v));
    return v;
}
static inline double rd_f64(const void *p, size_t off) {
    double v = 0.0;
    memcpy(&v, (const uint8_t *)p + off, sizeof(v));
    return v;
}
static inline void *rd_ptr(const void *p, size_t off) {
    void *v = nullptr;
    memcpy(&v, (const uint8_t *)p + off, sizeof(v));
    return v;
}

// ============================================================================
// GL -> NVMTL State Translators
// ============================================================================

static NVMTLCompareFunc gl_to_compare_func(uint32_t gl_fn) {
    switch (gl_fn) {
        case GL_NEVER:    return NVMTL_CMP_NEVER;
        case GL_LESS:     return NVMTL_CMP_LESS;
        case GL_EQUAL:    return NVMTL_CMP_EQUAL;
        case GL_LEQUAL:   return NVMTL_CMP_LESS_EQUAL;
        case GL_GREATER:  return NVMTL_CMP_GREATER;
        case GL_NOTEQUAL: return NVMTL_CMP_NOT_EQUAL;
        case GL_GEQUAL:   return NVMTL_CMP_GREATER_EQUAL;
        case GL_ALWAYS:   return NVMTL_CMP_ALWAYS;
        default:          return NVMTL_CMP_LESS;
    }
}

static NVMTLBlendFactor gl_to_blend_factor(uint16_t f) {
    switch (f) {
        case GL_ZERO:                     return NVMTL_BLEND_ZERO;
        case GL_ONE:                      return NVMTL_BLEND_ONE;
        case GL_SRC_COLOR:                return NVMTL_BLEND_SRC_COLOR;
        case GL_ONE_MINUS_SRC_COLOR:      return NVMTL_BLEND_ONE_MINUS_SRC_COLOR;
        case GL_SRC_ALPHA:                return NVMTL_BLEND_SRC_ALPHA;
        case GL_ONE_MINUS_SRC_ALPHA:      return NVMTL_BLEND_ONE_MINUS_SRC_ALPHA;
        case GL_DST_ALPHA:                return NVMTL_BLEND_DST_ALPHA;
        case GL_ONE_MINUS_DST_ALPHA:      return NVMTL_BLEND_ONE_MINUS_DST_ALPHA;
        case GL_DST_COLOR:                return NVMTL_BLEND_DST_COLOR;
        case GL_ONE_MINUS_DST_COLOR:      return NVMTL_BLEND_ONE_MINUS_DST_COLOR;
        case GL_SRC_ALPHA_SATURATE:       return NVMTL_BLEND_SRC_ALPHA_SATURATE;
        case GL_CONSTANT_COLOR:           return NVMTL_BLEND_BLEND_COLOR;
        case GL_ONE_MINUS_CONSTANT_COLOR: return NVMTL_BLEND_ONE_MINUS_BLEND_COLOR;
        case GL_CONSTANT_ALPHA:           return NVMTL_BLEND_BLEND_ALPHA;
        case GL_ONE_MINUS_CONSTANT_ALPHA: return NVMTL_BLEND_ONE_MINUS_BLEND_ALPHA;
        case GL_SRC1_COLOR:               return NVMTL_BLEND_SRC1_COLOR;
        case GL_ONE_MINUS_SRC1_COLOR:     return NVMTL_BLEND_ONE_MINUS_SRC1_COLOR;
        case GL_SRC1_ALPHA:               return NVMTL_BLEND_SRC1_ALPHA;
        case GL_ONE_MINUS_SRC1_ALPHA:     return NVMTL_BLEND_ONE_MINUS_SRC1_ALPHA;
        default:                          return NVMTL_BLEND_ONE;
    }
}

static NVMTLBlendOp gl_to_blend_op(uint16_t op) {
    switch (op) {
        case GL_FUNC_ADD:              return NVMTL_BLEND_OP_ADD;
        case GL_FUNC_SUBTRACT:         return NVMTL_BLEND_OP_SUBTRACT;
        case GL_FUNC_REVERSE_SUBTRACT: return NVMTL_BLEND_OP_REVERSE_SUBTRACT;
        case GL_MIN:                   return NVMTL_BLEND_OP_MIN;
        case GL_MAX:                   return NVMTL_BLEND_OP_MAX;
        default:                       return NVMTL_BLEND_OP_ADD;
    }
}

static NVMTLStencilOp gl_to_stencil_op(uint32_t op) {
    switch (op) {
        case GL_KEEP:      return NVMTL_STENCIL_KEEP;
        case GL_ZERO:      return NVMTL_STENCIL_ZERO;
        case GL_REPLACE:   return NVMTL_STENCIL_REPLACE;
        case GL_INCR:      return NVMTL_STENCIL_INCR_CLAMP;
        case GL_DECR:      return NVMTL_STENCIL_DECR_CLAMP;
        case GL_INVERT:    return NVMTL_STENCIL_INVERT;
        case GL_INCR_WRAP: return NVMTL_STENCIL_INCR_WRAP;
        case GL_DECR_WRAP: return NVMTL_STENCIL_DECR_WRAP;
        default:           return NVMTL_STENCIL_KEEP;
    }
}

static NVMTLAddressMode gl_to_addr_mode(uint16_t gl_wrap) {
    switch (gl_wrap) {
        case 0x2901u: return NVMTL_ADDR_REPEAT;              // GL_REPEAT
        case 0x8370u: return NVMTL_ADDR_MIRROR_REPEAT;       // GL_MIRRORED_REPEAT
        case 0x812Fu: return NVMTL_ADDR_CLAMP_TO_EDGE;       // GL_CLAMP_TO_EDGE
        case 0x8743u: return NVMTL_ADDR_MIRROR_CLAMP_TO_EDGE;// GL_MIRROR_CLAMP_TO_EDGE
        case 0x812Du: return NVMTL_ADDR_CLAMP_TO_BORDER;     // GL_CLAMP_TO_BORDER
        default:      return NVMTL_ADDR_CLAMP_TO_EDGE;
    }
}

static void gl_to_sampler_desc(const void *samp_state, bool is_rect, NVMTLSamplerDesc *out) {
    memset(out, 0, sizeof(*out));
    out->addr_u = NVMTL_ADDR_CLAMP_TO_EDGE;
    out->addr_v = NVMTL_ADDR_CLAMP_TO_EDGE;
    out->addr_w = NVMTL_ADDR_CLAMP_TO_EDGE;
    out->mag_filter = NVMTL_FILTER_LINEAR;
    out->min_filter = NVMTL_FILTER_LINEAR;
    out->mip_filter = NVMTL_MIP_FILTER_NONE;
    out->max_anisotropy = 1u;
    out->lod_min_clamp = 0.0f;
    out->lod_max_clamp = 1000.0f;
    out->normalized_coords = !is_rect;
    if (!samp_state) return;

    uint16_t min_f = rd_u16(samp_state, 0x00);
    uint16_t mag_f = rd_u16(samp_state, 0x02);
    uint16_t cmp_fn = rd_u16(samp_state, 0x04);
    uint16_t cmp_mode = rd_u16(samp_state, 0x06);
    uint16_t wrap_s = rd_u16(samp_state, 0x08);
    uint16_t wrap_t = rd_u16(samp_state, 0x0a);
    uint16_t wrap_r = rd_u16(samp_state, 0x0c);
    float max_aniso = rd_f32(samp_state, 0x10);
    float min_lod = rd_f32(samp_state, 0x14);
    float max_lod = rd_f32(samp_state, 0x18);

    switch (min_f) {
        case 0x2600u: // GL_NEAREST
            out->min_filter = NVMTL_FILTER_NEAREST;
            out->mip_filter = NVMTL_MIP_FILTER_NONE;
            break;
        case 0x2601u: // GL_LINEAR
            out->min_filter = NVMTL_FILTER_LINEAR;
            out->mip_filter = NVMTL_MIP_FILTER_NONE;
            break;
        case 0x2700u: // GL_NEAREST_MIPMAP_NEAREST
            out->min_filter = NVMTL_FILTER_NEAREST;
            out->mip_filter = NVMTL_MIP_FILTER_NEAREST;
            break;
        case 0x2701u: // GL_LINEAR_MIPMAP_NEAREST
            out->min_filter = NVMTL_FILTER_LINEAR;
            out->mip_filter = NVMTL_MIP_FILTER_NEAREST;
            break;
        case 0x2702u: // GL_NEAREST_MIPMAP_LINEAR
            out->min_filter = NVMTL_FILTER_NEAREST;
            out->mip_filter = NVMTL_MIP_FILTER_LINEAR;
            break;
        case 0x2703u: // GL_LINEAR_MIPMAP_LINEAR
            out->min_filter = NVMTL_FILTER_LINEAR;
            out->mip_filter = NVMTL_MIP_FILTER_LINEAR;
            break;
        default:
            out->min_filter = NVMTL_FILTER_LINEAR;
            out->mip_filter = NVMTL_MIP_FILTER_NONE;
            break;
    }
    out->mag_filter = (mag_f == 0x2600u) ? NVMTL_FILTER_NEAREST : NVMTL_FILTER_LINEAR;
    out->addr_u = gl_to_addr_mode(wrap_s);
    out->addr_v = gl_to_addr_mode(wrap_t);
    out->addr_w = gl_to_addr_mode(wrap_r);
    if (max_aniso >= 1.0f && max_aniso <= 16.0f) {
        out->max_anisotropy = (uint32_t)max_aniso;
    }
    if (min_lod >= 0.0f && min_lod <= 1000.0f) {
        out->lod_min_clamp = min_lod;
    }
    if (max_lod >= out->lod_min_clamp && max_lod <= 1000.0f) {
        out->lod_max_clamp = max_lod;
    }
    if (cmp_mode == 0x884Eu) { // GL_COMPARE_REF_TO_TEXTURE
        out->compare_enable = true;
        out->compare_func = gl_to_compare_func(cmp_fn);
    }
}

static bool gl_to_prim_type(uint32_t gl_mode, NVMTLPrimitiveType *out) {
    switch (gl_mode) {
        case GL_POINTS:         *out = NVMTL_PRIM_POINT; return true;
        case GL_LINES:          *out = NVMTL_PRIM_LINE; return true;
        case GL_LINE_STRIP:     *out = NVMTL_PRIM_LINE_STRIP; return true;
        case GL_TRIANGLES:      *out = NVMTL_PRIM_TRIANGLE; return true;
        case GL_TRIANGLE_STRIP: *out = NVMTL_PRIM_TRIANGLE_STRIP; return true;
        default:                return false; // FAN / QUADS / LINE_LOOP handled via index expansion
    }
}

// Helper to deduplicate read/write buffer lists for IOAccelerator submission
static void add_unique_buf(std::vector<const NVGLBuffer *> &list, const NVGLBuffer *b) {
    if (!b || !b->ioaccel_res || b->resource_id == 0) return;
    for (const NVGLBuffer *existing : list) {
        if (existing->resource_id == b->resource_id) return;
    }
    list.push_back(b);
}

// ============================================================================
// Batched GPU Command Buffer Engine (2-slot async ring + O(1) resource tracking)
// ============================================================================

static inline size_t slot_push_base(const NVGLContextRec *ctx) { return (size_t)ctx->cur_slot * NVGL_PUSH_SLOT_SIZE; }
static inline size_t slot_cb0_base(const NVGLContextRec *ctx) { return (size_t)ctx->cur_slot * NVGL_CB0_SLOT_SIZE; }
static inline size_t slot_cb0_end(const NVGLContextRec *ctx) { return slot_cb0_base(ctx) + NVGL_CB0_SLOT_SIZE; }
static inline size_t slot_uniform_base(const NVGLContextRec *ctx) { return (size_t)ctx->cur_slot * NVGL_UNIFORM_SLOT_SIZE; }
static inline size_t slot_uniform_end(const NVGLContextRec *ctx) { return slot_uniform_base(ctx) + NVGL_UNIFORM_SLOT_SIZE; }
static inline size_t slot_scratch_base(const NVGLContextRec *ctx) { return (size_t)ctx->cur_slot * NVGL_SCRATCH_SLOT_SIZE; }
static inline size_t slot_scratch_end(const NVGLContextRec *ctx) { return slot_scratch_base(ctx) + NVGL_SCRATCH_SLOT_SIZE; }

static inline uint32_t fnv1a_bytes(const void *ptr, size_t n) {
    const uint8_t *p = (const uint8_t *)ptr;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h ? h : 1u;
}

static inline uint32_t hash_tic_key(const NVGLTicCacheEntry &k) {
    uint64_t h = k.gpu_va ^ ((uint64_t)k.resource_id << 32) ^ ((uint64_t)k.view_key * 0x9e3779b97f4a7c15ull);
    h ^= ((uint64_t)k.mtl_pixel_format << 17) ^ ((uint64_t)k.width << 3) ^ ((uint64_t)k.height << 19);
    h ^= ((uint64_t)k.depth_or_layers << 7) ^ ((uint64_t)k.row_stride_bytes << 11) ^ ((uint64_t)k.flags_mip_slice << 23);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return (uint32_t)h;
}

static inline bool tic_key_eq(const NVGLTicCacheEntry &a, const NVGLTicCacheEntry &b) {
    return a.gpu_va == b.gpu_va &&
           a.resource_id == b.resource_id &&
           a.view_key == b.view_key &&
           a.mtl_pixel_format == b.mtl_pixel_format &&
           a.width == b.width &&
           a.height == b.height &&
           a.depth_or_layers == b.depth_or_layers &&
           a.row_stride_bytes == b.row_stride_bytes &&
           a.flags_mip_slice == b.flags_mip_slice;
}

static inline uint32_t tic_cache_lookup(const NVGLContextRec *ctx, const NVGLTicCacheEntry &key) {
    uint32_t h = hash_tic_key(key) & NVGL_TIC_CACHE_MASK;
    for (uint32_t p = 0u; p < 16u; ++p) {
        const NVGLTicCacheEntry &e = ctx->tic_cache[(h + p) & NVGL_TIC_CACHE_MASK];
        if (e.tic_slot == 0u) return 0u;
        if (tic_key_eq(e, key)) return e.tic_slot;
    }
    return 0u;
}

static inline uint32_t tic_cache_insert(NVGLContextRec *ctx,
                                        const NVGLTicCacheEntry &key,
                                        const NVMTLTicDesc &tic,
                                        bool *out_wrote_new) {
    if (ctx->tic_pool_next >= 4096u) {
        return 0u;
    }
    uint32_t slot = ctx->tic_pool_next++;
    memcpy((uint8_t *)ctx->tic_pool.cpu_ptr + (size_t)slot * NVMTL_TIC_SIZE, &tic, sizeof(tic));
    if (out_wrote_new) *out_wrote_new = true;
    uint32_t h = hash_tic_key(key) & NVGL_TIC_CACHE_MASK;
    for (uint32_t p = 0u; p < 16u; ++p) {
        NVGLTicCacheEntry &e = ctx->tic_cache[(h + p) & NVGL_TIC_CACHE_MASK];
        if (e.tic_slot == 0u || tic_key_eq(e, key)) {
            e = key;
            e.tic_slot = slot;
            return slot;
        }
    }
    // Overwrite home bucket on long probe chain (old slot stays valid in tic_pool until wrap)
    ctx->tic_cache[h] = key;
    ctx->tic_cache[h].tic_slot = slot;
    return slot;
}

static inline uint32_t hash_tsc_key(const NVGLTscCacheEntry &k) {
    uint32_t h = fnv1a_bytes(k.raw_samp, sizeof(k.raw_samp));
    h ^= k.flags * 2654435761u;
    h ^= h >> 16;
    return h;
}

static inline uint32_t tsc_cache_lookup(const NVGLContextRec *ctx, const NVGLTscCacheEntry &key, uint32_t *out_hash) {
    uint32_t raw_h = hash_tsc_key(key);
    if (out_hash) *out_hash = raw_h ? raw_h : 1u;
    uint32_t h = raw_h & NVGL_TSC_CACHE_MASK;
    for (uint32_t p = 0u; p < 16u; ++p) {
        const NVGLTscCacheEntry &e = ctx->tsc_cache[(h + p) & NVGL_TSC_CACHE_MASK];
        if (e.tsc_slot == 0u) return 0u;
        if (e.flags == key.flags && memcmp(e.raw_samp, key.raw_samp, sizeof(key.raw_samp)) == 0) {
            return e.tsc_slot;
        }
    }
    return 0u;
}

static inline uint32_t tsc_cache_insert(NVGLContextRec *ctx,
                                        const NVGLTscCacheEntry &key,
                                        const NVMTLTscDesc &tsc,
                                        bool *out_wrote_new) {
    if (ctx->tsc_pool_next >= 2048u) {
        return 0u;
    }
    uint32_t slot = ctx->tsc_pool_next++;
    memcpy((uint8_t *)ctx->tsc_pool.cpu_ptr + (size_t)slot * NVMTL_TSC_SIZE, &tsc, sizeof(tsc));
    if (out_wrote_new) *out_wrote_new = true;
    uint32_t h = hash_tsc_key(key) & NVGL_TSC_CACHE_MASK;
    for (uint32_t p = 0u; p < 16u; ++p) {
        NVGLTscCacheEntry &e = ctx->tsc_cache[(h + p) & NVGL_TSC_CACHE_MASK];
        if (e.tsc_slot == 0u || (e.flags == key.flags && memcmp(e.raw_samp, key.raw_samp, sizeof(key.raw_samp)) == 0)) {
            e = key;
            e.tsc_slot = slot;
            return slot;
        }
    }
    ctx->tsc_cache[h] = key;
    ctx->tsc_cache[h].tsc_slot = slot;
    return slot;
}

static inline void ctx_ensure_tic_tsc_capacity(NVGLContextRec *ctx, uint32_t need_tic, uint32_t need_tsc) {
    if (ctx->tic_pool_next + need_tic >= 4096u || ctx->tsc_pool_next + need_tsc >= 2048u) {
        nvgl_context_flush_batch(ctx);
        if (ctx->tic_pool_next + need_tic >= 4096u) {
            memset(ctx->tic_cache, 0, sizeof(ctx->tic_cache));
            ctx->tic_pool_next = 1u;
            ctx->batch_need_tic_inval = true;
        }
        if (ctx->tsc_pool_next + need_tsc >= 2048u) {
            memset(ctx->tsc_cache, 0, sizeof(ctx->tsc_cache));
            ctx->tsc_pool_next = 1u;
            ctx->batch_need_tsc_inval = true;
        }
    }
}

static inline uint32_t rid_hash(uint32_t rid) {
    return (rid * 2654435761u) >> 22; // 10 bits -> 0..1023
}

static inline bool ht_contains(const uint32_t *ht_gen, const uint32_t *ht_rid, uint32_t gen, uint32_t rid) {
    uint32_t h = rid_hash(rid);
    for (uint32_t p = 0u; p < NVGL_BATCH_HT_SIZE; ++p) {
        uint32_t idx = (h + p) & NVGL_BATCH_HT_MASK;
        if (ht_gen[idx] != gen) return false;
        if (ht_rid[idx] == rid) return true;
    }
    return false;
}

static inline bool ht_insert(uint32_t *ht_gen, uint32_t *ht_rid, uint32_t gen, uint32_t rid) {
    uint32_t h = rid_hash(rid);
    for (uint32_t p = 0u; p < NVGL_BATCH_HT_SIZE; ++p) {
        uint32_t idx = (h + p) & NVGL_BATCH_HT_MASK;
        if (ht_gen[idx] != gen) {
            ht_gen[idx] = gen;
            ht_rid[idx] = rid;
            return true; // newly inserted
        }
        if (ht_rid[idx] == rid) return false; // already present
    }
    return false;
}

static inline void batch_add_read(NVGLContextRec *ctx, const NVGLBuffer *b) {
    if (!b || !b->ioaccel_res || b->resource_id == 0) return;
    if (!b->is_vram) ctx->batch_has_sysmem_read = true;
    if (ht_insert(ctx->batch_read_ht_gen, ctx->batch_read_ht_rid, ctx->batch_ht_gen, b->resource_id)) {
        if (ctx->batch_read_count < 480u) {
            ctx->batch_reads[ctx->batch_read_count++] = *b;
        }
    }
}

static inline void batch_add_write(NVGLContextRec *ctx, const NVGLBuffer *b) {
    if (!b || !b->ioaccel_res || b->resource_id == 0) return;
    if (!b->is_vram) ctx->batch_has_sysmem_write = true;
    if (ht_insert(ctx->batch_write_ht_gen, ctx->batch_write_ht_rid, ctx->batch_ht_gen, b->resource_id)) {
        if (ctx->batch_write_count < 480u) {
            ctx->batch_writes[ctx->batch_write_count++] = *b;
        }
    }
}

static inline void batch_mark_dirty_write(NVGLContextRec *ctx, uint32_t rid) {
    if (!ctx || !ctx->batch_active || rid == 0) return;
    for (uint32_t i = 0; i < ctx->batch_dirty_write_count; ++i) {
        if (ctx->batch_dirty_writes[i] == rid) return;
    }
    if (ctx->batch_dirty_write_count < 64u) {
        ctx->batch_dirty_writes[ctx->batch_dirty_write_count++] = rid;
    }
}

static inline bool batch_has_dirty_write(const NVGLContextRec *ctx, uint32_t rid) {
    if (!ctx || !ctx->batch_active || rid == 0) return false;
    if (ctx->batch_dirty_write_count >= 64u) return true;
    for (uint32_t i = 0; i < ctx->batch_dirty_write_count; ++i) {
        if (ctx->batch_dirty_writes[i] == rid) return true;
    }
    return false;
}

static inline bool inflight_slot_uses_rid(const NVGLInflightSlot *sl, uint32_t rid) {
    if (sl->seq == 0u) return false;
    for (uint32_t i = 0; i < sl->rid_count; ++i) {
        if (sl->rids[i] == rid) return true;
    }
    return false;
}

extern "C" bool nvgl_context_batch_uses_resource(const NVGLContextRec *ctx, uint32_t resource_id) {
    if (!ctx || resource_id == 0) return false;
    if (ctx->batch_active) {
        if (ht_contains(ctx->batch_read_ht_gen, ctx->batch_read_ht_rid, ctx->batch_ht_gen, resource_id)) return true;
        if (ht_contains(ctx->batch_write_ht_gen, ctx->batch_write_ht_rid, ctx->batch_ht_gen, resource_id)) return true;
    }
    for (uint32_t s = 0u; s < NVGL_FRAME_SLOTS; ++s) {
        if (inflight_slot_uses_rid(&ctx->inflight[s], resource_id)) return true;
    }
    return false;
}

static void nvgl_context_reclaim_slot(NVGLContextRec *ctx, uint32_t slot) {
    if (!ctx || slot >= NVGL_FRAME_SLOTS) return;
    NVGLInflightSlot *sl = &ctx->inflight[slot];
    if (sl->seq != 0u) {
        if (ctx->queue) {
            nvgl_queue_wait_seq(ctx->queue, sl->seq);
        }
        sl->seq = 0u;
    }
    for (uint32_t i = 0u; i < sl->retired_count; ++i) {
        nvgl_device_pool_recycle(ctx->dev, sl->retired_bufs[i]);
    }
    sl->retired_count = 0u;
    sl->rid_count = 0u;
}

extern "C" void nvgl_context_wait_all_inflight(NVGLContextRec *ctx) {
    if (!ctx) return;
    for (uint32_t s = 0u; s < NVGL_FRAME_SLOTS; ++s) {
        nvgl_context_reclaim_slot(ctx, s);
    }
}

extern "C" bool nvgl_device_pool_alloc(NVGLDeviceRec *dev, size_t min_bytes, NVGLBuffer *out) {
    if (!dev || !dev->ioaccel_dev || !out) return false;
    size_t aligned = (min_bytes + 4095u) & ~4095ull;
    if (aligned < 4096u) aligned = 4096u;
    size_t max_acceptable = aligned * 2u + 4096u;

    pthread_mutex_lock(&dev->buf_pool_lock);
    int best_idx = -1;
    size_t best_sz = SIZE_MAX;
    for (uint32_t i = 0; i < dev->buf_pool_count; ++i) {
        size_t sz = dev->buf_pool[i].size;
        if (sz >= aligned && sz <= max_acceptable && sz < best_sz) {
            best_sz = sz;
            best_idx = (int)i;
            if (sz == aligned) break;
        }
    }
    if (best_idx >= 0) {
        *out = dev->buf_pool[best_idx];
        dev->buf_pool[best_idx] = dev->buf_pool[--dev->buf_pool_count];
        pthread_mutex_unlock(&dev->buf_pool_lock);
        return true;
    }
    pthread_mutex_unlock(&dev->buf_pool_lock);
    return nvgl_buffer_alloc(dev->ioaccel_dev, aligned, false, false, out);
}

extern "C" bool nvgl_device_vram_pool_alloc(NVGLDeviceRec *dev, size_t min_bytes, NVGLBuffer *out) {
    if (!dev || !dev->ioaccel_dev || !out) return false;
    size_t aligned = (min_bytes + 4095u) & ~4095ull;
    if (aligned < 4096u) aligned = 4096u;
    size_t max_acceptable = aligned * 2u + 4096u;

    pthread_mutex_lock(&dev->buf_pool_lock);
    int best_idx = -1;
    size_t best_sz = SIZE_MAX;
    for (uint32_t i = 0; i < dev->vram_buf_pool_count; ++i) {
        size_t sz = dev->vram_buf_pool[i].size;
        if (sz >= aligned && sz <= max_acceptable && sz < best_sz) {
            best_sz = sz;
            best_idx = (int)i;
            if (sz == aligned) break;
        }
    }
    if (best_idx >= 0) {
        *out = dev->vram_buf_pool[best_idx];
        dev->vram_buf_pool[best_idx] = dev->vram_buf_pool[--dev->vram_buf_pool_count];
        pthread_mutex_unlock(&dev->buf_pool_lock);
        return true;
    }
    pthread_mutex_unlock(&dev->buf_pool_lock);
    return nvgl_buffer_alloc(dev->ioaccel_dev, aligned, true, false, out);
}

extern "C" void nvgl_device_pool_recycle(NVGLDeviceRec *dev, NVGLBuffer buf) {
    if (!buf.ioaccel_res) return;
    if (dev && !buf.is_iosurface) {
        if (!buf.is_vram && buf.size <= 16u * 1024u * 1024u) {
            pthread_mutex_lock(&dev->buf_pool_lock);
            size_t total_pooled = buf.size;
            for (uint32_t i = 0; i < dev->buf_pool_count; ++i) {
                total_pooled += dev->buf_pool[i].size;
            }
            if (dev->buf_pool_count < 256u && total_pooled <= 128u * 1024u * 1024u) {
                dev->buf_pool[dev->buf_pool_count++] = buf;
                pthread_mutex_unlock(&dev->buf_pool_lock);
                return;
            }
            pthread_mutex_unlock(&dev->buf_pool_lock);
        } else if (buf.is_vram && !buf.is_block_linear && buf.size <= 64u * 1024u * 1024u) {
            pthread_mutex_lock(&dev->buf_pool_lock);
            size_t total_vram = buf.size;
            for (uint32_t i = 0; i < dev->vram_buf_pool_count; ++i) {
                total_vram += dev->vram_buf_pool[i].size;
            }
            if (dev->vram_buf_pool_count < 128u && total_vram <= 384u * 1024u * 1024u) {
                dev->vram_buf_pool[dev->vram_buf_pool_count++] = buf;
                pthread_mutex_unlock(&dev->buf_pool_lock);
                return;
            }
            pthread_mutex_unlock(&dev->buf_pool_lock);
        }
    }
    nvgl_buffer_free(&buf);
}

extern "C" bool nvgl_device_resource_is_busy(NVGLDeviceRec *dev, uint32_t resource_id) {
    if (!dev || resource_id == 0 || __atomic_load_n(&dev->active_ctx_count, __ATOMIC_ACQUIRE) == 0u) return false;
    bool busy = false;
    pthread_mutex_lock(&dev->ctx_lock);
    for (int i = 0; i < 32; ++i) {
        NVGLContextRec *c = dev->active_ctxs[i];
        if (c && nvgl_context_batch_uses_resource(c, resource_id)) {
            busy = true;
            break;
        }
    }
    pthread_mutex_unlock(&dev->ctx_lock);
    return busy;
}

extern "C" bool nvgl_device_try_retire_resource(NVGLDeviceRec *dev, NVGLBuffer old_buf) {
    if (!dev || !old_buf.ioaccel_res || old_buf.resource_id == 0) return false;
    NVGLContextRec *hits[32];
    int n = 0;
    bool hit_active = false;
    int hit_inflight_slot = -1;
    pthread_mutex_lock(&dev->ctx_lock);
    for (int i = 0; i < 32; ++i) {
        NVGLContextRec *c = dev->active_ctxs[i];
        if (!c) continue;
        bool in_act = c->batch_active &&
                      (ht_contains(c->batch_read_ht_gen, c->batch_read_ht_rid, c->batch_ht_gen, old_buf.resource_id) ||
                       ht_contains(c->batch_write_ht_gen, c->batch_write_ht_rid, c->batch_ht_gen, old_buf.resource_id));
        int in_slot = -1;
        uint64_t max_seq = 0u;
        for (uint32_t s = 0u; s < NVGL_FRAME_SLOTS; ++s) {
            if (inflight_slot_uses_rid(&c->inflight[s], old_buf.resource_id) && c->inflight[s].seq >= max_seq) {
                max_seq = c->inflight[s].seq;
                in_slot = (int)s;
            }
        }
        if (in_act || in_slot >= 0) {
            hits[n++] = c;
            if (n == 1) {
                hit_active = in_act;
                hit_inflight_slot = in_slot;
            }
        }
    }
    if (n == 0) {
        pthread_mutex_unlock(&dev->ctx_lock);
        return false; // Not in use by any active or in-flight batch
    }
    if (n == 1) {
        if (hit_active && hits[0]->batch_retired_count < 512u) {
            hits[0]->batch_retired_bufs[hits[0]->batch_retired_count++] = old_buf;
            pthread_mutex_unlock(&dev->ctx_lock);
            return true; // Retired into active batch with ZERO GPU flush!
        }
        if (!hit_active && hit_inflight_slot >= 0 &&
            hits[0]->inflight[hit_inflight_slot].retired_count < 512u) {
            NVGLInflightSlot *sl = &hits[0]->inflight[hit_inflight_slot];
            sl->retired_bufs[sl->retired_count++] = old_buf;
            pthread_mutex_unlock(&dev->ctx_lock);
            return true; // Retired into in-flight slot with ZERO GPU wait!
        }
    }
    pthread_mutex_unlock(&dev->ctx_lock);
    for (int i = 0; i < n; ++i) {
        nvgl_context_flush_batch(hits[i]);
    }
    return false;
}

static bool nvgl_context_flush_batch_ex(NVGLContextRec *ctx, bool wait_gpu) {
    if (!ctx) {
        return true;
    }
    if (!ctx->batch_active) {
        if (wait_gpu) {
            nvgl_context_wait_all_inflight(ctx);
        }
        return true;
    }
    bool sub = true;
    uint32_t slot = ctx->cur_slot;
    NVGLInflightSlot *sl = &ctx->inflight[slot];
    size_t dwords = nvmtl_push_dwords(&ctx->batch_pb);
    uint64_t seq = 0u;
    if (dwords > 0 && ctx->gpu_ready && ctx->queue) {
        if (ctx->batch_pending_ce_barrier) {
            nvmtl_emit_copy_barrier(&ctx->dev->hw_info, &ctx->batch_pb);
            ctx->batch_pending_ce_barrier = false;
        }
        nvmtl_emit_barrier(&ctx->dev->hw_info, &ctx->batch_pb);
        NVMTLGpfifoWireEntry entry = {};
        entry.gpu_va = ctx->push_buf.gpu_va + slot_push_base(ctx);
        entry.dword_count = (uint32_t)nvmtl_push_dwords(&ctx->batch_pb);
        entry.flags = NVMTL_GPFIFO_FLAG_SYNC;
        const NVGLBuffer *rptrs[480];
        const NVGLBuffer *wptrs[480];
        for (uint32_t i = 0; i < ctx->batch_read_count; ++i) rptrs[i] = &ctx->batch_reads[i];
        for (uint32_t i = 0; i < ctx->batch_write_count; ++i) wptrs[i] = &ctx->batch_writes[i];
        uint32_t submit_flags = NVMTL_SUBMIT_FLAG_EXPLICIT_COH;
        if (ctx->batch_has_sysmem_read) submit_flags |= NVMTL_SUBMIT_FLAG_SYSMEM_READ;
        if (ctx->batch_has_sysmem_write) submit_flags |= NVMTL_SUBMIT_FLAG_SYSMEM_WRITE;
        seq = nvgl_queue_submit_async(ctx->queue,
                                      &entry,
                                      1u,
                                      rptrs,
                                      ctx->batch_read_count,
                                      wptrs,
                                      ctx->batch_write_count,
                                      submit_flags);
        sub = (seq != 0u);
        NVGL_LOG("Flush batch slot=%u async=%d: %u ops, %u dwords, %u reads, %u writes, %u retired -> seq=%llu",
                 slot, wait_gpu ? 0 : 1, ctx->batch_draw_count, entry.dword_count, ctx->batch_read_count,
                 ctx->batch_write_count, ctx->batch_retired_count, (unsigned long long)seq);
    }

    if (wait_gpu || seq == 0u) {
        if (seq != 0u && ctx->queue) {
            sub = nvgl_queue_wait_seq(ctx->queue, seq);
        }
        for (uint32_t i = 0; i < ctx->batch_retired_count; ++i) {
            nvgl_device_pool_recycle(ctx->dev, ctx->batch_retired_bufs[i]);
        }
        nvgl_context_wait_all_inflight(ctx);
    } else {
        // Hand retired buffers & referenced resource IDs to in-flight slot so CPU proceeds immediately!
        sl->seq = seq;
        for (uint32_t i = 0; i < ctx->batch_retired_count && sl->retired_count < 512u; ++i) {
            sl->retired_bufs[sl->retired_count++] = ctx->batch_retired_bufs[i];
        }
        uint32_t rc = 0u;
        for (uint32_t i = 0; i < ctx->batch_read_count && rc < 512u; ++i) {
            uint32_t rid = ctx->batch_reads[i].resource_id;
            if (rid != 0u) sl->rids[rc++] = rid;
        }
        for (uint32_t i = 0; i < ctx->batch_write_count && rc < 512u; ++i) {
            uint32_t rid = ctx->batch_writes[i].resource_id;
            if (rid != 0u) sl->rids[rc++] = rid;
        }
        sl->rid_count = rc;
    }

    ctx->batch_retired_count = 0;
    ctx->batch_active = false;
    ctx->batch_has_target = false;
    ctx->batch_state_valid = false;
    ctx->batch_fs_root_cb_valid = false;
    ctx->batch_pending_ce_barrier = false;
    ctx->batch_has_sysmem_read = false;
    ctx->batch_has_sysmem_write = false;
    ctx->batch_bound_tex_mask = 0u;
    ctx->batch_vs_ubo_mask = 0u;
    ctx->batch_fs_ubo_mask = 0u;
    ctx->batch_draw_count = 0;
    ctx->batch_read_count = 0;
    ctx->batch_write_count = 0;
    ctx->batch_dirty_write_count = 0;
    ctx->batch_vs_u_va = 0;
    ctx->batch_vs_u_off = 0;
    ctx->batch_vs_u_bytes = 0;
    ctx->batch_fs_u_va = 0;
    ctx->batch_fs_u_off = 0;
    ctx->batch_fs_u_bytes = 0;
    memset(ctx->batch_vs_ubo_va, 0, sizeof(ctx->batch_vs_ubo_va));
    memset(ctx->batch_vs_ubo_sz, 0, sizeof(ctx->batch_vs_ubo_sz));
    memset(ctx->batch_fs_ubo_va, 0, sizeof(ctx->batch_fs_ubo_va));
    memset(ctx->batch_fs_ubo_sz, 0, sizeof(ctx->batch_fs_ubo_sz));
    memset(ctx->batch_bound_tex, 0, sizeof(ctx->batch_bound_tex));
    memset(ctx->batch_bound_tex_rid, 0, sizeof(ctx->batch_bound_tex_rid));
    memset(ctx->batch_bound_tex_mip, 0, sizeof(ctx->batch_bound_tex_mip));
    memset(ctx->batch_bound_samp, 0, sizeof(ctx->batch_bound_samp));
    memset(ctx->batch_bound_samp_hash, 0, sizeof(ctx->batch_bound_samp_hash));
    memset(ctx->batch_stream_active, 0, sizeof(ctx->batch_stream_active));
    ctx->cur_slot = (slot + 1u) % NVGL_FRAME_SLOTS;
    ctx->batch_cb0_off = slot_cb0_base(ctx);
    ctx->batch_uniform_off = slot_uniform_base(ctx);
    ctx->batch_scratch_off = slot_scratch_base(ctx);
    return sub;
}

extern "C" bool nvgl_context_flush_batch(NVGLContextRec *ctx) {
    return nvgl_context_flush_batch_ex(ctx, true);
}

extern "C" bool nvgl_context_flush_batch_async(NVGLContextRec *ctx) {
    return nvgl_context_flush_batch_ex(ctx, false);
}

extern "C" void nvgl_device_flush_resource(NVGLDeviceRec *dev, uint32_t resource_id) {
    if (!dev || resource_id == 0 || __atomic_load_n(&dev->active_ctx_count, __ATOMIC_ACQUIRE) == 0u) return;
    NVGLContextRec *to_flush[32];
    int n = 0;
    pthread_mutex_lock(&dev->ctx_lock);
    for (int i = 0; i < 32; ++i) {
        NVGLContextRec *c = dev->active_ctxs[i];
        if (c && nvgl_context_batch_uses_resource(c, resource_id)) {
            to_flush[n++] = c;
        }
    }
    pthread_mutex_unlock(&dev->ctx_lock);
    for (int i = 0; i < n; ++i) {
        nvgl_context_flush_batch(to_flush[i]);
    }
}

static bool batch_ensure_started(NVGLContextRec *ctx) {
    if (ctx->batch_active) {
        return true;
    }
    if (!nvgl_context_ensure_channel_init(ctx)) {
        return false;
    }
    // Wait ONLY for the slot we are about to reuse (from NVGL_FRAME_SLOTS frames ago)
    nvgl_context_reclaim_slot(ctx, ctx->cur_slot);

    size_t pb_base = slot_push_base(ctx);
    nvmtl_push_init(&ctx->batch_pb,
                    (uint32_t *)((uint8_t *)ctx->push_buf.cpu_ptr + pb_base),
                    NVGL_PUSH_SLOT_SIZE / sizeof(uint32_t),
                    ctx->push_buf.gpu_va + pb_base);
    uint32_t cur_sgen = __atomic_load_n(&ctx->dev->gl_shader_gen, __ATOMIC_ACQUIRE);
    bool need_icache = (ctx->last_shader_gen != cur_sgen);
    bool need_tic = ctx->batch_need_tic_inval;
    bool need_tsc = ctx->batch_need_tsc_inval;
    if (!nvmtl_emit_cb_prologue(&ctx->dev->hw_info, &ctx->batch_pb, true, true, true, need_icache, need_tic, need_tsc)) {
        return false;
    }
    ctx->last_shader_gen = cur_sgen;
    ctx->batch_need_tic_inval = false;
    ctx->batch_need_tsc_inval = false;
    ctx->batch_ht_gen++;
    if (ctx->batch_ht_gen == 0u) {
        memset(ctx->batch_read_ht_gen, 0, sizeof(ctx->batch_read_ht_gen));
        memset(ctx->batch_write_ht_gen, 0, sizeof(ctx->batch_write_ht_gen));
        ctx->batch_ht_gen = 1u;
    }
    ctx->batch_active = true;
    ctx->batch_has_target = false;
    ctx->batch_state_valid = false;
    ctx->batch_fs_root_cb_valid = false;
    ctx->batch_pending_ce_barrier = false;
    ctx->batch_has_sysmem_read = false;
    ctx->batch_has_sysmem_write = false;
    ctx->batch_bound_tex_mask = 0u;
    ctx->batch_vs_ubo_mask = 0u;
    ctx->batch_fs_ubo_mask = 0u;
    ctx->batch_draw_count = 0;
    ctx->batch_cb0_off = slot_cb0_base(ctx);
    ctx->batch_uniform_off = slot_uniform_base(ctx);
    ctx->batch_scratch_off = slot_scratch_base(ctx);
    ctx->batch_read_count = 0;
    ctx->batch_write_count = 0;
    ctx->batch_dirty_write_count = 0;
    ctx->batch_vs_u_va = 0;
    ctx->batch_vs_u_off = 0;
    ctx->batch_vs_u_bytes = 0;
    ctx->batch_fs_u_va = 0;
    ctx->batch_fs_u_off = 0;
    ctx->batch_fs_u_bytes = 0;
    memset(ctx->batch_vs_ubo_va, 0, sizeof(ctx->batch_vs_ubo_va));
    memset(ctx->batch_vs_ubo_sz, 0, sizeof(ctx->batch_vs_ubo_sz));
    memset(ctx->batch_fs_ubo_va, 0, sizeof(ctx->batch_fs_ubo_va));
    memset(ctx->batch_fs_ubo_sz, 0, sizeof(ctx->batch_fs_ubo_sz));
    memset(ctx->batch_bound_tex, 0, sizeof(ctx->batch_bound_tex));
    memset(ctx->batch_bound_tex_rid, 0, sizeof(ctx->batch_bound_tex_rid));
    memset(ctx->batch_bound_tex_mip, 0, sizeof(ctx->batch_bound_tex_mip));
    memset(ctx->batch_bound_samp, 0, sizeof(ctx->batch_bound_samp));
    memset(ctx->batch_bound_samp_hash, 0, sizeof(ctx->batch_bound_samp_hash));
    memset(ctx->batch_stream_active, 0, sizeof(ctx->batch_stream_active));
    batch_add_read(ctx, &ctx->push_buf);
    batch_add_read(ctx, &ctx->tic_pool);
    batch_add_read(ctx, &ctx->tsc_pool);
    batch_add_read(ctx, &ctx->zero_page);
    batch_add_read(ctx, &ctx->draw_cb0);
    batch_add_read(ctx, &ctx->uniform_buf);
    batch_add_read(ctx, &ctx->scratch_vbo);
    batch_add_write(ctx, &ctx->slm_buf);
    return true;
}

static inline bool batch_needs_flush_for_draw(const NVGLContextRec *ctx) {
    if (!ctx->batch_active) return false;
    size_t max_dw = NVGL_PUSH_SLOT_SIZE / sizeof(uint32_t);
    size_t used_dw = nvmtl_push_dwords(&ctx->batch_pb);
    const size_t cb0_step = (NV_ROOT_CBUF_TOTAL_SIZE + 255u) & ~255ull;
    if (used_dw + 2048u > max_dw) return true;
    if (ctx->batch_cb0_off + 2u * cb0_step > slot_cb0_end(ctx)) return true;
    if (ctx->batch_uniform_off + 262144u > slot_uniform_end(ctx)) return true;
    if (ctx->batch_read_count + 48u >= 480u) return true;
    if (ctx->batch_write_count + 16u >= 480u) return true;
    return false;
}

// Hardware Copy Engine DMA upload into GDDR6 VRAM block-linear textures (pipelined inside ctx->batch_pb!)
extern "C" bool nvgl_batch_upload_vram_tex_subimage(NVGLContextRec *ctx,
                                                    NVGLTextureRec *tex,
                                                    uint32_t level,
                                                    uint32_t slice,
                                                    uint32_t x,
                                                    uint32_t y,
                                                    uint32_t z,
                                                    uint32_t w,
                                                    uint32_t h,
                                                    uint32_t d,
                                                    uint32_t bpp,
                                                    const void *src_bytes,
                                                    size_t src_row_bytes,
                                                    size_t src_img_bytes) {
    if (!tex || !tex->gpu_valid || !tex->sg || !tex->sg->dev || !src_bytes || w == 0 || h == 0 || d == 0) {
        return false;
    }
    NVGLDeviceRec *dev = tex->sg->dev;
    if (!ctx) {
        pthread_mutex_lock(&dev->ctx_lock);
        for (int i = 0; i < 32; ++i) {
            if (dev->active_ctxs[i] && dev->active_ctxs[i]->gpu_ready) {
                ctx = dev->active_ctxs[i];
                break;
            }
        }
        pthread_mutex_unlock(&dev->ctx_lock);
    }
    if (!ctx || !ctx->gpu_ready) {
        return false;
    }

    size_t tight_row = (size_t)w * bpp;
    size_t tight_img = tight_row * h;
    size_t total_bytes = tight_img * d;
    if (total_bytes == 0) return true;

    bool use_scratch = (total_bytes <= 2u * 1024u * 1024u);
    if (use_scratch &&
        (batch_needs_flush_for_draw(ctx) ||
         (ctx->batch_active && ctx->batch_scratch_off + total_bytes + 512u > slot_scratch_end(ctx)))) {
        nvgl_context_flush_batch_async(ctx);
    } else if (!use_scratch && (batch_needs_flush_for_draw(ctx) || ctx->batch_retired_count >= 500u)) {
        nvgl_context_flush_batch_async(ctx);
    }
    if (!batch_ensure_started(ctx)) {
        return false;
    }

    uint64_t stg_va = 0;
    uint8_t *stg_ptr = nullptr;
    NVGLBuffer temp_stg = {};
    if (use_scratch) {
        size_t off = (ctx->batch_scratch_off + 255u) & ~255ull;
        if (off + total_bytes <= slot_scratch_end(ctx)) {
            stg_va = ctx->scratch_vbo.gpu_va + off;
            stg_ptr = (uint8_t *)ctx->scratch_vbo.cpu_ptr + off;
            ctx->batch_scratch_off = (off + total_bytes + 255u) & ~255ull;
        }
    }
    if (!stg_ptr) {
        if (!nvgl_device_pool_alloc(dev, total_bytes, &temp_stg)) {
            return false;
        }
        stg_va = temp_stg.gpu_va;
        stg_ptr = (uint8_t *)temp_stg.cpu_ptr;
        batch_add_read(ctx, &temp_stg);
    }

    for (uint32_t sz = 0; sz < d; ++sz) {
        const uint8_t *si = (const uint8_t *)src_bytes + (size_t)sz * src_img_bytes;
        uint8_t *di = stg_ptr + (size_t)sz * tight_img;
        if (src_row_bytes == tight_row) {
            memcpy(di, si, tight_img);
        } else {
            for (uint32_t sy = 0; sy < h; ++sy) {
                memcpy(di + (size_t)sy * tight_row, si + (size_t)sy * src_row_bytes, tight_row);
            }
        }
    }

    NVMTLCopySurface cs_src = {};
    cs_src.is_buffer = true;
    cs_src.gpu_va = stg_va;
    cs_src.bpp = bpp;
    cs_src.row_stride_bytes = (uint32_t)tight_row;
    cs_src.image_stride_bytes = (uint32_t)tight_img;

    NVMTLCopySurface cs_dst = {};
    cs_dst.is_buffer = false;
    cs_dst.gpu_va = tex->gpu_buf.gpu_va;
    cs_dst.layout = &tex->layout;
    cs_dst.mip_level = level;
    bool is_array_tex = (tex->target_kind == 5u || tex->target_kind == 6u ||
                         tex->target_kind == 9u || tex->target_kind == 10u);
    cs_dst.slice = is_array_tex ? (slice + z) : slice;
    cs_dst.x = x;
    cs_dst.y = y;
    cs_dst.z = is_array_tex ? 0u : z;

    // Synchronize ONLY if earlier 3D draws in THIS active batch read/wrote this texture
    // (previous in-flight frames are already strictly serialized ahead of this batch in the FIFO!)
    if (ctx->batch_active &&
        (ht_contains(ctx->batch_read_ht_gen, ctx->batch_read_ht_rid, ctx->batch_ht_gen, tex->gpu_buf.resource_id) ||
         ht_contains(ctx->batch_write_ht_gen, ctx->batch_write_ht_rid, ctx->batch_ht_gen, tex->gpu_buf.resource_id))) {
        nvmtl_emit_barrier(&ctx->dev->hw_info, &ctx->batch_pb);
    }
    bool ok = nvmtl_emit_copy_texture(&ctx->dev->hw_info, &ctx->batch_pb, &cs_src, &cs_dst, w, h, d);
    ctx->batch_pending_ce_barrier = true;
    batch_add_write(ctx, &tex->gpu_buf);
    batch_mark_dirty_write(ctx, tex->gpu_buf.resource_id);
    ctx->batch_draw_count++;
    if (temp_stg.ioaccel_res) {
        if (ctx->batch_retired_count < 512u) {
            ctx->batch_retired_bufs[ctx->batch_retired_count++] = temp_stg;
        } else {
            nvgl_context_flush_batch(ctx);
            nvgl_device_pool_recycle(dev, temp_stg);
        }
    }
    return ok;
}

static NVGLContextRec *find_active_gpu_ctx(NVGLContextRec *ctx, NVGLDeviceRec *dev) {
    if (ctx && ctx->gpu_ready) return ctx;
    if (!dev) return nullptr;
    NVGLContextRec *found = nullptr;
    pthread_mutex_lock(&dev->ctx_lock);
    for (int i = 0; i < 32; ++i) {
        if (dev->active_ctxs[i] && dev->active_ctxs[i]->gpu_ready) {
            found = dev->active_ctxs[i];
            break;
        }
    }
    pthread_mutex_unlock(&dev->ctx_lock);
    return found;
}

// Pipelined GPU Copy Engine DMA for partial glBufferSubData / glFlushMappedBufferRange into
// large/in-use VBOs (e.g. Sodium 16-64MB chunk region buffers) with ZERO CPU region copy and ZERO GPU stall!
extern "C" bool nvgl_batch_upload_buffer_subdata(NVGLContextRec *ctx,
                                                 NVGLBufferRec *dst,
                                                 size_t dst_off,
                                                 const void *src_data,
                                                 size_t size) {
    if (!dst || !dst->gpu_valid || !dst->sg || !dst->sg->dev || !src_data || size == 0u ||
        dst_off + size > dst->capacity) {
        return false;
    }
    NVGLDeviceRec *dev = dst->sg->dev;
    ctx = find_active_gpu_ctx(ctx, dev);
    if (!ctx) return false;

    bool use_scratch = (size <= 4u * 1024u * 1024u);
    if (use_scratch &&
        (batch_needs_flush_for_draw(ctx) ||
         (ctx->batch_active && ctx->batch_scratch_off + size + 512u > slot_scratch_end(ctx)))) {
        nvgl_context_flush_batch_async(ctx);
    } else if (!use_scratch && (batch_needs_flush_for_draw(ctx) || ctx->batch_retired_count >= 500u)) {
        nvgl_context_flush_batch_async(ctx);
    }
    if (!batch_ensure_started(ctx)) {
        return false;
    }

    uint64_t stg_va = 0u;
    uint8_t *stg_ptr = nullptr;
    NVGLBuffer temp_stg = {};
    if (use_scratch) {
        size_t off = (ctx->batch_scratch_off + 255u) & ~255ull;
        if (off + size <= slot_scratch_end(ctx)) {
            stg_va = ctx->scratch_vbo.gpu_va + off;
            stg_ptr = (uint8_t *)ctx->scratch_vbo.cpu_ptr + off;
            ctx->batch_scratch_off = (off + size + 255u) & ~255ull;
        }
    }
    if (!stg_ptr) {
        if (!nvgl_device_pool_alloc(dev, size, &temp_stg)) {
            return false;
        }
        stg_va = temp_stg.gpu_va;
        stg_ptr = (uint8_t *)temp_stg.cpu_ptr;
        batch_add_read(ctx, &temp_stg);
    }

    memcpy(stg_ptr, src_data, size);

    // If earlier 3D draws in THIS active batch read/wrote dst, wait for 3D before CE overwrites dst.
    if (ctx->batch_active &&
        (ht_contains(ctx->batch_read_ht_gen, ctx->batch_read_ht_rid, ctx->batch_ht_gen, dst->gpu_buf.resource_id) ||
         ht_contains(ctx->batch_write_ht_gen, ctx->batch_write_ht_rid, ctx->batch_ht_gen, dst->gpu_buf.resource_id))) {
        nvmtl_emit_barrier(&dev->hw_info, &ctx->batch_pb);
    }
    bool ok = nvmtl_emit_copy_buffer(&dev->hw_info, &ctx->batch_pb, stg_va, dst->gpu_buf.gpu_va + dst_off, size);
    ctx->batch_pending_ce_barrier = true;
    dst->gpu_written = true;
    batch_add_write(ctx, &dst->gpu_buf);
    batch_mark_dirty_write(ctx, dst->gpu_buf.resource_id);
    ctx->batch_draw_count++;
    if (temp_stg.ioaccel_res) {
        if (ctx->batch_retired_count < 512u) {
            ctx->batch_retired_bufs[ctx->batch_retired_count++] = temp_stg;
        } else {
            nvgl_context_flush_batch(ctx);
            nvgl_device_pool_recycle(dev, temp_stg);
        }
    }
    return ok;
}

// Pipelined GPU-to-GPU Copy Engine DMA for glCopyBufferSubData (Sodium staging -> region VBO & region resize!)
extern "C" bool nvgl_batch_copy_buffer_subdata(NVGLContextRec *ctx,
                                               NVGLBufferRec *src,
                                               NVGLBufferRec *dst,
                                               size_t src_off,
                                               size_t dst_off,
                                               size_t size) {
    if (!src || !dst || !src->gpu_valid || !dst->gpu_valid || !dst->sg || !dst->sg->dev ||
        size == 0u || src_off + size > src->capacity || dst_off + size > dst->capacity) {
        return false;
    }
    // Forward overlapping self-copy (dst_off inside (src_off, src_off + size)) needs memmove semantics.
    if (src->gpu_buf.resource_id == dst->gpu_buf.resource_id &&
        dst_off > src_off && dst_off < src_off + size) {
        return false;
    }
    NVGLDeviceRec *dev = dst->sg->dev;
    ctx = find_active_gpu_ctx(ctx, dev);
    if (!ctx) return false;

    if (batch_needs_flush_for_draw(ctx)) {
        nvgl_context_flush_batch_async(ctx);
    }
    if (!batch_ensure_started(ctx)) {
        return false;
    }

    // If earlier Copy Engine DMA in this batch wrote src, drain CE before reading src.
    if (ctx->batch_pending_ce_barrier && batch_has_dirty_write(ctx, src->gpu_buf.resource_id)) {
        nvmtl_emit_copy_barrier(&dev->hw_info, &ctx->batch_pb);
    }
    // If earlier 3D draws in THIS active batch read dst, wait for 3D before CE overwrites dst.
    if (ctx->batch_active &&
        ht_contains(ctx->batch_read_ht_gen, ctx->batch_read_ht_rid, ctx->batch_ht_gen, dst->gpu_buf.resource_id)) {
        nvmtl_emit_barrier(&dev->hw_info, &ctx->batch_pb);
    }
    bool ok = nvmtl_emit_copy_buffer(&dev->hw_info,
                                     &ctx->batch_pb,
                                     src->gpu_buf.gpu_va + src_off,
                                     dst->gpu_buf.gpu_va + dst_off,
                                     size);
    ctx->batch_pending_ce_barrier = true;
    dst->gpu_written = true;
    batch_add_read(ctx, &src->gpu_buf);
    batch_add_write(ctx, &dst->gpu_buf);
    batch_mark_dirty_write(ctx, dst->gpu_buf.resource_id);
    ctx->batch_draw_count++;
    return ok;
}

extern "C" bool nvgl_download_vram_buffer(NVGLContextRec *ctx,
                                          NVGLBufferRec *src,
                                          void *dst_ptr,
                                          size_t size) {
    if (!src || !src->gpu_valid || !src->sg || !src->sg->dev || !dst_ptr || size == 0u || size > src->capacity) {
        return false;
    }
    NVGLDeviceRec *dev = src->sg->dev;
    ctx = find_active_gpu_ctx(ctx, dev);
    if (!ctx) return false;
    nvgl_device_flush_resource(dev, src->gpu_buf.resource_id);
    if (!nvgl_context_ensure_channel_init(ctx)) {
        return false;
    }
    nvgl_context_flush_batch(ctx);

    NVGLBuffer stg = {};
    if (!nvgl_device_pool_alloc(dev, size, &stg)) {
        return false;
    }
    NVMTLPushBuf pb = {};
    nvmtl_push_init(&pb,
                    (uint32_t *)ctx->push_buf.cpu_ptr,
                    NVGL_PUSH_SLOT_SIZE / sizeof(uint32_t),
                    ctx->push_buf.gpu_va);
    bool ok = false;
    if (nvmtl_emit_copy_buffer(&dev->hw_info, &pb, src->gpu_buf.gpu_va, stg.gpu_va, size) &&
        nvmtl_emit_copy_barrier(&dev->hw_info, &pb)) {
        NVMTLGpfifoWireEntry entry = {};
        entry.gpu_va = ctx->push_buf.gpu_va;
        entry.dword_count = (uint32_t)nvmtl_push_dwords(&pb);
        entry.flags = NVMTL_GPFIFO_FLAG_SYNC;
        const NVGLBuffer *reads[] = {&ctx->push_buf, &src->gpu_buf};
        const NVGLBuffer *writes[] = {&stg};
        if (nvgl_queue_submit_and_wait(ctx->queue, &entry, 1u, reads, 2u, writes, 1u,
                                       NVMTL_SUBMIT_FLAG_SYSMEM_READ | NVMTL_SUBMIT_FLAG_SYSMEM_WRITE)) {
            memcpy(dst_ptr, stg.cpu_ptr, size);
            ok = true;
        }
    }
    nvgl_device_pool_recycle(dev, stg);
    return ok;
}

extern "C" bool nvgl_download_vram_tex_level(NVGLContextRec *ctx,
                                             NVGLTextureRec *tex,
                                             uint32_t level,
                                             uint32_t slice,
                                             void *dst_bytes,
                                             size_t dst_row_bytes,
                                             size_t dst_img_bytes) {
    (void)dst_img_bytes;
    if (!tex || !tex->gpu_valid || !tex->sg || !tex->sg->dev || !dst_bytes) {
        return false;
    }
    NVGLDeviceRec *dev = tex->sg->dev;
    if (!ctx) {
        pthread_mutex_lock(&dev->ctx_lock);
        for (int i = 0; i < 32; ++i) {
            if (dev->active_ctxs[i] && dev->active_ctxs[i]->gpu_ready) {
                ctx = dev->active_ctxs[i];
                break;
            }
        }
        pthread_mutex_unlock(&dev->ctx_lock);
    }
    if (!ctx || !ctx->gpu_ready) {
        return false;
    }
    nvgl_device_flush_resource(dev, tex->gpu_buf.resource_id);
    if (!nvgl_context_ensure_channel_init(ctx)) {
        return false;
    }
    NVMTLFormatInfo fi = {};
    if (!nvmtl_format_lookup(tex->mtl_pixel_format, &fi)) {
        return false;
    }
    uint32_t mw = std::max(1u, tex->width >> level);
    uint32_t mh = std::max(1u, tex->height >> level);
    uint32_t bpp = fi.block_bytes ? fi.block_bytes : 4u;
    size_t tight_row = (size_t)mw * bpp;

    NVMTLTextureDesc ltd = {};
    ltd.mtl_pixel_format = tex->mtl_pixel_format;
    ltd.dim = NVMTL_TEX_DIM_2D;
    ltd.width = mw;
    ltd.height = mh;
    ltd.depth = 1u;
    ltd.array_len = 1u;
    ltd.mip_levels = 1u;
    ltd.sample_count = 1u;
    ltd.linear = true;
    NVMTLTextureLayout lin_layout = {};
    if (!nvmtl_texture_layout_init(&dev->hw_info, &ltd, &lin_layout)) {
        return false;
    }
    size_t lin_bytes = (size_t)lin_layout.size_bytes;
    if (lin_bytes < 4096u) lin_bytes = 4096u;
    NVGLBuffer stg = {};
    if (!nvgl_device_pool_alloc(dev, lin_bytes, &stg)) {
        return false;
    }
    NVMTLCopySurface cs_src = {};
    cs_src.is_buffer = false;
    cs_src.gpu_va = tex->gpu_buf.gpu_va;
    cs_src.layout = &tex->layout;
    cs_src.mip_level = level;
    cs_src.slice = slice;

    NVMTLCopySurface cs_dst = {};
    cs_dst.is_buffer = false;
    cs_dst.gpu_va = stg.gpu_va;
    cs_dst.layout = &lin_layout;

    NVMTLPushBuf pb = {};
    nvmtl_push_init(&pb,
                    (uint32_t *)ctx->push_buf.cpu_ptr,
                    ctx->push_buf.size / sizeof(uint32_t),
                    ctx->push_buf.gpu_va);
    bool ok = false;
    if (nvmtl_emit_copy_texture(&dev->hw_info, &pb, &cs_src, &cs_dst, mw, mh, 1u) &&
        nvmtl_emit_copy_barrier(&dev->hw_info, &pb)) {
        NVMTLGpfifoWireEntry entry = {};
        entry.gpu_va = ctx->push_buf.gpu_va;
        entry.dword_count = (uint32_t)nvmtl_push_dwords(&pb);
        entry.flags = NVMTL_GPFIFO_FLAG_SYNC;
        const NVGLBuffer *reads[] = {&ctx->push_buf, &tex->gpu_buf};
        const NVGLBuffer *writes[] = {&stg};
        if (nvgl_queue_submit_and_wait(ctx->queue, &entry, 1u, reads, 2u, writes, 1u,
                                       NVMTL_SUBMIT_FLAG_SYSMEM_READ | NVMTL_SUBMIT_FLAG_SYSMEM_WRITE)) {
            uint32_t src_stride = lin_layout.levels[0].row_stride_bytes;
            if (src_stride == 0) src_stride = (uint32_t)tight_row;
            const uint8_t *sp = (const uint8_t *)stg.cpu_ptr;
            uint8_t *dp = (uint8_t *)dst_bytes;
            for (uint32_t y = 0; y < mh; ++y) {
                memcpy(dp + (size_t)y * dst_row_bytes, sp + (size_t)y * src_stride, tight_row);
            }
            ok = true;
        }
    }
    nvgl_device_pool_recycle(dev, stg);
    return ok;
}

// Append final present Copy Engine blit (VRAM render_color_buf -> linear WindowServer IOSurface)
// directly onto the end of ctx->batch_pb so the entire frame submits in ONE kernel round-trip!
extern "C" bool nvgl_batch_append_present_copy(NVGLContextRec *ctx,
                                               const NVGLBuffer *src_buf,
                                               const NVMTLTextureLayout *src_layout,
                                               const NVGLBuffer *dst_buf,
                                               const NVMTLTextureLayout *dst_layout,
                                               uint32_t w,
                                               uint32_t h) {
    if (!ctx || !src_buf || !src_layout || !dst_buf || !dst_layout || w == 0 || h == 0) {
        return false;
    }
    if (ctx->batch_active && batch_needs_flush_for_draw(ctx)) {
        nvgl_context_flush_batch_async(ctx);
    }
    if (!batch_ensure_started(ctx)) {
        return false;
    }
    NVMTLCopySurface cs_src = {};
    cs_src.is_buffer = false;
    cs_src.gpu_va = src_buf->gpu_va;
    cs_src.layout = src_layout;

    NVMTLCopySurface cs_dst = {};
    cs_dst.is_buffer = false;
    cs_dst.gpu_va = dst_buf->gpu_va;
    cs_dst.layout = dst_layout;

    nvmtl_emit_barrier(&ctx->dev->hw_info, &ctx->batch_pb);
    bool enc = nvmtl_emit_copy_texture(&ctx->dev->hw_info, &ctx->batch_pb, &cs_src, &cs_dst, w, h, 1u) &&
               nvmtl_emit_copy_barrier(&ctx->dev->hw_info, &ctx->batch_pb);
    batch_add_read(ctx, src_buf);
    batch_add_write(ctx, dst_buf);
    ctx->batch_draw_count++;
    return enc && (ctx->drawable.double_buffered ? nvgl_context_flush_batch_async(ctx)
                                                 : nvgl_context_flush_batch(ctx));
}

// ============================================================================
// Hardware Clear (gldClearFramebufferData + gldClear dispatch)
// ============================================================================

extern "C" NVGL_EXPORT int gldClearFramebufferData(void *ctx_raw, uint32_t mask, const void *clear_values) {
    NVGLContextRec *ctx = (NVGLContextRec *)ctx_raw;
    if (!ctx || !ctx->gpu_ready || mask == 0) {
        return NVGL_CGL_NO_ERROR;
    }

    NVGLResolvedTarget tgt = {};
    if (!nvgl_resolve_draw_target(ctx, &tgt)) {
        return NVGL_CGL_NO_ERROR;
    }
    if (batch_needs_flush_for_draw(ctx)) {
        nvgl_context_flush_batch_async(ctx);
    }
    if (!batch_ensure_started(ctx)) {
        return NVGL_CGL_NO_ERROR;
    }

    float cc[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    float clear_depth = 1.0f;
    uint8_t clear_stencil = 0;

    if (clear_values) {
        cc[0] = rd_f32(clear_values, 0x00);
        cc[1] = rd_f32(clear_values, 0x04);
        cc[2] = rd_f32(clear_values, 0x08);
        cc[3] = rd_f32(clear_values, 0x0c);
        clear_depth = rd_f32(clear_values, 0x10);
        clear_stencil = (uint8_t)(rd_i32(clear_values, 0x14) & 0xff);
    }

    NVMTLRenderPassDesc rp = {};
    rp.render_width = tgt.width;
    rp.render_height = tgt.height;
    rp.layer_count = 1;
    rp.sample_count = 1;
    rp.color_count = tgt.color_count;

    // Respect GL_SCISSOR_TEST on glClear (critical for WebRender / Firefox partial tile clears!)
    if (ctx->gl_state && (rd_u32(ctx->gl_state, 0x3e88) & 1u)) {
        int32_t sx = rd_i32(ctx->gl_state, 0x3d88);
        int32_t sy = rd_i32(ctx->gl_state, 0x3d8c);
        int32_t sw = rd_i32(ctx->gl_state, 0x3d90);
        int32_t sh = rd_i32(ctx->gl_state, 0x3d94);
        if (sw <= 0 || sh <= 0) {
            return NVGL_CGL_NO_ERROR;
        }
        int32_t y_top = tgt.is_default_window ? ((int32_t)tgt.height - (sy + sh)) : sy;
        if (sx < 0) { sw += sx; sx = 0; }
        if (y_top < 0) { sh += y_top; y_top = 0; }
        if (sx + sw > (int32_t)tgt.width) sw = (int32_t)tgt.width - sx;
        if (y_top + sh > (int32_t)tgt.height) sh = (int32_t)tgt.height - y_top;
        if (sw <= 0 || sh <= 0) {
            return NVGL_CGL_NO_ERROR;
        }
        rp.use_clear_rect = true;
        rp.clear_x = (uint32_t)sx;
        rp.clear_y = (uint32_t)y_top;
        rp.clear_width = (uint32_t)sw;
        rp.clear_height = (uint32_t)sh;
    }

    for (uint32_t i = 0; i < tgt.color_count && i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        if (!tgt.color_buf[i] || !tgt.color_layout[i]) continue;
        rp.color[i].enabled = true;
        rp.color[i].layout = tgt.color_layout[i];
        rp.color[i].gpu_va = tgt.color_buf[i]->gpu_va;
        rp.color[i].mip_level = tgt.color_mip[i];
        rp.color[i].base_slice = tgt.color_slice[i];
        rp.color[i].slice_count = 1;
        if (mask & (1u << i)) {
            rp.color[i].load_action = NVMTL_LOAD_CLEAR;
            rp.color[i].clear_color[0] = cc[0];
            rp.color[i].clear_color[1] = cc[1];
            rp.color[i].clear_color[2] = cc[2];
            rp.color[i].clear_color[3] = cc[3];
        } else {
            rp.color[i].load_action = NVMTL_LOAD_LOAD;
        }
        batch_add_write(ctx, tgt.color_buf[i]);
        batch_mark_dirty_write(ctx, tgt.color_buf[i]->resource_id);
    }

    if (tgt.ds_buf && tgt.ds_layout && (tgt.has_depth || tgt.has_stencil)) {
        rp.depth_stencil.has_depth = tgt.has_depth;
        rp.depth_stencil.has_stencil = tgt.has_stencil;
        rp.depth_stencil.layout = tgt.ds_layout;
        rp.depth_stencil.gpu_va = tgt.ds_buf->gpu_va;
        rp.depth_stencil.mip_level = tgt.ds_mip;
        rp.depth_stencil.base_slice = tgt.ds_slice;
        rp.depth_stencil.slice_count = 1;
        rp.depth_stencil.depth_load_action = (mask & 0x100u) ? NVMTL_LOAD_CLEAR : NVMTL_LOAD_LOAD;
        rp.depth_stencil.stencil_load_action = (mask & 0x200u) ? NVMTL_LOAD_CLEAR : NVMTL_LOAD_LOAD;
        rp.depth_stencil.clear_depth = clear_depth;
        rp.depth_stencil.clear_stencil = clear_stencil;
        batch_add_write(ctx, tgt.ds_buf);
        batch_mark_dirty_write(ctx, tgt.ds_buf->resource_id);
    }

    bool ok = true;
    if (ctx->batch_has_target) {
        ok = ok && nvmtl_emit_barrier(&ctx->dev->hw_info, &ctx->batch_pb);
    }
    ok = ok && nvmtl_emit_render_pass_begin(&ctx->dev->hw_info, &ctx->batch_pb, &rp);
    if (ok) {
        ctx->batch_has_target = true;
        for (uint32_t i = 0; i < tgt.color_count && i < NVMTL_MAX_COLOR_TARGETS; ++i) {
            ctx->batch_color_va[i] = tgt.color_buf[i] ? tgt.color_buf[i]->gpu_va : 0u;
            ctx->batch_color_mip[i] = tgt.color_mip[i];
            ctx->batch_color_slice[i] = tgt.color_slice[i];
        }
        ctx->batch_ds_va = tgt.ds_buf ? tgt.ds_buf->gpu_va : 0u;
        ctx->batch_ds_mip = tgt.ds_mip;
        ctx->batch_ds_slice = tgt.ds_slice;
        ctx->batch_width = tgt.width;
        ctx->batch_height = tgt.height;
        ctx->batch_color_count = tgt.color_count;
        ctx->batch_draw_count++;
    }

    NVGL_LOG("gldClearFramebufferData(mask=0x%x rgba=(%.2f,%.2f,%.2f,%.2f) d=%.2f target=%ux%u win=%d) ok=%d",
             mask,
             cc[0],
             cc[1],
             cc[2],
             cc[3],
             clear_depth,
             tgt.width,
             tgt.height,
             tgt.is_default_window ? 1 : 0,
             ok ? 1 : 0);
    return NVGL_CGL_NO_ERROR;
}

extern "C" void nvgl_clear_dispatch(NVGLContextRec *ctx, uint32_t gl_mask) {
    if (!ctx) return;
    // Map GL_COLOR_BUFFER_BIT / GL_DEPTH_BUFFER_BIT / GL_STENCIL_BUFFER_BIT to gldClearFramebufferData mask
    uint32_t gld_mask = 0;
    if (gl_mask & GL_COLOR_BUFFER_BIT) gld_mask |= 0x0ffu;
    if (gl_mask & GL_DEPTH_BUFFER_BIT) gld_mask |= 0x100u;
    if (gl_mask & GL_STENCIL_BUFFER_BIT) gld_mask |= 0x200u;
    if (gld_mask == 0) return;

    // Default clear values if called through dispatch directly
    struct {
        float color[4];
        float depth;
        int32_t stencil;
        int32_t is_int;
    } cv = {{0.0f, 0.0f, 0.0f, 1.0f}, 1.0f, 0, 0};

    // GLEngine stores glClearColor / glClearDepth / glClearStencil in GLDStateRec
    if (ctx->gl_state) {
        // Fallback: GLEngine normally calls gldClearFramebufferData directly for glClear
        (void)ctx->gl_state;
    }
    gldClearFramebufferData(ctx, gld_mask, &cv);
}

// ============================================================================
// Hardware 3D Draw (gldRenderVertexArray)
// ============================================================================

static NVGLPipelineProgramRec *resolve_stage_pipeline(NVGLContextRec *ctx, int stage_idx) {
    if (!ctx || !ctx->gl_plugin_state) return nullptr;
    // stage_programs[5] at plugin_state + 0x448 (0=VS, 4=FS)
    NVGLProgramRec *prog = (NVGLProgramRec *)rd_ptr(ctx->gl_plugin_state, 0x448u + (size_t)stage_idx * 8u);
    if (prog && prog->gl_stages) {
        NVGLPipelineProgramRec *pp = prog->gl_stages[stage_idx];
        if (pp) return pp;
    }
    // Fixed-function fallback (GL 2.1): +0x400 = fixed_vs, +0x420 = fixed_fs
    if (stage_idx == 0) {
        return (NVGLPipelineProgramRec *)rd_ptr(ctx->gl_plugin_state, 0x400u);
    }
    if (stage_idx == 4) {
        return (NVGLPipelineProgramRec *)rd_ptr(ctx->gl_plugin_state, 0x420u);
    }
    return nullptr;
}

static NVGLProgramRec *resolve_stage_program(NVGLContextRec *ctx, int stage_idx) {
    if (!ctx || !ctx->gl_plugin_state) return nullptr;
    return (NVGLProgramRec *)rd_ptr(ctx->gl_plugin_state, 0x448u + (size_t)stage_idx * 8u);
}

static int nvgl_draw_core(NVGLContextRec *ctx,
                          uint32_t flags,
                          uint32_t mode,
                          int32_t first,
                          int32_t count,
                          uint32_t index_type,
                          const void *indices,
                          int32_t instance_count,
                          const void *indirect,
                          bool use_prim_buf) {
    NVGL_LOG("enter %s(ctx=%p flags=0x%x mode=0x%x first=%d count=%d idx_type=0x%x inst=%d indirect=%p)",
             use_prim_buf ? "gldEndPrimitiveBuffer" : "gldRenderVertexArray",
             (void *)ctx, flags, mode, first, count, index_type, instance_count, indirect);
    if (!ctx || !ctx->gpu_ready || !ctx->gl_state || !ctx->gl_plugin_state) {
        return 1;
    }

    uint32_t base_instance = 0u;
    if (!use_prim_buf && (flags & 0x8000u) != 0u) {
        // glDrawArraysIndirect / glDrawElementsIndirect:
        // Bound GL_DRAW_INDIRECT_BUFFER is stored at GLDPluginStateRec + 0xb90.
        NVGLBufferRec *ind_buf = (NVGLBufferRec *)rd_ptr(ctx->gl_plugin_state, 0xb90u);
        if (!ind_buf) {
            return 1;
        }
        nvgl_buffer_ensure_loaded(ind_buf);
        if (!ind_buf->gpu_valid || !ind_buf->gpu_buf.cpu_ptr) {
            return 1;
        }
        if (nvgl_context_batch_uses_resource(ctx, ind_buf->gpu_buf.resource_id)) {
            nvgl_context_flush_batch(ctx);
        }
        uintptr_t ind_off = (uintptr_t)indirect;
        if (ind_buf->gl_state) {
            uintptr_t sbase = (uintptr_t)rd_ptr(ind_buf->gl_state, 0x00);
            if (sbase != 0 && ind_off >= sbase && ind_off < sbase + ind_buf->capacity) {
                ind_off -= sbase;
            }
        }
        bool ind_indexed = ((flags & 1u) != 0u) ||
                           (index_type == GL_UNSIGNED_BYTE || index_type == GL_UNSIGNED_SHORT ||
                            index_type == GL_UNSIGNED_INT);
        if (ind_indexed) {
            if (ind_off + 20u > ind_buf->capacity) return 1;
            uint32_t cmd[5];
            memcpy(cmd, (const uint8_t *)ind_buf->gpu_buf.cpu_ptr + ind_off, sizeof(cmd));
            count = (int32_t)cmd[0];
            instance_count = (int32_t)cmd[1];
            uint32_t elem_sz = (index_type == GL_UNSIGNED_BYTE) ? 1u : (index_type == GL_UNSIGNED_SHORT ? 2u : 4u);
            indices = (const void *)((uintptr_t)cmd[2] * elem_sz);
            first = (int32_t)cmd[3];
            base_instance = cmd[4];
        } else {
            if (ind_off + 16u > ind_buf->capacity) return 1;
            uint32_t cmd[4];
            memcpy(cmd, (const uint8_t *)ind_buf->gpu_buf.cpu_ptr + ind_off, sizeof(cmd));
            count = (int32_t)cmd[0];
            instance_count = (int32_t)cmd[1];
            first = (int32_t)cmd[2];
            base_instance = cmd[3];
        }
        if (count <= 0 || instance_count <= 0) {
            return 1;
        }
    }

    if (count <= 0) {
        return 1;
    }
    if (instance_count <= 0) {
        instance_count = 1;
    }
    // Check GL_RASTERIZER_DISCARD
    if (rd_u8(ctx->gl_state, 0x4978) != 0) {
        return 1;
    }

    NVGLResolvedTarget tgt = {};
    if (!nvgl_resolve_draw_target(ctx, &tgt)) {
        return 1;
    }

    // 1. Resolve and compile VS & FS PPStream -> Turing+ SASS + 128B SPH
    NVGLPipelineProgramRec *vs_pp = resolve_stage_pipeline(ctx, 0);
    NVGLPipelineProgramRec *fs_pp = resolve_stage_pipeline(ctx, 4);
    NVGL_LOG("  stage pipelines: vs_pp=%p fs_pp=%p", (void *)vs_pp, (void *)fs_pp);
    if (!vs_pp || !fs_pp) {
        NVGL_LOG("Draw skipped: missing VS(%p) or FS(%p)", (void *)vs_pp, (void *)fs_pp);
        return 1;
    }
    if (!nvgl_pipeline_ensure_compiled(vs_pp, ctx->dev, NVPP_STAGE_VERTEX) ||
        !nvgl_pipeline_ensure_compiled(fs_pp, ctx->dev, NVPP_STAGE_FRAGMENT)) {
        NVGL_LOG("Draw skipped: shader compilation failed (VS=%p FS=%p)", (void *)vs_pp, (void *)fs_pp);
        return 1;
    }

    // Ensure SLM is large enough BEFORE opening/appending to the current batch so an SLM growth flush
    // never discards this draw's staged uniforms, TIC/TSC descriptors, or resource list entries.
    uint32_t need_slm = 0u;
    if (vs_pp->compiled_shader && vs_pp->compiled_shader->slm_size > need_slm) {
        need_slm = vs_pp->compiled_shader->slm_size;
    }
    if (fs_pp->compiled_shader && fs_pp->compiled_shader->slm_size > need_slm) {
        need_slm = fs_pp->compiled_shader->slm_size;
    }
    bool emit_slm = false;
    nvgl_context_ensure_slm(ctx, need_slm, &emit_slm);

    // Flush batch asynchronously if staging pools or pushbuffer are nearing capacity (only when not mid-prim-buf)
    if (!use_prim_buf) {
        ctx_ensure_tic_tsc_capacity(ctx, 18u, 18u);
        if (batch_needs_flush_for_draw(ctx) ||
            (ctx->batch_active && ctx->batch_scratch_off + 512u * 1024u > slot_scratch_end(ctx))) {
            nvgl_context_flush_batch_async(ctx);
        }
    }
    if (!batch_ensure_started(ctx)) {
        return 1;
    }

    batch_add_read(ctx, &vs_pp->code_buf);
    batch_add_read(ctx, &fs_pp->code_buf);

    // 2. Render Pass (LOAD existing color & depth/stencil)
    NVMTLRenderPassDesc rp = {};
    rp.render_width = tgt.width;
    rp.render_height = tgt.height;
    rp.layer_count = 1;
    rp.sample_count = 1;
    rp.color_count = tgt.color_count;

    for (uint32_t i = 0; i < tgt.color_count && i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        if (!tgt.color_buf[i] || !tgt.color_layout[i]) continue;
        rp.color[i].enabled = true;
        rp.color[i].layout = tgt.color_layout[i];
        rp.color[i].gpu_va = tgt.color_buf[i]->gpu_va;
        rp.color[i].mip_level = tgt.color_mip[i];
        rp.color[i].base_slice = tgt.color_slice[i];
        rp.color[i].slice_count = 1;
        rp.color[i].load_action = NVMTL_LOAD_LOAD;
        batch_add_write(ctx, tgt.color_buf[i]);
        batch_mark_dirty_write(ctx, tgt.color_buf[i]->resource_id);
    }
    if (tgt.ds_buf && tgt.ds_layout && (tgt.has_depth || tgt.has_stencil)) {
        rp.depth_stencil.has_depth = tgt.has_depth;
        rp.depth_stencil.has_stencil = tgt.has_stencil;
        rp.depth_stencil.layout = tgt.ds_layout;
        rp.depth_stencil.gpu_va = tgt.ds_buf->gpu_va;
        rp.depth_stencil.mip_level = tgt.ds_mip;
        rp.depth_stencil.base_slice = tgt.ds_slice;
        rp.depth_stencil.slice_count = 1;
        rp.depth_stencil.depth_load_action = NVMTL_LOAD_LOAD;
        rp.depth_stencil.stencil_load_action = NVMTL_LOAD_LOAD;
        batch_add_write(ctx, tgt.ds_buf);
        batch_mark_dirty_write(ctx, tgt.ds_buf->resource_id);
    }

    // 3. Pipeline state (Shaders, Blend, Color Write Mask, Vertex Attributes)
    NVMTLRenderPipelineHW pipe = {};
    pipe.rasterization_enabled = true;
    pipe.opengl_mode = true;
    pipe.point_coord_lower_left = false;
    pipe.sample_count = 1;
    pipe.color_count = tgt.color_count;

    pipe.vertex_shader.enabled = true;
    pipe.vertex_shader.hdr_gpu_va = vs_pp->sph_gpu_va;
    pipe.vertex_shader.rodata_gpu_va = vs_pp->rodata_gpu_va;
    pipe.vertex_shader.total_size = vs_pp->total_code_size;
    pipe.vertex_shader.num_gprs = (uint8_t)std::min(vs_pp->num_gprs, 255u);

    pipe.fragment_shader.enabled = true;
    pipe.fragment_shader.hdr_gpu_va = fs_pp->sph_gpu_va;
    pipe.fragment_shader.rodata_gpu_va = fs_pp->rodata_gpu_va;
    pipe.fragment_shader.total_size = fs_pp->total_code_size;
    pipe.fragment_shader.num_gprs = (uint8_t)std::min(fs_pp->num_gprs, 255u);
    pipe.fragment_shader.writes_depth = fs_pp->writes_depth;

    // Blend + Color Write Mask from GLDStateRec (only active color attachments; skip blend factors when disabled)
    uint8_t blend_en_mask = rd_u8(ctx->gl_state, 0x3bd0);
    uint8_t cm_r = rd_u8(ctx->gl_state, 0x3ca8);
    uint8_t cm_g = rd_u8(ctx->gl_state, 0x3ca9);
    uint8_t cm_b = rd_u8(ctx->gl_state, 0x3caa);
    uint8_t cm_a = rd_u8(ctx->gl_state, 0x3cab);
    uint32_t blend_count = std::min<uint32_t>(tgt.color_count, NVMTL_MAX_COLOR_TARGETS);
    for (uint32_t i = 0; i < blend_count; ++i) {
        uint8_t wmask = 0;
        if (cm_r & (1u << i)) wmask |= 0x1u;
        if (cm_g & (1u << i)) wmask |= 0x2u;
        if (cm_b & (1u << i)) wmask |= 0x4u;
        if (cm_a & (1u << i)) wmask |= 0x8u;
        pipe.blend[i].write_mask = wmask;
        bool b_en = (blend_en_mask & (1u << i)) != 0;
        pipe.blend[i].blend_enable = b_en;
        if (b_en) {
            size_t boff = 0x3b60u + i * 0x0cu;
            pipe.blend[i].src_rgb = gl_to_blend_factor(rd_u16(ctx->gl_state, boff + 0x00));
            pipe.blend[i].dst_rgb = gl_to_blend_factor(rd_u16(ctx->gl_state, boff + 0x02));
            pipe.blend[i].src_alpha = gl_to_blend_factor(rd_u16(ctx->gl_state, boff + 0x04));
            pipe.blend[i].dst_alpha = gl_to_blend_factor(rd_u16(ctx->gl_state, boff + 0x06));
            pipe.blend[i].rgb_op = gl_to_blend_op(rd_u16(ctx->gl_state, boff + 0x08));
            pipe.blend[i].alpha_op = gl_to_blend_op(rd_u16(ctx->gl_state, boff + 0x0a));
        }
    }

    // 4. Vertex Array Object (VAO) -> vertex attributes + streams + VBOs
    struct StreamBind {
        bool active;
        uint64_t gpu_va;
        uint64_t size;
        uint32_t stride;
        bool per_instance;
        uint32_t divisor;
    };
    StreamBind streams[NVMTL_MAX_VERTEX_STREAMS] = {};
    size_t scratch_cursor = ctx->batch_scratch_off;
    size_t scratch_limit = slot_scratch_end(ctx);
    auto alloc_scratch = [&](size_t bytes, size_t align, uint64_t *out_va) -> void * {
        size_t aligned = (scratch_cursor + align - 1u) & ~(align - 1u);
        if (aligned + bytes > scratch_limit) {
            return nullptr;
        }
        scratch_cursor = aligned + bytes;
        if (out_va) *out_va = ctx->scratch_vbo.gpu_va + aligned;
        return (uint8_t *)ctx->scratch_vbo.cpu_ptr + aligned;
    };

    NVGLVertexArrayRec *vao = (NVGLVertexArrayRec *)rd_ptr(ctx->gl_plugin_state, 0x470u);
    uint32_t max_attrib = 0;

    if (use_prim_buf) {
        // Vertices were packed into ctx->scratch_vbo at prim_buf_off by GLEngine's gleRunVertexSubmitImmediate.
        size_t prim_bytes = (size_t)count * (size_t)ctx->prim_stride_bytes;
        if (prim_bytes == 0 || ctx->prim_buf_off + prim_bytes > scratch_limit) {
            return 1;
        }
        scratch_cursor = (ctx->prim_buf_off + prim_bytes + 15u) & ~15ull;
        pipe.vertex_streams[0].enabled = true;
        pipe.vertex_streams[0].stride = ctx->prim_stride_bytes;
        pipe.vertex_streams[0].per_instance = false;
        pipe.vertex_streams[0].divisor = 0;
        streams[0].active = true;
        streams[0].gpu_va = ctx->scratch_vbo.gpu_va + ctx->prim_buf_off;
        streams[0].size = prim_bytes;
        streams[0].stride = ctx->prim_stride_bytes;
        streams[0].per_instance = false;
        streams[0].divisor = 0;
        for (uint32_t k = 0; k < ctx->prim_attrib_count && k < 31u; ++k) {
            uint32_t loc = ctx->prim_hw_loc[k];
            uint32_t comps = ctx->prim_comps[k];
            if (loc >= NVMTL_MAX_VERTEX_ATTRIBS || comps == 0 || comps > 4u) continue;
            pipe.vertex_attribs[loc].enabled = true;
            pipe.vertex_attribs[loc].buffer_index = 0u;
            pipe.vertex_attribs[loc].offset = ctx->prim_byte_off[k];
            pipe.vertex_attribs[loc].mtl_vertex_format = 27u + comps; // 28=Float, 29=Float2, 30=Float3, 31=Float4
            if (loc + 1u > max_attrib) max_attrib = loc + 1u;
        }
        if (max_attrib == 0) max_attrib = 1u;
    } else if (vao && vao->gl_state) {
        uint64_t enabled_mask = rd_u64(vao->gl_state, 0x300u);
        // Generic vertex attributes 0..15 live at VAO slots 16..31 (enabled bits 32..47);
        // Legacy fixed-function arrays live at slots 0..15 (enabled bits 16..31).
        uint32_t generic_bits = (uint32_t)(enabled_mask >> 32);
        uint32_t legacy_bits = (uint32_t)((enabled_mask >> 16) & 0xffffu);

        // Deduplicate inline scratch-ring staging when multiple attributes share the same small dynamic VBO
        NVGLBufferRec *staged_vbos[16] = {};
        uint64_t staged_vbo_va[16] = {};
        uint32_t staged_vbo_count = 0u;

        for (uint32_t a = 0; a < 16u && a < NVMTL_MAX_VERTEX_ATTRIBS; ++a) {
            uint32_t slot = 0;
            if (generic_bits & (1u << a)) {
                slot = 16u + a;
            } else if (legacy_bits & (1u << a)) {
                slot = a;
            } else {
                continue;
            }

            size_t aoff = (size_t)slot * 0x18u;
            uint64_t offset_or_ptr = rd_u64(vao->gl_state, aoff + 0x00);
            uint32_t divisor = rd_u32(vao->gl_state, aoff + 0x08);
            uint32_t stride = rd_u32(vao->gl_state, aoff + 0x10);
            uint16_t raw_type = rd_u16(vao->gl_state, aoff + 0x14);
            int8_t comp_size = rd_i8(vao->gl_state, aoff + 0x16);
            uint8_t normalized = rd_u8(vao->gl_state, aoff + 0x17);
            uint16_t gl_type = raw_type;
            // Apple GLEngine encodes GL_TRUE normalized flag in bit 13 (0x2000) of raw_type (e.g. 0x3401 = norm UBYTE)
            // and glVertexAttribIPointer integer flag in bit 14 (0x4000) of raw_type OR normalized == 2.
            bool is_integer = ((raw_type & 0x4000u) != 0u) || (normalized == 2u);
            if (is_integer) {
                normalized = 0u;
            } else if ((raw_type & 0x2000u) != 0u) {
                normalized = 1u;
            }
            if ((raw_type & 0x6000u) != 0u) {
                gl_type = (uint16_t)(raw_type & ~0x6000u);
            }

            if (comp_size <= 0) comp_size = 4;
            uint32_t elem_bytes = nvgl_gl_type_bytes(gl_type) * (uint32_t)comp_size;
            if (stride == 0) stride = elem_bytes;

            NVGLBufferRec *vbo = vao->gl_buffers ? (NVGLBufferRec *)rd_ptr(vao->gl_buffers, (size_t)slot * 8u) : nullptr;
            uint64_t stream_va = 0;
            uint64_t stream_sz = 0;
            uint32_t attr_offset = 0;

            if (vbo) {
                nvgl_buffer_ensure_loaded(vbo);
                if (!vbo->gpu_valid) continue;
                uint64_t voff = offset_or_ptr;
                if (vbo->gl_state) {
                    uint64_t sbase = (uint64_t)(uintptr_t)rd_ptr(vbo->gl_state, 0x00);
                    if (sbase != 0 && voff >= sbase && voff < sbase + vbo->capacity) {
                        voff -= sbase;
                    }
                }
                if (voff >= vbo->capacity) voff = 0;
                // Zero-allocation fast path for small dynamic VBOs (<= 64 KB, e.g. Minecraft BufferUploader UI/entity quads):
                // stage directly into ctx->scratch_vbo so the VBO resource is never added to batch_reads[] and subsequent
                // glBufferData/glBufferSubData calls require ZERO IOAccelResource allocations or GPU flushes!
                bool staged_inline = false;
                if (vbo->dynamic_writes >= 4u && vbo->size > 0 && vbo->size <= 65536u && vbo->gpu_buf.cpu_ptr != nullptr &&
                    voff < vbo->size) {
                    uint64_t base_va = 0u;
                    for (uint32_t sv_i = 0; sv_i < staged_vbo_count; ++sv_i) {
                        if (staged_vbos[sv_i] == vbo) {
                            base_va = staged_vbo_va[sv_i];
                            break;
                        }
                    }
                    if (base_va == 0u) {
                        void *dst_s = alloc_scratch(vbo->size, 16u, &base_va);
                        if (dst_s) {
                            memcpy(dst_s, vbo->gpu_buf.cpu_ptr, vbo->size);
                            if (staged_vbo_count < 16u) {
                                staged_vbos[staged_vbo_count] = vbo;
                                staged_vbo_va[staged_vbo_count] = base_va;
                                staged_vbo_count++;
                            }
                        }
                    }
                    if (base_va != 0u) {
                        stream_va = base_va + voff;
                        stream_sz = vbo->size - voff;
                        staged_inline = true;
                    }
                }
                if (!staged_inline) {
                    stream_va = vbo->gpu_buf.gpu_va + voff;
                    stream_sz = (voff < vbo->capacity) ? (vbo->capacity - voff) : vbo->capacity;
                    batch_add_read(ctx, &vbo->gpu_buf);
                }
                NVGL_LOG("  attrib[%u] slot=%u vbo=%p va=0x%llx voff=%llu stride=%u type=0x%x size=%d norm=%u",
                         a, slot, (void *)vbo, (unsigned long long)stream_va, (unsigned long long)voff,
                         stride, gl_type, (int)comp_size, (unsigned)normalized);
            } else if (offset_or_ptr != 0) {
                // Client-side vertex array pointer: stage into scratch_vbo
                uint32_t verts_needed = (uint32_t)(first + count);
                if (divisor > 0) {
                    verts_needed = (uint32_t)((instance_count + (int32_t)divisor - 1) / (int32_t)divisor);
                }
                if (verts_needed == 0) verts_needed = 1;
                size_t copy_bytes = (size_t)verts_needed * stride;
                uint64_t va = 0;
                void *dst = alloc_scratch(copy_bytes, 16u, &va);
                if (!dst) continue;
                memcpy(dst, (const void *)(uintptr_t)offset_or_ptr, copy_bytes);
                stream_va = va;
                stream_sz = copy_bytes;
            } else {
                continue;
            }

            pipe.vertex_attribs[a].enabled = true;
            pipe.vertex_attribs[a].buffer_index = a;
            pipe.vertex_attribs[a].offset = attr_offset;
            pipe.vertex_attribs[a].mtl_vertex_format = nvgl_gl_vertex_to_mtl_format(gl_type, comp_size, normalized, is_integer);

            pipe.vertex_streams[a].enabled = true;
            pipe.vertex_streams[a].stride = stride;
            pipe.vertex_streams[a].per_instance = (divisor > 0);
            pipe.vertex_streams[a].divisor = divisor;

            streams[a].active = true;
            streams[a].gpu_va = stream_va;
            streams[a].size = stream_sz;
            streams[a].stride = stride;
            streams[a].per_instance = (divisor > 0);
            streams[a].divisor = divisor;

            if (a + 1 > max_attrib) max_attrib = a + 1;
        }
    }
    pipe.num_vertex_attribs = max_attrib;

    // 5. Viewport & Scissor from GLDStateRec
    float half_w = rd_f32(ctx->gl_state, 0x1b20);
    float half_h = rd_f32(ctx->gl_state, 0x1b24);
    float cx = rd_f32(ctx->gl_state, 0x1b30);
    float cy = rd_f32(ctx->gl_state, 0x1b34);
    double zn = rd_f64(ctx->gl_state, 0x1b60);
    double zf = rd_f64(ctx->gl_state, 0x1b68);
    if (half_w <= 0.0f || half_h <= 0.0f) {
        half_w = 0.5f * (float)tgt.width;
        half_h = 0.5f * (float)tgt.height;
        cx = half_w;
        cy = half_h;
        zn = 0.0;
        zf = 1.0;
    }
    double vx = (double)cx - (double)half_w;
    double vy = (double)cy - (double)half_h;
    double vw = 2.0 * (double)half_w;
    double vh = 2.0 * (double)half_h;

    NVMTLViewport vp = {};
    vp.origin_x = vx;
    vp.width = vw;
    if (tgt.is_default_window) {
        // WindowServer IOSurface is top-left origin; nvmtl_emit_viewport applies sy = -0.5 * height
        vp.origin_y = (double)tgt.height - (vy + vh);
        vp.height = vh;
    } else {
        // Offscreen FBO: OpenGL bottom-left origin matches texture row 0 -> pass negative height so sy = +0.5 * vh
        vp.origin_y = vy + vh;
        vp.height = -vh;
    }
    // In nvmtl_emit_viewport(opengl_mode=true): znear = 0.5*(n+f), zfar = f
    vp.znear = 0.5 * (zn + zf);
    vp.zfar = zf;
    vp.opengl_mode = true;

    NVMTLScissorRect sc = {0, 0, tgt.width, tgt.height};
    uint32_t sc_en = rd_u32(ctx->gl_state, 0x3e88);
    if (sc_en & 1u) {
        int32_t sx = rd_i32(ctx->gl_state, 0x3d88);
        int32_t sy = rd_i32(ctx->gl_state, 0x3d8c);
        int32_t sw = rd_i32(ctx->gl_state, 0x3d90);
        int32_t sh = rd_i32(ctx->gl_state, 0x3d94);
        if (sw < 0) sw = 0;
        if (sh < 0) sh = 0;
        int32_t y_top = tgt.is_default_window ? ((int32_t)tgt.height - (sy + sh)) : sy;
        if (sx < 0) { sw += sx; sx = 0; }
        if (y_top < 0) { sh += y_top; y_top = 0; }
        if (sw < 0) sw = 0;
        if (sh < 0) sh = 0;
        sc.x = (uint32_t)sx;
        sc.y = (uint32_t)y_top;
        sc.width = (uint32_t)std::min<int32_t>(sw, (int32_t)tgt.width);
        sc.height = (uint32_t)std::min<int32_t>(sh, (int32_t)tgt.height);
    }

    // 6. Raster State
    NVMTLRasterState rs = {};
    rs.opengl_mode = true;
    rs.depth_clip = (rd_u8(ctx->gl_state, 0x3c25) == 0);
    rs.point_size = 1.0f;
    rs.line_width = rd_f32(ctx->gl_state, 0x3c88);
    if (rs.line_width <= 0.0f) rs.line_width = 1.0f;

    uint16_t poly_mode = rd_u16(ctx->gl_state, 0x3d64);
    if (poly_mode == GL_LINE) rs.fill_mode = NVMTL_FILL_LINES;
    else if (poly_mode == GL_POINT) rs.fill_mode = NVMTL_FILL_POINTS;
    else rs.fill_mode = NVMTL_FILL_SOLID;

    bool cull_en = (rd_u8(ctx->gl_state, 0x3d6e) != 0);
    uint16_t cull_face = rd_u16(ctx->gl_state, 0x3d6a);
    if (cull_en) {
        if (cull_face == GL_FRONT_AND_BACK) {
            return 1; // Everything culled!
        }
        rs.cull_mode = (cull_face == GL_FRONT) ? NVMTL_CULL_FRONT : NVMTL_CULL_BACK;
    } else {
        rs.cull_mode = NVMTL_CULL_NONE;
    }

    uint16_t ff = rd_u16(ctx->gl_state, 0x3d68);
    bool ccw = (ff != GL_CW);
    // Flip winding for FBO where sy > 0 (vs window where sy < 0)
    if (!tgt.is_default_window) ccw = !ccw;
    rs.front_face = ccw ? NVMTL_WINDING_CCW : NVMTL_WINDING_CW;

    rs.provoking_vertex_last = (rd_u32(ctx->gl_state, 0x4858) != GL_FIRST_VERTEX_CONVENTION);
    uint8_t pr_en = rd_u8(ctx->gl_state, 0x4864);
    uint32_t pr_idx = rd_u32(ctx->gl_state, 0x4868);
    rs.primitive_restart_enable = (pr_en == 1u && pr_idx != 0u);
    rs.primitive_restart_index = pr_idx;
    // Check GL_POLYGON_OFFSET_{POINT,LINE,FILL} enable bits (GLDStateRec +0x3d6f/+0x3d70/+0x3d71)
    // so glDisable(GL_POLYGON_OFFSET_*) clears depth bias even when glPolygonOffset factors remain non-zero.
    bool poly_offset_en = false;
    if (rs.fill_mode == NVMTL_FILL_LINES) {
        poly_offset_en = (rd_u8(ctx->gl_state, 0x3d70) != 0);
    } else if (rs.fill_mode == NVMTL_FILL_POINTS) {
        poly_offset_en = (rd_u8(ctx->gl_state, 0x3d6f) != 0);
    } else {
        poly_offset_en = (rd_u8(ctx->gl_state, 0x3d71) != 0);
    }
    rs.depth_slope_scale = poly_offset_en ? rd_f32(ctx->gl_state, 0x3d5c) : 0.0f;
    rs.depth_bias = poly_offset_en ? rd_f32(ctx->gl_state, 0x3d60) : 0.0f;
    for (int c = 0; c < 4; ++c) {
        rs.blend_color[c] = rd_f32(ctx->gl_state, 0x3bc0u + (size_t)c * 4u);
    }

    // 7. Depth / Stencil State
    NVMTLDepthStencilStateHW ds = {};
    ds.depth_test_enable = (rd_u8(ctx->gl_state, 0x3c24) != 0) && tgt.has_depth;
    ds.depth_write_enable = (rd_u8(ctx->gl_state, 0x3cac) != 0) && tgt.has_depth;
    ds.depth_compare = gl_to_compare_func(rd_u32(ctx->gl_state, 0x3c20));
    uint8_t st_flags = rd_u8(ctx->gl_state, 0x3ecc);
    ds.stencil_enable = ((st_flags & 1u) != 0) && tgt.has_stencil;
    ds.front.compare = NVMTL_CMP_ALWAYS;
    ds.front.read_mask = 0xff;
    ds.front.write_mask = (uint8_t)(rd_u32(ctx->gl_state, 0x3c9c) & 0xff);
    ds.back = ds.front;
    (void)gl_to_stencil_op;

    // 8. Upload Uniforms / Root Cbuf (textures + per-stage UBOs)
    // Note: pp_to_nir uses hardware SR_VERTEX_ID/SR_INSTANCE_ID (not root_cb.base_draw), so leaving
    // base_draw zeroed keeps vs_root_cb/fs_root_cb 100% invariant across glMultiDrawElementsBaseVertex chunks!
    NVMTLRootCbuf vs_root_cb = ctx->root_cb_template;
    NVMTLRootCbuf fs_root_cb = ctx->root_cb_template;

    size_t u_off = ctx->batch_uniform_off;
    const size_t u_limit = slot_uniform_end(ctx);
    const size_t u_base = slot_uniform_base(ctx);
    struct StagedUboEntry {
        NVGLBufferRec *ubo;
        uint64_t boff;
        uint64_t bsz;
        uint64_t gpu_va;
    };
    StagedUboEntry staged_ubos[16];
    uint32_t staged_ubo_count = 0u;
    auto bind_stage_ubos = [&](NVGLPipelineProgramRec *pp,
                               NVGLProgramRec *prog,
                               NVMTLRootCbuf *dst_cb,
                               const NVMTLRootCbuf *prev_cb,
                               bool prev_valid) -> uint32_t {
        uint32_t bound_mask = 0u;
        auto bind_slot = [&](uint32_t slot, uint32_t bind_pt) {
            if (slot >= NV_ROOT_CBUF_MAX_BUFFERS || bind_pt >= 64u) return;
            NVGLBufferRec *ubo = (NVGLBufferRec *)rd_ptr(ctx->gl_plugin_state, 0x510u + (size_t)bind_pt * 8u);
            if (!ubo) return;
            nvgl_buffer_ensure_loaded(ubo);
            if (!ubo->gpu_valid) return;
            bound_mask |= (1u << slot);
            uint64_t boff = rd_u64(ctx->gl_state, 0x49c0u + (size_t)bind_pt * 16u);
            uint64_t bsz = rd_u64(ctx->gl_state, 0x49c8u + (size_t)bind_pt * 16u);
            if (boff >= ubo->capacity) boff = 0;
            if (bsz == 0 || boff + bsz > ubo->capacity) bsz = ubo->capacity - boff;
            uint64_t bound_va = 0u;
            bool need_align_stage = (slot < 6u) && ((boff & 63u) != 0u) && (bsz <= 65536u);
            if (bsz > 0 && (bsz <= 4096u || need_align_stage) && ubo->gpu_buf.cpu_ptr != nullptr &&
                ctx->uniform_buf.cpu_ptr != nullptr) {
                const uint8_t *src_u = (const uint8_t *)ubo->gpu_buf.cpu_ptr + boff;
                // 1) Reuse exact same staged VA if another stage in this draw already staged this slice
                for (uint32_t k = 0; k < staged_ubo_count; ++k) {
                    if (staged_ubos[k].ubo == ubo && staged_ubos[k].boff == boff && staged_ubos[k].bsz == bsz) {
                        bound_va = staged_ubos[k].gpu_va;
                        break;
                    }
                }
                // 2) Reuse previous draw's staged VA if contents are byte-identical (keeps batch_root_cb unchanged!)
                if (bound_va == 0u && prev_valid && prev_cb && prev_cb->buffer_sizes[slot] == (uint32_t)bsz &&
                    prev_cb->buffers[slot] >= ctx->uniform_buf.gpu_va + u_base &&
                    prev_cb->buffers[slot] + bsz <= ctx->uniform_buf.gpu_va + u_limit) {
                    size_t prev_off = (size_t)(prev_cb->buffers[slot] - ctx->uniform_buf.gpu_va);
                    if (memcmp((const uint8_t *)ctx->uniform_buf.cpu_ptr + prev_off, src_u, (size_t)bsz) == 0) {
                        bound_va = prev_cb->buffers[slot];
                    }
                }
                // 3) Otherwise copy slice inline into 256B-aligned ctx->uniform_buf
                if (bound_va == 0u && u_off + (size_t)bsz <= u_limit) {
                    memcpy((uint8_t *)ctx->uniform_buf.cpu_ptr + u_off, src_u, (size_t)bsz);
                    bound_va = ctx->uniform_buf.gpu_va + u_off;
                    u_off = (u_off + (size_t)bsz + 255u) & ~255ull;
                }
                if (bound_va != 0u && staged_ubo_count < 16u) {
                    staged_ubos[staged_ubo_count++] = {ubo, boff, bsz, bound_va};
                }
            }
            if (bound_va != 0u) {
                dst_cb->buffers[slot] = bound_va;
                dst_cb->buffer_sizes[slot] = (uint32_t)bsz;
            } else {
                dst_cb->buffers[slot] = ubo->gpu_buf.gpu_va + boff;
                dst_cb->buffer_sizes[slot] = (uint32_t)bsz;
                batch_add_read(ctx, &ubo->gpu_buf);
            }
            NVGL_LOG("  UBO bound slot=%u pt=%u va=0x%llx sz=%llu",
                     slot, bind_pt, (unsigned long long)dst_cb->buffers[slot], (unsigned long long)bsz);
        };

        if (pp && pp->gl_data && prog && prog->gl_state) {
            const uint32_t *bmap = (const uint32_t *)rd_ptr(pp->gl_data, 0x70u);
            if (bmap && bmap[0] > 0) {
                uint32_t nb = std::min<uint32_t>(bmap[0], NV_ROOT_CBUF_MAX_BUFFERS);
                for (uint32_t s = 0; s < nb; ++s) {
                    uint32_t blk_idx = bmap[1u + s];
                    uint32_t bind_pt = (blk_idx < 64u) ? rd_u32(prog->gl_state, 0x40u + (size_t)blk_idx * 4u) : s;
                    bind_slot(s, bind_pt);
                }
                return bound_mask;
            }
            uint32_t num_blks = rd_u32(prog->gl_state, 0x3cu);
            if (num_blks > 0 && num_blks <= 64u) {
                uint32_t nb = std::min<uint32_t>(num_blks, NV_ROOT_CBUF_MAX_BUFFERS);
                for (uint32_t blk_idx = 0; blk_idx < nb; ++blk_idx) {
                    uint32_t bind_pt = rd_u32(prog->gl_state, 0x40u + (size_t)blk_idx * 4u);
                    bind_slot(blk_idx, bind_pt);
                }
                return bound_mask;
            }
            // Program explicitly has 0 uniform blocks — skip 16-slot fallback scan!
            return 0u;
        }
        for (uint32_t u = 0; u < 16u; ++u) {
            bind_slot(u, u);
        }
        return bound_mask;
    };
    NVGLProgramRec *vs_prog = resolve_stage_program(ctx, 0);
    NVGLProgramRec *fs_prog = resolve_stage_program(ctx, 4);
    uint32_t vs_ubo_mask = bind_stage_ubos(vs_pp, vs_prog, &vs_root_cb, &ctx->batch_root_cb, ctx->batch_state_valid);
    uint32_t fs_ubo_mask = bind_stage_ubos(fs_pp, fs_prog, &fs_root_cb, &ctx->batch_fs_root_cb,
                                           ctx->batch_state_valid && ctx->batch_fs_root_cb_valid);

    // Pack TIC & TSC descriptors for bound textures (plugin_state + 0x000) & samplers (plugin_state + 0x790)
    // Deduplicate across the entire context lifetime via persistent tic_cache/tsc_cache hash tables!
    bool need_tex_barrier = false;
    bool new_tic_written = false;
    bool new_tsc_written = false;
    uint32_t cur_tex_mask = 0u;
    for (uint32_t t = 0; t < 16u; ++t) {
        NVGLTextureRec *tex = (NVGLTextureRec *)rd_ptr(ctx->gl_plugin_state, (size_t)t * 8u);
        if (tex) {
            cur_tex_mask |= (1u << t);
            nvgl_texture_ensure_loaded(tex);
            if (tex->target_kind == 7u) {
                // GL_TEXTURE_BUFFER: bind attached NVGLBufferRec* via hardware 1D buffer TIC descriptor
                NVGLBufferRec *tbo = tex->gl_plugin_data ? (NVGLBufferRec *)rd_ptr(tex->gl_plugin_data, 0x00) : nullptr;
                if (tbo && tbo->gpu_valid) {
                    if (batch_has_dirty_write(ctx, tbo->gpu_buf.resource_id)) {
                        need_tex_barrier = true;
                    }
                    NVMTLFormatInfo tfi = {};
                    nvmtl_format_lookup(tex->mtl_pixel_format, &tfi);
                    uint32_t elem_bytes = tfi.block_bytes ? tfi.block_bytes : 4u;
                    uint64_t num_elems = tbo->size / elem_bytes;
                    if (num_elems == 0) num_elems = 1;
                    if (num_elems > 0x08000000ull) num_elems = 0x08000000ull;
                    uint32_t tbo_key = (uint32_t)num_elems ^ ((uint32_t)tex->mtl_pixel_format << 24);
                    if (ctx->batch_state_valid &&
                        ctx->batch_bound_tex[t] == tex &&
                        ctx->batch_bound_tex_rid[t] == tbo->gpu_buf.resource_id &&
                        ctx->batch_bound_tex_mip[t] == tbo_key &&
                        ctx->batch_bound_samp[t] == nullptr &&
                        ctx->batch_root_cb.textures[t] != 0u) {
                        vs_root_cb.textures[t] = ctx->batch_root_cb.textures[t];
                        vs_root_cb.samplers[t] = 0u;
                        fs_root_cb.textures[t] = ctx->batch_root_cb.textures[t];
                        fs_root_cb.samplers[t] = 0u;
                        batch_add_read(ctx, &tbo->gpu_buf);
                        continue;
                    }
                    NVGLTicCacheEntry tkey = {};
                    tkey.gpu_va = tbo->gpu_buf.gpu_va;
                    tkey.resource_id = tbo->gpu_buf.resource_id;
                    tkey.view_key = (uint32_t)num_elems;
                    tkey.mtl_pixel_format = (uint32_t)tex->mtl_pixel_format;
                    tkey.flags_mip_slice = (7u) | (1u << 13);
                    uint32_t tic_slot = tic_cache_lookup(ctx, tkey);
                    if (tic_slot == 0u) {
                        NVMTLTicDesc tic = {};
                        if (nvmtl_buffer_pack_tic(&ctx->dev->hw_info,
                                                  tbo->gpu_buf.gpu_va,
                                                  tex->mtl_pixel_format,
                                                  (uint32_t)num_elems,
                                                  &tic)) {
                            tic_slot = tic_cache_insert(ctx, tkey, tic, &new_tic_written);
                        }
                    }
                    if (tic_slot != 0u) {
                        vs_root_cb.textures[t] = tic_slot;
                        vs_root_cb.samplers[t] = 0u;
                        fs_root_cb.textures[t] = tic_slot;
                        fs_root_cb.samplers[t] = 0u;
                        ctx->batch_bound_tex[t] = tex;
                        ctx->batch_bound_tex_rid[t] = tbo->gpu_buf.resource_id;
                        ctx->batch_bound_tex_mip[t] = tbo_key;
                        ctx->batch_bound_samp[t] = nullptr;
                        ctx->batch_bound_samp_hash[t] = 0u;
                        batch_add_read(ctx, &tbo->gpu_buf);
                    }
                }
            } else if (tex->gpu_valid) {
                if (batch_has_dirty_write(ctx, tex->gpu_buf.resource_id)) {
                    need_tex_barrier = true;
                }
                NVGLSamplerRec *samp = (NVGLSamplerRec *)rd_ptr(ctx->gl_plugin_state, 0x790u + (size_t)t * 8u);
                // Decode GL_TEXTURE_BASE_LEVEL / GL_TEXTURE_MAX_LEVEL & SWIZZLE from GLDTextureStateRec
                uint32_t total_mips = tex->mip_levels ? tex->mip_levels : 1u;
                uint32_t base_lvl = 0u;
                uint32_t max_lvl = total_mips - 1u;
                uint16_t swz = 0x2000u;
                if (tex->gl_state && !tex->is_iosurface) {
                    uint8_t b7e = rd_u8(tex->gl_state, 0x7eu);
                    base_lvl = b7e & 0x0fu;
                    max_lvl = (rd_u8(tex->gl_state, 0x2au) & 1u) ? rd_u8(tex->gl_state, 0x7au) : ((b7e >> 4) & 0x0fu);
                    if (base_lvl >= total_mips) base_lvl = total_mips - 1u;
                    if (max_lvl >= total_mips) max_lvl = total_mips - 1u;
                    if (max_lvl < base_lvl) max_lvl = base_lvl;
                    swz = rd_u16(tex->gl_state, 0x28u);
                }
                uint32_t num_lvls = max_lvl - base_lvl + 1u;
                uint32_t tex_view_key = (base_lvl & 0xffu) | ((num_lvls & 0xffu) << 8) | ((uint32_t)swz << 16);

                const void *samp_state = (samp && samp->gl_state)
                                             ? samp->gl_state
                                             : ((tex->gl_state && !tex->is_iosurface)
                                                    ? (const void *)((const uint8_t *)tex->gl_state + 0x38u)
                                                    : nullptr);
                bool is_unnorm = (tex->target_kind == 2u) ||
                                 ((tex->gl_state != nullptr) && ((rd_u8(tex->gl_state, 0x7fu) & 1u) != 0));
                NVGLTscCacheEntry skey = {};
                skey.flags = (is_unnorm ? 1u : 0u) | ((num_lvls <= 1u) ? 2u : 0u) | (samp_state ? 4u : 0u);
                if (samp_state) {
                    memcpy(skey.raw_samp, samp_state, sizeof(skey.raw_samp));
                    skey.raw_samp[0x0e] = 0u;
                    skey.raw_samp[0x0f] = 0u;
                }
                uint32_t shash = hash_tsc_key(skey);
                if (shash == 0u) shash = 1u;

                if (ctx->batch_state_valid &&
                    ctx->batch_bound_tex[t] == tex &&
                    ctx->batch_bound_tex_rid[t] == tex->gpu_buf.resource_id &&
                    ctx->batch_bound_tex_mip[t] == tex_view_key &&
                    ctx->batch_bound_samp[t] == samp &&
                    ctx->batch_bound_samp_hash[t] == shash &&
                    ctx->batch_root_cb.textures[t] != 0u) {
                    vs_root_cb.textures[t] = ctx->batch_root_cb.textures[t];
                    vs_root_cb.samplers[t] = ctx->batch_root_cb.samplers[t];
                    fs_root_cb.textures[t] = ctx->batch_root_cb.textures[t];
                    fs_root_cb.samplers[t] = ctx->batch_root_cb.samplers[t];
                    batch_add_read(ctx, &tex->gpu_buf);
                    continue;
                }

                // 1) Persistent TIC cache lookup (avoids nvmtl_texture_pack_tic + slot burn on alternating textures!)
                NVGLTicCacheEntry tkey = {};
                tkey.gpu_va = tex->gpu_buf.gpu_va;
                tkey.resource_id = tex->gpu_buf.resource_id;
                tkey.view_key = tex_view_key;
                tkey.mtl_pixel_format = (uint32_t)tex->mtl_pixel_format;
                tkey.width = tex->width;
                tkey.height = tex->height;
                tkey.depth_or_layers = (tex->target_kind == 1u) ? tex->depth
                                                                : (tex->layout.array_len ? tex->layout.array_len : 1u);
                tkey.row_stride_bytes = tex->layout.is_linear ? tex->layout.levels[0].row_stride_bytes : 0u;
                tkey.flags_mip_slice = (tex->target_kind & 0xfu) | ((total_mips & 0xffu) << 4) |
                                       (tex->layout.is_linear ? (1u << 12) : 0u);
                uint32_t tic_slot = tic_cache_lookup(ctx, tkey);
                if (tic_slot == 0u) {
                    NVMTLTextureViewDesc vd = {};
                    vd.mtl_pixel_format = tex->mtl_pixel_format;
                    if (tex->target_kind == 0u) {
                        vd.view_type = NVMTL_VIEW_CUBE;
                        vd.array_len = 6u;
                    } else if (tex->target_kind == 10u) {
                        vd.view_type = NVMTL_VIEW_CUBE_ARRAY;
                        vd.array_len = tex->layout.array_len ? tex->layout.array_len : 6u;
                    } else if (tex->target_kind == 5u || tex->target_kind == 6u || tex->target_kind == 9u) {
                        vd.view_type = NVMTL_VIEW_2D_ARRAY;
                        vd.array_len = tex->layout.array_len ? tex->layout.array_len : 1u;
                    } else if (tex->target_kind == 1u) {
                        vd.view_type = NVMTL_VIEW_3D;
                        vd.array_len = 1u;
                    } else {
                        vd.view_type = NVMTL_VIEW_2D;
                        vd.array_len = 1u;
                    }
                    vd.base_level = base_lvl;
                    vd.num_levels = num_lvls;
                    vd.base_array_layer = 0;
                    vd.swizzle[0] = NVMTL_SWIZZLE_R;
                    vd.swizzle[1] = NVMTL_SWIZZLE_G;
                    vd.swizzle[2] = NVMTL_SWIZZLE_B;
                    vd.swizzle[3] = NVMTL_SWIZZLE_A;
                    if (tex->gl_state && !tex->is_iosurface) {
                        static const NVMTLSwizzle kSwzMap[8] = {
                            NVMTL_SWIZZLE_R, NVMTL_SWIZZLE_G, NVMTL_SWIZZLE_B, NVMTL_SWIZZLE_A,
                            NVMTL_SWIZZLE_ZERO, NVMTL_SWIZZLE_ONE, NVMTL_SWIZZLE_R, NVMTL_SWIZZLE_A
                        };
                        if ((swz & 0x2000u) == 0u) {
                            for (int c = 0; c < 4; ++c) {
                                vd.swizzle[c] = kSwzMap[(swz >> (c * 3)) & 7u];
                            }
                        }
                    }
                    NVMTLTicDesc tic = {};
                    if (nvmtl_texture_pack_tic(&ctx->dev->hw_info, &tex->layout, &vd, tex->gpu_buf.gpu_va, &tic)) {
                        tic_slot = tic_cache_insert(ctx, tkey, tic, &new_tic_written);
                    }
                }
                if (tic_slot != 0u) {
                    vs_root_cb.textures[t] = tic_slot;
                    fs_root_cb.textures[t] = tic_slot;

                    // 2) Persistent TSC cache lookup (avoids gl_to_sampler_desc + nvmtl_sampler_pack_tsc!)
                    uint32_t tsc_slot = 0u;
                    if (samp_state || is_unnorm) {
                        tsc_slot = tsc_cache_lookup(ctx, skey, nullptr);
                        if (tsc_slot == 0u) {
                            NVMTLSamplerDesc sd = {};
                            gl_to_sampler_desc(samp_state, is_unnorm, &sd);
                            if (num_lvls <= 1u) {
                                sd.mip_filter = NVMTL_MIP_FILTER_NONE;
                            }
                            NVGL_LOG("  TEX[%u] tic=%u samp=%p unnorm=%d min=%d mag=%d mip=%d wrap=(%d,%d)",
                                     t, tic_slot, (void *)samp, is_unnorm ? 1 : 0, (int)sd.min_filter, (int)sd.mag_filter,
                                     (int)sd.mip_filter, (int)sd.addr_u, (int)sd.addr_v);
                            NVMTLTscDesc tsc = {};
                            nvmtl_sampler_pack_tsc(&ctx->dev->hw_info, &sd, &tsc);
                            tsc_slot = tsc_cache_insert(ctx, skey, tsc, &new_tsc_written);
                        }
                    }
                    vs_root_cb.samplers[t] = (tsc_slot << 20);
                    fs_root_cb.samplers[t] = (tsc_slot << 20);
                    ctx->batch_bound_tex[t] = tex;
                    ctx->batch_bound_tex_rid[t] = tex->gpu_buf.resource_id;
                    ctx->batch_bound_tex_mip[t] = tex_view_key;
                    ctx->batch_bound_samp[t] = samp;
                    ctx->batch_bound_samp_hash[t] = shash;
                    batch_add_read(ctx, &tex->gpu_buf);
                }
            }
        } else if (ctx->batch_bound_tex[t] != nullptr) {
            ctx->batch_bound_tex[t] = nullptr;
            ctx->batch_bound_tex_rid[t] = 0u;
            ctx->batch_bound_tex_mip[t] = 0u;
            ctx->batch_bound_samp[t] = nullptr;
            ctx->batch_bound_samp_hash[t] = 0u;
        }
    }

    // Upload stage default uniform blocks into uniform_buf (cbuf slot 1), reusing identical consecutive blocks
    uint64_t vs_u_va = 0, fs_u_va = 0;
    uint32_t vs_u_sz = 0, fs_u_sz = 0;
    bool vs_u_unchanged = false, fs_u_unchanged = false;
    if (vs_prog && vs_prog->gl_state) {
        void *udata = rd_ptr(vs_prog->gl_state, 0x20u);
        uint32_t vec4s = rd_u32(vs_prog->gl_state, 0x28u);
        size_t bytes = (size_t)vec4s * 16u;
        if (udata && bytes > 0) {
            if (ctx->batch_state_valid && ctx->batch_vs_u_va != 0 && ctx->batch_vs_u_bytes == bytes &&
                memcmp((const uint8_t *)ctx->uniform_buf.cpu_ptr + ctx->batch_vs_u_off, udata, bytes) == 0) {
                vs_u_va = ctx->batch_vs_u_va;
                vs_u_sz = (uint32_t)((bytes + 255u) & ~255u);
                vs_u_unchanged = true;
            } else if (u_off + bytes <= u_limit) {
                memcpy((uint8_t *)ctx->uniform_buf.cpu_ptr + u_off, udata, bytes);
                vs_u_va = ctx->uniform_buf.gpu_va + u_off;
                vs_u_sz = (uint32_t)((bytes + 255u) & ~255u);
                ctx->batch_vs_u_va = vs_u_va;
                ctx->batch_vs_u_off = u_off;
                ctx->batch_vs_u_bytes = (uint32_t)bytes;
                u_off = (u_off + bytes + 255u) & ~255ull;
            }
        }
    } else if (ctx->gl_state) {
        // GL 2.1 fixed-function / ARBvp1.0 state parameters
        uint32_t vec4s = rd_u32(ctx->gl_state, 0x492cu);
        void *udata = rd_ptr(ctx->gl_state, 0x4930u);
        ctx->batch_vs_u_va = 0;
        ctx->batch_vs_u_bytes = 0;
        // Pack GL 2.1 fixed-function state.generic[2328..2331] (MVP rows) from GLDStateRec +0x2460 (col-major)
        // into cbuf[1] at vec4 indices 2328..2331 (byte offset 0x9180..0x91bf).
        {
            const float *m = (const float *)((const uint8_t *)ctx->gl_state + 0x2460u);
            size_t need = 2336u * 16u;
            if (u_off + need <= u_limit) {
                float *dst_u = (float *)((uint8_t *)ctx->uniform_buf.cpu_ptr + u_off);
                // Transpose col-major MVP at +0x2460 into row-major vec4[2328..2331] for DP4!
                for (int r = 0; r < 4; ++r) {
                    float *row = dst_u + (2328 + r) * 4;
                    row[0] = m[0 * 4 + r];
                    row[1] = m[1 * 4 + r];
                    row[2] = m[2 * 4 + r];
                    row[3] = m[3 * 4 + r];
                }
                vs_u_va = ctx->uniform_buf.gpu_va + u_off;
                vs_u_sz = (uint32_t)((need + 255u) & ~255u);
                u_off = (u_off + need + 255u) & ~255ull;
            }
        }
        size_t bytes = (size_t)vec4s * 16u;
        if (bytes > 65536u) bytes = 65536u;
        NVGL_LOG("  FF VS uniforms: gl_state=%p udata=%p vec4s=%u bytes=%zu", ctx->gl_state, udata, vec4s, bytes);
        if (udata && bytes > 0 && u_off + bytes <= u_limit) {
            memcpy((uint8_t *)ctx->uniform_buf.cpu_ptr + u_off, udata, bytes);
            vs_u_va = ctx->uniform_buf.gpu_va + u_off;
            vs_u_sz = (uint32_t)((bytes + 255u) & ~255u);
            u_off = (u_off + bytes + 255u) & ~255ull;
        }
    }
    if (fs_prog && fs_prog->gl_state) {
        void *udata = rd_ptr(fs_prog->gl_state, 0x20u);
        uint32_t vec4s = rd_u32(fs_prog->gl_state, 0x28u);
        size_t bytes = (size_t)vec4s * 16u;
        NVGL_LOG("  FS uniforms: prog=%p udata=%p vec4s=%u", (void *)fs_prog, udata, vec4s);
        if (udata && bytes > 0) {
            if (ctx->batch_state_valid && ctx->batch_fs_u_va != 0 && ctx->batch_fs_u_bytes == bytes &&
                memcmp((const uint8_t *)ctx->uniform_buf.cpu_ptr + ctx->batch_fs_u_off, udata, bytes) == 0) {
                fs_u_va = ctx->batch_fs_u_va;
                fs_u_sz = (uint32_t)((bytes + 255u) & ~255u);
                fs_u_unchanged = true;
            } else if (u_off + bytes <= u_limit) {
                memcpy((uint8_t *)ctx->uniform_buf.cpu_ptr + u_off, udata, bytes);
                fs_u_va = ctx->uniform_buf.gpu_va + u_off;
                fs_u_sz = (uint32_t)((bytes + 255u) & ~255u);
                ctx->batch_fs_u_va = fs_u_va;
                ctx->batch_fs_u_off = u_off;
                ctx->batch_fs_u_bytes = (uint32_t)bytes;
                u_off = (u_off + bytes + 255u) & ~255ull;
            }
        }
    }

    // 9. Handle topology & indexed draw preparation
    NVMTLPrimitiveType prim = NVMTL_PRIM_TRIANGLE;
    bool indexed = (index_type == GL_UNSIGNED_BYTE || index_type == GL_UNSIGNED_SHORT || index_type == GL_UNSIGNED_INT);
    uint64_t idx_va = 0;
    uint64_t idx_buf_sz = 0;
    NVMTLIndexType hw_idx_type = NVMTL_INDEX_UINT32;
    uint32_t draw_count = (uint32_t)count;

    if (!gl_to_prim_type(mode, &prim)) {
        // Expand GL_TRIANGLE_FAN / GL_QUADS / GL_LINE_LOOP into triangles/lines using scratch_vbo
        if (mode == GL_TRIANGLE_FAN && count >= 3 && !indexed) {
            uint32_t num_tris = (uint32_t)(count - 2);
            size_t bytes = (size_t)num_tris * 3u * sizeof(uint32_t);
            uint32_t *ib = (uint32_t *)alloc_scratch(bytes, 16u, &idx_va);
            if (!ib) return 1;
            for (uint32_t t = 0; t < num_tris; ++t) {
                ib[t * 3 + 0] = (uint32_t)first;
                ib[t * 3 + 1] = (uint32_t)(first + 1 + t);
                ib[t * 3 + 2] = (uint32_t)(first + 2 + t);
            }
            prim = NVMTL_PRIM_TRIANGLE;
            indexed = true;
            hw_idx_type = NVMTL_INDEX_UINT32;
            idx_buf_sz = bytes;
            draw_count = num_tris * 3u;
        } else if (mode == GL_QUADS && count >= 4 && !indexed) {
            uint32_t num_quads = (uint32_t)(count / 4);
            size_t bytes = (size_t)num_quads * 6u * sizeof(uint32_t);
            uint32_t *ib = (uint32_t *)alloc_scratch(bytes, 16u, &idx_va);
            if (!ib) return 1;
            for (uint32_t q = 0; q < num_quads; ++q) {
                uint32_t b = (uint32_t)first + q * 4u;
                ib[q * 6 + 0] = b + 0;
                ib[q * 6 + 1] = b + 1;
                ib[q * 6 + 2] = b + 2;
                ib[q * 6 + 3] = b + 0;
                ib[q * 6 + 4] = b + 2;
                ib[q * 6 + 5] = b + 3;
            }
            prim = NVMTL_PRIM_TRIANGLE;
            indexed = true;
            hw_idx_type = NVMTL_INDEX_UINT32;
            idx_buf_sz = bytes;
            draw_count = num_quads * 6u;
        } else if (mode == GL_LINE_LOOP && count >= 2 && !indexed) {
            size_t bytes = (size_t)(count + 1) * sizeof(uint32_t);
            uint32_t *ib = (uint32_t *)alloc_scratch(bytes, 16u, &idx_va);
            if (!ib) return 1;
            for (int32_t i = 0; i < count; ++i) ib[i] = (uint32_t)(first + i);
            ib[count] = (uint32_t)first;
            prim = NVMTL_PRIM_LINE_STRIP;
            indexed = true;
            hw_idx_type = NVMTL_INDEX_UINT32;
            idx_buf_sz = bytes;
            draw_count = (uint32_t)(count + 1);
        } else {
            prim = NVMTL_PRIM_TRIANGLE;
        }
    } else if (indexed) {
        NVGLBufferRec *ebo = (vao && vao->gl_buffers) ? (NVGLBufferRec *)rd_ptr(vao->gl_buffers, 0x100u) : nullptr;
        uint32_t ib_elem = (index_type == GL_UNSIGNED_BYTE) ? 1u : (index_type == GL_UNSIGNED_SHORT ? 2u : 4u);
        const uint8_t *src_idx = nullptr;

        if (ebo) {
            nvgl_buffer_ensure_loaded(ebo);
            if (!ebo->gpu_valid) return 1;
            uintptr_t off = (uintptr_t)indices;
            if (ebo->gl_state) {
                uintptr_t shadow_base = (uintptr_t)rd_ptr(ebo->gl_state, 0x00);
                if (shadow_base != 0 && off >= shadow_base && off < shadow_base + ebo->capacity) {
                    off -= shadow_base;
                }
            }
            if (off >= ebo->capacity) {
                off = 0;
            }
            if (index_type == GL_UNSIGNED_BYTE) {
                const uint8_t *base_ptr = ebo->gpu_buf.cpu_ptr
                                              ? (const uint8_t *)ebo->gpu_buf.cpu_ptr
                                              : (ebo->gl_state ? (const uint8_t *)rd_ptr(ebo->gl_state, 0x00) : nullptr);
                if (!base_ptr) return 1;
                src_idx = base_ptr + off;
            } else if (ebo->dynamic_writes >= 4u && ebo->size > 0 && ebo->size <= 65536u && ebo->gpu_buf.cpu_ptr != nullptr &&
                       (size_t)count * ib_elem <= 65536u && off + (size_t)count * ib_elem <= ebo->capacity) {
                src_idx = (const uint8_t *)ebo->gpu_buf.cpu_ptr + off;
            } else {
                idx_va = ebo->gpu_buf.gpu_va + off;
                idx_buf_sz = (off < ebo->capacity) ? (ebo->capacity - off) : ebo->capacity;
                hw_idx_type = (index_type == GL_UNSIGNED_SHORT) ? NVMTL_INDEX_UINT16 : NVMTL_INDEX_UINT32;
                batch_add_read(ctx, &ebo->gpu_buf);
            }
        } else {
            src_idx = (const uint8_t *)indices;
        }

        if (src_idx != nullptr) {
            if (index_type == GL_UNSIGNED_BYTE) {
                size_t bytes = (size_t)count * sizeof(uint16_t);
                uint16_t *dst = (uint16_t *)alloc_scratch(bytes, 16u, &idx_va);
                if (!dst) return 1;
                for (int32_t i = 0; i < count; ++i) dst[i] = src_idx[i];
                hw_idx_type = NVMTL_INDEX_UINT16;
                idx_buf_sz = bytes;
            } else {
                size_t bytes = (size_t)count * ib_elem;
                void *dst = alloc_scratch(bytes, 16u, &idx_va);
                if (!dst) return 1;
                memcpy(dst, src_idx, bytes);
                hw_idx_type = (index_type == GL_UNSIGNED_SHORT) ? NVMTL_INDEX_UINT16 : NVMTL_INDEX_UINT32;
                idx_buf_sz = bytes;
            }
        }
    }

    // Advance batch staging cursors
    ctx->batch_uniform_off = u_off;
    ctx->batch_scratch_off = (scratch_cursor + 255u) & ~255ull;

    // 10. Append NVIDIA Turing+ 3D draw commands directly into the active context batch pushbuffer!
    NVMTLPushBuf *pb = &ctx->batch_pb;
    bool ok = true;
    if (ctx->batch_pending_ce_barrier) {
        ok = ok && nvmtl_emit_copy_barrier(&ctx->dev->hw_info, pb) &&
             nvmtl_emit_cb_prologue(&ctx->dev->hw_info, pb, true, true, false, false, false, false);
        ctx->batch_pending_ce_barrier = false;
        need_tex_barrier = false;
    }
    uint32_t cur_sgen = __atomic_load_n(&ctx->dev->gl_shader_gen, __ATOMIC_ACQUIRE);
    bool need_icache_now = (ctx->last_shader_gen != cur_sgen);
    if (need_icache_now) {
        ctx->last_shader_gen = cur_sgen;
    }
    if (need_tex_barrier) {
        ok = ok && nvmtl_emit_barrier(&ctx->dev->hw_info, pb) &&
             nvmtl_emit_cb_prologue(&ctx->dev->hw_info, pb, true, true, false, need_icache_now, new_tic_written, new_tsc_written);
        ctx->batch_dirty_write_count = 0u;
        new_tic_written = false;
        new_tsc_written = false;
    } else if (need_icache_now || new_tic_written || new_tsc_written) {
        ok = ok && nvmtl_emit_cb_prologue(&ctx->dev->hw_info, pb, false, false, false, need_icache_now, new_tic_written, new_tsc_written);
    }
    if (emit_slm) {
        ok = ok && nvmtl_emit_slm_state(&ctx->dev->hw_info,
                                        pb,
                                        ctx->slm_buf.gpu_va,
                                        ctx->slm_buf.size,
                                        ctx->slm_per_tpc,
                                        (uint32_t)ctx->slm_per_warp);
        ctx->slm_bound = true;
    }

    uint64_t cur_ds_va = tgt.ds_buf ? tgt.ds_buf->gpu_va : 0u;
    bool same_tgt = ctx->batch_has_target &&
                    ctx->batch_ds_va == cur_ds_va &&
                    ctx->batch_ds_mip == tgt.ds_mip &&
                    ctx->batch_ds_slice == tgt.ds_slice &&
                    ctx->batch_width == tgt.width &&
                    ctx->batch_height == tgt.height &&
                    ctx->batch_color_count == tgt.color_count;
    if (same_tgt) {
        for (uint32_t i = 0; i < tgt.color_count && i < NVMTL_MAX_COLOR_TARGETS; ++i) {
            uint64_t cva = tgt.color_buf[i] ? tgt.color_buf[i]->gpu_va : 0u;
            if (ctx->batch_color_va[i] != cva ||
                ctx->batch_color_mip[i] != tgt.color_mip[i] ||
                ctx->batch_color_slice[i] != tgt.color_slice[i]) {
                same_tgt = false;
                break;
            }
        }
    }
    if (!same_tgt) {
        if (ctx->batch_has_target) {
            ok = ok && nvmtl_emit_barrier(&ctx->dev->hw_info, pb);
        }
        ok = ok && nvmtl_emit_render_pass_begin(&ctx->dev->hw_info, pb, &rp);
        ctx->batch_has_target = true;
        for (uint32_t i = 0; i < tgt.color_count && i < NVMTL_MAX_COLOR_TARGETS; ++i) {
            ctx->batch_color_va[i] = tgt.color_buf[i] ? tgt.color_buf[i]->gpu_va : 0u;
            ctx->batch_color_mip[i] = tgt.color_mip[i];
            ctx->batch_color_slice[i] = tgt.color_slice[i];
        }
        ctx->batch_ds_va = cur_ds_va;
        ctx->batch_ds_mip = tgt.ds_mip;
        ctx->batch_ds_slice = tgt.ds_slice;
        ctx->batch_width = tgt.width;
        ctx->batch_height = tgt.height;
        ctx->batch_color_count = tgt.color_count;
    }

    bool sv = ctx->batch_state_valid;
    if (!sv || memcmp(&pipe, &ctx->batch_pipe, sizeof(pipe)) != 0) {
        ok = ok && nvmtl_emit_render_pipeline(&ctx->dev->hw_info, pb, &pipe);
        ctx->batch_pipe = pipe;
    }
    if (!sv || memcmp(&vp, &ctx->batch_vp, sizeof(vp)) != 0) {
        ok = ok && nvmtl_emit_viewport(&ctx->dev->hw_info, pb, 0u, &vp);
        ctx->batch_vp = vp;
    }
    if (!sv || memcmp(&sc, &ctx->batch_sc, sizeof(sc)) != 0) {
        ok = ok && nvmtl_emit_scissor(&ctx->dev->hw_info, pb, 0u, &sc);
        ctx->batch_sc = sc;
    }
    if (!sv || memcmp(&rs, &ctx->batch_rs, sizeof(rs)) != 0) {
        ok = ok && nvmtl_emit_raster_state(&ctx->dev->hw_info, pb, &rs);
        ctx->batch_rs = rs;
    }
    if (!sv || memcmp(&ds, &ctx->batch_ds, sizeof(ds)) != 0 ||
        ctx->batch_ds_has_depth != tgt.has_depth || ctx->batch_ds_has_stencil != tgt.has_stencil) {
        ok = ok && nvmtl_emit_depth_stencil_state(&ctx->dev->hw_info, pb, &ds, 0u, 0u, tgt.has_depth, tgt.has_stencil);
        ctx->batch_ds = ds;
        ctx->batch_ds_has_depth = tgt.has_depth;
        ctx->batch_ds_has_stencil = tgt.has_stencil;
    }
    const size_t cb0_step = (NV_ROOT_CBUF_TOTAL_SIZE + 255u) & ~255ull;
    auto bind_root_cb_direct = [&](const NVMTLRootCbuf &cb, uint32_t stage_mask) -> bool {
        uint64_t cb0_va = ctx->draw_cb0.gpu_va + ctx->batch_cb0_off;
        memcpy((uint8_t *)ctx->draw_cb0.cpu_ptr + ctx->batch_cb0_off, &cb, sizeof(cb));
        ctx->batch_cb0_off += cb0_step;
        return nvmtl_emit_bind_root_cbuf_graphics(&ctx->dev->hw_info, pb, cb0_va, stage_mask);
    };
    const bool no_ubos = (vs_ubo_mask == 0u && fs_ubo_mask == 0u &&
                          ctx->batch_vs_ubo_mask == 0u && ctx->batch_fs_ubo_mask == 0u);
    bool vs_cb_chg = !sv;
    bool fs_cb_chg = !sv || !ctx->batch_fs_root_cb_valid;
    if (no_ubos) {
        // Fast path: 0 UBOs bound -> compare only active texture/sampler slots (16 x 8B instead of 2 x 1280B)!
        bool tex_chg = (cur_tex_mask != ctx->batch_bound_tex_mask);
        if (!tex_chg && cur_tex_mask != 0u) {
            uint32_t m = cur_tex_mask;
            while (m != 0u) {
                uint32_t idx = (uint32_t)__builtin_ctz(m);
                m &= m - 1u;
                if (vs_root_cb.textures[idx] != ctx->batch_root_cb.textures[idx] ||
                    vs_root_cb.samplers[idx] != ctx->batch_root_cb.samplers[idx]) {
                    tex_chg = true;
                    break;
                }
            }
        }
        if (tex_chg) {
            vs_cb_chg = true;
            fs_cb_chg = true;
        }
    } else {
        if (!vs_cb_chg) {
            vs_cb_chg = (memcmp(&vs_root_cb, &ctx->batch_root_cb, sizeof(vs_root_cb)) != 0);
        }
        if (!fs_cb_chg) {
            fs_cb_chg = (memcmp(&fs_root_cb, &ctx->batch_fs_root_cb, sizeof(fs_root_cb)) != 0);
        }
    }
    if (vs_cb_chg || fs_cb_chg) {
        if (vs_cb_chg && fs_cb_chg && (no_ubos || memcmp(&vs_root_cb, &fs_root_cb, sizeof(vs_root_cb)) == 0)) {
            ok = ok && bind_root_cb_direct(vs_root_cb, NVMTL_STAGE_BIT_VERTEX | NVMTL_STAGE_BIT_FRAGMENT);
            ctx->batch_root_cb = vs_root_cb;
            ctx->batch_fs_root_cb = fs_root_cb;
            ctx->batch_fs_root_cb_valid = true;
        } else {
            if (vs_cb_chg) {
                ok = ok && bind_root_cb_direct(vs_root_cb, NVMTL_STAGE_BIT_VERTEX);
                ctx->batch_root_cb = vs_root_cb;
            }
            if (fs_cb_chg) {
                ok = ok && bind_root_cb_direct(fs_root_cb, NVMTL_STAGE_BIT_FRAGMENT);
                ctx->batch_fs_root_cb = fs_root_cb;
                ctx->batch_fs_root_cb_valid = true;
            }
        }
        ctx->batch_bound_tex_mask = cur_tex_mask;
        ctx->batch_vs_ubo_mask = vs_ubo_mask;
        ctx->batch_fs_ubo_mask = fs_ubo_mask;
    }
    // Bind hardware constant buffers c[2..7] for UBO slots 0..5 (used directly by pp_to_nir ldc_nv)
    for (uint32_t u = 0u; u < 6u; ++u) {
        uint64_t v_va = vs_root_cb.buffers[u];
        uint32_t v_sz = vs_root_cb.buffer_sizes[u];
        uint64_t f_va = fs_root_cb.buffers[u];
        uint32_t f_sz = fs_root_cb.buffer_sizes[u];
        bool v_chg = !sv || ctx->batch_vs_ubo_va[u] != v_va || ctx->batch_vs_ubo_sz[u] != v_sz;
        bool f_chg = !sv || ctx->batch_fs_ubo_va[u] != f_va || ctx->batch_fs_ubo_sz[u] != f_sz;
        if (v_chg && f_chg && v_va == f_va && v_sz == f_sz) {
            ok = ok && nvmtl_emit_bind_cbuf_graphics(&ctx->dev->hw_info,
                                                     pb,
                                                     2u + u,
                                                     v_va,
                                                     v_sz,
                                                     NVMTL_STAGE_BIT_VERTEX | NVMTL_STAGE_BIT_FRAGMENT,
                                                     true);
            ctx->batch_vs_ubo_va[u] = v_va;
            ctx->batch_vs_ubo_sz[u] = v_sz;
            ctx->batch_fs_ubo_va[u] = f_va;
            ctx->batch_fs_ubo_sz[u] = f_sz;
        } else {
            if (v_chg) {
                ok = ok && nvmtl_emit_bind_cbuf_graphics(&ctx->dev->hw_info,
                                                         pb,
                                                         2u + u,
                                                         v_va,
                                                         v_sz,
                                                         NVMTL_STAGE_BIT_VERTEX,
                                                         true);
                ctx->batch_vs_ubo_va[u] = v_va;
                ctx->batch_vs_ubo_sz[u] = v_sz;
            }
            if (f_chg) {
                ok = ok && nvmtl_emit_bind_cbuf_graphics(&ctx->dev->hw_info,
                                                         pb,
                                                         2u + u,
                                                         f_va,
                                                         f_sz,
                                                         NVMTL_STAGE_BIT_FRAGMENT,
                                                         true);
                ctx->batch_fs_ubo_va[u] = f_va;
                ctx->batch_fs_ubo_sz[u] = f_sz;
            }
        }
    }
    ctx->batch_state_valid = true;

    if (vs_u_va != 0 && vs_u_sz > 0 && !vs_u_unchanged) {
        ok = ok && nvmtl_emit_bind_cbuf_graphics(&ctx->dev->hw_info,
                                                 pb,
                                                 1u,
                                                 vs_u_va,
                                                 vs_u_sz,
                                                 NVMTL_STAGE_BIT_VERTEX,
                                                 true);
    }
    if (fs_u_va != 0 && fs_u_sz > 0 && !fs_u_unchanged) {
        ok = ok && nvmtl_emit_bind_cbuf_graphics(&ctx->dev->hw_info,
                                                 pb,
                                                 1u,
                                                 fs_u_va,
                                                 fs_u_sz,
                                                 NVMTL_STAGE_BIT_FRAGMENT,
                                                 true);
    }

    for (uint32_t s = 0; s < max_attrib; ++s) {
        if (!streams[s].active) continue;
        if (sv && s < 16u && ctx->batch_stream_active[s] &&
            ctx->batch_stream_va[s] == streams[s].gpu_va &&
            ctx->batch_stream_sz[s] == streams[s].size &&
            ctx->batch_stream_stride[s] == streams[s].stride &&
            ctx->batch_stream_div[s] == (streams[s].per_instance ? (streams[s].divisor | 0x80000000u) : 0u)) {
            continue;
        }
        ok = ok && nvmtl_emit_vertex_buffer(&ctx->dev->hw_info,
                                            pb,
                                            s,
                                            streams[s].gpu_va,
                                            streams[s].size,
                                            streams[s].stride,
                                            streams[s].per_instance,
                                            streams[s].divisor);
        if (s < 16u) {
            ctx->batch_stream_active[s] = true;
            ctx->batch_stream_va[s] = streams[s].gpu_va;
            ctx->batch_stream_sz[s] = streams[s].size;
            ctx->batch_stream_stride[s] = streams[s].stride;
            ctx->batch_stream_div[s] = streams[s].per_instance ? (streams[s].divisor | 0x80000000u) : 0u;
        }
    }

    if (indexed) {
        ok = ok && nvmtl_emit_draw_indexed(&ctx->dev->hw_info,
                                           pb,
                                           prim,
                                           idx_va,
                                           idx_buf_sz,
                                           hw_idx_type,
                                           draw_count,
                                           (uint32_t)instance_count,
                                           (int32_t)(index_type != 0 ? first : 0),
                                           base_instance);
    } else {
        ok = ok && nvmtl_emit_draw_primitives(&ctx->dev->hw_info,
                                              pb,
                                              prim,
                                              (uint32_t)(first > 0 ? first : 0),
                                              draw_count,
                                              (uint32_t)instance_count,
                                              base_instance);
    }

    if (ok) {
        ctx->batch_draw_count++;
    } else {
        NVGL_LOG("Draw pushbuffer encoding FAILED — flushing batch");
        nvgl_context_flush_batch(ctx);
    }
    return 1;
}

// ============================================================================
// ReadPixels (gldReadFramebufferData)
// ============================================================================

extern "C" NVGL_EXPORT int gldReadFramebufferData(void *ctx_raw,
                                                  int32_t x,
                                                  int32_t y,
                                                  int32_t w,
                                                  int32_t h,
                                                  uint32_t format,
                                                  uint32_t type,
                                                  void *pixels,
                                                  int32_t is_pbo,
                                                  void *pbo_raw) {
    NVGLContextRec *ctx = (NVGLContextRec *)ctx_raw;
    if (!ctx || w <= 0 || h <= 0) {
        return 1;
    }

    NVGLResolvedTarget tgt = {};
    if (!nvgl_resolve_read_target(ctx, &tgt) || tgt.color_count == 0 || !tgt.color_buf[0] || !tgt.color_layout[0]) {
        nvgl_context_flush_batch(ctx);
        return 0;
    }

    void *dst_base = pixels;
    if (is_pbo && pbo_raw) {
        NVGLBufferRec *pbo = (NVGLBufferRec *)pbo_raw;
        nvgl_buffer_ensure_loaded(pbo);
        if (pbo->gpu_valid && pbo->gpu_buf.cpu_ptr) {
            dst_base = (uint8_t *)pbo->gpu_buf.cpu_ptr + (uintptr_t)pixels;
        }
    }
    if (!dst_base) {
        nvgl_context_flush_batch(ctx);
        return 0;
    }

    // Clamped in-bounds GL rectangle [cx0, cx1) x [cy0, cy1)
    int32_t cx0 = std::max<int32_t>(0, x);
    int32_t cx1 = std::min<int32_t>((int32_t)tgt.width, x + w);
    int32_t cy0 = std::max<int32_t>(0, y);
    int32_t cy1 = std::min<int32_t>((int32_t)tgt.height, y + h);
    if (cx1 <= cx0 || cy1 <= cy0) {
        nvgl_context_flush_batch(ctx);
        return 1;
    }
    uint32_t rw = (uint32_t)(cx1 - cx0);
    uint32_t rh = (uint32_t)(cy1 - cy0);
    int32_t mem_y0 = tgt.is_default_window ? ((int32_t)tgt.height - cy1) : cy0;

    const NVGLBuffer *src_buf = tgt.color_buf[0];
    const NVMTLTextureLayout *layout = tgt.color_layout[0];
    NVMTLFormatInfo fi = {};
    nvmtl_format_lookup(layout->mtl_pixel_format, &fi);
    uint32_t src_bpp = fi.block_bytes ? fi.block_bytes : 4u;

    IOSurfaceRef locked_surf = src_buf->is_iosurface ? src_buf->iosurface : nullptr;
    NVGLBuffer vram_readback_buf = {};
    bool used_vram_dma = false;
    const uint8_t *src_ptr = (const uint8_t *)src_buf->cpu_ptr;
    uint32_t src_stride = layout->levels[0].row_stride_bytes;
    int32_t src_off_x = 0;
    int32_t src_off_y = 0;
    std::vector<uint8_t> linear_tmp;

    if ((src_buf->is_vram || (!src_ptr && !locked_surf)) && ctx->gpu_ready && nvgl_context_ensure_channel_init(ctx)) {
        // Single-submit sub-rect Hardware Copy Engine DMA directly into pooled sysmem staging buffer!
        // Copies ONLY the requested rw x rh sub-rect and appends onto ctx->batch_pb (1 GPU sync instead of 2).
        uint32_t sub_stride = (uint32_t)(((size_t)rw * src_bpp + 63u) & ~63ull);
        if (sub_stride < rw * src_bpp) sub_stride = rw * src_bpp;
        size_t sub_bytes = (size_t)sub_stride * (size_t)rh;
        if (sub_bytes < 4096u) sub_bytes = 4096u;
        if (nvgl_device_pool_alloc(ctx->dev, sub_bytes, &vram_readback_buf)) {
            if (ctx->batch_active && batch_needs_flush_for_draw(ctx)) {
                nvgl_context_flush_batch_async(ctx);
            }
            if (batch_ensure_started(ctx)) {
                NVMTLCopySurface cs_src = {};
                cs_src.is_buffer = false;
                cs_src.gpu_va = src_buf->gpu_va;
                cs_src.layout = layout;
                cs_src.mip_level = tgt.color_mip[0];
                cs_src.slice = tgt.color_slice[0];
                cs_src.x = (uint32_t)cx0;
                cs_src.y = (uint32_t)mem_y0;

                NVMTLCopySurface cs_dst = {};
                cs_dst.is_buffer = true;
                cs_dst.gpu_va = vram_readback_buf.gpu_va;
                cs_dst.bpp = src_bpp;
                cs_dst.row_stride_bytes = sub_stride;
                cs_dst.image_stride_bytes = (uint32_t)((size_t)sub_stride * (size_t)rh);

                bool enc = nvmtl_emit_barrier(&ctx->dev->hw_info, &ctx->batch_pb) &&
                           nvmtl_emit_copy_texture(&ctx->dev->hw_info, &ctx->batch_pb, &cs_src, &cs_dst, rw, rh, 1u) &&
                           nvmtl_emit_copy_barrier(&ctx->dev->hw_info, &ctx->batch_pb);
                batch_add_read(ctx, src_buf);
                batch_add_write(ctx, &vram_readback_buf);
                ctx->batch_draw_count++;
                if (enc && nvgl_context_flush_batch(ctx)) {
                    src_ptr = (const uint8_t *)vram_readback_buf.cpu_ptr;
                    src_stride = sub_stride;
                    src_off_x = cx0;
                    src_off_y = mem_y0;
                    used_vram_dma = true;
                }
            }
        }
    }

    if (!used_vram_dma) {
        nvgl_context_flush_batch(ctx);
        if (!src_ptr && !locked_surf) {
            if (vram_readback_buf.ioaccel_res) {
                nvgl_device_pool_recycle(ctx->dev, vram_readback_buf);
            }
            return NVGL_CGL_NO_ERROR;
        }
        // Lock IOSurface for CPU read if backed by IOSurface
        if (locked_surf) {
            IOSurfaceLock(locked_surf, kIOSurfaceLockReadOnly, nullptr);
            const void *base = IOSurfaceGetBaseAddress(locked_surf);
            if (base) {
                src_ptr = (const uint8_t *)base;
            }
        }
        if (!src_ptr) {
            if (locked_surf) IOSurfaceUnlock(locked_surf, kIOSurfaceLockReadOnly, nullptr);
            if (vram_readback_buf.ioaccel_res) {
                nvgl_device_pool_recycle(ctx->dev, vram_readback_buf);
            }
            return NVGL_CGL_NO_ERROR;
        }

        // Untile only the clamped rw x rh sub-rect if tiled
        if (!layout->is_linear) {
            src_stride = rw * src_bpp;
            linear_tmp.resize((size_t)src_stride * rh);
            nvmtl_texture_cpu_download(layout,
                                       src_ptr,
                                       tgt.color_mip[0],
                                       tgt.color_slice[0],
                                       (uint32_t)cx0,
                                       (uint32_t)mem_y0,
                                       0,
                                       rw,
                                       rh,
                                       1,
                                       linear_tmp.data(),
                                       src_stride,
                                       linear_tmp.size());
            src_ptr = linear_tmp.data();
            src_off_x = cx0;
            src_off_y = mem_y0;
        } else if (src_stride == 0) {
            src_stride = tgt.width * src_bpp;
        }
    }

    bool src_bgra = (layout->mtl_pixel_format == 80u || layout->mtl_pixel_format == 81u);
    uint32_t dst_comps = 4u;
    if (format == GL_RGB || format == GL_BGR) dst_comps = 3u;
    else if (format == GL_RED || format == GL_ALPHA) dst_comps = 1u;
    else if (format == GL_RG) dst_comps = 2u;

    uint32_t dst_comp_bytes = (type == GL_FLOAT) ? 4u : 1u;
    size_t dst_row_bytes = (size_t)w * dst_comps * dst_comp_bytes;
    // OpenGL default GL_PACK_ALIGNMENT = 4
    dst_row_bytes = (dst_row_bytes + 3u) & ~3ull;
    bool dst_bgra = (format == GL_BGRA || format == GL_BGR);

    for (int32_t row = 0; row < h; ++row) {
        int32_t gl_y = y + row;
        if (gl_y < cy0 || gl_y >= cy1) continue;
        int32_t mem_y = tgt.is_default_window ? ((int32_t)tgt.height - 1 - gl_y) : gl_y;
        const uint8_t *srow = src_ptr + (size_t)(mem_y - src_off_y) * src_stride;
        uint8_t *drow = (uint8_t *)dst_base + (size_t)row * dst_row_bytes;

        if (src_bpp == 4u && dst_comps == 4u && type == GL_UNSIGNED_BYTE && src_bgra == dst_bgra &&
            cx0 == x && cx1 == x + w) {
            memcpy(drow, srow + (size_t)(cx0 - src_off_x) * 4u, (size_t)rw * 4u);
            continue;
        }

        for (int32_t col = 0; col < w; ++col) {
            int32_t gx = x + col;
            if (gx < cx0 || gx >= cx1) continue;
            const uint8_t *sp = srow + (size_t)(gx - src_off_x) * src_bpp;

            uint8_t r = 0, g = 0, b = 0, a = 255;
            if (src_bpp >= 4) {
                if (src_bgra) {
                    b = sp[0]; g = sp[1]; r = sp[2]; a = sp[3];
                } else {
                    r = sp[0]; g = sp[1]; b = sp[2]; a = sp[3];
                }
            } else if (src_bpp == 1) {
                r = sp[0];
            }

            uint8_t out_c[4] = {
                dst_bgra ? b : r,
                g,
                dst_bgra ? r : b,
                a,
            };

            if (type == GL_FLOAT) {
                float *df = (float *)(drow + (size_t)col * dst_comps * sizeof(float));
                for (uint32_t k = 0; k < dst_comps; ++k) {
                    df[k] = (float)out_c[k] / 255.0f;
                }
            } else {
                uint8_t *du = drow + (size_t)col * dst_comps;
                for (uint32_t k = 0; k < dst_comps; ++k) {
                    du[k] = out_c[k];
                }
            }
        }
    }

    if (locked_surf) {
        IOSurfaceUnlock(locked_surf, kIOSurfaceLockReadOnly, nullptr);
    }
    if (vram_readback_buf.ioaccel_res) {
        nvgl_device_pool_recycle(ctx->dev, vram_readback_buf);
    }

    NVGL_LOG("gldReadFramebufferData(%d,%d %dx%d fmt=0x%x type=0x%x win=%d)",
             x, y, w, h, format, type, tgt.is_default_window ? 1 : 0);
    return 1;
}

// ============================================================================
// BlitFramebuffer (gldBlitFramebufferData)
// Exact macOS GLEngine ABI (verified from AppleMetalOpenGLRenderer):
//   dx0_f, dy0_f, scale_x, scale_y in xmm0..xmm3
//   sx0, sy0, sx1, sy1 in esi, edx, ecx, r8d (source pixel rect)
//   mask in r9d, filter on stack +0x10, flags on stack +0x18
//   Returns 1 when handled, 0 for fallback.
// ============================================================================

static bool nvgl_ensure_blit_shaders(NVGLDeviceRec *dev) {
    if (!dev || !dev->pp_compiler || !dev->ioaccel_dev) return false;
    pthread_mutex_lock(&dev->blit_lock);
    if (!dev->blit_shaders_attempted) {
        dev->blit_shaders_attempted = true;
        NVPPShaderResult *vs = nullptr;
        NVPPShaderResult *fs = nullptr;
        if (nvpp_compile_blit_shaders(dev->pp_compiler, &vs, &fs) && vs && fs) {
            auto upload_code = [&](NVPPShaderResult *r, NVGLBuffer *out_buf, uint32_t *out_sz, uint8_t *out_gprs) -> bool {
                size_t total = (128u + r->code_size + 4096u + 4095u) & ~4095ull;
                if (!nvgl_buffer_alloc(dev->ioaccel_dev, total, false, false, out_buf)) return false;
                memset(out_buf->cpu_ptr, 0, total);
                memcpy(out_buf->cpu_ptr, r->sph, sizeof(r->sph));
                if (r->code && r->code_size > 0) {
                    memcpy((uint8_t *)out_buf->cpu_ptr + 128u, r->code, r->code_size);
                }
                *out_sz = 128u + r->code_size;
                *out_gprs = r->num_gprs ? r->num_gprs : 24u;
                return true;
            };
            if (upload_code(vs, &dev->blit_vs_buf, &dev->blit_vs_size, &dev->blit_vs_gprs) &&
                upload_code(fs, &dev->blit_fs_buf, &dev->blit_fs_size, &dev->blit_fs_gprs)) {
                dev->blit_shaders_ready = true;
                __atomic_fetch_add(&dev->gl_shader_gen, 1u, __ATOMIC_RELEASE);
                NVGL_LOG("Compiled GPU hardware blit shaders (VS=%uB FS=%uB)", dev->blit_vs_size, dev->blit_fs_size);
            } else {
                nvgl_buffer_free(&dev->blit_vs_buf);
                nvgl_buffer_free(&dev->blit_fs_buf);
            }
        }
        if (vs) nvpp_shader_result_destroy(vs);
        if (fs) nvpp_shader_result_destroy(fs);
    }
    bool ready = dev->blit_shaders_ready;
    pthread_mutex_unlock(&dev->blit_lock);
    return ready;
}

extern "C" NVGL_EXPORT int gldBlitFramebufferData(void *ctx_raw,
                                                  float dx0_f,
                                                  float dy0_f,
                                                  float scale_x,
                                                  float scale_y,
                                                  int32_t sx0,
                                                  int32_t sy0,
                                                  int32_t sx1,
                                                  int32_t sy1,
                                                  uint32_t mask,
                                                  uint32_t filter,
                                                  uint32_t flags) {
    (void)flags;
    NVGLContextRec *ctx = (NVGLContextRec *)ctx_raw;
    if (!ctx || !(mask & GL_COLOR_BUFFER_BIT)) {
        return 1;
    }

    NVGLResolvedTarget src = {};
    NVGLResolvedTarget dst = {};
    if (!nvgl_resolve_read_target(ctx, &src) || !nvgl_resolve_draw_target(ctx, &dst)) {
        return 0;
    }
    if (!src.color_buf[0] || !dst.color_buf[0] || !src.color_layout[0] || !dst.color_layout[0]) {
        return 0;
    }

    // Apple GLEngine gldBlitFramebufferData ABI: sx1/sy1 parameters are source width & height (sw, sh)!
    int32_t sw = sx1;
    int32_t sh = sy1;
    int32_t sx_end = sx0 + sw;
    int32_t sy_end = sy0 + sh;
    int32_t dx0 = (int32_t)lroundf(dx0_f);
    int32_t dy0 = (int32_t)lroundf(dy0_f);
    int32_t dx1 = (int32_t)lroundf(dx0_f + (float)sw * scale_x);
    int32_t dy1 = (int32_t)lroundf(dy0_f + (float)sh * scale_y);
    int32_t dw = dx1 - dx0;
    int32_t dh = dy1 - dy0;
    NVGL_LOG("gldBlitFramebufferData(src=(%d,%d +%dx%d %ux%u win=%d) dst=(%d,%d..%d,%d %ux%u win=%d) mask=0x%x)",
             sx0, sy0, sw, sh, src.width, src.height, src.is_default_window ? 1 : 0,
             dx0, dy0, dx1, dy1, dst.width, dst.height, dst.is_default_window ? 1 : 0, mask);
    if (dw == 0 || dh == 0 || sw == 0 || sh == 0) {
        return 1;
    }

    // Fast path 1: 1:1 non-flipped same-format same-orientation copy (full or partial rect!) via GPU Copy Engine
    bool same_fmt = (src.color_layout[0]->mtl_pixel_format == dst.color_layout[0]->mtl_pixel_format);
    if (same_fmt && src.is_default_window == dst.is_default_window &&
        src.color_buf[0]->gpu_va != dst.color_buf[0]->gpu_va &&
        sw > 0 && sh > 0 && dw == sw && dh == sh &&
        sx0 >= 0 && sy0 >= 0 && dx0 >= 0 && dy0 >= 0 &&
        sx0 + sw <= (int32_t)src.width && sy0 + sh <= (int32_t)src.height &&
        dx0 + dw <= (int32_t)dst.width && dy0 + dh <= (int32_t)dst.height && ctx->gpu_ready) {
        if (batch_needs_flush_for_draw(ctx)) {
            nvgl_context_flush_batch_async(ctx);
        }
        if (batch_ensure_started(ctx)) {
            if (ctx->batch_pending_ce_barrier) {
                nvmtl_emit_copy_barrier(&ctx->dev->hw_info, &ctx->batch_pb);
                nvmtl_emit_cb_prologue(&ctx->dev->hw_info, &ctx->batch_pb, true, true, false, false, false, false);
                ctx->batch_pending_ce_barrier = false;
            }
            uint32_t cs_sy = src.is_default_window ? (uint32_t)((int32_t)src.height - (sy0 + sh)) : (uint32_t)sy0;
            uint32_t cs_dy = dst.is_default_window ? (uint32_t)((int32_t)dst.height - (dy0 + dh)) : (uint32_t)dy0;

            NVMTLCopySurface cs_src = {};
            cs_src.is_buffer = false;
            cs_src.gpu_va = src.color_buf[0]->gpu_va;
            cs_src.layout = src.color_layout[0];
            cs_src.mip_level = src.color_mip[0];
            cs_src.slice = src.color_slice[0];
            cs_src.x = (uint32_t)sx0;
            cs_src.y = cs_sy;

            NVMTLCopySurface cs_dst = {};
            cs_dst.is_buffer = false;
            cs_dst.gpu_va = dst.color_buf[0]->gpu_va;
            cs_dst.layout = dst.color_layout[0];
            cs_dst.mip_level = dst.color_mip[0];
            cs_dst.slice = dst.color_slice[0];
            cs_dst.x = (uint32_t)dx0;
            cs_dst.y = cs_dy;

            nvmtl_emit_barrier(&ctx->dev->hw_info, &ctx->batch_pb);
            if (nvmtl_emit_copy_texture(&ctx->dev->hw_info, &ctx->batch_pb, &cs_src, &cs_dst, (uint32_t)dw, (uint32_t)dh, 1u) &&
                nvmtl_emit_copy_barrier(&ctx->dev->hw_info, &ctx->batch_pb) &&
                nvmtl_emit_cb_prologue(&ctx->dev->hw_info, &ctx->batch_pb, true, true, false, false, false, false)) {
                batch_add_read(ctx, src.color_buf[0]);
                batch_add_write(ctx, dst.color_buf[0]);
                ctx->batch_dirty_write_count = 0u;
                ctx->batch_draw_count++;
                return 1;
            }
        }
    }

    // Fast path 2: Hardware 3D GPU textured fullscreen-triangle blit (pipelined directly inside ctx->batch_pb!)
    if (src.color_buf[0]->gpu_va != dst.color_buf[0]->gpu_va &&
        ctx->gpu_ready && nvgl_ensure_blit_shaders(ctx->dev)) {
        ctx_ensure_tic_tsc_capacity(ctx, 2u, 2u);
        if (batch_needs_flush_for_draw(ctx)) {
            nvgl_context_flush_batch_async(ctx);
        }
        if (batch_ensure_started(ctx)) {
            if (ctx->batch_pending_ce_barrier) {
                nvmtl_emit_copy_barrier(&ctx->dev->hw_info, &ctx->batch_pb);
                nvmtl_emit_cb_prologue(&ctx->dev->hw_info, &ctx->batch_pb, true, true, false, false, false, false);
                ctx->batch_pending_ce_barrier = false;
            }
            bool blit_new_tic = false;
            bool blit_new_tsc = false;
            NVGLTicCacheEntry btkey = {};
            btkey.gpu_va = src.color_buf[0]->gpu_va;
            btkey.resource_id = src.color_buf[0]->resource_id;
            btkey.view_key = (src.color_mip[0] & 0xffu) | (1u << 8) | (0x2000u << 16);
            btkey.mtl_pixel_format = (uint32_t)src.color_layout[0]->mtl_pixel_format;
            btkey.width = src.color_layout[0]->width;
            btkey.height = src.color_layout[0]->height;
            btkey.depth_or_layers = 1u;
            btkey.row_stride_bytes = src.color_layout[0]->is_linear ? src.color_layout[0]->levels[0].row_stride_bytes : 0u;
            btkey.flags_mip_slice = 3u | ((src.color_layout[0]->mip_levels & 0xffu) << 4) |
                                    (src.color_layout[0]->is_linear ? (1u << 12) : 0u) |
                                    ((src.color_slice[0] & 0xffffu) << 16);
            uint32_t tic_slot = tic_cache_lookup(ctx, btkey);
            if (tic_slot == 0u) {
                NVMTLTextureViewDesc vd = {};
                vd.mtl_pixel_format = src.color_layout[0]->mtl_pixel_format;
                vd.view_type = NVMTL_VIEW_2D;
                vd.base_level = src.color_mip[0];
                vd.num_levels = 1u;
                vd.base_array_layer = src.color_slice[0];
                vd.array_len = 1u;
                vd.swizzle[0] = NVMTL_SWIZZLE_R;
                vd.swizzle[1] = NVMTL_SWIZZLE_G;
                vd.swizzle[2] = NVMTL_SWIZZLE_B;
                vd.swizzle[3] = NVMTL_SWIZZLE_A;
                NVMTLTicDesc tic = {};
                if (nvmtl_texture_pack_tic(&ctx->dev->hw_info, src.color_layout[0], &vd, src.color_buf[0]->gpu_va, &tic)) {
                    tic_slot = tic_cache_insert(ctx, btkey, tic, &blit_new_tic);
                }
            }
            if (tic_slot != 0u) {
                NVGLTscCacheEntry bskey = {};
                bskey.flags = (1u << 3) | ((filter == GL_LINEAR) ? (1u << 4) : 0u);
                uint32_t tsc_slot = tsc_cache_lookup(ctx, bskey, nullptr);
                if (tsc_slot == 0u) {
                    NVMTLSamplerDesc sd = {};
                    sd.addr_u = NVMTL_ADDR_CLAMP_TO_EDGE;
                    sd.addr_v = NVMTL_ADDR_CLAMP_TO_EDGE;
                    sd.addr_w = NVMTL_ADDR_CLAMP_TO_EDGE;
                    sd.min_filter = (filter == GL_LINEAR) ? NVMTL_FILTER_LINEAR : NVMTL_FILTER_NEAREST;
                    sd.mag_filter = sd.min_filter;
                    sd.mip_filter = NVMTL_MIP_FILTER_NONE;
                    sd.max_anisotropy = 1u;
                    sd.normalized_coords = true;
                    NVMTLTscDesc tsc = {};
                    nvmtl_sampler_pack_tsc(&ctx->dev->hw_info, &sd, &tsc);
                    tsc_slot = tsc_cache_insert(ctx, bskey, tsc, &blit_new_tsc);
                }

                float u0 = (float)sx0 / (float)src.width;
                float u1 = (float)sx_end / (float)src.width;
                float v0 = src.is_default_window ? ((float)((int32_t)src.height - sy0) / (float)src.height)
                                                 : ((float)sy0 / (float)src.height);
                float v1 = src.is_default_window ? ((float)((int32_t)src.height - sy_end) / (float)src.height)
                                                 : ((float)sy_end / (float)src.height);

                int32_t x0 = dx0, x1 = dx1, y0 = dy0, y1 = dy1;
                if (x1 < x0) { std::swap(x0, x1); std::swap(u0, u1); }
                if (y1 < y0) { std::swap(y0, y1); std::swap(v0, v1); }

                size_t u_off = ctx->batch_uniform_off;
                float uv_rect[4] = {u0, v0, u1 - u0, v1 - v0};
                memcpy((uint8_t *)ctx->uniform_buf.cpu_ptr + u_off, uv_rect, sizeof(uv_rect));
                uint64_t blit_u_va = ctx->uniform_buf.gpu_va + u_off;
                ctx->batch_uniform_off = (u_off + 256u) & ~255ull;

                NVMTLRenderPassDesc rp = {};
                rp.render_width = dst.width;
                rp.render_height = dst.height;
                rp.layer_count = 1;
                rp.sample_count = 1;
                rp.color_count = 1;
                rp.color[0].enabled = true;
                rp.color[0].layout = dst.color_layout[0];
                rp.color[0].gpu_va = dst.color_buf[0]->gpu_va;
                rp.color[0].mip_level = dst.color_mip[0];
                rp.color[0].base_slice = dst.color_slice[0];
                rp.color[0].slice_count = 1;
                rp.color[0].load_action = NVMTL_LOAD_LOAD;

                NVMTLRenderPipelineHW pipe = {};
                pipe.rasterization_enabled = true;
                pipe.opengl_mode = true;
                pipe.sample_count = 1;
                pipe.color_count = 1;
                pipe.vertex_shader.enabled = true;
                pipe.vertex_shader.hdr_gpu_va = ctx->dev->blit_vs_buf.gpu_va;
                pipe.vertex_shader.total_size = ctx->dev->blit_vs_size;
                pipe.vertex_shader.num_gprs = ctx->dev->blit_vs_gprs;
                pipe.fragment_shader.enabled = true;
                pipe.fragment_shader.hdr_gpu_va = ctx->dev->blit_fs_buf.gpu_va;
                pipe.fragment_shader.total_size = ctx->dev->blit_fs_size;
                pipe.fragment_shader.num_gprs = ctx->dev->blit_fs_gprs;
                pipe.blend[0].write_mask = 0xfu;
                pipe.blend[0].blend_enable = false;

                NVMTLViewport vp = {};
                vp.origin_x = (double)x0;
                vp.width = (double)(x1 - x0);
                if (dst.is_default_window) {
                    vp.origin_y = (double)dst.height - (double)y1;
                    vp.height = (double)(y1 - y0);
                } else {
                    vp.origin_y = (double)y1;
                    vp.height = -(double)(y1 - y0);
                }
                vp.znear = 0.5;
                vp.zfar = 1.0;
                vp.opengl_mode = true;

                int32_t sc_x0 = std::max<int32_t>(0, x0);
                int32_t sc_x1 = std::min<int32_t>((int32_t)dst.width, x1);
                int32_t sc_y_top = dst.is_default_window ? ((int32_t)dst.height - y1) : y0;
                int32_t sc_y_bot = dst.is_default_window ? ((int32_t)dst.height - y0) : y1;
                sc_y_top = std::max<int32_t>(0, sc_y_top);
                sc_y_bot = std::min<int32_t>((int32_t)dst.height, sc_y_bot);
                if (sc_x1 <= sc_x0 || sc_y_bot <= sc_y_top) {
                    return 1;
                }
                NVMTLScissorRect sc = {(uint32_t)sc_x0, (uint32_t)sc_y_top,
                                       (uint32_t)(sc_x1 - sc_x0), (uint32_t)(sc_y_bot - sc_y_top)};

                NVMTLRasterState rs = {};
                rs.opengl_mode = true;
                rs.depth_clip = false;
                rs.point_size = 1.0f;
                rs.line_width = 1.0f;
                rs.fill_mode = NVMTL_FILL_SOLID;
                rs.cull_mode = NVMTL_CULL_NONE;
                rs.front_face = NVMTL_WINDING_CCW;

                NVMTLDepthStencilStateHW ds = {};

                NVMTLRootCbuf root_cb = {};
                root_cb.textures[0] = tic_slot;
                root_cb.samplers[0] = (tsc_slot << 20);

                const size_t cb0_step = (NV_ROOT_CBUF_TOTAL_SIZE + 255u) & ~255ull;
                uint64_t cb0_va = ctx->draw_cb0.gpu_va + ctx->batch_cb0_off;
                memcpy((uint8_t *)ctx->draw_cb0.cpu_ptr + ctx->batch_cb0_off, &root_cb, sizeof(root_cb));
                ctx->batch_cb0_off += cb0_step;

                uint32_t blit_sgen = __atomic_load_n(&ctx->dev->gl_shader_gen, __ATOMIC_ACQUIRE);
                bool blit_icache = (ctx->last_shader_gen != blit_sgen);
                if (blit_icache) ctx->last_shader_gen = blit_sgen;
                NVMTLPushBuf *pb = &ctx->batch_pb;
                bool ok = nvmtl_emit_barrier(&ctx->dev->hw_info, pb) &&
                          nvmtl_emit_cb_prologue(&ctx->dev->hw_info, pb, true, true, false, blit_icache, blit_new_tic, blit_new_tsc) &&
                          nvmtl_emit_render_pass_begin(&ctx->dev->hw_info, pb, &rp) &&
                          nvmtl_emit_render_pipeline(&ctx->dev->hw_info, pb, &pipe) &&
                          nvmtl_emit_viewport(&ctx->dev->hw_info, pb, 0u, &vp) &&
                          nvmtl_emit_scissor(&ctx->dev->hw_info, pb, 0u, &sc) &&
                          nvmtl_emit_raster_state(&ctx->dev->hw_info, pb, &rs) &&
                          nvmtl_emit_depth_stencil_state(&ctx->dev->hw_info, pb, &ds, 0u, 0u, false, false) &&
                          nvmtl_emit_bind_root_cbuf_graphics(&ctx->dev->hw_info,
                                                             pb,
                                                             cb0_va,
                                                             NVMTL_STAGE_BIT_VERTEX | NVMTL_STAGE_BIT_FRAGMENT) &&
                          nvmtl_emit_bind_cbuf_graphics(&ctx->dev->hw_info,
                                                        pb,
                                                        1u,
                                                        blit_u_va,
                                                        256u,
                                                        NVMTL_STAGE_BIT_VERTEX,
                                                        true) &&
                          nvmtl_emit_draw_primitives(&ctx->dev->hw_info, pb, NVMTL_PRIM_TRIANGLE, 0u, 3u, 1u, 0u);
                if (ok) {
                    batch_add_read(ctx, &ctx->dev->blit_vs_buf);
                    batch_add_read(ctx, &ctx->dev->blit_fs_buf);
                    batch_add_read(ctx, src.color_buf[0]);
                    batch_add_write(ctx, dst.color_buf[0]);
                    ctx->batch_dirty_write_count = 0u;
                    batch_mark_dirty_write(ctx, dst.color_buf[0]->resource_id);
                    ctx->batch_has_target = true;
                    ctx->batch_color_va[0] = dst.color_buf[0]->gpu_va;
                    ctx->batch_color_mip[0] = dst.color_mip[0];
                    ctx->batch_color_slice[0] = dst.color_slice[0];
                    ctx->batch_ds_va = 0u;
                    ctx->batch_ds_mip = 0u;
                    ctx->batch_ds_slice = 0u;
                    ctx->batch_width = dst.width;
                    ctx->batch_height = dst.height;
                    ctx->batch_color_count = 1u;
                    ctx->batch_state_valid = false;
                    ctx->batch_fs_root_cb_valid = false;
                    ctx->batch_draw_count++;
                    return 1;
                }
            }
        }
    }

    // CPU fallback path requires flushing any pending GPU writes first
    nvgl_context_flush_batch(ctx);
    if (!src.color_buf[0]->cpu_ptr || !dst.color_buf[0]->cpu_ptr) {
        return 0;
    }

    // General path: untile block-linear src/dst if needed, perform stretch/flip/swizzle, re-tile dst
    const NVMTLTextureLayout *sl = src.color_layout[0];
    const NVMTLTextureLayout *dl = dst.color_layout[0];
    std::vector<uint8_t> src_lin;
    std::vector<uint8_t> dst_lin;
    const uint8_t *sbase = (const uint8_t *)src.color_buf[0]->cpu_ptr;
    uint8_t *dbase = (uint8_t *)dst.color_buf[0]->cpu_ptr;
    uint32_t src_stride = sl->levels[0].row_stride_bytes;
    uint32_t dst_stride = dl->levels[0].row_stride_bytes;

    if (!sl->is_linear) {
        src_stride = src.width * 4u;
        src_lin.resize((size_t)src_stride * src.height);
        nvmtl_texture_cpu_download(sl,
                                   sbase,
                                   src.color_mip[0],
                                   src.color_slice[0],
                                   0u, 0u, 0u,
                                   src.width, src.height, 1u,
                                   src_lin.data(),
                                   src_stride,
                                   src_lin.size());
        sbase = src_lin.data();
    } else if (src_stride == 0) {
        src_stride = src.width * 4u;
    }

    if (!dl->is_linear) {
        dst_stride = dst.width * 4u;
        dst_lin.resize((size_t)dst_stride * dst.height);
        nvmtl_texture_cpu_download(dl,
                                   dbase,
                                   dst.color_mip[0],
                                   dst.color_slice[0],
                                   0u, 0u, 0u,
                                   dst.width, dst.height, 1u,
                                   dst_lin.data(),
                                   dst_stride,
                                   dst_lin.size());
        dbase = dst_lin.data();
    } else if (dst_stride == 0) {
        dst_stride = dst.width * 4u;
    }

    bool src_bgra = (sl->mtl_pixel_format == 80u || sl->mtl_pixel_format == 81u);
    bool dst_bgra = (dl->mtl_pixel_format == 80u || dl->mtl_pixel_format == 81u);

    int32_t x_min = std::min(dx0, dx1);
    int32_t x_max = std::max(dx0, dx1);
    int32_t y_min = std::min(dy0, dy1);
    int32_t y_max = std::max(dy0, dy1);

    for (int32_t dy = y_min; dy < y_max; ++dy) {
        if (dy < 0 || dy >= (int32_t)dst.height) continue;
        float ty = ((float)(dy - dy0) + 0.5f) / (float)dh;
        int32_t sy = (int32_t)floorf((float)sy0 + ty * (float)sh);
        if (sy < 0 || sy >= (int32_t)src.height) continue;

        int32_t smy = src.is_default_window ? ((int32_t)src.height - 1 - sy) : sy;
        int32_t dmy = dst.is_default_window ? ((int32_t)dst.height - 1 - dy) : dy;
        const uint8_t *srow = sbase + (size_t)smy * src_stride;
        uint8_t *drow = dbase + (size_t)dmy * dst_stride;

        for (int32_t dx = x_min; dx < x_max; ++dx) {
            if (dx < 0 || dx >= (int32_t)dst.width) continue;
            float tx = ((float)(dx - dx0) + 0.5f) / (float)dw;
            int32_t sx = (int32_t)floorf((float)sx0 + tx * (float)sw);
            if (sx < 0 || sx >= (int32_t)src.width) continue;

            const uint8_t *sp = srow + (size_t)sx * 4u;
            uint8_t *dp = drow + (size_t)dx * 4u;
            if (src_bgra == dst_bgra) {
                memcpy(dp, sp, 4u);
            } else {
                dp[0] = sp[2];
                dp[1] = sp[1];
                dp[2] = sp[0];
                dp[3] = sp[3];
            }
        }
    }

    if (!dl->is_linear) {
        nvmtl_texture_cpu_upload(dl,
                                 dst.color_buf[0]->cpu_ptr,
                                 dst.color_mip[0],
                                 dst.color_slice[0],
                                 0u, 0u, 0u,
                                 dst.width, dst.height, 1u,
                                 dst_lin.data(),
                                 dst_stride,
                                 dst_lin.size());
    }

    return 1;
}

// ============================================================================
// 25-Entry Context Dispatch Table (GLEngine) + Immediate Primitive Buffer
// ============================================================================

extern "C" int nvgl_render_vertex_array_dispatch(NVGLContextRec *ctx,
                                                 uint32_t flags,
                                                 uint32_t mode,
                                                 int32_t first,
                                                 int32_t count,
                                                 uint32_t index_type,
                                                 const void *indices,
                                                 int32_t instance_count,
                                                 const void *indirect) {
    return nvgl_draw_core(ctx, flags, mode, first, count, index_type, indices, instance_count, indirect, false);
}

extern "C" bool nvgl_update_prim_buf_desc(NVGLContextRec *ctx) {
    if (!ctx) return false;
    NVGLPipelineProgramRec *vs_pp = resolve_stage_pipeline(ctx, 0);
    const uint32_t *pp = nullptr;
    if (vs_pp && vs_pp->gl_data) {
        pp = (const uint32_t *)rd_ptr(vs_pp->gl_data, 0x08);
        if (!pp) pp = (const uint32_t *)rd_ptr(vs_pp->gl_data, 0x10);
    }

    NVGLPrimBufDesc desc = {};
    uint32_t stride_bytes = 0u;
    uint32_t n = 0u;

    if (pp && (pp[0] == 0x8B31u || pp[0] == 0x8620u) && pp[6] >= 18u && pp[6] < 1000000u) {
        uint32_t total_tokens = pp[6];
        uint32_t attr_count = pp[6u * 2u];      // kPPSecAttrib = 6: w0 = count
        uint32_t attr_off = pp[6u * 2u + 1u];   // w1 = token offset
        for (uint32_t i = 0; i < attr_count && n < 31u; ++i) {
            uint32_t t = attr_off + i;
            if (t >= total_tokens) break;
            uint32_t w0 = pp[t * 2u];
            uint32_t w1 = pp[t * 2u + 1u];
            uint32_t kind_byte = (w0 >> 8) & 0xFFu;
            if (kind_byte == 0x44u || kind_byte == 0x48u) continue; // VertexID / InstanceID
            uint32_t comps = ((w0 >> 6) & 3u) + 1u;
            uint32_t gl_slot = w1 & 0x3Fu;
            uint32_t hw_loc = (w1 >= 0x10u) ? (w1 - 0x10u) : w1;
            if (hw_loc >= NVMTL_MAX_VERTEX_ATTRIBS) continue;
            uint32_t word = ((gl_slot & 0x3Fu) << 14) |
                            (((comps - 1u) & 7u) << 11) |
                            (0u << 8) | // float
                            ((stride_bytes >> 2) & 0xFFu);
            desc.attribs[n] = word;
            ctx->prim_hw_loc[n] = (uint8_t)hw_loc;
            ctx->prim_comps[n] = (uint8_t)comps;
            ctx->prim_byte_off[n] = (uint16_t)stride_bytes;
            stride_bytes += comps * 4u;
            ++n;
        }
    }

    if (n == 0u) {
        // Fallback: single vec4 position at slot 0
        desc.attribs[0] = (0u << 14) | (3u << 11) | (0u << 8) | 0u;
        ctx->prim_hw_loc[0] = 0u;
        ctx->prim_comps[0] = 4u;
        ctx->prim_byte_off[0] = 0u;
        stride_bytes = 16u;
        n = 1u;
    }

    desc.num_attribs = (uint8_t)n;
    desc.stride_dwords = (uint8_t)(stride_bytes >> 2);
    bool changed = (memcmp(&ctx->prim_desc0, &desc, sizeof(desc)) != 0);
    ctx->prim_desc0 = desc;
    ctx->prim_desc1 = desc;
    ctx->prim_stride_bytes = stride_bytes;
    ctx->prim_attrib_count = n;
    return changed;
}

static void nvgl_noop_dispatch(void) {}
static void *nvgl_begin_prim_buf(NVGLContextRec *ctx, uint32_t mode, int *count) {
    (void)mode;
    if (!ctx || !ctx->gpu_ready || !ctx->scratch_vbo.cpu_ptr) {
        if (count) *count = 0;
        return nullptr;
    }
    ctx_ensure_tic_tsc_capacity(ctx, 18u, 18u);
    if (batch_needs_flush_for_draw(ctx) ||
        (ctx->batch_active && ctx->batch_scratch_off + 512u * 1024u > slot_scratch_end(ctx))) {
        nvgl_context_flush_batch_async(ctx);
    }
    nvgl_context_reclaim_slot(ctx, ctx->cur_slot);
    if (!ctx->batch_active) {
        ctx->batch_scratch_off = slot_scratch_base(ctx);
    }
    nvgl_update_prim_buf_desc(ctx);
    uint32_t stride = ctx->prim_stride_bytes ? ctx->prim_stride_bytes : 16u;
    size_t s_end = slot_scratch_end(ctx);
    size_t avail = (ctx->batch_scratch_off < s_end) ? (s_end - ctx->batch_scratch_off) : 0u;
    int max_verts = (int)((avail / 2u) / stride); // leave 2nd half for GL_QUADS index expansion
    if (max_verts < 12) {
        nvgl_context_flush_batch_async(ctx);
        nvgl_context_reclaim_slot(ctx, ctx->cur_slot);
        ctx->batch_scratch_off = slot_scratch_base(ctx);
        avail = NVGL_SCRATCH_SLOT_SIZE;
        max_verts = (int)((avail / 2u) / stride);
        if (max_verts < 12) max_verts = 12;
    }
    int req = count ? *count : 0;
    if (req <= 0 || req > max_verts) {
        req = max_verts;
    } else if (req < 12) {
        req = 12;
    }
    if (count) *count = req;
    ctx->prim_buf_off = ctx->batch_scratch_off;
    void *ptr = (uint8_t *)ctx->scratch_vbo.cpu_ptr + ctx->prim_buf_off;
    NVGL_LOG("gldBeginPrimitiveBuffer(mode=0x%x req=%d stride=%u nattr=%u) -> %p",
             mode, req, stride, ctx->prim_attrib_count, ptr);
    return ptr;
}
static void nvgl_end_prim_buf(NVGLContextRec *ctx, uint32_t flags, uint32_t mode, int count) {
    if (!ctx || count <= 0) return;
    nvgl_draw_core(ctx, flags, mode, 0, count, 0u, nullptr, 1, nullptr, true);
}

extern "C" void nvgl_populate_dispatch_table(void **table) {
    if (!table) return;
    for (int i = 0; i < 25; ++i) {
        table[i] = (void *)&nvgl_noop_dispatch;
    }
    table[0] = (void *)&nvgl_clear_dispatch;
    table[20] = (void *)&nvgl_begin_prim_buf;
    table[21] = (void *)&nvgl_end_prim_buf;
    table[22] = (void *)&nvgl_begin_prim_buf;
    table[23] = (void *)&nvgl_end_prim_buf;
    table[24] = (void *)&nvgl_render_vertex_array_dispatch;
}
