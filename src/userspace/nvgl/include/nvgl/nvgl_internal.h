//
// nvgl_internal.h
// NVGLDriver - Native macOS OpenGL GLD driver directly over NVGeForce.kext (zero Metal)
//

#ifndef NVGL_INTERNAL_H
#define NVGL_INTERNAL_H

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <IOSurface/IOSurfaceRef.h>
#include <OpenGL/gl3.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nvair2nir/nvair2nir.h"
#include "nvgl/nvgl_ioaccel.h"
#include "nvmtl/nvmtl_hw.h"
#include "nvpp2nir/nvpp2nir.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NVGL_EXPORT __attribute__((visibility("default")))

// Debug logging gated by NVGL_DEBUG=1 env var (fast inline cached check on hot path)
extern int g_nvgl_debug_cached;
bool nvgl_debug_enabled(void);
#define NVGL_LOG(fmt, ...)                                                    \
    do {                                                                      \
        if (__builtin_expect(g_nvgl_debug_cached != 0 && nvgl_debug_enabled(), 0)) { \
            fprintf(stderr, "[NVGL] " fmt "\n", ##__VA_ARGS__);               \
            fflush(stderr);                                                   \
        }                                                                     \
    } while (0)

// CGL error codes returned by gld* entry points
#define NVGL_CGL_NO_ERROR 0
#define NVGL_CGL_BAD_ATTRIBUTE 10000
#define NVGL_CGL_BAD_PROPERTY 10001
#define NVGL_CGL_BAD_PIXELFMT 10002
#define NVGL_CGL_BAD_RENDERER_ID 10003
#define NVGL_CGL_BAD_CONTEXT 10004
#define NVGL_CGL_BAD_DRAWABLE 10005  // 0x2715
#define NVGL_CGL_BAD_DISPLAY 10006
#define NVGL_CGL_BAD_STATE 10007
#define NVGL_CGL_BAD_VALUE 10008
#define NVGL_CGL_BAD_MATCH 10009     // 0x2719 / 0x271c
#define NVGL_CGL_BAD_ALLOC 10012
#define NVGL_CGL_BAD_CONTEXT_GLD 0x271e

// WindowServer callbacks passed into gldInitializeLibrary by GLEngine / OpenGL.framework
typedef int (*GLDFlushSurfaceFn)(uint32_t cid,
                                 uint32_t wid,
                                 uint32_t sid,
                                 const int32_t *swap_rect,
                                 int height_or_0,
                                 int swap_interval,
                                 uint32_t buffer_idx);
typedef int (*GLDSetSurfaceFn)(uint32_t cid,
                               uint32_t wid,
                               uint32_t *sid_inout,
                               uint32_t mode_flags,
                               uint32_t depth_mode);

typedef struct NVGLLibraryState {
    pthread_mutex_t lock;
    bool initialized;
    uint32_t display_mask;
    uint32_t accelerators[32];
    GLDFlushSurfaceFn flush_surface_cb;
    GLDSetSurfaceFn set_surface_cb;
} NVGLLibraryState;

extern NVGLLibraryState g_nvgl_lib;

// Forward declarations of GLD driver objects
typedef struct NVGLDeviceRec NVGLDeviceRec;
typedef struct NVGLShareGroupRec NVGLShareGroupRec;
typedef struct NVGLContextRec NVGLContextRec;
typedef struct NVGLBufferRec NVGLBufferRec;
typedef struct NVGLTextureRec NVGLTextureRec;
typedef struct NVGLSamplerRec NVGLSamplerRec;
typedef struct NVGLPipelineProgramRec NVGLPipelineProgramRec;
typedef struct NVGLProgramRec NVGLProgramRec;
typedef struct NVGLVertexArrayRec NVGLVertexArrayRec;
typedef struct NVGLFramebufferRec NVGLFramebufferRec;
typedef struct NVGLQueryRec NVGLQueryRec;
typedef struct NVGLFenceRec NVGLFenceRec;

// Pixel format node returned by gldChoosePixelFormat (0x38 bytes, exact Apple ABI)
typedef struct NVGLPixelFormatNode {
    struct NVGLPixelFormatNode *next;  // +0x00
    uint32_t renderer_id;              // +0x08
    uint32_t mode_flags;               // +0x0c (bit 0x2=window, 0x8=doublebuf, etc.)
    uint32_t aux_flags;                // +0x10
    uint32_t color_mode;               // +0x14
    uint32_t accum_mode;               // +0x18
    uint32_t depth_mode;               // +0x1c (1=0bit, 0x1000=24bit)
    uint32_t stencil_mode;             // +0x20 (1=0bit, 0x80=8bit)
    uint16_t aux_buffers;              // +0x24
    uint16_t sample_buffers;           // +0x26
    uint16_t samples;                  // +0x28
    uint16_t sample_count;             // +0x2a
    uint32_t sample_alpha;             // +0x2c
    uint8_t flag30;                    // +0x30
    uint8_t flag31;                    // +0x31
    uint16_t pad32;                    // +0x32
    uint32_t display_mask;             // +0x34
} NVGLPixelFormatNode;
_Static_assert(sizeof(NVGLPixelFormatNode) == 0x38, "NVGLPixelFormatNode must be 0x38 bytes");

// GLTDimensionsRec output from gldAttachDrawable
typedef struct GLTDimensionsRec {
    uint32_t width;
    uint32_t height;
} GLTDimensionsRec;

#define NVGL_MAX_REG_DRAWABLES 64

typedef struct NVGLRegDrawable {
    uint32_t sid;
    uint32_t gl_format;
    uint32_t gl_type;
    uint32_t width;
    uint32_t height;
    IOSurfaceRef front_iosurf;
    bool in_use;
} NVGLRegDrawable;

// Apple GLEngine immediate/primitive-buffer vertex submit descriptor (0x80 bytes, pointed to by ctx_cfg +0x208/+0x210)
typedef struct NVGLPrimBufDesc {
    uint8_t num_attribs;
    uint8_t pad01;
    uint8_t stride_dwords;
    uint8_t pad03;
    uint32_t attribs[31];
} NVGLPrimBufDesc;
_Static_assert(sizeof(NVGLPrimBufDesc) == 0x80, "NVGLPrimBufDesc must be 0x80 bytes");

// Device object (gldCreateDevice)
struct NVGLDeviceRec {
    NVGLDevice *ioaccel_dev;
    NVPPCompiler *pp_compiler;
    NVAirCompiler *air_compiler;
    pthread_mutex_t air_lock;
    io_service_t accelerator_port;
    NVMTLDeviceInfo hw_info;
    NVAirDeviceDesc air_desc;
    uint32_t display_mask;
    uint32_t device_index;
    uint32_t renderer_id;
    uint64_t registry_id;
    uint32_t vram_mb;
    char chip_name[128];
    char vendor_name[64];
    char version_suffix[64];
    char device_short[64];
    char cl_driver_version[64];
    char cl_device_profile[32];
    char cl_device_version[64];
    char cl_opencl_c_version[64];
    char cl_extensions[512];
    char shader_cache_dir[256];
    pthread_mutex_t drawable_lock;
    NVGLRegDrawable reg_drawables[NVGL_MAX_REG_DRAWABLES];

    // Active contexts registered on this device (for safe batch flush on buffer/texture mutation or destroy)
    pthread_mutex_t ctx_lock;
    NVGLContextRec *active_ctxs[32];
    uint32_t active_ctx_count;

    // Per-device sysmem + GDDR6 VRAM buffer recycle pools for zero-stall streaming & region resizes
    pthread_mutex_t buf_pool_lock;
    NVGLBuffer buf_pool[256];
    uint32_t buf_pool_count;
    NVGLBuffer vram_buf_pool[128];
    uint32_t vram_buf_pool_count;

    // Device-wide append-only GDDR6 VRAM shader + rodata slabs for OpenCL
    pthread_mutex_t cl_slab_lock;
    NVGLBuffer cl_shader_slabs[32];
    uint32_t cl_shader_slab_count;
    size_t cl_shader_slab_off;

    // Monotonic shader generation counter for selective I-cache invalidation on GL batches
    uint32_t gl_shader_gen;

    // Cached GPU hardware blit shaders (fullscreen triangle VS + textured FS, zero Metal)
    pthread_mutex_t blit_lock;
    bool blit_shaders_attempted;
    bool blit_shaders_ready;
    NVGLBuffer blit_vs_buf;
    NVGLBuffer blit_fs_buf;
    uint32_t blit_vs_size;
    uint32_t blit_fs_size;
    uint8_t blit_vs_gprs;
    uint8_t blit_fs_gprs;
};

// Share group object (gldCreateShareGroup)
struct NVGLShareGroupRec {
    NVGLDeviceRec *dev;
    void *gl_share_state;
    pthread_mutex_t lock;
};

// Buffer object (gldCreateBuffer)
struct NVGLBufferRec {
    NVGLShareGroupRec *sg;
    void *gl_state;       // GLEngine GLDBufferStateRec* (+0x00 data, +0x08 alloc_size, +0x10 size, +0x18 usage)
    void *gl_plugin_data; // +0x00 uint32_t dirty_flags
    NVGLBuffer gpu_buf;
    bool gpu_valid;
    bool gpu_written;
    size_t capacity;
    size_t size;
    uint32_t dynamic_writes;
};

// Texture object (gldCreateTexture)
struct NVGLTextureRec {
    NVGLShareGroupRec *sg;
    void *gl_state;       // GLEngine GLDTextureStateRec*
    void *gl_plugin_data; // +0x00 tex_buffer, +0x14 dirty_flags
    uint32_t target_kind; // low 4 bits of gl_state+0x00
    uint32_t gl_internal_format;
    uint32_t gl_format;
    uint32_t gl_type;
    uint64_t mtl_pixel_format;
    uint32_t cl_channel_order;
    uint32_t cl_channel_type;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t mip_levels;
    uint32_t samples;
    bool is_linear;
    bool is_iosurface;
    bool has_cpu_upload;
    IOSurfaceRef iosurface;
    uint32_t iosurface_plane;
    NVMTLTextureLayout layout;
    NVGLBuffer gpu_buf;
    bool gpu_valid;
};

// Sampler object (gldCreateSampler)
struct NVGLSamplerRec {
    NVGLShareGroupRec *sg;
    void *gl_state;
};

// Pipeline Program (individual stage VS / FS / GS / TCS / TES)
struct NVGLPipelineProgramRec {
    NVGLShareGroupRec *sg;
    void *gl_data;      // +0x08 ppstream, +0x10 ir, +0x68 attrib_bindings
    uint32_t *dirty_ptr;
    NVPPStage stage;
    bool compiled;
    bool compile_failed;
    NVPPShaderResult *compiled_shader;
    NVGLBuffer code_buf; // 128B SPH + SASS in GPU memory
    bool code_buf_valid;
    uint64_t sph_gpu_va;
    uint64_t rodata_gpu_va;
    uint32_t num_gprs;
    uint32_t total_code_size;
    bool writes_depth;
    uint32_t num_const_vec4;
    uint32_t const_vec4_offset;
};

// Program object (gldCreateProgram: container of up to 5 stages + uniform data)
struct NVGLProgramRec {
    NVGLShareGroupRec *sg;
    void *gl_state;       // +0x00 active_stages_mask, +0x20 uniform_data, +0x28 uniform_vec4_count
    NVGLPipelineProgramRec **gl_stages; // array[5] managed by GLEngine
};

// Vertex Array Object (gldCreateVertexArray)
struct NVGLVertexArrayRec {
    NVGLShareGroupRec *sg;
    void *gl_state;   // 32 * 0x18 attribs + 0x300 enabled_mask
    void *gl_buffers; // 32 * NVGLBufferRec* + 0x100 ebo + 0x108 dirty_mask + 0x110 dirty_attrib_mask
};

// Framebuffer Object (gldCreateFramebuffer)
struct NVGLFramebufferRec {
    NVGLShareGroupRec *sg;
    void *gl_state;       // +0xa0 draw_buffers[8], +0xb0 read_buf, +0xb2 w, +0xb4 h, +0xc0 mask
    void *gl_attachments; // +0x00 color[8], +0x40 depth, +0x48 stencil, +0x50 dirty, +0x51 incomplete
    uint32_t width;
    uint32_t height;
    bool complete;
};

// Query object (gldCreateQuery)
struct NVGLQueryRec {
    NVGLShareGroupRec *sg;
    uint32_t type;
    uint64_t result;
    bool ready;
};

// Fence object (gldCreateFence)
struct NVGLFenceRec {
    NVGLShareGroupRec *sg;
    bool signaled;
    uint32_t status;      // 0=QUEUED, 1=SUBMITTED, 2=RUNNING, 3=COMPLETE
    void *cl_queue;       // NVGLCLQueueRec* (opaque here)
    uint64_t seq;         // queue submission sequence number
    uint64_t timestamps[4]; // [0]=START, [1]=END, [2]=QUEUED, [3]=SUBMIT (mach_absolute_time ticks)
};

// Attached WindowServer / Offscreen Drawable state on a context
typedef struct NVGLAttachedDrawable {
    bool attached;
    uint32_t type; // 0x36=window, 0x50=surface, 0x5a=texture
    uint32_t cid;
    uint32_t wid;
    uint32_t sid;
    uint32_t options;
    uint32_t width;
    uint32_t height;
    uint32_t surface_width;
    uint32_t surface_height;
    bool double_buffered;
    uint32_t front_idx; // 0 or 1
    uint32_t back_idx;  // 1 or 0
    NVGLDrawable *ioaccel_drawable;

    // Color buffers (front=0, back=1) wrapped directly from WindowServer IOSurfaces (linear)
    IOSurfaceRef color_iosurf[2];
    NVGLBuffer color_buf[2];
    NVMTLTextureLayout color_layout[2];
    bool color_valid[2];

    // Block-linear render color buffer (compatible with block-linear HW depth/stencil on NVIDIA 3D)
    NVGLBuffer render_color_buf;
    NVMTLTextureLayout render_color_layout;
    bool render_color_valid;

    // Software/GPU fallback offscreen color buffer if IOSurface unavailable (e.g. headless pbuffer)
    NVGLBuffer fallback_color_buf;
    NVMTLTextureLayout fallback_color_layout;
    bool fallback_color_valid;

    // Depth-stencil buffer (D24S8 / D32F_S8)
    NVGLBuffer ds_buf;
    NVMTLTextureLayout ds_layout;
    bool ds_valid;
    uint32_t ds_width;
    uint32_t ds_height;
} NVGLAttachedDrawable;

// Render target resolved for draw/clear/read
typedef struct NVGLResolvedTarget {
    bool valid;
    bool is_default_window; // true = top-left WindowServer surface (flip Y on viewport/readback)
    uint32_t width;
    uint32_t height;
    uint32_t color_count;
    const NVMTLTextureLayout *color_layout[NVMTL_MAX_COLOR_TARGETS];
    const NVGLBuffer *color_buf[NVMTL_MAX_COLOR_TARGETS];
    uint32_t color_mip[NVMTL_MAX_COLOR_TARGETS];
    uint32_t color_slice[NVMTL_MAX_COLOR_TARGETS];
    bool has_depth;
    bool has_stencil;
    const NVMTLTextureLayout *ds_layout;
    const NVGLBuffer *ds_buf;
    uint32_t ds_mip;
    uint32_t ds_slice;
} NVGLResolvedTarget;

#define NVGL_FRAME_SLOTS 3u
#define NVGL_PUSH_SLOT_SIZE (4u * 1024u * 1024u)
#define NVGL_CB0_SLOT_SIZE (2u * 1024u * 1024u)
#define NVGL_UNIFORM_SLOT_SIZE (4u * 1024u * 1024u)
#define NVGL_SCRATCH_SLOT_SIZE (16u * 1024u * 1024u)
#define NVGL_BATCH_HT_SIZE 1024u
#define NVGL_BATCH_HT_MASK (NVGL_BATCH_HT_SIZE - 1u)
#define NVGL_TIC_CACHE_SIZE 1024u
#define NVGL_TIC_CACHE_MASK (NVGL_TIC_CACHE_SIZE - 1u)
#define NVGL_TSC_CACHE_SIZE 512u
#define NVGL_TSC_CACHE_MASK (NVGL_TSC_CACHE_SIZE - 1u)

typedef struct NVGLTicCacheEntry {
    uint64_t gpu_va;
    uint32_t resource_id;
    uint32_t view_key;
    uint32_t mtl_pixel_format;
    uint32_t width;
    uint32_t height;
    uint32_t depth_or_layers;
    uint32_t row_stride_bytes;
    uint32_t flags_mip_slice; // target_kind | (mip_levels<<4) | (is_linear<<12) | (is_tbo<<13) | (base_slice<<16)
    uint32_t tic_slot;        // 0 = empty, 1..4095 = valid persistent slot
} NVGLTicCacheEntry;

typedef struct NVGLTscCacheEntry {
    uint8_t raw_samp[28]; // GLD sampler state bytes 0x00..0x1b (bytes 0x0e..0x0f zeroed)
    uint32_t flags;       // bit0=unnorm, bit1=no_mip, bit2=has_samp, bit3=blit_mode, bit4=blit_linear
    uint32_t tsc_slot;    // 0 = empty, 1..2047 = valid persistent slot
} NVGLTscCacheEntry;

typedef struct NVGLInflightSlot {
    uint64_t seq;
    uint32_t rids[512];
    uint32_t rid_count;
    NVGLBuffer retired_bufs[512];
    uint32_t retired_count;
} NVGLInflightSlot;

// Context object (gldCreateContext)
struct NVGLContextRec {
    NVGLShareGroupRec *sg;
    NVGLDeviceRec *dev;
    NVGLPixelFormatNode pf;
    void *gl_state;        // GLEngine GLDStateRec*
    void *gl_plugin_state; // GLEngine GLDPluginStateRec*

    // Two 0x80-byte primitive-buffer vertex submit descriptors pointed to by GLDContextConfigRec +0x208/+0x210
    NVGLPrimBufDesc prim_desc0;
    NVGLPrimBufDesc prim_desc1;
    uint32_t prim_stride_bytes;
    uint32_t prim_attrib_count;
    uint8_t prim_hw_loc[31];
    uint8_t prim_comps[31];
    uint16_t prim_byte_off[31];

    // Hardware channel + permanent pools (directly via NVGeForce.kext, zero Metal)
    NVGLCommandQueue *queue;
    NVGLBuffer tic_pool;
    NVGLBuffer tsc_pool;
    NVGLBuffer zero_page;
    NVGLBuffer draw_cb0;
    NVGLBuffer slm_buf;
    NVGLBuffer push_buf;
    NVGLBuffer uniform_buf; // Dynamic uniform / root-cbuf staging (sysmem)
    NVGLBuffer scratch_vbo; // Dynamic client-side vertex/index staging (sysmem)
    uint32_t channel_reset_gen;
    uint64_t slm_per_warp;
    uint64_t slm_per_tpc;
    bool slm_bound;
    bool channel_initialized;
    bool gpu_ready;

    // Context parameters (gldSetInteger / gldGetInteger)
    int32_t swap_interval;
    int32_t swap_limit;
    bool swap_rect_enabled;
    int32_t swap_rect[4];
    int32_t surface_opacity;
    int32_t surface_order;
    int32_t surface_backing_size[2];
    bool surface_backing_size_enabled;
    uint32_t last_error;

    // Drawable state
    NVGLAttachedDrawable drawable;

    // Draw/read dirty masks
    uint32_t draw_dirty;
    uint32_t read_dirty;

    // Batched GPU command buffer state (accumulates clears + draws into 1 submission per flush/present)
    NVMTLPushBuf batch_pb;
    bool batch_active;
    uint32_t batch_draw_count;
    size_t batch_cb0_off;
    size_t batch_uniform_off;
    size_t batch_scratch_off;
    size_t prim_buf_off;
    uint32_t tic_pool_next;
    uint32_t tsc_pool_next;
    bool batch_need_tic_inval;
    bool batch_need_tsc_inval;
    uint32_t last_shader_gen;
    bool batch_has_sysmem_read;
    bool batch_has_sysmem_write;
    bool batch_has_target;
    uint64_t batch_color_va[NVMTL_MAX_COLOR_TARGETS];
    uint32_t batch_color_mip[NVMTL_MAX_COLOR_TARGETS];
    uint32_t batch_color_slice[NVMTL_MAX_COLOR_TARGETS];
    uint64_t batch_ds_va;
    uint32_t batch_ds_mip;
    uint32_t batch_ds_slice;
    uint32_t batch_width;
    uint32_t batch_height;
    uint32_t batch_color_count;
    NVGLBuffer batch_reads[480];
    uint32_t batch_read_count;
    NVGLBuffer batch_writes[480];
    uint32_t batch_write_count;
    uint32_t batch_dirty_writes[64];
    uint32_t batch_dirty_write_count;
    NVGLBuffer batch_retired_bufs[512];
    uint32_t batch_retired_count;

    // 2-slot double-buffered async in-flight frame ring (overlaps CPU encoding with GPU execution)
    NVGLInflightSlot inflight[NVGL_FRAME_SLOTS];
    uint32_t cur_slot;

    // O(1) generation-stamped hash tables for batch resource deduplication (zero-cost reset per batch)
    uint32_t batch_ht_gen;
    uint32_t batch_read_ht_gen[NVGL_BATCH_HT_SIZE];
    uint32_t batch_read_ht_rid[NVGL_BATCH_HT_SIZE];
    uint32_t batch_write_ht_gen[NVGL_BATCH_HT_SIZE];
    uint32_t batch_write_ht_rid[NVGL_BATCH_HT_SIZE];

    // Persistent deduplicated TIC/TSC descriptor caches (slots 1..4095 / 1..2047)
    NVGLTicCacheEntry tic_cache[NVGL_TIC_CACHE_SIZE];
    NVGLTscCacheEntry tsc_cache[NVGL_TSC_CACHE_SIZE];

    // Pre-initialized root cbuf template (all UBO slots -> zero_page)
    NVMTLRootCbuf root_cb_template;

    // Redundant-state elimination cache within the active batch
    bool batch_state_valid;
    NVMTLRenderPipelineHW batch_pipe;
    NVMTLViewport batch_vp;
    NVMTLScissorRect batch_sc;
    NVMTLRasterState batch_rs;
    NVMTLDepthStencilStateHW batch_ds;
    bool batch_ds_has_depth;
    bool batch_ds_has_stencil;
    NVMTLRootCbuf batch_root_cb;
    NVMTLRootCbuf batch_fs_root_cb;
    bool batch_fs_root_cb_valid;
    bool batch_pending_ce_barrier;
    uint32_t batch_bound_tex_mask;
    uint32_t batch_vs_ubo_mask;
    uint32_t batch_fs_ubo_mask;
    const void *batch_bound_tex[16];
    uint32_t batch_bound_tex_rid[16];
    uint32_t batch_bound_tex_mip[16];
    const void *batch_bound_samp[16];
    uint32_t batch_bound_samp_hash[16];
    uint64_t batch_stream_va[16];
    uint64_t batch_stream_sz[16];
    uint32_t batch_stream_stride[16];
    uint32_t batch_stream_div[16];
    bool batch_stream_active[16];
    uint64_t batch_vs_u_va;
    size_t batch_vs_u_off;
    uint32_t batch_vs_u_bytes;
    uint64_t batch_fs_u_va;
    size_t batch_fs_u_off;
    uint32_t batch_fs_u_bytes;
    uint64_t batch_vs_ubo_va[6];
    uint32_t batch_vs_ubo_sz[6];
    uint64_t batch_fs_ubo_va[6];
    uint32_t batch_fs_ubo_sz[6];
};

// Format conversion helpers (nvgl_objects.cpp)
uint64_t nvgl_gl_to_mtl_format(uint32_t gl_internal_fmt, uint32_t gl_fmt, uint32_t gl_type);
void nvgl_mtl_format_to_cl_image_format(uint64_t mtl_fmt, uint32_t *out_order, uint32_t *out_type);
uint64_t nvgl_cl_image_format_to_mtl(uint32_t cld_order,
                                     uint32_t cld_type,
                                     uint32_t *out_cl_order,
                                     uint32_t *out_cl_type);
bool nvgl_cl_fence_is_complete(NVGLFenceRec *fence);
uint32_t nvgl_gl_vertex_to_mtl_format(uint16_t gl_type, int8_t size, uint8_t normalized, bool is_integer);
uint32_t nvgl_gl_type_bytes(uint16_t gl_type);

// Internal helpers across compilation units
NVAirCompiler *nvgl_device_get_air_compiler(NVGLDeviceRec *dev);
bool nvgl_context_ensure_channel_init(NVGLContextRec *ctx);
bool nvgl_context_ensure_slm(NVGLContextRec *ctx, uint32_t slm_bytes_per_lane, bool *out_need_emit);
bool nvgl_context_flush_batch(NVGLContextRec *ctx);
bool nvgl_context_flush_batch_async(NVGLContextRec *ctx);
void nvgl_context_wait_all_inflight(NVGLContextRec *ctx);
bool nvgl_context_batch_uses_resource(const NVGLContextRec *ctx, uint32_t resource_id);
bool nvgl_device_resource_is_busy(NVGLDeviceRec *dev, uint32_t resource_id);
void nvgl_device_flush_resource(NVGLDeviceRec *dev, uint32_t resource_id);
bool nvgl_device_pool_alloc(NVGLDeviceRec *dev, size_t min_bytes, NVGLBuffer *out);
bool nvgl_device_vram_pool_alloc(NVGLDeviceRec *dev, size_t min_bytes, NVGLBuffer *out);
void nvgl_device_pool_recycle(NVGLDeviceRec *dev, NVGLBuffer buf);
bool nvgl_device_try_retire_resource(NVGLDeviceRec *dev, NVGLBuffer old_buf);
bool nvgl_batch_upload_buffer_subdata(NVGLContextRec *ctx,
                                      NVGLBufferRec *dst,
                                      size_t dst_off,
                                      const void *src_data,
                                      size_t size);
bool nvgl_batch_copy_buffer_subdata(NVGLContextRec *ctx,
                                    NVGLBufferRec *src,
                                    NVGLBufferRec *dst,
                                    size_t src_off,
                                    size_t dst_off,
                                    size_t size);
bool nvgl_download_vram_buffer(NVGLContextRec *ctx,
                               NVGLBufferRec *src,
                               void *dst_ptr,
                               size_t size);
bool nvgl_batch_upload_vram_tex_subimage(NVGLContextRec *ctx,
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
                                         size_t src_img_bytes);
bool nvgl_download_vram_tex_level(NVGLContextRec *ctx,
                                  NVGLTextureRec *tex,
                                  uint32_t level,
                                  uint32_t slice,
                                  void *dst_bytes,
                                  size_t dst_row_bytes,
                                  size_t dst_img_bytes);
bool nvgl_batch_append_present_copy(NVGLContextRec *ctx,
                                    const NVGLBuffer *src_buf,
                                    const NVMTLTextureLayout *src_layout,
                                    const NVGLBuffer *dst_buf,
                                    const NVMTLTextureLayout *dst_layout,
                                    uint32_t w,
                                    uint32_t h);
bool nvgl_pipeline_ensure_compiled(NVGLPipelineProgramRec *pp, NVGLDeviceRec *dev, NVPPStage stage);
void nvgl_texture_ensure_loaded(NVGLTextureRec *tex);
void nvgl_buffer_ensure_loaded(NVGLBufferRec *buf);
bool nvgl_resolve_draw_target(NVGLContextRec *ctx, NVGLResolvedTarget *out);
bool nvgl_resolve_read_target(NVGLContextRec *ctx, NVGLResolvedTarget *out);
void nvgl_drawable_release_resources(NVGLContextRec *ctx);
bool nvgl_drawable_ensure_depth_stencil(NVGLContextRec *ctx, uint32_t w, uint32_t h);

// Dispatch table functions implemented in nvgl_draw.cpp
bool nvgl_update_prim_buf_desc(NVGLContextRec *ctx);
void nvgl_clear_dispatch(NVGLContextRec *ctx, uint32_t mask);
int nvgl_render_vertex_array_dispatch(NVGLContextRec *ctx,
                                      uint32_t flags,
                                      uint32_t mode,
                                      int32_t first,
                                      int32_t count,
                                      uint32_t index_type,
                                      const void *indices,
                                      int32_t instance_count,
                                      const void *indirect);
void nvgl_populate_dispatch_table(void **table);

#ifdef __cplusplus
}
#endif

#endif // NVGL_INTERNAL_H
