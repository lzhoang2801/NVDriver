//
// nvmtl_hw.h
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NVMTL_HW_H
#define NVMTL_HW_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nvair2nir/nvair2nir.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NVMTL_MIN_SM 75u
#define NVMTL_MAX_COLOR_TARGETS NVAIR_MAX_COLOR_TARGETS
#define NVMTL_MAX_VIEWPORTS 16u
#define NVMTL_MESH_SHARED_LINE_BYTES 128u
#define NVMTL_MAX_OBJECT_SHARED_BYTES (((1u << 9) - 1u) * NVMTL_MESH_SHARED_LINE_BYTES)
#define NVMTL_MAX_MIP_LEVELS 16u
#define NVMTL_MAX_VERTEX_ATTRIBS 31u
#define NVMTL_MAX_VERTEX_STREAMS 31u
enum {
    NVMTL_MAX_2D_DIMENSION = 16384,
    NVMTL_MAX_3D_DIMENSION = 2048,
    NVMTL_MAX_ARRAY_LAYERS = 2048,
    NVMTL_CUBE_FACES = NV_TEXTURE_CUBE_FACES,
    NVMTL_SAMPLE_COORD_BITS = 4,
    NVMTL_SAMPLE_GRID = 1u << NVMTL_SAMPLE_COORD_BITS,
    NVMTL_LOGIC_OP_MASK = 15,
    NVMTL_WRITE_RED = 1u << 0,
    NVMTL_WRITE_GREEN = 1u << 1,
    NVMTL_WRITE_BLUE = 1u << 2,
    NVMTL_WRITE_ALPHA = 1u << 3,
    NVMTL_WRITE_ALL = NVMTL_WRITE_RED | NVMTL_WRITE_GREEN | NVMTL_WRITE_BLUE | NVMTL_WRITE_ALPHA,
};

#define NVMTL_TIC_SIZE 32u
#define NVMTL_TSC_SIZE 32u

#define NVMTL_KERNEL_CMD_GPFIFO_SUBMIT 0x00010000u
#define NVMTL_KERNEL_CMD_STAMP_RELEASE 0x00010001u
#define NVMTL_KERNEL_CMD_SYNC_RESOURCE 0x00010002u
#define NVMTL_KERNEL_CMD_REQUIRE_PTE_KINDS 0x00010003u
#define NVMTL_PTE_REQUIREMENTS_VERSION 1u
#define NVMTL_GPFIFO_FLAG_SYNC (1u << 0)

#define NVMTL_SYNC_OP_VID_TO_SYS 0u
#define NVMTL_SYNC_OP_SYS_TO_VID 1u
#define NVMTL_SYNC_FLAG_SLICE_LEVEL (1u << 0)

#define NVMTL_SUBMIT_FLAG_EXPLICIT_COH (1u << 0)
#define NVMTL_SUBMIT_FLAG_SYSMEM_READ (1u << 1)
#define NVMTL_SUBMIT_FLAG_SYSMEM_WRITE (1u << 2)
#define NVMTL_SUBMIT_FLAG_ASYNC_COPY (1u << 3)
#define NVMTL_SUBMIT_FLAG_COMPUTE_ONLY (1u << 4)
#define NVMTL_SUBMIT_FLAG_REUSE_CHANNEL (1u << 5)
#define NVMTL_SUBMIT_FLAG_INIT_CHANNEL (1u << 6)
#define NVMTL_SUBMIT_FLAG_NO_COMPUTE (1u << 7)
#define NVMTL_SUBMIT_FLAG_FRAGMENT_INTERLOCK (1u << 8)

#define NVMTL_STAGE_BIT_VERTEX (1u << 0)
#define NVMTL_STAGE_BIT_FRAGMENT (1u << 1)
#define NVMTL_STAGE_BIT_MESH (1u << 2)
#define NVMTL_STAGE_BIT_OBJECT (1u << 3)
#define NVMTL_STAGE_BIT_COMPUTE (1u << 4)
#define NVMTL_STAGE_BIT_TESSELLATION (1u << 5)

typedef enum NVMTLTextureDim {
    NVMTL_TEX_DIM_1D = 1,
    NVMTL_TEX_DIM_2D = 2,
    NVMTL_TEX_DIM_3D = 3,
} NVMTLTextureDim;

typedef enum NVMTLTextureViewType {
    NVMTL_VIEW_1D = 0,
    NVMTL_VIEW_2D = 1,
    NVMTL_VIEW_3D = 2,
    NVMTL_VIEW_3D_SLICED = 3,
    NVMTL_VIEW_CUBE = 4,
    NVMTL_VIEW_1D_ARRAY = 5,
    NVMTL_VIEW_2D_ARRAY = 6,
    NVMTL_VIEW_CUBE_ARRAY = 7,
} NVMTLTextureViewType;

typedef enum NVMTLSwizzle {
    NVMTL_SWIZZLE_ZERO = 0,
    NVMTL_SWIZZLE_ONE = 1,
    NVMTL_SWIZZLE_R = 2,
    NVMTL_SWIZZLE_G = 3,
    NVMTL_SWIZZLE_B = 4,
    NVMTL_SWIZZLE_A = 5,
} NVMTLSwizzle;

typedef enum NVMTLAddressMode {
    NVMTL_ADDR_CLAMP_TO_EDGE = 0,
    NVMTL_ADDR_MIRROR_CLAMP_TO_EDGE = 1,
    NVMTL_ADDR_REPEAT = 2,
    NVMTL_ADDR_MIRROR_REPEAT = 3,
    NVMTL_ADDR_CLAMP_TO_ZERO = 4,
    NVMTL_ADDR_CLAMP_TO_BORDER = 5,
    NVMTL_ADDR_CLAMP_TO_HALF_BORDER = 6,
} NVMTLAddressMode;

typedef enum NVMTLFilter {
    NVMTL_FILTER_NEAREST = 0,
    NVMTL_FILTER_LINEAR = 1,
} NVMTLFilter;

typedef enum NVMTLMipFilter {
    NVMTL_MIP_FILTER_NONE = 0,
    NVMTL_MIP_FILTER_NEAREST = 1,
    NVMTL_MIP_FILTER_LINEAR = 2,
} NVMTLMipFilter;

typedef enum NVMTLCompareFunc {
    NVMTL_CMP_NEVER = 0,
    NVMTL_CMP_LESS = 1,
    NVMTL_CMP_EQUAL = 2,
    NVMTL_CMP_LESS_EQUAL = 3,
    NVMTL_CMP_GREATER = 4,
    NVMTL_CMP_NOT_EQUAL = 5,
    NVMTL_CMP_GREATER_EQUAL = 6,
    NVMTL_CMP_ALWAYS = 7,
} NVMTLCompareFunc;

typedef enum NVMTLStencilOp {
    NVMTL_STENCIL_KEEP = 0,
    NVMTL_STENCIL_ZERO = 1,
    NVMTL_STENCIL_REPLACE = 2,
    NVMTL_STENCIL_INCR_CLAMP = 3,
    NVMTL_STENCIL_DECR_CLAMP = 4,
    NVMTL_STENCIL_INVERT = 5,
    NVMTL_STENCIL_INCR_WRAP = 6,
    NVMTL_STENCIL_DECR_WRAP = 7,
} NVMTLStencilOp;

typedef enum NVMTLBlendOp {
    NVMTL_BLEND_OP_ADD = 0,
    NVMTL_BLEND_OP_SUBTRACT = 1,
    NVMTL_BLEND_OP_REVERSE_SUBTRACT = 2,
    NVMTL_BLEND_OP_MIN = 3,
    NVMTL_BLEND_OP_MAX = 4,
} NVMTLBlendOp;

typedef enum NVMTLBlendFactor {
    NVMTL_BLEND_ZERO = 0,
    NVMTL_BLEND_ONE = 1,
    NVMTL_BLEND_SRC_COLOR = 2,
    NVMTL_BLEND_ONE_MINUS_SRC_COLOR = 3,
    NVMTL_BLEND_SRC_ALPHA = 4,
    NVMTL_BLEND_ONE_MINUS_SRC_ALPHA = 5,
    NVMTL_BLEND_DST_COLOR = 6,
    NVMTL_BLEND_ONE_MINUS_DST_COLOR = 7,
    NVMTL_BLEND_DST_ALPHA = 8,
    NVMTL_BLEND_ONE_MINUS_DST_ALPHA = 9,
    NVMTL_BLEND_SRC_ALPHA_SATURATE = 10,
    NVMTL_BLEND_BLEND_COLOR = 11,
    NVMTL_BLEND_ONE_MINUS_BLEND_COLOR = 12,
    NVMTL_BLEND_BLEND_ALPHA = 13,
    NVMTL_BLEND_ONE_MINUS_BLEND_ALPHA = 14,
    NVMTL_BLEND_SRC1_COLOR = 15,
    NVMTL_BLEND_ONE_MINUS_SRC1_COLOR = 16,
    NVMTL_BLEND_SRC1_ALPHA = 17,
    NVMTL_BLEND_ONE_MINUS_SRC1_ALPHA = 18,
} NVMTLBlendFactor;

typedef enum NVMTLPrimitiveType {
    NVMTL_PRIM_POINT = 0,
    NVMTL_PRIM_LINE = 1,
    NVMTL_PRIM_LINE_STRIP = 2,
    NVMTL_PRIM_TRIANGLE = 3,
    NVMTL_PRIM_TRIANGLE_STRIP = 4,
    NVMTL_PRIM_PATCH,
} NVMTLPrimitiveType;

typedef enum NVMTLIndexType {
    NVMTL_INDEX_UINT16 = 0,
    NVMTL_INDEX_UINT32 = 1,
} NVMTLIndexType;

typedef enum NVMTLCullMode {
    NVMTL_CULL_NONE = 0,
    NVMTL_CULL_FRONT = 1,
    NVMTL_CULL_BACK = 2,
} NVMTLCullMode;

typedef enum NVMTLWinding {
    NVMTL_WINDING_CW = 0,
    NVMTL_WINDING_CCW = 1,
} NVMTLWinding;

typedef enum NVMTLFillMode {
    NVMTL_FILL_SOLID = 0,
    NVMTL_FILL_LINES = 1,
    NVMTL_FILL_POINTS = 2,
} NVMTLFillMode;

typedef enum NVMTLLoadAction {
    NVMTL_LOAD_DONT_CARE = 0,
    NVMTL_LOAD_LOAD = 1,
    NVMTL_LOAD_CLEAR = 2,
} NVMTLLoadAction;

typedef enum NVMTLBorderColor {
    NVMTL_BORDER_TRANSPARENT_BLACK = 0,
    NVMTL_BORDER_OPAQUE_BLACK = 1,
    NVMTL_BORDER_OPAQUE_WHITE = 2,
    NVMTL_BORDER_CUSTOM = 3,
} NVMTLBorderColor;

typedef struct NVMTLZcullInfo {
    uint32_t widthAlignPixels;
    uint32_t heightAlignPixels;
    uint32_t pixelSquaresByAliquots;
    uint32_t aliquotTotal;
    uint32_t zcullRegionByteMultiplier;
    uint32_t zcullRegionHeaderSize;
    uint32_t zcullSubregionHeaderSize;
    uint32_t subregionCount;
    uint32_t subregionWidthAlignPixels;
    uint32_t subregionHeightAlignPixels;
} NVMTLZcullInfo;

enum {
    NVMTL_ZCULL_MAX_SUBREGIONS = 16,
    NVMTL_ZCULL_MAX_DWORDS = 31 + NVMTL_ZCULL_MAX_SUBREGIONS + 6 + 4,
    NVMTL_ZCULL_END_DWORDS = 4,
};

typedef struct NVMTLZcullLayout {
    uint32_t width;
    uint32_t height;
    uint32_t normalized;
    uint32_t aliquots;
    uint32_t size;
    uint32_t alignment;
    uint32_t count;
    uint32_t algorithm;
    uint32_t subregions[NVMTL_ZCULL_MAX_SUBREGIONS];
} NVMTLZcullLayout;

typedef struct NVMTLDeviceInfo {
    uint8_t sm;
    uint8_t matrix_k;
    uint16_t chipset;
    uint16_t cls_gpfifo;
    uint16_t cls_eng3d;
    uint16_t cls_compute;
    uint16_t cls_copy;
    uint16_t cls_eng2d;
    uint16_t cls_m2mf;
    uint32_t metal_shared_bytes;
    uint32_t tpc_count;
    uint64_t vram_bytes;
    char chip_name[64];
    uint64_t nv_dev_raw[40];
    NVMTLZcullInfo zcull;
    bool fragment_interlock;
} NVMTLDeviceInfo;

#define NVMTL_PIXEL_FORMAT_ARGB8_UNORM 84u

typedef struct NVMTLFormatInfo {
    uint64_t mtl_format;
    uint32_t pipe_format;
    uint32_t block_bytes;
    uint8_t block_width;
    uint8_t block_height;
    bool is_depth;
    bool is_stencil;
    bool is_srgb;
    bool is_compressed;
    bool is_integer;
    bool supports_storage;
    uint32_t rt_format;
    uint32_t zs_format;
} NVMTLFormatInfo;

typedef struct NVMTLTextureDesc {
    uint64_t mtl_pixel_format;
    NVMTLTextureDim dim;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t array_len;
    uint32_t mip_levels;
    uint32_t sample_count;
    bool linear;
    uint32_t explicit_row_stride_bytes;
} NVMTLTextureDesc;

typedef struct NVMTLTextureLevel {
    uint64_t offset_bytes;
    uint32_t row_stride_bytes;
    uint8_t gob_type;
    uint8_t x_log2;
    uint8_t y_log2;
    uint8_t z_log2;
} NVMTLTextureLevel;

typedef struct NVMTLTextureLayout {
    uint64_t mtl_pixel_format;
    uint32_t pipe_format;
    NVMTLTextureDim dim;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t array_len;
    uint32_t mip_levels;
    uint32_t sample_count;
    bool is_linear;
    uint8_t compressed_pte_kind;
    uint64_t size_bytes;
    uint64_t array_stride_bytes;
    uint32_t align_bytes;
    uint16_t tile_mode;
    uint8_t pte_kind;
    uint8_t sample_layout;
    NVMTLTextureLevel levels[NVMTL_MAX_MIP_LEVELS];
    uint64_t nil_image_raw[64];
    bool has_separate_stencil;
    uint64_t stencil_offset_bytes;
    uint64_t stencil_array_stride_bytes;
    NVMTLTextureLevel stencil_levels[NVMTL_MAX_MIP_LEVELS];
    uint64_t stencil_nil_image_raw[64];
} NVMTLTextureLayout;

typedef struct NVMTLTextureViewDesc {
    uint64_t mtl_pixel_format;
    NVMTLTextureViewType view_type;
    bool storage_access;
    uint32_t base_level;
    uint32_t num_levels;
    uint32_t base_array_layer;
    uint32_t array_len;
    NVMTLSwizzle swizzle[4];
    float min_lod_clamp;
} NVMTLTextureViewDesc;

typedef struct NVMTLTicDesc {
    uint32_t bits[8];
} NVMTLTicDesc;

typedef struct NVMTLSamplerDesc {
    NVMTLAddressMode addr_u;
    NVMTLAddressMode addr_v;
    NVMTLAddressMode addr_w;
    NVMTLFilter mag_filter;
    NVMTLFilter min_filter;
    NVMTLMipFilter mip_filter;
    uint32_t max_anisotropy;
    float lod_min_clamp;
    float lod_max_clamp;
    bool normalized_coords;
    bool compare_enable;
    NVMTLCompareFunc compare_func;
    NVMTLBorderColor border_color;
    bool force_seams_on_cubemaps;
    bool integer_border;
    uint32_t border_components[4];
    uint32_t reduction_filter;
    float lod_bias;
} NVMTLSamplerDesc;

typedef struct NVMTLTscDesc {
    uint32_t bits[8];
} NVMTLTscDesc;

typedef struct NVMTLRootCbuf {
    uint64_t buffers[NV_ROOT_CBUF_MAX_BUFFERS];
    uint64_t stage_region_va;
    uint32_t buffer_sizes[NV_ROOT_CBUF_MAX_BUFFERS];
    uint32_t pad1;
    uint32_t textures[NV_ROOT_CBUF_MAX_TEXTURES];
    uint32_t samplers[NV_ROOT_CBUF_MAX_SAMPLERS];
    union {
        uint32_t tg_offsets[NV_ROOT_CBUF_MAX_TG_BUFFERS];
        NVAirPatchDraw patch;
    };
    uint32_t grid_threads[4];
    uint32_t grid_groups[3];
    uint32_t mesh_grid_limit;
    uint32_t tg_threads[4];
    union {
        uint32_t base_draw[4];
        uint32_t group_origin[4];
    };
    union {
        uint32_t sample_locs[4];
        uint32_t dispatch_tg[4];
    };
    union {
        uint32_t sample_masks[NV_ROOT_CBUF_SAMPLE_MASK_WORDS];
        struct {
            uint32_t origin[2];
            uint32_t size[2];
        } stage_region;
    };
    uint64_t printf_buf;
    uint64_t rodata_va;
    uint32_t sample_count;
    uint8_t pad3[NV_ROOT_CBUF_INLINE_SAMPLERS_OFFSET - NV_ROOT_CBUF_SAMPLE_COUNT_OFFSET - sizeof(uint32_t)];
    uint32_t inline_samplers[NV_ROOT_CBUF_MAX_INLINE_SAMPLERS];
    uint32_t attribute_strides[NV_ROOT_CBUF_MAX_BUFFERS];
    uint32_t pad4;
} NVMTLRootCbuf;

typedef struct NVMTLViewport {
    double origin_x;
    double origin_y;
    double width;
    double height;
    double znear;
    double zfar;
    bool opengl_mode;
} NVMTLViewport;

typedef struct NVMTLScissorRect {
    uint32_t x;
    uint32_t y;
    uint32_t width;
    uint32_t height;
} NVMTLScissorRect;

typedef struct NVMTLColorAttachmentHW {
    bool enabled;
    bool is_compressed;
    const NVMTLTextureLayout *layout;
    uint64_t mtl_pixel_format;
    uint64_t gpu_va;
    uint32_t mip_level;
    uint32_t base_slice;
    uint32_t slice_count;
    NVMTLLoadAction load_action;
    double clear_color[4];
} NVMTLColorAttachmentHW;

typedef struct NVMTLDepthStencilAttachmentHW {
    bool has_depth;
    bool has_stencil;
    bool is_compressed;
    const NVMTLTextureLayout *layout;
    uint64_t gpu_va;
    uint32_t mip_level;
    uint32_t base_slice;
    uint32_t slice_count;
    bool stencil_is_compressed;
    const NVMTLTextureLayout *stencil_layout;
    uint64_t stencil_gpu_va;
    uint32_t stencil_mip_level;
    uint32_t stencil_base_slice;
    NVMTLLoadAction depth_load_action;
    NVMTLLoadAction stencil_load_action;
    float clear_depth;
    uint8_t clear_stencil;
} NVMTLDepthStencilAttachmentHW;

typedef struct NVMTLRenderPassDesc {
    uint32_t render_width;
    uint32_t render_height;
    uint32_t layer_count;
    uint32_t sample_count;
    uint32_t color_count;
    bool has_custom_sample_positions;
    uint8_t sample_pos_x[8];
    uint8_t sample_pos_y[8];
    NVMTLColorAttachmentHW color[NVMTL_MAX_COLOR_TARGETS];
    NVMTLDepthStencilAttachmentHW depth_stencil;
} NVMTLRenderPassDesc;

typedef struct NVMTLBlendAttachmentHW {
    bool blend_enable;
    NVMTLBlendOp rgb_op;
    NVMTLBlendOp alpha_op;
    NVMTLBlendFactor src_rgb;
    NVMTLBlendFactor dst_rgb;
    NVMTLBlendFactor src_alpha;
    NVMTLBlendFactor dst_alpha;
    uint8_t write_mask;
} NVMTLBlendAttachmentHW;

typedef struct NVMTLShaderBindHW {
    bool enabled;
    bool writes_depth;
    bool z_min_bounded;
    bool z_max_bounded;
    bool early_fragment_tests;
    bool uses_sample_shading;
    bool reads_interlock_ticket;
    bool writes_layer;
    bool writes_point_size;
    uint8_t clip_enable;
    uint8_t cull_enable;
    uint64_t hdr_gpu_va;
    uint64_t rodata_gpu_va;
    uint32_t total_size;
    uint8_t num_gprs;
    uint16_t local_size;
    uint32_t smem_size;
    uint32_t payload_smem_size;
    uint64_t gs_hdr_gpu_va;
    bool has_gs_sph;
    uint8_t mesh_topology;
    uint16_t max_vertices;
    uint16_t max_primitives;
} NVMTLShaderBindHW;

typedef struct NVMTLVertexAttribHW {
    bool enabled;
    uint32_t buffer_index;
    uint32_t offset;
    uint32_t mtl_vertex_format;
} NVMTLVertexAttribHW;

typedef struct NVMTLVertexStreamLayoutHW {
    bool enabled;
    uint32_t stride;
    bool per_instance;
    uint32_t divisor;
} NVMTLVertexStreamLayoutHW;

typedef struct NVMTLTessellationHW {
    NVMTLShaderBindHW vertex;
    NVMTLShaderBindHW control;
    uint8_t points;
    uint8_t index_bytes;
    uint8_t max_factor;
    bool enabled;
    bool quad;
    bool counter_clockwise;
    bool fractional_odd;
    bool fractional_even;
    bool power_of_two;
    bool per_patch;
    bool per_instance;
    bool scale_enabled;
} NVMTLTessellationHW;

typedef struct NVMTLRenderPipelineHW {
    NVMTLTessellationHW tessellation;
    NVMTLShaderBindHW vertex_shader;
    NVMTLShaderBindHW fragment_shader;
    NVMTLShaderBindHW object_shader;
    NVMTLShaderBindHW mesh_shader;
    bool rasterization_enabled;
    bool alpha_to_coverage;
    bool alpha_to_one;
    bool opengl_mode;
    bool logic_op_enable;
    uint8_t logic_op;
    bool point_size_output_vs;
    bool point_coord_lower_left;
    bool depth_stencil_write_disabled;
    NVAirStencilReference stencil_reference;
    uint16_t disabled_samples;
    uint32_t sample_count;
    uint32_t color_count;
    NVMTLBlendAttachmentHW blend[NVMTL_MAX_COLOR_TARGETS];
    uint32_t num_vertex_attribs;
    NVMTLVertexAttribHW vertex_attribs[NVMTL_MAX_VERTEX_ATTRIBS];
    NVMTLVertexStreamLayoutHW vertex_streams[NVMTL_MAX_VERTEX_STREAMS];
    NVAirRenderTargetFormats formats;
} NVMTLRenderPipelineHW;

typedef struct NVMTLStencilFaceHW {
    NVMTLCompareFunc compare;
    NVMTLStencilOp stencil_fail;
    NVMTLStencilOp depth_fail;
    NVMTLStencilOp depth_pass;
    uint8_t read_mask;
    uint8_t write_mask;
} NVMTLStencilFaceHW;

typedef struct NVMTLDepthStencilStateHW {
    bool depth_test_enable;
    bool depth_write_enable;
    NVMTLCompareFunc depth_compare;
    bool stencil_enable;
    NVMTLStencilFaceHW front;
    NVMTLStencilFaceHW back;
} NVMTLDepthStencilStateHW;

typedef struct NVMTLRasterState {
    NVMTLCullMode cull_mode;
    NVMTLWinding front_face;
    NVMTLFillMode fill_mode;
    bool provoking_vertex_last;
    bool depth_clip;
    bool opengl_mode;
    bool viewport_transform_disable;
    bool point_coord_lower_left;
    bool primitive_restart_enable;
    uint32_t primitive_restart_index;
    float point_size;
    float depth_bias;
    float depth_slope_scale;
    float depth_bias_clamp;
    bool depth_bounds_enable;
    float depth_bounds_min;
    float depth_bounds_max;
    float line_width;
    float blend_color[4];
} NVMTLRasterState;

typedef struct NVMTLHW3DState {
    NVMTLRasterState raster;
    bool pass_opengl_mode;
    bool pass_point_coord_y_flip;
    bool pipeline_opengl_mode;
    bool pipeline_point_coord_lower_left;
    bool pipeline_is_mesh;
    bool ds_write_disabled;
    bool prim_restart_override;
    bool primitive_restart_enabled;
    uint32_t prim_restart_override_index;
    bool indexed_prim_restart_valid;
    uint32_t indexed_prim_restart_index;
    bool hw_prim_restart_disabled_by_mesh;
} NVMTLHW3DState;

typedef enum NVMTLCopyAspect {
    NVMTL_COPY_ASPECT_ALL = 0,
    NVMTL_COPY_ASPECT_DEPTH = 1,
    NVMTL_COPY_ASPECT_STENCIL = 2,
} NVMTLCopyAspect;

typedef enum NVMTLFenceEngine {
    NVMTL_FENCE_ENGINE_GRAPHICS = 0,
    NVMTL_FENCE_ENGINE_COMPUTE = 1,
    NVMTL_FENCE_ENGINE_COPY = 2,
} NVMTLFenceEngine;

typedef struct NVMTLCopySurface {
    bool is_buffer;
    uint64_t gpu_va;
    uint32_t bpp;
    uint32_t row_stride_bytes;
    uint32_t image_stride_bytes;
    const NVMTLTextureLayout *layout;
    uint32_t mip_level;
    uint32_t slice;
    uint32_t x;
    uint32_t y;
    uint32_t z;
    uint32_t aspect;
    uint64_t scratch_va;
    size_t scratch_bytes;
} NVMTLCopySurface;

typedef struct NVMTLCopyRequirements {
    size_t dwords;
    uint32_t scratch_pitch;
    uint32_t scratch_rows;
    uint32_t linear_bpp;
} NVMTLCopyRequirements;

typedef struct NVMTLPushBuf {
    uint32_t *base;
    uint32_t *cur;
    uint32_t *limit;
    uint64_t gpu_va;
    bool overflowed;
} NVMTLPushBuf;

typedef struct NVMTLGpfifoWireEntry {
    uint64_t gpu_va;
    uint32_t dword_count;
    uint32_t flags;
} NVMTLGpfifoWireEntry;

typedef struct NVMTLKernelCmdHeader {
    uint32_t type;
    uint32_t size;
} NVMTLKernelCmdHeader;

bool nvmtl_device_info_init(uint8_t sm,
                            uint16_t chipset,
                            uint16_t cls_gpfifo,
                            uint16_t cls_eng3d,
                            uint16_t cls_compute,
                            uint16_t cls_copy,
                            uint64_t vram_bytes,
                            const char *chip_name,
                            NVMTLDeviceInfo *out);

bool nvmtl_device_info_from_desc(const NVAirDeviceDesc *desc, const char *chip_name, NVMTLDeviceInfo *out);

uint32_t nvmtl_slm_warp_capacity(const NVMTLDeviceInfo *dev, uint64_t bytes);

bool nvmtl_compute_slm_layout(const NVMTLDeviceInfo *dev,
                              uint32_t slm_bytes_per_lane,
                              uint32_t crs_bytes_per_warp,
                              uint64_t *out_bytes_per_warp,
                              uint64_t *out_bytes_per_tpc,
                              uint64_t *out_total_bytes);

bool nvmtl_format_lookup_for_device(const NVMTLDeviceInfo *dev, uint64_t mtl_pixel_format, NVMTLFormatInfo *out);

bool nvmtl_texture_layout_init(const NVMTLDeviceInfo *dev, const NVMTLTextureDesc *desc, NVMTLTextureLayout *out);

bool nvmtl_texture_view_compatible(const NVMTLTextureLayout *layout, const NVMTLFormatInfo *view);

bool nvmtl_texture_pack_tic(const NVMTLDeviceInfo *dev,
                            const NVMTLTextureLayout *layout,
                            const NVMTLTextureViewDesc *view,
                            uint64_t gpu_va,
                            NVMTLTicDesc *out);

bool nvmtl_buffer_pack_tic(
    const NVMTLDeviceInfo *dev, uint64_t gpu_va, uint64_t mtl_pixel_format, uint32_t num_elements, NVMTLTicDesc *out);

void nvmtl_null_pack_tic(const NVMTLDeviceInfo *dev, uint64_t zero_page_va, NVMTLTicDesc *out);

bool nvmtl_texture_cpu_upload(const NVMTLTextureLayout *layout,
                              void *gpu_mapped_base,
                              uint32_t mip_level,
                              uint32_t slice,
                              uint32_t x,
                              uint32_t y,
                              uint32_t z,
                              uint32_t w,
                              uint32_t h,
                              uint32_t d,
                              const void *src_linear,
                              size_t bytes_per_row,
                              size_t bytes_per_image);

bool nvmtl_texture_cpu_download(const NVMTLTextureLayout *layout,
                                const void *gpu_mapped_base,
                                uint32_t mip_level,
                                uint32_t slice,
                                uint32_t x,
                                uint32_t y,
                                uint32_t z,
                                uint32_t w,
                                uint32_t h,
                                uint32_t d,
                                void *dst_linear,
                                size_t bytes_per_row,
                                size_t bytes_per_image);

void nvmtl_sampler_pack_tsc(const NVMTLDeviceInfo *dev, const NVMTLSamplerDesc *desc, NVMTLTscDesc *out);

void nvmtl_push_init(NVMTLPushBuf *pb, uint32_t *buf, size_t max_dwords, uint64_t gpu_va);
size_t nvmtl_push_dwords(const NVMTLPushBuf *pb);
size_t nvmtl_push_bytes(const NVMTLPushBuf *pb);
bool nvmtl_push_validate(const NVMTLPushBuf *pb);

bool nvmtl_emit_channel_init(const NVMTLDeviceInfo *dev,
                             NVMTLPushBuf *pb,
                             uint64_t tic_pool_va,
                             uint32_t tic_count,
                             uint64_t tsc_pool_va,
                             uint32_t tsc_count,
                             uint64_t zero_page_va,
                             uint64_t draw_cb0_va,
                             uint64_t slm_gpu_va,
                             uint64_t slm_size_bytes);

bool nvmtl_emit_compute_channel_init(const NVMTLDeviceInfo *dev,
                                     NVMTLPushBuf *pb,
                                     uint64_t tic_pool_va,
                                     uint32_t tic_count,
                                     uint64_t tsc_pool_va,
                                     uint32_t tsc_count,
                                     uint64_t slm_gpu_va,
                                     uint64_t slm_size_bytes);

bool nvmtl_emit_slm_state(const NVMTLDeviceInfo *dev,
                          NVMTLPushBuf *pb,
                          uint64_t slm_gpu_va,
                          uint64_t slm_size_bytes,
                          uint64_t slm_per_tpc,
                          uint32_t slm_per_warp);

bool nvmtl_emit_slm_state_compute(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t slm_gpu_va, uint64_t slm_size_bytes, uint64_t slm_per_tpc);

bool nvmtl_emit_slm_state_graphics(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t slm_gpu_va, uint64_t slm_size_bytes, uint32_t slm_per_warp);

bool nvmtl_emit_cb_prologue(const NVMTLDeviceInfo *dev,
                            NVMTLPushBuf *pb,
                            bool inval_sked,
                            bool inval_data,
                            bool inval_const,
                            bool inval_icache,
                            bool inval_tic,
                            bool inval_tsc);

bool nvmtl_emit_cb_prologue_compute(const NVMTLDeviceInfo *dev,
                                    NVMTLPushBuf *pb,
                                    bool inval_sked,
                                    bool inval_data,
                                    bool inval_const,
                                    bool inval_icache,
                                    bool inval_tic,
                                    bool inval_tsc);

bool nvmtl_emit_invalidate_shader_caches(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb);

bool nvmtl_emit_compute_cache_flush(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb);

bool nvmtl_emit_compute_barrier(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb);

bool nvmtl_emit_compute_wfi(NVMTLPushBuf *pb);

bool nvmtl_emit_compute_barrier_scoped(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, bool flush_data, bool inv_data, bool inv_tex, bool inv_const);

bool nvmtl_emit_copy_barrier(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb);

void nvmtl_pack_sample_positions(const NVMTLRenderPassDesc *rp, uint32_t words[4]);
bool nvmtl_render_pass_needs_shadow(const NVMTLRenderPassDesc *rp);
bool nvmtl_render_pass_is_valid(const NVMTLDeviceInfo *dev, const NVMTLRenderPassDesc *rp);
bool nvmtl_preflight_zcull(const NVMTLDeviceInfo *dev, uint32_t width, uint32_t height, NVMTLZcullLayout *out);
bool nvmtl_zcull_layout(const NVMTLDeviceInfo *dev, uint32_t width, uint32_t height, NVMTLZcullLayout *out);
bool nvmtl_zcull_address_valid(const NVMTLZcullLayout *layout, uint64_t address);
bool nvmtl_emit_zcull_begin(
    NVMTLPushBuf *pb, const NVMTLZcullLayout *layout, uint64_t address, bool z32, bool reverse, bool load);
bool nvmtl_emit_zcull_end(NVMTLPushBuf *pb, bool store);

bool nvmtl_emit_render_pass_begin(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, const NVMTLRenderPassDesc *rp);

bool nvmtl_emit_color_map(NVMTLPushBuf *pb, uint32_t count, const uint8_t *map);
bool nvmtl_emit_render_pipeline(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, const NVMTLRenderPipelineHW *pipe);
bool nvmtl_emit_render_template(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, const NVMTLRenderPipelineHW *pipe);

bool nvmtl_emit_viewport(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint32_t index, const NVMTLViewport *vp);

bool nvmtl_emit_scissor(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint32_t index, const NVMTLScissorRect *sc);

bool nvmtl_emit_raster_state(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, const NVMTLRasterState *rs);

bool nvmtl_emit_depth_stencil_state(const NVMTLDeviceInfo *dev,
                                    NVMTLPushBuf *pb,
                                    const NVMTLDepthStencilStateHW *ds,
                                    uint32_t front_ref,
                                    uint32_t back_ref,
                                    bool has_depth,
                                    bool has_stencil);

bool nvmtl_emit_vertex_stream_steps(NVMTLPushBuf *pb, const NVMTLRenderPipelineHW *pipe);

bool nvmtl_emit_vertex_buffer(const NVMTLDeviceInfo *dev,
                              NVMTLPushBuf *pb,
                              uint32_t stream,
                              uint64_t gpu_va,
                              uint64_t size_bytes,
                              uint32_t stride,
                              bool per_instance,
                              uint32_t divisor);

bool nvmtl_emit_root_cbuf_graphics(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t cbuf_gpu_va, const NVMTLRootCbuf *cbuf, uint32_t stage_mask);

bool nvmtl_emit_bind_root_cbuf_graphics(const NVMTLDeviceInfo *dev,
                                        NVMTLPushBuf *pb,
                                        uint64_t cbuf_gpu_va,
                                        uint32_t stage_mask);

uint32_t nvmtl_cbuf_binding_size(const NVMTLDeviceInfo *dev, uint64_t gpu_va, uint32_t size);

bool nvmtl_emit_bind_cbuf_graphics(const NVMTLDeviceInfo *dev,
                                   NVMTLPushBuf *pb,
                                   uint32_t cbuf_index,
                                   uint64_t cbuf_gpu_va,
                                   uint32_t cbuf_size,
                                   uint32_t stage_mask,
                                   bool invalidate_const);

bool nvmtl_emit_draw_primitives(const NVMTLDeviceInfo *dev,
                                NVMTLPushBuf *pb,
                                NVMTLPrimitiveType prim_type,
                                uint32_t vertex_start,
                                uint32_t vertex_count,
                                uint32_t instance_count,
                                uint32_t base_instance);

bool nvmtl_emit_draw_indexed(const NVMTLDeviceInfo *dev,
                             NVMTLPushBuf *pb,
                             NVMTLPrimitiveType prim_type,
                             uint64_t index_buf_va,
                             uint64_t index_buf_size,
                             NVMTLIndexType index_type,
                             uint32_t index_count,
                             uint32_t instance_count,
                             int32_t base_vertex,
                             uint32_t base_instance);

bool nvmtl_emit_draw_indirect(const NVMTLDeviceInfo *dev,
                              NVMTLPushBuf *pb,
                              NVMTLPrimitiveType prim_type,
                              uint64_t indirect_va,
                              uint64_t vs_cb0_va);

bool nvmtl_emit_draw_indexed_indirect(const NVMTLDeviceInfo *dev,
                                      NVMTLPushBuf *pb,
                                      NVMTLPrimitiveType prim_type,
                                      uint64_t index_buf_va,
                                      uint64_t index_buf_size,
                                      NVMTLIndexType index_type,
                                      uint64_t indirect_va,
                                      uint64_t vs_cb0_va);

enum { NVMTL_MAX_GRID_GROUPS = 1u << 22, NVMTL_MAX_GRID_YZ = UINT16_MAX };

static inline bool nvmtl_valid_mesh_grid(uint64_t x, uint64_t y, uint64_t z) {
    return x &&
           y &&
           z &&
           x <= NVMTL_MAX_GRID_GROUPS &&
           y <= NVMTL_MAX_GRID_YZ &&
           z <= NVMTL_MAX_GRID_YZ &&
           x * y * z <= NVMTL_MAX_GRID_GROUPS;
}

bool nvmtl_emit_draw_mesh(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint32_t groups_x, uint32_t groups_y, uint32_t groups_z);

bool nvmtl_emit_draw_mesh_indirect(const NVMTLDeviceInfo *dev,
                                   NVMTLPushBuf *pb,
                                   uint64_t indirect_va,
                                   uint64_t first_stage_cb0_va,
                                   const uint32_t threads[3]);

// SEND_PCAS_A encodes a single 32-bit address in units of 256 bytes.
enum { NVMTL_QMD_ALIGNMENT = 256, NVMTL_COMPUTE_DISPATCH_DWORDS = 3 };

static inline bool nvmtl_qmd_range_valid(uint64_t va, size_t bytes) {
    const uint64_t limit = (UINT64_C(1) + UINT32_MAX) * NVMTL_QMD_ALIGNMENT;
    return va && bytes && !(va & (NVMTL_QMD_ALIGNMENT - 1u)) && va < limit && bytes <= limit - va;
}

bool nvmtl_emit_compute_dispatch(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t qmd_gpu_va);
bool nvmtl_fill_indirect_dispatch_words(const NVMTLDeviceInfo *dev, NVAirIndirectDispatchParams *params);

bool nvmtl_emit_copy_buffer(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t src_va, uint64_t dst_va, uint64_t size_bytes);

bool nvmtl_emit_fill_buffer(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t dst_va, uint64_t size_bytes, uint8_t value);

bool nvmtl_copy_texture_requirements(const NVMTLDeviceInfo *dev,
                                     const NVMTLCopySurface *src,
                                     const NVMTLCopySurface *dst,
                                     uint32_t width,
                                     uint32_t height,
                                     uint32_t layers,
                                     NVMTLCopyRequirements *out);

bool nvmtl_emit_copy_texture(const NVMTLDeviceInfo *dev,
                             NVMTLPushBuf *pb,
                             const NVMTLCopySurface *src,
                             const NVMTLCopySurface *dst,
                             uint32_t width_px,
                             uint32_t height_px,
                             uint32_t depth_or_layers);

bool nvmtl_emit_render_transition(NVMTLPushBuf *pb, bool pass_invalidates_texture);

bool nvmtl_emit_barrier(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb);

bool nvmtl_emit_render_queue_barrier(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb);
bool nvmtl_emit_render_stage_barrier(const NVMTLDeviceInfo *dev,
                                     NVMTLPushBuf *pb,
                                     uint32_t after_stages,
                                     uint32_t before_stages);

bool nvmtl_emit_fence_release(const NVMTLDeviceInfo *dev,
                              NVMTLPushBuf *pb,
                              NVMTLFenceEngine engine,
                              uint32_t stage_mask,
                              uint64_t sem_va,
                              uint32_t value,
                              uint32_t **out_payload);

bool nvmtl_emit_fence_acquire(const NVMTLDeviceInfo *dev,
                              NVMTLPushBuf *pb,
                              NVMTLFenceEngine engine,
                              uint64_t sem_va,
                              uint32_t value,
                              uint32_t **out_payload);

bool nvmtl_emit_occlusion_begin(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb);

bool nvmtl_emit_occlusion_end(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t scratch_va, uint64_t dst_va, bool boolean, bool accumulate);

bool nvmtl_emit_timestamp_3d(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t report_va, bool barrier);

bool nvmtl_emit_timestamp_compute(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t report_va, bool barrier);

bool nvmtl_emit_timestamp_copy(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t report_va, bool barrier);

bool nvmtl_emit_resolve_timestamps(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t src_records_va, uint64_t dst_u64_va, uint32_t count);

bool nvmtl_emit_indirect_push_barrier(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb);

void nvmtl_icb_fill_compute_hw_words(const NVMTLDeviceInfo *dev, NVAirIcbComputePrepParams *params);

__attribute__((visibility("hidden"))) void nvmtl_icb_render_draw_state(uint32_t words[4]);
void nvmtl_icb_fill_render_hw_words(NVAirIcbRenderPrepParams *params, uint32_t front_ref, uint32_t back_ref);

size_t nvmtl_encode_gpfifo_kernel_cmd(void *dst,
                                      size_t dst_cap,
                                      const NVMTLGpfifoWireEntry *entries,
                                      uint32_t entry_count);

size_t nvmtl_encode_gpfifo_kernel_cmd_flags(
    void *dst, size_t dst_cap, const NVMTLGpfifoWireEntry *entries, uint32_t entry_count, uint32_t submit_flags);

size_t nvmtl_encode_stamp_kernel_cmd(void *dst, size_t dst_cap, int32_t stamp_index, uint32_t stamp_value);

size_t nvmtl_encode_sync_resource_kernel_cmd(void *dst,
                                             size_t dst_cap,
                                             uint32_t resource_id,
                                             uint32_t op,
                                             uint32_t flags,
                                             uint32_t slice,
                                             uint32_t level,
                                             uint64_t offset,
                                             uint64_t length);

uint8_t nvmtl_texture_level_bw_gob_kind(const NVMTLTextureLayout *layout, uint32_t mip_level);

#ifdef __cplusplus
}
#endif

#endif
