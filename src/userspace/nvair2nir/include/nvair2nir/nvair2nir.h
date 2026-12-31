//
// nvair2nir.h
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NVAIR2NIR_NVAIR2NIR_H
#define NVAIR2NIR_NVAIR2NIR_H

#define NVAIR_CODEGEN_REVISION 170u

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NVAIR_API __attribute__((visibility("default")))

#define NV_TEXTURE_HANDLE_SWAP_STORE_RB (1u << 31)
#define NV_TEXTURE_CUBE_FACES 6u
#define NV_TEXTURE_CUBE_FACE_TIC_OFFSET 1u
#define NV_TEXTURE_HANDLE_TIC_BITS 20u
#define NV_TEXTURE_HANDLE_MAX_LOD_MASK 15u
#define NV_TEXTURE_HANDLE_TIC_MASK ((1u << NV_TEXTURE_HANDLE_TIC_BITS) - 1u)

#define NV_ROOT_CBUF_INDEX 0u
#define NV_ROOT_CBUF_BUFFERS_OFFSET 0x000u
#define NV_ROOT_CBUF_STAGE_REGION_VA_OFFSET (NV_ROOT_CBUF_MAX_BUFFERS * 8u)
#define NV_ROOT_CBUF_STAGE_REGION_OFFSET NV_ROOT_CBUF_SAMPLE_MASKS_OFFSET
#define NV_ROOT_CBUF_MAX_BUFFERS 31u
#define NV_ROOT_CBUF_BUFFER_SIZES_OFFSET 0x100u
#define NV_ROOT_CBUF_TEXTURES_OFFSET 0x180u
#define NV_ROOT_CBUF_MAX_TEXTURES 128u
#define NV_ROOT_CBUF_SAMPLERS_OFFSET 0x380u
#define NV_ROOT_CBUF_MAX_SAMPLERS 16u
#define NV_ROOT_CBUF_TG_OFFSETS_OFFSET 0x3C0u
#define NV_ROOT_CBUF_MAX_TG_BUFFERS 31u
#define NV_ROOT_CBUF_GRID_THREADS_OFFSET 0x440u
#define NV_ROOT_CBUF_GRID_GROUPS_OFFSET 0x450u
#define NV_ROOT_CBUF_MESH_GRID_LIMIT_OFFSET 0x45Cu
#define NV_ROOT_CBUF_TG_THREADS_OFFSET 0x460u
#define NV_ROOT_CBUF_BASE_DRAW_OFFSET 0x470u
#define NV_ROOT_CBUF_SAMPLE_LOCS_OFFSET 0x480u
#define NV_ROOT_CBUF_SAMPLE_MASKS_OFFSET 0x490u
#define NV_ROOT_CBUF_SAMPLE_MASK_WORDS 4u
#define NV_ROOT_CBUF_SAMPLE_LOCS_COUNT (NV_ROOT_CBUF_SAMPLE_MASKS_OFFSET - NV_ROOT_CBUF_SAMPLE_LOCS_OFFSET)
// Direct compute and graphics share the same root size and never consume each other's stage data.
#define NV_ROOT_CBUF_GROUP_ORIGIN_OFFSET NV_ROOT_CBUF_BASE_DRAW_OFFSET
#define NV_ROOT_CBUF_DISPATCH_TG_OFFSET NV_ROOT_CBUF_SAMPLE_LOCS_OFFSET
#define NV_ROOT_CBUF_PRINTF_BUF_OFFSET 0x4A0u
#define NV_ROOT_CBUF_RODATA_VA_OFFSET 0x4A8u
#define NV_ROOT_CBUF_SAMPLE_COUNT_OFFSET 0x4B0u
#define NV_ROOT_CBUF_INLINE_SAMPLERS_OFFSET 0x4C0u
#define NV_ROOT_CBUF_MAX_INLINE_SAMPLERS 16u
#define NV_ROOT_CBUF_ATTRIBUTE_STRIDES_OFFSET 0x500u
#define NV_ROOT_CBUF_TOTAL_SIZE 0x580u
#define NVAIR_ATTRIBUTE_STRIDE_DYNAMIC UINT32_MAX
#define NV_MAX_HW_CBUFS 7u
#define NV_HW_CBUF_MAX_BYTES 65536u
#define NV_HW_CBUF_SIZE_ALIGNMENT 16u

// One binding per root slot plus the object payload.
#define NVAIR_MAX_BINDINGS                                                                                             \
    (NV_ROOT_CBUF_MAX_BUFFERS +                                                                                        \
     NV_ROOT_CBUF_MAX_TEXTURES +                                                                                       \
     NV_ROOT_CBUF_MAX_SAMPLERS +                                                                                       \
     NV_ROOT_CBUF_MAX_TG_BUFFERS +                                                                                     \
     1u)
#define NVAIR_WARP_SIZE 32u
#define NVAIR_BLIT_WORKGROUP_THREADS 256u
#define NVAIR_MAX_WORKGROUP_THREADS 1024u
#define NVAIR_MAX_WORKGROUP_DEPTH 64u
#define NVAIR_MAX_PAYLOAD_BYTES (16u * 1024u)
#define NVAIR_SHADER_ALIGNMENT 256u
#define NVAIR_PAYLOAD_ALIGNMENT 128u
#define NVAIR_ADDRESS_SPACE_DEVICE 1u
#define NVAIR_ADDRESS_SPACE_CONSTANT 2u
#define NVAIR_ADDRESS_SPACE_THREADGROUP 3u
#define NVAIR_CL_DISPATCH_SLOT 0u
#define NVAIR_CL_IMAGES_SLOT 2u
#define NVAIR_CL_USER_BUFFER_BASE 3u
// Inputs and outputs have separate locations. Position, point size, layer, viewport and two clip slots are extra.
#define NVAIR_MAX_VARYINGS 32u
#define NVAIR_MAX_STAGE_OUTPUTS (NVAIR_MAX_VARYINGS + 6u)
#define NVAIR_MAX_STAGE_IOS (NVAIR_MAX_VARYINGS + NVAIR_MAX_STAGE_OUTPUTS)
#define NVAIR_MAX_QMD_SIZE 384u

typedef struct NVAirIcbHeader {
    uint32_t magic;
    uint32_t command_types;
    uint32_t max_count;
    uint32_t slot_bytes;
    uint32_t max_tg_bindings;
    uint32_t inherit_pipeline;
    uint32_t inherit_buffers;
    uint32_t max_kernel_bindings;
    uint32_t max_vertex_bindings;
    uint32_t max_fragment_bindings;
} NVAirIcbHeader;

#define NV_ICB_HEADER_MAGIC 0x4E564943u
#define NV_ICB_HEADER_BYTES 0x100u
#define NV_ICB_ALLOW_DRAW (1u << 0)
#define NV_ICB_ALLOW_DRAW_INDEXED (1u << 1)
#define NV_ICB_ALLOW_PATCH (1u << 2)
#define NV_ICB_ALLOW_PATCH_INDEXED (1u << 3)
#define NV_ICB_ALLOW_DISPATCH_GROUPS (1u << 5)
#define NV_ICB_ALLOW_DISPATCH_THREADS (1u << 6)
#define NV_ICB_SLOT_BYTES 0x400u
#define NV_ICB_SLOT_SHIFT 10u

#define NV_ICB_CMD_NONE 0u
#define NV_ICB_CMD_DRAW 1u
#define NV_ICB_CMD_DRAW_INDEXED 2u
#define NV_ICB_CMD_DISPATCH_GROUPS 3u
#define NV_ICB_CMD_DISPATCH_THREADS 4u
#define NV_ICB_CMD_PATCH 5u
#define NV_ICB_CMD_PATCH_INDEXED 6u
// Shared by CPU and shader recorders. Only a reset permits another command in this slot.
#define NV_ICB_CMD_REJECTED UINT32_MAX

#define NV_ICB_FLAG_BARRIER (1u << 0)
#define NV_ICB_FLAG_HAS_PIPELINE (1u << 1)
#define NV_ICB_FLAG_HAS_STAGE_IN (1u << 2)
#define NV_ICB_FLAG_HAS_PATCH_SCALE (1u << 3)

#define NV_ICB_OFF_CMD_TYPE 0x000u
#define NV_ICB_OFF_FLAGS 0x004u
#define NV_ICB_OFF_PIPELINE_ID 0x008u
#define NV_ICB_OFF_P0 0x010u
#define NV_ICB_OFF_P1 0x014u
#define NV_ICB_OFF_P2 0x018u
#define NV_ICB_OFF_P3 0x01Cu
#define NV_ICB_OFF_P4 0x020u
#define NV_ICB_OFF_P5 0x024u
#define NV_ICB_OFF_P6 0x028u
#define NV_ICB_OFF_P7 0x02Cu
#define NV_ICB_OFF_P8 0x030u
#define NV_ICB_OFF_P9 0x034u
#define NV_ICB_OFF_P10 0x038u
#define NV_ICB_OFF_P11 0x03Cu
#define NV_ICB_OFF_INDEX_VA 0x040u
#define NV_ICB_OFF_INDEX_SIZE 0x048u
#define NV_ICB_OFF_BUF_MASK_A 0x050u
#define NV_ICB_OFF_BUF_MASK_B 0x054u
#define NV_ICB_OFF_TG_MEM_MASK 0x058u
#define NV_ICB_OFF_BUFS_A 0x060u
#define NV_ICB_OFF_BUFS_B 0x160u
#define NV_ICB_OFF_KERNEL_SIZES NV_ICB_OFF_BUFS_B
#define NV_ICB_OFF_TG_MEM_LENS 0x260u
// Render slots use the compute threadgroup length table for vertex byte counts.
#define NV_ICB_OFF_VTX_SIZES NV_ICB_OFF_TG_MEM_LENS
#define NV_ICB_OFF_VTX_STRIDES 0x2E0u
#define NV_ICB_OFF_PATCH 0x360u

typedef struct NVAirIcbComputeTemplate {
    uint32_t qmd[96];
    uint32_t smem;
    uint32_t max_threads;
    uint64_t rodata;
    uint32_t inline_samplers[NV_ROOT_CBUF_MAX_INLINE_SAMPLERS];
    uint32_t fixed_size[3];
    uint32_t smem_limit;
    uint32_t tg_mask;
    uint32_t requires_full_groups;
} NVAirIcbComputeTemplate;

#define NV_ICB_COMPUTE_PUSH_DWORDS 8u

#define NV_ICB_RENDER_TMPL_BYTES 2048u
#define NV_ICB_TEMPLATE_SLAB_BYTES (256u * 1024u)
#define NV_ICB_RENDER_TMPL_MAX_DWORDS 430u
#define NV_ICB_RENDER_PUSH_INHERIT_DW 288u
#define NV_ICB_RENDER_PUSH_SWITCH_DW 720u

#define NVAIR_MAX_COLOR_TARGETS 8u

typedef struct NVAirRenderTargetFormats {
    uint16_t color[NVAIR_MAX_COLOR_TARGETS];
    uint16_t depth;
    uint16_t stencil;
} NVAirRenderTargetFormats;

enum {
    NV_ICB_COMPUTE_INHERIT_PIPELINE = 1u << 0,
    NV_ICB_COMPUTE_INHERIT_BUFFERS = 1u << 1,
    NV_ICB_COMPUTE_SERIAL = 1u << 2,
    NV_ICB_COMPUTE_DYNAMIC_STRIDE = 1u << 3
};

enum {
    NV_ICB_RENDER_INHERIT_PIPELINE = 1u << 0,
    NV_ICB_RENDER_INHERIT_BUFFERS = 1u << 1,
    NV_ICB_RENDER_RESTART_OVERRIDE = 1u << 2,
    NV_ICB_RENDER_DYNAMIC_STRIDE = 1u << 3
};

typedef struct NVAirIcbRenderTemplate {
    uint32_t count;
    uint32_t stream_mask;
    uint64_t vs_rodata;
    union {
        uint32_t strides[NV_ROOT_CBUF_MAX_BUFFERS];
        struct {
            uint32_t points;
            uint32_t index_bytes;
            uint32_t factor_bytes;
            uint32_t patch_stride;
            uint32_t per_instance;
            uint32_t scale_enabled;
            float max_factor;
            uint32_t power_of_two;
        } patch;
    };
    uint32_t sample_count;
    uint64_t fs_rodata;
    uint32_t vs_inline[NV_ROOT_CBUF_MAX_INLINE_SAMPLERS];
    uint32_t fs_inline[NV_ROOT_CBUF_MAX_INLINE_SAMPLERS];
    uint32_t sample_masks[NV_ROOT_CBUF_SAMPLE_MASK_WORDS];
    uint32_t words[NV_ICB_RENDER_TMPL_MAX_DWORDS];
    NVAirRenderTargetFormats formats;
    uint32_t patch_enabled;
    // Published together after initialization. Low 32 bits are the required shader slab count, high 32 the warp bytes.
    uint64_t publication;
} NVAirIcbRenderTemplate;

#define NV_ICB_RENDER_TMPL_DW_COUNT_OFF offsetof(NVAirIcbRenderTemplate, count)
#define NV_ICB_RENDER_TMPL_STRM_MASK_OFF offsetof(NVAirIcbRenderTemplate, stream_mask)
#define NV_ICB_RENDER_TMPL_STRIDES_OFF offsetof(NVAirIcbRenderTemplate, strides)
#define NV_ICB_RENDER_TMPL_DWORDS_OFF offsetof(NVAirIcbRenderTemplate, words)

// Compute builtins bind their parameters directly as CB0. The target shader keeps its Metal root layout.
typedef struct NVAirIndirectDispatchParams {
    uint64_t indirect_va;
    uint64_t qmd_va;
    uint64_t cbuf_va;
    uint64_t out_push_va;
    uint32_t push[4];
    uint32_t tg_threads[3];
} NVAirIndirectDispatchParams;

typedef struct NVAirBufferBlitParams {
    uint64_t src_va;
    uint64_t dst_va;
    uint32_t vec4_count;
    uint32_t fill;
} NVAirBufferBlitParams;

// ICB preparation reads the default Metal root at default_cbuf_va through CB1.
#define NV_ICB_COMPUTE_DEFAULT_CBUF_INDEX 1u

typedef struct NVAirIcbComputePrepParams {
    uint64_t icb_va;
    uint64_t indirect_range_va;
    uint64_t default_qmd_va;
    uint64_t default_cbuf_va;
    uint64_t out_push_va;
    uint64_t out_qmd_pool_va;
    uint64_t out_cbuf_pool_va;
    uint32_t range_start;
    uint32_t range_len;
    uint32_t max_range;
    uint32_t max_icb_cmds;
    uint32_t flags;
    uint32_t qmd_stride;
    uint32_t hw_nop;
    uint32_t hw_wfi;
    uint32_t hw_inv_cache;
    uint32_t hw_pcas_a_hdr;
    uint32_t hw_pcas_b_immd;
    uint32_t box_shift;
} NVAirIcbComputePrepParams;

typedef struct NVAirIcbRenderPrepParams {
    uint64_t icb_va;
    uint64_t indirect_range_va;
    uint64_t default_pipe_va;
    // Sorted render slab bases, or the single required template address for inherited pipelines.
    uint64_t admitted_templates_va;
    uint64_t admission_error_va;
    uint64_t default_vs_cbuf_va;
    uint64_t default_fs_cbuf_va;
    uint64_t out_push_va;
    uint64_t out_vs_cbuf_pool_va;
    uint64_t out_fs_cbuf_pool_va;
    uint32_t range_start;
    uint32_t range_len;
    uint32_t max_range;
    uint32_t max_icb_cmds;
    uint32_t flags;
    uint32_t slot_push_dwords;
    uint32_t admitted_template_count;
    uint32_t shader_slab_count;
    uint32_t scratch_bytes_per_warp;
    uint32_t hw_nop;
    uint32_t hw_wfi;
    uint32_t hw_inv_cache;
    uint32_t hw_stencil_front;
    uint32_t hw_stencil_back;
    uint32_t hw_cb_sel_hdr;
    uint32_t hw_cb_size;
    float factor_scale;
    uint32_t hw_cb_bind_vs;
    uint32_t hw_cb_bind_tcs;
    uint32_t hw_cb_bind_tes;
    uint32_t hw_cb_bind_fs;
    uint32_t hw_cb_inv_nowfi;
    uint32_t hw_topo[6];
    uint32_t hw_base_vtx_hdr;
    uint32_t hw_base_inst_hdr;
    uint32_t hw_idx_va_hdr;
    uint32_t hw_idx_sz_hdr;
    uint32_t hw_idx_u16;
    uint32_t hw_idx_u32;
    uint32_t hw_draw_ctrl_hdr;
    uint32_t hw_draw_ctrl_a;
    uint32_t hw_draw_vtx_be_hdr;
    uint32_t hw_draw_idx_be_hdr;
    uint32_t hw_vs_fmt_hdr[NV_ROOT_CBUF_MAX_BUFFERS];
    uint32_t hw_vs_loc_hdr[NV_ROOT_CBUF_MAX_BUFFERS];
    uint32_t hw_vs_lim_hdr[NV_ROOT_CBUF_MAX_BUFFERS];
    uint32_t sample_count;
    NVAirRenderTargetFormats formats;
} NVAirIcbRenderPrepParams;

typedef enum NVAirStatus {
    NVAIR_OK = 0,
    NVAIR_ERR_INVALID_ARG = -1,
    NVAIR_ERR_UNSUPPORTED_SM = -2,
    NVAIR_ERR_PARSE_METALLIB = -3,
    NVAIR_ERR_PARSE_BITCODE = -4,
    NVAIR_ERR_ENTRY_NOT_FOUND = -5,
    NVAIR_ERR_UNSUPPORTED_IR = -6,
    NVAIR_ERR_NIR_VALIDATION = -7,
    NVAIR_ERR_NAK_COMPILE = -8,
    NVAIR_ERR_OUT_OF_MEMORY = -9,
} NVAirStatus;

typedef enum NVAirStage {
    NVAIR_STAGE_VERTEX = 0,
    NVAIR_STAGE_FRAGMENT = 1,
    NVAIR_STAGE_COMPUTE = 2,
    NVAIR_STAGE_MESH = 3,
    NVAIR_STAGE_OBJECT = 4,
    NVAIR_STAGE_UNKNOWN = UINT8_MAX,
} NVAirStage;

typedef enum NVAirBindingKind {
    NVAIR_BINDING_BUFFER = 0,
    NVAIR_BINDING_TEXTURE = 1,
    NVAIR_BINDING_SAMPLER = 2,
    NVAIR_BINDING_THREADGROUP = 3,
    NVAIR_BINDING_INDIRECT_BUFFER = 4,
    NVAIR_BINDING_VISIBLE_FUNCTION_TABLE,
    NVAIR_BINDING_OBJECT_PAYLOAD,
    NVAIR_BINDING_INTERSECTION_FUNCTION_TABLE,
    NVAIR_BINDING_PRIMITIVE_ACCELERATION_STRUCTURE,
    NVAIR_BINDING_INSTANCE_ACCELERATION_STRUCTURE,
} NVAirBindingKind;

static inline bool nvair_is_indirect_binding(NVAirBindingKind kind) {
    return kind == NVAIR_BINDING_INDIRECT_BUFFER ||
           kind == NVAIR_BINDING_VISIBLE_FUNCTION_TABLE ||
           kind == NVAIR_BINDING_INTERSECTION_FUNCTION_TABLE ||
           kind == NVAIR_BINDING_PRIMITIVE_ACCELERATION_STRUCTURE ||
           kind == NVAIR_BINDING_INSTANCE_ACCELERATION_STRUCTURE;
}

typedef enum NVAirAccess {
    NVAIR_ACCESS_READ = 1,
    NVAIR_ACCESS_WRITE = 2,
    NVAIR_ACCESS_READ_WRITE = 3,
    NVAIR_ACCESS_SAMPLE = 4,
} NVAirAccess;

typedef enum NVAirInterpMode {
    NVAIR_INTERP_SMOOTH = 0,
    NVAIR_INTERP_NOPERSPECTIVE = 1,
    NVAIR_INTERP_FLAT = 2,
} NVAirInterpMode;

typedef struct NVAirFunctionConstant {
    uint32_t index;
    uint32_t byte_size;
    uint8_t data[16];
} NVAirFunctionConstant;

typedef struct NVAirLinkedFunction {
    const char *name;
    const void *bitcode;
    size_t bitcode_size;
    const NVAirFunctionConstant *function_constants;
    uint32_t num_function_constants;
    uint64_t function_id;
} NVAirLinkedFunction;

typedef struct NVAirStageIO NVAirStageIO;

enum NVMTLVertexFormat {
    NVMTLVertexFormatUChar2 = 1,
    NVMTLVertexFormatUChar3 = 2,
    NVMTLVertexFormatUChar4 = 3,
    NVMTLVertexFormatChar2 = 4,
    NVMTLVertexFormatChar3 = 5,
    NVMTLVertexFormatChar4 = 6,
    NVMTLVertexFormatUChar2Normalized = 7,
    NVMTLVertexFormatUChar3Normalized = 8,
    NVMTLVertexFormatUChar4Normalized = 9,
    NVMTLVertexFormatChar2Normalized = 10,
    NVMTLVertexFormatChar3Normalized = 11,
    NVMTLVertexFormatChar4Normalized = 12,
    NVMTLVertexFormatUShort2 = 13,
    NVMTLVertexFormatUShort3 = 14,
    NVMTLVertexFormatUShort4 = 15,
    NVMTLVertexFormatShort2 = 16,
    NVMTLVertexFormatShort3 = 17,
    NVMTLVertexFormatShort4 = 18,
    NVMTLVertexFormatUShort2Normalized = 19,
    NVMTLVertexFormatUShort3Normalized = 20,
    NVMTLVertexFormatUShort4Normalized = 21,
    NVMTLVertexFormatShort2Normalized = 22,
    NVMTLVertexFormatShort3Normalized = 23,
    NVMTLVertexFormatShort4Normalized = 24,
    NVMTLVertexFormatHalf2 = 25,
    NVMTLVertexFormatHalf3 = 26,
    NVMTLVertexFormatHalf4 = 27,
    NVMTLVertexFormatFloat = 28,
    NVMTLVertexFormatFloat2 = 29,
    NVMTLVertexFormatFloat3 = 30,
    NVMTLVertexFormatFloat4 = 31,
    NVMTLVertexFormatInt = 32,
    NVMTLVertexFormatInt2 = 33,
    NVMTLVertexFormatInt3 = 34,
    NVMTLVertexFormatInt4 = 35,
    NVMTLVertexFormatUInt = 36,
    NVMTLVertexFormatUInt2 = 37,
    NVMTLVertexFormatUInt3 = 38,
    NVMTLVertexFormatUInt4 = 39,
    NVMTLVertexFormatInt1010102Normalized = 40,
    NVMTLVertexFormatUInt1010102Normalized = 41,
    NVMTLVertexFormatUChar4Normalized_BGRA = 42,
    NVMTLVertexFormatUChar = 45,
    NVMTLVertexFormatChar = 46,
    NVMTLVertexFormatUCharNormalized = 47,
    NVMTLVertexFormatCharNormalized = 48,
    NVMTLVertexFormatUShort = 49,
    NVMTLVertexFormatShort = 50,
    NVMTLVertexFormatUShortNormalized = 51,
    NVMTLVertexFormatShortNormalized = 52,
    NVMTLVertexFormatHalf = 53,
    NVMTLVertexFormatFloatRG11B10 = 54,
    NVMTLVertexFormatFloatRGB9E5 = 55,
};

enum { NVAIR_MAX_PATCH_POINTS = 32, NVAIR_MAX_TESS_FACTOR = 64 };

enum {
    NVAIR_STEP_PATCH,
    NVAIR_STEP_CONTROL_POINT,
    NVAIR_STEP_GRID_X,
    NVAIR_STEP_GRID_Y,
    NVAIR_STEP_INDEXED_X,
    NVAIR_STEP_INDEXED_Y,
};

typedef struct NVAirStageAttribute {
    uint32_t buffer;
    uint32_t format;
    uint32_t offset;
    uint32_t stride;
    uint32_t step_rate;
    uint32_t step;
} NVAirStageAttribute;

typedef struct NVAirStageInputLayout {
    NVAirStageAttribute attributes[NV_ROOT_CBUF_MAX_BUFFERS];
    uint32_t index_bytes;
    uint32_t index_buffer;
    uint32_t partition;
    uint32_t winding;
    uint32_t factor_step;
    uint32_t factor_scale;
    uint32_t max_factor;
} NVAirStageInputLayout;

typedef struct NVAirPatchDraw {
    uint64_t factors;
    uint64_t patches;
    uint64_t points;
    uint32_t factor_bytes;
    uint32_t patch_count;
    uint32_t point_count;
    uint32_t patch_stride;
    uint32_t instance_stride;
    float scale;
    float max_factor;
    uint32_t power_of_two;
} NVAirPatchDraw;

typedef struct NVAirCompileOptions {
    const char *entry_name;
    const NVAirStageInputLayout *stage_input;
    const NVAirFunctionConstant *function_constants;
    uint32_t num_function_constants;
    const NVAirLinkedFunction *linked_functions;
    uint32_t num_linked_functions;
    const NVAirStageIO *prev_stage_outputs;
    uint32_t num_prev_stage_outputs;
    uint32_t prev_stage_prim_omap[4];
    uint16_t workgroup_size_override[3];
    uint16_t max_total_threads_per_threadgroup;
    bool disable_tensor_cores;
    bool disable_hw_cbufs;
    bool disable_smem_scratch;
    bool force_sample_shading;
    bool has_object_shader;
    bool dump_asm;
    bool dump_nir;
    bool skip_cache;
    bool nonuniform_dispatch;
    bool opencl_mode;
    uint16_t gl_point_size_slot; // One-based vec4 index in the default vertex uniforms.
    const char *cache_dir;
    uint32_t assume_disjoint_ro_buffer_mask;
    bool fragment_interlock;
    const void *raytracing_runtime;
    size_t raytracing_runtime_size;
} NVAirCompileOptions;

typedef struct NVAirBinding {
    NVAirBindingKind kind;
    NVAirAccess access;
    uint32_t slot;
    uint32_t array_size;
    uint32_t address_space;
    uint32_t elem_size;
    uint32_t arg_index;
    bool unused;
    uint8_t data_type;
    char name[64];
    union {
        uint16_t alignment;
        struct {
            uint8_t shape;
            bool is_depth;
        } texture;
    };
} NVAirBinding;

typedef struct NVAirStageIO {
    uint32_t semantic_slot;
    uint32_t user_location;
    uint32_t components;
    NVAirInterpMode interp;
    bool is_output;
    bool is_per_primitive;
    char name[64];
    char attr_name[128];
} NVAirStageIO;

typedef struct NVAirInlineSampler {
    uint64_t raw_bits;
    uint8_t addr_u;
    uint8_t addr_v;
    uint8_t addr_w;
    uint8_t min_filter;
    uint8_t mag_filter;
    uint8_t mip_filter;
    uint8_t border_color;
    uint8_t max_anisotropy;
    bool normalized_coords;
    float lod_min_clamp;
    float lod_max_clamp;
} NVAirInlineSampler;

typedef struct NVAirMeshWorkgroup {
    uint16_t size[3];
    uint16_t limit;
    bool fixed;
} NVAirMeshWorkgroup;

typedef struct NVAirMeshEntry {
    NVAirStage stage;
    NVAirMeshWorkgroup group;
    uint32_t payload_bytes;
    uint32_t max_mesh_workgroups;
} NVAirMeshEntry;

typedef struct NVAirObjectStorage {
    uint32_t mask;
    uint32_t payload_bytes;
    uint32_t arg_index[NV_ROOT_CBUF_MAX_TG_BUFFERS];
} NVAirObjectStorage;

typedef struct NVAirStencilReference {
    bool enabled;
    uint8_t front;
    uint8_t back;
} NVAirStencilReference;

typedef struct NVAirReflection {
    NVAirStage stage;
    uint8_t patch_points;
    bool patch_enabled;
    bool patch_quad;
    uint16_t air_version[3];
    uint16_t metal_version[3];
    char entry_name[128];
    NVAirBinding bindings[NVAIR_MAX_BINDINGS];
    uint32_t num_bindings;
    NVAirStageIO stage_ios[NVAIR_MAX_STAGE_IOS];
    uint32_t num_stage_ios;
    NVAirInlineSampler inline_samplers[NV_ROOT_CBUF_MAX_INLINE_SAMPLERS];
    uint32_t num_inline_samplers;
    uint16_t workgroup_size[3];
    bool has_fixed_workgroup_size;
    uint8_t can_pair_threadgroups;
    uint16_t max_vertices;
    uint16_t max_primitives;
    bool uses_discard;
    bool writes_depth;
    uint8_t num_hw_cbufs;
    uint8_t hw_cbuf_slots[NV_MAX_HW_CBUFS];
    uint16_t max_threads_per_threadgroup;
    uint32_t hw_cbuf_max_bytes[NV_MAX_HW_CBUFS];
    uint32_t disjoint_ro_buffer_mask;
    uint32_t writable_buffer_mask;
    uint32_t stage_input_buffer_mask;
    bool has_untracked_global_writes;
    bool requires_disjoint_buffers;
    NVAirStencilReference stencil_reference;
    NVAirMeshEntry entry;
    NVAirObjectStorage object_storage;
} NVAirReflection;

static inline uint32_t nvair_workgroup_threads(uint64_t x, uint64_t y, uint64_t z) {
    if (!x ||
        !y ||
        !z ||
        x > NVAIR_MAX_WORKGROUP_THREADS ||
        y > NVAIR_MAX_WORKGROUP_THREADS ||
        z > NVAIR_MAX_WORKGROUP_DEPTH ||
        x * y * z > NVAIR_MAX_WORKGROUP_THREADS) {
        return 0u;
    }
    return (uint32_t)(x * y * z);
}

static inline bool nvair_entry_matches(const NVAirCompileOptions *opts, NVAirStage declared, const NVAirReflection *r) {
    if ((declared != NVAIR_STAGE_UNKNOWN && declared != r->stage) ||
        (opts->entry_name &&
         opts->entry_name[0] &&
         strncmp(opts->entry_name, r->entry_name, sizeof(r->entry_name) - 1)))
        return false;
    if (r->stage != NVAIR_STAGE_COMPUTE && r->stage != NVAIR_STAGE_MESH && r->stage != NVAIR_STAGE_OBJECT)
        return true;
    const NVAirMeshWorkgroup *group = &r->entry.group;
    if (opts->max_total_threads_per_threadgroup &&
        (!group->limit ||
         group->limit > opts->max_total_threads_per_threadgroup ||
         (r->stage != NVAIR_STAGE_COMPUTE && group->limit != opts->max_total_threads_per_threadgroup)))
        return false;
    const uint16_t *shape = opts->workgroup_size_override;
    if (shape[0] || shape[1] || shape[2]) {
        if (!shape[0] || (r->stage == NVAIR_STAGE_COMPUTE && !group->fixed))
            return false;
        for (unsigned i = 0; i < 3; ++i)
            if (group->size[i] != (shape[i] ? shape[i] : 1u))
                return false;
    }
    return true;
}

static inline bool nvair_cached_stage_matches(NVAirStage expected,
                                              const NVAirMeshWorkgroup *group,
                                              uint32_t actual,
                                              const NVAirReflection *reflection,
                                              const uint16_t local_size[3]) {
    if (!reflection || actual != expected || reflection->stage != expected)
        return false;
    if (expected != NVAIR_STAGE_COMPUTE && expected != NVAIR_STAGE_MESH && expected != NVAIR_STAGE_OBJECT)
        return true;
    if (!group ||
        !local_size ||
        reflection->has_fixed_workgroup_size != group->fixed ||
        reflection->max_threads_per_threadgroup != group->limit)
        return false;
    if (expected == NVAIR_STAGE_COMPUTE)
        return !group->fixed || !memcmp(reflection->workgroup_size, group->size, sizeof(group->size));
    const uint32_t count = nvair_workgroup_threads(group->size[0], group->size[1], group->size[2]);
    if (!count || (group->limit && count > group->limit))
        return false;
    // NAK runs a logical mesh or task group on at most one physical warp.
    if (local_size[0] != (count > NVAIR_WARP_SIZE ? NVAIR_WARP_SIZE : count) ||
        local_size[1] != 1u ||
        local_size[2] != 1u)
        return false;
    if (group->fixed) {
        for (unsigned i = 0; i < 3; ++i)
            if (reflection->workgroup_size[i] != group->size[i])
                return false;
    }
    return true;
}

static inline bool nvair_workgroup_fits(const NVAirReflection *refl, uint64_t x, uint64_t y, uint64_t z) {
    const uint32_t total = nvair_workgroup_threads(x, y, z);
    return total &&
           (!refl->max_threads_per_threadgroup || total <= refl->max_threads_per_threadgroup) &&
           (!refl->has_fixed_workgroup_size ||
            (x == refl->workgroup_size[0] && y == refl->workgroup_size[1] && z == refl->workgroup_size[2]));
}

typedef struct NVAirMetallibEntry {
    char name[128];
    NVAirStage stage;
    uint16_t air_version[2];
    uint16_t lang_version[2];
    uint8_t patch_type;
    uint8_t patch_points;
    uint64_t bitcode_offset;
    uint64_t bitcode_size;
    uint8_t sha256[32];
} NVAirMetallibEntry;

enum {
    NVAIR_MATRIX_NONE = 0,
    NVAIR_MATRIX_REQUIRED = 1,
    NVAIR_MATRIX_UNKNOWN = 2,
};

typedef struct NVAirShaderResult {
    NVAirStatus status;
    uint8_t sm;
    uint8_t matrix_usage;
    bool prefer_unsplit_single_warp;
    NVAirStage stage;
    uint8_t num_gprs;
    uint8_t num_control_barriers;
    uint32_t max_warps_per_sm;
    uint32_t num_instrs;
    uint64_t num_static_cycles;
    uint32_t slm_size;
    uint32_t crs_size;
    uint32_t smem_size;
    uint16_t smem_scratch_per_thread;
    uint16_t local_size[3];
    bool writes_depth;
    bool z_min_bounded;
    bool z_max_bounded;
    bool early_fragment_tests;
    bool uses_sample_shading;
    bool writes_layer;
    bool writes_point_size;
    uint8_t clip_enable;
    uint8_t cull_enable;
    uint32_t sph[32];
    uint32_t gs_sph[32];
    bool has_gs_sph;
    uint8_t mesh_topology;
    uint16_t mesh_max_vertices;
    uint16_t mesh_max_primitives;
    uint32_t task_payload_smem_size;
    const uint8_t *code;
    uint32_t code_size;
    const uint8_t *rodata;
    uint32_t rodata_size;
    const char *asm_str;
    const char *nir_str;
    uint8_t cache_key[32];
    bool cache_hit;
    NVAirReflection reflection;
    char error_msg[512];
} NVAirShaderResult;

// A validated workgroup reserves a full private frame for every lane in the last warp.
static inline uint32_t nvair_workgroup_smem_size(const NVAirShaderResult *result, uint32_t threads) {
    const uint32_t lanes = (threads + NVAIR_WARP_SIZE - 1u) & ~(NVAIR_WARP_SIZE - 1u);
    const uint32_t scratch = lanes * result->smem_scratch_per_thread;
    return scratch > result->smem_size ? scratch : result->smem_size;
}

typedef struct NVAirQmdCbuf {
    uint32_t index;
    uint32_t size;
    uint64_t addr;
} NVAirQmdCbuf;

typedef struct NVAirQmdDesc {
    uint64_t program_addr;
    uint32_t smem_size; // Total bytes including dynamic bindings. Zero selects the workgroup minimum.
    uint32_t grid_size[3];
    uint16_t local_size[3];
    uint32_t num_cbufs;
    NVAirQmdCbuf cbufs[8];
} NVAirQmdDesc;

typedef struct NVAirDeviceDesc {
    uint8_t sm;
    uint16_t chipset;
    uint16_t cls_gpfifo;
    uint16_t cls_eng3d;
    uint16_t cls_compute;
    uint16_t cls_copy;
    uint16_t tpc_count;
    bool disable_tensor_cores;
    uint64_t vram_bytes;
} NVAirDeviceDesc;

typedef struct NVAirCompiler NVAirCompiler;

NVAIR_API NVAirCompiler *nvair_compiler_create(uint8_t sm);
NVAIR_API NVAirCompiler *nvair_compiler_create_for_device(const NVAirDeviceDesc *desc);
NVAIR_API void nvair_compiler_destroy(NVAirCompiler *compiler);
NVAIR_API bool nvair_supports_raytracing_runtime(const void *data, size_t size);

NVAIR_API NVAirStatus nvair_metallib_list(
    const void *data, size_t size, NVAirMetallibEntry *out_entries, uint32_t max_entries, uint32_t *out_total_count);

// A value set can cover several entries. Names absent from this entry return UINT64_MAX.
NVAIR_API NVAirStatus nvair_resolve_constant_indices(
    const void *data, size_t size, const char *entry_name, const char *const *names, size_t count, uint64_t *indices);

NVAIR_API NVAirStatus nvair_compile_metallib(NVAirCompiler *compiler,
                                             const void *data,
                                             size_t size,
                                             const NVAirCompileOptions *options,
                                             NVAirShaderResult **out_result);

NVAIR_API NVAirStatus nvair_compile_bitcode(NVAirCompiler *compiler,
                                            const void *bitcode,
                                            size_t bitcode_size,
                                            const NVAirCompileOptions *options,
                                            NVAirShaderResult **out_result);

typedef enum NVAirBuiltinShader {
    NVAIR_BUILTIN_FULLSCREEN_VS = 0,
    NVAIR_BUILTIN_MIPGEN_2D_FS = 1,
    NVAIR_BUILTIN_MIPGEN_3D_FS = 2,
    NVAIR_BUILTIN_MSAA_RESOLVE_FS = 3,
    NVAIR_BUILTIN_INDIRECT_DISPATCH_PREP_CS = 4,
    NVAIR_BUILTIN_ICB_COMPUTE_PREP_CS = 5,
    NVAIR_BUILTIN_ICB_RENDER_PREP_CS = 6,
    NVAIR_BUILTIN_MSAA_DEPTH_RESOLVE_FS = 7,
    NVAIR_BUILTIN_BUFFER_COPY_CS = 8,
    NVAIR_BUILTIN_BUFFER_FILL_CS = 9,
    NVAIR_BUILTIN_PATCH_VS,
    NVAIR_BUILTIN_TRIANGLE_TCS,
    NVAIR_BUILTIN_QUAD_TCS,
    NVAIR_BUILTIN_MSAA_STENCIL_RESOLVE_FS,
    NVAIR_BUILTIN_COUNT,
} NVAirBuiltinShader;

NVAIR_API NVAirStatus nvair_compile_builtin_shader(NVAirCompiler *compiler,
                                                   NVAirBuiltinShader kind,
                                                   NVAirShaderResult **out_result);

NVAIR_API void nvair_result_destroy(NVAirShaderResult *result);

NVAIR_API uint32_t nvair_qmd_size(const NVAirCompiler *compiler);
NVAIR_API bool nvair_qmd_dispatch_size_layout(const NVAirCompiler *compiler,
                                              uint32_t out_byte_offset[3],
                                              uint32_t out_byte_size[3]);
NVAIR_API NVAirStatus nvair_fill_qmd(const NVAirCompiler *compiler,
                                     const NVAirShaderResult *result,
                                     const NVAirQmdDesc *desc,
                                     void *qmd_out,
                                     size_t qmd_size);

typedef enum NVAirArgSlotKind {
    NVAIR_ARG_SLOT_CONSTANT = 0,
    NVAIR_ARG_SLOT_BUFFER = 1,
    NVAIR_ARG_SLOT_TEXTURE = 2,
    NVAIR_ARG_SLOT_SAMPLER = 3,
    NVAIR_ARG_SLOT_INDIRECT_BUFFER = 4,
    NVAIR_ARG_SLOT_ICB = 5,
    NVAIR_ARG_SLOT_RENDER_PIPELINE = 6,
    NVAIR_ARG_SLOT_COMPUTE_PIPELINE = 7,
    NVAIR_ARG_SLOT_VISIBLE_FUNC_TABLE = 8,
    NVAIR_ARG_SLOT_INTERSECTION_FUNC_TABLE = 9,
    NVAIR_ARG_SLOT_PRIMITIVE_ACCELERATION_STRUCTURE = 10,
    NVAIR_ARG_SLOT_INSTANCE_ACCELERATION_STRUCTURE = 11,
} NVAirArgSlotKind;

typedef struct NVAirArgBufferSlot {
    uint32_t arg_index;
    uint32_t byte_offset;
    uint32_t byte_size;
    NVAirArgSlotKind kind;
    int32_t nested_layout_index;
} NVAirArgBufferSlot;

typedef struct NVAirArgBufferLayout {
    uint32_t encoded_length;
    uint32_t alignment;
    uint32_t first_slot;
    uint32_t num_slots;
} NVAirArgBufferLayout;

typedef struct NVAirArgBufferReflection {
    NVAirArgBufferLayout *layouts;
    uint32_t num_layouts;
    NVAirArgBufferSlot *slots;
    uint32_t num_slots;
} NVAirArgBufferReflection;

NVAIR_API NVAirStatus nvair_reflect_arg_buffer(const void *data,
                                               size_t size,
                                               bool is_metallib,
                                               const char *entry_name,
                                               uint32_t buffer_index,
                                               NVAirArgBufferReflection **out_reflection);
NVAIR_API void nvair_arg_buffer_reflection_destroy(NVAirArgBufferReflection *refl);

NVAIR_API void nvair_sha256(const void *data, size_t size, uint8_t out_hash[32]);

NVAIR_API NVAirStatus nvair_archive_key(NVAirCompiler *compiler,
                                        const void *payload,
                                        size_t size,
                                        const NVAirCompileOptions *options,
                                        uint8_t out_key[32],
                                        NVAirStage *declared);

NVAIR_API NVAirStatus nvair_compute_cache_key(NVAirCompiler *compiler,
                                              const void *payload,
                                              size_t payload_size,
                                              bool is_metallib,
                                              const NVAirCompileOptions *options,
                                              uint8_t out_key[32]);

NVAIR_API NVAirStatus nvair_compute_cache_key_and_stage(NVAirCompiler *compiler,
                                                        const void *payload,
                                                        size_t payload_size,
                                                        bool is_metallib,
                                                        const NVAirCompileOptions *options,
                                                        uint8_t out_key[32],
                                                        NVAirStage *out_stage);

NVAIR_API NVAirStatus nvair_compute_cache_key_and_constraints(NVAirCompiler *compiler,
                                                              const void *payload,
                                                              size_t payload_size,
                                                              bool is_metallib,
                                                              const NVAirCompileOptions *options,
                                                              uint8_t out_key[32],
                                                              NVAirStage *out_stage,
                                                              NVAirMeshWorkgroup *out_group);

NVAIR_API NVAirStatus nvair_mesh_entry_cache_key(NVAirCompiler *compiler,
                                                 const void *payload,
                                                 size_t payload_size,
                                                 bool is_metallib,
                                                 const NVAirCompileOptions *options,
                                                 uint8_t out_key[32],
                                                 NVAirMeshEntry *out_entry);

static inline bool nvair_object_storage_matches(const NVAirObjectStorage *storage,
                                                const NVAirReflection *reflection,
                                                uint32_t payload_bytes,
                                                uint32_t shared_bytes) {
    if (payload_bytes != storage->payload_bytes ||
        shared_bytes < payload_bytes ||
        reflection->num_bindings > NVAIR_MAX_BINDINGS)
        return false;
    uint32_t remaining = storage->mask;
    for (uint32_t i = 0; i < reflection->num_bindings; ++i) {
        const NVAirBinding *binding = &reflection->bindings[i];
        if (binding->kind != NVAIR_BINDING_THREADGROUP)
            continue;
        if (binding->slot >= NV_ROOT_CBUF_MAX_TG_BUFFERS ||
            !(remaining & (1u << binding->slot)) ||
            binding->arg_index != storage->arg_index[binding->slot] ||
            binding->address_space != NVAIR_ADDRESS_SPACE_THREADGROUP ||
            binding->array_size != 1 ||
            binding->access != NVAIR_ACCESS_READ_WRITE)
            return false;
        remaining &= ~(1u << binding->slot);
    }
    return remaining == 0;
}

NVAIR_API NVAirStatus nvair_mesh_entry_cache_key_and_storage(NVAirCompiler *compiler,
                                                             const void *payload,
                                                             size_t payload_size,
                                                             bool is_metallib,
                                                             const NVAirCompileOptions *options,
                                                             uint8_t out_key[32],
                                                             NVAirMeshEntry *out_entry,
                                                             NVAirObjectStorage *out_storage);

NVAIR_API NVAirStatus nvair_result_serialize(const NVAirShaderResult *result,
                                             const uint8_t key[32],
                                             uint8_t **out_data,
                                             size_t *out_size);

NVAIR_API NVAirStatus nvair_result_deserialize(
    const void *data, size_t size, const uint8_t *expected_key, uint8_t expected_sm, NVAirShaderResult **out_result);

NVAIR_API void nvair_free_blob(void *blob);

NVAIR_API uint64_t nvair_linked_function_key(const char *name,
                                             const void *bitcode,
                                             size_t bitcode_size,
                                             const NVAirFunctionConstant *fconsts,
                                             uint32_t num_fconsts);

NVAIR_API uint64_t nvair_visible_function_id(const char *name,
                                             const void *bitcode,
                                             size_t bitcode_size,
                                             const NVAirFunctionConstant *fconsts,
                                             uint32_t num_fconsts);

#ifdef __cplusplus
}
#endif

#endif
