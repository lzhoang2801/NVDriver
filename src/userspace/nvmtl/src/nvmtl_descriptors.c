//
// nvmtl_descriptors.c
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvmtl/nvmtl_hw.h"

#include <stddef.h>
#include <string.h>

#include "cl9097.h"
#include "cl9297.h"
#include "clcb97.h"
#include "clcd97.h"
#include "cl9097tex.h"
#include "cla097tex.h"
#include "clb197tex.h"
#include "drf.h"
#include "../../nv_device_profile.h"
#include "nil.h"
#include "util/bitpack_helpers.h"
#include "util/format/u_format.h"
#include "util/format_srgb.h"
#include "util/u_math.h"

enum {
    NVMTL_LINEAR_ALIGNMENT = 32,
    NVMTL_TILED_ALIGNMENT = 512,
    NVMTL_STENCIL_ALIGNMENT = 4096,
    NVMTL_TIC_VA_BITS = 48,
    NVMTL_TIC_V2_VA_BITS = 57,
};

_Static_assert(sizeof(struct nv_device_info) <= sizeof(((NVMTLDeviceInfo *)0)->nv_dev_raw),
               "nv_dev_raw buffer too small for nv_device_info");
_Static_assert(sizeof(struct nil_image) <= sizeof(((NVMTLTextureLayout *)0)->nil_image_raw),
               "nil_image_raw buffer too small for nil_image");

_Static_assert(offsetof(NVMTLRootCbuf, stage_region_va) == NV_ROOT_CBUF_STAGE_REGION_VA_OFFSET, "stage region pointer");
_Static_assert(offsetof(NVMTLRootCbuf, stage_region) == NV_ROOT_CBUF_STAGE_REGION_OFFSET, "stage region bounds");
_Static_assert(offsetof(NVMTLRootCbuf, buffers) == NV_ROOT_CBUF_BUFFERS_OFFSET, "root cbuf buffers offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, buffer_sizes) == NV_ROOT_CBUF_BUFFER_SIZES_OFFSET,
               "root cbuf buffer_sizes offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, textures) == NV_ROOT_CBUF_TEXTURES_OFFSET, "root cbuf textures offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, samplers) == NV_ROOT_CBUF_SAMPLERS_OFFSET, "root cbuf samplers offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, tg_offsets) == NV_ROOT_CBUF_TG_OFFSETS_OFFSET,
               "root cbuf tg_offsets offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, grid_threads) == NV_ROOT_CBUF_GRID_THREADS_OFFSET,
               "root cbuf grid_threads offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, grid_groups) == NV_ROOT_CBUF_GRID_GROUPS_OFFSET,
               "root cbuf grid_groups offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, mesh_grid_limit) == NV_ROOT_CBUF_MESH_GRID_LIMIT_OFFSET,
               "root cbuf mesh grid limit offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, tg_threads) == NV_ROOT_CBUF_TG_THREADS_OFFSET,
               "root cbuf tg_threads offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, base_draw) == NV_ROOT_CBUF_BASE_DRAW_OFFSET,
               "root cbuf base_draw offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, sample_locs) == NV_ROOT_CBUF_SAMPLE_LOCS_OFFSET,
               "root cbuf sample_locs offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, sample_masks) == NV_ROOT_CBUF_SAMPLE_MASKS_OFFSET,
               "root cbuf sample_masks offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, printf_buf) == NV_ROOT_CBUF_PRINTF_BUF_OFFSET,
               "root cbuf printf_buf offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, rodata_va) == NV_ROOT_CBUF_RODATA_VA_OFFSET,
               "root cbuf rodata_va offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, sample_count) == NV_ROOT_CBUF_SAMPLE_COUNT_OFFSET,
               "root cbuf sample_count offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, inline_samplers) == NV_ROOT_CBUF_INLINE_SAMPLERS_OFFSET,
               "root cbuf inline_samplers offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, attribute_strides) == NV_ROOT_CBUF_ATTRIBUTE_STRIDES_OFFSET,
               "root cbuf attribute_strides offset mismatch");
_Static_assert(sizeof(NVMTLRootCbuf) == NV_ROOT_CBUF_TOTAL_SIZE, "root cbuf total size mismatch");

static inline const struct nv_device_info *get_nv_dev(const NVMTLDeviceInfo *dev) {
    return (const struct nv_device_info *)(const void *)dev->nv_dev_raw;
}

static inline const struct nil_image *get_nil_image(const NVMTLTextureLayout *layout) {
    return (const struct nil_image *)(const void *)layout->nil_image_raw;
}

bool nvmtl_device_info_init(uint8_t sm,
                            uint16_t chipset,
                            uint16_t cls_gpfifo,
                            uint16_t cls_eng3d,
                            uint16_t cls_compute,
                            uint16_t cls_copy,
                            uint64_t vram_bytes,
                            const char *chip_name,
                            NVMTLDeviceInfo *out) {
    const NVAirDeviceDesc desc = {
        .sm = sm,
        .chipset = chipset,
        .cls_gpfifo = cls_gpfifo,
        .cls_eng3d = cls_eng3d,
        .cls_compute = cls_compute,
        .cls_copy = cls_copy,
        .vram_bytes = vram_bytes,
    };
    return nvmtl_device_info_from_desc(&desc, chip_name, out);
}

bool nvmtl_device_info_from_desc(const NVAirDeviceDesc *desc, const char *chip_name, NVMTLDeviceInfo *out) {
    if (!desc || !out)
        return false;
    memset(out, 0, sizeof(*out));
    struct nv_device_info dev;
    if (!nv_build_device_info(desc, &dev, &out->matrix_k))
        return false;
    if (chip_name && chip_name[0]) {
        strncpy(out->chip_name, chip_name, sizeof(out->chip_name) - 1u);
        strncpy(dev.device_name, chip_name, sizeof(dev.device_name) - 1u);
    } else {
        strncpy(out->chip_name, "NVIDIA GPU", sizeof(out->chip_name) - 1u);
    }

    out->sm = dev.sm;
    out->chipset = dev.chipset;
    out->cls_gpfifo = dev.cls_gpfifo;
    out->cls_eng3d = dev.cls_eng3d;
    out->cls_compute = dev.cls_compute;
    out->cls_copy = dev.cls_copy;
    out->cls_eng2d = dev.cls_eng2d;
    out->cls_m2mf = dev.cls_m2mf;
    out->metal_shared_bytes = 1024u * nv_gpu_profile(dev.sm)->limits.metal_shared_kib;
    out->tpc_count = dev.tpc_count;
    out->vram_bytes = dev.vram_size_B;
    memcpy(out->nv_dev_raw, &dev, sizeof(dev));
    return true;
}

bool nvmtl_zcull_layout(const NVMTLDeviceInfo *dev, uint32_t width, uint32_t height, NVMTLZcullLayout *out) {
    _Static_assert(NVMTL_ZCULL_MAX_SUBREGIONS == nil_MAX_SUBREGIONS, "NIL subregion count");
    _Static_assert(sizeof(NVMTLZcullInfo) == offsetof(struct nv_zcull_device_info, ctxsw_size), "RM topology");
    NVMTLZcullLayout layout = {0};
    if (!out || !nvmtl_preflight_zcull(dev, width, height, &layout))
        return false;
    struct nv_zcull_device_info info = {0};
    memcpy(&info, &dev->zcull, sizeof(dev->zcull));
    const struct nil_zcull z = nil_zcull_new(&info, 0, 0, width, height);
    if (z.x ||
        z.y ||
        z.width != layout.width ||
        z.height != layout.height ||
        z.normalized_aliquots != layout.normalized ||
        !z.aliquot_count ||
        z.aliquot_count > info.aliquot_total ||
        z.subregion_count != info.subregion_count ||
        z.region_format != NV9097_SET_ZCULL_REGION_FORMAT_TYPE_Z_4X4 ||
        z.subregion_algorithm > NV9297_ASSIGN_ZCULL_SUBREGIONS_ALGORITHM_Adaptive ||
        !z.align_B ||
        (z.align_B & (z.align_B - 1)) ||
        z.size_B != z.aliquot_count * info.zcull_region_byte_multiplier +
                        info.zcull_region_header_size +
                        info.zcull_subregion_header_size)
        return false;
    uint32_t total = 0;
    for (uint32_t i = 0; i < z.subregion_count; ++i) {
        const uint32_t word = z.subregions[i];
        const uint32_t count = NVVAL_GET(word, NV9297, SET_ZCULL_SUBREGION_ALLOCATION, ALIQUOTS);
        const uint32_t format = NVVAL_GET(word, NV9297, SET_ZCULL_SUBREGION_ALLOCATION, FORMAT);
        if (NVVAL_GET(word, NV9297, SET_ZCULL_SUBREGION_ALLOCATION, SUBREGION_ID) != i ||
            (word >> (DRF_HI(NV9297_SET_ZCULL_SUBREGION_ALLOCATION_FORMAT) + 1)) ||
            (!count) != (format == NV9297_SET_ZCULL_SUBREGION_ALLOCATION_FORMAT_NONE) ||
            (count &&
             format != NV9297_SET_ZCULL_SUBREGION_ALLOCATION_FORMAT_Z_4X8_2X2 &&
             format != NV9297_SET_ZCULL_SUBREGION_ALLOCATION_FORMAT_Z_8X8_4X2 &&
             format != NV9297_SET_ZCULL_SUBREGION_ALLOCATION_FORMAT_Z_16X16_4X2 &&
             format != NV9297_SET_ZCULL_SUBREGION_ALLOCATION_FORMAT_Z_16X16X2_4X4))
            return false;
        total += count;
        layout.subregions[i] = word;
    }
    if (total != z.aliquot_count)
        return false;
    layout.aliquots = total;
    layout.size = z.size_B;
    layout.alignment = z.align_B;
    layout.count = z.subregion_count;
    layout.algorithm = z.subregion_algorithm;
    *out = layout;
    return true;
}

bool nvmtl_zcull_address_valid(const NVMTLZcullLayout *layout, uint64_t address) {
    const uint64_t limit = (DRF_MASK(NV9097_SET_ZCULL_STORAGE_C_LIMIT_ADDRESS_UPPER) << 32) | UINT32_MAX;
    return layout &&
           layout->size &&
           layout->alignment &&
           address &&
           !(address % layout->alignment) &&
           address <= limit - layout->size;
}

static inline uint64_t align64_pow2(uint64_t val, uint64_t align) { return (val + align - 1ull) & ~(align - 1ull); }

enum {
    slm_lane_alignment = 16,
    slm_warp_alignment = 512,
    slm_tpc_alignment = 32 * 1024,
    slm_allocation_alignment = 128 * 1024,
};

uint32_t nvmtl_slm_warp_capacity(const NVMTLDeviceInfo *dev, uint64_t bytes) {
    if (!dev)
        return 0;
    const struct nv_device_info *nvdev = get_nv_dev(dev);
    const uint64_t warps_per_tpc = (uint64_t)nvdev->max_warps_per_mp * nvdev->mp_per_tpc;
    if (!warps_per_tpc || !nvdev->tpc_count)
        return 0;
    // Invert the hardware layout, discarding padding at each boundary before dividing.
    const uint64_t per_tpc = (bytes - bytes % slm_allocation_alignment) / nvdev->tpc_count;
    const uint64_t per_warp = (per_tpc - per_tpc % slm_tpc_alignment) / warps_per_tpc;
    const uint64_t limit = DRF_MASK(NV9097_SET_SHADER_LOCAL_MEMORY_E_DEFAULT_SIZE_PER_WARP);
    const uint64_t capacity = per_warp < limit ? per_warp : limit;
    return (uint32_t)(capacity - capacity % slm_warp_alignment);
}

bool nvmtl_compute_slm_layout(const NVMTLDeviceInfo *dev,
                              uint32_t slm_bytes_per_lane,
                              uint32_t crs_bytes_per_warp,
                              uint64_t *out_bytes_per_warp,
                              uint64_t *out_bytes_per_tpc,
                              uint64_t *out_total_bytes) {
    if (!dev || !out_bytes_per_warp || !out_bytes_per_tpc || !out_total_bytes) {
        return false;
    }

    const uint32_t max_slm_per_lane = nv_max_slm_per_lane(dev->cls_compute);
    if (slm_bytes_per_lane > max_slm_per_lane) {
        return false;
    }

    const struct nv_device_info *nvdev = get_nv_dev(dev);
    uint64_t lane_slm = align64_pow2((uint64_t)slm_bytes_per_lane, slm_lane_alignment);
    uint64_t warp_crs = align64_pow2((uint64_t)crs_bytes_per_warp, slm_warp_alignment);
    uint64_t bytes_per_warp = lane_slm * NVAIR_WARP_SIZE + warp_crs;
    if (bytes_per_warp < slm_warp_alignment) {
        bytes_per_warp = slm_warp_alignment;
    }
    bytes_per_warp = align64_pow2(bytes_per_warp, slm_warp_alignment);
    if (bytes_per_warp > DRF_MASK(NV9097_SET_SHADER_LOCAL_MEMORY_E_DEFAULT_SIZE_PER_WARP)) {
        return false;
    }

    uint64_t warps_per_tpc = (uint64_t)nvdev->max_warps_per_mp * (uint64_t)nvdev->mp_per_tpc;
    if (!warps_per_tpc || !nvdev->tpc_count)
        return false;
    uint64_t bytes_per_tpc = align64_pow2(bytes_per_warp * warps_per_tpc, slm_tpc_alignment);
    uint64_t total_bytes = align64_pow2(bytes_per_tpc * nvdev->tpc_count, slm_allocation_alignment);

    *out_bytes_per_warp = bytes_per_warp;
    *out_bytes_per_tpc = bytes_per_tpc;
    *out_total_bytes = total_bytes;
    return true;
}

static enum pipe_swizzle to_pipe_swizzle(NVMTLSwizzle sw, enum pipe_swizzle identity) {
    switch (sw) {
    case NVMTL_SWIZZLE_ZERO:
        return PIPE_SWIZZLE_0;
    case NVMTL_SWIZZLE_ONE:
        return PIPE_SWIZZLE_1;
    case NVMTL_SWIZZLE_R:
        return PIPE_SWIZZLE_X;
    case NVMTL_SWIZZLE_G:
        return PIPE_SWIZZLE_Y;
    case NVMTL_SWIZZLE_B:
        return PIPE_SWIZZLE_Z;
    case NVMTL_SWIZZLE_A:
        return PIPE_SWIZZLE_W;
    default:
        return identity;
    }
}

static nil_view_type to_nil_view_type(NVMTLTextureViewType vt) {
    switch (vt) {
    case NVMTL_VIEW_1D:
        return NIL_VIEW_TYPE_1D;
    case NVMTL_VIEW_2D:
        return NIL_VIEW_TYPE_2D;
    case NVMTL_VIEW_3D:
        return NIL_VIEW_TYPE_3D;
    case NVMTL_VIEW_3D_SLICED:
        return NIL_VIEW_TYPE_3D_SLICED;
    case NVMTL_VIEW_CUBE:
        return NIL_VIEW_TYPE_CUBE;
    case NVMTL_VIEW_1D_ARRAY:
        return NIL_VIEW_TYPE_1D_ARRAY;
    case NVMTL_VIEW_2D_ARRAY:
        return NIL_VIEW_TYPE_2D_ARRAY;
    case NVMTL_VIEW_CUBE_ARRAY:
        return NIL_VIEW_TYPE_CUBE_ARRAY;
    default:
        return NIL_VIEW_TYPE_2D;
    }
}

static bool format_supported_by_nil(const struct nv_device_info *dev, enum pipe_format pf) {
    if (!dev || pf == PIPE_FORMAT_NONE) {
        return false;
    }
    return nil_format_supports_texturing(dev, pf) ||
           nil_format_supports_color_targets(dev, pf) ||
           nil_format_supports_depth_stencil(dev, pf) ||
           nil_format_supports_buffer(dev, pf);
}

static uint32_t max_mip_levels_for_extent(uint32_t w, uint32_t h, uint32_t d) {
    uint32_t m = w > h ? w : h;
    if (d > m) {
        m = d;
    }
    uint32_t levels = 1u;
    while (m > 1u) {
        m >>= 1u;
        ++levels;
    }
    return levels;
}

static bool nvmtl_validate_nil_image_info(const struct nv_device_info *dev, const struct nil_image_init_info *info) {
    if (!dev || !info || dev->cls_eng3d < FERMI_A) {
        return false;
    }
    if (info->format.p_format == PIPE_FORMAT_NONE || !format_supported_by_nil(dev, info->format.p_format)) {
        return false;
    }
    const uint32_t w = info->extent_px.width;
    const uint32_t h = info->extent_px.height;
    const uint32_t d = info->extent_px.depth;
    const uint32_t a = info->extent_px.array_len;
    if (w == 0u || h == 0u || d == 0u || a == 0u) {
        return false;
    }
    if (w > NVMTL_MAX_2D_DIMENSION ||
        h > NVMTL_MAX_2D_DIMENSION ||
        d > NVMTL_MAX_3D_DIMENSION ||
        a > NVMTL_MAX_ARRAY_LAYERS) {
        return false;
    }
    if (info->levels == 0u ||
        info->levels > NVMTL_MAX_MIP_LEVELS ||
        info->levels > max_mip_levels_for_extent(w, h, d)) {
        return false;
    }
    if (info->samples != 1u && info->samples != 2u && info->samples != 4u && info->samples != 8u) {
        return false;
    }
    switch (info->dim) {
    case NIL_IMAGE_DIM_1D:
        if (h != 1u || d != 1u || info->samples != 1u) {
            return false;
        }
        break;
    case NIL_IMAGE_DIM_2D:
        if (d != 1u) {
            return false;
        }
        if (info->samples > 1u && info->levels != 1u) {
            return false;
        }
        break;
    case NIL_IMAGE_DIM_3D:
        if (w > NVMTL_MAX_3D_DIMENSION ||
            h > NVMTL_MAX_3D_DIMENSION ||
            d > NVMTL_MAX_3D_DIMENSION ||
            a != 1u ||
            info->samples != 1u) {
            return false;
        }
        break;
    default:
        return false;
    }
    if ((info->usage & NIL_IMAGE_USAGE_LINEAR_BIT) != 0u) {
        if (info->dim != NIL_IMAGE_DIM_2D ||
            info->samples != 1u ||
            info->levels != 1u ||
            a != 1u ||
            (info->usage & NIL_IMAGE_USAGE_SPARSE_RESIDENCY_BIT) != 0u ||
            util_format_is_compressed(info->format.p_format) ||
            util_format_is_depth_or_stencil(info->format.p_format)) {
            return false;
        }
        if (info->explicit_row_stride_B != 0u) {
            uint64_t min_row = (uint64_t)w * (uint64_t)util_format_get_blocksize(info->format.p_format);
            if ((uint64_t)info->explicit_row_stride_B < min_row ||
                (info->explicit_row_stride_B & (NVMTL_LINEAR_ALIGNMENT - 1u)) != 0u) {
                return false;
            }
        }
    }
    return true;
}

static bool nvmtl_validate_nil_view(const struct nv_device_info *dev,
                                    const struct nil_image *img,
                                    const struct nil_view *view,
                                    uint64_t gpu_va) {
    if (!dev || !img || !view || dev->cls_eng3d < FERMI_A || gpu_va == 0ull) {
        return false;
    }
    if (img->num_levels == 0u ||
        img->num_levels > NVMTL_MAX_MIP_LEVELS ||
        img->sample_layout == NIL_SAMPLE_LAYOUT_INVALID) {
        return false;
    }
    const enum pipe_format vf = view->format.p_format;
    if (vf == PIPE_FORMAT_NONE || img->format.p_format == PIPE_FORMAT_NONE) {
        return false;
    }
    if (util_format_get_blocksize(img->format.p_format) != util_format_get_blocksize(vf)) {
        return false;
    }
    if (view->num_levels == 0u ||
        view->base_level >= img->num_levels ||
        view->num_levels > img->num_levels - view->base_level ||
        view->array_len == 0u) {
        return false;
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        if ((uint32_t)view->swizzle[i] > (uint32_t)PIPE_SWIZZLE_1) {
            return false;
        }
    }

    switch (view->view_type) {
    case NIL_VIEW_TYPE_1D:
    case NIL_VIEW_TYPE_1D_ARRAY:
        if (img->dim != NIL_IMAGE_DIM_1D ||
            img->extent_px.depth != 1u ||
            view->base_array_layer >= img->extent_px.array_len ||
            view->array_len > img->extent_px.array_len - view->base_array_layer) {
            return false;
        }
        break;
    case NIL_VIEW_TYPE_2D:
    case NIL_VIEW_TYPE_2D_ARRAY:
        if (img->dim != NIL_IMAGE_DIM_2D ||
            img->extent_px.depth != 1u ||
            view->base_array_layer >= img->extent_px.array_len ||
            view->array_len > img->extent_px.array_len - view->base_array_layer) {
            return false;
        }
        break;
    case NIL_VIEW_TYPE_CUBE:
    case NIL_VIEW_TYPE_CUBE_ARRAY:
        if (img->dim != NIL_IMAGE_DIM_2D ||
            img->sample_layout != NIL_SAMPLE_LAYOUT_1X1 ||
            u_minify(img->extent_px.width, view->base_level) != u_minify(img->extent_px.height, view->base_level) ||
            (view->view_type == NIL_VIEW_TYPE_CUBE && view->array_len != NVMTL_CUBE_FACES) ||
            (view->array_len % NVMTL_CUBE_FACES) != 0u ||
            view->base_array_layer >= img->extent_px.array_len ||
            view->array_len > img->extent_px.array_len - view->base_array_layer) {
            return false;
        }
        break;
    case NIL_VIEW_TYPE_3D:
        if (img->dim != NIL_IMAGE_DIM_3D || view->base_array_layer != 0u || view->array_len != 1u) {
            return false;
        }
        break;
    case NIL_VIEW_TYPE_3D_SLICED: {
        const uint32_t lvl_depth = u_minify(img->extent_px.depth, view->base_level);
        if (img->dim != NIL_IMAGE_DIM_3D ||
            view->num_levels != 1u ||
            img->levels[view->base_level].tiling.z_log2 != 0u ||
            view->base_array_layer >= lvl_depth ||
            view->array_len > lvl_depth - view->base_array_layer) {
            return false;
        }
        break;
    }
    default:
        return false;
    }

    if (view->access == NIL_VIEW_ACCESS_STORAGE) {
        if (util_format_is_srgb(vf) || view->num_levels != 1u || !nil_format_supports_storage(dev, vf)) {
            return false;
        }
        if (img->sample_layout != NIL_SAMPLE_LAYOUT_1X1 && (img->dim != NIL_IMAGE_DIM_2D || view->base_level != 0u)) {
            return false;
        }
    } else if (view->access == NIL_VIEW_ACCESS_TEXTURE) {
        if (!nil_format_supports_texturing(dev, vf)) {
            return false;
        }
    } else {
        return false;
    }

    const bool hopper_tic = (dev->cls_eng3d >= HOPPER_A);
    const uint32_t va_bits = hopper_tic ? NVMTL_TIC_V2_VA_BITS : NVMTL_TIC_VA_BITS;
    if ((gpu_va >> va_bits) != 0ull) {
        return false;
    }
    const struct nil_image_level *lvl0 = &img->levels[0];
    if (lvl0->tiling.gob_type == NIL_GOB_TYPE_LINEAR) {
        const uint64_t addr = gpu_va + (uint64_t)view->base_array_layer * img->array_stride_B + lvl0->offset_B;
        const uint32_t pitch = lvl0->row_stride_B;
        const uint32_t max_pitch = hopper_tic ? (1u << 22) : (1u << 21);
        if (img->dim != NIL_IMAGE_DIM_2D ||
            (view->view_type != NIL_VIEW_TYPE_2D && view->view_type != NIL_VIEW_TYPE_2D_ARRAY) ||
            img->sample_layout != NIL_SAMPLE_LAYOUT_1X1 ||
            view->base_level != 0u ||
            view->num_levels != 1u ||
            (addr & (NVMTL_LINEAR_ALIGNMENT - 1u)) != 0ull ||
            (addr >> va_bits) != 0ull ||
            (pitch & (NVMTL_LINEAR_ALIGNMENT - 1u)) != 0u ||
            pitch == 0u ||
            pitch >= max_pitch) {
            return false;
        }
    } else {
        const uint64_t layer_off = (view->view_type == NIL_VIEW_TYPE_3D_SLICED)
                                       ? nil_image_level_z_offset_B(img, view->base_level, view->base_array_layer)
                                       : (uint64_t)view->base_array_layer * img->array_stride_B;
        const uint64_t addr = gpu_va + layer_off;
        if ((addr & (NVMTL_TILED_ALIGNMENT - 1u)) != 0ull || (addr >> va_bits) != 0ull) {
            return false;
        }
    }
    return true;
}

static bool nvmtl_validate_nil_buffer_desc(const struct nv_device_info *dev,
                                           uint64_t gpu_va,
                                           enum pipe_format pf,
                                           uint32_t num_elements) {
    if (!dev ||
        dev->cls_eng3d < FERMI_A ||
        gpu_va == 0ull ||
        num_elements == 0u ||
        pf == PIPE_FORMAT_NONE ||
        !nil_format_supports_buffer(dev, pf)) {
        return false;
    }
    const uint32_t va_bits = (dev->cls_eng3d >= HOPPER_A) ? NVMTL_TIC_V2_VA_BITS : NVMTL_TIC_VA_BITS;
    return (gpu_va >> va_bits) == 0ull;
}

bool nvmtl_texture_layout_init(const NVMTLDeviceInfo *dev, const NVMTLTextureDesc *desc, NVMTLTextureLayout *out) {
    if (!dev ||
        !desc ||
        !out ||
        desc->width == 0u ||
        desc->mip_levels == 0u ||
        desc->mip_levels > NVMTL_MAX_MIP_LEVELS) {
        return false;
    }

    NVMTLFormatInfo fi;
    if (!nvmtl_format_lookup_for_device(dev, desc->mtl_pixel_format, &fi)) {
        return false;
    }

    const struct nv_device_info *nvdev = get_nv_dev(dev);
    enum pipe_format pf = (enum pipe_format)fi.pipe_format;
    if (!format_supported_by_nil(nvdev, pf)) {
        return false;
    }

    const bool separate_zs = (dev->cls_eng3d >= BLACKWELL_A) && fi.is_depth && fi.is_stencil && !desc->linear;
    enum pipe_format plane0_pf = pf;
    if (separate_zs) {
        if (pf == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
            plane0_pf = PIPE_FORMAT_Z32_FLOAT;
        } else if (pf == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
            plane0_pf = PIPE_FORMAT_Z24X8_UNORM;
        }
    }

    memset(out, 0, sizeof(*out));

    struct nil_image_init_info info;
    memset(&info, 0, sizeof(info));
    info.dim = (nil_image_dim)desc->dim;
    info.format = nil_format(plane0_pf);
    info.extent_px.width = desc->width;
    info.extent_px.height = desc->height ? desc->height : 1u;
    info.extent_px.depth = desc->depth ? desc->depth : 1u;
    info.extent_px.array_len = desc->array_len ? desc->array_len : 1u;
    info.levels = desc->mip_levels;
    info.samples = desc->sample_count ? desc->sample_count : 1u;
    info.modifier = desc->linear ? nil_DRM_FORMAT_MOD_LINEAR : nil_DRM_FORMAT_MOD_INVALID;
    info.usage = desc->linear ? NIL_IMAGE_USAGE_LINEAR_BIT : 0u;
    if (!desc->linear && desc->dim == NVMTL_TEX_DIM_3D) {
        info.usage |= NIL_IMAGE_USAGE_2D_VIEW_BIT;
    }
    info.explicit_row_stride_B = desc->explicit_row_stride_bytes;

    if (!nvmtl_validate_nil_image_info(nvdev, &info)) {
        return false;
    }

    struct nil_image img;
    memset(&img, 0, sizeof(img));
    nil_image_error err = nil_image_init(nvdev, &img, &info);
    if (err != NIL_IMAGE_ERROR_SUCCESS) {
        return false;
    }

    out->mtl_pixel_format = desc->mtl_pixel_format;
    out->pipe_format = fi.pipe_format;
    out->dim = desc->dim;
    out->width = info.extent_px.width;
    out->height = info.extent_px.height;
    out->depth = info.extent_px.depth;
    out->array_len = info.extent_px.array_len;
    out->mip_levels = img.num_levels;
    out->sample_count = info.samples;
    out->is_linear = (img.levels[0].tiling.gob_type == NIL_GOB_TYPE_LINEAR);
    out->size_bytes = img.size_B;
    out->array_stride_bytes = img.array_stride_B;
    out->align_bytes = img.align_B;
    out->tile_mode = img.tile_mode;
    out->pte_kind = img.pte_kind;
    out->compressed_pte_kind = img.compressed_pte_kind;
    out->sample_layout = img.sample_layout;

    for (uint32_t i = 0; i < img.num_levels && i < NVMTL_MAX_MIP_LEVELS; ++i) {
        out->levels[i].offset_bytes = img.levels[i].offset_B;
        out->levels[i].row_stride_bytes = img.levels[i].row_stride_B;
        out->levels[i].gob_type = img.levels[i].tiling.gob_type;
        out->levels[i].x_log2 = img.levels[i].tiling.x_log2;
        out->levels[i].y_log2 = img.levels[i].tiling.y_log2;
        out->levels[i].z_log2 = img.levels[i].tiling.z_log2;
    }

    memcpy(out->nil_image_raw, &img, sizeof(img));

    if (separate_zs) {
        struct nil_image_init_info st_info = info;
        st_info.format = nil_format(PIPE_FORMAT_S8_UINT);
        if (!nvmtl_validate_nil_image_info(nvdev, &st_info)) {
            return false;
        }
        struct nil_image st_img;
        memset(&st_img, 0, sizeof(st_img));
        // Both planes share one allocation and one uniform mapping kind.
        if (nil_image_init(nvdev, &st_img, &st_info) != NIL_IMAGE_ERROR_SUCCESS ||
            st_img.pte_kind != img.pte_kind ||
            st_img.compressed_pte_kind != img.compressed_pte_kind) {
            return false;
        }
        uint64_t st_align =
            st_img.align_B > NVMTL_STENCIL_ALIGNMENT ? (uint64_t)st_img.align_B : NVMTL_STENCIL_ALIGNMENT;
        uint64_t st_off = align64_pow2(img.size_B, st_align);
        out->has_separate_stencil = true;
        out->stencil_offset_bytes = st_off;
        out->stencil_array_stride_bytes = st_img.array_stride_B;
        out->size_bytes = st_off + st_img.size_B;
        if (st_img.align_B > out->align_bytes) {
            out->align_bytes = st_img.align_B;
        }
        for (uint32_t i = 0; i < st_img.num_levels && i < NVMTL_MAX_MIP_LEVELS; ++i) {
            out->stencil_levels[i].offset_bytes = st_img.levels[i].offset_B;
            out->stencil_levels[i].row_stride_bytes = st_img.levels[i].row_stride_B;
            out->stencil_levels[i].gob_type = st_img.levels[i].tiling.gob_type;
            out->stencil_levels[i].x_log2 = st_img.levels[i].tiling.x_log2;
            out->stencil_levels[i].y_log2 = st_img.levels[i].tiling.y_log2;
            out->stencil_levels[i].z_log2 = st_img.levels[i].tiling.z_log2;
        }
        memcpy(out->stencil_nil_image_raw, &st_img, sizeof(st_img));
    }
    return true;
}

static inline const struct nil_image *get_nil_stencil_image(const NVMTLTextureLayout *layout) {
    return (const struct nil_image *)(const void *)layout->stencil_nil_image_raw;
}

bool nvmtl_texture_view_compatible(const NVMTLTextureLayout *layout, const NVMTLFormatInfo *view) {
    if (!layout || !view || layout->pipe_format == PIPE_FORMAT_NONE || layout->pipe_format >= PIPE_FORMAT_COUNT)
        return false;

    enum pipe_format backing = (enum pipe_format)layout->pipe_format;
    if (view->pipe_format == PIPE_FORMAT_X32_S8X24_UINT)
        return backing == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT || backing == PIPE_FORMAT_X32_S8X24_UINT;
    if (view->pipe_format == PIPE_FORMAT_X24S8_UINT)
        return backing == PIPE_FORMAT_Z24_UNORM_S8_UINT || backing == PIPE_FORMAT_X24S8_UINT;
    if (layout->has_separate_stencil) {
        if (view->is_stencil)
            return view->is_depth ? view->pipe_format == backing : view->pipe_format == PIPE_FORMAT_S8_UINT;
        backing = get_nil_image(layout)->format.p_format;
    }
    return view->block_bytes == util_format_get_blocksize(backing) &&
           view->block_width == util_format_get_blockwidth(backing) &&
           view->block_height == util_format_get_blockheight(backing);
}

bool nvmtl_texture_pack_tic(const NVMTLDeviceInfo *dev,
                            const NVMTLTextureLayout *layout,
                            const NVMTLTextureViewDesc *view,
                            uint64_t gpu_va,
                            NVMTLTicDesc *out) {
    if (!dev || !layout || !view || !out) {
        return false;
    }

    uint64_t view_mtl_fmt = view->mtl_pixel_format ? view->mtl_pixel_format : layout->mtl_pixel_format;
    NVMTLFormatInfo fi;
    if (!nvmtl_format_lookup_for_device(dev, view_mtl_fmt, &fi) || !nvmtl_texture_view_compatible(layout, &fi)) {
        return false;
    }

    const struct nv_device_info *nvdev = get_nv_dev(dev);
    const struct nil_image *img = get_nil_image(layout);
    uint64_t eff_va = gpu_va;
    enum pipe_format pf = (enum pipe_format)fi.pipe_format;

    if (layout->has_separate_stencil) {
        if (fi.is_stencil && !fi.is_depth) {
            img = get_nil_stencil_image(layout);
            eff_va = gpu_va + layout->stencil_offset_bytes;
            pf = PIPE_FORMAT_S8_UINT;
        } else if (pf == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
            pf = PIPE_FORMAT_Z32_FLOAT;
        } else if (pf == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
            pf = PIPE_FORMAT_Z24X8_UNORM;
        }
    }

    if (!format_supported_by_nil(nvdev, pf)) {
        return false;
    }

    NVMTLTextureViewType eff_vt = view->view_type;
    if (layout->dim == NVMTL_TEX_DIM_3D && (eff_vt == NVMTL_VIEW_2D || eff_vt == NVMTL_VIEW_2D_ARRAY)) {
        eff_vt = NVMTL_VIEW_3D_SLICED;
    }

    if ((uint32_t)view->view_type > NVMTL_VIEW_CUBE_ARRAY || view->base_level >= layout->mip_levels)
        return false;
    const uint32_t num_levels = view->num_levels ? view->num_levels : layout->mip_levels - view->base_level;
    const uint32_t array_len = view->array_len ? view->array_len : 1u;
    if ((view->view_type == NVMTL_VIEW_1D || view->view_type == NVMTL_VIEW_2D) && array_len != 1u)
        return false;
    if (layout->is_linear && eff_vt != NVMTL_VIEW_2D && eff_vt != NVMTL_VIEW_2D_ARRAY)
        return false;

    struct nil_view nv;
    memset(&nv, 0, sizeof(nv));
    nv.view_type = to_nil_view_type(eff_vt);
    nv.access = view->storage_access ? NIL_VIEW_ACCESS_STORAGE : NIL_VIEW_ACCESS_TEXTURE;
    nv.format = nil_format(pf);
    nv.base_level = view->base_level;
    nv.num_levels = num_levels;
    nv.base_array_layer = view->base_array_layer;
    nv.array_len = array_len;
    nv.swizzle[0] = to_pipe_swizzle(view->swizzle[0], PIPE_SWIZZLE_X);
    nv.swizzle[1] = to_pipe_swizzle(view->swizzle[1], PIPE_SWIZZLE_Y);
    nv.swizzle[2] = to_pipe_swizzle(view->swizzle[2], PIPE_SWIZZLE_Z);
    nv.swizzle[3] = to_pipe_swizzle(view->swizzle[3], PIPE_SWIZZLE_W);
    // ARGB bytes share RGBA storage. A reinterpreted RGBA view carries its own swizzle.
    if (view_mtl_fmt == NVMTL_PIXEL_FORMAT_ARGB8_UNORM) {
        static const enum pipe_swizzle argb[] = {PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W, PIPE_SWIZZLE_X};
        for (unsigned i = 0; i < 4; ++i) {
            if (nv.swizzle[i] <= PIPE_SWIZZLE_W) {
                nv.swizzle[i] = argb[nv.swizzle[i]];
            }
        }
    }
    nv.min_lod_clamp = view->min_lod_clamp;

    if (!nvmtl_validate_nil_view(nvdev, img, &nv, eff_va)) {
        return false;
    }

    struct nil_descriptor desc = nil_image_view_descriptor(nvdev, img, &nv, eff_va);
    memcpy(out->bits, desc.bits, sizeof(out->bits));
    return true;
}

bool nvmtl_buffer_pack_tic(
    const NVMTLDeviceInfo *dev, uint64_t gpu_va, uint64_t mtl_pixel_format, uint32_t num_elements, NVMTLTicDesc *out) {
    if (!dev || !out) {
        return false;
    }

    NVMTLFormatInfo fi;
    if (mtl_pixel_format == NVMTL_PIXEL_FORMAT_ARGB8_UNORM ||
        !nvmtl_format_lookup_for_device(dev, mtl_pixel_format, &fi)) {
        return false;
    }

    const struct nv_device_info *nvdev = get_nv_dev(dev);
    enum pipe_format pf = (enum pipe_format)fi.pipe_format;
    if (!nvmtl_validate_nil_buffer_desc(nvdev, gpu_va, pf, num_elements)) {
        return false;
    }

    struct nil_descriptor desc = nil_buffer_descriptor(nvdev, gpu_va, nil_format(pf), num_elements);
    memcpy(out->bits, desc.bits, sizeof(out->bits));
    return true;
}

void nvmtl_null_pack_tic(const NVMTLDeviceInfo *dev, uint64_t zero_page_va, NVMTLTicDesc *out) {
    if (!dev || !out) {
        return;
    }
    const struct nv_device_info *nvdev = get_nv_dev(dev);
    const uint32_t va_bits = (nvdev->cls_eng3d >= HOPPER_A) ? NVMTL_TIC_V2_VA_BITS : NVMTL_TIC_VA_BITS;
    if (nvdev->cls_eng3d < FERMI_A ||
        (zero_page_va & (NVMTL_TILED_ALIGNMENT - 1u)) != 0ull ||
        (zero_page_va >> va_bits) != 0ull) {
        memset(out, 0, sizeof(*out));
        return;
    }
    struct nil_descriptor desc = nil_null_descriptor(nvdev, zero_page_va);
    memcpy(out->bits, desc.bits, sizeof(out->bits));
}

static bool gob_supports_cpu_copy(nil_gob_type gob) {
    switch ((enum nil_gob_type)gob) {
    case NIL_GOB_TYPE_FERMI_COLOR:
    case NIL_GOB_TYPE_TEGRA_COLOR:
    case NIL_GOB_TYPE_TURING_COLOR2_D:
    case NIL_GOB_TYPE_BLACKWELL8_BIT:
    case NIL_GOB_TYPE_BLACKWELL16_BIT:
        return true;
    default:
        return false;
    }
}

typedef struct NVMTLCpuCopySubresource {
    const struct nil_image_level *lvl;
    struct nil_Extent4D_Bytes lvl_B;
    struct nil_Offset4D_Bytes off_B;
    struct nil_Extent4D_Bytes ext_B;
    uint64_t layer_off_B;
} NVMTLCpuCopySubresource;

static bool prepare_cpu_copy_subresource(const NVMTLTextureLayout *layout,
                                         uint32_t mip_level,
                                         uint32_t slice,
                                         uint32_t x,
                                         uint32_t y,
                                         uint32_t z,
                                         uint32_t w,
                                         uint32_t h,
                                         uint32_t d,
                                         NVMTLCpuCopySubresource *out) {
    if (!layout ||
        !out ||
        mip_level >= layout->mip_levels ||
        slice >= layout->array_len ||
        w == 0u ||
        h == 0u ||
        d == 0u) {
        return false;
    }

    const struct nil_image *img = get_nil_image(layout);
    if (mip_level >= img->num_levels ||
        slice >= img->extent_px.array_len ||
        img->sample_layout != NIL_SAMPLE_LAYOUT_1X1) {
        return false;
    }

    struct nil_Extent4D_Pixels lvl_px = nil_image_level_extent_px(img, mip_level);
    if (x > lvl_px.width ||
        w > lvl_px.width - x ||
        y > lvl_px.height ||
        h > lvl_px.height - y ||
        z > lvl_px.depth ||
        d > lvl_px.depth - z) {
        return false;
    }
    const uint32_t bw = util_format_get_blockwidth(img->format.p_format);
    const uint32_t bh = util_format_get_blockheight(img->format.p_format);
    if ((bw > 1u && (x % bw) != 0u) || (bh > 1u && (y % bh) != 0u)) {
        return false;
    }

    // NIL linear/tiled CPU copies operate on a single array slice (extent.array_len == 1).
    lvl_px.array_len = 1u;
    const struct nil_Offset4D_Pixels off_px = {x, y, z, 0u};
    const struct nil_Extent4D_Pixels ext_px = {w, h, d, 1u};

    out->lvl = &img->levels[mip_level];
    out->lvl_B = nil_extent4d_px_to_B(lvl_px, img->format, img->sample_layout);
    out->off_B = nil_offset4d_px_to_B(off_px, img->format, img->sample_layout);
    out->ext_B = nil_extent4d_px_to_B(ext_px, img->format, img->sample_layout);
    out->layer_off_B = nil_image_level_layer_offset_B(img, mip_level, slice);
    return true;
}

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
                              size_t bytes_per_image) {
    NVMTLCpuCopySubresource sub;
    if (!gpu_mapped_base ||
        !src_linear ||
        !prepare_cpu_copy_subresource(layout, mip_level, slice, x, y, z, w, h, d, &sub)) {
        return false;
    }

    uint8_t *dst_base = (uint8_t *)gpu_mapped_base + sub.layer_off_B;
    size_t src_row = bytes_per_row ? bytes_per_row : (size_t)sub.ext_B.width;
    size_t src_plane = bytes_per_image ? bytes_per_image : (src_row * (size_t)sub.ext_B.height);

    if (sub.lvl->tiling.gob_type == NIL_GOB_TYPE_LINEAR) {
        for (uint32_t zi = 0; zi < sub.ext_B.depth; ++zi) {
            for (uint32_t yi = 0; yi < sub.ext_B.height; ++yi) {
                uint8_t *dst_row =
                    dst_base +
                    (size_t)(sub.off_B.z + zi) * (size_t)sub.lvl->row_stride_B * (size_t)sub.lvl_B.height +
                    (size_t)(sub.off_B.y + yi) * (size_t)sub.lvl->row_stride_B +
                    (size_t)sub.off_B.x;
                const uint8_t *src_row_ptr =
                    (const uint8_t *)src_linear + (size_t)zi * src_plane + (size_t)yi * src_row;
                memcpy(dst_row, src_row_ptr, sub.ext_B.width);
            }
        }
        return true;
    }

    if (!gob_supports_cpu_copy(sub.lvl->tiling.gob_type)) {
        return false;
    }

    nil_copy_linear_to_tiled(
        dst_base, sub.lvl_B, src_linear, src_row, src_plane, sub.off_B, sub.ext_B, &sub.lvl->tiling);
    return true;
}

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
                                size_t bytes_per_image) {
    NVMTLCpuCopySubresource sub;
    if (!gpu_mapped_base ||
        !dst_linear ||
        !prepare_cpu_copy_subresource(layout, mip_level, slice, x, y, z, w, h, d, &sub)) {
        return false;
    }

    const uint8_t *src_base = (const uint8_t *)gpu_mapped_base + sub.layer_off_B;
    size_t dst_row = bytes_per_row ? bytes_per_row : (size_t)sub.ext_B.width;
    size_t dst_plane = bytes_per_image ? bytes_per_image : (dst_row * (size_t)sub.ext_B.height);

    if (sub.lvl->tiling.gob_type == NIL_GOB_TYPE_LINEAR) {
        for (uint32_t zi = 0; zi < sub.ext_B.depth; ++zi) {
            for (uint32_t yi = 0; yi < sub.ext_B.height; ++yi) {
                const uint8_t *src_row_ptr =
                    src_base +
                    (size_t)(sub.off_B.z + zi) * (size_t)sub.lvl->row_stride_B * (size_t)sub.lvl_B.height +
                    (size_t)(sub.off_B.y + yi) * (size_t)sub.lvl->row_stride_B +
                    (size_t)sub.off_B.x;
                uint8_t *dst_row_ptr = (uint8_t *)dst_linear + (size_t)zi * dst_plane + (size_t)yi * dst_row;
                memcpy(dst_row_ptr, src_row_ptr, sub.ext_B.width);
            }
        }
        return true;
    }

    if (!gob_supports_cpu_copy(sub.lvl->tiling.gob_type)) {
        return false;
    }

    nil_copy_tiled_to_linear(
        dst_linear, dst_row, dst_plane, src_base, sub.lvl_B, sub.off_B, sub.ext_B, &sub.lvl->tiling);
    return true;
}

static inline void tsc_set_u32(uint32_t *word, uint32_t v, unsigned lo, unsigned hi) {
    *word |= util_bitpack_uint(v, lo, hi);
}

static inline void tsc_set_ufixed(uint32_t *word, float v, unsigned lo, unsigned hi) {
    *word |= util_bitpack_ufixed_clamp(v, lo, hi, 8);
}

static inline void tsc_set_sfixed(uint32_t *word, float v, unsigned lo, unsigned hi) {
    *word |= util_bitpack_sfixed_clamp(v, lo, hi, 8);
}

#define TSC_U(out, NV, i, FIELD, val)                                                                                  \
    tsc_set_u32(&(out)->bits[i], (val), DRF_LO(NV##_TEXSAMP##i##_##FIELD), DRF_HI(NV##_TEXSAMP##i##_##FIELD))

#define TSC_UF(out, NV, i, FIELD, val)                                                                                 \
    tsc_set_ufixed(&(out)->bits[i], (val), DRF_LO(NV##_TEXSAMP##i##_##FIELD), DRF_HI(NV##_TEXSAMP##i##_##FIELD))

#define TSC_SF(out, NV, i, FIELD, val)                                                                                 \
    tsc_set_sfixed(&(out)->bits[i], (val), DRF_LO(NV##_TEXSAMP##i##_##FIELD), DRF_HI(NV##_TEXSAMP##i##_##FIELD))

#define TSC_E(out, NV, i, FIELD, E) TSC_U(out, NV, i, FIELD, NV##_TEXSAMP##i##_##FIELD##_##E)

static uint32_t to_hw_addr_mode(NVMTLAddressMode m) {
    switch (m) {
    case NVMTL_ADDR_REPEAT:
        return NV9097_TEXSAMP0_ADDRESS_U_WRAP;
    case NVMTL_ADDR_MIRROR_REPEAT:
        return NV9097_TEXSAMP0_ADDRESS_U_MIRROR;
    case NVMTL_ADDR_MIRROR_CLAMP_TO_EDGE:
        return NV9097_TEXSAMP0_ADDRESS_U_MIRROR_ONCE_CLAMP_TO_EDGE;
    case NVMTL_ADDR_CLAMP_TO_HALF_BORDER:
        return NV9097_TEXSAMP0_ADDRESS_U_CLAMP_OGL;
    case NVMTL_ADDR_CLAMP_TO_ZERO:
    case NVMTL_ADDR_CLAMP_TO_BORDER:
        return NV9097_TEXSAMP0_ADDRESS_U_BORDER;
    case NVMTL_ADDR_CLAMP_TO_EDGE:
    default:
        return NV9097_TEXSAMP0_ADDRESS_U_CLAMP_TO_EDGE;
    }
}

static uint32_t to_hw_compare_op(NVMTLCompareFunc fn) {
    switch (fn) {
    case NVMTL_CMP_NEVER:
        return NV9097_TEXSAMP0_DEPTH_COMPARE_FUNC_ZC_NEVER;
    case NVMTL_CMP_LESS:
        return NV9097_TEXSAMP0_DEPTH_COMPARE_FUNC_ZC_LESS;
    case NVMTL_CMP_EQUAL:
        return NV9097_TEXSAMP0_DEPTH_COMPARE_FUNC_ZC_EQUAL;
    case NVMTL_CMP_LESS_EQUAL:
        return NV9097_TEXSAMP0_DEPTH_COMPARE_FUNC_ZC_LEQUAL;
    case NVMTL_CMP_GREATER:
        return NV9097_TEXSAMP0_DEPTH_COMPARE_FUNC_ZC_GREATER;
    case NVMTL_CMP_NOT_EQUAL:
        return NV9097_TEXSAMP0_DEPTH_COMPARE_FUNC_ZC_NOTEQUAL;
    case NVMTL_CMP_GREATER_EQUAL:
        return NV9097_TEXSAMP0_DEPTH_COMPARE_FUNC_ZC_GEQUAL;
    case NVMTL_CMP_ALWAYS:
    default:
        return NV9097_TEXSAMP0_DEPTH_COMPARE_FUNC_ZC_ALWAYS;
    }
}

static uint32_t to_hw_max_aniso(uint32_t aniso) {
    if (aniso >= 16u)
        return NV9097_TEXSAMP0_MAX_ANISOTROPY_ANISO_16_TO_1;
    if (aniso >= 12u)
        return NV9097_TEXSAMP0_MAX_ANISOTROPY_ANISO_12_TO_1;
    if (aniso >= 8u)
        return NV9097_TEXSAMP0_MAX_ANISOTROPY_ANISO_8_TO_1;
    if (aniso >= 4u)
        return NV9097_TEXSAMP0_MAX_ANISOTROPY_ANISO_4_TO_1;
    if (aniso >= 2u)
        return NV9097_TEXSAMP0_MAX_ANISOTROPY_ANISO_2_TO_1;
    return NV9097_TEXSAMP0_MAX_ANISOTROPY_ANISO_1_TO_1;
}

void nvmtl_sampler_pack_tsc(const NVMTLDeviceInfo *dev, const NVMTLSamplerDesc *desc, NVMTLTscDesc *out) {
    (void)dev;
    if (!desc || !out) {
        return;
    }
    memset(out, 0, sizeof(*out));

    TSC_U(out, NV9097, 0, ADDRESS_U, to_hw_addr_mode(desc->addr_u));
    TSC_U(out, NV9097, 0, ADDRESS_V, to_hw_addr_mode(desc->addr_v));
    TSC_U(out, NV9097, 0, ADDRESS_P, to_hw_addr_mode(desc->addr_w));

    if (desc->compare_enable) {
        TSC_U(out, NV9097, 0, DEPTH_COMPARE, 1u);
        TSC_U(out, NV9097, 0, DEPTH_COMPARE_FUNC, to_hw_compare_op(desc->compare_func));
    }

    TSC_U(out, NV9097, 0, S_R_G_B_CONVERSION, 1u);
    TSC_E(out, NV9097, 0, FONT_FILTER_WIDTH, SIZE_2);
    TSC_E(out, NV9097, 0, FONT_FILTER_HEIGHT, SIZE_2);

    bool use_aniso = (desc->max_anisotropy > 1u);
    if (use_aniso) {
        TSC_U(out, NV9097, 0, MAX_ANISOTROPY, to_hw_max_aniso(desc->max_anisotropy));
    }

    if (desc->mag_filter == NVMTL_FILTER_LINEAR) {
        TSC_E(out, NV9097, 1, MAG_FILTER, MAG_LINEAR);
    } else {
        TSC_E(out, NV9097, 1, MAG_FILTER, MAG_POINT);
    }

    if (desc->min_filter == NVMTL_FILTER_LINEAR) {
        if (use_aniso) {
            TSC_E(out, NV9097, 1, MIN_FILTER, MIN_ANISO);
        } else {
            TSC_E(out, NV9097, 1, MIN_FILTER, MIN_LINEAR);
        }
    } else {
        TSC_E(out, NV9097, 1, MIN_FILTER, MIN_POINT);
    }

    float min_lod = desc->lod_min_clamp;
    float max_lod = desc->lod_max_clamp;
    switch (desc->mip_filter) {
    case NVMTL_MIP_FILTER_LINEAR:
        TSC_E(out, NV9097, 1, MIP_FILTER, MIP_LINEAR);
        break;
    case NVMTL_MIP_FILTER_NEAREST:
        TSC_E(out, NV9097, 1, MIP_FILTER, MIP_POINT);
        break;
    case NVMTL_MIP_FILTER_NONE:
    default:
        TSC_E(out, NV9097, 1, MIP_FILTER, MIP_NONE);
        min_lod = 0.0f;
        max_lod = 0.0f;
        break;
    }

    if (desc->force_seams_on_cubemaps) {
        TSC_E(out, NVA097, 1, CUBEMAP_INTERFACE_FILTERING, USE_WRAP);
    } else {
        TSC_E(out, NVA097, 1, CUBEMAP_INTERFACE_FILTERING, AUTO_SPAN_SEAM);
    }
    if (desc->min_filter == NVMTL_FILTER_LINEAR &&
        desc->mag_filter == NVMTL_FILTER_LINEAR &&
        desc->mip_filter == NVMTL_MIP_FILTER_LINEAR)
        TSC_U(out, NVB197, 1, REDUCTION_FILTER, desc->reduction_filter);
    TSC_SF(out, NV9097, 1, MIP_LOD_BIAS, desc->lod_bias);

    if (desc->normalized_coords) {
        TSC_E(out, NVA097, 1, FLOAT_COORD_NORMALIZATION, USE_HEADER_SETTING);
    } else {
        TSC_E(out, NVA097, 1, FLOAT_COORD_NORMALIZATION, FORCE_UNNORMALIZED_COORDS);
    }

    uint32_t trilin_opt = 0u;
    if (desc->max_anisotropy >= 4u && desc->max_anisotropy < 12u) {
        trilin_opt = 6u;
    } else if (desc->max_anisotropy >= 2u && desc->max_anisotropy < 4u) {
        trilin_opt = 4u;
    }
    TSC_U(out, NV9097, 1, TRILIN_OPT, trilin_opt);

    TSC_UF(out, NV9097, 2, MIN_LOD_CLAMP, min_lod);
    TSC_UF(out, NV9097, 2, MAX_LOD_CLAMP, max_lod);

    float border_f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool clamp_zero = (desc->addr_u == NVMTL_ADDR_CLAMP_TO_ZERO ||
                       desc->addr_v == NVMTL_ADDR_CLAMP_TO_ZERO ||
                       desc->addr_w == NVMTL_ADDR_CLAMP_TO_ZERO);
    if (!clamp_zero) {
        if (desc->border_color == NVMTL_BORDER_OPAQUE_BLACK) {
            border_f[3] = 1.0f;
        } else if (desc->border_color == NVMTL_BORDER_OPAQUE_WHITE) {
            border_f[0] = 1.0f;
            border_f[1] = 1.0f;
            border_f[2] = 1.0f;
            border_f[3] = 1.0f;
        }
    }

    uint32_t border_u32[4];
    if (!clamp_zero && desc->border_color == NVMTL_BORDER_CUSTOM) {
        // Integer lanes may hold arbitrary bit patterns. Only float borders have an sRGB representation.
        memcpy(border_u32, desc->border_components, sizeof(border_u32));
        if (!desc->integer_border)
            memcpy(border_f, border_u32, sizeof(border_f));
    } else {
        memcpy(border_u32, border_f, sizeof(border_u32));
    }

    uint8_t srgb_r = util_format_linear_float_to_srgb_8unorm(border_f[0]);
    uint8_t srgb_g = util_format_linear_float_to_srgb_8unorm(border_f[1]);
    uint8_t srgb_b = util_format_linear_float_to_srgb_8unorm(border_f[2]);

    TSC_U(out, NV9097, 2, S_R_G_B_BORDER_COLOR_R, srgb_r);
    TSC_U(out, NV9097, 3, S_R_G_B_BORDER_COLOR_G, srgb_g);
    TSC_U(out, NV9097, 3, S_R_G_B_BORDER_COLOR_B, srgb_b);

    TSC_U(out, NV9097, 4, BORDER_COLOR_R, border_u32[0]);
    TSC_U(out, NV9097, 5, BORDER_COLOR_G, border_u32[1]);
    TSC_U(out, NV9097, 6, BORDER_COLOR_B, border_u32[2]);
    TSC_U(out, NV9097, 7, BORDER_COLOR_A, border_u32[3]);
}
