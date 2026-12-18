//
// nvmtl_formats.c
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvmtl/nvmtl_hw.h"

#include <string.h>

#include "nil.h"
#include "util/format/u_format.h"

static enum pipe_format mtl_to_pipe_format(uint64_t fmt) {
    switch (fmt) {
    case 1:
        return PIPE_FORMAT_A8_UNORM;
    case 10:
        return PIPE_FORMAT_R8_UNORM;
    case 11:
        return PIPE_FORMAT_R8_SRGB;
    case 12:
        return PIPE_FORMAT_R8_SNORM;
    case 13:
        return PIPE_FORMAT_R8_UINT;
    case 14:
        return PIPE_FORMAT_R8_SINT;

    case 20:
        return PIPE_FORMAT_R16_UNORM;
    case 22:
        return PIPE_FORMAT_R16_SNORM;
    case 23:
        return PIPE_FORMAT_R16_UINT;
    case 24:
        return PIPE_FORMAT_R16_SINT;
    case 25:
        return PIPE_FORMAT_R16_FLOAT;

    case 30:
        return PIPE_FORMAT_R8G8_UNORM;
    case 31:
        // Promote RG8Unorm_sRGB to hardware-native R8G8B8A8_SRGB with RG01 TIC swizzle
        // and 2B<->4B CPU/blit conversion so sRGB EOTF/OETF and blending run in hardware.
        return PIPE_FORMAT_R8G8B8A8_SRGB;
    case 32:
        return PIPE_FORMAT_R8G8_SNORM;
    case 33:
        return PIPE_FORMAT_R8G8_UINT;
    case 34:
        return PIPE_FORMAT_R8G8_SINT;

    case 40:
        return PIPE_FORMAT_B5G6R5_UNORM;
    case 41:
        return PIPE_FORMAT_A1B5G5R5_UNORM;
    case 42:
        return PIPE_FORMAT_A4B4G4R4_UNORM;
    case 43:
        return PIPE_FORMAT_B5G5R5A1_UNORM;

    case 53:
        return PIPE_FORMAT_R32_UINT;
    case 54:
        return PIPE_FORMAT_R32_SINT;
    case 55:
        return PIPE_FORMAT_R32_FLOAT;

    case 60:
        return PIPE_FORMAT_R16G16_UNORM;
    case 62:
        return PIPE_FORMAT_R16G16_SNORM;
    case 63:
        return PIPE_FORMAT_R16G16_UINT;
    case 64:
        return PIPE_FORMAT_R16G16_SINT;
    case 65:
        return PIPE_FORMAT_R16G16_FLOAT;

    case 70:
    case NVMTL_PIXEL_FORMAT_ARGB8_UNORM:
        return PIPE_FORMAT_R8G8B8A8_UNORM;
    case 71:
        return PIPE_FORMAT_R8G8B8A8_SRGB;
    case 72:
        return PIPE_FORMAT_R8G8B8A8_SNORM;
    case 73:
        return PIPE_FORMAT_R8G8B8A8_UINT;
    case 74:
        return PIPE_FORMAT_R8G8B8A8_SINT;

    case 80:
        return PIPE_FORMAT_B8G8R8A8_UNORM;
    case 81:
        return PIPE_FORMAT_B8G8R8A8_SRGB;

    case 90:
        return PIPE_FORMAT_R10G10B10A2_UNORM;
    case 91:
        return PIPE_FORMAT_R10G10B10A2_UINT;
    case 92:
        return PIPE_FORMAT_R11G11B10_FLOAT;
    case 93:
        return PIPE_FORMAT_R9G9B9E5_FLOAT;
    case 94:
        return PIPE_FORMAT_B10G10R10A2_UNORM;

    case 103:
        return PIPE_FORMAT_R32G32_UINT;
    case 104:
        return PIPE_FORMAT_R32G32_SINT;
    case 105:
        return PIPE_FORMAT_R32G32_FLOAT;

    case 110:
        return PIPE_FORMAT_R16G16B16A16_UNORM;
    case 112:
        return PIPE_FORMAT_R16G16B16A16_SNORM;
    case 113:
        return PIPE_FORMAT_R16G16B16A16_UINT;
    case 114:
        return PIPE_FORMAT_R16G16B16A16_SINT;
    case 115:
        return PIPE_FORMAT_R16G16B16A16_FLOAT;

    case 123:
        return PIPE_FORMAT_R32G32B32A32_UINT;
    case 124:
        return PIPE_FORMAT_R32G32B32A32_SINT;
    case 125:
        return PIPE_FORMAT_R32G32B32A32_FLOAT;

    case 130:
        return PIPE_FORMAT_DXT1_RGBA;
    case 131:
        return PIPE_FORMAT_DXT1_SRGBA;
    case 132:
        return PIPE_FORMAT_DXT3_RGBA;
    case 133:
        return PIPE_FORMAT_DXT3_SRGBA;
    case 134:
        return PIPE_FORMAT_DXT5_RGBA;
    case 135:
        return PIPE_FORMAT_DXT5_SRGBA;
    case 140:
        return PIPE_FORMAT_RGTC1_UNORM;
    case 141:
        return PIPE_FORMAT_RGTC1_SNORM;
    case 142:
        return PIPE_FORMAT_RGTC2_UNORM;
    case 143:
        return PIPE_FORMAT_RGTC2_SNORM;
    case 150:
        return PIPE_FORMAT_BPTC_RGB_FLOAT;
    case 151:
        return PIPE_FORMAT_BPTC_RGB_UFLOAT;
    case 152:
        return PIPE_FORMAT_BPTC_RGBA_UNORM;
    case 153:
        return PIPE_FORMAT_BPTC_SRGBA;

    case 240:
        return PIPE_FORMAT_G8B8_G8R8_422_UNORM;
    case 241:
        return PIPE_FORMAT_B8G8_R8G8_422_UNORM;

    case 250:
        return PIPE_FORMAT_Z16_UNORM;
    case 252:
        return PIPE_FORMAT_Z32_FLOAT;
    case 253:
        return PIPE_FORMAT_S8_UINT;
    case 255:
        return PIPE_FORMAT_Z24_UNORM_S8_UINT;
    case 260:
        return PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
    case 261:
        return PIPE_FORMAT_X32_S8X24_UINT;
    case 262:
        return PIPE_FORMAT_X24S8_UINT;

    case 552: // MTLPixelFormatBGRA10_XR (64-bit, 10-bit biased XR in upper bits [15:6])
    case 553: // MTLPixelFormatBGRA10_XR_sRGB
        return PIPE_FORMAT_R16G16B16A16_UNORM;
    case 554: // MTLPixelFormatBGR10_XR (32-bit 'w30r', 10-bit biased XR)
    case 555: // MTLPixelFormatBGR10_XR_sRGB
        return PIPE_FORMAT_B10G10R10A2_UNORM;

    default:
        return PIPE_FORMAT_NONE;
    }
}

bool nvmtl_format_lookup_for_device(const NVMTLDeviceInfo *dev, uint64_t mtl_pixel_format, NVMTLFormatInfo *out) {
    if (!out) {
        return false;
    }
    memset(out, 0, sizeof(*out));

    enum pipe_format pf = mtl_to_pipe_format(mtl_pixel_format);
    if (pf == PIPE_FORMAT_NONE) {
        return false;
    }

    const struct util_format_description *desc = util_format_description(pf);
    if (!desc) {
        return false;
    }

    out->mtl_format = mtl_pixel_format;
    out->pipe_format = (uint32_t)pf;
    out->block_bytes = util_format_get_blocksize(pf);
    out->block_width = (uint8_t)desc->block.width;
    out->block_height = (uint8_t)desc->block.height;
    out->is_depth = util_format_has_depth(desc);
    out->is_stencil = util_format_has_stencil(desc);
    out->is_srgb = util_format_is_srgb(pf) || (mtl_pixel_format == 31u) || (mtl_pixel_format == 553u) ||
                   (mtl_pixel_format == 555u);
    out->is_compressed = util_format_is_compressed(pf);
    out->is_integer = util_format_is_pure_integer(pf);

    struct nv_device_info fallback_dev;
    const struct nv_device_info *nvdev = NULL;
    if (dev && dev->sm >= 75u) {
        nvdev = (const struct nv_device_info *)(const void *)dev->nv_dev_raw;
    } else {
        memset(&fallback_dev, 0, sizeof(fallback_dev));
        fallback_dev.sm = 75u;
        fallback_dev.cls_eng3d = 0xc597u;
        nvdev = &fallback_dev;
    }

    if (out->is_depth || out->is_stencil) {
        if (nil_format_supports_depth_stencil(nvdev, pf)) {
            out->zs_format = nil_format_to_depth_stencil(pf);
        }
    } else if (!out->is_compressed && mtl_pixel_format != NVMTL_PIXEL_FORMAT_ARGB8_UNORM) {
        if (nil_format_supports_color_targets(nvdev, pf)) {
            out->rt_format = nil_format_to_color_target(pf);
        }
    }

    return true;
}

bool nvmtl_format_lookup(uint64_t mtl_pixel_format, NVMTLFormatInfo *out) {
    return nvmtl_format_lookup_for_device(NULL, mtl_pixel_format, out);
}
