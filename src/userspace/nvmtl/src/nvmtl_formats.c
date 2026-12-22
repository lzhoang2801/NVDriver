//
// nvmtl_formats.c
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvmtl/nvmtl_hw.h"

#include <string.h>

#include "clc597.h"
#include "nil.h"
#include "util/format/u_format.h"

// Metal headers require Objective-C. Keep these C values in sync with the SDK.
enum NVMTLPixelFormat {
    NVMTLPixelFormatA8Unorm = 1,
    NVMTLPixelFormatR8Unorm = 10,
    NVMTLPixelFormatR8Unorm_sRGB = 11,
    NVMTLPixelFormatR8Snorm = 12,
    NVMTLPixelFormatR8Uint = 13,
    NVMTLPixelFormatR8Sint = 14,
    NVMTLPixelFormatR16Unorm = 20,
    NVMTLPixelFormatR16Snorm = 22,
    NVMTLPixelFormatR16Uint = 23,
    NVMTLPixelFormatR16Sint = 24,
    NVMTLPixelFormatR16Float = 25,
    NVMTLPixelFormatRG8Unorm = 30,
    NVMTLPixelFormatRG8Unorm_sRGB = 31,
    NVMTLPixelFormatRG8Snorm = 32,
    NVMTLPixelFormatRG8Uint = 33,
    NVMTLPixelFormatRG8Sint = 34,
    NVMTLPixelFormatB5G6R5Unorm = 40,
    NVMTLPixelFormatA1BGR5Unorm = 41,
    NVMTLPixelFormatABGR4Unorm = 42,
    NVMTLPixelFormatBGR5A1Unorm = 43,
    NVMTLPixelFormatR32Uint = 53,
    NVMTLPixelFormatR32Sint = 54,
    NVMTLPixelFormatR32Float = 55,
    NVMTLPixelFormatRG16Unorm = 60,
    NVMTLPixelFormatRG16Snorm = 62,
    NVMTLPixelFormatRG16Uint = 63,
    NVMTLPixelFormatRG16Sint = 64,
    NVMTLPixelFormatRG16Float = 65,
    NVMTLPixelFormatRGBA8Unorm = 70,
    NVMTLPixelFormatRGBA8Unorm_sRGB = 71,
    NVMTLPixelFormatRGBA8Snorm = 72,
    NVMTLPixelFormatRGBA8Uint = 73,
    NVMTLPixelFormatRGBA8Sint = 74,
    NVMTLPixelFormatBGRA8Unorm = 80,
    NVMTLPixelFormatBGRA8Unorm_sRGB = 81,
    NVMTLPixelFormatRGB10A2Unorm = 90,
    NVMTLPixelFormatRGB10A2Uint = 91,
    NVMTLPixelFormatRG11B10Float = 92,
    NVMTLPixelFormatRGB9E5Float = 93,
    NVMTLPixelFormatBGR10A2Unorm = 94,
    NVMTLPixelFormatRG32Uint = 103,
    NVMTLPixelFormatRG32Sint = 104,
    NVMTLPixelFormatRG32Float = 105,
    NVMTLPixelFormatRGBA16Unorm = 110,
    NVMTLPixelFormatRGBA16Snorm = 112,
    NVMTLPixelFormatRGBA16Uint = 113,
    NVMTLPixelFormatRGBA16Sint = 114,
    NVMTLPixelFormatRGBA16Float = 115,
    NVMTLPixelFormatRGBA32Uint = 123,
    NVMTLPixelFormatRGBA32Sint = 124,
    NVMTLPixelFormatRGBA32Float = 125,
    NVMTLPixelFormatBC1_RGBA = 130,
    NVMTLPixelFormatBC1_RGBA_sRGB = 131,
    NVMTLPixelFormatBC2_RGBA = 132,
    NVMTLPixelFormatBC2_RGBA_sRGB = 133,
    NVMTLPixelFormatBC3_RGBA = 134,
    NVMTLPixelFormatBC3_RGBA_sRGB = 135,
    NVMTLPixelFormatBC4_RUnorm = 140,
    NVMTLPixelFormatBC4_RSnorm = 141,
    NVMTLPixelFormatBC5_RGUnorm = 142,
    NVMTLPixelFormatBC5_RGSnorm = 143,
    NVMTLPixelFormatBC6H_RGBFloat = 150,
    NVMTLPixelFormatBC6H_RGBUfloat = 151,
    NVMTLPixelFormatBC7_RGBAUnorm = 152,
    NVMTLPixelFormatBC7_RGBAUnorm_sRGB = 153,
    NVMTLPixelFormatDepth16Unorm = 250,
    NVMTLPixelFormatDepth32Float = 252,
    NVMTLPixelFormatStencil8 = 253,
    NVMTLPixelFormatDepth24Unorm_Stencil8 = 255,
    NVMTLPixelFormatDepth32Float_Stencil8 = 260,
    NVMTLPixelFormatX32_Stencil8 = 261,
    NVMTLPixelFormatX24_Stencil8 = 262,
};

static enum pipe_format mtl_to_pipe_format(uint64_t fmt) {
    switch (fmt) {
    case NVMTLPixelFormatA8Unorm:
        return PIPE_FORMAT_A8_UNORM;
    case NVMTLPixelFormatR8Unorm:
        return PIPE_FORMAT_R8_UNORM;
    case NVMTLPixelFormatR8Unorm_sRGB:
        return PIPE_FORMAT_R8_SRGB;
    case NVMTLPixelFormatR8Snorm:
        return PIPE_FORMAT_R8_SNORM;
    case NVMTLPixelFormatR8Uint:
        return PIPE_FORMAT_R8_UINT;
    case NVMTLPixelFormatR8Sint:
        return PIPE_FORMAT_R8_SINT;

    case NVMTLPixelFormatR16Unorm:
        return PIPE_FORMAT_R16_UNORM;
    case NVMTLPixelFormatR16Snorm:
        return PIPE_FORMAT_R16_SNORM;
    case NVMTLPixelFormatR16Uint:
        return PIPE_FORMAT_R16_UINT;
    case NVMTLPixelFormatR16Sint:
        return PIPE_FORMAT_R16_SINT;
    case NVMTLPixelFormatR16Float:
        return PIPE_FORMAT_R16_FLOAT;

    case NVMTLPixelFormatRG8Unorm:
        return PIPE_FORMAT_R8G8_UNORM;
    case NVMTLPixelFormatRG8Unorm_sRGB:
        return PIPE_FORMAT_R8G8_SRGB;
    case NVMTLPixelFormatRG8Snorm:
        return PIPE_FORMAT_R8G8_SNORM;
    case NVMTLPixelFormatRG8Uint:
        return PIPE_FORMAT_R8G8_UINT;
    case NVMTLPixelFormatRG8Sint:
        return PIPE_FORMAT_R8G8_SINT;

    case NVMTLPixelFormatB5G6R5Unorm:
        return PIPE_FORMAT_B5G6R5_UNORM;
    case NVMTLPixelFormatA1BGR5Unorm:
        return PIPE_FORMAT_A1B5G5R5_UNORM;
    case NVMTLPixelFormatABGR4Unorm:
        return PIPE_FORMAT_A4B4G4R4_UNORM;
    case NVMTLPixelFormatBGR5A1Unorm:
        return PIPE_FORMAT_B5G5R5A1_UNORM;

    case NVMTLPixelFormatR32Uint:
        return PIPE_FORMAT_R32_UINT;
    case NVMTLPixelFormatR32Sint:
        return PIPE_FORMAT_R32_SINT;
    case NVMTLPixelFormatR32Float:
        return PIPE_FORMAT_R32_FLOAT;

    case NVMTLPixelFormatRG16Unorm:
        return PIPE_FORMAT_R16G16_UNORM;
    case NVMTLPixelFormatRG16Snorm:
        return PIPE_FORMAT_R16G16_SNORM;
    case NVMTLPixelFormatRG16Uint:
        return PIPE_FORMAT_R16G16_UINT;
    case NVMTLPixelFormatRG16Sint:
        return PIPE_FORMAT_R16G16_SINT;
    case NVMTLPixelFormatRG16Float:
        return PIPE_FORMAT_R16G16_FLOAT;

    case NVMTLPixelFormatRGBA8Unorm:
    case NVMTL_PIXEL_FORMAT_ARGB8_UNORM:
        return PIPE_FORMAT_R8G8B8A8_UNORM;
    case NVMTLPixelFormatRGBA8Unorm_sRGB:
        return PIPE_FORMAT_R8G8B8A8_SRGB;
    case NVMTLPixelFormatRGBA8Snorm:
        return PIPE_FORMAT_R8G8B8A8_SNORM;
    case NVMTLPixelFormatRGBA8Uint:
        return PIPE_FORMAT_R8G8B8A8_UINT;
    case NVMTLPixelFormatRGBA8Sint:
        return PIPE_FORMAT_R8G8B8A8_SINT;

    case NVMTLPixelFormatBGRA8Unorm:
        return PIPE_FORMAT_B8G8R8A8_UNORM;
    case NVMTLPixelFormatBGRA8Unorm_sRGB:
        return PIPE_FORMAT_B8G8R8A8_SRGB;

    case NVMTLPixelFormatRGB10A2Unorm:
        return PIPE_FORMAT_R10G10B10A2_UNORM;
    case NVMTLPixelFormatRGB10A2Uint:
        return PIPE_FORMAT_R10G10B10A2_UINT;
    case NVMTLPixelFormatRG11B10Float:
        return PIPE_FORMAT_R11G11B10_FLOAT;
    case NVMTLPixelFormatRGB9E5Float:
        return PIPE_FORMAT_R9G9B9E5_FLOAT;
    case NVMTLPixelFormatBGR10A2Unorm:
        return PIPE_FORMAT_B10G10R10A2_UNORM;

    case NVMTLPixelFormatRG32Uint:
        return PIPE_FORMAT_R32G32_UINT;
    case NVMTLPixelFormatRG32Sint:
        return PIPE_FORMAT_R32G32_SINT;
    case NVMTLPixelFormatRG32Float:
        return PIPE_FORMAT_R32G32_FLOAT;

    case NVMTLPixelFormatRGBA16Unorm:
        return PIPE_FORMAT_R16G16B16A16_UNORM;
    case NVMTLPixelFormatRGBA16Snorm:
        return PIPE_FORMAT_R16G16B16A16_SNORM;
    case NVMTLPixelFormatRGBA16Uint:
        return PIPE_FORMAT_R16G16B16A16_UINT;
    case NVMTLPixelFormatRGBA16Sint:
        return PIPE_FORMAT_R16G16B16A16_SINT;
    case NVMTLPixelFormatRGBA16Float:
        return PIPE_FORMAT_R16G16B16A16_FLOAT;

    case NVMTLPixelFormatRGBA32Uint:
        return PIPE_FORMAT_R32G32B32A32_UINT;
    case NVMTLPixelFormatRGBA32Sint:
        return PIPE_FORMAT_R32G32B32A32_SINT;
    case NVMTLPixelFormatRGBA32Float:
        return PIPE_FORMAT_R32G32B32A32_FLOAT;

    case NVMTLPixelFormatBC1_RGBA:
        return PIPE_FORMAT_DXT1_RGBA;
    case NVMTLPixelFormatBC1_RGBA_sRGB:
        return PIPE_FORMAT_DXT1_SRGBA;
    case NVMTLPixelFormatBC2_RGBA:
        return PIPE_FORMAT_DXT3_RGBA;
    case NVMTLPixelFormatBC2_RGBA_sRGB:
        return PIPE_FORMAT_DXT3_SRGBA;
    case NVMTLPixelFormatBC3_RGBA:
        return PIPE_FORMAT_DXT5_RGBA;
    case NVMTLPixelFormatBC3_RGBA_sRGB:
        return PIPE_FORMAT_DXT5_SRGBA;
    case NVMTLPixelFormatBC4_RUnorm:
        return PIPE_FORMAT_RGTC1_UNORM;
    case NVMTLPixelFormatBC4_RSnorm:
        return PIPE_FORMAT_RGTC1_SNORM;
    case NVMTLPixelFormatBC5_RGUnorm:
        return PIPE_FORMAT_RGTC2_UNORM;
    case NVMTLPixelFormatBC5_RGSnorm:
        return PIPE_FORMAT_RGTC2_SNORM;
    case NVMTLPixelFormatBC6H_RGBFloat:
        return PIPE_FORMAT_BPTC_RGB_FLOAT;
    case NVMTLPixelFormatBC6H_RGBUfloat:
        return PIPE_FORMAT_BPTC_RGB_UFLOAT;
    case NVMTLPixelFormatBC7_RGBAUnorm:
        return PIPE_FORMAT_BPTC_RGBA_UNORM;
    case NVMTLPixelFormatBC7_RGBAUnorm_sRGB:
        return PIPE_FORMAT_BPTC_SRGBA;

    case NVMTLPixelFormatDepth16Unorm:
        return PIPE_FORMAT_Z16_UNORM;
    case NVMTLPixelFormatDepth32Float:
        return PIPE_FORMAT_Z32_FLOAT;
    case NVMTLPixelFormatStencil8:
        return PIPE_FORMAT_S8_UINT;
    case NVMTLPixelFormatDepth24Unorm_Stencil8:
        return PIPE_FORMAT_Z24_UNORM_S8_UINT;
    case NVMTLPixelFormatDepth32Float_Stencil8:
        return PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
    case NVMTLPixelFormatX32_Stencil8:
        return PIPE_FORMAT_X32_S8X24_UINT;
    case NVMTLPixelFormatX24_Stencil8:
        return PIPE_FORMAT_X24S8_UINT;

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

    struct nv_device_info fallback_dev;
    const struct nv_device_info *nvdev = NULL;
    if (dev && dev->sm >= 75u) {
        nvdev = (const struct nv_device_info *)(const void *)dev->nv_dev_raw;
    } else {
        memset(&fallback_dev, 0, sizeof(fallback_dev));
        fallback_dev.sm = 75u;
        fallback_dev.cls_eng3d = TURING_A;
        nvdev = &fallback_dev;
    }

    if (pf == PIPE_FORMAT_R8G8_SRGB && !nil_format_supports_texturing(nvdev, pf)) {
        return false;
    }

    out->mtl_format = mtl_pixel_format;
    out->pipe_format = (uint32_t)pf;
    out->block_bytes = util_format_get_blocksize(pf);
    out->block_width = (uint8_t)desc->block.width;
    out->block_height = (uint8_t)desc->block.height;
    out->is_depth = util_format_has_depth(desc);
    out->is_stencil = util_format_has_stencil(desc);
    out->is_srgb = util_format_is_srgb(pf);
    out->is_compressed = util_format_is_compressed(pf);
    out->is_integer = util_format_is_pure_integer(pf);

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
