//
// NVVideoHEVCDecode.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideohevcdecode_hpp
#define nvgeforce_nvvideohevcdecode_hpp

#include <stddef.h>
#include <string.h>
#include <nvidia/classes/clc5b0.h>
#include <nvidia/classes/clc7b0.h>
#include <nvidia/video/nvdec_drv.h>
#include "NVVideoHEVC.hpp"

static_assert(GIP_ASIC_SCALING_LIST_SIZE == kNVHEVCScalingBytes);
static_assert(HEVC_DBLK_TOP_BUF_SIZE(1920) == NVDEC_ALIGN((1920 / 16 + 2) * 640));
static_assert(HEVC_DBLK_LEFT_BUF_SIZE(1088) == NVDEC_ALIGN((1088 / 16 + 2) * 512));
static_assert(HEVC_SAO_LEFT_BUF_SIZE(1088) == NVDEC_ALIGN((1088 / 16 + 2) * 768));
static_assert(GIP_ASIC_BSD_CTRL_RAM_SIZE == 4 &&
              GIP_ASIC_VERT_FILTER_RAM_SIZE == 16 &&
              GIP_ASIC_VERT_SAO_RAM_SIZE == 16);

struct NVVideoHevcUpload {
    alignas(256) nvdec_hevc_pic_s pic;
    uint32_t extension[2], scratchSplit;
    uint16_t reservedStride;
    alignas(256) uint8_t scaling[GIP_ASIC_SCALING_LIST_SIZE];
    alignas(256) uint8_t tiles[GIP_ASIC_TILE_SIZE];
    alignas(256) uint32_t commands[96];
    alignas(256) uint32_t completed;
    alignas(4096) nvdec_status_s status;

    void pack(const NVHEVCPicture &p, const NVHEVCLayout &l, uint32_t cls);
    uint32_t encode(const NVHEVCPicture &p, const NVHEVCLayout &l, uint64_t upload, uint64_t dpb, uint32_t cls);
};
static_assert(offsetof(NVVideoHevcUpload, extension) == 0x114 &&
              offsetof(NVVideoHevcUpload, scratchSplit) == 0x11c &&
              offsetof(NVVideoHevcUpload, reservedStride) == 0x120 &&
              offsetof(NVVideoHevcUpload, scaling) == 0x200);
static_assert(sizeof(NVVideoHevcUpload) == 8192);

#endif
