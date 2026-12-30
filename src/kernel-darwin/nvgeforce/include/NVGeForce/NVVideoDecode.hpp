//
// NVVideoDecode.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideodecode_hpp
#define nvgeforce_nvvideodecode_hpp

#include <stddef.h>
#include <string.h>
#include <nvidia/classes/clc5b0.h>
#include <nvidia/video/nvdec_drv.h>
#include "NVVideoH264.hpp"

static_assert(sizeof(nvdec_h264_pic_s) == 764 && offsetof(nvdec_h264_pic_s, dpb) == 192);
static_assert(sizeof(nvdec_status_s) == 56 && offsetof(nvdec_status_s, slice_header_error_code) == 52);

struct NVH264App8 {
    uint8_t reserved[64];
    nvdec_dpb_entry_s dpb[16];
    uint8_t pList[32], bList0[32], bList1[32], mvc[32];
    uint32_t timeout, streamBytes, planeKinds, surface, lumaStride, chromaStride, dimensions;
    uint16_t viewsMinusOne, parameters[4], coloc, frameNum;
    uint8_t flags, padding;
    int32_t top, bottom;
    uint32_t extension[2], scratchSplit;
    uint8_t scaling[6 * 16 + 2 * 64];
};
static_assert(offsetof(NVH264App8, pList) == 0x140 &&
              offsetof(NVH264App8, parameters) == 0x1de &&
              offsetof(NVH264App8, scaling) == 0x200 &&
              sizeof(NVH264App8) == 0x2e0);

struct NVVideoUpload {
    union alignas(256) {
        nvdec_h264_pic_s pic;
        NVH264App8 app8;
    };
    alignas(256) uint32_t slices[256];
    alignas(256) uint32_t commands[80];
    alignas(256) uint32_t completed;
    alignas(4096) nvdec_status_s status;

    void pack(const NVH264Picture &p, const NVH264Layout &layout, uint32_t cls);
    uint32_t encode(const NVH264Picture &p,
                    const NVH264Layout &layout,
                    uint64_t upload,
                    uint64_t dpb,
                    uint32_t frame,
                    uint32_t cls);
};
static_assert(offsetof(NVVideoUpload, slices) == 0x300 && sizeof(NVVideoUpload) == 8192);

#endif
