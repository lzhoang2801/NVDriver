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

struct NVVideoUpload {
    alignas(256) nvdec_h264_pic_s pic;
    alignas(256) uint32_t slices[256];
    alignas(256) uint32_t commands[80];
    alignas(256) uint32_t completed;
    alignas(4096) nvdec_status_s status;

    void pack(const NVH264Picture &p, const NVH264Layout &layout);
    uint32_t encode(const NVH264Picture &p, const NVH264Layout &layout, uint64_t upload, uint64_t dpb, uint32_t frame);
};
static_assert(sizeof(NVVideoUpload) == 8192);

#endif
