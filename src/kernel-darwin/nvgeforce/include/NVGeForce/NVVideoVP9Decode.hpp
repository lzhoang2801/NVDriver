//
// NVVideoVP9Decode.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideovp9decode_hpp
#define nvgeforce_nvvideovp9decode_hpp

#include <stddef.h>
#include <string.h>
#include <nvidia/classes/clc5b0.h>
#include <nvidia/classes/clc7b0.h>
#include <nvidia/video/nvdec_drv.h>
#include "NVVideoVP9.hpp"
#include "NVVideoCapabilities.hpp"

static_assert(GIP_ASIC_VP9_CTB_SEG_SIZE == 32 &&
              GIP_ASIC_VERT_FILTER_RAM_SIZE == 16 &&
              GIP_ASIC_BSD_CTRL_RAM_SIZE == 4);
static_assert(VP9_DBLK_TOP_BUF_SIZE(4096) == NVDEC_ALIGN((4096 / 64 + 2) * 2048));
static_assert(kNVVP9MaxTileCols * kNVVP9MaxTileRows * 4 <= 0x1000);

static inline uint64_t nvVP9Align(uint64_t n, uint64_t a) { return (n + a - 1) & ~(a - 1); }

struct NVVP9Layout {
    uint32_t alignedW, alignedH, bps, pitch;
    uint64_t lumaBytes, chromaBytes, stride, dpbBytes;
    uint64_t probsOffset, countsOffset, segOffset[2], tilesOffset, mvOffset[2];
    uint64_t filterOffset, fltAbove, fltBsd, filterBytes, intraOffset, intraBytes, segBytes, mvBytes, bytes;

    bool derive(uint32_t w, uint32_t h, uint32_t depth, uint32_t cls) {
        if (!w || !h || w > kNVVP9MaxDimension || h > kNVVP9MaxDimension || (depth != 8 && depth != 10))
            return false;
        alignedW = static_cast<uint32_t>(nvVP9Align(w, 64));
        alignedH = static_cast<uint32_t>(nvVP9Align(h, 64));
        bps = depth > 8 ? 2U : 1U;
        pitch = alignedW * bps;
        lumaBytes = nvVP9Align(static_cast<uint64_t>(pitch) * alignedH + 65536, 4096);
        chromaBytes = nvVP9Align(static_cast<uint64_t>(pitch) * (alignedH / 2) + 65536, 4096);
        stride = lumaBytes + chromaBytes;
        dpbBytes = stride * kNVVP9Slots;
        const uint64_t sbs = static_cast<uint64_t>(alignedW / 64) * (alignedH / 64);
        segBytes = nvVP9Align(sbs * GIP_ASIC_VP9_CTB_SEG_SIZE, 4096);
        mvBytes = nvVP9Align(sbs * 1024, 4096);
        probsOffset = dpbBytes;
        countsOffset = probsOffset + nvVP9Align(sizeof(nvdec_vp9EntropyProbs_t), 4096);
        segOffset[0] = countsOffset + nvVP9Align(sizeof(nvdec_vp9EntropyCounts_t), 4096);
        segOffset[1] = segOffset[0] + segBytes;
        tilesOffset = segOffset[1] + segBytes;
        mvOffset[0] = tilesOffset + 4096;
        mvOffset[1] = mvOffset[0] + mvBytes;
        if (nvVideoNeedsCfScratch(cls)) {
            // Reserve for the decoder limits. Each picture selects its active tile boundaries.
            constexpr uint32_t max = kNVVP9MaxDimension;
            constexpr uint32_t edges = max / 256 - 1;
            intraOffset = mvOffset[1] + mvBytes;
            intraBytes = 65536;
            filterOffset = intraOffset + intraBytes;
            filterBytes =
                nvVP9Align(48 * edges * max + 16 * edges * (max / 4), 256) + nvVP9Align(5776 * (max / 64), 256);
            const uint32_t units = alignedW / 64 + 2;
            bytes = nvVP9Align(filterOffset + filterBytes + nvVP9Align(128 * units, 256) + 512 * units, 65536);
            return bytes <= kNVVP9MaxSessionBytes;
        }
        filterOffset = mvOffset[1] + mvBytes;
        const uint64_t top = static_cast<uint64_t>(VP9_DBLK_TOP_BUF_SIZE(static_cast<int>(alignedW)));
        const uint64_t left = static_cast<uint64_t>(VP9_DBLK_LEFT_BUF_SIZE(static_cast<int>(alignedH)));
        fltAbove = nvVP9Align(top + left, 256);
        fltBsd = fltAbove + nvVP9Align(static_cast<uint64_t>(alignedH) * GIP_ASIC_VERT_FILTER_RAM_SIZE * 64, 256);
        filterBytes = nvVP9Align(
            fltBsd + nvVP9Align(static_cast<uint64_t>(alignedH) * GIP_ASIC_BSD_CTRL_RAM_SIZE * 64, 256), 4096);
        intraOffset = filterOffset + filterBytes;
        intraBytes = nvVideoNeedsIntraTop(cls) ? nvVP9Align(static_cast<uint64_t>(alignedW) * 8 * bps, 4096) : 0;
        bytes = nvVP9Align(intraOffset + intraBytes, 65536);
        return bytes <= kNVVP9MaxSessionBytes;
    }
};

void nvVP9TileSizes(const NVVP9FrameParams &f, uint16_t *out);
void nvVP9ExtendPlane(
    uint8_t *p, unsigned kind, size_t pitch, unsigned w, unsigned h, unsigned aw, unsigned ah, unsigned g);
struct NVVideoVp9Upload {
    alignas(256) nvdec_vp9_pic_s pic;
    uint64_t extension;
    uint32_t scratchSplit;
    alignas(256) uint32_t commands[96];
    alignas(256) uint32_t completed;
    alignas(4096) nvdec_status_s status;

    void pack(const NVVP9Picture &picture, const NVVP9Layout &l, uint32_t streamLen, uint32_t cls);
    uint32_t encode(
        const NVVP9Plan &plan, const NVVP9Layout &l, uint64_t upload, uint64_t stream, uint64_t area, uint32_t cls);
};
static_assert(offsetof(NVVideoVp9Upload, extension) == 0x100 && offsetof(NVVideoVp9Upload, scratchSplit) == 0x108);
static_assert(offsetof(NVVideoVp9Upload, commands) >= 0x200);
static_assert(sizeof(NVVideoVp9Upload) % 4096 == 0 && sizeof(NVVideoVp9Upload) <= 16384);

#endif
