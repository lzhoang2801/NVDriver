//
// NVVideoVP9.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideovp9_hpp
#define nvgeforce_nvvideovp9_hpp

#include <stddef.h>
#include <stdint.h>
#include <nvidia/video/nvdec_drv.h>
#include "NVVideoABI.hpp"

static constexpr uint32_t kNVVP9MaxDimension = 8192;
static constexpr uint32_t kNVVP9Slots = 10;
static constexpr uint32_t kNVVP9MaxTileCols = 64;
static constexpr uint32_t kNVVP9MaxTileRows = 4;

static inline bool nvVP9ValidRefScale(uint32_t w, uint32_t h, uint32_t rw, uint32_t rh) {
    return 2 * w >= rw && 2 * h >= rh && w <= 16 * rw && h <= 16 * rh;
}

enum NVVP9FrameType : uint8_t { kNVVP9Key = 0, kNVVP9NonKey = 1 };
struct NVVP9FrameParams {
    uint32_t width, height;
    uint8_t frameType, errorResilient, intraOnly, signBias[4];
    uint8_t allowHp, interpFilter, lfLevel, lfSharpness, lossless;
    uint8_t segEnabled, segUpdateMap, segTemporal;
    uint8_t tileColsLog2, tileRowsLog2, txMode, refMode;
    uint8_t compFixedRef, compVarRef[2];
    int16_t baseQ, deltaQYDc, deltaQUvDc, deltaQUvAc;
};

struct NVVP9FilterState {
    uint8_t lfDeltaEnabled, segAbsDelta;
    int8_t lfRefDeltas[4], lfModeDeltas[2];
    uint8_t segFeatureEnabled[8][4];
    int16_t segFeatureData[8][4];
};

struct NVVP9Plan {
    uint8_t slot, segRead, segWrite, mvRead;
    uint8_t mvWrite, clearSeg, resolutionChange, prevShow;
    uint8_t prevKey, needsCounts, extend;
    uint8_t refSlot[3];
    uint16_t refWidth[3], refHeight[3];
};

// The tile data follows the packed probabilities. Retirement can reuse the input buffer for counts.
struct NVVP9Picture {
    uint16_t sessionWidth, sessionHeight;
    uint8_t bitDepth;
    NVVP9FrameParams frame;
    NVVP9FilterState filter;
    NVVP9Plan plan;
    alignas(4) nvdec_vp9EntropyProbs_t probs;

    bool matchesSurface(size_t w, size_t h) const {
        return w >= frame.width && w <= sessionWidth && h >= frame.height && h <= sessionHeight;
    }

    bool validBounds(uint32_t bytes, uint32_t minimum) const {
        if (!bytes ||
            bytes > kNVVideoMaxStream ||
            sessionWidth > kNVVP9MaxDimension ||
            sessionHeight > kNVVP9MaxDimension ||
            frame.width < minimum ||
            frame.height < minimum ||
            frame.width > sessionWidth ||
            frame.height > sessionHeight ||
            (bitDepth != 8 && bitDepth != 10) ||
            plan.slot >= kNVVP9Slots ||
            (frame.frameType |
             frame.intraOnly |
             plan.segRead |
             plan.segWrite |
             plan.mvRead |
             plan.mvWrite |
             plan.needsCounts |
             plan.extend |
             plan.clearSeg) > 1 ||
            frame.tileColsLog2 > 6 ||
            frame.tileRowsLog2 > 2 ||
            frame.interpFilter > 4 ||
            frame.txMode > 4 ||
            frame.refMode > 2)
            return false;
        const unsigned sbCols = (frame.width + 63U) / 64U;
        const unsigned cols = 1U << frame.tileColsLog2;
        if (sbCols > 64U * cols || (cols > 1U && 4U * cols > sbCols))
            return false;
        bool validScale = frame.frameType == kNVVP9Key || frame.intraOnly;
        for (unsigned i = 0; i < 3; ++i) {
            if (plan.refSlot[i] >= kNVVP9Slots ||
                plan.refWidth[i] < minimum ||
                plan.refHeight[i] < minimum ||
                plan.refWidth[i] > sessionWidth ||
                plan.refHeight[i] > sessionHeight)
                return false;
            validScale |= nvVP9ValidRefScale(frame.width, frame.height, plan.refWidth[i], plan.refHeight[i]);
        }
        return validScale;
    }
};
static_assert(offsetof(NVVP9Picture, probs) + sizeof(nvdec_vp9EntropyProbs_t) == sizeof(NVVP9Picture));

#endif
