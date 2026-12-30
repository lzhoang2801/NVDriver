//
// NVVideoHEVC.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideohevc_hpp
#define nvgeforce_nvvideohevc_hpp

#include <stddef.h>
#include <stdint.h>
#include "NVVideoABI.hpp"

static constexpr uint32_t kNVHEVCMaxSlices = 600;
static constexpr uint32_t kNVHEVCMaxSlots = 16;
static constexpr uint32_t kNVHEVCMaxDimension = 8192;
static constexpr uint32_t kNVHEVCScalingBytes = 1024;
static constexpr uint32_t kNVHEVCScalingUsed = 16 + 6 * 16 + 6 * 64 + 6 * 64 + 2 * 64;
static constexpr uint32_t kNVHEVCMaxCols = 20;
static constexpr uint32_t kNVHEVCMaxRows = 22;
static constexpr uint64_t kNVHEVCMaxSessionBytes = 6ULL << 30;

struct NVHEVCPicture {
    uint16_t width, height;
    uint8_t bitDepth, slotCount, slot, nalType;
    uint8_t log2MinCb, log2MaxCb, log2MinTb, log2MaxTb;
    uint8_t maxThInter, maxThIntra, scalingList, amp;
    uint8_t sao, pcm, pcmBitsLuma, pcmBitsChroma;
    uint8_t log2MinPcm, log2MaxPcm, pcmLoopFilterDisabled, temporalMvp;
    uint8_t strongIntra, longTermPresent, log2MaxPocLsb, numStRps;
    uint8_t numLtSps, numRefFrames, numDeltaPocsRps, outputFlagPresent;
    uint8_t dependentSlices, numExtraBits, signDataHiding, cabacInitPresent;
    uint8_t numRefIdxL0, numRefIdxL1, constrainedIntra, transformSkip;
    uint8_t cuQpDelta, diffCuQpDeltaDepth, tilesEnabled, entropySync;
    uint8_t numTileCols, numTileRows, loopFilterAcrossTiles, loopFilterAcrossSlices;
    uint8_t deblockingControl, deblockingOverride, deblockingDisabled, listsModification;
    uint8_t log2ParallelMerge, sliceHeaderExtension, weightedPred, weightedBipred;
    uint8_t transquantBypass, sliceChromaQpOffsets;
    int8_t initQpMinus26, cbQpOffset, crQpOffset, betaOffsetDiv2;
    int8_t tcOffsetDiv2;
    int32_t poc;
    uint16_t refMask, longTermMask;
    uint16_t swHdrSkip, stRpsBits;
    uint16_t sliceCount;
    uint16_t cropLeft, cropRight, cropTop, cropBottom;
    int32_t refPoc[16];
    uint8_t initL0[16], initL1[16];
    uint16_t colWidth[kNVHEVCMaxCols], rowHeight[kNVHEVCMaxRows];
    uint8_t scaling[kNVHEVCScalingBytes];
    uint32_t offsets[kNVHEVCMaxSlices + 1];

    bool validBounds(uint32_t bytes) const {
        if (slotCount < 2 ||
            slotCount > kNVHEVCMaxSlots ||
            slot >= slotCount ||
            (refMask >> slotCount) ||
            (refMask & (1U << slot)) ||
            (longTermMask & ~refMask) ||
            numRefFrames >= slotCount ||
            !nvVideoSliceBounds(offsets, sliceCount, bytes) ||
            swHdrSkip > offsets[sliceCount] * 8U ||
            stRpsBits > swHdrSkip ||
            ((cropLeft | cropRight | cropTop | cropBottom) & 1U) ||
            cropLeft + cropRight >= width ||
            cropTop + cropBottom >= height)
            return false;
        for (unsigned i = 0; i < kNVHEVCMaxSlots; ++i)
            if ((initL0[i] != 0xff && initL0[i] >= slotCount) || (initL1[i] != 0xff && initL1[i] >= slotCount))
                return false;
        if (log2MaxCb < 4 ||
            log2MaxCb > 6 ||
            !numTileCols ||
            numTileCols > kNVHEVCMaxCols ||
            !numTileRows ||
            numTileRows > kNVHEVCMaxRows)
            return false;
        uint32_t cols = 0, rows = 0;
        for (unsigned i = 0; i < numTileCols; ++i) {
            if (!colWidth[i])
                return false;
            cols += colWidth[i];
        }
        for (unsigned i = 0; i < numTileRows; ++i) {
            if (!rowHeight[i])
                return false;
            rows += rowHeight[i];
        }
        const uint32_t ctb = 1U << log2MaxCb;
        return cols == (width + ctb - 1) / ctb && rows == (height + ctb - 1) / ctb;
    }

    uint32_t visibleWidth() const { return uint32_t(width) - cropLeft - cropRight; }
    uint32_t visibleHeight() const { return uint32_t(height) - cropTop - cropBottom; }
    bool matchesSurface(size_t w, size_t h) const {
        return !((w | h) & 1U) && w >= visibleWidth() && w <= width && h >= visibleHeight() && h <= height;
    }
};
static_assert(sizeof(NVHEVCPicture) == 3696 && offsetof(NVHEVCPicture, offsets) == 1292);

static inline bool nvHEVCIdr(unsigned nalType) { return nalType == 19 || nalType == 20; }
static inline bool nvHEVCIrap(unsigned nalType) { return nalType >= 16 && nalType <= 21; }
static inline uint64_t nvHEVCAlign(uint64_t n, uint64_t a) { return (n + a - 1) & ~(a - 1); }

struct NVHEVCLayout {
    uint32_t alignedW, alignedH, bps, pitch;
    uint64_t lumaBytes, chromaBytes, stride, dpbBytes;
    uint64_t colocOffset, colocSlot, filterOffset, filterBytes;
    uint64_t fltSao, fltBsd, fltAbove, fltSaoAbove, fltEdge;
    uint64_t intraOffset, intraBytes, sliceInfoOffset, bytes;

    bool derive(const NVHEVCPicture &p, bool intraTop) {
        if (p.width < 48 ||
            p.width > kNVHEVCMaxDimension ||
            p.height < 16 ||
            p.height > kNVHEVCMaxDimension ||
            (p.bitDepth != 8 && p.bitDepth != 10) ||
            p.slotCount < 2 ||
            p.slotCount > kNVHEVCMaxSlots)
            return false;
        alignedW = static_cast<uint32_t>(nvHEVCAlign(p.width, 64));
        alignedH = static_cast<uint32_t>(nvHEVCAlign(p.height, 64));
        bps = p.bitDepth > 8 ? 2U : 1U;
        pitch = alignedW * bps;
        lumaBytes = nvHEVCAlign(static_cast<uint64_t>(pitch) * alignedH + 65536, 4096);
        chromaBytes = nvHEVCAlign(static_cast<uint64_t>(pitch) * (alignedH / 2) + 65536, 4096);
        stride = lumaBytes + chromaBytes;
        dpbBytes = stride * p.slotCount;
        colocSlot = nvHEVCAlign(static_cast<uint64_t>(alignedW / 16) * (alignedH / 16) * 128, 256);
        colocOffset = dpbBytes;
        const uint64_t colocBytes = nvHEVCAlign(colocSlot * p.slotCount, 4096);
        const uint64_t top = nvHEVCAlign((static_cast<uint64_t>(alignedW / 16) + 2) * 640, 256);
        const uint64_t left = nvHEVCAlign((static_cast<uint64_t>(alignedH / 16) + 2) * 512, 256);
        const uint64_t saoLeft = nvHEVCAlign((static_cast<uint64_t>(alignedH / 16) + 2) * 768, 256);
        fltSao = nvHEVCAlign(top + left, 256);
        fltBsd = fltSao + nvHEVCAlign(saoLeft * 8, 256);
        fltAbove = fltBsd + nvHEVCAlign(static_cast<uint64_t>(alignedH) * 4 * 24, 256);
        const uint64_t dim = alignedW > alignedH ? alignedW : alignedH;
        fltSaoAbove = fltAbove + nvHEVCAlign(dim * 16 * 24, 256);
        fltEdge = fltSaoAbove + nvHEVCAlign(dim * 16 * 24, 256);
        uint64_t flt = fltEdge + nvHEVCAlign(static_cast<uint64_t>(alignedW) * 64, 256);
        const uint64_t extra = static_cast<uint64_t>(alignedW) * alignedH * bps / 2;
        if (flt < fltAbove + extra)
            flt = fltAbove + nvHEVCAlign(extra, 256);
        filterOffset = colocOffset + colocBytes;
        filterBytes = nvHEVCAlign(flt, 4096);
        intraOffset = filterOffset + filterBytes;
        intraBytes = intraTop ? nvHEVCAlign(static_cast<uint64_t>(alignedW) * 8 * bps, 4096) : 0;
        sliceInfoOffset = intraOffset + intraBytes;
        bytes = nvHEVCAlign(sliceInfoOffset + 65536, 65536);
        return bytes <= kNVHEVCMaxSessionBytes;
    }
};

#endif
