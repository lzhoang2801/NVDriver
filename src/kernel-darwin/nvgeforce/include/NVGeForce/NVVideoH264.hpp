//
// NVVideoH264.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideoh264_hpp
#define nvgeforce_nvvideoh264_hpp

#include "NVVideoABI.hpp"

struct NVH264Reference {
    int32_t top;
    int32_t bottom;
    uint16_t frameIdx; // FrameNum for short-term pictures, LongTermFrameIdx otherwise.
    uint8_t slot;
    uint8_t entry : 4, longTerm : 1, nonExisting : 1, reserved : 2;
};

// Input consists of this header followed by Annex B slices. The last offset is the unpadded length.
struct NVH264Picture {
    uint16_t widthMB, heightMB;
    uint16_t width, height;
    uint16_t frameNum;
    uint8_t maxRefs, refCount;
    uint8_t slot, reference, sliceCount;
    uint8_t logFrame, logPoc, pocType, direct8x8;
    uint8_t entropy, bottomPoc, defaultL0, defaultL1;
    uint8_t deblocking, transform8x8, weightedPred, weightedBipred;
    int8_t initQP, chromaQP, secondChromaQP;
    uint8_t constrained;
    int32_t top, bottom;
    NVH264Reference refs[16];
    uint32_t offsets[256];

    bool validBounds(uint32_t bytes) const {
        if (!maxRefs ||
            maxRefs > 16 ||
            slot > maxRefs ||
            refCount > maxRefs ||
            !nvVideoSliceBounds(offsets, sliceCount, bytes))
            return false;
        uint32_t slots = 1U << slot, entries = 0;
        for (unsigned i = 0; i < refCount; ++i) {
            const auto &r = refs[i];
            if (r.slot > maxRefs || (slots & (1U << r.slot)) || (entries & (1U << r.entry)))
                return false;
            slots |= 1U << r.slot;
            entries |= 1U << r.entry;
        }
        return true;
    }

    bool matchesSurface(size_t w, size_t h) const {
        return w >= width && w <= widthMB * 16U && h >= height && h <= heightMB * 16U;
    }
};
static_assert(sizeof(NVH264Picture) == 1256);

struct NVH264Layout {
    uint32_t pitch;
    uint32_t luma;
    uint32_t stride;
    uint32_t coloc;
    uint32_t mbhist;
    uint32_t history;
    uint32_t bytes;

    static constexpr uint32_t align(uint32_t n, uint32_t a) { return (n + a - 1U) & ~(a - 1U); }

    bool derive(const NVH264Picture &p) {
        if (p.widthMB < 3 ||
            p.widthMB > 256 ||
            !p.heightMB ||
            p.heightMB > 256 ||
            !p.maxRefs ||
            p.maxRefs > 16 ||
            !p.width ||
            !p.height ||
            ((p.width | p.height) & 1U) ||
            p.width > 16U * p.widthMB ||
            p.height > 16U * p.heightMB) {
            return false;
        }
        pitch = align(16U * p.widthMB, 64);
        luma = align(pitch * 16U * p.heightMB, 4096);
        stride = luma + align(pitch * align(8U * p.heightMB, 16), 4096);
        coloc = align(align(p.heightMB, 2) * p.widthMB * 64U - 63U, 256) * (p.maxRefs + 1U);
        mbhist = align(p.widthMB * 104U, 256);
        history = align(p.widthMB * 768U, 512);
        bytes = align(stride * (p.maxRefs + 1U) + coloc + mbhist + history, 65536);
        return true;
    }
};

#endif
