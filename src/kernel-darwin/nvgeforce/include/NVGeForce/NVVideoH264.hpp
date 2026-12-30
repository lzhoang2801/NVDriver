//
// NVVideoH264.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideoh264_hpp
#define nvgeforce_nvvideoh264_hpp

#include "NVVideoCapabilities.hpp"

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
    uint8_t constrained, intra;
    int32_t top, bottom;
    NVH264Reference refs[16];
    uint32_t offsets[256];

    bool validDimensions() const {
        return widthMB >= 3 &&
               widthMB <= 256 &&
               heightMB &&
               heightMB <= 256 &&
               maxRefs &&
               maxRefs <= 16 &&
               width &&
               height &&
               !((width | height) & 1U) &&
               width <= 16U * widthMB &&
               height <= 16U * heightMB;
    }

    bool validBounds(uint32_t bytes) const {
        if (!maxRefs ||
            maxRefs > 16 ||
            logFrame > 12 ||
            logPoc > 12 ||
            pocType > 2 ||
            defaultL0 > 31 ||
            defaultL1 > 31 ||
            weightedBipred > 2 ||
            (reference | intra) > 1 ||
            (direct8x8 | bottomPoc | deblocking | transform8x8 | constrained | entropy | weightedPred) > 1 ||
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
static_assert(sizeof(NVH264Picture) == 1256 &&
              offsetof(NVH264Picture, intra) == 31 &&
              offsetof(NVH264Picture, top) == 32);

struct NVH264Layout {
    uint32_t pitch;
    uint32_t luma;
    uint32_t stride;
    uint32_t coloc;
    uint32_t mbhist;
    uint32_t history;
    uint32_t intraOffset, scratchOffset;
    uint32_t bytes;

    static constexpr uint32_t align(uint32_t n, uint32_t a) { return (n + a - 1U) & ~(a - 1U); }

    bool derive(const NVH264Picture &p, uint32_t cls) {
        if (!p.validDimensions())
            return false;
        const uint32_t w = p.widthMB, h = align(p.heightMB, 2);
        pitch = align(16U * p.widthMB, 64);
        luma = align(pitch * 16U * p.heightMB, 4096);
        stride = luma + align(pitch * align(8U * p.heightMB, 16), 4096);
        mbhist = align(w * 104, 256);
        const bool modern = nvVideoUsesNewH264(cls);
        const uint32_t slotBytes = modern ? align(128 * w, 256) * h : align(64 * w * h, 256);
        history = modern ? w * 768 : align(w * 768, 512);
        uint32_t shared = mbhist + history;
        if (modern) {
            intraOffset = 256 * (w + 1);
            scratchOffset = intraOffset + align(64 * w, 256);
            uint32_t end = scratchOffset;
            if (nvVideoNeedsCfScratch(cls))
                end += align(32 * (pitch / 16 + 2), 256) + align(48 * (align(16 * w, 128) / 16 + 2), 256);
            if (shared < end)
                shared = end;
        }
        coloc = slotBytes * (p.maxRefs + 1U);
        bytes = align(stride * (p.maxRefs + 1U) + coloc + shared, 65536);
        return true;
    }
};

#endif
