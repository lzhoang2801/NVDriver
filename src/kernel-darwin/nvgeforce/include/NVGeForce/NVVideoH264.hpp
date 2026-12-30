//
// NVVideoH264.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideoh264_hpp
#define nvgeforce_nvvideoh264_hpp

#include "NVVideoABI.hpp"

static constexpr uint8_t kNVH264RefEntryMask = 0x0FU;
static constexpr uint8_t kNVH264RefLongTerm = 0x80U;
static constexpr uint8_t kNVH264MaxMmco = 32U;

struct NVH264Reference {
    int32_t top;
    int32_t bottom;
    uint16_t frameNum;
    uint8_t slot;
    uint8_t entry;
};

static inline bool nvH264IsLongTerm(const NVH264Reference &r) {
    return (r.entry & kNVH264RefLongTerm) != 0;
}

static inline uint8_t nvH264RefEntry(const NVH264Reference &r) {
    return r.entry & kNVH264RefEntryMask;
}

// Input consists of this header followed by Annex B slices. The last offset is the unpadded length.
struct NVH264Picture {
    uint16_t widthMB, heightMB;
    uint16_t width, height;
    uint16_t frameNum;
    uint8_t maxRefs, refCount;
    uint8_t slot, idr, reference, sliceCount;
    uint8_t logFrame, logPoc, pocType, direct8x8;
    uint8_t entropy, bottomPoc, defaultL0, defaultL1;
    uint8_t deblocking, transform8x8, weightedPred, weightedBipred;
    int8_t initQP, chromaQP, secondChromaQP;
    uint8_t constrained;
    int32_t top, bottom;
    NVH264Reference refs[16];
    uint32_t offsets[256];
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

struct NVH264Mmco {
    uint8_t op;
    uint8_t arg0;
    uint8_t arg1;
};

struct NVH264Slice {
    uint32_t first;
    uint32_t pps;
    uint32_t kind;
    uint32_t frame;
    uint32_t id;
    uint32_t poc;
    int32_t delta;
    uint32_t remove, missing;
    NVH264Mmco mmco[kNVH264MaxMmco];
    uint8_t mmcoCount;
    bool adaptive;
    bool idr;
    bool idrLongTerm;
    bool resetAllRefs;
    bool reference;
};

static inline int nvH264RelativeFrame(const NVH264Picture &p, unsigned slot, unsigned frame) {
    const int n = p.refs[slot].frameNum;
    return n > static_cast<int>(frame) ? n - (1 << (p.logFrame + 4)) : n;
}

static inline uint8_t nvH264NextRecovery(const NVH264Picture &p, uint8_t recovery) {
    if (p.idr || p.maxRefs == 1)
        return 0;
    if (!p.refCount && p.reference)
        return 1;
    if (!recovery || !p.reference)
        return recovery;
    return recovery + 1 < p.maxRefs ? recovery + 1 : 0;
}

bool nvH264SliceHeader(const uint8_t *data, size_t size, const NVH264Picture &p, NVH264Slice &s);

bool nvValidateH264Picture(const NVH264Picture &p);

bool nvReadH264Slices(
    const NVH264Picture &p, const uint8_t *stream, uint32_t bytes, NVH264Slice &first, unsigned recovery = 0);

bool nvH264ApplyDpbMarking(
    const NVH264Picture &p, const NVH264Slice &first, NVH264Reference outRefs[16], uint8_t &outCount);

bool nvValidateH264(
    const NVH264Picture &p,
    const uint8_t *stream,
    uint32_t bytes,
    unsigned recovery = 0,
    NVH264Slice *outFirst = nullptr);

#endif
