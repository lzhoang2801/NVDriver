//
// NVVideoH264.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideoh264_hpp
#define nvgeforce_nvvideoh264_hpp

#include <stddef.h>
#include <stdint.h>

static constexpr uint16_t kNVVideoDecodeH264 = 0x8002U;
static constexpr uint16_t kNVVideoRetireH264 = 0x8003U;
static constexpr uint32_t kNVVideoDepth = 3;
static constexpr uint32_t kNVVideoOutputCount = 6;
static constexpr uint32_t kNVVideoMaxStream = 24U << 20;

struct NVVideoDecode {
    uint32_t inputResource;
    uint32_t inputOffset;
    uint32_t inputBytes;
    uint32_t lumaResource;
    uint32_t chromaResource;
    uint32_t fenceIndex;
    uint32_t codec;
    uint32_t reserved;
};

struct NVH264Reference {
    int32_t top;
    int32_t bottom;
    uint16_t frameNum;
    uint8_t slot;
    uint8_t entry;
};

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
static_assert(sizeof(NVVideoDecode) == 32 && sizeof(NVH264Picture) == 1256);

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

class NVH264Bits {
    const uint8_t *data;
    size_t size;
    unsigned zeros = 0;
    uint8_t current = 0;
    unsigned left = 0;
    bool valid = true;

public:
    NVH264Bits(const uint8_t *p, size_t n) : data(p), size(n) {}
    bool hasPayload() const { return (size || left) && !trailing(); }
    bool ok() const { return valid; }
    uint32_t read(unsigned n) {
        if (!valid || n > 32) {
            valid = false;
            return 0;
        }
        uint32_t v = 0;
        while (n--) {
            if (!left) {
                if (zeros == 2 && size && *data <= 3) {
                    if (*data != 3 || size < 2 || data[1] > 3) {
                        valid = false;
                        return 0;
                    }
                    ++data;
                    --size;
                    zeros = 0;
                }
                if (!size) {
                    valid = false;
                    return 0;
                }
                current = *data++;
                --size;
                zeros = current ? 0 : zeros + 1;
                left = 8;
            }
            v = (v << 1) | ((current >> --left) & 1U);
        }
        return v;
    }
    uint32_t ue(uint32_t limit) {
        unsigned n = 0;
        while (valid && !read(1)) {
            if (++n > 30) {
                valid = false;
                return 0;
            }
        }
        if (!valid)
            return 0;
        const uint32_t value = (1U << n) - 1 + read(n);
        if (!valid || value > limit) {
            valid = false;
            return 0;
        }
        return value;
    }
    int32_t se(int32_t low, int32_t high) {
        const int32_t v = static_cast<int32_t>(ue(0x3fffffff));
        const int32_t s = (v & 1) ? (v + 1) / 2 : -v / 2;
        if (s < low || s > high) {
            valid = false;
            return 0;
        }
        return s;
    }
    bool trailing() const {
        if (!left)
            return size == 1 && *data == 0x80;
        return !size && (current & ((1U << left) - 1U)) == (1U << (left - 1));
    }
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
    bool adaptive;
    bool idr;
    bool reference;
};

static inline int nvH264RelativeFrame(const NVH264Picture &p, unsigned slot, unsigned frame) {
    const int n = p.refs[slot].frameNum;
    return n > static_cast<int>(frame) ? n - (1 << (p.logFrame + 4)) : n;
}

static inline int nvH264FindShort(const NVH264Picture &p, unsigned frame, int picNum) {
    for (unsigned i = 0; i < p.refCount; i++)
        if (nvH264RelativeFrame(p, i, frame) == picNum)
            return static_cast<int>(i);
    return -1;
}

static inline bool nvH264ParseList(NVH264Bits &b, const NVH264Picture &p, uint32_t frame, unsigned active) {
    if (!b.read(1))
        return active <= p.refCount;
    const unsigned wrap = 1U << (p.logFrame + 4);
    unsigned pred = frame;
    for (unsigned i = 0; i <= active; i++) {
        const auto op = b.ue(3);
        if (op == 3)
            return b.ok() && (i == active || active <= p.refCount);
        if (op > 1 || i == active)
            return false;
        const unsigned step = b.ue(wrap - 1) + 1;
        pred = (pred + (op ? step : wrap - step)) % wrap;
        if (nvH264FindShort(p, frame, static_cast<int>(pred) - (pred > frame ? static_cast<int>(wrap) : 0)) < 0)
            return false;
    }
    return false;
}

static inline void nvH264ParseWeights(NVH264Bits &b, unsigned count) {
    for (unsigned i = 0; i < count; i++) {
        if (b.read(1)) {
            b.se(-128, 127);
            b.se(-128, 127);
        }
        if (b.read(1))
            for (unsigned j = 0; j < 4; j++)
                b.se(-128, 127);
    }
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

static inline bool nvH264SliceHeader(NVH264Bits &b, uint8_t nal, const NVH264Picture &p, NVH264Slice &s) {
    s.idr = (nal & 31U) == 5;
    s.reference = (nal & 0x60U) != 0;
    s.first = b.ue(p.widthMB * p.heightMB - 1);
    s.kind = b.ue(9) % 5;
    if (s.kind > 2 || (s.idr && (s.kind != 2 || !s.reference)))
        return false;
    s.pps = b.ue(255);
    s.frame = b.read(4 + p.logFrame);
    if (s.idr)
        s.id = b.ue(65535);
    if (!p.pocType) {
        s.poc = b.read(p.logPoc + 4);
        if (p.bottomPoc)
            s.delta = b.se(-65535, 65535);
    }
    return b.ok();
}

static inline bool nvH264ParseSlice(
    const uint8_t *data, size_t size, const NVH264Picture &p, NVH264Slice &s, unsigned recovery) {
    NVH264Bits b(data + 1, size - 1);
    if (!nvH264SliceHeader(b, data[0], p, s))
        return false;
    const bool isB = s.kind == 1;
    if (isB)
        b.read(1);
    if (s.kind != 2) {
        unsigned l0 = p.defaultL0 + 1, l1 = p.defaultL1 + 1;
        if (b.read(1)) {
            l0 = b.ue(15) + 1;
            if (isB)
                l1 = b.ue(15) + 1;
        }
        if (!nvH264ParseList(b, p, s.frame, l0) || (isB && !nvH264ParseList(b, p, s.frame, l1)))
            return false;
        if ((!isB && p.weightedPred) || (isB && p.weightedBipred == 1)) {
            b.ue(7);
            b.ue(7);
            nvH264ParseWeights(b, l0);
            if (isB)
                nvH264ParseWeights(b, l1);
        }
    }
    if (s.reference) {
        if (s.idr) {
            b.read(1);
            if (b.read(1))
                return false;
        } else if ((s.adaptive = b.read(1))) {
            const bool restart = s.kind == 2 && !p.refCount;
            for (unsigned i = 0; i <= p.maxRefs; i++) {
                const unsigned op = b.ue(6);
                if (!op)
                    break;
                if (op != 1 || i == p.maxRefs)
                    return false;
                const unsigned distance = 1 + b.ue((1U << (p.logFrame + 4)) - 1);
                const int target = static_cast<int>(s.frame) - static_cast<int>(distance);
                const int index = nvH264FindShort(p, s.frame, target);
                if (index < 0) {
                    if ((!restart && (!recovery || distance <= recovery)) ||
                        distance > p.maxRefs ||
                        (s.missing & (1U << distance)))
                        return false;
                    s.missing |= 1U << distance;
                    continue;
                }
                if (s.remove & (1U << index))
                    return false;
                s.remove |= 1U << index;
            }
        }
    }
    if (p.entropy && s.kind != 2)
        b.ue(2);
    b.se(-26 - p.initQP, 25 - p.initQP);
    if (p.deblocking && b.ue(2) != 1) {
        b.se(-6, 6);
        b.se(-6, 6);
    }
    return b.ok() && b.hasPayload();
}

static inline bool nvValidateH264Picture(const NVH264Picture &p) {
    NVH264Layout layout {};
    if (!layout.derive(p) ||
        p.refCount > p.maxRefs ||
        p.slot > p.maxRefs ||
        p.idr > 1 ||
        p.reference > 1 ||
        (p.idr && (p.refCount || p.frameNum || !p.reference)) ||
        p.logFrame > 12 ||
        p.maxRefs >= (1U << (4 + p.logFrame)) ||
        p.logPoc > 12 ||
        (p.pocType != 0 && p.pocType != 2) ||
        p.frameNum >= (1U << (4 + p.logFrame)) ||
        p.defaultL0 > 15 ||
        p.defaultL1 > 15 ||
        p.weightedBipred > 2 ||
        (p.direct8x8 | p.entropy | p.bottomPoc | p.deblocking | p.transform8x8 | p.weightedPred | p.constrained) > 1 ||
        p.initQP < -26 ||
        p.initQP > 25 ||
        p.chromaQP < -12 ||
        p.chromaQP > 12 ||
        p.secondChromaQP < -12 ||
        p.secondChromaQP > 12) {
        return false;
    }
    uint32_t slots = 1U << p.slot, entries = 0;
    for (unsigned i = 0; i < p.refCount; ++i) {
        const auto &r = p.refs[i];
        if (r.slot > p.maxRefs ||
            r.entry >= 16 ||
            (slots & (1U << r.slot)) ||
            (entries & (1U << r.entry)) ||
            (p.reference && r.frameNum == p.frameNum) ||
            r.frameNum >= (1U << (4 + p.logFrame)))
            return false;
        for (unsigned j = 0; j < i; ++j)
            if (p.refs[j].frameNum == r.frameNum)
                return false;
        slots |= 1U << r.slot;
        entries |= 1U << r.entry;
    }
    return true;
}

static inline bool nvReadH264Slices(
    const NVH264Picture &p, const uint8_t *stream, uint32_t bytes, NVH264Slice &first, unsigned recovery) {
    if (!stream || bytes > kNVVideoMaxStream || !p.sliceCount || p.offsets[0] || p.offsets[p.sliceCount] != bytes)
        return false;
    uint32_t lastMB = 0;
    for (unsigned i = 0; i < p.sliceCount; ++i) {
        const uint32_t a = p.offsets[i], b = p.offsets[i + 1];
        if (b > bytes || a >= b || b - a < 5 || stream[a] || stream[a + 1] || stream[a + 2] != 1)
            return false;
        const unsigned type = stream[a + 3] & 0x9fU;
        NVH264Slice s {};
        if ((type != 1 && type != 5) || !nvH264ParseSlice(stream + a + 3, b - a - 3, p, s, recovery))
            return false;
        if (!i) {
            if (s.first)
                return false;
            first = s;
        } else if (s.first <= lastMB ||
                   s.pps != first.pps ||
                   s.kind != first.kind ||
                   s.frame != first.frame ||
                   s.poc != first.poc ||
                   s.delta != first.delta ||
                   s.reference != first.reference ||
                   s.idr != first.idr ||
                   s.id != first.id ||
                   s.remove != first.remove ||
                   s.missing != first.missing ||
                   s.adaptive != first.adaptive)
            return false;
        lastMB = s.first;
    }
    return true;
}

static inline bool nvValidateH264(const NVH264Picture &p, const uint8_t *stream, uint32_t bytes, unsigned recovery) {
    NVH264Slice first {};
    if (!nvValidateH264Picture(p) || !nvReadH264Slices(p, stream, bytes, first, recovery))
        return false;
    const uint32_t pocMask = (1U << (p.logPoc + 4)) - 1;
    return (p.refCount || (first.kind == 2 && first.reference)) &&
           p.frameNum == first.frame &&
           p.idr == first.idr &&
           p.reference == first.reference &&
           (p.pocType == 2 || (static_cast<uint32_t>(p.top) & pocMask) == first.poc) &&
           static_cast<int64_t>(p.top) + first.delta == p.bottom;
}

#endif
