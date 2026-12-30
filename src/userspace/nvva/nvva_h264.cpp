//
// nvva_h264.cpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvva_h264.hpp"

#include "nvva_rbsp.hpp"
#include <limits.h>
#include <string.h>

struct NVH264Slice {
    uint32_t first;
    uint32_t pps;
    uint32_t kind;
    uint32_t frame;
    uint32_t id;
    uint32_t poc;
    int32_t delta;
    uint32_t remove;
    uint8_t longIndex[16]; // Index plus one. Zero denotes a short-term reference.
    uint8_t longLimit, currentLong;
    NVRbspReader marking {nullptr, 0};
    uint64_t markingBits;
    bool reset, adaptive;
    bool idr;
    bool reference;
};

static inline int nvH264RelativeFrame(const NVH264Picture &p, unsigned slot, unsigned frame) {
    const int n = p.refs[slot].frameIdx;
    return n > static_cast<int>(frame) ? n - (1 << (p.logFrame + 4)) : n;
}

static int nvH264FindShort(const NVH264Picture &p, unsigned frame, int picNum) {
    for (unsigned i = 0; i < p.refCount; i++)
        if (!p.refs[i].longTerm && nvH264RelativeFrame(p, i, frame) == picNum)
            return static_cast<int>(i);
    return -1;
}

static bool nvH264ParseList(
    NVRbspReader &b, const NVH264Picture &p, const NVH264Slice &s, unsigned active, bool list1) {
    const bool isB = s.kind == 1;
    unsigned available = p.refCount, gaps = 0, equal = p.refCount;
    // Short-term entries precede all long-term pictures. Bit zero tracks the first default entry.
    for (unsigned i = 0; i < p.refCount; ++i) {
        const auto &r = p.refs[i];
        if (r.longTerm)
            continue;
        if (isB && !p.pocType)
            available -= r.nonExisting;
        else if (!isB && r.frameIdx == s.frame)
            equal = i;
        else
            gaps = (gaps << 1) | r.nonExisting;
    }
    if (!b.read(1)) {
        if (active > available)
            return false;
        // A retained PicNum equal to the non-reference frame at wrap sorts first.
        if (equal < p.refCount)
            gaps = (gaps << 1) | p.refs[equal].nonExisting;
        // Type 2 B lists start identical, so list 1 swaps its first two entries before truncation.
        if (list1 && active == 1 && available > 1)
            return !(gaps & 2U);
        return (~gaps & ((1U << active) - 1)) != 0;
    }
    const unsigned frame = s.frame;
    const unsigned wrap = 1U << (p.logFrame + 4);
    unsigned pred = frame, selected = 0;
    for (unsigned i = 0; i <= active; i++) {
        const auto op = b.ue(3);
        if (op == 3)
            return b.ok() && i && active <= available;
        if (i == active || !b.ok())
            return false;
        int index = -1;
        if (op == 2) {
            const auto idx = b.ue(p.maxRefs - 1);
            for (unsigned j = 0; j < p.refCount; ++j)
                if (p.refs[j].longTerm && p.refs[j].frameIdx == idx)
                    index = static_cast<int>(j);
        } else {
            const unsigned step = b.ue(wrap - 1) + 1;
            pred = (pred + (op ? step : wrap - step)) % wrap;
            index = nvH264FindShort(p, frame, static_cast<int>(pred) - (pred > frame ? static_cast<int>(wrap) : 0));
        }
        if (index < 0 || p.refs[index].nonExisting)
            return false;
        // The first insertion removes its duplicate from the suffix. Repeats extend the list.
        if (selected & (1U << index))
            ++available;
        selected |= 1U << index;
    }
    return false;
}

static void nvH264ParseWeights(NVRbspReader &b, unsigned count) {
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

static bool nvH264ParseHeader(NVRbspReader &b, uint8_t nal, const NVH264Picture &p, NVH264Slice &s) {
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

static bool nvH264Mark(NVRbspReader &b, const NVH264Picture &p, NVH264Slice &s, const NVH264Dpb &dpb) {
    if (s.idr) {
        b.read(1);
        s.longLimit = s.currentLong = static_cast<uint8_t>(b.read(1));
        return b.ok();
    }
    s.longLimit = dpb.longLimit;
    for (unsigned j = 0; j < p.refCount; ++j)
        if (p.refs[j].longTerm)
            s.longIndex[j] = static_cast<uint8_t>(p.refs[j].frameIdx + 1);
    if (!(s.adaptive = b.read(1)))
        return b.ok();
    const bool restart = s.kind == 2 && !p.refCount;
    bool setLimit = false, marked = false;
    // Each old reference can be promoted and removed, plus one limit and one current assignment.
    for (unsigned i = 0; i <= 2U * p.maxRefs + 2; ++i) {
        const unsigned op = b.ue(6);
        if (!op)
            return b.ok();
        if (op == 4) {
            if (setLimit)
                return false;
            setLimit = true;
            s.longLimit = static_cast<uint8_t>(b.ue(p.maxRefs));
            for (unsigned j = 0; j < p.refCount; ++j)
                if (s.longIndex[j] > s.longLimit)
                    s.remove |= 1U << j;
            continue;
        }
        if (op == 5) {
            if (marked || s.currentLong || s.reset || s.delta <= -(1 << (p.logPoc + 4)))
                return false;
            s.reset = true;
            s.longLimit = 0;
            s.remove = (1U << p.refCount) - 1;
            continue;
        }
        if (op <= 3) {
            if (s.reset)
                return false;
            marked = true;
        }
        int index = -1;
        if (op == 1 || op == 3) {
            const unsigned wrap = 1U << (p.logFrame + 4);
            const unsigned distance = 1 + b.ue(wrap - 1);
            const int target = static_cast<int>(s.frame) - static_cast<int>(distance);
            index = nvH264FindShort(p, s.frame, target);
            if (index < 0) {
                // A seek can discard pictures still named by removal commands.
                if (op != 1 || (!restart && !dpb.recovery) || distance >= wrap)
                    return false;
                continue;
            }
            if ((s.remove & (1U << index)) || s.longIndex[index])
                return false;
            if (op == 1) {
                s.remove |= 1U << index;
                continue;
            }
            if (p.refs[index].nonExisting)
                return false;
        }
        // At a seek I-picture the previous long-term limit is unknown until MMCO 4.
        const unsigned limit = restart && op == 2 && !setLimit ? p.maxRefs : s.longLimit;
        if (!limit)
            return false;
        const auto number = static_cast<uint8_t>(b.ue(limit - 1) + 1);
        if (number == s.currentLong)
            return false;
        unsigned j = 0;
        while (j < p.refCount && ((s.remove & (1U << j)) || s.longIndex[j] != number))
            ++j;
        if (j < p.refCount)
            s.remove |= 1U << j;
        else if (op == 2) {
            if (!restart)
                return false;
            if (!setLimit && s.longLimit < number)
                s.longLimit = number;
        }
        if (op == 3)
            s.longIndex[index] = number;
        if (op == 6) {
            if (s.currentLong)
                return false;
            s.currentLong = number;
        }
    }
    return false;
}

static bool nvH264ParseBody(NVRbspReader &b, const NVH264Picture &p, NVH264Slice &s, const NVH264Dpb &dpb) {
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
        if (!nvH264ParseList(b, p, s, l0, false) || (isB && !nvH264ParseList(b, p, s, l1, true)))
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
        s.marking = b;
        if (!nvH264Mark(b, p, s, dpb))
            return false;
        s.markingBits = b.position() - s.marking.position();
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

static bool slide(NVH264Dpb &dpb, unsigned maxRefs) {
    if (dpb.count < maxRefs)
        return true;
    // Entries stay in decode order, including across FrameNum wrap.
    unsigned i = 0;
    while (i < dpb.count && dpb.refs[i].longTerm)
        ++i;
    if (i == dpb.count)
        return false;
    --dpb.count;
    for (; i < dpb.count; ++i)
        dpb.refs[i] = dpb.refs[i + 1];
    return true;
}

static uint8_t freeIndex(const NVH264Dpb &dpb, bool slot) {
    uint32_t used = 0;
    for (unsigned i = 0; i < dpb.count; ++i)
        used |= 1U << (slot ? dpb.refs[i].slot : dpb.refs[i].entry);
    return static_cast<uint8_t>(__builtin_ctz(~used));
}

void NVH264Dpb::writeReferences(NVH264Picture &p) const {
    p.refCount = count;
    memcpy(p.refs, refs, count * sizeof(*refs));
    p.slot = freeIndex(*this, true);
}

int64_t NVH264Dpb::nextPoc2(const NVH264Picture &p) const {
    // Type 2 follows decode order. Round a non-reference POC up to recover its absolute frame number.
    const uint32_t previous = (static_cast<uint32_t>(prevPoc2) + 1U) / 2;
    const unsigned mask = (1U << (p.logFrame + 4)) - 1;
    return 2LL * (previous + ((p.frameNum - previous) & mask)) - !p.reference;
}

bool NVH264Dpb::fillGaps(const NVH264Picture &p) {
    if (!count)
        return true;
    if (frame == p.frameNum)
        return false;
    const unsigned mask = (1U << (p.logFrame + 4)) - 1;
    unsigned missing = (p.frameNum - frame - 1U) & mask;
    for (unsigned i = 0; i < count; ++i)
        if (!refs[i].longTerm && ((refs[i].frameIdx - frame - 1U) & mask) < missing + p.reference)
            return false;
    if (recovery) {
        const unsigned elapsed = recovery + missing;
        recovery = elapsed < p.maxRefs ? static_cast<uint8_t>(elapsed) : 0;
    }
    // Earlier inferred pictures have already left the sliding window.
    if (missing > p.maxRefs)
        missing = p.maxRefs;
    for (; missing; --missing) {
        if (!slide(*this, p.maxRefs))
            return false;
        const auto num = static_cast<uint16_t>((p.frameNum - missing) & mask);
        NVH264Reference gap {};
        if (p.pocType == 2) {
            const int64_t poc = static_cast<int64_t>(p.top) + !p.reference - 2LL * missing;
            if (poc < 0)
                return false;
            gap.top = gap.bottom = static_cast<int32_t>(poc);
        }
        gap.frameIdx = num;
        gap.slot = freeIndex(*this, true);
        gap.entry = freeIndex(*this, false);
        gap.nonExisting = 1;
        refs[count++] = gap;
        frame = num;
    }
    return true;
}

bool NVH264Dpb::commit(const NVH264Picture &p, const NVH264Slice &first) {
    const int32_t poc = p.top < p.bottom ? p.top : p.bottom;
    if (first.idr && (p.frameNum || poc))
        return false;
    if (p.pocType == 2) {
        if (p.top < 0 || (count && p.top <= prevPoc2))
            return false;
        prevPoc2 = first.reset ? 0 : p.top;
    }
    if (!p.reference)
        return true;
    if (!first.adaptive && !slide(*this, p.maxRefs))
        return false;
    if (first.adaptive) {
        count = 0;
        for (unsigned i = 0; i < p.refCount; ++i) {
            if (first.remove & (1U << i))
                continue;
            auto r = p.refs[i];
            if (first.longIndex[i]) {
                r.longTerm = 1;
                r.frameIdx = first.longIndex[i] - 1;
            }
            refs[count++] = r;
        }
    }
    if (count >= p.maxRefs || first.currentLong > first.longLimit)
        return false;
    NVH264Reference current {};
    const int32_t origin = first.reset ? poc : 0;
    current.top = p.top - origin;
    current.bottom = p.bottom - origin;
    frame = first.reset ? 0 : p.frameNum;
    current.frameIdx = first.currentLong ? first.currentLong - 1 : frame;
    current.longTerm = first.currentLong != 0;
    current.slot = p.slot;
    current.entry = freeIndex(*this, false);
    refs[count++] = current;
    longLimit = first.longLimit;
    if (first.idr || first.reset || p.maxRefs == 1)
        recovery = 0;
    else if (!p.refCount)
        recovery = 1;
    else if (recovery && ++recovery >= p.maxRefs)
        recovery = 0;
    return true;
}

static size_t prefix(const uint8_t *p, size_t n) {
    size_t i = 0;
    while (i < n && !p[i])
        ++i;
    return i >= 2 && i < n && p[i] == 1 ? i + 1 : 0;
}

bool NVVAH264::parse(
    const uint8_t *input, size_t length, NVH264Picture &p, uint8_t *stream, size_t capacity, int32_t expectedTop) {
    if (!configured || !input || !stream || !length || length > kNVVideoMaxStream)
        return false;
    p = defaults;
    NVH264Slice first {};
    uint32_t used = 0;
    while (length) {
        const size_t pre = prefix(input, length);
        if (!pre || pre == length)
            return false;
        input += pre;
        length -= pre;
        const auto *data = input;
        size_t size = 0;
        while (size < length && !(size + 2 < length && !data[size] && !data[size + 1] && data[size + 2] == 1))
            ++size;
        input += size;
        length -= size;
        while (size && !data[size - 1])
            --size;
        const unsigned type = data[0] & 0x9fU;
        if ((type != 1 && type != 5) ||
            size < 2 ||
            p.sliceCount == 255 ||
            used + size + 3 > capacity ||
            used + size + 3 > kNVVideoMaxStream)
            return false;
        p.offsets[p.sliceCount++] = used;
        stream[used++] = 0;
        stream[used++] = 0;
        stream[used++] = 1;
        memcpy(stream + used, data, size);
        used += static_cast<uint32_t>(size);
    }
    p.offsets[p.sliceCount] = used;
    NVRbspReader header(stream + 4, p.offsets[1] - 4);
    if (!nvH264ParseHeader(header, stream[3], p, first) ||
        first.first ||
        first.pps != ppsID ||
        (profile == 66 && first.kind == 1))
        return false;
    p.reference = first.reference;
    p.intra = first.kind == 2;
    p.frameNum = first.frame;
    const unsigned frameWrap = 1U << (p.logFrame + 4);
    int64_t top = 0;
    const bool gap = p.frameNum != (dpb.frame + 1U) % frameWrap;
    if (!p.pocType) {
        const int32_t wrap = 1 << (4 + p.logPoc);
        const int32_t low = first.idr ? 0 : prevPoc & (wrap - 1);
        top = (first.idr ? 0 : static_cast<int64_t>(prevPoc) - low) + first.poc;
        const int32_t diff = static_cast<int32_t>(first.poc) - low;
        if (diff <= -wrap / 2)
            top += wrap;
        else if (diff > wrap / 2)
            top -= wrap;
    } else if (!first.idr)
        top = dpb.nextPoc2(p);
    const bool discontinuity = !dpb.count || (gap && !gapsAllowed) || top != expectedTop;
    auto next = dpb;
    if (first.idr || discontinuity) {
        if (!first.idr) {
            if (first.kind != 2 || !p.reference)
                return false;
            if (p.pocType) {
                if (expectedTop < 0 || (expectedTop & 1) || (expectedTop / 2) % frameWrap != p.frameNum)
                    return false;
            } else if ((static_cast<uint32_t>(expectedTop) & ((1U << (4 + p.logPoc)) - 1)) != first.poc)
                return false;
            top = expectedTop;
        }
        next = NVH264Dpb {};
    }
    const int64_t bottom = top + first.delta;
    if (top < INT32_MIN || top > INT32_MAX || bottom < INT32_MIN || bottom > INT32_MAX)
        return false;
    p.top = static_cast<int32_t>(top);
    p.bottom = static_cast<int32_t>(bottom);
    if (!next.fillGaps(p))
        return false;
    next.writeReferences(p);
    if (!nvH264ParseBody(header, p, first, next))
        return false;
    uint32_t lastMB = 0;
    for (unsigned i = 1; i < p.sliceCount; ++i) {
        const auto start = p.offsets[i] + 3;
        NVRbspReader bits(stream + start + 1, p.offsets[i + 1] - start - 1);
        NVH264Slice s {};
        if (!nvH264ParseHeader(bits, stream[start], p, s) ||
            s.first <= lastMB ||
            s.pps != first.pps ||
            s.kind != first.kind ||
            s.frame != first.frame ||
            s.poc != first.poc ||
            s.delta != first.delta ||
            s.reference != first.reference ||
            s.idr != first.idr ||
            s.id != first.id ||
            !nvH264ParseBody(bits, p, s, next) ||
            s.markingBits != first.markingBits)
            return false;
        // Different MMCO sequences can produce the same DPB, so compare the exact RBSP syntax.
        auto marking = first.marking;
        for (uint64_t bit = 0; bit < s.markingBits; ++bit)
            if (s.marking.read(1) != marking.read(1))
                return false;
        lastMB = s.first;
    }
    if (!next.commit(p, first))
        return false;
    if (p.reference)
        prevPoc = next.refs[next.count - 1].top;
    dpb = next;
    return true;
}

// QT0 supplies expanded syntax words. Only the original slice bytes determine the active DPB.
bool NVVAH264::configureAVD(const uint32_t *sps, const uint32_t *pps) {
    if (!sps || !pps)
        return false;
    const auto *s = sps + 1;
    const auto *order = sps + 0x400 / 4;
    const auto *g = sps + 0x820 / 4;
    const auto *ids = pps + 1;
    const auto *p = pps + 0x90 / 4;
    const auto second = pps[0x480 / 4];
    if ((s[0] != 66 && s[0] != 77 && s[0] != 100) ||
        s[8] > 62 ||
        s[9] > 31 ||
        s[10] != 1 ||
        s[11] ||
        s[12] ||
        s[13] ||
        s[14] ||
        s[15] ||
        order[1] > 12 ||
        (order[2] != 0 && order[2] != 2) ||
        (!order[2] && order[3] > 12) ||
        g[0] > 16 ||
        !g[0] ||
        g[0] >= (1U << (4 + order[1])) ||
        g[1] > 1 ||
        g[2] > 255 ||
        g[3] > 255 ||
        g[4] != 1 ||
        g[6] > 1 ||
        g[7] > 1 ||
        (g[7] && (g[8] || g[10] || g[9] >= 8 * (g[2] + 1) || g[11] >= 8 * (g[3] + 1))) ||
        ids[0] > 255 ||
        ids[1] != s[9] ||
        ids[2] > 1 ||
        ids[3] > 1 ||
        ids[4] ||
        p[0] > 15 ||
        p[1] > 15 ||
        p[2] > 1 ||
        p[3] > 2 ||
        p[4] + 26U > 51 ||
        p[5] + 26U > 51 ||
        p[6] + 12U > 24 ||
        p[7] > 1 ||
        p[8] > 1 ||
        p[9] ||
        p[10] > 1 ||
        p[11] ||
        second + 12U > 24 ||
        (s[0] == 66 && (ids[2] || p[2] || p[3])) ||
        (s[0] != 100 && p[10]))
        return false;

    NVH264Picture a {};
    a.logFrame = order[1];
    a.pocType = order[2];
    a.logPoc = a.pocType ? 0 : order[3];
    a.maxRefs = g[0];
    a.widthMB = g[2] + 1;
    a.heightMB = g[3] + 1;
    a.width = a.widthMB * 16 - (g[7] ? 2 * g[9] : 0);
    a.height = a.heightMB * 16 - (g[7] ? 2 * g[11] : 0);
    a.direct8x8 = g[6];
    if (!a.validDimensions())
        return false;

    if (configured && (sequenceID != s[9] ||
                       profile != s[0] ||
                       gapsAllowed != bool(g[1]) ||
                       memcmp(&a, &defaults, offsetof(NVH264Picture, entropy))))
        return false;
    gapsAllowed = g[1];
    a.entropy = ids[2];
    a.bottomPoc = ids[3];
    a.defaultL0 = p[0];
    a.defaultL1 = p[1];
    a.weightedPred = p[2];
    a.weightedBipred = p[3];
    a.initQP = p[4];
    a.chromaQP = p[6];
    a.deblocking = p[7];
    a.constrained = p[8];
    a.transform8x8 = p[10];
    a.secondChromaQP = second;
    sequenceID = s[9];
    profile = s[0];
    ppsID = ids[0];
    defaults = a;
    configured = true;
    return true;
}
