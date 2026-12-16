//
// NVVideoH264Parser.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoH264.hpp"
#include "NVGeForce/NVRbspReader.hpp"

static int nvH264FindShort(const NVH264Picture &p, unsigned frame, int picNum) {
    for (unsigned i = 0; i < p.refCount; i++)
        if (nvH264RelativeFrame(p, i, frame) == picNum)
            return static_cast<int>(i);
    return -1;
}

static bool nvH264ParseList(NVRbspReader &b, const NVH264Picture &p, uint32_t frame, unsigned active) {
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

bool nvH264SliceHeader(const uint8_t *data, size_t size, const NVH264Picture &p, NVH264Slice &s) {
    if (!data || size < 2)
        return false;
    NVRbspReader b(data + 1, size - 1);
    return nvH264ParseHeader(b, data[0], p, s);
}

static bool nvH264ParseSlice(
    const uint8_t *data, size_t size, const NVH264Picture &p, NVH264Slice &s, unsigned recovery) {
    NVRbspReader b(data + 1, size - 1);
    if (!nvH264ParseHeader(b, data[0], p, s))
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

bool nvValidateH264Picture(const NVH264Picture &p) {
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

bool nvReadH264Slices(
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

bool nvValidateH264(const NVH264Picture &p, const uint8_t *stream, uint32_t bytes, unsigned recovery) {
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
