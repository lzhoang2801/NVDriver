//
// NVVideoH264Parser.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoH264.hpp"
#include "NVGeForce/NVRbspReader.hpp"
#include <string.h>

static int nvH264FindShort(const NVH264Picture &p, unsigned frame, int picNum) {
    for (unsigned i = 0; i < p.refCount; i++)
        if (!nvH264IsLongTerm(p.refs[i]) && nvH264RelativeFrame(p, i, frame) == picNum)
            return static_cast<int>(i);
    return -1;
}

static int nvH264FindLong(const NVH264Picture &p, unsigned ltPicNum) {
    for (unsigned i = 0; i < p.refCount; i++)
        if (nvH264IsLongTerm(p.refs[i]) && p.refs[i].frameNum == ltPicNum)
            return static_cast<int>(i);
    return -1;
}

static bool nvH264ParseList(NVRbspReader &b, const NVH264Picture &p, uint32_t frame, unsigned active) {
    if (!b.read(1))
        return p.refCount > 0;
    const unsigned wrap = 1U << (p.logFrame + 4);
    unsigned pred = frame;
    for (unsigned i = 0; i <= active; i++) {
        const auto op = b.ue(3);
        if (op == 3)
            return b.ok() && p.refCount > 0;
        if (i == active)
            return false;
        if (op == 2) {
            const unsigned ltPicNum = b.ue(15);
            if (!b.ok() || nvH264FindLong(p, ltPicNum) < 0)
                return false;
            continue;
        }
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
            b.read(1); // no_output_of_prior_pics_flag
            s.idrLongTerm = b.read(1) != 0; // long_term_reference_flag
        } else if ((s.adaptive = b.read(1))) {
            const bool restart = s.kind == 2 && !p.refCount;
            bool hasOp5 = false;
            bool hasOp6 = false;
            for (unsigned i = 0; i <= kNVH264MaxMmco; i++) {
                const unsigned op = b.ue(6);
                if (!b.ok())
                    return false;
                if (!op)
                    break;
                if (i == kNVH264MaxMmco)
                    return false;
                NVH264Mmco cmd {static_cast<uint8_t>(op), 0xFFU, 0U};
                if (op == 1) {
                    const unsigned distance = 1 + b.ue((1U << (p.logFrame + 4)) - 1);
                    const int target = static_cast<int>(s.frame) - static_cast<int>(distance);
                    const int index = nvH264FindShort(p, s.frame, target);
                    if (index < 0) {
                        if (distance < 32U)
                            s.missing |= 1U << distance;
                    } else {
                        if (s.remove & (1U << index))
                            return false;
                        s.remove |= 1U << index;
                        cmd.arg0 = static_cast<uint8_t>(index);
                    }
                } else if (op == 2) {
                    const unsigned ltNum = b.ue(15);
                    const int index = nvH264FindLong(p, ltNum);
                    if (index >= 0) {
                        if (s.remove & (1U << index))
                            return false;
                        s.remove |= 1U << index;
                        cmd.arg0 = static_cast<uint8_t>(index);
                    }
                } else if (op == 3) {
                    const unsigned distance = 1 + b.ue((1U << (p.logFrame + 4)) - 1);
                    const unsigned ltIdx = b.ue(15);
                    const int target = static_cast<int>(s.frame) - static_cast<int>(distance);
                    const int index = nvH264FindShort(p, s.frame, target);
                    if (index < 0) {
                        if (!restart && !recovery)
                            return false;
                    } else {
                        if (s.remove & (1U << index))
                            return false;
                        cmd.arg0 = static_cast<uint8_t>(index);
                        cmd.arg1 = static_cast<uint8_t>(ltIdx);
                    }
                } else if (op == 4) {
                    const unsigned maxLtPlus1 = b.ue(16);
                    cmd.arg0 = static_cast<uint8_t>(maxLtPlus1);
                } else if (op == 5) {
                    if (hasOp5)
                        return false;
                    hasOp5 = true;
                    s.resetAllRefs = true;
                } else if (op == 6) {
                    if (hasOp6)
                        return false;
                    hasOp6 = true;
                    const unsigned ltIdx = b.ue(15);
                    cmd.arg0 = static_cast<uint8_t>(ltIdx);
                }
                s.mmco[s.mmcoCount++] = cmd;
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
        const bool lt = nvH264IsLongTerm(r);
        const uint8_t entry = nvH264RefEntry(r);
        if (r.slot > p.maxRefs ||
            (r.entry & ~(kNVH264RefLongTerm | kNVH264RefEntryMask)) != 0 ||
            entry >= 16 ||
            (slots & (1U << r.slot)) ||
            (entries & (1U << entry)) ||
            (lt ? (r.frameNum >= 16U)
                : ((p.reference && r.frameNum == p.frameNum) || r.frameNum >= (1U << (4 + p.logFrame)))))
            return false;
        for (unsigned j = 0; j < i; ++j)
            if (nvH264IsLongTerm(p.refs[j]) == lt && p.refs[j].frameNum == r.frameNum)
                return false;
        slots |= 1U << r.slot;
        entries |= 1U << entry;
    }
    return true;
}

bool nvH264ApplyDpbMarking(
    const NVH264Picture &p, const NVH264Slice &first, NVH264Reference outRefs[16], uint8_t &outCount) {
    outCount = 0;
    if (!p.reference) {
        if (p.refCount)
            memcpy(outRefs, p.refs, p.refCount * sizeof(outRefs[0]));
        outCount = p.refCount;
        return true;
    }
    NVH264Reference work[16] {};
    bool alive[16] {};
    if (p.refCount)
        memcpy(work, p.refs, p.refCount * sizeof(work[0]));
    for (unsigned i = 0; i < p.refCount; ++i)
        alive[i] = true;

    bool currentLongTerm = false;
    uint8_t currentLtIdx = 0;

    if (p.idr) {
        for (unsigned i = 0; i < p.refCount; ++i)
            alive[i] = false;
        if (first.idrLongTerm) {
            currentLongTerm = true;
            currentLtIdx = 0;
        }
    } else if (first.adaptive) {
        for (unsigned k = 0; k < first.mmcoCount; ++k) {
            const auto &m = first.mmco[k];
            if (m.op == 1 || m.op == 2) {
                if (m.arg0 < p.refCount)
                    alive[m.arg0] = false;
            } else if (m.op == 3) {
                const uint8_t ltIdx = m.arg1;
                for (unsigned i = 0; i < p.refCount; ++i)
                    if (alive[i] && nvH264IsLongTerm(work[i]) && work[i].frameNum == ltIdx)
                        alive[i] = false;
                if (m.arg0 < p.refCount && alive[m.arg0]) {
                    work[m.arg0].entry = nvH264RefEntry(work[m.arg0]) | kNVH264RefLongTerm;
                    work[m.arg0].frameNum = ltIdx;
                }
            } else if (m.op == 4) {
                const uint8_t maxLtPlus1 = m.arg0;
                for (unsigned i = 0; i < p.refCount; ++i)
                    if (alive[i] && nvH264IsLongTerm(work[i]) && work[i].frameNum >= maxLtPlus1)
                        alive[i] = false;
            } else if (m.op == 5) {
                for (unsigned i = 0; i < p.refCount; ++i)
                    alive[i] = false;
            } else if (m.op == 6) {
                const uint8_t ltIdx = m.arg0;
                for (unsigned i = 0; i < p.refCount; ++i)
                    if (alive[i] && nvH264IsLongTerm(work[i]) && work[i].frameNum == ltIdx)
                        alive[i] = false;
                currentLongTerm = true;
                currentLtIdx = ltIdx;
            }
        }
    }

    unsigned aliveCount = 0;
    for (unsigned i = 0; i < p.refCount; ++i)
        if (alive[i])
            ++aliveCount;

    if (!p.idr && aliveCount >= p.maxRefs) {
        while (aliveCount >= p.maxRefs) {
            int oldest = -1;
            int oldestFrame = 0;
            for (unsigned i = 0; i < p.refCount; ++i) {
                if (!alive[i] || nvH264IsLongTerm(work[i]))
                    continue;
                const int rel = nvH264RelativeFrame(p, i, p.frameNum);
                if (oldest < 0 || rel < oldestFrame) {
                    oldest = static_cast<int>(i);
                    oldestFrame = rel;
                }
            }
            if (oldest < 0)
                return false;
            alive[oldest] = false;
            --aliveCount;
        }
    }

    unsigned count = 0;
    uint32_t entries = 0;
    for (unsigned i = 0; i < p.refCount; ++i) {
        if (alive[i]) {
            outRefs[count++] = work[i];
            entries |= 1U << nvH264RefEntry(work[i]);
        }
    }
    if (count >= p.maxRefs)
        return false;
    uint8_t entry = 0;
    while (entries & (1U << entry))
        ++entry;
    if (entry >= 16)
        return false;

    int32_t curTop = p.top;
    int32_t curBottom = p.bottom;
    uint16_t curFrameNum = p.frameNum;
    if (first.resetAllRefs) {
        const int32_t tempPoc = curTop < curBottom ? curTop : curBottom;
        curTop -= tempPoc;
        curBottom -= tempPoc;
        curFrameNum = 0;
    }
    if (currentLongTerm) {
        outRefs[count++] = NVH264Reference {
            curTop, curBottom, currentLtIdx, p.slot, static_cast<uint8_t>(entry | kNVH264RefLongTerm)};
    } else {
        outRefs[count++] = NVH264Reference {curTop, curBottom, curFrameNum, p.slot, entry};
    }
    outCount = static_cast<uint8_t>(count);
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
                   s.idrLongTerm != first.idrLongTerm ||
                   s.resetAllRefs != first.resetAllRefs ||
                   s.id != first.id ||
                   s.remove != first.remove ||
                   s.missing != first.missing ||
                   s.adaptive != first.adaptive ||
                   s.mmcoCount != first.mmcoCount ||
                   (s.mmcoCount && memcmp(s.mmco, first.mmco, s.mmcoCount * sizeof(s.mmco[0])) != 0))
            return false;
        lastMB = s.first;
    }
    return true;
}

bool nvValidateH264(
    const NVH264Picture &p, const uint8_t *stream, uint32_t bytes, unsigned recovery, NVH264Slice *outFirst) {
    NVH264Slice first {};
    if (!nvValidateH264Picture(p) || !nvReadH264Slices(p, stream, bytes, first, recovery))
        return false;
    const uint32_t pocMask = (1U << (p.logPoc + 4)) - 1;
    const bool ok = (p.refCount || (first.kind == 2 && first.reference)) &&
                    p.frameNum == first.frame &&
                    p.idr == first.idr &&
                    p.reference == first.reference &&
                    (p.pocType == 2 || (static_cast<uint32_t>(p.top) & pocMask) == first.poc) &&
                    static_cast<int64_t>(p.top) + first.delta == p.bottom;
    if (ok && outFirst)
        *outFirst = first;
    return ok;
}
