//
// nvva_h264.cpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvva_h264.hpp"

#include <limits.h>
#include <string.h>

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
    if (!nvH264SliceHeader(stream + 3, p.offsets[1] - 3, p, first) ||
        first.pps != ppsID ||
        (profile == 66 && first.kind == 1))
        return false;
    p.idr = first.idr;
    p.reference = first.reference;
    p.frameNum = first.frame;
    const unsigned frameWrap = 1U << (p.logFrame + 4);
    int64_t top = 0;
    uint32_t base = p.idr ? 0 : sequenceFrame;
    if (!p.pocType) {
        const int32_t wrap = 1 << (4 + p.logPoc);
        const int32_t low = p.idr ? 0 : prevPoc & (wrap - 1);
        top = (p.idr ? 0 : static_cast<int64_t>(prevPoc) - low) + first.poc;
        const int32_t diff = static_cast<int32_t>(first.poc) - low;
        if (diff <= -wrap / 2)
            top += wrap;
        else if (diff > wrap / 2)
            top -= wrap;
    } else if (!p.idr) {
        if (prevFrame > p.frameNum)
            base += frameWrap;
        top = 2LL * (base + p.frameNum) - (p.reference ? 0 : 1);
    }
    const unsigned expectedFrame = (prevFrame + 1U) % frameWrap;
    const unsigned frameGap = started ? (p.frameNum + frameWrap - expectedFrame) % frameWrap : 0U;
    const bool pocMatchesExpected =
        !p.pocType
            ? (static_cast<uint32_t>(expectedTop) & ((1U << (4 + p.logPoc)) - 1U)) == first.poc
            : (expectedTop >= 0 &&
               (expectedTop & 1) == (p.reference ? 0 : 1) &&
               (static_cast<uint32_t>(expectedTop + (p.reference ? 0 : 1)) / 2U) % frameWrap == p.frameNum);
    const bool canKeepDpbAcrossGap =
        started && !p.idr && p.refCount > 0 && pocMatchesExpected && (gapsAllowed || frameGap == 0U);
    const bool discontinuity = !started || frameGap != 0U || top != expectedTop;
    if (p.idr) {
        p.refCount = 0;
        memset(p.refs, 0, sizeof(p.refs));
    } else if (discontinuity) {
        if (first.kind == 2 && p.reference && (!canKeepDpbAcrossGap || (!gapsAllowed && frameGap != 0U))) {
            if (!pocMatchesExpected)
                return false;
            base = p.pocType ? static_cast<uint32_t>(expectedTop / 2) - p.frameNum : 0;
            top = expectedTop;
            p.refCount = 0;
            memset(p.refs, 0, sizeof(p.refs));
        } else if (canKeepDpbAcrossGap) {
            top = expectedTop;
            if (p.pocType)
                base = static_cast<uint32_t>((expectedTop + (p.reference ? 0 : 1)) / 2) - p.frameNum;
            if (frameGap > 0U) {
                bool alive[16] {};
                unsigned stCount = 0, ltCount = 0;
                for (unsigned i = 0; i < p.refCount; ++i) {
                    const bool lt = nvH264IsLongTerm(p.refs[i]);
                    if (!lt && p.reference && p.refs[i].frameNum == p.frameNum)
                        continue;
                    alive[i] = true;
                    if (lt)
                        ++ltCount;
                    else
                        ++stCount;
                }
                while (stCount > 0 && stCount + ltCount + frameGap > p.maxRefs) {
                    int oldest = -1;
                    int oldestFrame = 0;
                    for (unsigned i = 0; i < p.refCount; ++i) {
                        if (!alive[i] || nvH264IsLongTerm(p.refs[i]))
                            continue;
                        const int rel = nvH264RelativeFrame(p, i, p.frameNum);
                        if (oldest < 0 || rel < oldestFrame) {
                            oldest = static_cast<int>(i);
                            oldestFrame = rel;
                        }
                    }
                    if (oldest < 0)
                        break;
                    alive[oldest] = false;
                    --stCount;
                }
                unsigned kept = 0;
                for (unsigned i = 0; i < p.refCount; ++i)
                    if (alive[i])
                        p.refs[kept++] = p.refs[i];
                if (kept < p.refCount)
                    memset(p.refs + kept, 0, (p.refCount - kept) * sizeof(p.refs[0]));
                p.refCount = static_cast<uint8_t>(kept);
            }
        } else {
            return false;
        }
    } else if (p.pocType == 2 && !p.reference && !prevWasRef)
        return false;
    if (!nvReadH264Slices(p, stream, used, first, recovery))
        return false;
    uint32_t slots = 0;
    for (unsigned i = 0; i < p.refCount; i++)
        slots |= 1U << p.refs[i].slot;
    while (slots & (1U << p.slot))
        ++p.slot;
    const int64_t bottom = top + first.delta;
    if (top < INT32_MIN || top > INT32_MAX || bottom < INT32_MIN || bottom > INT32_MAX)
        return false;
    p.top = static_cast<int32_t>(top);
    p.bottom = static_cast<int32_t>(bottom);
    if (!nvValidateH264Picture(p))
        return false;

    if (p.reference) {
        NVH264Reference nextRefs[16] {};
        uint8_t nextCount = 0;
        if (!nvH264ApplyDpbMarking(p, first, nextRefs, nextCount))
            return false;
        if (nextCount)
            memcpy(defaults.refs, nextRefs, nextCount * sizeof(defaults.refs[0]));
        if (nextCount < defaults.refCount)
            memset(defaults.refs + nextCount, 0, (defaults.refCount - nextCount) * sizeof(defaults.refs[0]));
        defaults.refCount = nextCount;
        if (first.resetAllRefs) {
            prevPoc = 0;
            prevFrame = 0;
            sequenceFrame = 0;
        } else {
            prevPoc = p.top;
            prevFrame = p.frameNum;
            sequenceFrame = base;
        }
    }
    prevWasRef = p.reference;
    recovery = nvH264NextRecovery(p, recovery);
    started = true;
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
    NVH264Layout layout {};
    if (!layout.derive(a))
        return false;

    auto d = a;
    d.entropy = ids[2];
    d.bottomPoc = ids[3];
    d.defaultL0 = p[0];
    d.defaultL1 = p[1];
    d.weightedPred = p[2];
    d.weightedBipred = p[3];
    d.initQP = p[4];
    d.chromaQP = p[6];
    d.deblocking = p[7];
    d.constrained = p[8];
    d.transform8x8 = p[10];
    d.secondChromaQP = second;
    if (configured) {
        if (sequenceID != s[9] ||
            profile != s[0] ||
            gapsAllowed != (g[1] != 0) ||
            d.widthMB != defaults.widthMB ||
            d.heightMB != defaults.heightMB ||
            d.width != defaults.width ||
            d.height != defaults.height ||
            d.maxRefs != defaults.maxRefs ||
            d.logFrame != defaults.logFrame ||
            d.logPoc != defaults.logPoc ||
            d.pocType != defaults.pocType ||
            d.direct8x8 != defaults.direct8x8)
            return false;
        ppsID = ids[0];
        d.refCount = defaults.refCount;
        memcpy(d.refs, defaults.refs, sizeof(d.refs));
        defaults = d;
        return true;
    }
    sequenceID = s[9];
    profile = s[0];
    ppsID = ids[0];
    gapsAllowed = g[1] != 0;
    defaults = d;
    configured = true;
    return true;
}
