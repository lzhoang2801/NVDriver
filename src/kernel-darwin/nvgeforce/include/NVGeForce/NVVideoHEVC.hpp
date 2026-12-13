//
// NVVideoHEVC.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//
// Slice header and buffer sizing logic adapted from mickys/nvenc (MIT), see NOTICE-nvenc-MIT.txt.
//

#ifndef nvgeforce_nvvideohevc_hpp
#define nvgeforce_nvvideohevc_hpp

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "NVVideoH264.hpp"

static constexpr uint32_t kNVHEVCMaxSlices = 600;
static constexpr uint32_t kNVHEVCMaxSets = 64;
static constexpr uint32_t kNVHEVCMaxSlots = 16;
static constexpr uint32_t kNVHEVCMaxDimension = 8192;
static constexpr uint32_t kNVHEVCScalingBytes = 1024;
static constexpr uint32_t kNVHEVCScalingUsed = 16 + 6 * 16 + 6 * 64 + 6 * 64 + 2 * 64;
static constexpr uint32_t kNVHEVCMaxCols = 20;
static constexpr uint32_t kNVHEVCMaxRows = 22;
static constexpr uint64_t kNVHEVCMaxSessionBytes = 6ULL << 30;

struct NVHEVCSetInfo {
    uint8_t numDelta;
    uint8_t usedCount;
};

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
    uint8_t transquantBypass, sliceChromaQpOffsets, picQpPad0, picQpPad1;
    int8_t initQpMinus26, cbQpOffset, crQpOffset, betaOffsetDiv2;
    int8_t tcOffsetDiv2, pad0, pad1, pad2;
    int32_t poc;
    uint16_t refMask, longTermMask;
    uint16_t swHdrSkip, stRpsBits;
    uint16_t rpsBits, sliceCount;
    uint32_t ltSpsUsedMask;
    uint32_t reserved[3];
    int32_t refPoc[16];
    uint8_t initL0[16], initL1[16];
    NVHEVCSetInfo sets[kNVHEVCMaxSets];
    uint16_t colWidth[kNVHEVCMaxCols], rowHeight[kNVHEVCMaxRows];
    uint8_t scaling[kNVHEVCScalingBytes];
    uint32_t offsets[kNVHEVCMaxSlices + 1];
};
static_assert(sizeof(NVHEVCPicture) % 4 == 0 && offsetof(NVHEVCPicture, offsets) % 4 == 0);

static inline bool nvHEVCIdr(unsigned nalType) { return nalType == 19 || nalType == 20; }
static inline bool nvHEVCIrap(unsigned nalType) { return nalType >= 16 && nalType <= 21; }
static inline bool nvHEVCVcl(unsigned nalType) { return nalType <= 9 || (nalType >= 16 && nalType <= 21); }

static inline unsigned nvHEVCCeilLog2(uint32_t x) {
    unsigned k = 0;
    while (k < 32 && (1ULL << k) < x)
        ++k;
    return k;
}

static inline uint64_t nvHEVCAlign(uint64_t n, uint64_t a) { return (n + a - 1) & ~(a - 1); }

static inline unsigned nvHEVCPopcount(uint32_t v) {
    unsigned n = 0;
    for (; v; v &= v - 1)
        ++n;
    return n;
}

class NVHEVCBits {
    const uint8_t *data;
    size_t size, pos = 0;
    unsigned zeros = 0, left = 0;
    uint32_t current = 0;
    bool valid = true;
    uint64_t consumed = 0;

    bool load() {
        if (pos >= size)
            return false;
        uint8_t b = data[pos++];
        if (zeros >= 2 && b == 3) {
            zeros = 0;
            if (pos >= size)
                return false;
            b = data[pos++];
        }
        zeros = b ? 0 : zeros + 1;
        current = b;
        left = 8;
        return true;
    }

public:
    NVHEVCBits(const uint8_t *p, size_t n) : data(p), size(n) {}
    bool ok() const { return valid; }
    uint64_t position() const { return consumed; }

    uint32_t read(unsigned n) {
        if (!valid || n > 32) {
            valid = false;
            return 0;
        }
        uint32_t v = 0;
        for (unsigned i = 0; i < n; ++i) {
            if (!left && !load()) {
                valid = false;
                return 0;
            }
            v = (v << 1) | ((current >> --left) & 1U);
            ++consumed;
        }
        return v;
    }

    uint32_t ue(uint32_t limit) {
        unsigned n = 0;
        while (valid && !read(1)) {
            if (++n > 31) {
                valid = false;
                return 0;
            }
        }
        if (!valid)
            return 0;
        const uint64_t value = ((1ULL << n) - 1) + read(n);
        if (!valid || value > limit) {
            valid = false;
            return 0;
        }
        return static_cast<uint32_t>(value);
    }
};

struct NVHEVCParseCtx {
    uint8_t log2MaxPocLsb, numStRps, numLtSps, longTermPresent;
    uint8_t outputFlagPresent, numExtraBits, dependentEnabled, separatePlanes;
    uint32_t ltSpsUsedMask;
    uint32_t picSizeInCtbs;
    const NVHEVCSetInfo *sets;
};

struct NVHEVCStSyntax {
    uint8_t inter, sign, numNeg, numPos;
    uint32_t deltaIdxMinus1, absMinus1;
    uint8_t used[17], useDelta[17];
    uint16_t deltaS0[16], deltaS1[16];
    uint8_t usedS0[16], usedS1[16];
};

struct NVHEVCLtSyntax {
    uint32_t idx, pocLsb;
    uint8_t fromSps, used, msbPresent, pad;
    uint32_t msbDelta;
};

struct NVHEVCSliceInfo {
    uint8_t nalType, temporalId, firstSlice, noOutputPrior, dependent;
    uint8_t sliceType, stFromSps, curKnown;
    uint32_t ppsId, address, pocLsb, stIdx;
    uint32_t numLtSps, numLtPics;
    uint32_t rpsBits, stRpsBits, numDeltaPocsRef;
    int32_t numPicTotalCurr;
    NVHEVCStSyntax st;
    NVHEVCLtSyntax lt[32];
};

static inline bool nvHEVCParseSliceHeader(const NVHEVCParseCtx &c,
                                          const uint8_t *nal,
                                          size_t length,
                                          NVHEVCSliceInfo &s) {
    memset(&s, 0, sizeof(s));
    if (!nal || length < 4 || (nal[0] & 0x80U))
        return false;
    s.nalType = (nal[0] >> 1) & 63U;
    const unsigned layer = ((nal[0] & 1U) << 5) | (nal[1] >> 3);
    const unsigned tidPlus1 = nal[1] & 7U;
    if (!nvHEVCVcl(s.nalType) || layer || !tidPlus1)
        return false;
    s.temporalId = static_cast<uint8_t>(tidPlus1 - 1);
    NVHEVCBits b(nal + 2, length - 2);
    s.firstSlice = static_cast<uint8_t>(b.read(1));
    if (nvHEVCIrap(s.nalType))
        s.noOutputPrior = static_cast<uint8_t>(b.read(1));
    s.ppsId = b.ue(63);
    if (!s.firstSlice) {
        if (c.dependentEnabled)
            s.dependent = static_cast<uint8_t>(b.read(1));
        s.address = b.read(nvHEVCCeilLog2(c.picSizeInCtbs));
        if (!b.ok() || s.address >= c.picSizeInCtbs)
            return false;
    }
    s.numPicTotalCurr = 0;
    s.curKnown = 1;
    if (!s.dependent) {
        for (unsigned i = 0; i < c.numExtraBits; ++i)
            b.read(1);
        s.sliceType = static_cast<uint8_t>(b.ue(2));
        if (c.outputFlagPresent)
            b.read(1);
        if (c.separatePlanes)
            b.read(2);
        if (!nvHEVCIdr(s.nalType)) {
            s.pocLsb = b.read(c.log2MaxPocLsb);
            const uint64_t start = b.position();
            s.stFromSps = static_cast<uint8_t>(b.read(1));
            if (!s.stFromSps) {
                const uint64_t stStart = b.position();
                auto &st = s.st;
                st.inter = c.numStRps ? static_cast<uint8_t>(b.read(1)) : 0;
                if (st.inter) {
                    st.deltaIdxMinus1 = b.ue(c.numStRps - 1U);
                    const uint32_t ref = c.numStRps - (st.deltaIdxMinus1 + 1U);
                    if (!b.ok() || !c.sets || ref >= c.numStRps || c.sets[ref].numDelta > 16)
                        return false;
                    s.numDeltaPocsRef = c.sets[ref].numDelta;
                    st.sign = static_cast<uint8_t>(b.read(1));
                    st.absMinus1 = b.ue(0x7fff);
                    for (unsigned j = 0; j <= s.numDeltaPocsRef; ++j) {
                        st.used[j] = static_cast<uint8_t>(b.read(1));
                        st.useDelta[j] = st.used[j] ? 1 : static_cast<uint8_t>(b.read(1));
                    }
                    s.curKnown = 0;
                } else {
                    st.numNeg = static_cast<uint8_t>(b.ue(16));
                    st.numPos = static_cast<uint8_t>(b.ue(16));
                    for (unsigned i = 0; b.ok() && i < st.numNeg; ++i) {
                        st.deltaS0[i] = static_cast<uint16_t>(b.ue(0x7fff));
                        st.usedS0[i] = static_cast<uint8_t>(b.read(1));
                        s.numPicTotalCurr += st.usedS0[i];
                    }
                    for (unsigned i = 0; b.ok() && i < st.numPos; ++i) {
                        st.deltaS1[i] = static_cast<uint16_t>(b.ue(0x7fff));
                        st.usedS1[i] = static_cast<uint8_t>(b.read(1));
                        s.numPicTotalCurr += st.usedS1[i];
                    }
                }
                s.stRpsBits = static_cast<uint32_t>(b.position() - stStart);
            } else {
                if (c.numStRps > 1)
                    s.stIdx = b.read(nvHEVCCeilLog2(c.numStRps));
                if (!b.ok() || !c.sets || s.stIdx >= c.numStRps)
                    return false;
                s.numPicTotalCurr = c.sets[s.stIdx].usedCount;
            }
            if (c.longTermPresent) {
                if (c.numLtSps)
                    s.numLtSps = b.ue(c.numLtSps);
                s.numLtPics = b.ue(32);
                if (!b.ok() || s.numLtSps + s.numLtPics > 32)
                    return false;
                for (unsigned i = 0; b.ok() && i < s.numLtSps + s.numLtPics; ++i) {
                    auto &lt = s.lt[i];
                    if (i < s.numLtSps) {
                        lt.fromSps = 1;
                        if (c.numLtSps > 1)
                            lt.idx = b.read(nvHEVCCeilLog2(c.numLtSps));
                        if (lt.idx >= c.numLtSps)
                            return false;
                        lt.used = (c.ltSpsUsedMask >> lt.idx) & 1U;
                    } else {
                        lt.pocLsb = b.read(c.log2MaxPocLsb);
                        lt.used = static_cast<uint8_t>(b.read(1));
                    }
                    lt.msbPresent = static_cast<uint8_t>(b.read(1));
                    if (lt.msbPresent)
                        lt.msbDelta = b.ue(0x7fffffff);
                    s.numPicTotalCurr += lt.used;
                }
            }
            s.rpsBits = static_cast<uint32_t>(b.position() - start);
        }
    }
    return b.ok();
}

static inline uint32_t nvHEVCSwHeaderSkip(const NVHEVCParseCtx &c, const NVHEVCSliceInfo &s) {
    return (c.outputFlagPresent ? 1U : 0U) + (c.separatePlanes ? 2U : 0U) +
           (nvHEVCIdr(s.nalType) ? 0U : c.log2MaxPocLsb + s.rpsBits);
}

struct NVHEVCLayout {
    uint32_t alignedW, alignedH, bps, pitch;
    uint64_t lumaBytes, chromaBytes, stride, dpbBytes;
    uint64_t colocOffset, colocSlot, filterOffset, filterBytes;
    uint64_t fltSao, fltBsd, fltAbove, fltSaoAbove, fltEdge;
    uint64_t intraOffset, intraBytes, sliceInfoOffset, bytes;

    bool derive(const NVHEVCPicture &p, bool intraTop) {
        if (p.width < 48 || p.width > kNVHEVCMaxDimension || p.height < 16 || p.height > kNVHEVCMaxDimension ||
            (p.bitDepth != 8 && p.bitDepth != 10) || p.slotCount < 2 || p.slotCount > kNVHEVCMaxSlots)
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

static inline bool nvHEVCParseCtxFrom(const NVHEVCPicture &p, NVHEVCParseCtx &c) {
    const uint32_t ctb = 1U << p.log2MaxCb;
    c.log2MaxPocLsb = p.log2MaxPocLsb;
    c.numStRps = p.numStRps;
    c.numLtSps = p.numLtSps;
    c.longTermPresent = p.longTermPresent;
    c.outputFlagPresent = p.outputFlagPresent;
    c.numExtraBits = p.numExtraBits;
    c.dependentEnabled = p.dependentSlices;
    c.separatePlanes = 0;
    c.ltSpsUsedMask = p.ltSpsUsedMask;
    c.picSizeInCtbs = ((p.width + ctb - 1) / ctb) * ((p.height + ctb - 1) / ctb);
    c.sets = p.sets;
    return c.picSizeInCtbs != 0;
}

static inline bool nvValidateHEVCPicture(const NVHEVCPicture &p) {
    if (p.width < 48 || p.width > kNVHEVCMaxDimension || p.height < 16 || p.height > kNVHEVCMaxDimension ||
        (p.bitDepth != 8 && p.bitDepth != 10) || p.slotCount < 2 || p.slotCount > kNVHEVCMaxSlots ||
        p.slot >= p.slotCount || !nvHEVCVcl(p.nalType))
        return false;
    if (p.log2MinCb < 3 || p.log2MinCb > 6 || p.log2MaxCb < 4 || p.log2MaxCb > 6 || p.log2MaxCb < p.log2MinCb ||
        p.log2MinTb < 2 || p.log2MinTb >= p.log2MinCb || p.log2MaxTb < p.log2MinTb || p.log2MaxTb > 5 ||
        p.log2MaxTb > p.log2MaxCb || p.maxThInter > p.log2MaxCb - p.log2MinTb ||
        p.maxThIntra > p.log2MaxCb - p.log2MinTb || (p.width & ((1U << p.log2MinCb) - 1U)) ||
        (p.height & ((1U << p.log2MinCb) - 1U)))
        return false;
    const uint8_t flags = p.scalingList | p.amp | p.sao | p.pcm | p.pcmLoopFilterDisabled | p.temporalMvp |
                          p.strongIntra | p.longTermPresent | p.outputFlagPresent | p.dependentSlices |
                          p.signDataHiding | p.cabacInitPresent | p.constrainedIntra | p.transformSkip |
                          p.cuQpDelta | p.tilesEnabled | p.entropySync | p.loopFilterAcrossTiles |
                          p.loopFilterAcrossSlices | p.deblockingControl | p.deblockingOverride |
                          p.deblockingDisabled | p.listsModification | p.sliceHeaderExtension | p.weightedPred |
                          p.weightedBipred | p.transquantBypass | p.sliceChromaQpOffsets;
    if (flags > 1 || p.picQpPad0 || p.picQpPad1 || p.pad0 || p.pad1 || p.pad2 || p.reserved[0] || p.reserved[1] ||
        p.reserved[2])
        return false;
    if (p.pcm) {
        if (p.pcmBitsLuma < 1 || p.pcmBitsLuma > p.bitDepth || p.pcmBitsChroma < 1 ||
            p.pcmBitsChroma > p.bitDepth || p.log2MinPcm < 3 || p.log2MinPcm > 5 || p.log2MaxPcm < p.log2MinPcm ||
            p.log2MaxPcm > 5 || p.log2MaxPcm > p.log2MaxCb)
            return false;
    } else if (p.pcmBitsLuma | p.pcmBitsChroma | p.log2MinPcm | p.log2MaxPcm | p.pcmLoopFilterDisabled) {
        return false;
    }
    if (p.log2MaxPocLsb < 4 || p.log2MaxPocLsb > 16 || p.numStRps > kNVHEVCMaxSets || p.numLtSps > 32 ||
        (!p.longTermPresent && p.numLtSps) || (p.numLtSps < 32 && (p.ltSpsUsedMask >> p.numLtSps)) ||
        p.numExtraBits > 7 || p.numRefIdxL0 < 1 || p.numRefIdxL0 > 15 || p.numRefIdxL1 < 1 || p.numRefIdxL1 > 15)
        return false;
    const int qpBd = 6 * (p.bitDepth - 8);
    if (p.initQpMinus26 < -(26 + qpBd) || p.initQpMinus26 > 25 || p.diffCuQpDeltaDepth > p.log2MaxCb - p.log2MinCb ||
        (!p.cuQpDelta && p.diffCuQpDeltaDepth) || p.cbQpOffset < -12 || p.cbQpOffset > 12 || p.crQpOffset < -12 ||
        p.crQpOffset > 12 || p.betaOffsetDiv2 < -6 || p.betaOffsetDiv2 > 6 || p.tcOffsetDiv2 < -6 ||
        p.tcOffsetDiv2 > 6 || p.log2ParallelMerge < 2 || p.log2ParallelMerge > p.log2MaxCb)
        return false;
    for (unsigned i = 0; i < kNVHEVCMaxSets; ++i) {
        if (i < p.numStRps ? (p.sets[i].numDelta > 16 || p.sets[i].usedCount > p.sets[i].numDelta)
                           : (p.sets[i].numDelta | p.sets[i].usedCount))
            return false;
    }
    const uint32_t ctb = 1U << p.log2MaxCb;
    const uint32_t ctbW = (p.width + ctb - 1) / ctb, ctbH = (p.height + ctb - 1) / ctb;
    if (p.numTileCols < 1 || p.numTileCols > kNVHEVCMaxCols || p.numTileRows < 1 || p.numTileRows > kNVHEVCMaxRows ||
        p.numTileCols > ctbW || p.numTileRows > ctbH || (p.tilesEnabled != (p.numTileCols * p.numTileRows > 1)) ||
        (!p.tilesEnabled && p.loopFilterAcrossTiles))
        return false;
    uint32_t sumW = 0, sumH = 0;
    for (unsigned i = 0; i < kNVHEVCMaxCols; ++i) {
        if (i < p.numTileCols ? !p.colWidth[i] : p.colWidth[i])
            return false;
        sumW += p.colWidth[i];
    }
    for (unsigned i = 0; i < kNVHEVCMaxRows; ++i) {
        if (i < p.numTileRows ? !p.rowHeight[i] : p.rowHeight[i])
            return false;
        sumH += p.rowHeight[i];
    }
    if (sumW != ctbW || sumH != ctbH)
        return false;
    if (p.refMask >> p.slotCount || ((p.refMask >> p.slot) & 1U) || (p.longTermMask & ~p.refMask) ||
        nvHEVCPopcount(p.refMask) > p.slotCount - 1U || p.numRefFrames > 16)
        return false;
    for (unsigned i = 0; i < 16; ++i) {
        if (!((p.refMask >> i) & 1U) && p.refPoc[i])
            return false;
    }
    if (nvHEVCIdr(p.nalType) && (p.refMask || p.numRefFrames || p.rpsBits || p.stRpsBits || p.numDeltaPocsRps))
        return false;
    if (p.numRefFrames) {
        for (unsigned i = 0; i < 16; ++i) {
            if (p.initL0[i] >= p.slotCount || !((p.refMask >> p.initL0[i]) & 1U) || p.initL1[i] >= p.slotCount ||
                !((p.refMask >> p.initL1[i]) & 1U))
                return false;
        }
    } else {
        for (unsigned i = 0; i < 16; ++i)
            if (p.initL0[i] | p.initL1[i])
                return false;
    }
    if (p.numDeltaPocsRps > 16 || p.sliceCount < 1 || p.sliceCount > kNVHEVCMaxSlices || p.rpsBits > 4096 ||
        p.stRpsBits > p.rpsBits)
        return false;
    return true;
}

static inline bool nvValidateHEVCScaling(const NVHEVCPicture &p) {
    for (unsigned i = 0; i < kNVHEVCScalingBytes; ++i) {
        const bool pad = (i >= 8 && i < 16) || i >= kNVHEVCScalingUsed;
        if (pad ? p.scaling[i] != 0 : p.scaling[i] == 0)
            return false;
    }
    return true;
}

static inline bool nvReadHEVCSlices(const NVHEVCPicture &p, const uint8_t *stream, uint32_t bytes) {
    if (!stream || bytes > kNVVideoMaxStream || !p.sliceCount || p.sliceCount > kNVHEVCMaxSlices || p.offsets[0] ||
        p.offsets[p.sliceCount] != bytes)
        return false;
    for (unsigned i = p.sliceCount + 1; i <= kNVHEVCMaxSlices; ++i)
        if (p.offsets[i])
            return false;
    NVHEVCParseCtx ctx;
    if (!nvHEVCParseCtxFrom(p, ctx))
        return false;
    uint32_t lastAddress = 0;
    NVHEVCSliceInfo first {};
    for (unsigned i = 0; i < p.sliceCount; ++i) {
        const uint32_t a = p.offsets[i], b = p.offsets[i + 1];
        if (b > bytes || a >= b || b - a < 7 || stream[a] || stream[a + 1] || stream[a + 2] != 1)
            return false;
        NVHEVCSliceInfo s {};
        if (!nvHEVCParseSliceHeader(ctx, stream + a + 3, b - a - 3, s) || s.nalType != p.nalType)
            return false;
        if (!i) {
            if (!s.firstSlice || s.dependent || s.address)
                return false;
            first = s;
        } else {
            if (s.firstSlice || s.address <= lastAddress)
                return false;
        }
        if (s.ppsId != first.ppsId)
            return false;
        if (!s.dependent) {
            if (nvHEVCIrap(s.nalType) && s.sliceType != 2)
                return false;
            if (!nvHEVCIdr(s.nalType) && s.pocLsb != first.pocLsb)
                return false;
            if (!nvHEVCIdr(s.nalType)) {
                if (s.rpsBits != p.rpsBits || s.stRpsBits != p.stRpsBits || s.numDeltaPocsRef != p.numDeltaPocsRps)
                    return false;
                if (s.curKnown && s.numPicTotalCurr != p.numRefFrames)
                    return false;
                if (nvHEVCSwHeaderSkip(ctx, s) != p.swHdrSkip)
                    return false;
            }
            if (s.sliceType != 2 && !p.numRefFrames)
                return false;
        }
        lastAddress = s.address;
    }
    const uint32_t pocMask = (1U << p.log2MaxPocLsb) - 1U;
    if (!nvHEVCIdr(p.nalType) && first.pocLsb != (static_cast<uint32_t>(p.poc) & pocMask))
        return false;
    if (nvHEVCIdr(p.nalType) && (p.swHdrSkip != nvHEVCSwHeaderSkip(ctx, first)))
        return false;
    return true;
}

static inline bool nvValidateHEVC(const NVHEVCPicture &p, const uint8_t *stream, uint32_t bytes) {
    return nvValidateHEVCPicture(p) && nvValidateHEVCScaling(p) && nvReadHEVCSlices(p, stream, bytes);
}

#endif
