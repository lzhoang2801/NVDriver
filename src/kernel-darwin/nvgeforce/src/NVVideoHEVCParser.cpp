//
// NVVideoHEVCParser.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoHEVC.hpp"
#include "NVGeForce/NVRbspReader.hpp"

bool nvHEVCParseSliceHeader(const NVHEVCParseCtx &c, const uint8_t *nal, size_t length, NVHEVCSliceInfo &s) {
    memset(&s, 0, sizeof(s));
    if (!nal || length < 4 || (nal[0] & 0x80U))
        return false;
    s.nalType = (nal[0] >> 1) & 63U;
    const unsigned layer = ((nal[0] & 1U) << 5) | (nal[1] >> 3);
    const unsigned tidPlus1 = nal[1] & 7U;
    if (!nvHEVCVcl(s.nalType) || layer || !tidPlus1)
        return false;
    s.temporalId = static_cast<uint8_t>(tidPlus1 - 1);
    NVRbspReader b(nal + 2, length - 2);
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

uint32_t nvHEVCSwHeaderSkip(const NVHEVCParseCtx &c, const NVHEVCSliceInfo &s) {
    return (c.outputFlagPresent ? 1U : 0U) +
           (c.separatePlanes ? 2U : 0U) +
           (nvHEVCIdr(s.nalType) ? 0U : c.log2MaxPocLsb + s.rpsBits);
}

bool nvHEVCParseCtxFrom(const NVHEVCPicture &p, NVHEVCParseCtx &c) {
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

bool nvValidateHEVCPicture(const NVHEVCPicture &p) {
    if (p.width < 48 ||
        p.width > kNVHEVCMaxDimension ||
        p.height < 16 ||
        p.height > kNVHEVCMaxDimension ||
        (p.bitDepth != 8 && p.bitDepth != 10) ||
        p.slotCount < 2 ||
        p.slotCount > kNVHEVCMaxSlots ||
        p.slot >= p.slotCount ||
        !nvHEVCVcl(p.nalType))
        return false;
    if (p.log2MinCb < 3 ||
        p.log2MinCb > 6 ||
        p.log2MaxCb < 4 ||
        p.log2MaxCb > 6 ||
        p.log2MaxCb < p.log2MinCb ||
        p.log2MinTb < 2 ||
        p.log2MinTb >= p.log2MinCb ||
        p.log2MaxTb < p.log2MinTb ||
        p.log2MaxTb > 5 ||
        p.log2MaxTb > p.log2MaxCb ||
        p.maxThInter > p.log2MaxCb - p.log2MinTb ||
        p.maxThIntra > p.log2MaxCb - p.log2MinTb ||
        (p.width & ((1U << p.log2MinCb) - 1U)) ||
        (p.height & ((1U << p.log2MinCb) - 1U)))
        return false;
    const uint8_t flags = p.scalingList |
                          p.amp |
                          p.sao |
                          p.pcm |
                          p.pcmLoopFilterDisabled |
                          p.temporalMvp |
                          p.strongIntra |
                          p.longTermPresent |
                          p.outputFlagPresent |
                          p.dependentSlices |
                          p.signDataHiding |
                          p.cabacInitPresent |
                          p.constrainedIntra |
                          p.transformSkip |
                          p.cuQpDelta |
                          p.tilesEnabled |
                          p.entropySync |
                          p.loopFilterAcrossTiles |
                          p.loopFilterAcrossSlices |
                          p.deblockingControl |
                          p.deblockingOverride |
                          p.deblockingDisabled |
                          p.listsModification |
                          p.sliceHeaderExtension |
                          p.weightedPred |
                          p.weightedBipred |
                          p.transquantBypass |
                          p.sliceChromaQpOffsets;
    if (flags > 1 ||
        p.picQpPad0 ||
        p.picQpPad1 ||
        p.pad0 ||
        p.pad1 ||
        p.pad2 ||
        p.reserved[0] ||
        p.reserved[1] ||
        p.reserved[2])
        return false;
    if (p.pcm) {
        if (p.pcmBitsLuma < 1 ||
            p.pcmBitsLuma > p.bitDepth ||
            p.pcmBitsChroma < 1 ||
            p.pcmBitsChroma > p.bitDepth ||
            p.log2MinPcm < 3 ||
            p.log2MinPcm > 5 ||
            p.log2MaxPcm < p.log2MinPcm ||
            p.log2MaxPcm > 5 ||
            p.log2MaxPcm > p.log2MaxCb)
            return false;
    } else if (p.pcmBitsLuma | p.pcmBitsChroma | p.log2MinPcm | p.log2MaxPcm | p.pcmLoopFilterDisabled) {
        return false;
    }
    if (p.log2MaxPocLsb < 4 ||
        p.log2MaxPocLsb > 16 ||
        p.numStRps > kNVHEVCMaxSets ||
        p.numLtSps > 32 ||
        (!p.longTermPresent && p.numLtSps) ||
        (p.numLtSps < 32 && (p.ltSpsUsedMask >> p.numLtSps)) ||
        p.numExtraBits > 7 ||
        p.numRefIdxL0 < 1 ||
        p.numRefIdxL0 > 15 ||
        p.numRefIdxL1 < 1 ||
        p.numRefIdxL1 > 15)
        return false;
    const int qpBd = 6 * (p.bitDepth - 8);
    if (p.initQpMinus26 < -(26 + qpBd) ||
        p.initQpMinus26 > 25 ||
        p.diffCuQpDeltaDepth > p.log2MaxCb - p.log2MinCb ||
        (!p.cuQpDelta && p.diffCuQpDeltaDepth) ||
        p.cbQpOffset < -12 ||
        p.cbQpOffset > 12 ||
        p.crQpOffset < -12 ||
        p.crQpOffset > 12 ||
        p.betaOffsetDiv2 < -6 ||
        p.betaOffsetDiv2 > 6 ||
        p.tcOffsetDiv2 < -6 ||
        p.tcOffsetDiv2 > 6 ||
        p.log2ParallelMerge < 2 ||
        p.log2ParallelMerge > p.log2MaxCb)
        return false;
    for (unsigned i = 0; i < kNVHEVCMaxSets; ++i) {
        if (i < p.numStRps ? (p.sets[i].numDelta > 16 || p.sets[i].usedCount > p.sets[i].numDelta)
                           : (p.sets[i].numDelta | p.sets[i].usedCount))
            return false;
    }
    const uint32_t ctb = 1U << p.log2MaxCb;
    const uint32_t ctbW = (p.width + ctb - 1) / ctb, ctbH = (p.height + ctb - 1) / ctb;
    if (p.numTileCols < 1 ||
        p.numTileCols > kNVHEVCMaxCols ||
        p.numTileRows < 1 ||
        p.numTileRows > kNVHEVCMaxRows ||
        p.numTileCols > ctbW ||
        p.numTileRows > ctbH ||
        (!p.tilesEnabled && (p.numTileCols != 1 || p.numTileRows != 1)))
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
    if (p.refMask >> p.slotCount ||
        ((p.refMask >> p.slot) & 1U) ||
        (p.longTermMask & ~p.refMask) ||
        nvHEVCPopcount(p.refMask) > p.slotCount - 1U ||
        p.numRefFrames > 16)
        return false;
    for (unsigned i = 0; i < 16; ++i) {
        if (!((p.refMask >> i) & 1U) && p.refPoc[i])
            return false;
    }
    if (nvHEVCIdr(p.nalType) && (p.refMask || p.numRefFrames || p.rpsBits || p.stRpsBits || p.numDeltaPocsRps))
        return false;
    if (p.numRefFrames) {
        for (unsigned i = 0; i < 16; ++i) {
            if (p.initL0[i] >= p.slotCount ||
                !((p.refMask >> p.initL0[i]) & 1U) ||
                p.initL1[i] >= p.slotCount ||
                !((p.refMask >> p.initL1[i]) & 1U))
                return false;
        }
    } else {
        for (unsigned i = 0; i < 16; ++i)
            if (p.initL0[i] | p.initL1[i])
                return false;
    }
    if (p.numDeltaPocsRps > 16 ||
        p.sliceCount < 1 ||
        p.sliceCount > kNVHEVCMaxSlices ||
        p.rpsBits > 4096 ||
        p.stRpsBits > p.rpsBits)
        return false;
    return true;
}

bool nvValidateHEVCScaling(const NVHEVCPicture &p) {
    for (unsigned i = 0; i < kNVHEVCScalingBytes; ++i) {
        const bool pad = (i >= 8 && i < 16) || i >= kNVHEVCScalingUsed;
        if (pad ? p.scaling[i] != 0 : p.scaling[i] == 0)
            return false;
    }
    return true;
}

bool nvReadHEVCSlices(const NVHEVCPicture &p, const uint8_t *stream, uint32_t bytes, NVHEVCSliceInfo &s) {
    if (!stream ||
        bytes > kNVVideoMaxStream ||
        !p.sliceCount ||
        p.sliceCount > kNVHEVCMaxSlices ||
        p.offsets[0] ||
        p.offsets[p.sliceCount] != bytes)
        return false;
    for (unsigned i = p.sliceCount + 1; i <= kNVHEVCMaxSlices; ++i)
        if (p.offsets[i])
            return false;
    NVHEVCParseCtx ctx;
    if (!nvHEVCParseCtxFrom(p, ctx))
        return false;
    const uint32_t pocMask = (1U << p.log2MaxPocLsb) - 1U;
    uint32_t lastAddress = 0, ppsId = 0;
    for (unsigned i = 0; i < p.sliceCount; ++i) {
        const uint32_t a = p.offsets[i], b = p.offsets[i + 1];
        if (b > bytes || a >= b || b - a < 7 || stream[a] || stream[a + 1] || stream[a + 2] != 1)
            return false;
        if (!nvHEVCParseSliceHeader(ctx, stream + a + 3, b - a - 3, s) || s.nalType != p.nalType)
            return false;
        if (!i) {
            if (!s.firstSlice || s.dependent || s.address)
                return false;
            ppsId = s.ppsId;
            if (nvHEVCIdr(p.nalType) && p.swHdrSkip != nvHEVCSwHeaderSkip(ctx, s))
                return false;
        } else {
            if (s.firstSlice || s.address <= lastAddress)
                return false;
        }
        if (s.ppsId != ppsId)
            return false;
        if (!s.dependent) {
            if (nvHEVCIrap(s.nalType) && s.sliceType != 2)
                return false;
            if (!nvHEVCIdr(s.nalType)) {
                if (s.pocLsb != (static_cast<uint32_t>(p.poc) & pocMask))
                    return false;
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
    return true;
}

bool nvValidateHEVC(const NVHEVCPicture &p, const uint8_t *stream, uint32_t bytes, NVHEVCSliceInfo &s) {
    return nvValidateHEVCPicture(p) && nvValidateHEVCScaling(p) && nvReadHEVCSlices(p, stream, bytes, s);
}
