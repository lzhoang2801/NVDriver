//
// nvva_hevc.cpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvva_hevc.hpp"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

namespace sps_off {
constexpr size_t chromaFormat = 0xe08, separatePlane = 0xe0c, width = 0xe10, height = 0xe14, depthLuma = 0xe2c,
                 depthChroma = 0xe30, pocLsbMinus4 = 0xe34, maxDecBuffering = 0xe3c, log2MinCb = 0x113c,
                 diffCb = 0x1140, log2MinTb = 0x1144, diffTb = 0x1148, thInter = 0x114c, thIntra = 0x1150,
                 scalingEnabled = 0x1154, scaling = 0x1158, amp = 0x2a34, sao = 0x2a35, pcm = 0x2a36, pcmLuma = 0x2a38,
                 pcmChroma = 0x2a3c, pcmMinCb = 0x2a40, pcmDiffCb = 0x2a44, pcmLoop = 0x2a48, numStRps = 0x2a4c,
                 stRps = 0x2a50, longTerm = 0x8dd8, numLtSps = 0x8ddc, ltLsb = 0x8de0, ltUsed = 0x8e60, tmvp = 0x8e80,
                 strongIntra = 0x8e81;
constexpr size_t stRpsStride = 0x188;
}

namespace rps_off {
constexpr size_t numNeg = 0xdc, numPos = 0xe0, numDelta = 0xe4, usedS0 = 0xe8, usedS1 = 0xf8, deltaS0 = 0x108,
                 deltaS1 = 0x148;
}

namespace pps_off {
constexpr size_t dependent = 0x08, outputFlag = 0x09, extraBits = 0x0c, signHiding = 0x10, cabacInit = 0x11,
                 refL0 = 0x14, refL1 = 0x18, initQp = 0x1c, constrained = 0x20, transformSkip = 0x21, cuQpDelta = 0x22,
                 cuQpDepth = 0x24, cbQp = 0x28, crQp = 0x2c, sliceChromaQp = 0x30, weightedPred = 0x31,
                 weightedBipred = 0x32, transquantBypass = 0x33, tiles = 0x34, sync = 0x35, tileCols = 0x38,
                 tileRows = 0x3c, uniform = 0x40, colWidth = 0x44, rowHeight = 0x94, acrossTiles = 0xec,
                 acrossSlices = 0xed, deblockControl = 0xee, deblockOverride = 0xef, deblockDisabled = 0xf0,
                 beta = 0xf4, tc = 0xf8, scalingPresent = 0xfc, scaling = 0x100, listsModification = 0x19dc,
                 parallelMerge = 0x19e0, headerExt = 0x19e4, chromaQpList = 0x19f1;
}

namespace scale_off {
constexpr size_t coef = 0xac, dc = 0x18ac;
}

static_assert(sps_off::scaling + scale_off::dc + 32u <= sps_off::amp, "HEVC SPS scaling region overlap");
static_assert(sps_off::stRps + kNVHEVCMaxSets * sps_off::stRpsStride <= sps_off::longTerm,
              "HEVC SPS short-term RPS region overlap");
static_assert(sps_off::ltLsb + 32u * 4u <= sps_off::ltUsed, "HEVC SPS long-term LSB region overlap");
static_assert(sps_off::ltUsed + 32u <= sps_off::tmvp, "HEVC SPS long-term used region overlap");
static_assert(rps_off::deltaS1 + 16u * 4u <= sps_off::stRpsStride, "HEVC short-term RPS stride overflow");
static_assert(pps_off::colWidth + (kNVHEVCMaxCols - 1u) * 4u <= pps_off::rowHeight,
              "HEVC PPS tile colWidth region overlap");
static_assert(pps_off::rowHeight + (kNVHEVCMaxRows - 1u) * 4u <= pps_off::acrossTiles,
              "HEVC PPS tile rowHeight region overlap");
static_assert(pps_off::scaling + scale_off::dc + 32u <= pps_off::listsModification, "HEVC PPS scaling region overlap");

template <typename T> static T rd(const uint8_t *base, size_t offset) {
    T value;
    memcpy(&value, base + offset, sizeof(value));
    return value;
}

static bool flag(const uint8_t *base, size_t offset) { return base[offset] != 0; }

struct NVVAHevcShortTermRefs {
    uint32_t numNeg, numPos, numDelta;
    int32_t d0[16], d1[16];
    uint8_t u0[16], u1[16];

    bool read(const uint8_t *base) {
        numNeg = rd<uint32_t>(base, rps_off::numNeg);
        numPos = rd<uint32_t>(base, rps_off::numPos);
        numDelta = rd<uint32_t>(base, rps_off::numDelta);
        if (numNeg > 16 || numPos > 16 || numDelta > 16 || numNeg + numPos != numDelta)
            return false;
        for (unsigned i = 0; i < 16; ++i) {
            d0[i] = rd<int32_t>(base, rps_off::deltaS0 + 4 * i);
            d1[i] = rd<int32_t>(base, rps_off::deltaS1 + 4 * i);
            u0[i] = base[rps_off::usedS0 + i] ? 1 : 0;
            u1[i] = base[rps_off::usedS1 + i] ? 1 : 0;
        }
        for (unsigned i = 0; i < numNeg; ++i)
            if (d0[i] >= (i ? d0[i - 1] : 0) || d0[i] < INT32_MIN + 32768)
                return false;
        for (unsigned i = 0; i < numPos; ++i)
            if (d1[i] <= (i ? d1[i - 1] : 0) || d1[i] > INT32_MAX - 32768)
                return false;
        return true;
    }

    unsigned used() const {
        unsigned n = 0;
        for (unsigned i = 0; i < numNeg; ++i)
            n += u0[i];
        for (unsigned i = 0; i < numPos; ++i)
            n += u1[i];
        return n;
    }
};

static bool deriveFromSyntax(const NVHEVCStSyntax &st, NVVAHevcShortTermRefs &out) {
    memset(&out, 0, sizeof(out));
    out.numNeg = st.numNeg;
    out.numPos = st.numPos;
    if (out.numNeg > 16 || out.numPos > 16)
        return false;
    int32_t acc = 0;
    for (unsigned i = 0; i < out.numNeg; ++i) {
        acc -= static_cast<int32_t>(st.deltaS0[i]) + 1;
        out.d0[i] = acc;
        out.u0[i] = st.usedS0[i];
    }
    acc = 0;
    for (unsigned i = 0; i < out.numPos; ++i) {
        acc += static_cast<int32_t>(st.deltaS1[i]) + 1;
        out.d1[i] = acc;
        out.u1[i] = st.usedS1[i];
    }
    out.numDelta = out.numNeg + out.numPos;
    return out.numDelta <= 16;
}

static bool deriveInter(const NVHEVCStSyntax &st, const NVVAHevcShortTermRefs &ref, NVVAHevcShortTermRefs &out) {
    memset(&out, 0, sizeof(out));
    const int32_t deltaRps = (1 - 2 * static_cast<int32_t>(st.sign)) * (static_cast<int32_t>(st.absMinus1) + 1);
    unsigned i = 0;
    for (int j = static_cast<int>(ref.numPos) - 1; j >= 0; --j) {
        const int32_t d = ref.d1[j] + deltaRps;
        if (d < 0 && st.useDelta[ref.numNeg + j]) {
            if (i >= 16)
                return false;
            out.d0[i] = d;
            out.u0[i++] = st.used[ref.numNeg + j];
        }
    }
    if (deltaRps < 0 && st.useDelta[ref.numDelta]) {
        if (i >= 16)
            return false;
        out.d0[i] = deltaRps;
        out.u0[i++] = st.used[ref.numDelta];
    }
    for (unsigned j = 0; j < ref.numNeg; ++j) {
        const int32_t d = ref.d0[j] + deltaRps;
        if (d < 0 && st.useDelta[j]) {
            if (i >= 16)
                return false;
            out.d0[i] = d;
            out.u0[i++] = st.used[j];
        }
    }
    out.numNeg = i;
    i = 0;
    for (int j = static_cast<int>(ref.numNeg) - 1; j >= 0; --j) {
        const int32_t d = ref.d0[j] + deltaRps;
        if (d > 0 && st.useDelta[j]) {
            if (i >= 16)
                return false;
            out.d1[i] = d;
            out.u1[i++] = st.used[j];
        }
    }
    if (deltaRps > 0 && st.useDelta[ref.numDelta]) {
        if (i >= 16)
            return false;
        out.d1[i] = deltaRps;
        out.u1[i++] = st.used[ref.numDelta];
    }
    for (unsigned j = 0; j < ref.numPos; ++j) {
        const int32_t d = ref.d1[j] + deltaRps;
        if (d > 0 && st.useDelta[ref.numNeg + j]) {
            if (i >= 16)
                return false;
            out.d1[i] = d;
            out.u1[i++] = st.used[ref.numNeg + j];
        }
    }
    out.numPos = i;
    out.numDelta = out.numNeg + out.numPos;
    return out.numDelta <= 16;
}

static bool tileSizes(const uint8_t *pps, bool enabled, uint32_t ctbW, uint32_t ctbH, NVHEVCPicture &p) {
    p.numTileCols = 1;
    p.numTileRows = 1;
    p.colWidth[0] = static_cast<uint16_t>(ctbW);
    p.rowHeight[0] = static_cast<uint16_t>(ctbH);
    p.tilesEnabled = 0;
    if (!enabled)
        return true;
    const uint32_t cols = rd<uint32_t>(pps, pps_off::tileCols), rows = rd<uint32_t>(pps, pps_off::tileRows);
    if (cols >= kNVHEVCMaxCols || rows >= kNVHEVCMaxRows || cols + 1 > ctbW || rows + 1 > ctbH)
        return false;
    p.numTileCols = static_cast<uint8_t>(cols + 1);
    p.numTileRows = static_cast<uint8_t>(rows + 1);
    p.tilesEnabled = 1;
    const bool uniform = flag(pps, pps_off::uniform);
    uint32_t sum = 0;
    for (unsigned i = 0; i <= cols; ++i) {
        uint32_t w;
        if (uniform)
            w = ((i + 1) * ctbW) / (cols + 1) - (i * ctbW) / (cols + 1);
        else if (i < cols) {
            const uint32_t raw = rd<uint32_t>(pps, pps_off::colWidth + 4 * i);
            if (raw >= ctbW)
                return false;
            w = raw + 1;
        } else
            w = ctbW > sum ? ctbW - sum : 0;
        if (!w || w > ctbW)
            return false;
        p.colWidth[i] = static_cast<uint16_t>(w);
        sum += w;
    }
    if (sum != ctbW)
        return false;
    sum = 0;
    for (unsigned i = 0; i <= rows; ++i) {
        uint32_t h;
        if (uniform)
            h = ((i + 1) * ctbH) / (rows + 1) - (i * ctbH) / (rows + 1);
        else if (i < rows) {
            const uint32_t raw = rd<uint32_t>(pps, pps_off::rowHeight + 4 * i);
            if (raw >= ctbH)
                return false;
            h = raw + 1;
        } else
            h = ctbH > sum ? ctbH - sum : 0;
        if (!h || h > ctbH)
            return false;
        p.rowHeight[i] = static_cast<uint16_t>(h);
        sum += h;
    }
    return sum == ctbH;
}

bool NVVAHEVC::readFormat(const uint8_t *sps, NVVAHevcFormat &f) {
    if (!sps)
        return false;
    const uint32_t depthLuma = rd<uint32_t>(sps, sps_off::depthLuma),
                   depthChroma = rd<uint32_t>(sps, sps_off::depthChroma);
    if (rd<uint32_t>(sps, sps_off::chromaFormat) != 1 ||
        flag(sps, sps_off::separatePlane) ||
        depthLuma != depthChroma ||
        (depthLuma != 0 && depthLuma != 2))
        return false;
    f.width = rd<uint32_t>(sps, sps_off::width);
    f.height = rd<uint32_t>(sps, sps_off::height);
    f.bitDepth = 8 + depthLuma;
    if (f.width < 48 || f.width > kNVHEVCMaxDimension || f.height < 16 || f.height > kNVHEVCMaxDimension)
        return false;
    f.maxDecBuffering = 0;
    for (unsigned i = 0; i < 8; ++i) {
        const uint32_t n = rd<uint32_t>(sps, sps_off::maxDecBuffering + 4 * i);
        if (n > 15)
            return false;
        if (n > f.maxDecBuffering)
            f.maxDecBuffering = n;
    }
    return true;
}

bool NVVAHEVC::packScaling(const uint8_t *sps, const uint8_t *pps, uint8_t *out) {
    if (!sps || !pps || !out)
        return false;
    const uint8_t *list = nullptr;
    if (flag(pps, pps_off::scalingPresent))
        list = pps + pps_off::scaling;
    else if (flag(sps, sps_off::scalingEnabled))
        list = sps + sps_off::scaling;
    memset(out, 0, kNVHEVCScalingBytes);
    if (!list) {
        for (unsigned i = 0; i < kNVHEVCScalingUsed; ++i)
            if (i < 8 || i >= 16)
                out[i] = 16;
        return true;
    }
    auto value = [&](size_t offset, uint8_t &dst) {
        const uint32_t v = rd<uint32_t>(list, offset);
        if (!v || v > 255)
            return false;
        dst = static_cast<uint8_t>(v);
        return true;
    };
    for (unsigned m = 0; m < 6; ++m)
        if (!value(scale_off::dc + 4 * m, out[m]))
            return false;
    if (!value(scale_off::dc + 24, out[6]) || !value(scale_off::dc + 28, out[7]))
        return false;
    uint8_t *q = out + 16;
    for (unsigned size = 0; size < 4; ++size) {
        const unsigned n = size == 0 ? 4 : 8;
        for (unsigned m = 0; m < (size == 3 ? 2U : 6U); ++m) {
            for (unsigned row = 0; row < n; ++row)
                for (unsigned col = 0; col < n; ++col)
                    if (!value(scale_off::coef + (size * 6 + m) * 256 + 4 * (row * n + col), q[col * n + row]))
                        return false;
            q += n * n;
        }
    }
    return true;
}

bool NVVAHEVC::build(const NVVAHevcInput &in, NVHEVCPicture &p, uint8_t *stream, size_t capacity, size_t &length) {
    memset(&p, 0, sizeof(p));
    length = 0;
    if (!in.sps || !in.pps || !in.slices || !stream || !in.sliceCount || in.sliceCount > kNVHEVCMaxSlices)
        return false;
    NVVAHevcFormat f {};
    if (!readFormat(in.sps, f) || (started && (f.width != width || f.height != height || f.bitDepth != bitDepth)))
        return false;
    const uint8_t *sps = in.sps, *pps = in.pps;
    const uint32_t requested = f.maxDecBuffering + 2;
    const uint8_t sc = started ? slotCount
                               : static_cast<uint8_t>(requested < 3                 ? 3
                                                      : requested > kNVHEVCMaxSlots ? kNVHEVCMaxSlots
                                                                                    : requested);

    p.width = static_cast<uint16_t>(f.width);
    p.height = static_cast<uint16_t>(f.height);
    p.bitDepth = static_cast<uint8_t>(f.bitDepth);
    p.slotCount = sc;

    const uint32_t log2MinCbRaw = rd<uint32_t>(sps, sps_off::log2MinCb), diffCb = rd<uint32_t>(sps, sps_off::diffCb),
                   log2MinTbRaw = rd<uint32_t>(sps, sps_off::log2MinTb), diffTb = rd<uint32_t>(sps, sps_off::diffTb),
                   thInter = rd<uint32_t>(sps, sps_off::thInter), thIntra = rd<uint32_t>(sps, sps_off::thIntra),
                   pocRaw = rd<uint32_t>(sps, sps_off::pocLsbMinus4);
    if (log2MinCbRaw > 3 || diffCb > 3 || log2MinTbRaw > 3 || diffTb > 3 || thInter > 5 || thIntra > 5 || pocRaw > 12)
        return false;
    p.log2MinCb = static_cast<uint8_t>(log2MinCbRaw + 3);
    p.log2MaxCb = static_cast<uint8_t>(log2MinCbRaw + 3 + diffCb);
    p.log2MinTb = static_cast<uint8_t>(log2MinTbRaw + 2);
    p.log2MaxTb = static_cast<uint8_t>(log2MinTbRaw + 2 + diffTb);
    p.maxThInter = static_cast<uint8_t>(thInter);
    p.maxThIntra = static_cast<uint8_t>(thIntra);
    p.log2MaxPocLsb = static_cast<uint8_t>(pocRaw + 4);
    p.scalingList = flag(sps, sps_off::scalingEnabled);
    p.amp = flag(sps, sps_off::amp);
    p.sao = flag(sps, sps_off::sao);
    p.pcm = flag(sps, sps_off::pcm);
    if (p.pcm) {
        const uint32_t bl = rd<uint32_t>(sps, sps_off::pcmLuma), bc = rd<uint32_t>(sps, sps_off::pcmChroma),
                       mn = rd<uint32_t>(sps, sps_off::pcmMinCb), df = rd<uint32_t>(sps, sps_off::pcmDiffCb);
        if (bl > 15 || bc > 15 || mn > 2 || df > 2)
            return false;
        p.pcmBitsLuma = static_cast<uint8_t>(bl + 1);
        p.pcmBitsChroma = static_cast<uint8_t>(bc + 1);
        p.log2MinPcm = static_cast<uint8_t>(mn + 3);
        p.log2MaxPcm = static_cast<uint8_t>(mn + 3 + df);
        p.pcmLoopFilterDisabled = flag(sps, sps_off::pcmLoop);
    }
    p.temporalMvp = flag(sps, sps_off::tmvp);
    p.strongIntra = flag(sps, sps_off::strongIntra);
    p.longTermPresent = flag(sps, sps_off::longTerm);

    const uint32_t numSets = rd<uint32_t>(sps, sps_off::numStRps);
    if (numSets > kNVHEVCMaxSets)
        return false;
    p.numStRps = static_cast<uint8_t>(numSets);
    for (unsigned i = 0; i < numSets; ++i) {
        NVVAHevcShortTermRefs set;
        if (!set.read(sps + sps_off::stRps + i * sps_off::stRpsStride))
            return false;
        p.sets[i].numDelta = static_cast<uint8_t>(set.numDelta);
        p.sets[i].usedCount = static_cast<uint8_t>(set.used());
    }
    const uint32_t numLt = rd<uint32_t>(sps, sps_off::numLtSps);
    if (numLt > 32 || (numLt && !p.longTermPresent))
        return false;
    p.numLtSps = static_cast<uint8_t>(numLt);
    for (unsigned i = 0; i < numLt; ++i)
        if (sps[sps_off::ltUsed + i])
            p.ltSpsUsedMask |= 1U << i;

    const uint32_t extra = rd<uint32_t>(pps, pps_off::extraBits), l0 = rd<uint32_t>(pps, pps_off::refL0),
                   l1 = rd<uint32_t>(pps, pps_off::refL1), cuDepth = rd<uint32_t>(pps, pps_off::cuQpDepth),
                   merge = rd<uint32_t>(pps, pps_off::parallelMerge);
    const int32_t initQp = rd<int32_t>(pps, pps_off::initQp), cb = rd<int32_t>(pps, pps_off::cbQp),
                  cr = rd<int32_t>(pps, pps_off::crQp), beta = rd<int32_t>(pps, pps_off::beta),
                  tc = rd<int32_t>(pps, pps_off::tc);
    if (extra > 7 ||
        l0 > 14 ||
        l1 > 14 ||
        cuDepth > 3 ||
        merge > 4 ||
        initQp < -64 ||
        initQp > 64 ||
        cb < -12 ||
        cb > 12 ||
        cr < -12 ||
        cr > 12 ||
        beta < -6 ||
        beta > 6 ||
        tc < -6 ||
        tc > 6 ||
        flag(pps, pps_off::chromaQpList))
        return false;
    p.dependentSlices = flag(pps, pps_off::dependent);
    p.outputFlagPresent = flag(pps, pps_off::outputFlag);
    p.numExtraBits = static_cast<uint8_t>(extra);
    p.signDataHiding = flag(pps, pps_off::signHiding);
    p.cabacInitPresent = flag(pps, pps_off::cabacInit);
    p.numRefIdxL0 = static_cast<uint8_t>(l0 + 1);
    p.numRefIdxL1 = static_cast<uint8_t>(l1 + 1);
    p.initQpMinus26 = static_cast<int8_t>(initQp);
    p.constrainedIntra = flag(pps, pps_off::constrained);
    p.transformSkip = flag(pps, pps_off::transformSkip);
    p.cuQpDelta = flag(pps, pps_off::cuQpDelta);
    p.diffCuQpDeltaDepth = static_cast<uint8_t>(cuDepth);
    p.cbQpOffset = static_cast<int8_t>(cb);
    p.crQpOffset = static_cast<int8_t>(cr);
    p.sliceChromaQpOffsets = flag(pps, pps_off::sliceChromaQp);
    p.weightedPred = flag(pps, pps_off::weightedPred);
    p.weightedBipred = flag(pps, pps_off::weightedBipred);
    p.transquantBypass = flag(pps, pps_off::transquantBypass);
    p.entropySync = flag(pps, pps_off::sync);
    p.loopFilterAcrossTiles = flag(pps, pps_off::acrossTiles);
    p.loopFilterAcrossSlices = flag(pps, pps_off::acrossSlices);
    p.deblockingControl = flag(pps, pps_off::deblockControl);
    p.deblockingOverride = flag(pps, pps_off::deblockOverride);
    p.deblockingDisabled = flag(pps, pps_off::deblockDisabled);
    p.betaOffsetDiv2 = static_cast<int8_t>(beta);
    p.tcOffsetDiv2 = static_cast<int8_t>(tc);
    p.listsModification = flag(pps, pps_off::listsModification);
    p.log2ParallelMerge = static_cast<uint8_t>(merge + 2);
    p.sliceHeaderExtension = flag(pps, pps_off::headerExt);

    const uint32_t ctb = 1U << p.log2MaxCb;
    const uint32_t ctbW = (p.width + ctb - 1) / ctb, ctbH = (p.height + ctb - 1) / ctb;
    if (!tileSizes(pps, flag(pps, pps_off::tiles), ctbW, ctbH, p))
        return false;
    if (!packScaling(sps, pps, p.scaling))
        return false;

    NVHEVCParseCtx ctx;
    if (!nvHEVCParseCtxFrom(p, ctx))
        return false;

    size_t used = 0;
    for (unsigned i = 0; i < in.sliceCount; ++i) {
        const auto &s = in.slices[i];
        const uint8_t *nal = s.nal;
        size_t n = s.length;
        if (!nal || n < 3)
            return false;
        if (n > 4 && !nal[0] && !nal[1] && !nal[2] && nal[3] == 1) {
            nal += 4;
            n -= 4;
        } else if (n > 3 && !nal[0] && !nal[1] && nal[2] == 1) {
            nal += 3;
            n -= 3;
        }
        if (n < 3)
            return false;
        while (n > 2 && !nal[n - 1])
            --n;
        if (used + 3 + n > capacity || used + 3 + n > kNVVideoMaxStream)
            return false;
        p.offsets[i] = static_cast<uint32_t>(used);
        stream[used++] = 0;
        stream[used++] = 0;
        stream[used++] = 1;
        memcpy(stream + used, nal, n);
        used += n;
    }
    p.sliceCount = static_cast<uint16_t>(in.sliceCount);
    p.offsets[in.sliceCount] = static_cast<uint32_t>(used);
    length = used;

    NVHEVCSliceInfo s0 {};
    if (!nvHEVCParseSliceHeader(ctx, stream + p.offsets[0] + 3, p.offsets[1] - p.offsets[0] - 3, s0) ||
        !s0.firstSlice ||
        s0.dependent)
        return false;
    const unsigned type = s0.nalType;
    const bool idr = nvHEVCIdr(type), irap = nvHEVCIrap(type);
    if (!started && !irap)
        return false;
    p.nalType = static_cast<uint8_t>(type);
    const bool noRasl = irap && (idr || (type >= 16 && type <= 18) || !started);

    const int32_t maxLsb = 1 << p.log2MaxPocLsb;
    const int32_t lsb = idr ? 0 : static_cast<int32_t>(s0.pocLsb);
    int64_t msb = 0;
    if (!(irap && noRasl)) {
        msb = prevMsb;
        if (lsb < prevLsb && prevLsb - lsb >= maxLsb / 2)
            msb += maxLsb;
        else if (lsb > prevLsb && lsb - prevLsb > maxLsb / 2)
            msb -= maxLsb;
    }
    const int64_t pocWide = msb + lsb;
    if (pocWide <= INT_MIN + 1 || pocWide >= INT_MAX - 65536)
        return false;
    const int32_t poc = static_cast<int32_t>(pocWide);
    p.poc = poc;

    const uint16_t previous = noRasl ? 0 : kept;
    uint16_t keep = 0, longTerm = 0;
    int before[16], after[16], ltCurr[16];
    unsigned nBefore = 0, nAfter = 0, nLt = 0;
    bool missingCurr = false;
    auto find = [&](int64_t target, bool lsbOnly) {
        for (unsigned i = 0; i < sc; ++i) {
            if (((previous >> i) & 1U) &&
                (lsbOnly ? (slotPoc[i] & (maxLsb - 1)) == target : static_cast<int64_t>(slotPoc[i]) == target))
                return static_cast<int>(i);
        }
        return -1;
    };

    if (!idr) {
        NVVAHevcShortTermRefs st;
        if (s0.stFromSps) {
            if (s0.stIdx >= numSets || !st.read(sps + sps_off::stRps + s0.stIdx * sps_off::stRpsStride))
                return false;
        } else if (!s0.st.inter) {
            if (!deriveFromSyntax(s0.st, st))
                return false;
        } else {
            const uint32_t refIdx = numSets - (s0.st.deltaIdxMinus1 + 1U);
            NVVAHevcShortTermRefs ref;
            if (refIdx >= numSets ||
                !ref.read(sps + sps_off::stRps + refIdx * sps_off::stRpsStride) ||
                !deriveInter(s0.st, ref, st))
                return false;
        }

        int64_t cycle = 0;
        const unsigned numLtTotal = s0.numLtSps + s0.numLtPics;
        if (numLtTotal > sizeof(s0.lt) / sizeof(s0.lt[0]))
            return false;
        for (unsigned i = 0; i < numLtTotal; ++i) {
            const auto &lt = s0.lt[i];
            cycle = (i == 0 || i == s0.numLtSps) ? lt.msbDelta : cycle + lt.msbDelta;
            if (lt.fromSps && lt.idx >= numLt)
                return false;
            int64_t value = lt.fromSps ? rd<uint32_t>(sps, sps_off::ltLsb + 4 * lt.idx) : lt.pocLsb;
            const bool lsbOnly = !lt.msbPresent;
            if (!lsbOnly) {
                value = value + poc - cycle * maxLsb - (poc & (maxLsb - 1));
                if (value <= INT_MIN || value > INT_MAX)
                    return false;
            }
            const int k = find(value, lsbOnly);
            if (k < 0) {
                if (lt.used) {
                    if (nLt >= 16)
                        return false;
                    ltCurr[nLt++] = -1;
                    missingCurr = true;
                }
                continue;
            }
            keep |= static_cast<uint16_t>(1U << k);
            longTerm |= static_cast<uint16_t>(1U << k);
            if (lt.used) {
                if (nLt >= 16)
                    return false;
                ltCurr[nLt++] = k;
            }
        }
        for (unsigned i = 0; i < st.numNeg + st.numPos; ++i) {
            const bool negative = i < st.numNeg;
            const int32_t delta = negative ? st.d0[i] : st.d1[i - st.numNeg];
            const bool use = negative ? st.u0[i] : st.u1[i - st.numNeg];
            const int k = find(static_cast<int64_t>(poc) + delta, false);
            if (k < 0 || ((longTerm >> k) & 1U)) {
                if (use) {
                    unsigned &n = negative ? nBefore : nAfter;
                    int *list = negative ? before : after;
                    if (n >= 16)
                        return false;
                    list[n++] = -1;
                    missingCurr = true;
                }
                continue;
            }
            keep |= static_cast<uint16_t>(1U << k);
            if (use) {
                unsigned &n = negative ? nBefore : nAfter;
                int *list = negative ? before : after;
                if (n >= 16)
                    return false;
                list[n++] = k;
            }
        }
        if (missingCurr) {
            int fallback = -1;
            int64_t best = INT64_MAX;
            for (unsigned i = 0; i < sc; ++i) {
                if (!((previous >> i) & 1U))
                    continue;
                const int64_t distance = llabs(static_cast<int64_t>(slotPoc[i]) - poc);
                if (distance < best) {
                    best = distance;
                    fallback = static_cast<int>(i);
                }
            }
            if (fallback < 0)
                return false;
            keep |= static_cast<uint16_t>(1U << fallback);
            for (unsigned i = 0; i < nBefore; ++i)
                if (before[i] < 0)
                    before[i] = fallback;
            for (unsigned i = 0; i < nAfter; ++i)
                if (after[i] < 0)
                    after[i] = fallback;
            for (unsigned i = 0; i < nLt; ++i)
                if (ltCurr[i] < 0)
                    ltCurr[i] = fallback;
        }
    }

    const unsigned total = nBefore + nAfter + nLt;
    if (total > 16)
        return false;
    int slot = -1;
    for (unsigned i = 0; i < sc && slot < 0; ++i)
        if (!((keep >> i) & 1U))
            slot = static_cast<int>(i);
    if (slot < 0)
        return false;

    p.slot = static_cast<uint8_t>(slot);
    p.refMask = keep;
    p.longTermMask = longTerm & keep;
    for (unsigned i = 0; i < sc; ++i)
        if ((keep >> i) & 1U)
            p.refPoc[i] = slotPoc[i];
    p.numRefFrames = static_cast<uint8_t>(total);
    if (total) {
        for (unsigned i = 0; i < 16; ++i) {
            const unsigned k = i % total;
            p.initL0[i] = static_cast<uint8_t>(k < nBefore            ? before[k]
                                               : k < nBefore + nAfter ? after[k - nBefore]
                                                                      : ltCurr[k - nBefore - nAfter]);
            p.initL1[i] = static_cast<uint8_t>(k < nAfter             ? after[k]
                                               : k < nAfter + nBefore ? before[k - nAfter]
                                                                      : ltCurr[k - nBefore - nAfter]);
        }
    }
    p.swHdrSkip = static_cast<uint16_t>(nvHEVCSwHeaderSkip(ctx, s0));
    p.rpsBits = static_cast<uint16_t>(s0.rpsBits);
    p.stRpsBits = static_cast<uint16_t>(s0.stRpsBits);
    p.numDeltaPocsRps = static_cast<uint8_t>(s0.numDeltaPocsRef);

    NVHEVCSliceInfo slice;
    if (!nvValidateHEVC(p, stream, static_cast<uint32_t>(used), slice))
        return false;

    started = true;
    width = p.width;
    height = p.height;
    bitDepth = p.bitDepth;
    slotCount = sc;
    kept = static_cast<uint16_t>(keep | (1U << slot));
    slotPoc[slot] = poc;
    if (s0.temporalId == 0 && !(type >= 6 && type <= 9) && !(type < 16 && !(type & 1U))) {
        prevLsb = lsb;
        prevMsb = static_cast<int32_t>(msb);
    }
    return true;
}
