//
// NVVideoAV1Parser.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoAV1Decode.hpp"

namespace {

static inline int32_t clamp32(int32_t v, int32_t lo, int32_t hi) { return v < lo ? lo : v > hi ? hi : v; }

static inline uint32_t tileLog2(uint32_t blkSize, uint32_t target) {
    uint32_t k = 0;
    while ((blkSize << k) < target)
        ++k;
    return k;
}

static inline int32_t relativeDist(const NVAV1SeqHeader &seq, int32_t a, int32_t b) {
    if (!seq.enableOrderHint || !seq.orderHintBits)
        return 0;
    int32_t diff = a - b;
    const int32_t m = 1 << (seq.orderHintBits - 1);
    diff = (diff & (m - 1)) - (diff & m);
    return diff;
}

static inline int8_t readDeltaQ(NVAV1Bits &r) { return r.bit() ? static_cast<int8_t>(r.su(7)) : 0; }

// AV1 Spec 5.9.26-5.9.29: Signed sub-exponential coding for global motion params.
static uint32_t decodeSubexp(NVAV1Bits &r, uint32_t numSyms) {
    uint32_t i = 0;
    uint32_t mk = 0;
    const uint32_t k = 3;
    while (true) {
        const uint32_t b2 = i ? k + i - 1 : k;
        const uint32_t a = 1U << b2;
        if (numSyms <= mk + 3U * a)
            return r.ns(numSyms - mk) + mk;
        if (r.bit()) {
            ++i;
            mk += a;
        } else {
            return r.read(b2) + mk;
        }
        if (!r.ok() || i > 24)
            return 0;
    }
}

static uint32_t inverseRecenter(uint32_t r, uint32_t v) {
    if (v > 2U * r)
        return v;
    if (v & 1U)
        return r - ((v + 1U) >> 1);
    return r + (v >> 1);
}

static uint32_t decodeUnsignedSubexpWithRef(NVAV1Bits &r, uint32_t mx, uint32_t ref) {
    const uint32_t v = decodeSubexp(r, mx);
    if ((ref << 1) <= mx)
        return inverseRecenter(ref, v);
    return mx - 1U - inverseRecenter(mx - 1U - ref, v);
}

static int32_t decodeSignedSubexpWithRef(NVAV1Bits &r, int32_t low, int32_t high, int32_t ref) {
    const uint32_t x = decodeUnsignedSubexpWithRef(r, static_cast<uint32_t>(high - low), static_cast<uint32_t>(ref - low));
    return static_cast<int32_t>(x) + low;
}

static int32_t readGlobalParam(NVAV1Bits &r, uint8_t type, uint8_t refIdx, unsigned idx, const int32_t prevParams[7][6], bool allowHp) {
    int32_t absBits = 12; // GM_ABS_ALPHA_BITS
    int32_t precBits = 15; // GM_ALPHA_PREC_BITS
    if (idx < 2) {
        if (type == kNVAV1GmTranslation) {
            absBits = 9 - (allowHp ? 0 : 1); // GM_ABS_TRANS_ONLY_BITS
            precBits = 3 - (allowHp ? 0 : 1); // GM_TRANS_ONLY_PREC_BITS
        } else {
            absBits = 12; // GM_ABS_TRANS_BITS
            precBits = 6; // GM_TRANS_PREC_BITS
        }
    }
    const int32_t precDiff = 16 - precBits; // WARPEDMODEL_PREC_BITS - precBits
    const int32_t roundVal = (idx % 3 == 2) ? (1 << 16) : 0;
    const int32_t sub = (idx % 3 == 2) ? (1 << precBits) : 0;
    const int32_t mx = 1 << absBits;
    const int32_t refVal = clamp32((prevParams[refIdx][idx] >> precDiff) - sub, -mx, mx);
    const int32_t val = decodeSignedSubexpWithRef(r, -mx, mx + 1, refVal);
    return static_cast<int32_t>(static_cast<uint32_t>(val) << precDiff) + roundVal;
}

static inline int32_t resolveDivisor32(uint32_t d, int16_t &shift) {
    int32_t n = 0;
    uint32_t t = d;
    while (t > 1) {
        t >>= 1;
        ++n;
    }
    const int32_t e = static_cast<int32_t>(d) - (1 << n);
    int32_t f = (n > 8) ? (e + (1 << (n - 9))) >> (n - 8) : (e << (8 - n));
    shift = static_cast<int16_t>(n + 14);
    static constexpr int16_t kDivLut[257] {
        16384, 16320, 16257, 16194, 16132, 16070, 16009, 15948, 15888, 15828, 15768, 15709, 15650, 15592, 15534, 15477,
        15420, 15364, 15308, 15252, 15197, 15142, 15087, 15033, 14980, 14926, 14873, 14821, 14769, 14717, 14665, 14614,
        14564, 14513, 14463, 14413, 14364, 14315, 14266, 14218, 14170, 14122, 14075, 14028, 13981, 13935, 13888, 13843,
        13797, 13752, 13707, 13662, 13618, 13574, 13530, 13487, 13443, 13400, 13358, 13315, 13273, 13231, 13190, 13148,
        13107, 13066, 13026, 12985, 12945, 12906, 12866, 12827, 12788, 12749, 12710, 12672, 12633, 12596, 12558, 12520,
        12483, 12446, 12409, 12373, 12336, 12300, 12264, 12228, 12193, 12157, 12122, 12087, 12053, 12018, 11984, 11950,
        11916, 11882, 11848, 11815, 11782, 11749, 11716, 11683, 11651, 11619, 11586, 11555, 11523, 11491, 11460, 11429,
        11398, 11367, 11336, 11305, 11275, 11245, 11215, 11185, 11155, 11125, 11096, 11067, 11038, 11009, 10980, 10951,
        10923, 10894, 10866, 10838, 10810, 10782, 10755, 10727, 10700, 10673, 10645, 10618, 10592, 10565, 10538, 10512,
        10486, 10460, 10434, 10408, 10382, 10356, 10331, 10305, 10280, 10255, 10230, 10205, 10180, 10156, 10131, 10107,
        10082, 10058, 10034, 10010,  9986,  9963,  9939,  9916,  9892,  9869,  9846,  9823,  9800,  9777,  9754,  9732,
         9709,  9687,  9664,  9642,  9620,  9598,  9576,  9554,  9533,  9511,  9489,  9468,  9447,  9425,  9404,  9383,
         9362,  9341,  9321,  9300,  9279,  9259,  9239,  9218,  9198,  9178,  9158,  9138,  9118,  9098,  9079,  9059,
         9039,  9020,  9001,  8981,  8962,  8943,  8924,  8905,  8886,  8867,  8849,  8830,  8812,  8793,  8775,  8756,
         8738,  8720,  8702,  8684,  8666,  8648,  8630,  8613,  8595,  8577,  8560,  8542,  8525,  8508,  8490,  8473,
         8456,  8439,  8422,  8405,  8389,  8372,  8355,  8339,  8322,  8306,  8289,  8273,  8257,  8240,  8224,  8208,
         8192,
    };
    return kDivLut[clamp32(f, 0, 256)];
}

static inline int64_t round2Signed(int64_t x, int shift) {
    if (shift <= 0)
        return x;
    if (x >= 0)
        return (x + (1LL << (shift - 1))) >> shift;
    return -(((-x) + (1LL << (shift - 1))) >> shift);
}

// AV1 Spec 7.11.3.6: setup_shear_params()
static bool setupShearParams(const int32_t wm[6], int16_t shear[4]) {
    shear[0] = shear[1] = shear[2] = shear[3] = 0;
    if (wm[2] <= 0)
        return false;
    const int32_t alpha = clamp32(wm[2] - (1 << 16), -32768, 32767);
    const int32_t beta = clamp32(wm[3], -32768, 32767);
    int16_t divShift = 0;
    const int32_t divFactor = resolveDivisor32(static_cast<uint32_t>(wm[2]), divShift);
    const int64_t v = static_cast<int64_t>(wm[4]) * 65536LL;
    const int64_t w = static_cast<int64_t>(wm[3]) * wm[4];
    const int32_t gamma = clamp32(static_cast<int32_t>(round2Signed(v * divFactor, divShift)), -32768, 32767);
    const int32_t delta =
        clamp32(static_cast<int32_t>(wm[5] - round2Signed(w * divFactor, divShift) - (1 << 16)), -32768, 32767);
    const int32_t aR = static_cast<int32_t>(round2Signed(alpha, 6)) * 64;
    const int32_t bR = static_cast<int32_t>(round2Signed(beta, 6)) * 64;
    const int32_t gR = static_cast<int32_t>(round2Signed(gamma, 6)) * 64;
    const int32_t dR = static_cast<int32_t>(round2Signed(delta, 6)) * 64;
    if (4 * (aR < 0 ? -aR : aR) + 7 * (bR < 0 ? -bR : bR) >= (1 << 16))
        return false;
    if (4 * (gR < 0 ? -gR : gR) + 4 * (dR < 0 ? -dR : dR) >= (1 << 16))
        return false;
    shear[0] = static_cast<int16_t>(aR);
    shear[1] = static_cast<int16_t>(bR);
    shear[2] = static_cast<int16_t>(gR);
    shear[3] = static_cast<int16_t>(dR);
    return true;
}

static void initDefaultLoopFilter(int8_t refDeltas[8], int8_t modeDeltas[2]) {
    refDeltas[0] = 1;
    refDeltas[1] = 0;
    refDeltas[2] = 0;
    refDeltas[3] = 0;
    refDeltas[4] = -1;
    refDeltas[5] = 0;
    refDeltas[6] = -1;
    refDeltas[7] = -1;
    modeDeltas[0] = 0;
    modeDeltas[1] = 0;
}

static void initDefaultGlobalMotion(uint8_t gmType[7], int32_t gmParams[7][6], int16_t gmShear[7][4]) {
    for (unsigned r = 0; r < 7; ++r) {
        gmType[r] = kNVAV1GmIdentity;
        gmParams[r][0] = 0;
        gmParams[r][1] = 0;
        gmParams[r][2] = 1 << 16;
        gmParams[r][3] = 0;
        gmParams[r][4] = 0;
        gmParams[r][5] = 1 << 16;
        if (gmShear) {
            gmShear[r][0] = gmShear[r][1] = gmShear[r][2] = gmShear[r][3] = 0;
        }
    }
}

static uint32_t getQIndex(const NVAV1Frame &f, unsigned segId) {
    if (f.segEnabled && f.segFeatureEnabled[segId][0]) {
        const int32_t q = static_cast<int32_t>(f.baseQIdx) + f.segFeatureData[segId][0];
        return static_cast<uint32_t>(clamp32(q, 0, 255));
    }
    return f.baseQIdx;
}

static void parseSuperresAndFrameSize(NVAV1Bits &r, const NVAV1SeqHeader &seq, NVAV1Frame &f, bool sizeFromRef) {
    if (!sizeFromRef) {
        if (f.frameSizeOverride) {
            f.width = r.read(seq.frameWidthBits) + 1;
            f.height = r.read(seq.frameHeightBits) + 1;
        } else {
            f.width = seq.maxWidth;
            f.height = seq.maxHeight;
        }
    }
    f.upscaledWidth = f.width;
    f.useSuperres = seq.enableSuperres ? static_cast<uint8_t>(r.bit()) : 0;
    if (f.useSuperres) {
        f.superresDenom = static_cast<uint8_t>(r.read(3) + 9);
        const uint32_t minW = f.upscaledWidth < 16U ? f.upscaledWidth : 16U;
        f.width = (f.upscaledWidth * 8U + (f.superresDenom / 2U)) / f.superresDenom;
        if (f.width < minW)
            f.width = minW;
    } else {
        f.superresDenom = 8;
    }
}

static void parseRenderSize(NVAV1Bits &r, NVAV1Frame &f) {
    if (r.bit()) {
        f.renderWidth = r.read(16) + 1;
        f.renderHeight = r.read(16) + 1;
    } else {
        f.renderWidth = f.upscaledWidth;
        f.renderHeight = f.height;
    }
}

// AV1 Spec 7.8: set_frame_refs()
static bool setFrameRefs(const NVAV1SeqHeader &seq, const NVAV1RefSlot refs[kNVAV1Refs], NVAV1Frame &f, uint8_t lastIdx, uint8_t goldIdx) {
    int8_t refIdx[7];
    for (int i = 0; i < 7; ++i)
        refIdx[i] = -1;
    bool used[kNVAV1Refs] {};
    refIdx[0] = static_cast<int8_t>(lastIdx); // LAST
    refIdx[3] = static_cast<int8_t>(goldIdx); // GOLDEN
    used[lastIdx] = true;
    used[goldIdx] = true;

    const int32_t curHint = f.orderHint;
    int32_t shifted[kNVAV1Refs];
    const int32_t curShifted = 1 << (seq.orderHintBits - 1);
    for (unsigned i = 0; i < kNVAV1Refs; ++i) {
        shifted[i] = curShifted + relativeDist(seq, refs[i].orderHint, curHint);
    }

    auto findLatestBackward = [&]() -> int {
        int ref = -1;
        int32_t latest = 0;
        for (unsigned i = 0; i < kNVAV1Refs; ++i) {
            if (!used[i] && shifted[i] >= curShifted && (ref < 0 || shifted[i] >= latest)) {
                ref = static_cast<int>(i);
                latest = shifted[i];
            }
        }
        return ref;
    };
    auto findEarliestBackward = [&]() -> int {
        int ref = -1;
        int32_t earliest = 0;
        for (unsigned i = 0; i < kNVAV1Refs; ++i) {
            if (!used[i] && shifted[i] >= curShifted && (ref < 0 || shifted[i] < earliest)) {
                ref = static_cast<int>(i);
                earliest = shifted[i];
            }
        }
        return ref;
    };
    auto findLatestForward = [&]() -> int {
        int ref = -1;
        int32_t latest = 0;
        for (unsigned i = 0; i < kNVAV1Refs; ++i) {
            if (!used[i] && shifted[i] < curShifted && (ref < 0 || shifted[i] >= latest)) {
                ref = static_cast<int>(i);
                latest = shifted[i];
            }
        }
        return ref;
    };

    int r = findLatestBackward();
    if (r >= 0) {
        refIdx[6] = static_cast<int8_t>(r); // ALTREF
        used[r] = true;
    }
    r = findEarliestBackward();
    if (r >= 0) {
        refIdx[4] = static_cast<int8_t>(r); // BWDREF
        used[r] = true;
    }
    r = findEarliestBackward();
    if (r >= 0) {
        refIdx[5] = static_cast<int8_t>(r); // ALTREF2
        used[r] = true;
    }
    static constexpr int kOrder[7] {1, 2, 3, 4, 5, 6, 0}; // LAST2, LAST3, GOLDEN, BWDREF, ALTREF2, ALTREF, LAST
    for (int idx : kOrder) {
        if (refIdx[idx] < 0) {
            r = findLatestForward();
            if (r >= 0) {
                refIdx[idx] = static_cast<int8_t>(r);
                used[r] = true;
            }
        }
    }
    int earliestAny = 0;
    for (unsigned i = 1; i < kNVAV1Refs; ++i)
        if (shifted[i] < shifted[earliestAny])
            earliestAny = static_cast<int>(i);
    for (int i = 0; i < 7; ++i)
        f.refFrameIdx[i] = static_cast<uint8_t>(refIdx[i] < 0 ? earliestAny : refIdx[i]);
    return true;
}

static bool parseFilmGrain(NVAV1Bits &r, const NVAV1SeqHeader &seq, const NVAV1RefSlot refs[kNVAV1Refs], NVAV1Frame &f) {
    auto &fg = f.filmGrain;
    memset(&fg, 0, sizeof(fg));
    if (!seq.filmGrainParamsPresent || (!f.showFrame && !f.showableFrame))
        return true;
    fg.applyGrain = static_cast<uint8_t>(r.bit());
    if (!fg.applyGrain)
        return r.ok();
    fg.grainSeed = static_cast<uint16_t>(r.read(16));
    fg.updateGrain = (f.frameType == kNVAV1InterFrame) ? static_cast<uint8_t>(r.bit()) : 1;
    if (!fg.updateGrain) {
        const uint32_t refIdx = r.read(3);
        if (!r.ok() || refIdx >= kNVAV1Refs || !refs[refIdx].valid)
            return false;
        const uint16_t seed = fg.grainSeed;
        fg = refs[refIdx].filmGrain;
        fg.grainSeed = seed;
        fg.applyGrain = 1;
        fg.updateGrain = 0;
        return true;
    }
    fg.numYPoints = static_cast<uint8_t>(r.read(4));
    if (fg.numYPoints > 14)
        return false;
    for (unsigned i = 0; i < fg.numYPoints; ++i) {
        fg.pointYValue[i] = static_cast<uint8_t>(r.read(8));
        fg.pointYScaling[i] = static_cast<uint8_t>(r.read(8));
    }
    fg.chromaScalingFromLuma = seq.monoChrome ? 0 : static_cast<uint8_t>(r.bit());
    if (seq.monoChrome || fg.chromaScalingFromLuma ||
        (seq.subsamplingX == 1 && seq.subsamplingY == 1 && fg.numYPoints == 0)) {
        fg.numCbPoints = 0;
        fg.numCrPoints = 0;
    } else {
        fg.numCbPoints = static_cast<uint8_t>(r.read(4));
        if (fg.numCbPoints > 10)
            return false;
        for (unsigned i = 0; i < fg.numCbPoints; ++i) {
            fg.pointCbValue[i] = static_cast<uint8_t>(r.read(8));
            fg.pointCbScaling[i] = static_cast<uint8_t>(r.read(8));
        }
        fg.numCrPoints = static_cast<uint8_t>(r.read(4));
        if (fg.numCrPoints > 10)
            return false;
        for (unsigned i = 0; i < fg.numCrPoints; ++i) {
            fg.pointCrValue[i] = static_cast<uint8_t>(r.read(8));
            fg.pointCrScaling[i] = static_cast<uint8_t>(r.read(8));
        }
    }
    fg.grainScalingMinus8 = static_cast<uint8_t>(r.read(2));
    fg.arCoeffLag = static_cast<uint8_t>(r.read(2));
    const unsigned numPosLuma = 2U * fg.arCoeffLag * (fg.arCoeffLag + 1U);
    const unsigned numPosChroma = fg.numYPoints ? numPosLuma + 1U : numPosLuma;
    if (fg.numYPoints) {
        for (unsigned i = 0; i < numPosLuma; ++i)
            fg.arCoeffsY[i] = static_cast<int8_t>(static_cast<int32_t>(r.read(8)) - 128);
    }
    if (fg.chromaScalingFromLuma || fg.numCbPoints) {
        for (unsigned i = 0; i < numPosChroma; ++i)
            fg.arCoeffsCb[i] = static_cast<int8_t>(static_cast<int32_t>(r.read(8)) - 128);
    }
    if (fg.chromaScalingFromLuma || fg.numCrPoints) {
        for (unsigned i = 0; i < numPosChroma; ++i)
            fg.arCoeffsCr[i] = static_cast<int8_t>(static_cast<int32_t>(r.read(8)) - 128);
    }
    fg.arCoeffShiftMinus6 = static_cast<uint8_t>(r.read(2));
    fg.grainScaleShift = static_cast<uint8_t>(r.read(2));
    if (fg.numCbPoints) {
        fg.cbMult = static_cast<uint8_t>(r.read(8));
        fg.cbLumaMult = static_cast<uint8_t>(r.read(8));
        fg.cbOffset = static_cast<uint16_t>(r.read(9));
    }
    if (fg.numCrPoints) {
        fg.crMult = static_cast<uint8_t>(r.read(8));
        fg.crLumaMult = static_cast<uint8_t>(r.read(8));
        fg.crOffset = static_cast<uint16_t>(r.read(9));
    }
    fg.overlapFlag = static_cast<uint8_t>(r.bit());
    fg.clipToRestrictedRange = static_cast<uint8_t>(r.bit());
    return r.ok();
}

} // namespace

void NVAV1Tracker::reset() {
    memset(&st, 0, sizeof(st));
    for (auto &ref : st.refs)
        ref.surfaceSlot = -1;
}

static bool parseSequenceHeaderPayload(const uint8_t *buf, size_t n, NVAV1SeqHeader &out) {
    NVAV1Bits r(buf, n);
    NVAV1SeqHeader s {};
    s.profile = static_cast<uint8_t>(r.read(3));
    if (s.profile != 0)
        return false;
    s.stillPicture = static_cast<uint8_t>(r.bit());
    s.reducedStillPicture = static_cast<uint8_t>(r.bit());
    if (s.reducedStillPicture && !s.stillPicture)
        return false;

    if (s.reducedStillPicture) {
        s.operatingPointsCnt = 1;
        r.read(5); // seq_level_idx[0]
    } else {
        s.timingInfoPresent = static_cast<uint8_t>(r.bit());
        if (s.timingInfoPresent) {
            r.read(32); // num_units_in_display_tick
            r.read(32); // time_scale
            s.equalPictureInterval = static_cast<uint8_t>(r.bit());
            if (s.equalPictureInterval)
                r.uvlc();
            s.decoderModelPresent = static_cast<uint8_t>(r.bit());
            if (s.decoderModelPresent) {
                s.bufferDelayLenMinus1 = static_cast<uint8_t>(r.read(5));
                r.read(32); // num_units_in_decoding_tick
                s.bufferRemovalTimeLenMinus1 = static_cast<uint8_t>(r.read(5));
                s.framePresentationTimeLenMinus1 = static_cast<uint8_t>(r.read(5));
            }
        }
        const unsigned initialDisplayDelayPresent = r.bit();
        s.operatingPointsCnt = static_cast<uint8_t>(r.read(5) + 1);
        for (unsigned i = 0; i < s.operatingPointsCnt; ++i) {
            r.read(12); // operating_point_idc
            const uint32_t level = r.read(5);
            if (level > 7)
                r.bit(); // seq_tier
            if (s.decoderModelPresent) {
                s.opDecoderModelPresent[i] = static_cast<uint8_t>(r.bit());
                if (s.opDecoderModelPresent[i]) {
                    const unsigned delayBits = s.bufferDelayLenMinus1 + 1U;
                    r.read(delayBits);
                    r.read(delayBits);
                    r.bit(); // low_delay_mode_flag
                }
            }
            if (initialDisplayDelayPresent && r.bit())
                r.read(4);
        }
    }

    s.frameWidthBits = static_cast<uint8_t>(r.read(4) + 1);
    s.frameHeightBits = static_cast<uint8_t>(r.read(4) + 1);
    s.maxWidth = r.read(s.frameWidthBits) + 1;
    s.maxHeight = r.read(s.frameHeightBits) + 1;
    if (!s.maxWidth || !s.maxHeight || s.maxWidth > kNVAV1MaxDimension || s.maxHeight > kNVAV1MaxDimension)
        return false;

    if (!s.reducedStillPicture) {
        s.frameIdNumbersPresent = static_cast<uint8_t>(r.bit());
        if (s.frameIdNumbersPresent) {
            s.deltaFrameIdLenMinus2 = static_cast<uint8_t>(r.read(4));
            s.additionalFrameIdLenMinus1 = static_cast<uint8_t>(r.read(3));
        }
    }

    s.use128x128Sb = static_cast<uint8_t>(r.bit());
    s.enableFilterIntra = static_cast<uint8_t>(r.bit());
    s.enableIntraEdgeFilter = static_cast<uint8_t>(r.bit());

    if (s.reducedStillPicture) {
        s.seqForceScreenContentTools = 2;
        s.seqForceIntegerMv = 2;
    } else {
        s.enableInterintraCompound = static_cast<uint8_t>(r.bit());
        s.enableMaskedCompound = static_cast<uint8_t>(r.bit());
        s.enableWarpedMotion = static_cast<uint8_t>(r.bit());
        s.enableDualFilter = static_cast<uint8_t>(r.bit());
        s.enableOrderHint = static_cast<uint8_t>(r.bit());
        if (s.enableOrderHint) {
            s.enableJntComp = static_cast<uint8_t>(r.bit());
            s.enableRefFrameMvs = static_cast<uint8_t>(r.bit());
        }
        s.seqForceScreenContentTools = r.bit() ? 2 : static_cast<uint8_t>(r.bit());
        if (s.seqForceScreenContentTools > 0)
            s.seqForceIntegerMv = r.bit() ? 2 : static_cast<uint8_t>(r.bit());
        else
            s.seqForceIntegerMv = 2;
        if (s.enableOrderHint)
            s.orderHintBits = static_cast<uint8_t>(r.read(3) + 1);
    }

    s.enableSuperres = static_cast<uint8_t>(r.bit());
    s.enableCdef = static_cast<uint8_t>(r.bit());
    s.enableRestoration = static_cast<uint8_t>(r.bit());

    // color_config()
    const unsigned highBitDepth = r.bit();
    s.bitDepth = highBitDepth ? 10 : 8;
    s.monoChrome = static_cast<uint8_t>(r.bit());
    if (s.monoChrome)
        return false; // 4:2:0 only
    if (r.bit()) {
        s.colorPrimaries = static_cast<uint8_t>(r.read(8));
        s.transferCharacteristics = static_cast<uint8_t>(r.read(8));
        s.matrixCoefficients = static_cast<uint8_t>(r.read(8));
    } else {
        s.colorPrimaries = 2;
        s.transferCharacteristics = 2;
        s.matrixCoefficients = 2;
    }
    if (s.colorPrimaries == 1 && s.transferCharacteristics == 13 && s.matrixCoefficients == 0)
        return false; // sRGB 4:4:4 not supported on Profile 0 NV12/P010
    s.colorRange = static_cast<uint8_t>(r.bit());
    s.subsamplingX = 1;
    s.subsamplingY = 1;
    s.chromaSamplePosition = static_cast<uint8_t>(r.read(2));
    s.separateUvDeltaQ = static_cast<uint8_t>(r.bit());
    s.filmGrainParamsPresent = static_cast<uint8_t>(r.bit());

    if (!r.ok())
        return false;
    s.valid = 1;
    out = s;
    return true;
}

bool NVAV1Tracker::parseSequenceHeader(const uint8_t *buf, size_t n) {
    return parseSequenceHeaderPayload(buf, n, st.seq);
}

bool NVAV1Tracker::parseFrameHeader(const uint8_t *buf, size_t n, NVAV1Frame &f, size_t &headerBytes) {
    memset(&f, 0, sizeof(f));
    headerBytes = 0;
    if (!st.seq.valid)
        return false;
    const auto &seq = st.seq;
    NVAV1Bits r(buf, n);
    const unsigned idLen = seq.frameIdNumbersPresent
                               ? static_cast<unsigned>(seq.additionalFrameIdLenMinus1 + seq.deltaFrameIdLenMinus2 + 3U)
                               : 0U;

    if (seq.reducedStillPicture) {
        f.frameType = kNVAV1KeyFrame;
        f.frameIsIntra = 1;
        f.showFrame = 1;
        f.showableFrame = 0;
        f.errorResilientMode = 1;
    } else {
        f.showExistingFrame = static_cast<uint8_t>(r.bit());
        if (f.showExistingFrame) {
            f.frameToShowMapIdx = static_cast<uint8_t>(r.read(3));
            if (seq.decoderModelPresent && !seq.equalPictureInterval)
                r.read(seq.framePresentationTimeLenMinus1 + 1U);
            if (seq.frameIdNumbersPresent)
                r.read(idLen);
            if (!r.ok())
                return false;
            r.byteAlign();
            headerBytes = r.position() >> 3;
            return true;
        }
        f.frameType = static_cast<uint8_t>(r.read(2));
        f.frameIsIntra = (f.frameType == kNVAV1KeyFrame || f.frameType == kNVAV1IntraOnlyFrame) ? 1 : 0;
        f.showFrame = static_cast<uint8_t>(r.bit());
        if (f.showFrame && seq.decoderModelPresent && !seq.equalPictureInterval)
            r.read(seq.framePresentationTimeLenMinus1 + 1U);
        if (f.showFrame)
            f.showableFrame = (f.frameType != kNVAV1KeyFrame) ? 1 : 0;
        else
            f.showableFrame = static_cast<uint8_t>(r.bit());
        if (f.frameType == kNVAV1SwitchFrame || (f.frameType == kNVAV1KeyFrame && f.showFrame))
            f.errorResilientMode = 1;
        else
            f.errorResilientMode = static_cast<uint8_t>(r.bit());
    }

    if (!st.started && !f.frameIsIntra)
        return false;

    f.disableCdfUpdate = static_cast<uint8_t>(r.bit());
    if (seq.seqForceScreenContentTools == 2)
        f.allowScreenContentTools = static_cast<uint8_t>(r.bit());
    else
        f.allowScreenContentTools = seq.seqForceScreenContentTools;

    if (f.allowScreenContentTools) {
        if (seq.seqForceIntegerMv == 2)
            f.forceIntegerMv = static_cast<uint8_t>(r.bit());
        else
            f.forceIntegerMv = seq.seqForceIntegerMv;
    } else {
        f.forceIntegerMv = 0;
    }
    if (f.frameIsIntra)
        f.forceIntegerMv = 1;

    if (seq.frameIdNumbersPresent)
        r.read(idLen);

    if (f.frameType == kNVAV1SwitchFrame)
        f.frameSizeOverride = 1;
    else if (seq.reducedStillPicture)
        f.frameSizeOverride = 0;
    else
        f.frameSizeOverride = static_cast<uint8_t>(r.bit());

    f.orderHint = seq.orderHintBits ? static_cast<uint8_t>(r.read(seq.orderHintBits)) : 0;

    if (f.frameIsIntra || f.errorResilientMode)
        f.primaryRefFrame = 7; // PRIMARY_REF_NONE
    else
        f.primaryRefFrame = static_cast<uint8_t>(r.read(3));

    if (seq.decoderModelPresent) {
        if (r.bit()) { // buffer_removal_time_present_flag
            for (unsigned op = 0; op < seq.operatingPointsCnt; ++op) {
                if (seq.opDecoderModelPresent[op])
                    r.read(seq.bufferRemovalTimeLenMinus1 + 1U);
            }
        }
    }

    if (f.frameType == kNVAV1SwitchFrame || (f.frameType == kNVAV1KeyFrame && f.showFrame))
        f.refreshFrameFlags = 0xFF;
    else
        f.refreshFrameFlags = static_cast<uint8_t>(r.read(8));

    if ((!f.frameIsIntra || f.refreshFrameFlags != 0xFF) && f.errorResilientMode && seq.enableOrderHint) {
        for (unsigned i = 0; i < kNVAV1Refs; ++i)
            f.refOrderHint[i] = static_cast<uint8_t>(r.read(seq.orderHintBits));
    } else {
        for (unsigned i = 0; i < kNVAV1Refs; ++i)
            f.refOrderHint[i] = st.refs[i].orderHint;
    }

    if (f.frameIsIntra) {
        parseSuperresAndFrameSize(r, seq, f, false);
        parseRenderSize(r, f);
        if (f.allowScreenContentTools && f.upscaledWidth == f.width)
            f.allowIntrabc = static_cast<uint8_t>(r.bit());
    } else {
        const unsigned shortSig = seq.enableOrderHint ? r.bit() : 0U;
        if (shortSig) {
            const uint8_t lastIdx = static_cast<uint8_t>(r.read(3));
            const uint8_t goldIdx = static_cast<uint8_t>(r.read(3));
            if (!r.ok())
                return false;
            setFrameRefs(seq, st.refs, f, lastIdx, goldIdx);
            // delta_frame_id_minus_1 is coded for every reference, with or without short signaling.
            if (seq.frameIdNumbersPresent)
                r.skipBits(7U * (seq.deltaFrameIdLenMinus2 + 2U));
        } else {
            for (unsigned i = 0; i < 7; ++i) {
                f.refFrameIdx[i] = static_cast<uint8_t>(r.read(3));
                if (seq.frameIdNumbersPresent)
                    r.read(seq.deltaFrameIdLenMinus2 + 2U);
            }
        }

        if (f.frameSizeOverride && !f.errorResilientMode) {
            bool foundRef = false;
            for (unsigned i = 0; i < 7; ++i) {
                if (r.bit()) {
                    const uint8_t rIdx = f.refFrameIdx[i];
                    if (!st.refs[rIdx].valid)
                        return false;
                    f.width = st.refs[rIdx].upscaledWidth;
                    f.height = st.refs[rIdx].height;
                    f.renderWidth = f.width;
                    f.renderHeight = f.height;
                    foundRef = true;
                    break;
                }
            }
            parseSuperresAndFrameSize(r, seq, f, foundRef);
            if (!foundRef)
                parseRenderSize(r, f);
        } else {
            parseSuperresAndFrameSize(r, seq, f, false);
            parseRenderSize(r, f);
        }

        f.allowHighPrecisionMv = f.forceIntegerMv ? 0 : static_cast<uint8_t>(r.bit());
        if (r.bit())
            f.interpFilter = 4; // SWITCHABLE
        else
            f.interpFilter = static_cast<uint8_t>(r.read(2));
        f.isMotionModeSwitchable = static_cast<uint8_t>(r.bit());
        f.useRefFrameMvs = (f.errorResilientMode || !seq.enableRefFrameMvs) ? 0 : static_cast<uint8_t>(r.bit());
    }

    if (seq.reducedStillPicture || f.disableCdfUpdate)
        f.disableFrameEndUpdateCdf = 1;
    else
        f.disableFrameEndUpdateCdf = static_cast<uint8_t>(r.bit());

    if (!r.ok() || !f.width || !f.height || f.width > kNVAV1MaxDimension || f.height > kNVAV1MaxDimension ||
        f.upscaledWidth > kNVAV1MaxDimension)
        return false;

    // 5.9.15 tile_info()
    const uint32_t miCols = 2U * ((f.width + 7U) >> 3);
    const uint32_t miRows = 2U * ((f.height + 7U) >> 3);
    const uint32_t sbCols = seq.use128x128Sb ? ((miCols + 31U) >> 5) : ((miCols + 15U) >> 4);
    const uint32_t sbRows = seq.use128x128Sb ? ((miRows + 31U) >> 5) : ((miRows + 15U) >> 4);
    const uint32_t sbShift = seq.use128x128Sb ? 5U : 4U;
    const uint32_t sbSize = sbShift + 2U;
    const uint32_t maxTileWidthSb = 4096U >> sbSize;
    const uint32_t maxTileAreaSb = (4096U * 2304U) >> (2U * sbSize);
    const uint32_t minLog2Cols = tileLog2(maxTileWidthSb, sbCols);
    const uint32_t maxLog2Cols = tileLog2(1U, sbCols < kNVAV1MaxTileCols ? sbCols : kNVAV1MaxTileCols);
    const uint32_t maxLog2Rows = tileLog2(1U, sbRows < kNVAV1MaxTileRows ? sbRows : kNVAV1MaxTileRows);
    const uint32_t areaLog2 = tileLog2(maxTileAreaSb, sbRows * sbCols);
    const uint32_t minLog2Tiles = minLog2Cols > areaLog2 ? minLog2Cols : areaLog2;

    f.uniformTileSpacing = static_cast<uint8_t>(r.bit());
    if (f.uniformTileSpacing) { // uniform_tile_spacing_flag
        uint32_t colsLog2 = minLog2Cols;
        while (colsLog2 < maxLog2Cols && r.bit())
            ++colsLog2;
        const uint32_t tileWidthSb = (sbCols + (1U << colsLog2) - 1U) >> colsLog2;
        uint32_t cols = 0;
        for (uint32_t start = 0; start < sbCols; start += tileWidthSb) {
            if (cols >= kNVAV1MaxTileCols)
                return false;
            const uint32_t rem = sbCols - start;
            f.tileColWidthSb[cols++] = static_cast<uint16_t>(rem < tileWidthSb ? rem : tileWidthSb);
        }
        f.tileCols = static_cast<uint8_t>(cols);
        f.tileColsLog2 = static_cast<uint8_t>(colsLog2);

        const uint32_t minLog2Rows = minLog2Tiles > colsLog2 ? (minLog2Tiles - colsLog2) : 0U;
        uint32_t rowsLog2 = minLog2Rows;
        while (rowsLog2 < maxLog2Rows && r.bit())
            ++rowsLog2;
        const uint32_t tileHeightSb = (sbRows + (1U << rowsLog2) - 1U) >> rowsLog2;
        uint32_t rows = 0;
        for (uint32_t start = 0; start < sbRows; start += tileHeightSb) {
            if (rows >= kNVAV1MaxTileRows)
                return false;
            const uint32_t rem = sbRows - start;
            f.tileRowHeightSb[rows++] = static_cast<uint16_t>(rem < tileHeightSb ? rem : tileHeightSb);
        }
        f.tileRows = static_cast<uint8_t>(rows);
        f.tileRowsLog2 = static_cast<uint8_t>(rowsLog2);
    } else {
        uint32_t widest = 1;
        uint32_t start = 0;
        uint32_t cols = 0;
        while (start < sbCols) {
            if (cols >= kNVAV1MaxTileCols)
                return false;
            const uint32_t maxW = (sbCols - start) < maxTileWidthSb ? (sbCols - start) : maxTileWidthSb;
            const uint32_t wSb = r.ns(maxW) + 1U;
            f.tileColWidthSb[cols++] = static_cast<uint16_t>(wSb);
            if (wSb > widest)
                widest = wSb;
            start += wSb;
        }
        f.tileCols = static_cast<uint8_t>(cols);
        f.tileColsLog2 = static_cast<uint8_t>(tileLog2(1U, cols));

        // AV1 spec tile_info(): the row limit derives from this frame's own SB area, not from MAX_TILE_AREA.
        const uint32_t frameAreaSb =
            minLog2Tiles > 0 ? ((sbRows * sbCols) >> (minLog2Tiles + 1U)) : (sbRows * sbCols);
        const uint32_t maxTileHeightSb = (frameAreaSb / widest) < 1U ? 1U : (frameAreaSb / widest);
        start = 0;
        uint32_t rows = 0;
        while (start < sbRows) {
            if (rows >= kNVAV1MaxTileRows)
                return false;
            const uint32_t maxH = (sbRows - start) < maxTileHeightSb ? (sbRows - start) : maxTileHeightSb;
            const uint32_t hSb = r.ns(maxH) + 1U;
            f.tileRowHeightSb[rows++] = static_cast<uint16_t>(hSb);
            start += hSb;
        }
        f.tileRows = static_cast<uint8_t>(rows);
        f.tileRowsLog2 = static_cast<uint8_t>(tileLog2(1U, rows));
    }

    const uint32_t numTiles = static_cast<uint32_t>(f.tileCols) * f.tileRows;
    if (!numTiles || numTiles > kNVAV1MaxTiles)
        return false;
    f.tileCount = static_cast<uint16_t>(numTiles);

    if (f.tileColsLog2 > 0 || f.tileRowsLog2 > 0) {
        f.contextUpdateTileId = static_cast<uint16_t>(r.read(f.tileRowsLog2 + f.tileColsLog2));
        if (f.contextUpdateTileId >= numTiles)
            return false;
        f.tileSizeBytes = static_cast<uint8_t>(r.read(2) + 1U);
    } else {
        f.contextUpdateTileId = 0;
        f.tileSizeBytes = 0;
    }

    // 5.9.12 quantization_params()
    f.baseQIdx = static_cast<uint8_t>(r.read(8));
    f.deltaQYDc = readDeltaQ(r);
    const unsigned diffUvDelta = seq.separateUvDeltaQ ? r.bit() : 0U;
    f.deltaQUDc = readDeltaQ(r);
    f.deltaQUAc = readDeltaQ(r);
    if (diffUvDelta) {
        f.deltaQVDc = readDeltaQ(r);
        f.deltaQVAc = readDeltaQ(r);
    } else {
        f.deltaQVDc = f.deltaQUDc;
        f.deltaQVAc = f.deltaQUAc;
    }
    f.usingQmatrix = static_cast<uint8_t>(r.bit());
    if (f.usingQmatrix) {
        f.qmY = static_cast<uint8_t>(r.read(4));
        f.qmU = static_cast<uint8_t>(r.read(4));
        f.qmV = seq.separateUvDeltaQ ? static_cast<uint8_t>(r.read(4)) : f.qmU;
    } else {
        f.qmY = f.qmU = f.qmV = 15;
    }

    // 5.9.14 segmentation_params()
    f.segEnabled = static_cast<uint8_t>(r.bit());
    if (f.segEnabled) {
        if (f.primaryRefFrame == 7) {
            f.segUpdateMap = 1;
            f.segTemporalUpdate = 0;
            f.segUpdateData = 1;
        } else {
            f.segUpdateMap = static_cast<uint8_t>(r.bit());
            if (f.segUpdateMap)
                f.segTemporalUpdate = static_cast<uint8_t>(r.bit());
            f.segUpdateData = static_cast<uint8_t>(r.bit());
        }
        if (f.segUpdateData) {
            static constexpr uint8_t kSegBits[8] {8, 6, 6, 6, 6, 3, 0, 0};
            static constexpr uint8_t kSegSigned[8] {1, 1, 1, 1, 1, 0, 0, 0};
            static constexpr int16_t kSegMax[8] {255, 63, 63, 63, 63, 7, 0, 0};
            f.lastActiveSegId = 0;
            f.segIdPreSkip = 0;
            for (unsigned i = 0; i < 8; ++i) {
                for (unsigned j = 0; j < 8; ++j) {
                    const uint8_t en = static_cast<uint8_t>(r.bit());
                    f.segFeatureEnabled[i][j] = en;
                    int16_t val = 0;
                    if (en) {
                        f.lastActiveSegId = static_cast<uint8_t>(i);
                        if (j >= 5) // SEG_LVL_REF_FRAME / SKIP / GLOBALMV
                            f.segIdPreSkip = 1;
                        if (kSegBits[j]) {
                            int32_t raw = kSegSigned[j] ? r.su(kSegBits[j] + 1U) : static_cast<int32_t>(r.read(kSegBits[j]));
                            val = static_cast<int16_t>(clamp32(raw, kSegSigned[j] ? -kSegMax[j] : 0, kSegMax[j]));
                        } else {
                            val = 1;
                        }
                    }
                    f.segFeatureData[i][j] = val;
                }
            }
        } else if (f.primaryRefFrame < 7) {
            const uint8_t pIdx = f.refFrameIdx[f.primaryRefFrame];
            if (!st.refs[pIdx].valid)
                return false;
            memcpy(f.segFeatureEnabled, st.refs[pIdx].segFeatureEnabled, sizeof(f.segFeatureEnabled));
            memcpy(f.segFeatureData, st.refs[pIdx].segFeatureData, sizeof(f.segFeatureData));
            f.lastActiveSegId = st.refs[pIdx].lastActiveSegId;
            f.segIdPreSkip = st.refs[pIdx].segIdPreSkip;
        }
    }

    // 5.9.17 delta_q_params() & 5.9.18 delta_lf_params()
    if (f.baseQIdx > 0)
        f.deltaQPresent = static_cast<uint8_t>(r.bit());
    if (f.deltaQPresent)
        f.deltaQRes = static_cast<uint8_t>(r.read(2));
    if (f.deltaQPresent && !f.allowIntrabc) {
        f.deltaLfPresent = static_cast<uint8_t>(r.bit());
        if (f.deltaLfPresent) {
            f.deltaLfRes = static_cast<uint8_t>(r.read(2));
            f.deltaLfMulti = static_cast<uint8_t>(r.bit());
        }
    }

    // CodedLossless / AllLossless
    bool allSegLossless = true;
    for (unsigned i = 0; i < 8; ++i) {
        const uint32_t qi = getQIndex(f, i);
        if (qi != 0 || f.deltaQYDc != 0 || f.deltaQUAc != 0 || f.deltaQUDc != 0 || f.deltaQVAc != 0 || f.deltaQVDc != 0)
            allSegLossless = false;
    }
    f.codedLossless = allSegLossless ? 1 : 0;
    f.allLossless = (f.codedLossless && f.width == f.upscaledWidth) ? 1 : 0;

    // 5.9.11 loop_filter_params()
    // Lossless and intra block copy frames restore the default deltas, which later frames inherit.
    if (f.primaryRefFrame == 7 || f.codedLossless || f.allowIntrabc) {
        initDefaultLoopFilter(f.lfRefDeltas, f.lfModeDeltas);
    } else {
        const uint8_t pIdx = f.refFrameIdx[f.primaryRefFrame];
        if (!st.refs[pIdx].valid)
            return false;
        memcpy(f.lfRefDeltas, st.refs[pIdx].lfRefDeltas, sizeof(f.lfRefDeltas));
        memcpy(f.lfModeDeltas, st.refs[pIdx].lfModeDeltas, sizeof(f.lfModeDeltas));
    }
    if (!f.codedLossless && !f.allowIntrabc) {
        f.lfLevel[0] = static_cast<uint8_t>(r.read(6));
        f.lfLevel[1] = static_cast<uint8_t>(r.read(6));
        if (f.lfLevel[0] || f.lfLevel[1]) {
            f.lfLevel[2] = static_cast<uint8_t>(r.read(6));
            f.lfLevel[3] = static_cast<uint8_t>(r.read(6));
        }
        f.lfSharpness = static_cast<uint8_t>(r.read(3));
        f.lfDeltaEnabled = static_cast<uint8_t>(r.bit());
        if (f.lfDeltaEnabled) {
            f.lfDeltaUpdate = static_cast<uint8_t>(r.bit());
            if (f.lfDeltaUpdate) {
                for (unsigned i = 0; i < 8; ++i)
                    if (r.bit())
                        f.lfRefDeltas[i] = static_cast<int8_t>(r.su(7));
                for (unsigned i = 0; i < 2; ++i)
                    if (r.bit())
                        f.lfModeDeltas[i] = static_cast<int8_t>(r.su(7));
            }
        }
    }

    // 5.9.19 cdef_params()
    if (!f.codedLossless && !f.allowIntrabc && seq.enableCdef) {
        f.cdefDampingMinus3 = static_cast<uint8_t>(r.read(2));
        f.cdefBits = static_cast<uint8_t>(r.read(2));
        const unsigned nCdef = 1U << f.cdefBits;
        for (unsigned i = 0; i < nCdef; ++i) {
            f.cdefYPri[i] = static_cast<uint8_t>(r.read(4));
            f.cdefYSec[i] = static_cast<uint8_t>(r.read(2));
            f.cdefUvPri[i] = static_cast<uint8_t>(r.read(4));
            f.cdefUvSec[i] = static_cast<uint8_t>(r.read(2));
        }
    }

    // 5.9.20 lr_params()
    if (!f.allLossless && !f.allowIntrabc && seq.enableRestoration) {
        static constexpr uint8_t kRemapLr[4] {0, 3, 1, 2}; // NONE, SWITCHABLE, WIENER, SGRPROJ
        bool usesLr = false;
        bool usesChromaLr = false;
        for (unsigned i = 0; i < 3; ++i) {
            f.lrType[i] = kRemapLr[r.read(2)];
            if (f.lrType[i] != 0) {
                usesLr = true;
                if (i > 0)
                    usesChromaLr = true;
            }
        }
        if (usesLr) {
            unsigned lrUnitShift = seq.use128x128Sb ? (r.bit() + 1U) : r.bit();
            if (!seq.use128x128Sb && lrUnitShift)
                lrUnitShift += r.bit();
            // Y unit size: 64 << lrUnitShift -> 0:32, 1:64, 2:128, 3:256 => 1 + lrUnitShift
            f.lrUnitSize[0] = static_cast<uint8_t>(1U + lrUnitShift);
            const unsigned uvShift = usesChromaLr ? r.bit() : 0U;
            f.lrUnitSize[1] = static_cast<uint8_t>((1U + lrUnitShift) - uvShift);
            f.lrUnitSize[2] = f.lrUnitSize[1];
        }
    }

    // 5.9.21 read_tx_mode()
    if (f.codedLossless)
        f.txMode = 0; // ONLY_4X4
    else
        f.txMode = r.bit() ? 2 : 1; // 2=SELECT, 1=LARGEST

    // 5.9.23 frame_reference_mode()
    f.referenceSelect = f.frameIsIntra ? 0 : static_cast<uint8_t>(r.bit());

    // 5.9.22 skip_mode_params()
    bool skipModeAllowed = false;
    if (!f.frameIsIntra && f.referenceSelect && seq.enableOrderHint) {
        int fwdIdx = -1, bwdIdx = -1, secondFwdIdx = -1;
        int32_t fwdHint = 0, bwdHint = 0, secondFwdHint = 0;
        for (unsigned i = 0; i < 7; ++i) {
            const int32_t refHint = st.refs[f.refFrameIdx[i]].orderHint;
            const int32_t dist = relativeDist(seq, refHint, f.orderHint);
            if (dist < 0) {
                if (fwdIdx < 0 || relativeDist(seq, refHint, fwdHint) > 0) {
                    secondFwdIdx = fwdIdx;
                    secondFwdHint = fwdHint;
                    fwdIdx = static_cast<int>(i);
                    fwdHint = refHint;
                } else if (relativeDist(seq, refHint, fwdHint) < 0 &&
                           (secondFwdIdx < 0 || relativeDist(seq, refHint, secondFwdHint) > 0)) {
                    // Duplicate order hints cannot enable skip mode. Reading an absent
                    // skip_mode_present bit would shift the rest of the frame header.
                    secondFwdIdx = static_cast<int>(i);
                    secondFwdHint = refHint;
                }
            } else if (dist > 0) {
                if (bwdIdx < 0 || relativeDist(seq, refHint, bwdHint) < 0) {
                    bwdIdx = static_cast<int>(i);
                    bwdHint = refHint;
                }
            }
        }
        if (fwdIdx >= 0 && bwdIdx >= 0) {
            skipModeAllowed = true;
            const int lo = fwdIdx < bwdIdx ? fwdIdx : bwdIdx;
            const int hi = fwdIdx < bwdIdx ? bwdIdx : fwdIdx;
            f.skipModeFrame[0] = static_cast<uint8_t>(lo + 1);
            f.skipModeFrame[1] = static_cast<uint8_t>(hi + 1);
        } else if (fwdIdx >= 0 && secondFwdIdx >= 0) {
            skipModeAllowed = true;
            const int lo = fwdIdx < secondFwdIdx ? fwdIdx : secondFwdIdx;
            const int hi = fwdIdx < secondFwdIdx ? secondFwdIdx : fwdIdx;
            f.skipModeFrame[0] = static_cast<uint8_t>(lo + 1);
            f.skipModeFrame[1] = static_cast<uint8_t>(hi + 1);
        }
    }
    f.skipModePresent = skipModeAllowed ? static_cast<uint8_t>(r.bit()) : 0;

    if (!f.frameIsIntra && !f.errorResilientMode && seq.enableWarpedMotion)
        f.allowWarpedMotion = static_cast<uint8_t>(r.bit());
    f.reducedTxSet = static_cast<uint8_t>(r.bit());

    // 5.9.24 global_motion_params()
    initDefaultGlobalMotion(f.gmType, f.gmParams, f.gmShear);
    memcpy(f.gmCoded, f.gmParams, sizeof(f.gmCoded));
    if (!f.frameIsIntra) {
        int32_t prevGm[7][6];
        if (f.primaryRefFrame == 7) {
            uint8_t dummyType[7];
            initDefaultGlobalMotion(dummyType, prevGm, nullptr);
        } else {
            const uint8_t pIdx = f.refFrameIdx[f.primaryRefFrame];
            memcpy(prevGm, st.refs[pIdx].gmParams, sizeof(prevGm));
        }
        for (unsigned ref = 0; ref < 7; ++ref) {
            uint8_t type = kNVAV1GmIdentity;
            if (r.bit()) { // is_global
                if (r.bit()) { // is_rot_zoom
                    type = kNVAV1GmRotZoom;
                } else {
                    type = r.bit() ? kNVAV1GmTranslation : kNVAV1GmAffine;
                }
            }
            f.gmType[ref] = type;
            if (type >= kNVAV1GmRotZoom) {
                f.gmParams[ref][2] = readGlobalParam(r, type, static_cast<uint8_t>(ref), 2, prevGm, f.allowHighPrecisionMv != 0);
                f.gmParams[ref][3] = readGlobalParam(r, type, static_cast<uint8_t>(ref), 3, prevGm, f.allowHighPrecisionMv != 0);
                if (type == kNVAV1GmAffine) {
                    f.gmParams[ref][4] = readGlobalParam(r, type, static_cast<uint8_t>(ref), 4, prevGm, f.allowHighPrecisionMv != 0);
                    f.gmParams[ref][5] = readGlobalParam(r, type, static_cast<uint8_t>(ref), 5, prevGm, f.allowHighPrecisionMv != 0);
                } else {
                    f.gmParams[ref][4] = -f.gmParams[ref][3];
                    f.gmParams[ref][5] = f.gmParams[ref][2];
                }
            }
            if (type >= kNVAV1GmTranslation) {
                f.gmParams[ref][0] = readGlobalParam(r, type, static_cast<uint8_t>(ref), 0, prevGm, f.allowHighPrecisionMv != 0);
                f.gmParams[ref][1] = readGlobalParam(r, type, static_cast<uint8_t>(ref), 1, prevGm, f.allowHighPrecisionMv != 0);
            }
            memcpy(f.gmCoded[ref], f.gmParams[ref], sizeof(f.gmCoded[ref]));
            if (type >= kNVAV1GmRotZoom) {
                if (!setupShearParams(f.gmParams[ref], f.gmShear[ref])) {
                    // NVDEC has no flag for a model that cannot be warped: hand it identity.
                    f.gmType[ref] = kNVAV1GmIdentity;
                    f.gmParams[ref][0] = 0;
                    f.gmParams[ref][1] = 0;
                    f.gmParams[ref][2] = 1 << 16;
                    f.gmParams[ref][3] = 0;
                    f.gmParams[ref][4] = 0;
                    f.gmParams[ref][5] = 1 << 16;
                    f.gmShear[ref][0] = f.gmShear[ref][1] = f.gmShear[ref][2] = f.gmShear[ref][3] = 0;
                }
            }
        }
    }

    // 5.9.30 film_grain_params()
    if (!parseFilmGrain(r, seq, st.refs, f) || !r.ok())
        return false;

    r.byteAlign();
    headerBytes = r.position() >> 3;
    return headerBytes <= n;
}

bool NVAV1Tracker::parseTileGroup(const uint8_t *buf, size_t n, bool hasFrameHeader, NVAV1Frame &f, uint8_t *tileOut, uint32_t tileCap, bool keepRaw, const uint8_t *streamBase) {
    if (!n || !f.tileCount)
        return false;
    NVAV1Bits r(buf, n);
    uint32_t tgStart = 0;
    uint32_t tgEnd = f.tileCount - 1U;
    uint32_t flag = 0;
    if (f.tileCount > 1)
        flag = r.bit();
    if (hasFrameHeader && flag)
        return false;
    if (flag) {
        const unsigned tileBits = f.tileColsLog2 + f.tileRowsLog2;
        tgStart = r.read(tileBits);
        tgEnd = r.read(tileBits);
        if (!r.ok() || tgStart > tgEnd || tgEnd >= f.tileCount)
            return false;
    }
    r.byteAlign();
    size_t pos = r.position() >> 3;
    if (!r.ok() || pos > n)
        return false;

    for (uint32_t tileNum = tgStart; tileNum <= tgEnd; ++tileNum) {
        const bool lastTile = (tileNum == tgEnd);
        uint32_t tSize = 0;
        if (lastTile) {
            if (pos > n)
                return false;
            tSize = static_cast<uint32_t>(n - pos);
        } else {
            if (!f.tileSizeBytes || pos + f.tileSizeBytes > n)
                return false;
            for (unsigned b = 0; b < f.tileSizeBytes; ++b)
                tSize |= static_cast<uint32_t>(buf[pos + b]) << (8U * b);
            tSize += 1U;
            pos += f.tileSizeBytes;
        }
        if (!tSize || pos + tSize > n)
            return false;
        if (keepRaw && streamBase) {
            f.tileStart[tileNum] = static_cast<uint32_t>((buf + pos) - streamBase);
            f.tileSize[tileNum] = tSize;
            f.totalTileBytes = static_cast<uint32_t>((buf + pos + tSize) - streamBase);
            pos += tSize;
        } else {
            if (f.totalTileBytes + tSize > tileCap)
                return false;
            f.tileStart[tileNum] = f.totalTileBytes;
            f.tileSize[tileNum] = tSize;
            memmove(tileOut + f.totalTileBytes, buf + pos, tSize);
            f.totalTileBytes += tSize;
            pos += tSize;
        }
    }
    return true;
}

bool NVAV1Tracker::planFrame(const NVAV1Frame &f, const NVAV1Admit &session, NVAV1Plan &plan) const {
    memset(&plan, 0, sizeof(plan));
    if (f.showExistingFrame) {
        if (f.frameToShowMapIdx >= kNVAV1Refs || !st.refs[f.frameToShowMapIdx].valid)
            return false;
        const auto &ref = st.refs[f.frameToShowMapIdx];
        plan.showExisting = 1;
        plan.slot = static_cast<uint8_t>(ref.surfaceSlot);
        plan.outputSlot = plan.slot;
        plan.outputWidth = ref.upscaledWidth;
        plan.outputHeight = ref.height;
        return true;
    }

    if (f.width < kNVAV1MinDimension ||
        f.height < kNVAV1MinDimension ||
        (!f.codedLossless && (f.width < 66U || f.height < 66U)) ||
        f.upscaledWidth > session.sessionWidth ||
        f.height > session.sessionHeight)
        return false;

    // Pick a free physical DPB slot (0..8) not currently referenced by any live ref slot.
    uint16_t pinned = 0;
    for (unsigned i = 0; i < kNVAV1Refs; ++i) {
        if (st.refs[i].valid && st.refs[i].surfaceSlot >= 0 && st.refs[i].surfaceSlot < static_cast<int>(kNVAV1DpbSlots))
            pinned |= static_cast<uint16_t>(1U << st.refs[i].surfaceSlot);
    }
    uint8_t chosen = 0xFF;
    for (unsigned i = 0; i < kNVAV1DpbSlots; ++i) {
        const unsigned cand = (st.lastSlot + 1U + i) % kNVAV1DpbSlots;
        if (!(pinned & (1U << cand))) {
            chosen = static_cast<uint8_t>(cand);
            break;
        }
    }
    if (chosen == 0xFF)
        return false;

    plan.slot = chosen;
    plan.applyGrain = (session.displaySlots && f.filmGrain.applyGrain) ? 1 : 0;
    plan.outputSlot =
        plan.applyGrain ? static_cast<uint8_t>(kNVAV1DisplaySlot + st.displayTurn % session.displaySlots) : chosen;
    plan.outputWidth = f.upscaledWidth;
    plan.outputHeight = f.height;
    plan.probWriteSlot = chosen;
    plan.segWriteSlot = chosen;

    if (f.primaryRefFrame == 7) {
        plan.useDefaultCdf = 1;
        plan.probReadSlot = chosen;
        plan.segReadSlot = chosen;
        plan.prevSegValid = 0;
    } else {
        const uint8_t pIdx = f.refFrameIdx[f.primaryRefFrame];
        if (!st.refs[pIdx].valid)
            return false;
        const uint8_t pSlot = static_cast<uint8_t>(st.refs[pIdx].surfaceSlot);
        plan.useDefaultCdf = 0;
        plan.probReadSlot = pSlot;
        plan.segReadSlot = pSlot;
        plan.prevSegValid =
            (st.refs[pIdx].segEnabled &&
             ((st.refs[pIdx].width + 7U) >> 3) == ((f.width + 7U) >> 3) &&
             ((st.refs[pIdx].height + 7U) >> 3) == ((f.height + 7U) >> 3))
                ? 1
                : 0;
    }

    if (!f.frameIsIntra) {
        for (unsigned i = 0; i < 7; ++i) {
            const uint8_t rIdx = f.refFrameIdx[i];
            if (!st.refs[rIdx].valid)
                return false;
            const auto &rs = st.refs[rIdx];
            if (2U * f.width < rs.upscaledWidth ||
                2U * f.height < rs.height ||
                f.width > 16U * rs.upscaledWidth ||
                f.height > 16U * rs.height)
                return false;
            plan.refSlot[i] = static_cast<uint8_t>(rs.surfaceSlot);
            plan.refWidth[i] = rs.upscaledWidth;
            plan.refHeight[i] = rs.height;
            if (rs.upscaledWidth != f.width || rs.height != f.height)
                plan.refScaling = 1;
            const int32_t distToCur = relativeDist(st.seq, f.orderHint, rs.orderHint);
            const int32_t distFromCur = relativeDist(st.seq, rs.orderHint, f.orderHint);
            plan.refFrameOff[i] = static_cast<int16_t>(distToCur);
            plan.refROffset[i] = static_cast<int16_t>(distFromCur);
            plan.refSignBias[i] = distFromCur > 0 ? 1 : 0;
        }

        // AV1 Spec 7.9.2: Motion Field Estimation (up to 3 temporal reference frames).
        // Matches libaom av1_setup_motion_field(): refStamp starts at MFMV_STACK_SIZE - 2 (1)
        // once LAST_FRAME exists, and LAST_FRAME never decrements refStamp again.
        if (f.useRefFrameMvs && st.seq.enableOrderHint) {
            const uint32_t curMiCols = (f.width + 7U) >> 3;
            const uint32_t curMiRows = (f.height + 7U) >> 3;
            int refStamp = 1; // MFMV_STACK_SIZE - 2 (LAST is always valid here)
            uint8_t sel[3] {};
            unsigned selCount = 0;
            const auto trySelect = [&](uint8_t refName1Based, bool decStamp) {
                if (selCount >= 3U)
                    return;
                const uint8_t rIdx = f.refFrameIdx[refName1Based - 1U];
                const auto &rs = st.refs[rIdx];
                if (!rs.valid ||
                    ((rs.width + 7U) >> 3) != curMiCols ||
                    ((rs.height + 7U) >> 3) != curMiRows ||
                    rs.frameType == kNVAV1KeyFrame ||
                    rs.frameType == kNVAV1IntraOnlyFrame)
                    return;
                sel[selCount++] = refName1Based;
                if (decStamp)
                    --refStamp;
            };
            // Step 1: LAST_FRAME (only if SavedOrderHints[LAST][ALTREF] != OrderHints[GOLDEN]; does not decrement refStamp).
            const uint8_t lastIdx = f.refFrameIdx[0];
            const uint8_t goldIdx = f.refFrameIdx[3];
            if (st.refs[lastIdx].valid && st.refs[goldIdx].valid &&
                st.refs[lastIdx].savedOrderHints[6] != f.refOrderHint[goldIdx]) {
                trySelect(kNVAV1RefLast, false);
            }
            // Step 2: BWDREF_FRAME
            if (relativeDist(st.seq, st.refs[f.refFrameIdx[kNVAV1RefBwdRef - 1U]].orderHint, f.orderHint) > 0)
                trySelect(kNVAV1RefBwdRef, true);
            // Step 3: ALTREF2_FRAME
            if (relativeDist(st.seq, st.refs[f.refFrameIdx[kNVAV1RefAltRef2 - 1U]].orderHint, f.orderHint) > 0)
                trySelect(kNVAV1RefAltRef2, true);
            // Step 4: ALTREF_FRAME (gated on refStamp >= 0)
            if (refStamp >= 0 &&
                relativeDist(st.seq, st.refs[f.refFrameIdx[kNVAV1RefAltRef - 1U]].orderHint, f.orderHint) > 0)
                trySelect(kNVAV1RefAltRef, true);
            // Step 5: LAST2_FRAME (gated on refStamp >= 0)
            if (refStamp >= 0)
                trySelect(kNVAV1RefLast2, true);

            for (unsigned k = 0; k < selCount; ++k) {
                const uint8_t refName1Based = sel[k];
                const uint8_t rIdx = f.refFrameIdx[refName1Based - 1U];
                const auto &rs = st.refs[rIdx];
                const int32_t curDist = relativeDist(st.seq, f.orderHint, rs.orderHint);
                if (curDist < -31 || curDist > 31) // MAX_FRAME_DISTANCE = 31
                    continue;
                plan.useTemporalMvs[k] = 1;
                plan.mfType[k] = refName1Based;
                plan.mfSlot[k] = static_cast<uint8_t>(rs.surfaceSlot);
                for (unsigned j = 0; j < 7; ++j) {
                    const int32_t d = relativeDist(st.seq, rs.orderHint, rs.savedOrderHints[j]);
                    const int32_t rev = relativeDist(st.seq, rs.savedOrderHints[j], rs.orderHint);
                    plan.mfmvOffset[k][j] = static_cast<int16_t>(d);
                    plan.mfmvSide[k][j] = (rev > 0) ? 1 : 0;
                }
            }
        }
    } else {
        for (unsigned i = 0; i < 7; ++i) {
            plan.refSlot[i] = chosen;
            plan.refWidth[i] = f.width;
            plan.refHeight[i] = f.height;
        }
    }
    return true;
}

void NVAV1Tracker::commit(const NVAV1Frame &f, const NVAV1Plan &plan) {
    if (f.showExistingFrame) {
        const auto &shown = st.refs[f.frameToShowMapIdx];
        if (shown.frameType == kNVAV1KeyFrame) {
            // AV1 Spec 5.9.2 / 7.20: showing an existing keyframe refreshes all 8 ref slots to it.
            const NVAV1RefSlot copy = shown;
            for (unsigned i = 0; i < kNVAV1Refs; ++i)
                st.refs[i] = copy;
        }
        st.prevFrameShow = 1;
        return;
    }

    NVAV1RefSlot entry {};
    entry.valid = 1;
    entry.surfaceSlot = static_cast<int8_t>(plan.slot);
    entry.frameType = f.frameType;
    entry.orderHint = f.orderHint;
    entry.width = f.width;
    entry.height = f.height;
    entry.upscaledWidth = f.upscaledWidth;
    entry.segEnabled = f.segEnabled;
    for (unsigned i = 0; i < 7; ++i)
        entry.savedOrderHints[i] = f.frameIsIntra ? f.orderHint : f.refOrderHint[f.refFrameIdx[i]];
    memcpy(entry.segFeatureEnabled, f.segFeatureEnabled, sizeof(entry.segFeatureEnabled));
    memcpy(entry.segFeatureData, f.segFeatureData, sizeof(entry.segFeatureData));
    entry.lastActiveSegId = f.lastActiveSegId;
    entry.segIdPreSkip = f.segIdPreSkip;
    memcpy(entry.lfRefDeltas, f.lfRefDeltas, sizeof(entry.lfRefDeltas));
    memcpy(entry.lfModeDeltas, f.lfModeDeltas, sizeof(entry.lfModeDeltas));
    memcpy(entry.gmType, f.gmType, sizeof(entry.gmType));
    memcpy(entry.gmParams, f.gmCoded, sizeof(entry.gmParams));
    entry.filmGrain = f.filmGrain;

    for (unsigned i = 0; i < kNVAV1Refs; ++i) {
        if ((f.refreshFrameFlags >> i) & 1U)
            st.refs[i] = entry;
    }
    st.lastSlot = plan.slot;
    if (plan.applyGrain)
        st.displayTurn ^= 1U;
    st.havePrevFrame = 1;
    st.prevFrameShow = f.showFrame;
    if (f.frameIsIntra)
        st.started = 1;
}

bool NVAV1Tracker::peekSequenceHeader(const uint8_t *buf, size_t n, NVAV1SeqHeader &out) {
    memset(&out, 0, sizeof(out));
    size_t pos = 0;
    while (pos < n) {
        const uint8_t hdr = buf[pos++];
        if (hdr & 0x80U)
            return false;
        const uint8_t obuType = (hdr >> 3) & 0x0FU;
        const bool hasExt = (hdr & 0x04U) != 0;
        const bool hasSize = (hdr & 0x02U) != 0;
        if (hasExt) {
            if (pos >= n)
                return false;
            ++pos;
        }
        uint32_t obuSize = 0;
        if (hasSize) {
            NVAV1Bits lr(buf + pos, n - pos);
            bool ok = false;
            obuSize = lr.leb128(ok);
            if (!ok)
                return false;
            pos += lr.position() >> 3;
        } else {
            obuSize = static_cast<uint32_t>(n - pos);
        }
        if (obuSize > n - pos)
            return false;
        const uint8_t *payload = buf + pos;
        pos += obuSize;
        if (obuType == kNVAV1ObuSequenceHeader)
            return parseSequenceHeaderPayload(payload, obuSize, out);
    }
    return false;
}

bool NVAV1Tracker::admit(const NVAV1Picture &pic,
                         uint8_t *stream,
                         uint32_t bytes,
                         const NVAV1Tracker &cur,
                         const NVAV1Admit &session,
                         NVAV1Frame &f,
                         NVAV1Plan &plan,
                         uint32_t &outTileBytes) {
    if (pic.sessionWidth != session.sessionWidth ||
        pic.sessionHeight != session.sessionHeight ||
        pic.bitDepth != session.bitDepth)
        return false;
    if (pic.flags & kNVAV1FlagResetSession) {
        memset(&st, 0, sizeof(st));
        for (auto &ref : st.refs)
            ref.surfaceSlot = -1;
    } else {
        st = cur.st;
    }

    // Parse all OBUs belonging to this frame. Tile payloads are compacted in-place into stream[0..totalTileBytes).
    // Because tile payloads always lie strictly after the OBU header + frame header, memmove forward-to-back is safe.
    size_t pos = 0;
    bool gotFrameHeader = false;
    bool gotTileData = false;
    memset(&f, 0, sizeof(f));

    while (pos < bytes) {
        const size_t obuStart = pos;
        const uint8_t hdr = stream[pos++];
        if (hdr & 0x80U) // obu_forbidden_bit must be 0
            return false;
        const uint8_t obuType = (hdr >> 3) & 0x0FU;
        const bool hasExt = (hdr & 0x04U) != 0;
        const bool hasSize = (hdr & 0x02U) != 0;
        if (hasExt) {
            if (pos >= bytes)
                return false;
            ++pos;
        }
        uint32_t obuSize = 0;
        if (hasSize) {
            NVAV1Bits lr(stream + pos, bytes - pos);
            bool ok = false;
            obuSize = lr.leb128(ok);
            if (!ok)
                return false;
            pos += lr.position() >> 3;
        } else {
            obuSize = static_cast<uint32_t>(bytes - pos);
        }
        if (obuSize > bytes - pos)
            return false;

        const uint8_t *payload = stream + pos;
        pos += obuSize;

        switch (obuType) {
        case kNVAV1ObuSequenceHeader:
            if (!parseSequenceHeader(payload, obuSize))
                return false;
            if (st.seq.bitDepth != session.bitDepth ||
                st.seq.maxWidth > session.sessionWidth ||
                st.seq.maxHeight > session.sessionHeight)
                return false;
            break;

        case kNVAV1ObuFrameHeader: {
            if (gotFrameHeader)
                return false;
            size_t hdrBytes = 0;
            if (!parseFrameHeader(payload, obuSize, f, hdrBytes))
                return false;
            f.frameHeaderOffset = static_cast<uint32_t>(obuStart);
            gotFrameHeader = true;
            if (f.showExistingFrame) {
                if (!planFrame(f, session, plan))
                    return false;
                commit(f, plan);
                outTileBytes = 0;
                return true;
            }
            break;
        }

        case kNVAV1ObuFrame: {
            if (gotFrameHeader)
                return false;
            size_t hdrBytes = 0;
            if (!parseFrameHeader(payload, obuSize, f, hdrBytes))
                return false;
            f.frameHeaderOffset = static_cast<uint32_t>(obuStart);
            gotFrameHeader = true;
            if (f.showExistingFrame) {
                if (!planFrame(f, session, plan))
                    return false;
                commit(f, plan);
                outTileBytes = 0;
                return true;
            }
            if (hdrBytes >= obuSize)
                return false;
            if (!parseTileGroup(payload + hdrBytes, obuSize - hdrBytes, true, f, stream, bytes))
                return false;
            gotTileData = true;
            break;
        }

        case kNVAV1ObuTileGroup:
            if (!gotFrameHeader || f.showExistingFrame)
                return false;
            if (!parseTileGroup(payload, obuSize, false, f, stream, bytes))
                return false;
            gotTileData = true;
            break;

        case kNVAV1ObuTemporalDelimiter:
        case kNVAV1ObuMetadata:
        case kNVAV1ObuRedundantFrameHeader:
        case kNVAV1ObuPadding:
            break;

        default:
            break;
        }
    }

    if (!gotFrameHeader || !gotTileData || !f.totalTileBytes)
        return false;
    // Verify all tiles 0..tileCount-1 were populated
    for (unsigned t = 0; t < f.tileCount; ++t) {
        if (!f.tileSize[t])
            return false;
    }
    if (pic.width && pic.width != f.upscaledWidth)
        return false;
    if (pic.height && pic.height != f.height)
        return false;
    if (!planFrame(f, session, plan))
        return false;
    commit(f, plan);
    outTileBytes = f.totalTileBytes;
    return true;
}

// AV1 Spec 7.18.3.3: Film grain LUT & grain block generation into AV1FilmGrainMemory.
static inline uint16_t getRandomNumber(uint16_t &seed, unsigned bits) {
    uint16_t r = seed;
    const uint16_t bit = static_cast<uint16_t>(((r >> 0) ^ (r >> 1) ^ (r >> 3) ^ (r >> 12)) & 1U);
    r = static_cast<uint16_t>((r >> 1) | (bit << 15));
    seed = r;
    return static_cast<uint16_t>(r >> (16U - bits));
}

static void buildScalingLut(const uint8_t *pts, const uint8_t *vals, unsigned count, uint8_t lut[256]) {
    memset(lut, 0, 256);
    if (!count)
        return;
    for (unsigned x = 0; x < pts[0]; ++x)
        lut[x] = vals[0];
    for (unsigned i = 0; i + 1 < count; ++i) {
        const int32_t dx = static_cast<int32_t>(pts[i + 1]) - static_cast<int32_t>(pts[i]);
        const int32_t dy = static_cast<int32_t>(vals[i + 1]) - static_cast<int32_t>(vals[i]);
        if (dx <= 0)
            continue;
        const int64_t delta = static_cast<int64_t>(dy) * static_cast<int64_t>((65536 + (dx >> 1)) / dx);
        for (int32_t x = 0; x < dx; ++x) {
            const int32_t v = static_cast<int32_t>(vals[i]) + static_cast<int32_t>((x * delta + 32768) >> 16);
            lut[pts[i] + static_cast<unsigned>(x)] = static_cast<uint8_t>(clamp32(v, 0, 255));
        }
    }
    for (unsigned x = pts[count - 1]; x < 256; ++x)
        lut[x] = vals[count - 1];
}

// AV1 Spec 7.18.3.3 exact Gaussian_Sequence[2048].
static constexpr int16_t kGaussianSequence[2048] {
       56,   568,  -180,   172,   124,   -84,   172,   -64,  -900,    24,   820,   224,  1248,   996,   272,    -8,
     -916,  -388,  -732,  -104,  -188,   800,   112,  -652,  -320,  -376,   140,  -252,   492,  -168,    44,  -788,
      588,  -584,   500,  -228,    12,   680,   272,  -476,   972,  -100,   652,   368,   432,  -196,  -720,  -192,
     1000,  -332,   652,  -136,  -552,  -604,    -4,   192,  -220,  -136,  1000,   -52,   372,   -96,  -624,   124,
      -24,   396,   540,   -12,  -104,   640,   464,   244,  -208,   -84,   368,  -528,  -740,   248,  -968,  -848,
      608,   376,   -60,  -292,   -40,  -156,   252,  -292,   248,   224,  -280,   400,  -244,   244,   -60,    76,
      -80,   212,   532,   340,   128,   -36,   824,  -352,   -60,  -264,   -96,  -612,   416,  -704,   220,  -204,
      640,  -160,  1220,  -408,   900,   336,    20,  -336,   -96,  -792,   304,    48,   -28, -1232, -1172,  -448,
      104,  -292,  -520,   244,    60,  -948,     0,  -708,   268,   108,   356,  -548,   488,  -344,  -136,   488,
     -196,  -224,   656,  -236, -1128,    60,     4,   140,   276,  -676,  -376,   168,  -108,   464,     8,   564,
       64,   240,   308,  -300,  -400,  -456,  -136,    56,   120,  -408,  -116,   436,   504,  -232,   328,   844,
     -164,   -84,   784,  -168,   232,  -224,   348,  -376,   128,   568,    96, -1244,  -288,   276,   848,   832,
     -360,   656,   464,  -384,  -332,  -356,   728,  -388,   160,  -192,   468,   296,   224,   140,  -776,  -100,
      280,     4,   196,    44,   -36,  -648,   932,    16,  1428,    28,   528,   808,   772,    20,   268,    88,
     -332,  -284,   124,  -384,  -448,   208,  -228, -1044,  -328,   660,   380,  -148,  -300,   588,   240,   540,
       28,   136,   -88,  -436,   256,   296, -1000,  1400,     0,   -48,  1056,  -136,   264,  -528, -1108,   632,
     -484,  -592,  -344,   796,   124,  -668,  -768,   388,  1296,  -232,  -188,  -200,  -288,    -4,   308,   100,
     -168,   256,  -500,   204,  -508,   648,  -136,   372,  -272,  -120, -1004,  -552,  -548,  -384,   548,  -296,
      428,  -108,    -8,  -912,  -324,  -224,   -88,  -112,  -220,  -100,   996,  -796,   548,   360,  -216,   180,
      428,  -200,  -212,   148,    96,   148,   284,   216,  -412,  -320,   120,  -300,  -384,  -604,  -572,  -332,
       -8,  -180,  -176,   696,   116,   -88,   628,    76,    44,  -516,   240,  -208,   -40,   100,  -592,   344,
     -308,  -452,  -228,    20,   916, -1752,  -136,  -340,  -804,   140,    40,   512,   340,   248,   184,  -492,
      896,  -156,   932,  -628,   328,  -688,  -448,  -616,  -752,  -100,   560, -1020,   180,  -800,   -64,    76,
      576,  1068,   396,   660,   552,  -108,   -28,   320,  -628,   312,   -92,   -92,  -472,   268,    16,   560,
      516,  -672,   -52,   492,  -100,   260,   384,   284,   292,   304,  -148,    88,  -152,  1012,  1064,  -228,
      164,  -376,  -684,   592,  -392,   156,   196,  -524,   -64,  -884,   160,  -176,   636,   648,   404,  -396,
     -436,   864,   424,  -728,   988,  -604,   904,  -592,   296,  -224,   536,  -176,  -920,   436,   -48,  1176,
     -884,   416,  -776,  -824,  -884,   524,  -548,  -564,   -68,  -164,   -96,   692,   364,  -692, -1012,   -68,
      260,  -480,   876, -1116,   452,  -332,  -352,   892, -1088,  1220,  -676,    12,  -292,   244,   496,   372,
      -32,   280,   200,   112,  -440,   -96,    24,  -644,  -184,    56,  -432,   224,  -980,   272,  -260,   144,
     -436,   420,   356,   364,  -528,    76,   172,  -744,  -368,   404,  -752,  -416,   684,  -688,    72,   540,
      416,    92,   444,   480,   -72, -1416,   164, -1172,   -68,    24,   424,   264,  1040,   128,  -912,  -524,
     -356,    64,   876,   -12,     4,   -88,   532,   272,  -524,   320,   276,  -508,   940,    24,  -400,  -120,
      756,    60,   236,  -412,   100,   376,  -484,   400,  -100,  -740,  -108,  -260,   328,  -268,   224,  -200,
     -416,   184,  -604,  -564,   -20,   296,    60,   892,  -888,    60,   164,    68,  -760,   216,  -296,   904,
     -336,   -28,   404,  -356,  -568,  -208, -1480,  -512,   296,   328,  -360,  -164, -1560,  -776,  1156,  -428,
      164,  -504,  -112,   120,  -216,  -148,  -264,   308,    32,    64,   -72,    72,   116,   176,   -64,  -272,
      460,  -536,  -784,  -280,   348,   108,  -752,  -132,   524,  -540,  -776,   116,  -296, -1196,  -288,  -560,
     1040,  -472,   116,  -848, -1116,   116,   636,   696,   284,  -176,  1016,   204,  -864,  -648,  -248,   356,
      972,  -584,  -204,   264,   880,   528,   -24,  -184,   116,   448,  -144,   828,   524,   212,  -212,    52,
       12,   200,   268,  -488,  -404,  -880,   824,  -672,   -40,   908,  -248,   500,   716,  -576,   492,  -576,
       16,   720,  -108,   384,   124,   344,   280,   576,  -500,   252,   104,  -308,   196,  -188,    -8,  1268,
      296,  1032, -1196,   436,   316,   372,  -432,  -200,  -660,   704,  -224,   596,  -132,   268,    32,  -452,
      884,   104, -1008,   424, -1348,  -280,     4, -1168,   368,   476,   696,   300,    -8,    24,   180,  -592,
     -196,   388,   304,   500,   724,  -160,   244,   -84,   272,  -256,  -420,   320,   208,  -144,  -156,   156,
      364,   452,    28,   540,   316,   220,  -644,  -248,   464,    72,   360,    32,  -388,   496,  -680,   -48,
      208,  -116,  -408,    60,  -604,  -392,   548,  -840,   784,  -460,   656,  -544,  -388,  -264,   908,  -800,
     -628,  -612,  -568,   572,  -220,   164,   288,   -16,  -308,   308,  -112,  -636,  -760,   280,  -668,   432,
      364,   240,  -196,   604,   340,   384,   196,   592,   -44,  -500,   432,  -580,  -132,   636,   -76,   392,
        4,  -412,   540,   508,   328,  -356,   -36,    16,  -220,   -64,  -248,   -60,    24,  -192,   368,  1040,
       92,   -24, -1044,   -32,    40,   104,   148,   192,  -136,  -520,    56,  -816,  -224,   732,   392,   356,
      212,   -80,  -424, -1008,  -324,   588, -1496,   576,   460,  -816,  -848,    56,  -580,   -92, -1372,  -112,
     -496,   200,   364,    52,  -140,    48,   -48,   -60,    84,    72,    40,   132,  -356,  -268,  -104,  -284,
     -404,   732,  -520,   164,  -304,  -540,   120,   328,   -76,  -460,   756,   388,   588,   236,  -436,   -72,
     -176,  -404,  -316,  -148,   716,  -604,   404,   -72,   -88,  -888,   -68,   944,    88,  -220,  -344,   960,
      472,   460,  -232,   704,   120,   832,  -228,   692,  -508,   132,  -476,   844,  -748,  -364,   -44,  1116,
    -1104, -1056,    76,   428,   552,  -692,    60,   356,    96,  -384,  -188,  -612,  -576,   736,   508,   892,
      352, -1132,   504,   -24,  -352,   324,   332,  -600,  -312,   292,   508,  -144,    -8,   484,    48,   284,
     -260,  -240,   256,  -100,  -292,  -204,   -44,   472,  -204,   908,  -188, -1000,  -256,    92,  1164,  -392,
      564,   356,   652,   -28,  -884,   256,   484,  -192,   760,  -176,   376,  -524,  -452,  -436,   860,  -736,
      212,   124,   504,  -476,   468,    76,  -472,   552,  -692,  -944,  -620,   740,  -240,   400,   132,    20,
      192,  -196,   264,  -668, -1012,   -60,   296,  -316,  -828,    76,  -156,   284,  -768,  -448,  -832,   148,
      248,   652,   616,  1236,   288,  -328,  -400,  -124,   588,   220,   520,  -696,  1032,   768,  -740,   -92,
     -272,   296,   448,  -464,   412,  -200,   392,   440,  -200,   264,  -152,  -260,   320,  1032,   216,   320,
       -8,   -64,   156, -1016,  1084,  1172,   536,   484,  -432,   132,   372,   -52,  -256,    84,   116,  -352,
       48,   116,   304,  -384,   412,   924,  -300,   528,   628,   180,   648,    44,  -980,  -220,  1320,    48,
      332,   748,   524,  -268,  -720,   540,  -276,   564,  -344,  -208,  -196,   436,   896,    88,  -392,   132,
       80,  -964,  -288,   568,    56,   -48,  -456,   888,     8,   552,  -156,  -292,   948,   288,   128,  -716,
     -292,  1192,  -152,   876,   352,  -600,  -260,  -812,  -468,   -28,  -120,   -32,   -44,  1284,   496,   192,
      464,   312,   -76,  -516,  -380,  -456, -1012,   -48,   308,  -156,    36,   492,  -156,  -808,   188,  1652,
       68,  -120,  -116,   316,   160,  -140,   352,   808,  -416,   592,   316,  -480,    56,   528,  -204,  -568,
      372,  -232,   752,  -344,   744,    -4,   324,  -416,  -600,   768,   268,  -248,   -88,  -132,  -420,  -432,
       80,  -288,   404,  -316, -1216,  -588,   520,  -108,    92,  -320,   368,  -480,  -216,   -92,  1688,  -300,
      180,  1020,  -176,   820,   -68,  -228,  -260,   436,  -904,    20,    40,  -508,   440,  -736,   312,   332,
      204,   760,  -372,   728,    96,   -20,  -632,  -520,  -560,   336,  1076,   -64,  -532,   776,   584,   192,
      396,  -728,  -520,   276,  -188,    80,   -52,  -612,  -252,   -48,   648,   212,  -688,   228,   -52,  -260,
      428,  -412,  -272,  -404,   180,   816,  -796,    48,   152,   484,   -88,  -216,   988,   696,   188,  -528,
      648,  -116,  -180,   316,   476,    12,  -564,    96,   476,  -252,  -364,  -376,  -392,   556,  -256,  -576,
      260,  -352,   120,   -16,  -136,  -260,  -492,    72,   556,   660,   580,   616,   772,   436,   424,   -32,
     -324, -1268,   416,  -324,   -80,   920,   160,   228,   724,    32,  -516,    64,   384,    68,  -128,   136,
      240,   248,  -204,   -68,   252,  -932,  -120,  -480,  -628,   -84,   192,   852,  -404,  -288,  -132,   204,
      100,   168,   -68,  -196,  -868,   460,  1080,   380,   -80,   244,     0,   484,  -888,    64,   184,   352,
      600,   460,   164,   604,  -196,   320,   -64,   588,  -184,   228,    12,   372,    48,  -848,  -344,   224,
      208,  -200,   484,   128,   -20,   272,  -468,  -840,   384,   256,  -720,  -520,  -464,  -580,   112,  -120,
      644,  -356,  -208,  -608,  -528,   704,   560,  -424,   392,   828,    40,    84,   200,  -152,     0,  -144,
      584,   280,  -120,    80,  -556,  -972,  -196,  -472,   724,    80,   168,   -32,    88,   160,  -688,     0,
      160,   356,   372,  -776,   740,  -128,   676,  -248,  -480,     4,  -364,    96,   544,   232, -1032,   956,
      236,   356,    20,   -40,   300,    24,  -676,  -596,   132,  1120,  -104,   532, -1096,   568,   648,   444,
      508,   380,   188,  -376,  -604,  1488,   424,    24,   756,  -220,  -192,   716,   120,   920,   688,   168,
       44,  -460,   568,   284,  1144,  1160,   600,   424,   888,   656,  -356,  -320,   220,   316,  -176,  -724,
     -188,  -816,  -628,  -348,  -228,  -380,  1012,  -452,  -660,   736,   928,   404,  -696,   -72,  -268,  -892,
      128,   184,  -344,  -780,   360,   336,   400,   344,   428,   548,  -112,   136,  -228,  -216,  -820,  -516,
      340,    92,  -136,   116,  -300,   376,  -244,   100,  -316,  -520,  -284,   -12,   824,   164,  -548,  -180,
     -128,   116,  -924,  -828,   268,  -368,  -580,   620,   192,   160,     0, -1676,  1068,   424,   -56,  -360,
      468,  -156,   720,   288,  -528,   556,  -364,   548,  -148,   504,   316,   152,  -648,  -620,  -684,   -24,
     -376,  -384,  -108,  -920, -1032,   768,   180,  -264,  -508, -1268,  -260,   -60,   300,  -240,   988,   724,
     -376,  -576,  -212,  -736,   556,   192,  1092,  -620,  -880,   376,   -56,    -4,  -216,   -32,   836,   268,
      396,  1332,   864,  -600,   100,    56,  -412,   -92,   356,   180,   884,  -468,  -436,   292,  -388,  -804,
     -704,  -840,   368,  -348,   140,  -724,  1536,   940,   372,   112,  -372,   436,  -480,  1136,   296,   -32,
     -228,   132,   -48,  -220,   868, -1016,   -60, -1044,  -464,   328,   916,   244,    12,  -736,  -296,   360,
      468,  -376,  -108,   -92,   788,   368,   -56,   544,   400,  -672,  -420,   728,    16,   320,    44,  -284,
     -380,  -796,   488,   132,   204,  -596,  -372,    88,  -152,  -908,  -636,  -572,  -624,  -116,  -692,  -200,
      -56,   276,   -88,   484,  -324,   948,   864,  1000,  -456,  -184,  -276,   292,  -296,   156,   676,   320,
      160,   908,   -84, -1236,  -288,  -116,   260,  -372,  -644,   732,  -756,   -96,    84,   344,  -520,   348,
     -688,   240,   -84,   216, -1044,  -136,  -676,  -396, -1500,   960,   -40,   176,   168,  1516,   420,  -504,
     -344,  -364,  -360,  1216,  -940,  -380,  -212,   252,  -660,  -708,   484,  -444,  -152,   928,  -120,  1112,
      476,  -260,   560,  -148,  -344,   108,  -196,   228,  -288,   504,   560,  -328,   -88,   288, -1008,   460,
     -228,   468,  -836,  -196,    76,   388,   232,   412, -1168,  -716,  -644,   756,  -172,  -356,  -504,   116,
      432,   528,    48,   476,  -168,  -608,   448,   160,  -532,  -272,    28,  -676,   -12,   828,   980,   456,
      520,   104,  -104,   256,  -344,    -4,   -28,  -368,   -52,  -524,  -572,  -556,  -200,   768,  1124,  -208,
     -512,   176,   232,   248,  -148,  -888,   604,  -600,  -304,   804,  -156,  -212,   488,  -192,  -804,  -256,
      368,  -360,  -916,  -328,   228,  -240,  -448,  -472,   856,  -556,  -364,   572,   -12,  -156,  -368,  -340,
      432,   252,  -752,  -152,   288,   268,  -580,  -848,  -592,   108,   -76,   244,   312,  -716,   592,   -80,
      436,   360,     4,  -248,   160,   516,   584,   732,    44,  -468,  -280,  -292,  -156,  -588,    28,   308,
      912,    24,   124,   156,   180,  -252,   944,  -924,  -772,  -520,  -428,  -624,   300,  -212, -1144,    32,
     -724,   800, -1128,  -212, -1288,  -848,   180,  -416,   440,   192,  -576,  -792,   -76, -1080,    80,  -532,
     -352,  -132,   380,  -820,   148,  1112,   128,   164,   456,   700,  -924,   144,  -668,  -384,   648,  -832,
      508,   552,   -52,  -100,  -656,   208,  -568,   748,   -88,   680,   232,   300,   192,  -408, -1012,  -152,
     -252,  -268,   272,  -876,  -664,  -648,  -332,  -136,    16,    12,  1152,   -28,   332,  -536,   320,  -672,
     -460,  -316,   532,  -260,   228,   -40,  1052,  -816,   180,    88,  -496,  -556,  -672,  -368,   428,    92,
      356,   404,  -408,   252,   196,  -176,  -556,   792,   268,    32,   372,    40,    96,  -332,   328,   120,
      372,  -900,   -40,   472,  -264,  -592,   952,   128,   656,   112,   664,  -232,   420,     4,  -344,  -464,
      556,   244,  -416,   -32,   252,     0,  -412,   188,  -696,   508,  -476,   324, -1096,   656,  -312,   560,
      264,  -136,   304,   160,   -64,  -580,   248,   336,  -720,   560,  -348,  -288,  -276,  -196,  -500,   852,
     -544,  -236, -1128,  -992,  -776,   116,    56,    52,   860,   884,   212,   -12,   168,  1020,   512,  -552,
      924,  -148,   716,   188,   164,  -340,  -520,  -184,   880,  -152,  -680,  -208, -1156,  -300,  -528,  -472,
      364,   100,  -744, -1056,   -32,   540,   280,   144,  -676,   -32,  -232,  -280,  -224,    96,   568,   -76,
      172,   148,   148,   104,    32,  -296,   -32,   788,   -80,    32,   -16,   280,   288,   944,   428,  -484,
};

static inline int32_t round2Grain(int32_t x, int shift) {
    if (shift <= 0)
        return x;
    return (x + (1 << (shift - 1))) >> shift;
}

void nvAV1GenerateFilmGrain(const NVAV1FilmGrain &fg,
                            uint8_t bitDepth,
                            AV1FilmGrainMemory &out,
                            NVAV1GrainScratch &scratch) {
    memset(&out, 0, sizeof(out));
    if (!fg.applyGrain)
        return;

    buildScalingLut(fg.pointYValue, fg.pointYScaling, fg.numYPoints, out.scaling_lut_y);
    if (fg.chromaScalingFromLuma) {
        memcpy(out.scaling_lut_cb, out.scaling_lut_y, 256);
        memcpy(out.scaling_lut_cr, out.scaling_lut_y, 256);
    } else {
        buildScalingLut(fg.pointCbValue, fg.pointCbScaling, fg.numCbPoints, out.scaling_lut_cb);
        buildScalingLut(fg.pointCrValue, fg.pointCrScaling, fg.numCrPoints, out.scaling_lut_cr);
    }

    const int32_t shift = 12 - bitDepth + fg.grainScaleShift;
    const int32_t grainMin = -(1 << (bitDepth - 1));
    const int32_t grainMax = (1 << (bitDepth - 1)) - 1;
    const int32_t arShift = static_cast<int32_t>(fg.arCoeffShiftMinus6) + 6;
    const int32_t lag = static_cast<int32_t>(fg.arCoeffLag);

    memset(&scratch, 0, sizeof(scratch));
    auto &luma = scratch.luma;
    uint16_t seed = fg.grainSeed;
    for (int y = 0; y < 73; ++y) {
        for (int x = 0; x < 82; ++x) {
            int32_t g = 0;
            if (fg.numYPoints > 0)
                g = kGaussianSequence[getRandomNumber(seed, 11) & 2047U];
            luma[y][x] = static_cast<int16_t>(round2Grain(g, shift));
        }
    }

    for (int y = 3; y < 73; ++y) {
        for (int x = 3; x < 82 - 3; ++x) {
            int32_t s = 0;
            unsigned pos = 0;
            for (int dy = -lag; dy <= 0; ++dy) {
                for (int dx = -lag; dx <= lag; ++dx) {
                    if (dy == 0 && dx >= 0)
                        break;
                    s += static_cast<int32_t>(luma[y + dy][x + dx]) * fg.arCoeffsY[pos++];
                }
            }
            const int32_t val = static_cast<int32_t>(luma[y][x]) + round2Grain(s, arShift);
            luma[y][x] = static_cast<int16_t>(clamp32(val, grainMin, grainMax));
        }
    }
    for (int y = 0; y < 64; ++y)
        for (int x = 0; x < 64; ++x)
            out.cropped_luma_grain_block[y * 64 + x] = luma[y + 9][x + 9];

    // Chroma grain templates (4:2:0): 38 x 44, cropped from (3, 3) -> 32 x 32
    auto &cb = scratch.cb;
    auto &cr = scratch.cr;
    seed = static_cast<uint16_t>(fg.grainSeed ^ 0xB524U);
    for (int y = 0; y < 38; ++y) {
        for (int x = 0; x < 44; ++x) {
            int32_t g = 0;
            if (fg.numCbPoints > 0 || fg.chromaScalingFromLuma)
                g = kGaussianSequence[getRandomNumber(seed, 11) & 2047U];
            cb[y][x] = static_cast<int16_t>(round2Grain(g, shift));
        }
    }
    seed = static_cast<uint16_t>(fg.grainSeed ^ 0x49D8U);
    for (int y = 0; y < 38; ++y) {
        for (int x = 0; x < 44; ++x) {
            int32_t g = 0;
            if (fg.numCrPoints > 0 || fg.chromaScalingFromLuma)
                g = kGaussianSequence[getRandomNumber(seed, 11) & 2047U];
            cr[y][x] = static_cast<int16_t>(round2Grain(g, shift));
        }
    }

    for (int y = 3; y < 38; ++y) {
        for (int x = 3; x < 44 - 3; ++x) {
            int32_t sCb = 0, sCr = 0;
            unsigned pos = 0;
            for (int dy = -lag; dy <= 0; ++dy) {
                for (int dx = -lag; dx <= lag; ++dx) {
                    if (dy == 0 && dx >= 0)
                        break;
                    sCb += static_cast<int32_t>(cb[y + dy][x + dx]) * fg.arCoeffsCb[pos];
                    sCr += static_cast<int32_t>(cr[y + dy][x + dx]) * fg.arCoeffsCr[pos];
                    ++pos;
                }
            }
            if (fg.numYPoints) {
                const int ly = (y - 3) * 2 + 3;
                const int lx = (x - 3) * 2 + 3;
                const int32_t sumLuma = static_cast<int32_t>(luma[ly][lx]) + luma[ly][lx + 1] +
                                        luma[ly + 1][lx] + luma[ly + 1][lx + 1];
                const int32_t avgLuma = round2Grain(sumLuma, 2);
                sCb += avgLuma * fg.arCoeffsCb[pos];
                sCr += avgLuma * fg.arCoeffsCr[pos];
            }
            cb[y][x] = static_cast<int16_t>(clamp32(static_cast<int32_t>(cb[y][x]) + round2Grain(sCb, arShift), grainMin, grainMax));
            cr[y][x] = static_cast<int16_t>(clamp32(static_cast<int32_t>(cr[y][x]) + round2Grain(sCr, arShift), grainMin, grainMax));
        }
    }
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            out.cropped_cb_grain_block[y * 32 + x] = cb[y + 6][x + 6];
            out.cropped_cr_grain_block[y * 32 + x] = cr[y + 6][x + 6];
        }
    }
}
