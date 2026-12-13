//
// NVVideoVP9.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//
// Header parsing, probability contexts and reference tracking adapted from mickys/nvenc (MIT), see NOTICE-nvenc-MIT.txt.
//

#ifndef nvgeforce_nvvideovp9_hpp
#define nvgeforce_nvvideovp9_hpp

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "NVVideoVP9Tables.hpp"

static constexpr uint32_t kNVVP9MaxDimension = 4096;
static constexpr uint32_t kNVVP9Refs = 8;
static constexpr uint32_t kNVVP9Slots = 10;
static constexpr uint32_t kNVVP9MaxTileCols = 64;
static constexpr uint32_t kNVVP9MaxTileRows = 4;
static constexpr uint32_t kNVVP9MaxStream = 24U << 20;
static constexpr uint64_t kNVVP9MaxSessionBytes = 512ULL << 20;

enum NVVP9FrameType : uint8_t { kNVVP9Key = 0, kNVVP9NonKey = 1 };
enum NVVP9Filter : uint8_t { kNVVP9EightTap = 0, kNVVP9Smooth = 1, kNVVP9Sharp = 2, kNVVP9Bilinear = 3, kNVVP9Switchable = 4 };
enum NVVP9TxMode : uint8_t { kNVVP9Only4x4 = 0, kNVVP9Allow8x8, kNVVP9Allow16x16, kNVVP9Allow32x32, kNVVP9TxSelect };
enum NVVP9RefMode : uint8_t { kNVVP9Single = 0, kNVVP9Compound, kNVVP9ModeSelect };

struct NVVP9Picture {
    uint16_t sessionWidth, sessionHeight;
    uint16_t width, height;
    uint8_t profile, bitDepth, frameType, showFrame;
    uint8_t errorResilient, intraOnly, refreshFlags, reserved0;
    uint8_t refIdx[3], reserved1;
    uint32_t uncompressedBytes, compressedBytes, frameBytes;
    uint32_t reserved[8];
};
static_assert(sizeof(NVVP9Picture) == 64);

struct NVVP9Probs {
    uint8_t tx8[2][1], tx16[2][2], tx32[2][3];
    uint8_t coef[4][2][2][6][6][3];
    uint8_t skip[3];
    uint8_t interMode[7][3];
    uint8_t interpFilter[4][2];
    uint8_t isInter[4];
    uint8_t compMode[5];
    uint8_t singleRef[5][2];
    uint8_t compRef[5];
    uint8_t yMode[4][9];
    uint8_t uvMode[10][9];
    uint8_t partition[16][3];
    uint8_t mvJoint[3];
    uint8_t mvSign[2];
    uint8_t mvClass[2][10];
    uint8_t mvClass0Bit[2];
    uint8_t mvBits[2][10];
    uint8_t mvClass0Fr[2][2][3];
    uint8_t mvFr[2][3];
    uint8_t mvClass0Hp[2];
    uint8_t mvHp[2];

    void setDefaults() {
        for (unsigned i = 0; i < 2; ++i) {
            tx8[i][0] = default_tx_probs[1][i][0];
            for (unsigned j = 0; j < 2; ++j)
                tx16[i][j] = default_tx_probs[2][i][j];
            for (unsigned j = 0; j < 3; ++j)
                tx32[i][j] = default_tx_probs[3][i][j];
        }
        memcpy(coef, default_coef_probs, sizeof(coef));
        memcpy(skip, default_skip_prob, sizeof(skip));
        memcpy(interMode, default_inter_mode_probs, sizeof(interMode));
        memcpy(interpFilter, default_interp_filter_probs, sizeof(interpFilter));
        memcpy(isInter, default_is_inter_prob, sizeof(isInter));
        memcpy(compMode, default_comp_mode_prob, sizeof(compMode));
        memcpy(singleRef, default_single_ref_prob, sizeof(singleRef));
        memcpy(compRef, default_comp_ref_prob, sizeof(compRef));
        memcpy(yMode, default_y_mode_probs, sizeof(yMode));
        memcpy(uvMode, default_uv_mode_probs, sizeof(uvMode));
        memcpy(partition, default_partition_probs, sizeof(partition));
        memcpy(mvJoint, default_mv_joint_probs, sizeof(mvJoint));
        memcpy(mvSign, default_mv_sign_prob, sizeof(mvSign));
        memcpy(mvClass, default_mv_class_probs, sizeof(mvClass));
        memcpy(mvClass0Bit, default_mv_class0_bit_prob, sizeof(mvClass0Bit));
        memcpy(mvBits, default_mv_bits_prob, sizeof(mvBits));
        memcpy(mvClass0Fr, default_mv_class0_fr_probs, sizeof(mvClass0Fr));
        memcpy(mvFr, default_mv_fr_probs, sizeof(mvFr));
        memcpy(mvClass0Hp, default_mv_class0_hp_prob, sizeof(mvClass0Hp));
        memcpy(mvHp, default_mv_hp_prob, sizeof(mvHp));
    }
};

struct NVVP9Frame {
    uint8_t profile, showExisting, showMapIdx, frameType;
    uint8_t showFrame, errorResilient, intraOnly, frameIsIntra;
    uint8_t resetFrameContext, bitDepth, colorSpace, colorRange;
    uint8_t subsamplingX, subsamplingY, refreshFlags, sizeFromRef;
    uint8_t refIdx[3], signBias[4];
    uint8_t allowHp, interpFilter, refreshContext, parallel;
    uint8_t contextIdx, lfLevel, lfSharpness, lossless;
    uint8_t segEnabled, segUpdateMap, segTemporal, segUpdateData;
    uint8_t segTreeProbs[7], segPredProbs[3];
    uint8_t tileColsLog2, tileRowsLog2, txMode, refMode;
    uint8_t compFixedRef, compVarRef[2], lastFrameType;
    int16_t baseQ, deltaQYDc, deltaQUvDc, deltaQUvAc;
    uint32_t width, height, renderWidth, renderHeight;
    uint32_t uncompressedBytes, compressedBytes;
    uint32_t padBits, padNonZero;
};

class NVVP9Bits {
    const uint8_t *data;
    size_t size, pos = 0;
    bool valid = true;

public:
    NVVP9Bits(const uint8_t *p, size_t n) : data(p), size(n) {}
    bool ok() const { return valid; }
    size_t position() const { return pos; }

    unsigned bit() {
        if (!valid || !data || pos / 8 >= size) {
            valid = false;
            return 0;
        }
        const unsigned v = (data[pos >> 3] >> (7 - (pos & 7))) & 1U;
        ++pos;
        return v;
    }

    uint32_t read(unsigned n) {
        if (n > 32) {
            valid = false;
            return 0;
        }
        uint32_t v = 0;
        for (unsigned i = 0; i < n; ++i)
            v = (v << 1) | bit();
        return v;
    }

    int32_t sread(unsigned n) {
        const int32_t v = static_cast<int32_t>(read(n));
        return bit() ? -v : v;
    }
};

class NVVP9Bool {
    NVVP9Bits bits;
    uint32_t value = 0, range = 255;
    int64_t left = 0;

public:
    NVVP9Bool(const uint8_t *p, size_t n) : bits(p, n) {}
    bool init(size_t n) {
        if (!n)
            return false;
        value = bits.read(8);
        range = 255;
        left = static_cast<int64_t>(n) * 8 - 8;
        return bits.ok();
    }
    bool ok() const { return bits.ok(); }
    int64_t remaining() const { return left; }

    unsigned read(unsigned prob) {
        const uint32_t split = 1 + (((range - 1) * prob) >> 8);
        unsigned bit;
        if (value < split) {
            range = split;
            bit = 0;
        } else {
            range -= split;
            value -= split;
            bit = 1;
        }
        while (range < 128) {
            uint32_t next = 0;
            if (left > 0) {
                next = bits.bit();
                --left;
            }
            range <<= 1;
            value = (value << 1) + next;
        }
        return bit;
    }

    uint32_t literal(unsigned n) {
        uint32_t x = 0;
        for (unsigned i = 0; i < n; ++i)
            x = 2 * x + read(128);
        return x;
    }

    uint32_t padding(bool &nonZero) {
        nonZero = false;
        const int64_t n = left;
        for (int64_t i = 0; i < n; ++i)
            if (bits.bit())
                nonZero = true;
        return static_cast<uint32_t>(n);
    }
};

struct NVVP9Tracker {
    NVVP9Probs ctx[4];
    NVVP9Probs fc;
    uint8_t started, haveLast, lastShow, lastFrameType;
    uint8_t bitDepth, colorSpace, colorRange, subsamplingX;
    uint8_t subsamplingY, profile, lfDeltaEnabled, segAbsDelta;
    int8_t lfRefDeltas[4], lfModeDeltas[2];
    uint8_t segFeatureEnabled[8][4];
    int16_t segFeatureData[8][4];
    uint32_t lastWidth, lastHeight;
    uint32_t refWidth[kNVVP9Refs], refHeight[kNVVP9Refs];
    int8_t refSlot[kNVVP9Refs];
    uint32_t slotWidth[kNVVP9Slots], slotHeight[kNVVP9Slots];
    uint8_t segPrev, mvPrev, lastSlot, pad;

    void reset() {
        memset(this, 0, sizeof(*this));
        fc.setDefaults();
        for (auto &c : ctx)
            c = fc;
        lastFrameType = kNVVP9Key;
        for (auto &s : refSlot)
            s = -1;
    }

    void setupPastIndependence() {
        memset(segFeatureEnabled, 0, sizeof(segFeatureEnabled));
        memset(segFeatureData, 0, sizeof(segFeatureData));
        segAbsDelta = 0;
        lfDeltaEnabled = 1;
        lfRefDeltas[0] = 1;
        lfRefDeltas[1] = 0;
        lfRefDeltas[2] = -1;
        lfRefDeltas[3] = -1;
        lfModeDeltas[0] = lfModeDeltas[1] = 0;
        fc.setDefaults();
    }
};

static inline bool nvVP9SyncCode(NVVP9Bits &r) {
    const uint32_t a = r.read(8), b = r.read(8), c = r.read(8);
    return r.ok() && a == 0x49 && b == 0x83 && c == 0x42;
}

static inline bool nvVP9ColorConfig(NVVP9Bits &r, NVVP9Tracker &st, NVVP9Frame &f) {
    f.bitDepth = f.profile >= 2 ? (r.bit() ? 12 : 10) : 8;
    f.colorSpace = static_cast<uint8_t>(r.read(3));
    if (f.colorSpace == 7)
        return false;
    f.colorRange = static_cast<uint8_t>(r.bit());
    if (f.profile == 1 || f.profile == 3)
        return false;
    f.subsamplingX = f.subsamplingY = 1;
    st.bitDepth = f.bitDepth;
    st.colorSpace = f.colorSpace;
    st.colorRange = f.colorRange;
    st.subsamplingX = f.subsamplingX;
    st.subsamplingY = f.subsamplingY;
    return r.ok();
}

static inline int32_t nvVP9DeltaQ(NVVP9Bits &r) { return r.bit() ? r.sread(4) : 0; }

static inline uint8_t nvVP9ReadProb(NVVP9Bits &r) { return r.bit() ? static_cast<uint8_t>(r.read(8)) : 255; }

static inline bool nvVP9ParseUncompressed(NVVP9Tracker &st, const uint8_t *buf, size_t n, NVVP9Frame &f) {
    memset(&f, 0, sizeof(f));
    NVVP9Bits r(buf, n);
    if (r.read(2) != 2)
        return false;
    f.profile = static_cast<uint8_t>(r.bit());
    f.profile |= static_cast<uint8_t>(r.bit() << 1);
    if (f.profile == 3 && r.bit())
        return false;
    f.showExisting = static_cast<uint8_t>(r.bit());
    if (f.showExisting) {
        f.showMapIdx = static_cast<uint8_t>(r.read(3));
        f.uncompressedBytes = static_cast<uint32_t>((r.position() + 7) >> 3);
        return r.ok();
    }
    f.lastFrameType = st.lastFrameType;
    f.frameType = static_cast<uint8_t>(r.bit());
    f.showFrame = static_cast<uint8_t>(r.bit());
    f.errorResilient = static_cast<uint8_t>(r.bit());
    f.bitDepth = st.bitDepth;
    f.colorSpace = st.colorSpace;
    f.colorRange = st.colorRange;
    f.subsamplingX = st.subsamplingX;
    f.subsamplingY = st.subsamplingY;
    if (f.frameType == kNVVP9Key) {
        if (!nvVP9SyncCode(r) || !nvVP9ColorConfig(r, st, f))
            return false;
        f.width = r.read(16) + 1;
        f.height = r.read(16) + 1;
        if (r.bit()) {
            f.renderWidth = r.read(16) + 1;
            f.renderHeight = r.read(16) + 1;
        }
        f.refreshFlags = 0xff;
        f.frameIsIntra = 1;
    } else {
        f.intraOnly = f.showFrame ? 0 : static_cast<uint8_t>(r.bit());
        if (!st.started && !f.intraOnly)
            return false;
        f.frameIsIntra = f.intraOnly;
        f.resetFrameContext = f.errorResilient ? 0 : static_cast<uint8_t>(r.read(2));
        if (f.intraOnly) {
            if (!nvVP9SyncCode(r))
                return false;
            if (f.profile > 0) {
                if (!nvVP9ColorConfig(r, st, f))
                    return false;
            } else {
                f.colorSpace = 2;
                f.subsamplingX = f.subsamplingY = 1;
                f.bitDepth = 8;
                st.colorSpace = 2;
                st.subsamplingX = st.subsamplingY = 1;
                st.bitDepth = 8;
            }
            f.refreshFlags = static_cast<uint8_t>(r.read(8));
            f.width = r.read(16) + 1;
            f.height = r.read(16) + 1;
            if (r.bit()) {
                f.renderWidth = r.read(16) + 1;
                f.renderHeight = r.read(16) + 1;
            }
        } else {
            f.refreshFlags = static_cast<uint8_t>(r.read(8));
            for (unsigned i = 0; i < 3; ++i) {
                f.refIdx[i] = static_cast<uint8_t>(r.read(3));
                f.signBias[1 + i] = static_cast<uint8_t>(r.bit());
            }
            bool found = false;
            for (unsigned i = 0; i < 3 && !found; ++i) {
                if (r.bit()) {
                    found = true;
                    f.width = st.refWidth[f.refIdx[i]];
                    f.height = st.refHeight[f.refIdx[i]];
                }
            }
            if (!found) {
                f.width = r.read(16) + 1;
                f.height = r.read(16) + 1;
            }
            f.sizeFromRef = found;
            if (r.bit()) {
                f.renderWidth = r.read(16) + 1;
                f.renderHeight = r.read(16) + 1;
            }
            f.allowHp = static_cast<uint8_t>(r.bit());
            if (r.bit()) {
                f.interpFilter = kNVVP9Switchable;
            } else {
                static constexpr uint8_t literalToType[4] = {kNVVP9Smooth, kNVVP9EightTap, kNVVP9Sharp, kNVVP9Bilinear};
                f.interpFilter = literalToType[r.read(2)];
            }
        }
    }
    if (!r.ok() || !f.width || !f.height || f.width > 65536 || f.height > 65536)
        return false;
    if (!f.errorResilient) {
        f.refreshContext = static_cast<uint8_t>(r.bit());
        f.parallel = static_cast<uint8_t>(r.bit());
    } else {
        f.refreshContext = 0;
        f.parallel = 1;
    }
    f.contextIdx = static_cast<uint8_t>(r.read(2));
    if (f.frameIsIntra || f.errorResilient) {
        st.setupPastIndependence();
        if (f.frameType == kNVVP9Key || f.errorResilient || f.resetFrameContext == 3) {
            for (auto &c : st.ctx)
                c = st.fc;
        } else if (f.resetFrameContext == 2) {
            st.ctx[f.contextIdx] = st.fc;
        }
        f.contextIdx = 0;
        memset(f.signBias, 0, sizeof(f.signBias));
    }
    f.lfLevel = static_cast<uint8_t>(r.read(6));
    f.lfSharpness = static_cast<uint8_t>(r.read(3));
    st.lfDeltaEnabled = static_cast<uint8_t>(r.bit());
    if (st.lfDeltaEnabled && r.bit()) {
        for (unsigned i = 0; i < 4; ++i)
            if (r.bit())
                st.lfRefDeltas[i] = static_cast<int8_t>(r.sread(6));
        for (unsigned i = 0; i < 2; ++i)
            if (r.bit())
                st.lfModeDeltas[i] = static_cast<int8_t>(r.sread(6));
    }
    f.baseQ = static_cast<int16_t>(r.read(8));
    f.deltaQYDc = static_cast<int16_t>(nvVP9DeltaQ(r));
    f.deltaQUvDc = static_cast<int16_t>(nvVP9DeltaQ(r));
    f.deltaQUvAc = static_cast<int16_t>(nvVP9DeltaQ(r));
    f.lossless = !f.baseQ && !f.deltaQYDc && !f.deltaQUvDc && !f.deltaQUvAc;
    f.segEnabled = static_cast<uint8_t>(r.bit());
    if (f.segEnabled) {
        f.segUpdateMap = static_cast<uint8_t>(r.bit());
        if (f.segUpdateMap) {
            for (unsigned i = 0; i < 7; ++i)
                f.segTreeProbs[i] = nvVP9ReadProb(r);
            f.segTemporal = static_cast<uint8_t>(r.bit());
            for (unsigned i = 0; i < 3; ++i)
                f.segPredProbs[i] = f.segTemporal ? nvVP9ReadProb(r) : 255;
        }
        f.segUpdateData = static_cast<uint8_t>(r.bit());
        if (f.segUpdateData) {
            static constexpr uint8_t bitsFor[4] = {8, 6, 2, 0};
            static constexpr uint8_t signedFor[4] = {1, 1, 0, 0};
            st.segAbsDelta = static_cast<uint8_t>(r.bit());
            for (unsigned i = 0; i < 8; ++i) {
                for (unsigned j = 0; j < 4; ++j) {
                    int32_t v = 0;
                    st.segFeatureEnabled[i][j] = static_cast<uint8_t>(r.bit());
                    if (st.segFeatureEnabled[i][j]) {
                        v = static_cast<int32_t>(r.read(bitsFor[j]));
                        if (signedFor[j] && r.bit())
                            v = -v;
                    }
                    st.segFeatureData[i][j] = static_cast<int16_t>(v);
                }
            }
        }
    }
    const uint32_t miCols = (f.width + 7) >> 3, sb64Cols = (miCols + 7) >> 3;
    unsigned minLog2 = 0;
    while ((64U << minLog2) < sb64Cols)
        ++minLog2;
    unsigned maxLog2 = 1;
    while ((sb64Cols >> maxLog2) >= 4)
        ++maxLog2;
    --maxLog2;
    f.tileColsLog2 = static_cast<uint8_t>(minLog2);
    while (f.tileColsLog2 < maxLog2 && r.bit())
        ++f.tileColsLog2;
    f.tileRowsLog2 = static_cast<uint8_t>(r.bit());
    if (f.tileRowsLog2)
        f.tileRowsLog2 = static_cast<uint8_t>(f.tileRowsLog2 + r.bit());
    f.compressedBytes = r.read(16);
    f.uncompressedBytes = static_cast<uint32_t>((r.position() + 7) >> 3);
    if (!r.ok() || !f.compressedBytes || static_cast<uint64_t>(f.uncompressedBytes) + f.compressedBytes > n)
        return false;
    return true;
}

static constexpr uint8_t kNVVP9InvMap[255] = {
    7,   20,  33,  46,  59,  72,  85,  98,  111, 124, 137, 150, 163, 176, 189, 202, 215, 228, 241, 254, 1,   2,   3,
    4,   5,   6,   8,   9,   10,  11,  12,  13,  14,  15,  16,  17,  18,  19,  21,  22,  23,  24,  25,  26,  27,  28,
    29,  30,  31,  32,  34,  35,  36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  47,  48,  49,  50,  51,  52,  53,
    54,  55,  56,  57,  58,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,  70,  71,  73,  74,  75,  76,  77,  78,
    79,  80,  81,  82,  83,  84,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,  96,  97,  99,  100, 101, 102, 103,
    104, 105, 106, 107, 108, 109, 110, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 125, 126, 127, 128,
    129, 130, 131, 132, 133, 134, 135, 136, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 151, 152, 153,
    154, 155, 156, 157, 158, 159, 160, 161, 162, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 177, 178,
    179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 203,
    204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227,
    229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252,
    253, 253,
};

static inline int nvVP9InvRecenter(int v, int m) {
    if (v > 2 * m)
        return v;
    return (v & 1) ? m - ((v + 1) >> 1) : m + (v >> 1);
}

static inline int nvVP9TermSubexp(NVVP9Bool &d) {
    if (!d.literal(1))
        return static_cast<int>(d.literal(4));
    if (!d.literal(1))
        return static_cast<int>(d.literal(4)) + 16;
    if (!d.literal(1))
        return static_cast<int>(d.literal(5)) + 32;
    const int v = static_cast<int>(d.literal(7));
    if (v < 65)
        return v + 64;
    return (v << 1) - 1 + static_cast<int>(d.literal(1));
}

static inline uint8_t nvVP9InvRemap(int delta, int prob) {
    const int v = kNVVP9InvMap[delta < 255 ? delta : 254];
    const int m = prob - 1;
    if ((m << 1) <= 255)
        return static_cast<uint8_t>(1 + nvVP9InvRecenter(v, m));
    return static_cast<uint8_t>(255 - nvVP9InvRecenter(v, 254 - m));
}

static inline void nvVP9DiffUpdate(NVVP9Bool &d, uint8_t &p) {
    if (d.read(252))
        p = nvVP9InvRemap(nvVP9TermSubexp(d), p);
}

static inline void nvVP9MvUpdate(NVVP9Bool &d, uint8_t &p) {
    if (d.read(252))
        p = static_cast<uint8_t>((d.literal(7) << 1) | 1);
}

static inline bool nvVP9ParseCompressed(NVVP9Tracker &st, const uint8_t *buf, size_t n, NVVP9Frame &f) {
    NVVP9Probs &p = st.fc;
    NVVP9Bool d(buf, n);
    if (!d.init(n) || d.read(128))
        return false;
    if (f.lossless) {
        f.txMode = kNVVP9Only4x4;
    } else {
        f.txMode = static_cast<uint8_t>(d.literal(2));
        if (f.txMode == kNVVP9Allow32x32)
            f.txMode = static_cast<uint8_t>(f.txMode + d.literal(1));
    }
    if (f.txMode == kNVVP9TxSelect) {
        for (unsigned i = 0; i < 2; ++i)
            nvVP9DiffUpdate(d, p.tx8[i][0]);
        for (unsigned i = 0; i < 2; ++i)
            for (unsigned j = 0; j < 2; ++j)
                nvVP9DiffUpdate(d, p.tx16[i][j]);
        for (unsigned i = 0; i < 2; ++i)
            for (unsigned j = 0; j < 3; ++j)
                nvVP9DiffUpdate(d, p.tx32[i][j]);
    }
    static constexpr uint8_t biggestTx[5] = {0, 1, 2, 3, 3};
    for (unsigned t = 0; t <= biggestTx[f.txMode]; ++t) {
        if (!d.literal(1))
            continue;
        for (unsigned i = 0; i < 2; ++i)
            for (unsigned j = 0; j < 2; ++j)
                for (unsigned k = 0; k < 6; ++k)
                    for (unsigned l = 0; l < (k == 0 ? 3U : 6U); ++l)
                        for (unsigned m = 0; m < 3; ++m)
                            nvVP9DiffUpdate(d, p.coef[t][i][j][k][l][m]);
    }
    for (unsigned i = 0; i < 3; ++i)
        nvVP9DiffUpdate(d, p.skip[i]);
    if (!f.frameIsIntra) {
        for (unsigned i = 0; i < 7; ++i)
            for (unsigned j = 0; j < 3; ++j)
                nvVP9DiffUpdate(d, p.interMode[i][j]);
        if (f.interpFilter == kNVVP9Switchable)
            for (unsigned j = 0; j < 4; ++j)
                for (unsigned i = 0; i < 2; ++i)
                    nvVP9DiffUpdate(d, p.interpFilter[j][i]);
        for (unsigned i = 0; i < 4; ++i)
            nvVP9DiffUpdate(d, p.isInter[i]);
        bool compoundAllowed = false;
        for (unsigned i = 1; i < 3; ++i)
            if (f.signBias[i + 1] != f.signBias[1])
                compoundAllowed = true;
        f.refMode = kNVVP9Single;
        if (compoundAllowed && d.literal(1)) {
            f.refMode = d.literal(1) ? kNVVP9ModeSelect : kNVVP9Compound;
        }
        if (compoundAllowed) {
            const uint8_t *sb = f.signBias;
            if (sb[1] == sb[2]) {
                f.compFixedRef = 3;
                f.compVarRef[0] = 1;
                f.compVarRef[1] = 2;
            } else if (sb[1] == sb[3]) {
                f.compFixedRef = 2;
                f.compVarRef[0] = 1;
                f.compVarRef[1] = 3;
            } else {
                f.compFixedRef = 1;
                f.compVarRef[0] = 2;
                f.compVarRef[1] = 3;
            }
        }
        if (f.refMode == kNVVP9ModeSelect)
            for (unsigned i = 0; i < 5; ++i)
                nvVP9DiffUpdate(d, p.compMode[i]);
        if (f.refMode != kNVVP9Compound)
            for (unsigned i = 0; i < 5; ++i) {
                nvVP9DiffUpdate(d, p.singleRef[i][0]);
                nvVP9DiffUpdate(d, p.singleRef[i][1]);
            }
        if (f.refMode != kNVVP9Single)
            for (unsigned i = 0; i < 5; ++i)
                nvVP9DiffUpdate(d, p.compRef[i]);
        for (unsigned i = 0; i < 4; ++i)
            for (unsigned j = 0; j < 9; ++j)
                nvVP9DiffUpdate(d, p.yMode[i][j]);
        for (unsigned i = 0; i < 16; ++i)
            for (unsigned j = 0; j < 3; ++j)
                nvVP9DiffUpdate(d, p.partition[i][j]);
        for (unsigned j = 0; j < 3; ++j)
            nvVP9MvUpdate(d, p.mvJoint[j]);
        for (unsigned i = 0; i < 2; ++i) {
            nvVP9MvUpdate(d, p.mvSign[i]);
            for (unsigned j = 0; j < 10; ++j)
                nvVP9MvUpdate(d, p.mvClass[i][j]);
            nvVP9MvUpdate(d, p.mvClass0Bit[i]);
            for (unsigned j = 0; j < 10; ++j)
                nvVP9MvUpdate(d, p.mvBits[i][j]);
        }
        for (unsigned i = 0; i < 2; ++i) {
            for (unsigned j = 0; j < 2; ++j)
                for (unsigned k = 0; k < 3; ++k)
                    nvVP9MvUpdate(d, p.mvClass0Fr[i][j][k]);
            for (unsigned k = 0; k < 3; ++k)
                nvVP9MvUpdate(d, p.mvFr[i][k]);
        }
        if (f.allowHp)
            for (unsigned i = 0; i < 2; ++i) {
                nvVP9MvUpdate(d, p.mvClass0Hp[i]);
                nvVP9MvUpdate(d, p.mvHp[i]);
            }
    }
    bool nonZero = false;
    f.padBits = d.padding(nonZero);
    f.padNonZero = nonZero;
    return d.ok();
}

static inline bool nvVP9SupportedFormat(const NVVP9Frame &f) {
    return (f.profile == 0 || f.profile == 2) && f.subsamplingX && f.subsamplingY &&
           ((f.profile == 0 && f.bitDepth == 8) || (f.profile == 2 && f.bitDepth == 10));
}

static inline bool nvVP9HeaderMatches(const NVVP9Picture &p, const NVVP9Frame &f) {
    if (f.showExisting || p.width != f.width || p.height != f.height || p.profile != f.profile ||
        p.bitDepth != f.bitDepth || p.frameType != f.frameType || p.showFrame != f.showFrame ||
        p.errorResilient != f.errorResilient || p.intraOnly != f.intraOnly || p.refreshFlags != f.refreshFlags ||
        p.uncompressedBytes != f.uncompressedBytes || p.compressedBytes != f.compressedBytes)
        return false;
    for (unsigned i = 0; i < 3; ++i)
        if (p.refIdx[i] != f.refIdx[i])
            return false;
    return true;
}

static inline bool nvVP9ParseFrame(NVVP9Tracker &st, const uint8_t *buf, size_t n, NVVP9Frame &f) {
    if (!nvVP9ParseUncompressed(st, buf, n, f) || f.showExisting || !nvVP9SupportedFormat(f))
        return false;
    st.profile = f.profile;
    st.fc = st.ctx[f.contextIdx];
    return nvVP9ParseCompressed(st, buf + f.uncompressedBytes, f.compressedBytes, f);
}

static inline bool nvValidateVP9Picture(const NVVP9Picture &p, uint64_t streamBytes) {
    if (!p.width || !p.height || p.width > kNVVP9MaxDimension || p.height > kNVVP9MaxDimension ||
        p.sessionWidth < p.width || p.sessionHeight < p.height || p.sessionWidth > kNVVP9MaxDimension ||
        p.sessionHeight > kNVVP9MaxDimension)
        return false;
    if (!((p.profile == 0 && p.bitDepth == 8) || (p.profile == 2 && p.bitDepth == 10)))
        return false;
    if (p.frameType > 1 || p.showFrame > 1 || p.errorResilient > 1 || p.intraOnly > 1 || p.reserved0 || p.reserved1)
        return false;
    if ((p.frameType == kNVVP9Key && p.intraOnly) || (p.intraOnly && p.showFrame))
        return false;
    for (unsigned i = 0; i < 3; ++i)
        if (p.refIdx[i] >= kNVVP9Refs)
            return false;
    if ((p.frameType == kNVVP9Key || p.intraOnly) && (p.refIdx[0] | p.refIdx[1] | p.refIdx[2]))
        return false;
    for (uint32_t v : p.reserved)
        if (v)
            return false;
    if (p.frameBytes != streamBytes || p.frameBytes > kNVVP9MaxStream || !p.uncompressedBytes || !p.compressedBytes)
        return false;
    return static_cast<uint64_t>(p.uncompressedBytes) + p.compressedBytes < p.frameBytes;
}

static inline unsigned nvVP9TileOffset(unsigned n, unsigned mis, unsigned log2) {
    const unsigned sbs = (mis + 7) >> 3;
    const unsigned o = ((n * sbs) >> log2) << 3;
    return o < mis ? o : mis;
}

static inline unsigned nvVP9TileSizes(const NVVP9Frame &f, uint16_t *out) {
    const unsigned miCols = (f.width + 7) >> 3, miRows = (f.height + 7) >> 3;
    unsigned k = 0;
    for (unsigned r = 0; r < (1U << f.tileRowsLog2); ++r) {
        for (unsigned c = 0; c < (1U << f.tileColsLog2); ++c, ++k) {
            const unsigned c0 = nvVP9TileOffset(c, miCols, f.tileColsLog2);
            const unsigned c1 = nvVP9TileOffset(c + 1, miCols, f.tileColsLog2);
            const unsigned r0 = nvVP9TileOffset(r, miRows, f.tileRowsLog2);
            const unsigned r1 = nvVP9TileOffset(r + 1, miRows, f.tileRowsLog2);
            out[2 * k] = static_cast<uint16_t>((c1 - c0 + 7) >> 3);
            out[2 * k + 1] = static_cast<uint16_t>((r1 - r0 + 7) >> 3);
        }
    }
    return k;
}

static inline bool nvVP9ValidateTiles(const NVVP9Frame &f, const uint8_t *data, uint64_t length) {
    const unsigned count = (1U << f.tileColsLog2) << f.tileRowsLog2;
    if (!data || !length || f.tileColsLog2 > 6 || f.tileRowsLog2 > 2)
        return false;
    uint64_t pos = 0;
    for (unsigned i = 0; i < count; ++i) {
        if (i + 1 == count) {
            if (pos >= length)
                return false;
            break;
        }
        if (length - pos < 4)
            return false;
        const uint64_t size = (static_cast<uint64_t>(data[pos]) << 24) | (static_cast<uint64_t>(data[pos + 1]) << 16) |
                              (static_cast<uint64_t>(data[pos + 2]) << 8) | data[pos + 3];
        pos += 4;
        if (!size || size > length - pos)
            return false;
        pos += size;
    }
    return true;
}

struct NVVP9Plan {
    uint8_t slot, segRead, segWrite, mvRead;
    uint8_t mvWrite, clearSeg, resolutionChange, prevShow;
    uint8_t prevKey, adapt, extend, pad;
    uint8_t refSlot[3];
    uint8_t pad1;
    uint32_t refWidth[3], refHeight[3];
};

static inline bool nvVP9Plan(const NVVP9Tracker &st, const NVVP9Frame &f, uint32_t sessionW, uint32_t sessionH, NVVP9Plan &plan) {
    memset(&plan, 0, sizeof(plan));
    if (f.width > sessionW || f.height > sessionH)
        return false;
    uint32_t used = 0;
    for (unsigned i = 0; i < kNVVP9Refs; ++i)
        if (st.refSlot[i] >= 0)
            used |= 1U << st.refSlot[i];
    unsigned slot = kNVVP9Slots;
    for (unsigned k = 1; k <= kNVVP9Slots; ++k) {
        const unsigned c = (st.lastSlot + k) % kNVVP9Slots;
        if (!((used >> c) & 1U)) {
            slot = c;
            break;
        }
    }
    if (slot >= kNVVP9Slots)
        return false;
    plan.slot = static_cast<uint8_t>(slot);
    for (unsigned i = 0; i < 3; ++i) {
        if (f.frameIsIntra) {
            plan.refSlot[i] = plan.slot;
            plan.refWidth[i] = f.width;
            plan.refHeight[i] = f.height;
            continue;
        }
        const int8_t s = st.refSlot[f.refIdx[i]];
        if (s < 0 || static_cast<unsigned>(s) >= kNVVP9Slots)
            return false;
        const uint32_t rw = st.slotWidth[s], rh = st.slotHeight[s];
        if (2 * f.width < rw || 2 * f.height < rh || f.width > 16 * rw || f.height > 16 * rh)
            return false;
        plan.refSlot[i] = static_cast<uint8_t>(s);
        plan.refWidth[i] = rw;
        plan.refHeight[i] = rh;
    }
    const bool sizeChanged = !st.haveLast || f.width != st.lastWidth || f.height != st.lastHeight;
    plan.resolutionChange = sizeChanged;
    plan.clearSeg = sizeChanged || f.frameIsIntra || f.errorResilient;
    plan.segRead = st.segPrev;
    plan.segWrite = st.segPrev ^ 1U;
    plan.mvRead = st.mvPrev;
    plan.mvWrite = st.mvPrev ^ 1U;
    plan.prevShow = st.haveLast && st.lastShow;
    plan.prevKey = f.lastFrameType == kNVVP9Key;
    plan.adapt = !f.errorResilient && !f.parallel;
    plan.extend = f.refreshFlags != 0;
    return true;
}

static inline void nvVP9Commit(NVVP9Tracker &st, const NVVP9Frame &f, const NVVP9Plan &plan) {
    if (f.refreshFlags) {
        for (unsigned i = 0; i < kNVVP9Refs; ++i) {
            if ((f.refreshFlags >> i) & 1U) {
                st.refSlot[i] = static_cast<int8_t>(plan.slot);
                st.refWidth[i] = f.width;
                st.refHeight[i] = f.height;
            }
        }
    }
    st.slotWidth[plan.slot] = f.width;
    st.slotHeight[plan.slot] = f.height;
    if (f.segEnabled && f.segUpdateMap)
        st.segPrev ^= 1U;
    st.mvPrev ^= 1U;
    st.haveLast = 1;
    st.lastWidth = f.width;
    st.lastHeight = f.height;
    st.lastShow = f.showFrame;
    st.lastFrameType = f.frameType;
    st.lastSlot = plan.slot;
    if (f.frameIsIntra)
        st.started = 1;
}

static inline void nvVP9SaveContext(NVVP9Tracker &st, const NVVP9Frame &f) {
    if (!f.errorResilient && !f.parallel)
        return;
    if (f.refreshContext)
        st.ctx[f.contextIdx] = st.fc;
}

struct NVVP9Admit {
    uint32_t sessionWidth, sessionHeight, bitDepth, minDimension;
};

static inline bool nvVP9Admit(const NVVP9Picture &pic,
                              uint8_t *stream,
                              uint32_t bytes,
                              const NVVP9Tracker &cur,
                              NVVP9Tracker &next,
                              const NVVP9Admit &session,
                              NVVP9Frame &f,
                              NVVP9Plan &plan,
                              uint32_t &tileOffset) {
    if (pic.sessionWidth != session.sessionWidth || pic.sessionHeight != session.sessionHeight ||
        pic.bitDepth != session.bitDepth)
        return false;
    next = cur;
    if (!nvVP9ParseFrame(next, stream, bytes, f) || !nvVP9HeaderMatches(pic, f) || f.bitDepth != session.bitDepth)
        return false;
    if (f.width < session.minDimension || f.height < session.minDimension)
        return false;
    tileOffset = f.uncompressedBytes + f.compressedBytes;
    if (!nvVP9ValidateTiles(f, stream + tileOffset, bytes - tileOffset) ||
        !nvVP9Plan(next, f, session.sessionWidth, session.sessionHeight, plan))
        return false;
    nvVP9Commit(next, f, plan);
    nvVP9SaveContext(next, f);
    return true;
}

static inline size_t nvVP9GobOffset(unsigned kind, size_t x, size_t y, size_t pitch) {
    const size_t tile = (y / 16) * pitch * 16 + (x / 64) * 1024 + ((y / 8) % 2) * 512;
    const size_t cx = x % 64, cy = y % 8;
    if (kind == 1)
        return tile + (cx / 8) * 64 + cy * 8 + cx % 8;
    if (kind == 2)
        return tile + (cx / 32) * 256 + ((cy / 4) % 2) * 64 + ((cx / 16) % 2) * 128 + (cy % 4) * 16 + cx % 16;
    return tile + (cx / 32) * 256 + ((cy / 4) % 2) * 128 + ((cx / 16) % 2) * 64 + (cy % 4) * 16 + cx % 16;
}

static inline unsigned nvVP9GobKind(bool blackwell, unsigned elementBytes) {
    if (!blackwell)
        return 0;
    return elementBytes == 1 ? 1U : elementBytes == 2 ? 2U : 0U;
}

static inline void nvVP9ExtendPlane(uint8_t *p,
                                    unsigned kind,
                                    size_t pitch,
                                    unsigned w,
                                    unsigned h,
                                    unsigned aw,
                                    unsigned ah,
                                    unsigned g) {
    if (!w || !h)
        return;
    if (aw > w) {
        for (unsigned y = 0; y < h; ++y) {
            uint8_t group[4] = {};
            for (unsigned k = 0; k < g; ++k)
                group[k] = p[nvVP9GobOffset(kind, static_cast<size_t>(w - 1) * g + k, y, pitch)];
            for (size_t x = static_cast<size_t>(w) * g; x < static_cast<size_t>(aw) * g; ++x)
                p[nvVP9GobOffset(kind, x, y, pitch)] = group[x % g];
        }
    }
    const size_t run = kind == 1 ? 8 : 16;
    for (unsigned y = h; y < ah; ++y)
        for (size_t x = 0; x < static_cast<size_t>(aw) * g; x += run)
            memcpy(p + nvVP9GobOffset(kind, x, y, pitch), p + nvVP9GobOffset(kind, x, h - 1, pitch), run);
}

#endif
