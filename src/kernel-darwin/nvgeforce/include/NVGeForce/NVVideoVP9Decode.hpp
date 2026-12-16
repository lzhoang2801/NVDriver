//
// NVVideoVP9Decode.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideovp9decode_hpp
#define nvgeforce_nvvideovp9decode_hpp

#include <stddef.h>
#include <string.h>
#include <nvidia/classes/clc5b0.h>
#include <nvidia/classes/clc7b0.h>
#include <nvidia/video/nvdec_drv.h>
#include "NVVideoVP9.hpp"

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

    void setDefaults();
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

struct NVVP9Admit;
struct NVVP9Plan;

struct NVVP9FrameState {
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
};

class NVVP9Tracker {
    NVVP9FrameState st;

    void setupPastIndependence();
    bool readColorConfig(NVVP9Bits &r, NVVP9Frame &f);
    bool parseCompressed(const uint8_t *buf, size_t n, NVVP9Frame &f);
    bool parseFrame(const uint8_t *buf, size_t n, NVVP9Frame &f);
    bool planFrame(const NVVP9Frame &f, uint32_t sessionW, uint32_t sessionH, NVVP9Plan &plan) const;
    void commit(const NVVP9Frame &f, const NVVP9Plan &plan);

public:
    const NVVP9FrameState &state() const { return st; }
    bool parseUncompressed(const uint8_t *buf, size_t n, NVVP9Frame &f);
    bool admit(const NVVP9Picture &pic,
               uint8_t *stream,
               uint32_t bytes,
               const NVVP9Tracker &cur,
               const NVVP9Admit &session,
               NVVP9Frame &f,
               NVVP9Plan &plan,
               uint32_t &tileOffset);
    void finish(const NVVP9Frame &frame, const nvdec_vp9EntropyCounts_t &counts);
    void reset();
};

struct NVVP9Plan {
    uint8_t slot, segRead, segWrite, mvRead;
    uint8_t mvWrite, clearSeg, resolutionChange, prevShow;
    uint8_t prevKey, adapt, extend, pad;
    uint8_t refSlot[3];
    uint8_t pad1;
    uint32_t refWidth[3], refHeight[3];
};

struct NVVP9Admit {
    uint32_t sessionWidth, sessionHeight, bitDepth, minDimension;
};

static_assert(GIP_ASIC_VP9_CTB_SEG_SIZE == 32 &&
              GIP_ASIC_VERT_FILTER_RAM_SIZE == 16 &&
              GIP_ASIC_BSD_CTRL_RAM_SIZE == 4);
static_assert(VP9_DBLK_TOP_BUF_SIZE(4096) == NVDEC_ALIGN((4096 / 64 + 2) * 2048));
static_assert(kNVVP9MaxTileCols * kNVVP9MaxTileRows * 4 <= 0x1000);

static inline uint64_t nvVP9Align(uint64_t n, uint64_t a) { return (n + a - 1) & ~(a - 1); }

struct NVVP9Layout {
    uint32_t alignedW, alignedH, bps, pitch;
    uint64_t lumaBytes, chromaBytes, stride, dpbBytes;
    uint64_t probsOffset, countsOffset, segOffset[2], tilesOffset, mvOffset[2];
    uint64_t filterOffset, fltAbove, fltBsd, filterBytes, intraOffset, intraBytes, segBytes, mvBytes, bytes;

    bool derive(uint32_t w, uint32_t h, uint32_t depth, bool intraTop) {
        if (!w || !h || w > kNVVP9MaxDimension || h > kNVVP9MaxDimension || (depth != 8 && depth != 10))
            return false;
        alignedW = static_cast<uint32_t>(nvVP9Align(w, 64));
        alignedH = static_cast<uint32_t>(nvVP9Align(h, 64));
        bps = depth > 8 ? 2U : 1U;
        pitch = alignedW * bps;
        lumaBytes = nvVP9Align(static_cast<uint64_t>(pitch) * alignedH + 65536, 4096);
        chromaBytes = nvVP9Align(static_cast<uint64_t>(pitch) * (alignedH / 2) + 65536, 4096);
        stride = lumaBytes + chromaBytes;
        dpbBytes = stride * kNVVP9Slots;
        const uint64_t sbs = static_cast<uint64_t>(alignedW / 64) * (alignedH / 64);
        segBytes = nvVP9Align(sbs * GIP_ASIC_VP9_CTB_SEG_SIZE, 4096);
        mvBytes = nvVP9Align(sbs * 1024, 4096);
        probsOffset = dpbBytes;
        countsOffset = probsOffset + nvVP9Align(sizeof(nvdec_vp9EntropyProbs_t), 4096);
        segOffset[0] = countsOffset + nvVP9Align(sizeof(nvdec_vp9EntropyCounts_t), 4096);
        segOffset[1] = segOffset[0] + segBytes;
        tilesOffset = segOffset[1] + segBytes;
        mvOffset[0] = tilesOffset + 4096;
        mvOffset[1] = mvOffset[0] + mvBytes;
        filterOffset = mvOffset[1] + mvBytes;
        const uint64_t top = static_cast<uint64_t>(VP9_DBLK_TOP_BUF_SIZE(static_cast<int>(alignedW)));
        const uint64_t left = static_cast<uint64_t>(VP9_DBLK_LEFT_BUF_SIZE(static_cast<int>(alignedH)));
        fltAbove = nvVP9Align(top + left, 256);
        fltBsd = fltAbove + nvVP9Align(static_cast<uint64_t>(alignedH) * GIP_ASIC_VERT_FILTER_RAM_SIZE * 64, 256);
        filterBytes = nvVP9Align(
            fltBsd + nvVP9Align(static_cast<uint64_t>(alignedH) * GIP_ASIC_BSD_CTRL_RAM_SIZE * 64, 256), 4096);
        intraOffset = filterOffset + filterBytes;
        intraBytes = intraTop ? nvVP9Align(static_cast<uint64_t>(alignedW) * 8 * bps, 4096) : 0;
        bytes = nvVP9Align(intraOffset + intraBytes, 65536);
        return bytes <= kNVVP9MaxSessionBytes;
    }
};

uint8_t nvVP9InvRemap(int delta, int prob);
unsigned nvVP9TileSizes(const NVVP9Frame &f, uint16_t *out);
size_t nvVP9GobOffset(unsigned kind, size_t x, size_t y, size_t pitch);
unsigned nvVP9GobKind(bool blackwell, unsigned elementBytes);
void nvVP9ExtendPlane(
    uint8_t *p, unsigned kind, size_t pitch, unsigned w, unsigned h, unsigned aw, unsigned ah, unsigned g);
void nvVP9PackProbs(nvdec_vp9EntropyProbs_t &e, const NVVP9Probs &p, const NVVP9Frame &f);
uint8_t nvVP9MergeProb(unsigned pre, uint64_t ct0, uint64_t ct1, uint64_t sat, uint64_t maxFactor);
void nvVP9AdaptTree(const int8_t *tree, uint8_t *probs, const uint32_t *counts);
bool nvVP9NeedsCounts(const NVVP9Frame &f);

struct NVVideoVp9Upload {
    alignas(256) nvdec_vp9_pic_s pic;
    alignas(256) uint32_t commands[96];
    alignas(256) uint32_t completed;
    alignas(4096) nvdec_status_s status;

    void pack(const NVVP9Frame &f,
              const NVVP9FrameState &st,
              const NVVP9Plan &plan,
              const NVVP9Layout &l,
              uint32_t streamLen);
    uint32_t encode(
        const NVVP9Plan &plan, const NVVP9Layout &l, uint64_t upload, uint64_t stream, uint64_t area, bool intraTop);
};
static_assert(sizeof(NVVideoVp9Upload) % 4096 == 0 && sizeof(NVVideoVp9Upload) <= 16384);

#endif
