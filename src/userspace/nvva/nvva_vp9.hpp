//
// nvva_vp9.hpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvva_vp9_hpp
#define nvva_vp9_hpp

#include <NVGeForce/NVVideoVP9.hpp>
#include <string.h>

static constexpr uint32_t kNVVP9Refs = 8;
enum NVVP9Filter : uint8_t {
    kNVVP9EightTap = 0,
    kNVVP9Smooth = 1,
    kNVVP9Sharp = 2,
    kNVVP9Bilinear = 3,
    kNVVP9Switchable = 4
};
enum NVVP9TxMode : uint8_t { kNVVP9Only4x4 = 0, kNVVP9Allow8x8, kNVVP9Allow16x16, kNVVP9Allow32x32, kNVVP9TxSelect };
enum NVVP9RefMode : uint8_t { kNVVP9Single = 0, kNVVP9Compound, kNVVP9ModeSelect };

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

struct NVVP9Frame : NVVP9FrameParams {
    uint8_t profile, showFrame, frameIsIntra, resetFrameContext;
    uint8_t bitDepth, refreshFlags, refIdx[3], refreshContext, parallel, contextIdx;
    uint8_t segTreeProbs[7], segPredProbs[3], lastFrameType;
    uint32_t uncompressedBytes, compressedBytes;
};

struct NVVP9Session {
    uint32_t width, height, bitDepth, minimum;
};

class NVVP9Bits;

struct NVVP9FrameState : NVVP9FilterState {
    NVVP9Probs ctx[4], fc;
    uint8_t started, lastShow, lastFrameType, bitDepth;
    uint32_t lastWidth, lastHeight;
    uint16_t refWidth[kNVVP9Refs], refHeight[kNVVP9Refs];
    int8_t refSlot[kNVVP9Refs];
    uint8_t segPrev, mvPrev, lastSlot, ctxReady;

    void saveContext(unsigned idx) {
        ctx[idx] = fc;
        ctxReady |= 1U << idx;
    }
};

class NVVP9Tracker {
    NVVP9FrameState st {};
    NVVP9Frame frame {};

    void setupPastIndependence();
    bool readColorConfig(NVVP9Bits &r, NVVP9Frame &f);
    bool parseUncompressed(const uint8_t *buf, size_t n, NVVP9Frame &f);
    bool parseCompressed(const uint8_t *buf, size_t n, NVVP9Frame &f);
    bool planFrame(const NVVP9Frame &f, NVVP9Plan &plan) const;
    void commit(const NVVP9Frame &f, const NVVP9Plan &plan);

public:
    NVVP9Tracker();
    bool parse(const uint8_t *buf, size_t n, const NVVP9Session &session, NVVP9Picture &picture, size_t &tileOffset);
    bool needsCounts() const { return !frame.errorResilient && !frame.parallel && frame.refreshContext; }
    void finish(const nvdec_vp9EntropyCounts_t &counts);
};

void nvVP9PackProbs(nvdec_vp9EntropyProbs_t &e, const NVVP9Probs &p, const NVVP9Frame &f);

#endif
