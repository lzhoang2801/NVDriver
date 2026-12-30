//
// NVVideoAV1.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideoav1_hpp
#define nvgeforce_nvvideoav1_hpp

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <nvidia/video/nvdec_drv.h>
#include "NVVideoCapabilities.hpp"

static constexpr uint32_t kNVAV1MaxDimension = 8192;
static constexpr uint32_t kNVAV1MinDimension = 16;
static constexpr uint32_t kNVAV1MinFilteredDimension = 66;
static constexpr uint32_t kNVAV1Refs = 8;
static constexpr uint32_t kNVAV1DpbSlots = 9;
static constexpr uint32_t kNVAV1DisplaySlot = kNVAV1DpbSlots;
static constexpr uint32_t kNVAV1MaxDisplaySlots = 2;
static constexpr uint32_t kNVAV1MaxTileCols = 64;
static constexpr uint32_t kNVAV1MaxTileRows = 64;
static constexpr uint32_t kNVAV1MaxTiles = AV1_MAX_TILES;
// Eleven 8192 x 8192 Main10 surfaces plus motion, segment, CDF and filter storage.
static constexpr uint64_t kNVAV1MaxDpbAndScratchBytes = 2304ULL << 20;
static constexpr uint32_t kNVAV1ProbBufBytes = 131072;

enum NVAV1FrameType : uint8_t {
    kNVAV1KeyFrame = 0,
    kNVAV1InterFrame = 1,
    kNVAV1IntraOnlyFrame = 2,
    kNVAV1SwitchFrame = 3,
};

enum NVAV1ObuType : uint8_t {
    kNVAV1ObuSequenceHeader = 1,
    kNVAV1ObuFrameHeader = 3,
    kNVAV1ObuTileGroup = 4,
    kNVAV1ObuMetadata = 5,
    kNVAV1ObuFrame = 6,
    kNVAV1ObuTileList = 8,
    kNVAV1ObuPadding = 15,
};

enum NVAV1RefFrame : uint8_t {
    kNVAV1RefLast = 1,
    kNVAV1RefLast2 = 2,
    kNVAV1RefBwdRef = 5,
    kNVAV1RefAltRef2 = 6,
    kNVAV1RefAltRef = 7,
};

enum NVAV1GlobalMotionType : uint8_t {
    kNVAV1GmIdentity = 0,
    kNVAV1GmTranslation = 1,
    kNVAV1GmRotZoom = 2,
    kNVAV1GmAffine = 3,
};

struct NVAV1Admit {
    uint32_t sessionWidth;
    uint32_t sessionHeight;
    uint32_t bitDepth;
};

struct NVAV1SeqHeader {
    uint8_t valid;
    uint8_t profile;
    uint8_t stillPicture;
    uint8_t reducedStillPicture;
    uint8_t timingInfoPresent;
    uint8_t equalPictureInterval;
    uint8_t decoderModelPresent;
    uint8_t operatingPointsCnt;
    uint8_t bufferDelayLenMinus1;
    uint8_t bufferRemovalTimeLenMinus1;
    uint8_t framePresentationTimeLenMinus1;
    uint8_t frameIdNumbersPresent;
    uint8_t deltaFrameIdBits;
    uint8_t frameIdBits;
    uint8_t use128x128Sb;
    uint8_t enableFilterIntra;
    uint8_t enableIntraEdgeFilter;
    uint8_t enableInterintraCompound;
    uint8_t enableMaskedCompound;
    uint8_t enableWarpedMotion;
    uint8_t enableDualFilter;
    uint8_t enableOrderHint;
    uint8_t enableJntComp;
    uint8_t enableRefFrameMvs;
    uint8_t seqForceScreenContentTools;
    uint8_t seqForceIntegerMv;
    uint8_t orderHintBits;
    uint8_t enableSuperres;
    uint8_t enableCdef;
    uint8_t enableRestoration;
    uint8_t filmGrainParamsPresent;
    uint8_t bitDepth;
    uint8_t monoChrome;
    uint8_t colorPrimaries;
    uint8_t transferCharacteristics;
    uint8_t matrixCoefficients;
    uint8_t colorRange;
    uint8_t subsamplingX;
    uint8_t subsamplingY;
    uint8_t chromaSamplePosition;
    uint8_t separateUvDeltaQ;
    uint8_t frameWidthBits;
    uint8_t frameHeightBits;
    uint8_t reserved;
    uint32_t maxWidth;
    uint32_t maxHeight;
    uint16_t operatingPointIdc[32];
    uint8_t opDecoderModelPresent[32];

    bool configure(const uint8_t *config, uint32_t bytes, const NVAV1Admit &session);
};

struct NVAV1FilmGrain {
    uint8_t applyGrain;
    uint8_t updateGrain;
    uint8_t chromaScalingFromLuma;
    uint8_t numYPoints;
    uint8_t numCbPoints;
    uint8_t numCrPoints;
    uint8_t grainScalingMinus8;
    uint8_t arCoeffLag;
    uint8_t arCoeffShiftMinus6;
    uint8_t grainScaleShift;
    uint8_t overlapFlag;
    uint8_t clipToRestrictedRange;
    uint16_t grainSeed;
    uint8_t pointYValue[14];
    uint8_t pointYScaling[14];
    uint8_t pointCbValue[10];
    uint8_t pointCbScaling[10];
    uint8_t pointCrValue[10];
    uint8_t pointCrScaling[10];
    int8_t arCoeffsY[24];
    int8_t arCoeffsCb[25];
    int8_t arCoeffsCr[25];
    uint8_t cbMult;
    uint8_t cbLumaMult;
    uint16_t cbOffset;
    uint8_t crMult;
    uint8_t crLumaMult;
    uint16_t crOffset;
};

struct NVAV1Frame {
    uint8_t showExistingFrame;
    uint8_t frameToShowMapIdx;
    uint8_t frameType;
    uint8_t showFrame;
    uint8_t showableFrame;
    uint8_t errorResilientMode;
    uint8_t disableCdfUpdate;
    uint8_t allowScreenContentTools;
    uint8_t forceIntegerMv;
    uint8_t frameSizeOverride;
    uint8_t orderHint;
    uint8_t primaryRefFrame;
    uint8_t refreshFrameFlags;
    uint8_t useSuperres;
    uint8_t superresDenom;
    uint8_t allowIntrabc;
    uint8_t allowHighPrecisionMv;
    uint8_t interpFilter;
    uint8_t isMotionModeSwitchable;
    uint8_t useRefFrameMvs;
    uint8_t disableFrameEndUpdateCdf;
    uint8_t frameIsIntra;
    uint8_t refFrameIdx[7];
    uint8_t refOrderHint[8];
    uint16_t frameId;

    uint32_t width;
    uint32_t height;
    uint32_t upscaledWidth;

    // Tiles
    uint8_t uniformTileSpacing;
    uint8_t tileCols;
    uint8_t tileRows;
    uint8_t tileColsLog2;
    uint8_t tileRowsLog2;
    uint8_t tileSizeBytes;
    uint16_t contextUpdateTileId;
    uint16_t tileCount;
    uint16_t tileColWidthSb[kNVAV1MaxTileCols];
    uint16_t tileRowHeightSb[kNVAV1MaxTileRows];
    uint32_t tileStart[kNVAV1MaxTiles];
    uint32_t tileSize[kNVAV1MaxTiles];
    uint32_t totalTileBytes;
    uint16_t tilesRead;

    // Quantization
    uint8_t baseQIdx;
    int8_t deltaQYDc;
    int8_t deltaQUDc;
    int8_t deltaQUAc;
    int8_t deltaQVDc;
    int8_t deltaQVAc;
    uint8_t usingQmatrix;
    uint8_t qmY;
    uint8_t qmU;
    uint8_t qmV;

    // Segmentation
    uint8_t segEnabled;
    uint8_t segUpdateMap;
    uint8_t segTemporalUpdate;
    uint8_t segUpdateData;
    uint8_t segFeatureEnabled[8][8];
    int16_t segFeatureData[8][8];
    uint8_t lastActiveSegId;
    uint8_t segIdPreSkip;

    // Delta Q / LF
    uint8_t deltaQPresent;
    uint8_t deltaQRes;
    uint8_t deltaLfPresent;
    uint8_t deltaLfRes;
    uint8_t deltaLfMulti;
    uint8_t codedLossless;
    uint8_t allLossless;

    // Loop filter
    uint8_t lfLevel[4];
    uint8_t lfSharpness;
    uint8_t lfDeltaEnabled;
    uint8_t lfDeltaUpdate;
    int8_t lfRefDeltas[8];
    int8_t lfModeDeltas[2];

    // CDEF
    uint8_t cdefDampingMinus3;
    uint8_t cdefBits;
    uint8_t cdefYPri[8];
    uint8_t cdefYSec[8];
    uint8_t cdefUvPri[8];
    uint8_t cdefUvSec[8];

    // Loop restoration
    uint8_t lrType[3];
    uint8_t lrUnitSize[3]; // 0:32, 1:64, 2:128, 3:256

    // Tx / Ref / Skip / Warp
    uint8_t txMode; // 0:ONLY4x4, 1:LARGEST, 2:SELECT (mapped in pack() to NVDEC 0/3/4)
    uint8_t referenceSelect;
    uint8_t skipModePresent;
    uint8_t skipModeFrame[2]; // 1..7 (LAST..ALTREF)
    uint8_t allowWarpedMotion;
    uint8_t reducedTxSet;

    // Global motion
    uint8_t gmType[7];
    int32_t gmParams[7][6];
    int32_t gmCoded[7][6]; // as parsed: what later frames predict from, even if the warp is not usable
    int16_t gmShear[7][4]; // alpha, beta, gamma, delta

    // Film grain
    NVAV1FilmGrain filmGrain;
};

struct NVAV1RefSlot {
    uint8_t valid;
    int8_t surfaceSlot; // 0..8
    uint8_t frameType;
    uint8_t orderHint;
    uint16_t refFrameId;
    uint8_t refShowable;
    uint8_t savedOrderHints[7]; // RefOrderHint[0..6] (LAST..ALTREF) saved when this ref was decoded
    uint32_t width;
    uint32_t height;
    uint32_t upscaledWidth;
    uint8_t segEnabled;
    uint8_t segFeatureEnabled[8][8];
    int16_t segFeatureData[8][8];
    uint8_t lastActiveSegId;
    uint8_t segIdPreSkip;
    int8_t lfRefDeltas[8];
    int8_t lfModeDeltas[2];
    int32_t gmParams[7][6];
    NVAV1FilmGrain filmGrain;
};

struct NVAV1Plan {
    uint8_t slot;       // 0..8 physical DPB surface written (or shown for showExisting)
    uint8_t outputSlot; // slot to copy to IOSurface (slot, or a display slot if applyGrain)
    uint8_t showExisting;
    uint8_t applyGrain;    // 1 if film grain enabled and active on this frame
    uint8_t prevSegValid;  // 1 if previous segment map from primary_ref_frame is valid
    uint8_t useDefaultCdf; // 1 if primary_ref_frame == 7 (PRIMARY_REF_NONE)
    uint8_t probReadSlot;  // 0..8 CDF slot to read
    uint8_t probWriteSlot; // 0..8 CDF slot to write
    uint8_t segReadSlot;   // 0..8 segment ID slot to read
    uint8_t segWriteSlot;  // 0..8 segment ID slot to write
    uint8_t refScaling;    // 1 if any active reference differs in resolution from current
    uint8_t refSlot[7];    // 0..8 physical DPB surface per ref LAST..ALTREF
    uint32_t refWidth[7];
    uint32_t refHeight[7];
    int16_t refFrameOff[7];
    int16_t refROffset[7];
    uint8_t refSignBias[7];

    // MFMV temporal motion field refs (up to 3)
    uint8_t useTemporalMvs[3];
    uint8_t mfType[3]; // 1..7 (LAST..ALTREF)
    uint8_t mfSlot[3]; // 0..8 physical DPB MV slot
    int16_t mfmvOffset[3][7];
    int8_t mfmvSide[3][7];

    uint32_t outputWidth;
    uint32_t outputHeight;
};

class NVAV1Bits {
    const uint8_t *data;
    size_t size, pos = 0;
    bool valid = true;

public:
    NVAV1Bits(const uint8_t *p, size_t n) : data(p), size(n) {}
    bool ok() const { return valid; }
    size_t position() const { return pos; }
    size_t remainingBits() const { return valid && pos <= size * 8 ? size * 8 - pos : 0; }

    unsigned bit() {
        if (!valid || !data || (pos >> 3) >= size) {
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

    int32_t su(unsigned n) {
        if (!n || n > 32) {
            valid = false;
            return 0;
        }
        uint32_t v = read(n);
        const uint32_t signMask = 1U << (n - 1);
        return static_cast<int32_t>((v ^ signMask) - signMask);
    }

    uint32_t uvlc() {
        unsigned leadingZeros = 0;
        while (leadingZeros < 32 && !bit()) {
            if (!valid)
                return 0;
            ++leadingZeros;
        }
        if (leadingZeros >= 32)
            return 0xFFFFFFFFU;
        const uint32_t value = read(leadingZeros);
        return value + (1U << leadingZeros) - 1U;
    }

    uint32_t ns(uint32_t n) {
        if (n <= 1)
            return 0;
        unsigned w = 0;
        uint32_t t = n;
        while (t) {
            ++w;
            t >>= 1;
        }
        const uint32_t m = (1U << w) - n;
        const uint32_t v = read(w - 1);
        if (v < m)
            return v;
        const uint32_t extra = bit();
        return (v << 1) - m + extra;
    }

    uint32_t leb128() {
        uint32_t value = 0;
        for (unsigned i = 0; i < 8; ++i) {
            const uint32_t byte = read(8);
            if (!valid)
                return 0;
            if (i < 4 || (i == 4 && !(byte & 0x70U)))
                value |= (byte & 0x7FU) << (i * 7);
            else if (byte & 0x7FU) {
                valid = false;
                return 0;
            }
            if (!(byte & 0x80U))
                return value;
        }
        valid = false;
        return 0;
    }

    void byteAlign() {
        while (valid && (pos & 7))
            bit();
    }

    void skipBits(size_t n) {
        if (!valid || n > remainingBits()) {
            valid = false;
            return;
        }
        pos += n;
    }
};

struct NVAV1TrackerState {
    NVAV1SeqHeader seq {};
    NVAV1RefSlot refs[kNVAV1Refs] {};
    uint16_t currentFrameId = 0;
    uint8_t started = 0;
    uint8_t displayTurn = 0;
};

class NVAV1Tracker {
    NVAV1TrackerState st {};

    bool parseFrameHeader(const uint8_t *buf, size_t n, uint16_t layerMask, NVAV1Frame &f, size_t &headerBytes);
    bool parseTileGroup(
        const uint8_t *buf, size_t n, bool hasFrameHeader, NVAV1Frame &f, uint8_t *tileOut, uint32_t tileCap);
    bool planFrame(const NVAV1Frame &f, const NVAV1Admit &session, NVAV1Plan &plan) const;
    void commit(const NVAV1Frame &f, const NVAV1Plan &plan);

public:
    NVAV1Tracker() = default;
    explicit NVAV1Tracker(const NVAV1SeqHeader &seq) { st.seq = seq; }
    const NVAV1TrackerState &state() const { return st; }

    void invalidateReferences(uint8_t mask) {
        for (unsigned i = 0; i < kNVAV1Refs; ++i)
            if (mask & (1U << i))
                st.refs[i].valid = 0;
    }

    enum class ParseStage { Obu, FrameHeader, Tiles, FramePlan };
    bool admit(uint8_t *stream,
               uint32_t bytes,
               const NVAV1Admit &session,
               NVAV1Frame &f,
               NVAV1Plan &plan,
               ParseStage *failure = nullptr);
};

static inline uint64_t nvAV1Align(uint64_t n, uint64_t a) { return (n + a - 1) & ~(a - 1); }

struct NVAV1Layout {
    uint32_t alignedW, alignedH, bps, pitch, displaySlots;
    uint64_t lumaBytes, chromaBytes, stride, dpbBytes;
    uint64_t cdfOffset[kNVAV1DpbSlots];
    uint64_t segOffset[kNVAV1DpbSlots];
    uint64_t mvOffset[kNVAV1DpbSlots];
    uint64_t segBytes, mvBytes;
    uint64_t filterOffset;
    uint64_t fltTopOff, fltVertOff, cdefVertOff, lrVertOff, husVertOff, fgsVertOff;
    uint64_t filterBytes;
    uint32_t scratchSplit;
    uint64_t intraTopOffset, intraTopBytes;
    uint64_t bytes;

    bool derive(uint32_t w, uint32_t h, uint32_t depth, bool grain, uint32_t cls) {
        if (!w || !h || w > kNVAV1MaxDimension || h > kNVAV1MaxDimension || (depth != 8 && depth != 10))
            return false;
        alignedW = static_cast<uint32_t>(nvAV1Align(w, 128));
        alignedH = static_cast<uint32_t>(nvAV1Align(h, 128));
        bps = depth > 8 ? 2U : 1U;
        pitch = alignedW * bps;
        lumaBytes = nvAV1Align(static_cast<uint64_t>(pitch) * alignedH + 65536, 4096);
        chromaBytes = nvAV1Align(static_cast<uint64_t>(pitch) * (alignedH / 2) + 65536, 4096);
        stride = lumaBytes + chromaBytes;
        displaySlots = grain ? kNVAV1MaxDisplaySlots : 0;
        dpbBytes = stride * (kNVAV1DpbSlots + displaySlots);

        uint64_t cursor = dpbBytes;
        for (unsigned i = 0; i < kNVAV1DpbSlots; ++i) {
            cdfOffset[i] = cursor;
            cursor += nvAV1Align(kNVAV1ProbBufBytes, 4096);
        }
        const int width = static_cast<int>(w), height = static_cast<int>(h);
        segBytes = static_cast<uint64_t>(AV1_SEGMENT_ID_BUF_SIZE(width, height));
        for (unsigned i = 0; i < kNVAV1DpbSlots; ++i) {
            segOffset[i] = cursor;
            cursor += segBytes;
        }
        mvBytes = static_cast<uint64_t>(AV1_TEMPORAL_MV_BUF_SIZE(width, height));
        for (unsigned i = 0; i < kNVAV1DpbSlots; ++i) {
            mvOffset[i] = cursor;
            cursor += mvBytes;
        }

        filterOffset = cursor;
        fltTopOff = 0;
        fltVertOff = static_cast<uint64_t>(AV1_DBLK_TOP_BUF_SIZE(width));
        cdefVertOff = fltVertOff + static_cast<uint64_t>(AV1_DBLK_LEFT_BUF_SIZE(height));
        husVertOff = cdefVertOff + static_cast<uint64_t>(AV1_CDEF_LEFT_BUF_SIZE(height));
        lrVertOff = husVertOff + static_cast<uint64_t>(AV1_HUS_LEFT_BUF_SIZE(height));
        fgsVertOff = lrVertOff + static_cast<uint64_t>(AV1_LR_LEFT_BUF_SIZE(height));
        filterBytes = fgsVertOff + static_cast<uint64_t>(AV1_FGS_LEFT_BUF_SIZE(height));
        if (nvVideoNeedsCfScratch(cls)) {
            const uint32_t units = alignedW / 64 + 2;
            scratchSplit = NVDEC_ALIGN(128 * units);
            cursor += filterBytes + scratchSplit + 512 * units;
        } else {
            filterBytes = nvAV1Align(filterBytes, 4096);
            cursor += filterBytes;
        }

        intraTopOffset = cursor;
        intraTopBytes = AV1_INTRA_TOP_BUF_SIZE;
        cursor += intraTopBytes;

        bytes = nvAV1Align(cursor, 65536);
        return bytes <= kNVAV1MaxDpbAndScratchBytes;
    }
};

struct NVAV1GrainScratch {
    int16_t luma[73][82];
    int16_t cb[38][44];
    int16_t cr[38][44];
};

static_assert(sizeof(nvdec_av1_pic_s) == 0x23c && sizeof(AV1FilmGrainMemory) == 13056);
static_assert(sizeof(AV1TileInfo_OLD) == 16 &&
              offsetof(AV1TileInfo_OLD, tile_start_b0) == 2 &&
              offsetof(AV1TileInfo_OLD, tile_end_b0) == 6);

struct NVVideoAv1Upload {
    alignas(256) nvdec_av1_pic_s pic;
    uint32_t extension[2], scratchOffset;
    alignas(256) AV1TileInfo_OLD tileInfo[AV1_MAX_TILES];
    alignas(256) int32_t globalModel[7][8];
    alignas(256) AV1FilmGrainMemory filmGrain;
    alignas(256) uint8_t probInit[16384];
    alignas(256) uint32_t commands[128];
    alignas(256) uint32_t completed;
    alignas(4096) nvdec_status_s status;

    void pack(const NVAV1Frame &f,
              const NVAV1TrackerState &st,
              const NVAV1Plan &plan,
              const NVAV1Layout &l,
              NVAV1GrainScratch &grainScratch,
              uint32_t cls);
    uint32_t encode(
        const NVAV1Plan &plan, const NVAV1Layout &l, uint64_t upload, uint64_t stream, uint64_t area, uint32_t cls);
};
static_assert((offsetof(NVVideoAv1Upload, pic) & 255U) == 0);
static_assert(offsetof(NVVideoAv1Upload, extension) == 0x23c &&
              offsetof(NVVideoAv1Upload, scratchOffset) == 0x244 &&
              offsetof(NVVideoAv1Upload, tileInfo) == 0x300);
static_assert((offsetof(NVVideoAv1Upload, globalModel) & 255U) == 0);
static_assert((offsetof(NVVideoAv1Upload, filmGrain) & 255U) == 0);
static_assert((offsetof(NVVideoAv1Upload, probInit) & 255U) == 0);
static_assert((offsetof(NVVideoAv1Upload, commands) & 255U) == 0);
static_assert((offsetof(NVVideoAv1Upload, completed) & 255U) == 0);
static_assert((offsetof(NVVideoAv1Upload, status) & 255U) == 0);
static_assert(sizeof(NVVideoAv1Upload) % 4096 == 0 && sizeof(NVVideoAv1Upload) <= 65536);
static_assert(sizeof(NVVideoAv1Upload) - offsetof(NVVideoAv1Upload, status) >= 64);

void nvAV1GenerateFilmGrain(const NVAV1FilmGrain &fg,
                            uint8_t bitDepth,
                            AV1FilmGrainMemory &out,
                            NVAV1GrainScratch &scratch);

void nvAV1FillDefaultProbs(uint8_t (&probBuf)[16384], uint8_t baseQIdx);

#endif
