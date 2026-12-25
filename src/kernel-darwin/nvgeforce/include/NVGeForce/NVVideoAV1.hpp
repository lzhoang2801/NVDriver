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

static constexpr uint32_t kNVAV1MaxDimension = 8192;
static constexpr uint32_t kNVAV1MinDimension = 16;
static constexpr uint32_t kNVAV1Refs = 8;
static constexpr uint32_t kNVAV1DpbSlots = 9;
static constexpr uint32_t kNVAV1DisplaySlot = 9;
// Film grain output rotates over the display slots, so a copy still reading one does not hold back the next frame.
static constexpr uint32_t kNVAV1MaxDisplaySlots = 2;
static constexpr uint32_t kNVAV1MaxTileCols = 64;
static constexpr uint32_t kNVAV1MaxTileRows = 64;
static constexpr uint32_t kNVAV1MaxTiles = 256;
static constexpr uint32_t kNVAV1MaxStream = 24U << 20;
static constexpr uint64_t kNVAV1MaxSessionBytes = 1024ULL << 20;
static constexpr uint32_t kNVAV1ProbBufBytes = 131072;

enum NVAV1FrameType : uint8_t {
    kNVAV1KeyFrame = 0,
    kNVAV1InterFrame = 1,
    kNVAV1IntraOnlyFrame = 2,
    kNVAV1SwitchFrame = 3,
};

enum NVAV1Flags : uint8_t {
    kNVAV1FlagApplyFilmGrain = 1U << 0,
    kNVAV1FlagResetSession = 1U << 1,
};

struct NVAV1Picture {
    uint16_t sessionWidth, sessionHeight;
    uint16_t width, height;
    uint8_t profile, bitDepth, flags, reserved0;
    uint32_t streamBytes;
    uint32_t reserved[12];
};
static_assert(sizeof(NVAV1Picture) == 64);

static inline bool nvValidateAV1Picture(const NVAV1Picture &p, uint64_t streamBytes) {
    if (!p.sessionWidth ||
        !p.sessionHeight ||
        p.sessionWidth > kNVAV1MaxDimension ||
        p.sessionHeight > kNVAV1MaxDimension ||
        p.width > p.sessionWidth ||
        p.height > p.sessionHeight)
        return false;
    if (p.profile != 0 || (p.bitDepth != 8 && p.bitDepth != 10))
        return false;
    if ((p.flags & ~(kNVAV1FlagApplyFilmGrain | kNVAV1FlagResetSession)) || p.reserved0)
        return false;
    for (unsigned i = 0; i < 12; ++i)
        if (p.reserved[i])
            return false;
    if (!p.streamBytes || p.streamBytes != streamBytes || p.streamBytes > kNVAV1MaxStream)
        return false;
    return true;
}

#endif
