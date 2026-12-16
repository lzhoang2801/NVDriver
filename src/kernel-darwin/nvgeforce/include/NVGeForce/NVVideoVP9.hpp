//
// NVVideoVP9.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideovp9_hpp
#define nvgeforce_nvvideovp9_hpp

#include <stddef.h>
#include <stdint.h>
#include <string.h>

static constexpr uint32_t kNVVP9MaxDimension = 4096;
static constexpr uint32_t kNVVP9Refs = 8;
static constexpr uint32_t kNVVP9Slots = 10;
static constexpr uint32_t kNVVP9MaxTileCols = 64;
static constexpr uint32_t kNVVP9MaxTileRows = 4;
static constexpr uint32_t kNVVP9MaxStream = 24U << 20;
static constexpr uint64_t kNVVP9MaxSessionBytes = 512ULL << 20;

enum NVVP9FrameType : uint8_t { kNVVP9Key = 0, kNVVP9NonKey = 1 };
enum NVVP9Filter : uint8_t {
    kNVVP9EightTap = 0,
    kNVVP9Smooth = 1,
    kNVVP9Sharp = 2,
    kNVVP9Bilinear = 3,
    kNVVP9Switchable = 4
};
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

static inline bool nvValidateVP9Picture(const NVVP9Picture &p, uint64_t streamBytes) {
    if (!p.width ||
        !p.height ||
        p.width > kNVVP9MaxDimension ||
        p.height > kNVVP9MaxDimension ||
        p.sessionWidth < p.width ||
        p.sessionHeight < p.height ||
        p.sessionWidth > kNVVP9MaxDimension ||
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

#endif
