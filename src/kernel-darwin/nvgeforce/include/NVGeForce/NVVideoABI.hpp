//
// NVVideoABI.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideoabi_hpp
#define nvgeforce_nvvideoabi_hpp

#include <stddef.h>
#include <stdint.h>

enum NVVideoCodec : uint32_t {
    kNVVideoCodecH264 = 1U << 0,
    kNVVideoCodecHEVC = 1U << 1,
    kNVVideoCodecVP8 = 1U << 2,
    kNVVideoCodecVP9 = 1U << 3,
    kNVVideoCodecAV1 = 1U << 4,
};

static constexpr uint16_t kNVVideoDecode = 0x8002U;
static constexpr uint16_t kNVVideoDecodeRetire = 0x8003U;
static constexpr uint16_t kNVVideoEncode = 0x8004U;
static constexpr uint16_t kNVVideoEncodeRetire = 0x8005U;
static constexpr uint32_t kNVVideoDepth = 3;
static constexpr uint32_t kNVVideoOutputCount = 6;
static constexpr uint32_t kNVVideoMaxStream = 24U << 20;

struct NVVideoRequest {
    uint32_t inputResource;
    uint32_t inputOffset;
    uint32_t inputBytes;
    uint32_t lumaResource;
    uint32_t chromaResource;
    uint32_t fenceIndex;
    uint32_t codec;
    uint32_t decodeHeaderBytes;
};

static_assert(sizeof(NVVideoRequest) == 32 && offsetof(NVVideoRequest, codec) == 24);
static constexpr uint16_t kNVVideoRequestDwords = 2 + sizeof(NVVideoRequest) / sizeof(uint32_t);

template <size_t N>
static inline bool nvVideoSliceBounds(const uint32_t (&offsets)[N], unsigned count, uint32_t bytes) {
    if (!count || count >= N || offsets[0] || offsets[count] > bytes || bytes > kNVVideoMaxStream)
        return false;
    for (unsigned i = 0; i < count; ++i)
        if (offsets[i] >= offsets[i + 1])
            return false;
    return true;
}

static constexpr uint32_t kNVEncodeNoRef = UINT32_MAX;
enum NVEncodeRate : uint32_t { kNVEncodeCQP, kNVEncodeVBR, kNVEncodeCBR };

struct NVEncodePicture {
    uint32_t codec, width, height, depth, profile, level, cabac;
    uint32_t idr, qp, reference, capacity;
    uint32_t rate, fps, gop, bitrate, peak, vbv, nonReference;
};
static_assert(sizeof(NVEncodePicture) == 72);

struct NVEncodeHistory {
    uint32_t skipped;
    uint32_t gap;

    void advance(const NVEncodePicture &p) {
        if (p.idr)
            skipped = 0;
        skipped += p.nonReference;
        gap = p.nonReference ? gap + 1 : 0;
    }
};

struct NVEncodeResult {
    uint32_t bytes, cost, qp;
};

static_assert(sizeof(NVEncodeResult) == 12);

#endif
