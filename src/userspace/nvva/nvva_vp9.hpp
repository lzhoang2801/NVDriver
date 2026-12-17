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

#include "nvva_avd_abi.hpp"

namespace nvva::vp9 {

static constexpr size_t hdrShowExisting = 0x00, hdrCompressedSize = 0x02, hdrRefresh = 0x04, hdrFrameType = 0x05,
                        hdrShowFrame = 0x06, hdrErrorResilient = 0x07, hdrIntraOnly = 0x08, hdrRefIdx = 0x0e,
                        hdrProfile = 0x48, hdrBitDepth = 0x49, hdrWidth = 0x4c, hdrHeight = 0x50,
                        hdrUncompressedSize = 0x1238;

static inline uint32_t readLE(const uint8_t *p, unsigned bytes) {
    uint32_t v = 0;
    for (unsigned i = 0; i < bytes; ++i)
        v |= static_cast<uint32_t>(p[i]) << (8 * i);
    return v;
}

enum class Build { Ok, ShowExisting, Invalid };

static inline Build build(const avd::Vp9Picture &pic,
                          const uint8_t *stream,
                          uint32_t streamBytes,
                          uint32_t sessionWidth,
                          uint32_t sessionHeight,
                          uint32_t sessionDepth,
                          NVVP9Picture &out,
                          const uint8_t *&frame) {
    memset(&out, 0, sizeof(out));
    frame = nullptr;
    const uint8_t *f = pic.frame;
    if (!stream ||
        !f ||
        f < stream ||
        static_cast<uint64_t>(f - stream) > streamBytes ||
        !pic.frameSize ||
        pic.frameSize > streamBytes - static_cast<uint64_t>(f - stream) ||
        pic.frameSize > kNVVP9MaxStream ||
        !sessionWidth ||
        !sessionHeight ||
        sessionWidth > kNVVP9MaxDimension ||
        sessionHeight > kNVVP9MaxDimension)
        return Build::Invalid;
    const uint8_t *h = pic.hdr;
    if (h[hdrShowExisting])
        return Build::ShowExisting;
    const uint32_t width = readLE(h + hdrWidth, 4), height = readLE(h + hdrHeight, 4);
    if (!width || !height || width > sessionWidth || height > sessionHeight)
        return Build::Invalid;
    out.sessionWidth = static_cast<uint16_t>(sessionWidth);
    out.sessionHeight = static_cast<uint16_t>(sessionHeight);
    out.width = static_cast<uint16_t>(width);
    out.height = static_cast<uint16_t>(height);
    out.profile = h[hdrProfile];
    out.bitDepth = h[hdrBitDepth];
    out.frameType = h[hdrFrameType];
    out.showFrame = h[hdrShowFrame];
    out.errorResilient = h[hdrErrorResilient];
    const bool key = out.frameType == kNVVP9Key;
    out.intraOnly = key || out.showFrame ? 0 : h[hdrIntraOnly];
    out.refreshFlags = key ? 0xff : h[hdrRefresh];
    if (out.frameType != kNVVP9Key && !out.intraOnly)
        for (unsigned i = 0; i < 3; ++i)
            out.refIdx[i] = h[hdrRefIdx + i];
    out.uncompressedBytes = h[hdrUncompressedSize];
    out.compressedBytes = readLE(h + hdrCompressedSize, 2);
    out.frameBytes = pic.frameSize;
    if (out.bitDepth != sessionDepth || !nvValidateVP9Picture(out, pic.frameSize))
        return Build::Invalid;
    frame = f;
    return Build::Ok;
}

}

#endif
