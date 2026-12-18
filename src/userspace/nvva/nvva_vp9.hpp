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

enum class Build { Ok, ShowExisting, Invalid };

struct State {
    uint16_t refWidth[kNVVP9Refs] {};
    uint16_t refHeight[kNVVP9Refs] {};
    uint8_t bitDepth = 0;
    bool started = false;
};

class BitReader {
    const uint8_t *data;
    size_t size;
    size_t pos = 0;
    bool valid = true;

public:
    BitReader(const uint8_t *p, size_t n) : data(p), size(n) {}
    bool ok() const { return valid; }
    size_t position() const { return pos; }

    unsigned bit() {
        if (!valid || !data || (pos >> 3) >= size) {
            valid = false;
            return 0;
        }
        const unsigned v = (data[pos >> 3] >> (7u - (pos & 7u))) & 1u;
        ++pos;
        return v;
    }

    uint32_t read(unsigned n) {
        if (n > 32u) {
            valid = false;
            return 0;
        }
        uint32_t v = 0;
        for (unsigned i = 0; i < n; ++i)
            v = (v << 1) | bit();
        return v;
    }

    bool syncCode() {
        const uint32_t a = read(8), b = read(8), c = read(8);
        return valid && a == 0x49u && b == 0x83u && c == 0x42u;
    }

    bool readColorConfig(uint8_t profile, uint8_t &bitDepth) {
        bitDepth = profile >= 2u ? (bit() ? 12u : 10u) : 8u;
        const uint32_t colorSpace = read(3);
        if (colorSpace == 7u)
            return false;
        (void)bit();
        if (profile == 1u || profile == 3u)
            return false;
        return valid;
    }
};

static inline Build build(State &state,
                          const avd::Vp9Picture &pic,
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

    // Ignore pic.hdr and read the standard VP9 uncompressed header from the bitstream.
    BitReader r(f, pic.frameSize);
    if (r.read(2) != 2u)
        return Build::Invalid;
    uint8_t profile = static_cast<uint8_t>(r.bit());
    profile |= static_cast<uint8_t>(r.bit() << 1);
    if (profile == 3u && r.bit())
        return Build::Invalid;
    if (r.bit()) {
        (void)r.read(3);
        return r.ok() ? Build::ShowExisting : Build::Invalid;
    }

    const uint8_t frameType = static_cast<uint8_t>(r.bit());
    const uint8_t showFrame = static_cast<uint8_t>(r.bit());
    const uint8_t errorResilient = static_cast<uint8_t>(r.bit());
    uint8_t intraOnly = 0;
    uint8_t bitDepth = state.bitDepth;
    uint8_t refreshFlags = 0;
    uint8_t refIdx[3] {};
    uint32_t width = 0;
    uint32_t height = 0;

    if (frameType == kNVVP9Key) {
        if (!r.syncCode() || !r.readColorConfig(profile, bitDepth))
            return Build::Invalid;
        width = r.read(16) + 1u;
        height = r.read(16) + 1u;
        if (r.bit()) {
            (void)r.read(16);
            (void)r.read(16);
        }
        refreshFlags = 0xffu;
    } else {
        intraOnly = showFrame ? 0u : static_cast<uint8_t>(r.bit());
        if (!state.started && !intraOnly)
            return Build::Invalid;
        if (!errorResilient)
            (void)r.read(2);
        if (intraOnly) {
            if (!r.syncCode())
                return Build::Invalid;
            if (profile > 0u) {
                if (!r.readColorConfig(profile, bitDepth))
                    return Build::Invalid;
            } else {
                bitDepth = 8u;
            }
            refreshFlags = static_cast<uint8_t>(r.read(8));
            width = r.read(16) + 1u;
            height = r.read(16) + 1u;
            if (r.bit()) {
                (void)r.read(16);
                (void)r.read(16);
            }
        } else {
            refreshFlags = static_cast<uint8_t>(r.read(8));
            for (unsigned i = 0; i < 3u; ++i) {
                refIdx[i] = static_cast<uint8_t>(r.read(3));
                (void)r.bit();
            }
            bool found = false;
            for (unsigned i = 0; i < 3u && !found; ++i) {
                if (r.bit()) {
                    found = true;
                    width = state.refWidth[refIdx[i]];
                    height = state.refHeight[refIdx[i]];
                }
            }
            if (!found) {
                width = r.read(16) + 1u;
                height = r.read(16) + 1u;
            }
            if (r.bit()) {
                (void)r.read(16);
                (void)r.read(16);
            }
            (void)r.bit();
            if (!r.bit())
                (void)r.read(2);
        }
    }

    if (!r.ok() || !width || !height || width > sessionWidth || height > sessionHeight)
        return Build::Invalid;

    if (!errorResilient) {
        (void)r.bit();
        (void)r.bit();
    }
    (void)r.read(2);

    (void)r.read(6);
    (void)r.read(3);
    if (r.bit() && r.bit()) {
        for (unsigned i = 0; i < 4u; ++i)
            if (r.bit())
                (void)r.read(7);
        for (unsigned i = 0; i < 2u; ++i)
            if (r.bit())
                (void)r.read(7);
    }

    (void)r.read(8);
    for (unsigned i = 0; i < 3u; ++i)
        if (r.bit())
            (void)r.read(5);

    if (r.bit()) {
        if (r.bit()) {
            for (unsigned i = 0; i < 7u; ++i)
                if (r.bit())
                    (void)r.read(8);
            if (r.bit()) {
                for (unsigned i = 0; i < 3u; ++i)
                    if (r.bit())
                        (void)r.read(8);
            }
        }
        if (r.bit()) {
            static constexpr uint8_t bitsFor[4] {8, 6, 2, 0};
            static constexpr uint8_t signedFor[4] {1, 1, 0, 0};
            (void)r.bit();
            for (unsigned i = 0; i < 8u; ++i) {
                for (unsigned j = 0; j < 4u; ++j) {
                    if (r.bit()) {
                        (void)r.read(bitsFor[j]);
                        if (signedFor[j])
                            (void)r.bit();
                    }
                }
            }
        }
    }

    const uint32_t miCols = (width + 7u) >> 3;
    const uint32_t sb64Cols = (miCols + 7u) >> 3;
    unsigned minLog2 = 0;
    while ((64u << minLog2) < sb64Cols)
        ++minLog2;
    unsigned maxLog2 = 1;
    while ((sb64Cols >> maxLog2) >= 4u)
        ++maxLog2;
    --maxLog2;
    unsigned colsLog2 = minLog2;
    while (colsLog2 < maxLog2 && r.bit())
        ++colsLog2;
    if (r.bit())
        (void)r.bit();

    const uint32_t compressedBytes = r.read(16);
    const uint32_t uncompressedBytes = static_cast<uint32_t>((r.position() + 7u) >> 3);
    if (!r.ok())
        return Build::Invalid;

    out.sessionWidth = static_cast<uint16_t>(sessionWidth);
    out.sessionHeight = static_cast<uint16_t>(sessionHeight);
    out.width = static_cast<uint16_t>(width);
    out.height = static_cast<uint16_t>(height);
    out.profile = profile;
    out.bitDepth = bitDepth;
    out.frameType = frameType;
    out.showFrame = showFrame;
    out.errorResilient = errorResilient;
    out.intraOnly = intraOnly;
    out.refreshFlags = refreshFlags;
    for (unsigned i = 0; i < 3u; ++i)
        out.refIdx[i] = refIdx[i];
    out.uncompressedBytes = uncompressedBytes;
    out.compressedBytes = compressedBytes;
    out.frameBytes = pic.frameSize;
    if (out.bitDepth != sessionDepth || !nvValidateVP9Picture(out, pic.frameSize))
        return Build::Invalid;

    if (frameType == kNVVP9Key || intraOnly) {
        state.started = true;
        state.bitDepth = bitDepth;
    }
    for (unsigned i = 0; i < kNVVP9Refs; ++i) {
        if ((refreshFlags >> i) & 1u) {
            state.refWidth[i] = out.width;
            state.refHeight[i] = out.height;
        }
    }
    frame = f;
    return Build::Ok;
}

}

#endif
