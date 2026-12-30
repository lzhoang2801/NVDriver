//
// nvva_encode.hpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#pragma once

#include "nvva_avd_abi.hpp"
#include <NVGeForce/NVVideoEncode.hpp>

namespace nvva::avd {
static constexpr uint32_t avcEncodeSelector = 0x800;
static constexpr uint32_t hevcEncodeSelector = 0x1000;

static inline uint32_t encodeCodec(const Function &f) {
    if (f.kind != 0x20 || f.engine)
        return 0;
    return f.selector == avcEncodeSelector    ? kNVVideoCodecH264
           : f.selector == hevcEncodeSelector ? kNVVideoCodecHEVC
                                              : 0;
}

struct EncodeFrame {
    NVEncodePicture pic {};
    bool callerIdr = false;
    IOSurfaceRef surface = nullptr;
    uint32_t index = 0, read = 0;
    uint32_t *stats = nullptr;
    uint32_t *avcWrite = nullptr;
    uint64_t *hevcWrite = nullptr;

    bool parse(const Command &c, uint32_t width, uint32_t height, uint32_t depth, uint32_t capacity);
    bool publish(uint8_t *buffer,
                 const uint8_t *headers,
                 uint32_t prefix,
                 const uint8_t *data,
                 const NVEncodeResult &result) const;
};

uint32_t encodeHeaders(const NVEncodePicture &p, bool fullRange, uint8_t *buffer, uint32_t capacity, uint32_t cls);
}
