//
// nvva_h264.hpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvva_h264_hpp
#define nvva_h264_hpp

#include <NVGeForce/NVVideoH264.hpp>
#include <stddef.h>

class NVVAH264 {
    uint8_t sequenceID = 0, profile = 0;
    NVH264Picture defaults {};
    uint32_t ppsID = 0;
    uint32_t sequenceFrame = 0;
    int32_t prevPoc = 0;
    uint16_t prevFrame = 0;
    bool configured = false;
    bool started = false;
    bool gapsAllowed = false;
    uint8_t recovery = 0;
    bool prevWasRef = false;

public:
    bool configureAVD(const uint32_t *sps, const uint32_t *pps);
    const NVH264Picture &format() const { return defaults; }
    bool parse(
        const uint8_t *input, size_t length, NVH264Picture &picture, uint8_t *stream, size_t capacity, int32_t top);
};

#endif
