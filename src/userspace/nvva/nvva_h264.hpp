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

struct NVH264Slice;

struct NVH264Dpb {
    NVH264Reference refs[16];
    int32_t prevPoc2;
    uint16_t frame;
    uint8_t count, longLimit, recovery;

    int64_t nextPoc2(const NVH264Picture &p) const;
    bool fillGaps(const NVH264Picture &p);
    void writeReferences(NVH264Picture &p) const;
    bool commit(const NVH264Picture &p, const NVH264Slice &first);
};

class NVVAH264 {
    uint8_t sequenceID = 0, profile = 0;
    NVH264Picture defaults {};
    uint32_t ppsID = 0;
    int32_t prevPoc = 0;
    NVH264Dpb dpb {};
    bool configured = false;
    bool gapsAllowed = false;

public:
    bool configureAVD(const uint32_t *sps, const uint32_t *pps);
    const NVH264Picture &format() const { return defaults; }
    bool parse(
        const uint8_t *input, size_t length, NVH264Picture &picture, uint8_t *stream, size_t capacity, int32_t top);
};

#endif
