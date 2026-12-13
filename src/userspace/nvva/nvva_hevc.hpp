//
// nvva_hevc.hpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//
// RPS and slice header handling adapted from mickys/nvenc (MIT), see NOTICE-nvenc-MIT.txt.
//

#ifndef nvva_hevc_hpp
#define nvva_hevc_hpp

#include <NVGeForce/NVVideoHEVC.hpp>
#include <stddef.h>
#include <stdint.h>

struct NVVAHevcSlice {
    const uint8_t *nal;
    uint32_t length;
};

struct NVVAHevcInput {
    const uint8_t *sps, *pps;
    const NVVAHevcSlice *slices;
    uint32_t sliceCount;
};

struct NVVAHevcFormat {
    uint32_t width, height;
    uint32_t bitDepth;
    uint32_t maxDecBuffering;
};

class NVVAHEVC {
    bool started = false;
    uint16_t width = 0, height = 0;
    uint8_t bitDepth = 0, slotCount = 0;
    int32_t slotPoc[kNVHEVCMaxSlots] {};
    uint16_t kept = 0;
    int32_t prevLsb = 0, prevMsb = 0;

public:
    static bool readFormat(const uint8_t *sps, NVVAHevcFormat &format);
    static bool packScaling(const uint8_t *sps, const uint8_t *pps, uint8_t *out);
    bool build(const NVVAHevcInput &input, NVHEVCPicture &picture, uint8_t *stream, size_t capacity, size_t &length);
    bool active() const { return started; }
    uint32_t sessionWidth() const { return width; }
    uint32_t sessionHeight() const { return height; }
    uint32_t sessionDepth() const { return bitDepth; }
    uint16_t keptMask() const { return kept; }
    int32_t keptPoc(unsigned slot) const { return slot < kNVHEVCMaxSlots ? slotPoc[slot] : 0; }
};

#endif
