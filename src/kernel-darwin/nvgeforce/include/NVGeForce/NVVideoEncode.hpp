//
// NVVideoEncode.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideoencode_hpp
#define nvgeforce_nvvideoencode_hpp

#include "NVVideoCapabilities.hpp"
#include <string.h>

static inline bool nvEncodeDimensions(uint32_t codec, uint32_t width, uint32_t height) {
    const unsigned max = 4096;
    return (codec == kNVVideoCodecH264 || codec == kNVVideoCodecHEVC) &&
           width >= 144 &&
           width <= max &&
           height >= 64 &&
           height <= max &&
           !((width | height) & 1);
}

struct NVEncodeLevelLimit {
    uint32_t idc, picture, perSecond, kbps;
};

static constexpr NVEncodeLevelLimit kNVEncodeAVCLevels[] {
    {10, 99, 1485, 64},
    {11, 396, 3000, 192},
    {12, 396, 6000, 384},
    {13, 396, 11880, 768},
    {20, 396, 11880, 2000},
    {21, 792, 19800, 4000},
    {22, 1620, 20250, 4000},
    {30, 1620, 40500, 10000},
    {31, 3600, 108000, 14000},
    {32, 5120, 216000, 20000},
    {40, 8192, 245760, 20000},
    {41, 8192, 245760, 50000},
    {42, 8704, 522240, 50000},
    {50, 22080, 589824, 135000},
    {51, 36864, 983040, 240000},
    {52, 36864, 2073600, 240000},
    {60, 139264, 4177920, 240000},
    {61, 139264, 8355840, 480000},
    {62, 139264, 16711680, 800000},
};

static constexpr NVEncodeLevelLimit kNVEncodeHEVCLevels[] {
    {30, 36864, 552960, 128},
    {60, 122880, 3686400, 1500},
    {63, 245760, 7372800, 3000},
    {90, 552960, 16588800, 6000},
    {93, 983040, 33177600, 10000},
    {120, 2228224, 66846720, 12000},
    {123, 2228224, 133693440, 20000},
    {150, 8912896, 267386880, 25000},
    {153, 8912896, 534773760, 40000},
    {156, 8912896, 1069547520, 60000},
    {180, 35651584, 1069547520, 60000},
    {183, 35651584, 2139095040, 120000},
    {186, 35651584, 4278190080U, 240000},
};

static inline bool nvEncodeLevel(uint32_t codec, uint32_t level) {
    if (codec == kNVVideoCodecHEVC) {
        for (const auto &e : kNVEncodeHEVCLevels)
            if (level == e.idc)
                return true;
    } else if (codec == kNVVideoCodecH264) {
        for (const auto &e : kNVEncodeAVCLevels)
            if (level == e.idc)
                return true;
    }
    return false;
}

static inline uint32_t nvEncodeMinimumLevel(const NVEncodePicture &p) {
    if (!nvEncodeDimensions(p.codec, p.width, p.height) || !p.fps || p.fps > 240)
        return 0;
    const bool h = p.codec == kNVVideoCodecHEVC;
    const uint32_t w = h ? (p.width + 31) & ~31U : (p.width + 15) / 16;
    const uint32_t y = h ? (p.height + 31) & ~31U : (p.height + 15) / 16;
    const uint32_t picture = w * y;
    const uint64_t perSecond = uint64_t(picture) * p.fps;
    const auto bitrate = p.peak > p.bitrate ? p.peak : p.bitrate;
    const uint32_t factor = !h && p.profile == 100 ? 1250 : 1000;
    auto fits = [&](const NVEncodeLevelLimit &e) {
        return picture <= e.picture &&
               w * w <= 8 * e.picture &&
               y * y <= 8 * e.picture &&
               perSecond <= e.perSecond &&
               bitrate <= e.kbps * factor;
    };
    if (h) {
        for (const auto &e : kNVEncodeHEVCLevels)
            if (fits(e))
                return e.idc;
    } else {
        for (const auto &e : kNVEncodeAVCLevels)
            if (fits(e))
                return e.idc;
    }
    return 0;
}

static inline uint32_t nvEncodeLevelForPicture(const NVEncodePicture &p) {
    if (!nvEncodeDimensions(p.codec, p.width, p.height) ||
        !p.fps ||
        p.fps > 240 ||
        (p.level && !nvEncodeLevel(p.codec, p.level)))
        return 0;
    const uint32_t minimum = nvEncodeMinimumLevel(p);
    if (!minimum)
        return p.codec == kNVVideoCodecHEVC ? 186 : 0;
    return p.level > minimum ? p.level : minimum;
}

static inline bool nvTu10xFormat(const NVEncodePicture &p) {
    if (!p.level || p.level != nvEncodeLevelForPicture(p) || p.cabac > 1)
        return false;
    if (p.codec == kNVVideoCodecH264)
        return p.depth == 8 && ((p.profile == 66 && !p.cabac) || p.profile == 77 || (p.profile == 100 && p.cabac));
    return p.cabac && ((p.depth == 8 && p.profile == 1) || (p.depth == 10 && p.profile == 2));
}

static inline bool nvEncodeQPValid(const NVEncodePicture &p) {
    return p.qp <= 51 || (p.codec == kNVVideoCodecHEVC && p.depth == 10 && p.qp >= UINT32_MAX - 11);
}

static inline bool nvTu10xSupported(const NVEncodePicture &p) {
    return nvTu10xFormat(p) &&
           p.rate == kNVEncodeCQP &&
           p.idr <= 1 &&
           nvEncodeQPValid(p) &&
           p.bitrate <= (p.codec == kNVVideoCodecHEVC ? 240000000U
                         : p.profile == 100           ? 1000000000U
                                                      : 800000000U) &&
           !p.peak &&
           !p.vbv;
}

static inline uint32_t nvEncodeTimer(bool hevc, uint32_t pixels) {
    constexpr uint32_t hd = 1280 * 720, full = 1920 * 1080, uhd = 3840 * 2160;
    constexpr uint32_t floor = 165888000, middle = 376012800, high = 1200000000;
    const uint32_t slope = hevc ? 184 : 180;
    if (pixels <= hd)
        return pixels * slope < floor ? floor : pixels * slope;
    const uint32_t start = pixels <= full ? hd : full;
    const uint32_t end = pixels <= full ? full : uhd;
    const uint32_t a = pixels <= full ? hd * slope : middle;
    const uint32_t b = pixels <= full ? middle : high;
    const uint64_t value = a + (uint64_t(pixels - start) * (b - a) + end - start - 1) / (end - start);
    return value > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(value);
}

static inline bool nvEncodeEnvelope(const NVVideoRequest &r, uint32_t mask, uint64_t frame, bool retire) {
    if (!r.inputResource ||
        r.inputOffset ||
        r.decodeHeaderBytes ||
        !nvVideoSingleCodec(r.codec) ||
        !(mask & r.codec) ||
        r.fenceIndex != frame % kNVVideoDepth)
        return false;
    if (retire)
        return !r.lumaResource &&
               !r.chromaResource &&
               r.inputBytes > sizeof(NVEncodeResult) &&
               r.inputBytes <= sizeof(NVEncodeResult) + (128U << 20);
    return r.inputBytes == sizeof(NVEncodePicture) &&
           r.lumaResource &&
           r.chromaResource &&
           r.lumaResource != r.chromaResource &&
           r.inputResource != r.lumaResource &&
           r.inputResource != r.chromaResource;
}

static inline bool nvEncodeFields(const NVEncodePicture &p, uint32_t codec, uint64_t frame, uint32_t cls) {
    const auto *policy = nvVideoEncodeClass(cls);
    if (!policy || !(policy->mask & codec))
        return false;
    const bool tu = policy->tu10x();
    if (p.codec != codec ||
        !nvEncodeDimensions(codec, p.width, p.height) ||
        !nvEncodeLevel(codec, p.level) ||
        p.nonReference > 1 ||
        (p.nonReference && (codec != kNVVideoCodecHEVC || p.idr)) ||
        p.cabac > 1 ||
        p.idr > 1 ||
        !nvEncodeQPValid(p) ||
        (tu && !nvTu10xSupported(p)) ||
        !p.capacity ||
        p.capacity > (128U << 20) ||
        p.reference != (p.idr ? kNVEncodeNoRef : ((frame - 1) & 1)) ||
        (!p.idr && !frame) ||
        frame >= UINT32_MAX)
        return false;
    if (codec == kNVVideoCodecH264) {
        if (p.depth != 8 || (p.profile != 66 && p.profile != 77 && p.profile != 100) || (p.profile == 66 && p.cabac))
            return false;
    } else if (!p.cabac || !((p.depth == 8 && p.profile == 1) || (p.depth == 10 && p.profile == 2)))
        return false;
    if (p.rate > kNVEncodeCBR || !p.fps || p.fps > 240 || p.gop > 65535)
        return false;
    if (p.rate == kNVEncodeCQP)
        return (tu || !p.bitrate) && !p.peak && !p.vbv;
    return p.gop &&
           p.bitrate >= 1000 &&
           p.bitrate <= p.peak &&
           p.peak <= 100000000 &&
           (p.rate != kNVEncodeCBR || p.bitrate == p.peak) &&
           p.vbv >= p.peak / p.fps &&
           p.vbv <= 100000000 &&
           uint64_t(p.bitrate) * 256 >= uint64_t(p.fps) * p.width * p.height;
}

static inline bool nvEncodeValidate(
    const NVEncodePicture &p, uint32_t codec, uint64_t frame, const NVEncodePicture *prev, uint32_t cls) {
    if (!nvEncodeFields(p, codec, frame, cls))
        return false;
    if (frame && (!prev ||
                  p.width != prev->width ||
                  p.height != prev->height ||
                  p.depth != prev->depth ||
                  p.codec != prev->codec ||
                  p.rate != prev->rate ||
                  p.vbv != prev->vbv ||
                  p.gop != prev->gop ||
                  (!p.idr && (p.profile != prev->profile || p.cabac != prev->cabac || p.level != prev->level))))
        return false;
    return true;
}

#endif
