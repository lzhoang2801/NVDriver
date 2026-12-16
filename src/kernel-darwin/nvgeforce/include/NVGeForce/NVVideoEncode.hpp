// Adapted from mickys/nvenc (MIT), see NOTICE-nvenc-MIT.txt.
#pragma once

#include "NVVideoCodecs.hpp"
#include "NVVideoH264.hpp"
#include <string.h>

static constexpr uint16_t kNVVideoEncode = 0x8004, kNVVideoEncodeRetire = 0x8005;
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

static constexpr NVEncodeLevelLimit kNVEncodeAVCLevels[] = {
    {10, 99, 1485, 64},            {11, 396, 3000, 192},          {12, 396, 6000, 384},
    {13, 396, 11880, 768},         {20, 396, 11880, 2000},        {21, 792, 19800, 4000},
    {22, 1620, 20250, 4000},       {30, 1620, 40500, 10000},      {31, 3600, 108000, 14000},
    {32, 5120, 216000, 20000},     {40, 8192, 245760, 20000},     {41, 8192, 245760, 50000},
    {42, 8704, 522240, 50000},     {50, 22080, 589824, 135000},   {51, 36864, 983040, 240000},
    {52, 36864, 2073600, 240000},  {60, 139264, 4177920, 240000}, {61, 139264, 8355840, 480000},
    {62, 139264, 16711680, 800000},
};

static constexpr NVEncodeLevelLimit kNVEncodeHEVCLevels[] = {
    {30, 36864, 552960, 128},         {60, 122880, 3686400, 1500},       {63, 245760, 7372800, 3000},
    {90, 552960, 16588800, 6000},     {93, 983040, 33177600, 10000},     {120, 2228224, 66846720, 12000},
    {123, 2228224, 133693440, 20000}, {150, 8912896, 267386880, 25000},  {153, 8912896, 534773760, 40000},
    {156, 8912896, 1069547520, 60000}, {180, 35651584, 1069547520, 60000},
    {183, 35651584, 2139095040, 120000}, {186, 35651584, 4278190080U, 240000},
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
        return picture <= e.picture && w * w <= 8 * e.picture && y * y <= 8 * e.picture &&
               perSecond <= e.perSecond && bitrate <= e.kbps * factor;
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

static inline uint32_t nvTu10xLevel(const NVEncodePicture &p) {
    if (!nvEncodeDimensions(p.codec, p.width, p.height) || !p.fps || p.fps > 240 ||
        (p.level && !nvEncodeLevel(p.codec, p.level)))
        return 0;
    const uint32_t minimum = nvEncodeMinimumLevel(p);
    if (!minimum)
        return p.codec == kNVVideoCodecHEVC ? 186 : 0;
    return p.level > minimum ? p.level : minimum;
}

static inline bool nvTu10xFormat(const NVEncodePicture &p) {
    if (!p.level || p.level != nvTu10xLevel(p) || p.cabac > 1)
        return false;
    if (p.codec == kNVVideoCodecH264)
        return p.depth == 8 && ((p.profile == 66 && !p.cabac) || p.profile == 77 || (p.profile == 100 && p.cabac));
    return p.cabac && ((p.depth == 8 && p.profile == 1) || (p.depth == 10 && p.profile == 2));
}

static inline bool nvTu10xQPValid(const NVEncodePicture &p) {
    return p.qp <= 51 || (p.codec == kNVVideoCodecHEVC && p.depth == 10 && p.qp >= UINT32_MAX - 11);
}

static inline bool nvTu10xSupported(const NVEncodePicture &p) {
    return nvTu10xFormat(p) && p.rate == kNVEncodeCQP && p.idr <= 1 && nvTu10xQPValid(p) &&
           p.bitrate <= (p.codec == kNVVideoCodecHEVC ? 240000000U : p.profile == 100 ? 1000000000U : 800000000U) &&
           !p.peak && !p.vbv;
}

static inline uint32_t nvTu10xTimer(bool hevc, uint32_t pixels) {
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

static inline bool nvEncodeEnvelope(const NVVideoDecode &r, uint32_t mask, uint64_t frame, bool retire) {
    if (!r.inputResource ||
        r.inputOffset ||
        r.reserved ||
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
    const bool tu = cls == 0xc4b7;
    if (p.codec != codec ||
        !nvEncodeDimensions(codec, p.width, p.height) ||
        !nvEncodeLevel(codec, p.level) ||
        p.nonReference > 1 ||
        (p.nonReference && (codec != kNVVideoCodecHEVC || p.idr)) ||
        p.cabac > 1 ||
        p.idr > 1 ||
        (tu ? !nvTu10xSupported(p) : p.qp > 51) ||
        !p.capacity ||
        p.capacity > (128U << 20) ||
        p.reference != (p.idr ? kNVEncodeNoRef : ((frame - 1) & 1)) ||
        (!p.idr && !frame) ||
        (tu ? frame >= UINT32_MAX : frame == UINT64_MAX))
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

static inline bool nvEncodeValidate(const NVEncodePicture &p,
                                    uint32_t codec,
                                    uint64_t frame,
                                    const NVEncodePicture *prev,
                                    uint32_t cls = 0) {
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

struct NVEncodeLayout {
    uint32_t pitch, reconPitch, luma, reconLuma, stride, histSize, streamSize;
    uint32_t setup, status, input, output, recon, hist, coloc, me[2], state, rcData, bytes;

    uint32_t statusSize, slots, timer, codedWidth, codedHeight, chroma, blocks, activity, pass2, streamAllocation;
    NVEncodeLayoutID layout;

    static uint32_t align(uint32_t n, uint32_t a) { return (n + a - 1) & ~(a - 1); }

    bool initTu10x(const NVEncodePicture &p) {
        if (!nvTu10xSupported(p))
            return false;
        const bool h = p.codec == kNVVideoCodecHEVC;
        const uint32_t bps = p.depth == 10 ? 2 : 1;
        layout = NVEncodeLayoutID::Tu10x;
        timer = nvTu10xTimer(h, p.width * p.height);
        slots = h ? 5 : 4;
        codedWidth = align(p.width, h ? 32 : 16);
        codedHeight = align(p.height, h ? 32 : 16);
        pitch = reconPitch = align(codedWidth, 64);
        const uint32_t row = pitch * bps;
        luma = reconLuma = row * align(p.height, 32);
        chroma = row * align(p.height / 2, 32);
        stride = align(h ? luma + chroma + 65536 : 2 * luma, 4096);
        const uint32_t cols = codedWidth / (h ? 32 : 16);
        const uint32_t rows = codedHeight / (h ? 32 : 16);
        blocks = cols * rows;
        const uint32_t mb = codedWidth * codedHeight / 256;
        pass2 = h ? (2 * rows + 1) * 256 : 0;
        activity = h ? 2 * pass2 : align(256 + 16 * rows, 256);
        const uint32_t mapEnd = activity + rows * 256;
        const uint32_t scratchFloor = h ? 0x800000 : 0x400000;
        const uint32_t motion = align(mb * 64, 65536);
        const uint32_t scratch = motion > scratchFloor ? motion : scratchFloor;
        histSize = codedWidth * 24;
        const uint32_t histBytes = h ? align(768 * blocks + 384 * cols, 65536) : histSize;
        const uint32_t active = align(p.width * p.height * bps, 65536);
        streamSize = active > 0x400000 ? active : 0x400000;
        const uint32_t worst = align(mb * 384 * bps + (1U << 20), 65536);
        streamAllocation = worst > streamSize ? worst : streamSize;
        setup = 0;
        status = 0x20000;
        statusSize = h ? 0x20000 : 0x690000;
        const uint32_t stats = align(h ? mapEnd : (mb + 3) * 256 + 65536, 65536);
        if (stats > statusSize)
            statusSize = stats;
        input = status + statusSize;
        output = input + align(stride, 65536);
        recon = output + streamAllocation;
        hist = recon + align(slots * stride, 65536);
        coloc = hist + (histBytes > scratch ? histBytes : scratch);
        me[0] = coloc + (h ? 0 : scratch);
        me[1] = me[0] + scratch;
        state = me[1] + scratch;
        rcData = state + 0x100000;
        bytes = rcData + align(mapEnd, 65536);
        return luma + chroma <= stride && bytes <= (2U << 30);
    }

    bool matchesTu10x(const NVEncodePicture &p) const {
        NVEncodeLayout expected {};
        return expected.initTu10x(p) && !memcmp(this, &expected, sizeof(expected));
    }

    void init(const NVEncodePicture &p) {
        layout = NVEncodeLayoutID::Ada82;
        statusSize = 65536;
        slots = 2;
        timer = 0;
        const bool hevc = p.codec == kNVVideoCodecHEVC;
        const uint32_t w = p.width, h = p.height, bps = p.depth == 10 ? 2 : 1;
        const uint32_t rows = align(h, hevc ? 32 : 16), mb = ((w + 15) / 16) * ((h + 15) / 16);
        pitch = align(w, 64);
        reconPitch = align(w, 256);
        luma = pitch * bps * rows;
        reconLuma = reconPitch * bps * align(h, 32);
        stride = align(reconLuma + reconPitch * bps * align(h / 2, 32), 65536) + (hevc ? 65536 : 0);
        histSize = align(hevc ? ((w + 31) / 32) * 768 : ((w + 15) / 16 + 16) * 224, 65536);
        streamAllocation = streamSize = align(mb * 384 + (1U << 20), 65536);
        const auto motion = align(mb * 64, 65536);
        setup = 0;
        status = 0x20000;
        input = status + 65536;
        output = input + align(luma + pitch * bps * align(rows / 2, 16), 65536) + 65536;
        recon = output + streamSize;
        hist = recon + 2 * stride;
        coloc = hist + histSize;
        me[0] = coloc + motion;
        me[1] = me[0] + motion;
        state = me[1] + motion;
        rcData = state + 65536;
        bytes = rcData + 131072;
    }
};

static inline void nvEncodeTile(uint8_t *dst,
                                uint32_t pitch,
                                const uint8_t *src,
                                uint32_t stride,
                                uint32_t width,
                                uint32_t rows,
                                uint32_t padded = 0,
                                uint32_t neutralChromaBytes = 0,
                                uint32_t paddedWidth = 0) {
    const auto columns = width < paddedWidth ? paddedWidth : width;
    for (uint32_t y = 0; y < rows || y < padded; ++y) {
        const auto band = (y / 16) * pitch * 16 + (y & 3) * 16 + (y & 4) * 32 + (y & 8) * 64;
        for (uint32_t x = 0; x < columns; x += 16) {
            const auto off = band + (x / 64) * 1024 + (x & 16) * 4 + (x & 32) * 8;
            const uint32_t count = columns - x < 16 ? columns - x : 16;
            const uint32_t copy = y < rows && x < width ? (width - x < count ? width - x : count) : 0;
            if (copy)
                memcpy(dst + off, src + size_t(y) * stride + x, copy);
            if (copy == count)
                continue;
            if (neutralChromaBytes == 2) {
                for (uint32_t b = copy; b < count; ++b)
                    dst[off + b] = (b & 1) ? 128 : 0;
            } else
                memset(dst + off + copy, neutralChromaBytes ? 128 : 0, count - copy);
        }
    }
}
