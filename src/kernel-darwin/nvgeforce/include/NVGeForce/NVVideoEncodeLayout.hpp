//
// NVVideoEncodeLayout.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideoencodelayout_hpp
#define nvgeforce_nvvideoencodelayout_hpp

#include "NVVideoEncode.hpp"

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
        timer = nvEncodeTimer(h, p.width * p.height);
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

    void init(const NVEncodePicture &p, const NVVideoEncodeClass &policy) {
        layout = policy.layout;
        statusSize = 65536;
        slots = 2;
        const bool hevc = p.codec == kNVVideoCodecHEVC;
        const uint32_t w = p.width, h = p.height, bps = p.depth == 10 ? 2 : 1;
        const uint32_t w16 = (w + 15) / 16, h16 = (h + 15) / 16;
        const uint32_t rows = align(h, hevc ? 32 : 16), mb = w16 * h16;
        timer = nvEncodeTimer(hevc, w * h);
        codedHeight = rows;
        blocks = hevc ? ((w + 31) / 32) * ((h + 31) / 32) : mb;
        codedWidth = align(w, hevc ? 32 : 16);
        pitch = align(w, 64);
        reconPitch = align(w, 256);
        luma = pitch * bps * rows;
        reconLuma = reconPitch * bps * align(h, 32);
        stride = align(reconLuma + reconPitch * bps * align(h / 2, 32), 65536) + (hevc ? 65536 : 0);
        histSize = align(hevc ? ((w + 31) / 32) * 768 : ((w + 15) / 16 + 16) * 224, 65536);
        streamAllocation = streamSize = align(mb * 384 * bps + (1U << 20), 65536);
        const auto motion = align(mb * 64, 65536);
        setup = 0;
        status = 0x20000;
        input = status + 65536;
        output = input + align(luma + pitch * bps * align(rows / 2, 16), 65536) + 65536;
        state = output + streamSize;
        recon = state + 65536;
        hist = recon + 2 * stride;
        coloc = hist + histSize;
        me[0] = coloc + motion;
        me[1] = me[0] + motion;
        rcData = me[1] + motion;
        bytes = rcData + 131072;
    }
};

static inline void nvEncodeTile(uint8_t *dst,
                                uint32_t pitch,
                                const uint8_t *src,
                                uint32_t stride,
                                uint32_t width,
                                uint32_t rows,
                                uint8_t gobKind,
                                uint32_t padded,
                                uint32_t neutralChromaBytes,
                                uint32_t paddedWidth) {
    const uint32_t run = gobKind == 1 ? 8 : 16;
    const auto columns = width < paddedWidth ? paddedWidth : width;
    for (uint32_t y = 0; y < rows || y < padded; ++y) {
        for (uint32_t x = 0; x < columns; x += run) {
            const auto off = nvVideoGobOffset(gobKind, x, y, pitch);
            const uint32_t count = columns - x < run ? columns - x : run;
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

#endif
