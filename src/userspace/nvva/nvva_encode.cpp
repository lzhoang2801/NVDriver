//
// nvva_encode.cpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvva_encode.hpp"
#include <NVGeForce/NVVideoHEVC.hpp>

namespace nvva::avd {

struct HeaderWriter {
    uint8_t *out;
    uint32_t capacity, size = 0;
    uint8_t data[192] {};
    uint32_t bits = 0;
    bool failed = false;

    void put(uint32_t v, uint32_t n = 1) {
        if (n > 32 || n > sizeof(data) * 8 - bits) {
            failed = true;
            return;
        }
        for (; n; --n, ++bits)
            if ((v >> (n - 1)) & 1)
                data[bits / 8] |= static_cast<uint8_t>(128 >> (bits & 7));
    }

    void ue(uint32_t v) {
        uint32_t n = 0;
        for (uint32_t x = v + 1; x > 1; x >>= 1)
            ++n;
        put(0, n);
        put(v + 1, n + 1);
    }

    void byte(uint8_t v) {
        if (size < capacity)
            out[size++] = v;
        else
            failed = true;
    }

    void emit(uint8_t type, bool hevc = false) {
        put(1);
        while (bits & 7)
            put(0);
        byte(0);
        byte(0);
        byte(0);
        byte(1);
        byte(hevc ? static_cast<uint8_t>(type << 1) : type);
        if (hevc)
            byte(1);
        unsigned zeros = 0;
        for (unsigned i = 0; i < bits / 8; ++i) {
            if (zeros == 2 && data[i] <= 3) {
                byte(3);
                zeros = 0;
            }
            byte(data[i]);
            zeros = data[i] ? 0 : zeros + 1;
        }
        bits = 0;
        memset(data, 0, sizeof(data));
    }

    void crop(const NVEncodePicture &p, uint32_t w, uint32_t h) {
        const bool cropped = w != p.width || h != p.height;
        put(cropped);
        if (cropped) {
            ue(0);
            ue((w - p.width) / 2);
            ue(0);
            ue((h - p.height) / 2);
        }
    }

    void videoSignal(bool full) {
        put(1);
        put(5, 3);
        put(full);
        put(0);
    }

    void avc(const NVEncodePicture &p, bool full, bool tu) {
        const uint32_t w = (p.width + 15) / 16, h = (p.height + 15) / 16;
        put(p.profile, 8);
        put(p.profile == 66 ? 0xc0 : 0, 8);
        put(p.level, 8);
        ue(0);
        if (p.profile == 100) {
            ue(1);
            ue(0);
            ue(0);
            put(0, 2);
        }
        ue(4);
        ue(2);
        ue(tu ? 3 : 1);
        put(0);
        ue(w - 1);
        ue(h - 1);
        put(1);
        put(1);
        crop(p, w * 16, h * 16);
        put(1);
        put(0, 2);
        videoSignal(full);
        put(0, 5);
        put(1);
        put(1);
        ue(2);
        ue(1);
        ue(16);
        ue(16);
        ue(0);
        ue(tu ? 3 : 1);
        emit(0x67);

        ue(0);
        ue(0);
        put(p.cabac);
        put(0);
        ue(0);
        ue(tu ? 2 : 0);
        ue(0);
        put(0, 3);
        ue(0);
        ue(0);
        ue(0);
        put(1);
        put(0, 2);
        if (p.profile == 100) {
            put(1);
            put(0);
            ue(0);
        }
        emit(0x68);
    }

    void profile(const NVEncodePicture &p) {
        put(p.profile, 8);
        put(p.depth == 10 ? 0x20000000 : 0x60000000, 32);
        put(9, 4);
        put(0, 32);
        put(0, 12);
        put(p.level, 8);
    }

    void hevc(const NVEncodePicture &p, bool full, bool tu) {
        const uint32_t dpbMinusOne = tu ? 4 : 1;
        put(0, 4);
        put(3, 2);
        put(0, 9);
        put(1);
        put(0xffff, 16);
        profile(p);
        put(1);
        ue(dpbMinusOne);
        ue(0);
        ue(0);
        put(0, 6);
        ue(0);
        put(0, 2);
        emit(32, true);

        const uint32_t w = (p.width + 31) & ~31U, h = (p.height + 31) & ~31U;
        put(1, 8);
        profile(p);
        ue(0);
        ue(1);
        ue(w);
        ue(h);
        crop(p, w, h);
        ue(p.depth - 8);
        ue(p.depth - 8);
        ue(4);
        put(1);
        ue(dpbMinusOne);
        ue(0);
        ue(0);
        ue(1);
        ue(1);
        ue(0);
        ue(3);
        ue(3);
        ue(3);
        put(0);
        put(1);
        put(1);
        put(0);
        ue(1);
        ue(dpbMinusOne);
        ue(0);
        for (uint32_t i = 0; i < dpbMinusOne; ++i) {
            ue(0);
            put(0);
        }
        put(0, 3);
        put(1);
        put(0, 2);
        videoSignal(full);
        put(0, 7);
        put(0);
        emit(33, true);

        ue(0);
        ue(0);
        put(0, 6);
        put(1);
        ue(0);
        ue(0);
        ue(0);
        put(0);
        put(p.depth == 8);
        put(1);
        ue(0);
        ue(0);
        ue(0);
        put(0, 6);
        put(1);
        put(1);
        put(0, 2);
        ue(0);
        ue(0);
        put(0, 2);
        ue(0);
        put(0, 2);
        emit(34, true);
    }
};

uint32_t encodeHeaders(const NVEncodePicture &p, bool fullRange, uint8_t *buffer, uint32_t capacity, uint32_t cls) {
    if (!buffer || !nvEncodeDimensions(p.codec, p.width, p.height))
        return 0;
    const auto *policy = nvVideoEncodeClass(cls);
    if (!policy || !(policy->mask & p.codec))
        return 0;
    const bool tu = policy->tu10x();
    if (tu && !nvTu10xFormat(p))
        return 0;
    HeaderWriter writer {buffer, capacity};
    if (p.codec == kNVVideoCodecH264)
        writer.avc(p, fullRange, tu);
    else
        writer.hevc(p, fullRange, tu);
    return writer.failed ? 0 : writer.size;
}

bool EncodeFrame::parse(const Command &c, uint32_t width, uint32_t height, uint32_t depth, uint32_t capacity) {
    pic.codec = encodeCodec(c.function);
    if (!pic.codec ||
        !c.payload ||
        c.dependency ||
        c.next ||
        !nvEncodeDimensions(pic.codec, width, height) ||
        !capacity ||
        capacity > (128U << 20))
        return false;
    pic.width = width;
    pic.height = height;
    pic.depth = depth;
    pic.capacity = capacity;
    pic.fps = 30;
    if (pic.codec == kNVVideoCodecH264) {
        auto &a = *static_cast<AvcEncodePayload *>(const_cast<void *>(c.payload));
        if (depth != 8 ||
            a.pool != 0x16 ||
            a.capacity != capacity ||
            a.read != a.write ||
            a.write >= capacity ||
            !a.nal ||
            !a.sps ||
            !a.pps ||
            !a.slices ||
            a.slices > 256 ||
            !a.slice ||
            !a.slice[0] ||
            !a.controls ||
            !a.stats ||
            (a.nal[3] != 1 && a.nal[3] != 5))
            return false;
        surface = a.surface;
        stats = a.stats;
        pic.profile = a.sps[1];
        pic.level = a.sps[9];
        pic.cabac = a.pps[3];
        callerIdr = a.nal[3] == 5;
        pic.idr = callerIdr;
        pic.qp = a.controls[4];
        index = a.index;
        read = a.read;
        avcWrite = &a.write;
    } else {
        auto &a = *static_cast<HevcEncodePayload *>(const_cast<void *>(c.payload));
        if (a.pool ||
            a.index ||
            a.read != a.write ||
            a.write >= capacity ||
            !a.controls ||
            !a.stats ||
            a.slices != 1 ||
            !a.slice ||
            a.slice[5] < 1 ||
            a.slice[5] > 2 ||
            a.nal > 21 ||
            (a.nal >= 10 && a.nal < 16))
            return false;
        surface = a.surface;
        stats = a.stats;
        pic.profile = depth == 10 ? 2 : 1;
        pic.cabac = 1;
        pic.idr = a.slice[5] == 2;
        callerIdr = pic.idr && nvHEVCIdr(a.nal);
        pic.nonReference = !pic.idr && a.nal < 10 && !(a.nal & 1U);
        pic.qp = a.controls[4];
        read = static_cast<uint32_t>(a.read);
        hevcWrite = &a.write;
    }
    return surface && nvEncodeQPValid(pic);
}

bool EncodeFrame::publish(
    uint8_t *buffer, const uint8_t *headers, uint32_t prefix, const uint8_t *data, const NVEncodeResult &result) const {
    if (!buffer ||
        !data ||
        !result.bytes ||
        !stats ||
        (!avcWrite && !hevcWrite) ||
        (prefix && !headers) ||
        read >= pic.capacity ||
        prefix >= pic.capacity ||
        result.bytes >= pic.capacity - prefix)
        return false;
    uint32_t pos = read;
    auto append = [&](const uint8_t *src, uint32_t n) {
        const auto remaining = pic.capacity - pos;
        const auto first = n < remaining ? n : remaining;
        memcpy(buffer + pos, src, first);
        if (n > first)
            memcpy(buffer, src + first, n - first);
        pos = (pos + n) % pic.capacity;
    };
    if (prefix)
        append(headers, prefix);
    append(data, result.bytes);
    stats[0] = 0;
    stats[0x3c / 4] = result.cost;
    if (avcWrite) {
        stats[0x6c / 4] = (prefix + result.bytes) * 8;
        *avcWrite = pos;
    } else
        *hevcWrite = pos;
    return true;
}
}
