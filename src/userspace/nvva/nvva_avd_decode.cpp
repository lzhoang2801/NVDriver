//
// nvva_avd_decode.cpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvva_avd.hpp"
#include <algorithm>

namespace nvva::avd {

Completion *Driver::availableCompletion() {
    for (auto &entry : pending)
        if (!entry.token)
            return &entry;
    return nullptr;
}

int Driver::submit(const Picture &pic, const Output &out, uint64_t &token) {
    if (!stream ||
        pic.pool != 1 ||
        pic.index >= count ||
        pic.secondary != UINT64_MAX ||
        pic.field ||
        out.pool != pic.pool ||
        out.index != pic.index ||
        out.width != width ||
        out.height != height ||
        !out.surface ||
        pic.streamPool ||
        pic.streamIndex ||
        !pic.count ||
        pic.count > 255 ||
        !pic.headers ||
        !pic.headers[0] ||
        !pic.slices ||
        !pic.slices[0])
        return Invalid;
    const uint32_t start = pic.slices[0]->offset;
    uint32_t end = start;
    for (uint32_t i = 0; i < pic.count; ++i) {
        const auto *s = pic.slices[i];
        if (!s ||
            s->offset != end ||
            s->length <= 4 ||
            end > bytes ||
            s->length > bytes - end ||
            memcmp(stream + end, "\0\0\0\1", 4))
            return Invalid;
        const uint8_t type = stream[end + 4] & 31;
        if (type != 1 && type != 5)
            return Invalid;
        end += s->length;
    }
    auto &entry = pending[pic.index];
    if (entry.token || serial == UINT64_MAX)
        return Invalid;
    auto next = parser;
    if (!next.configureAVD(pic.sps, pic.pps) ||
        next.format().widthMB * 16U != width ||
        next.format().heightMB * 16U != height)
        return Invalid;

    const NVVAFrame expected {pic.headers[0][4], pic.count, pic.top, pic.bottom};
    CFRetain(out.surface);
    if (!device->decodeSurface(next, stream + start, end - start, out.surface, expected, entry.ticket)) {
        CFRelease(out.surface);
        return Failed;
    }
    parser = next;
    entry.surface = out.surface;
    token = entry.token = ++serial;
    return Success;
}

int Driver::submitHevc(const HevcPicture &pic, uint64_t &token) {
    if (!pic.surface ||
        !pic.sps ||
        !pic.pps ||
        !pic.slices ||
        !pic.sliceCount ||
        pic.sliceCount > kNVHEVCMaxSlices ||
        !stream ||
        serial == UINT64_MAX)
        return Invalid;
    auto *entry = availableCompletion();
    if (!entry)
        return Invalid;
    if (!hevcSlices.reserve(pic.sliceCount))
        return NoMemory;
    uint64_t needed = 0;
    for (uint32_t i = 0; i < pic.sliceCount; ++i) {
        const auto &s = pic.slices[i];
        if (!s.nal ||
            s.nalLength < 3 ||
            s.nalOffset > bytes ||
            s.nalLength > bytes - s.nalOffset ||
            s.nal != stream + s.nalOffset)
            return Invalid;
        hevcSlices.data()[i] = NVVAHevcSlice {s.nal, s.nalLength};
        needed += 3ULL + s.nalLength;
    }
    if (needed > kNVVideoMaxStream)
        return Invalid;
    if (!hevcStream.reserve(static_cast<size_t>(needed)))
        return NoMemory;
    if (!hevcPicture) {
        hevcPicture.reset(new (std::nothrow) NVHEVCPicture);
        if (!hevcPicture)
            return NoMemory;
    }
    auto next = hevc;
    size_t length = 0;
    const NVVAHevcInput input {pic.sps, pic.pps, hevcSlices.data(), pic.sliceCount};
    if (!next.build(input, *hevcPicture, hevcStream.data(), hevcStream.size(), length) ||
        hevcPicture->bitDepth != decodeDepth ||
        !hevcPicture->matchesSurface(decodeWidth, decodeHeight))
        return Invalid;
    CFRetain(pic.surface);
    if (!device->decodeHevc(*hevcPicture, hevcStream.data(), length, pic.surface, entry->ticket)) {
        CFRelease(pic.surface);
        return Failed;
    }
    hevc = next;
    entry->surface = pic.surface;
    token = entry->token = ++serial;
    return Success;
}

int Driver::submitVp9(const Vp9Picture &pic, uint64_t &token) {
    // AppleGVA handles show-existing frames itself. Optional tile records are separate from coded tile data.
    if (!pic.surface || !stream || serial == UINT64_MAX || pic.tilesPresent)
        return Invalid;
    auto *entry = availableCompletion();
    if (!entry)
        return Invalid;
    const auto offset = reinterpret_cast<uintptr_t>(pic.frame) - reinterpret_cast<uintptr_t>(stream);
    if (!pic.frame ||
        !pic.frameSize ||
        offset > bytes ||
        pic.frameSize > bytes - offset ||
        pic.frameSize > kNVVideoMaxStream)
        return Invalid;
    const NVVP9Session session {decodeWidth, decodeHeight, decodeDepth, vp9Minimum};
    CFRetain(pic.surface);
    if (!device->decodeVp9(session, pic.frame, pic.frameSize, pic.surface, entry->ticket)) {
        CFRelease(pic.surface);
        return Failed;
    }
    entry->surface = pic.surface;
    token = entry->token = ++serial;
    return Success;
}

// The three component streams use Darwin random()'s default sequence without changing process state.
class NoiseOffsets {
    static constexpr unsigned degree = 31, separation = 3;
    uint32_t state[degree];
    unsigned index = 0;

public:
    explicit NoiseOffsets(uint32_t seed) {
        state[0] = seed;
        for (unsigned i = 1; i < degree; ++i) {
            const int64_t prev = static_cast<int32_t>(state[i - 1]);
            const int64_t value = (prev ? prev : 123459876) * 16807 % INT32_MAX;
            state[i] = static_cast<uint32_t>(value < 0 ? value + INT32_MAX : value);
        }
        for (unsigned i = 0; i < 10 * degree; ++i)
            next();
    }

    uint32_t next() {
        const unsigned front = (index + separation) % degree;
        state[front] += state[index];
        index = (index + 1) % degree;
        return state[front] >> 1;
    }
};

struct Plane {
    uint8_t *base;
    size_t pitch;
};

static bool mapPlanes(IOSurfaceRef surface, Plane planes[2]) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(IOSurfaceGetBaseAddress(surface));
    const size_t size = IOSurfaceGetAllocSize(surface);
    size_t end = 0;
    for (unsigned i = 0; i < 2; ++i) {
        const size_t w = (IOSurfaceGetWidth(surface) + i) >> i, h = (IOSurfaceGetHeight(surface) + i) >> i;
        const size_t row = w << i, pitch = IOSurfaceGetBytesPerRowOfPlane(surface, i);
        auto *ptr = static_cast<uint8_t *>(IOSurfaceGetBaseAddressOfPlane(surface, i));
        const size_t offset = reinterpret_cast<uintptr_t>(ptr) - base;
        if (!base ||
            !ptr ||
            IOSurfaceGetWidthOfPlane(surface, i) != w ||
            IOSurfaceGetHeightOfPlane(surface, i) != h ||
            IOSurfaceGetBytesPerElementOfPlane(surface, i) != (1U << i) ||
            pitch < row ||
            offset < end ||
            offset > size ||
            row > size - offset ||
            h - 1 > (size - offset - row) / pitch)
            return false;
        planes[i] = Plane {ptr, pitch};
        end = offset + (h - 1) * pitch + row;
    }
    return true;
}

static uint8_t convertRange(uint8_t value, bool chroma, bool full) {
    const int lo = chroma ? 1 : 0, span = chroma ? 224 : 219;
    if (!full)
        return 16 + (std::max(0, value - lo) * span + 127) / (255 - lo);
    return lo + (std::clamp(value - 16, 0, span) * (255 - lo) + span / 2) / span;
}

static void addNoise(Plane dst, size_t w, size_t h, unsigned component, const Transfer &t) {
    NoiseOffsets offsets(t.seed[component]);
    const unsigned step = component ? 2 : 1;
    const unsigned block = 16 / step;
    uint32_t bits = 0;
    for (unsigned y = 0; y < h; y += block) {
        for (unsigned x = 0; x < w; x += block) {
            // Each random word selects two blocks within the 64 by 64 noise table.
            const bool odd = (x / block) & 1U;
            if (!odd)
                bits = offsets.next();
            const unsigned dx = ((bits >> (odd ? 8 : 26)) & 63) % 48;
            const unsigned dy = ((bits >> (odd ? 0 : 16)) & 63) % 48;
            for (unsigned j = 0; j < block && y + j < h; ++j) {
                uint8_t *row = dst.base + (y + j) * dst.pitch + x * step + (component == 2);
                for (unsigned i = 0; i < block && x + i < w; ++i) {
                    int noise = t.noise[component][(dy + j) * 64 + dx + i];
                    if (t.scaled)
                        noise = static_cast<int8_t>((static_cast<uint32_t>(noise) * t.scale) >> t.shift);
                    auto &value = row[i * step];
                    value = std::clamp(value + noise, 0, 255);
                }
            }
        }
    }
}

static bool copyPixels(const Transfer &t, size_t w, size_t h, bool same) {
    Plane src[2], dst[2];
    if (!mapPlanes(t.destination, dst) || (!same && !mapPlanes(t.source, src)))
        return false;
    const auto format = IOSurfaceGetPixelFormat(t.destination);
    const bool convert = format != IOSurfaceGetPixelFormat(t.source);
    for (unsigned i = 0; i < 2 && !same; ++i) {
        const size_t row = ((w + i) >> i) << i;
        for (size_t j = 0; j < ((h + i) >> i); ++j) {
            const auto *from = src[i].base + j * src[i].pitch;
            auto *to = dst[i].base + j * dst[i].pitch;
            if (!convert)
                memcpy(to, from, row);
            else
                for (size_t x = 0; x < row; ++x)
                    to[x] = convertRange(from[x], i != 0, format == '420f');
        }
    }
    for (unsigned c = 0; c < 3; ++c) {
        const unsigned plane = c != 0;
        if (t.enabled[c])
            addNoise(dst[plane], (w + plane) >> plane, (h + plane) >> plane, c, t);
    }
    return true;
}

int Driver::transfer(Transfer t, uint64_t &token) {
    // AppleGVA omits the output surface when bypassing all three dither channels.
    if (!t.destination && !t.enabled[0] && !t.enabled[1] && !t.enabled[2])
        t.destination = t.source;
    if (serial == UINT64_MAX || !t.source || !t.destination)
        return Invalid;
    for (auto surface : {t.source, t.destination}) {
        const auto format = IOSurfaceGetPixelFormat(surface);
        if ((format != '420v' && format != '420f') ||
            IOSurfaceGetPlaneCount(surface) != 2 ||
            !IOSurfaceGetWidth(surface) ||
            !IOSurfaceGetHeight(surface) ||
            IOSurfaceGetWidth(surface) > 4096 ||
            IOSurfaceGetHeight(surface) > 4096)
            return Invalid;
    }
    size_t w = IOSurfaceGetWidth(t.source), h = IOSurfaceGetHeight(t.source);
    const auto &picture = parser.format();
    if (picture.matchesSurface(w, h) &&
        picture.matchesSurface(IOSurfaceGetWidth(t.destination), IOSurfaceGetHeight(t.destination))) {
        w = picture.width;
        h = picture.height;
    } else if (w != IOSurfaceGetWidth(t.destination) || h != IOSurfaceGetHeight(t.destination))
        return Invalid;
    for (unsigned c = 0; c < 3; ++c)
        if (t.enabled[c] > 1 || (t.enabled[c] && (!t.noise[c] || t.scaled > 1 || (t.scaled && t.shift > 31))))
            return Invalid;

    if (!device->drain())
        return Failed;
    const auto src = IOSurfaceGetID(t.source), dst = IOSurfaceGetID(t.destination);
    const bool same = src == dst;
    // Lock in surface ID order even when two independent sessions copy in opposite directions.
    IOSurfaceRef a = src < dst ? t.source : t.destination, b = src < dst ? t.destination : t.source;
    const uint32_t flagsA = src < dst ? kIOSurfaceLockReadOnly : 0, flagsB = src < dst ? 0 : kIOSurfaceLockReadOnly;
    if (IOSurfaceLock(a, flagsA, nullptr) != kIOReturnSuccess)
        return Failed;
    if (!same && IOSurfaceLock(b, flagsB, nullptr) != kIOReturnSuccess) {
        IOSurfaceUnlock(a, flagsA, nullptr);
        return Failed;
    }
    const bool ok = copyPixels(t, w, h, same);
    const bool released = same || IOSurfaceUnlock(b, flagsB, nullptr) == kIOReturnSuccess;
    if (IOSurfaceUnlock(a, flagsA, nullptr) != kIOReturnSuccess || !released)
        return Failed;
    if (!ok)
        return Invalid;
    token = ++serial;
    return Success;
}

int Driver::schedule(Driver *d, const List<const Command *> *commands, List<uint64_t> *tokens) {
    if (!d ||
        !commands ||
        !commands->count ||
        commands->count > listLimit ||
        !commands->items ||
        !tokens ||
        tokens->count != commands->count ||
        !tokens->items)
        return Invalid;
    memset(tokens->items, 0, commands->count * sizeof(*tokens->items));
    std::lock_guard guard(d->lock);
    if (!d->device || (commands->count > 1 && (d->encoding || d->codec != kNVVideoCodecH264)))
        return Invalid;
    for (unsigned i = 0; i < commands->count; ++i) {
        const auto *c = commands->items[i];
        if (!c || !c->payload)
            return Invalid;
        if (c->dependency) {
            unsigned j = 0;
            while (j < i && commands->items[j] != c->dependency)
                ++j;
            if (j == i || !isTransfer(c->function))
                return Invalid;
        }
        const int rc = d->submitCommand(*c, tokens->items[i]);
        if (rc != Success)
            return rc;
    }
    return Success;
}

int Driver::submitCommand(const Command &c, uint64_t &token) {
    if (encoding)
        return submitEncode(c, token);
    if (isTransfer(c.function)) {
        if (contextCount != 2 || c.context != &catalog.transfer || c.next)
            return Invalid;
        return transfer(*static_cast<const Transfer *>(c.payload), token);
    }
    if (c.context != device.get() || decodeCodec(c.function) != codec)
        return Invalid;
    if (codec != kNVVideoCodecH264) {
        if (c.next)
            return Invalid;
        if (codec == kNVVideoCodecHEVC)
            return submitHevc(*static_cast<const HevcPicture *>(c.payload), token);
        if (codec == kNVVideoCodecVP9)
            return submitVp9(*static_cast<const Vp9Picture *>(c.payload), token);
        return Invalid;
    }
    const auto *tail = c.next;
    if (!count ||
        !tail ||
        tail->next ||
        tail->dependency ||
        tail->function.kind != 0x10 ||
        tail->function.selector != 1 ||
        tail->function.engine != engineID ||
        tail->context != c.context ||
        !tail->payload)
        return Invalid;
    return submit(*static_cast<const Picture *>(c.payload), *static_cast<const Output *>(tail->payload), token);
}

}
