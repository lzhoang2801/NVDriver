//
// nvva_avd_decode.cpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvva_avd.hpp"
#include "nvva_vp9.hpp"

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
    NVVAHevcFormat format {};
    if (!NVVAHEVC::readFormat(pic.sps, format) ||
        format.bitDepth != decodeDepth ||
        format.width < decodeWidth ||
        format.height < decodeHeight)
        return Invalid;
    auto next = hevc;
    size_t length = 0;
    const NVVAHevcInput input {pic.sps, pic.pps, hevcSlices.data(), pic.sliceCount};
    if (!next.build(input, *hevcPicture, hevcStream.data(), hevcStream.size(), length))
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
    if (!vp9Picture) {
        vp9Picture.reset(new (std::nothrow) NVVP9Picture);
        if (!vp9Picture)
            return NoMemory;
    }
    auto next = vp9;
    const uint8_t *frame = nullptr;
    if (vp9::build(next, pic, stream, bytes, decodeWidth, decodeHeight, decodeDepth, *vp9Picture, frame) !=
        vp9::Build::Ok)
        return Invalid;
    CFRetain(pic.surface);
    if (!device->decodeVp9(*vp9Picture, frame, vp9Picture->frameBytes, pic.surface, entry->ticket)) {
        CFRelease(pic.surface);
        return Failed;
    }
    vp9 = next;
    entry->surface = pic.surface;
    token = entry->token = ++serial;
    return Success;
}

int Driver::schedule(Driver *d, const List<const Command *> *commands, List<uint64_t> *tokens) {
    if (!d ||
        !commands ||
        commands->count != 1 ||
        !commands->items ||
        !commands->items[0] ||
        !tokens ||
        tokens->count != 1 ||
        !tokens->items)
        return Invalid;
    tokens->items[0] = 0;
    std::lock_guard guard(d->lock);
    const auto &c = *commands->items[0];
    if (d->encoding)
        return d->submitEncode(c, tokens->items[0]);
    if (!d->device || c.context != d->device.get() || !c.payload || c.dependency || decodeCodec(c.function) != d->codec)
        return Invalid;
    if (d->codec != kNVVideoCodecH264) {
        if (c.next)
            return Invalid;
        if (d->codec == kNVVideoCodecHEVC)
            return d->submitHevc(*static_cast<const HevcPicture *>(c.payload), tokens->items[0]);
        if (d->codec == kNVVideoCodecVP9)
            return d->submitVp9(*static_cast<const Vp9Picture *>(c.payload), tokens->items[0]);
        return Invalid;
    }
    const auto *tail = c.next;
    if (!d->count ||
        !tail ||
        tail->next ||
        tail->dependency ||
        tail->function.kind != 0x10 ||
        tail->function.selector != 1 ||
        tail->function.engine != engineID ||
        tail->context != c.context ||
        !tail->payload)
        return Invalid;
    return d->submit(
        *static_cast<const Picture *>(c.payload), *static_cast<const Output *>(tail->payload), tokens->items[0]);
}

}
