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

static bool isDitherFunction(const Function &function) {
    return function.kind == 2 && function.selector == 0x10 && function.engine == engineID;
}

static bool validDitherSurfaces(const Dither &dither) {
    if (!dither.source)
        return false;
    if (!dither.destination || dither.destination == dither.source ||
        IOSurfaceGetID(dither.destination) == IOSurfaceGetID(dither.source))
        return true;
    if (IOSurfaceGetPlaneCount(dither.source) != 2 || IOSurfaceGetPlaneCount(dither.destination) != 2)
        return false;
    for (size_t i = 0; i < 2; ++i) {
        const size_t w = IOSurfaceGetWidthOfPlane(dither.source, i);
        const size_t h = IOSurfaceGetHeightOfPlane(dither.source, i);
        const size_t bpe = IOSurfaceGetBytesPerElementOfPlane(dither.source, i);
        if (!w || !h || !bpe || w > SIZE_MAX / bpe ||
            IOSurfaceGetWidthOfPlane(dither.destination, i) != w ||
            IOSurfaceGetHeightOfPlane(dither.destination, i) != h ||
            IOSurfaceGetBytesPerElementOfPlane(dither.destination, i) != bpe ||
            IOSurfaceGetBytesPerRowOfPlane(dither.source, i) < w * bpe ||
            IOSurfaceGetBytesPerRowOfPlane(dither.destination, i) < w * bpe)
            return false;
    }
    return true;
}

int Driver::submitDither(const Dither &dither, std::unique_lock<std::mutex> &guard, uint64_t &token) {
    if (serial == UINT64_MAX || !validDitherSurfaces(dither))
        return Invalid;
    const IOSurfaceID sourceID = IOSurfaceGetID(dither.source);
    for (auto &entry : pending) {
        if (entry.token && !entry.done && entry.surface && IOSurfaceGetID(entry.surface) == sourceID) {
            if (!device || !device->finish(entry.ticket, guard, nullptr))
                return Failed;
            entry.done = true;
        }
    }
    if (dither.destination && dither.destination != dither.source &&
        IOSurfaceGetID(dither.destination) != sourceID) {
        if (IOSurfaceLock(dither.source, kIOSurfaceLockReadOnly, nullptr) != kIOReturnSuccess)
            return Failed;
        if (IOSurfaceLock(dither.destination, 0, nullptr) != kIOReturnSuccess) {
            IOSurfaceUnlock(dither.source, kIOSurfaceLockReadOnly, nullptr);
            return Failed;
        }
        bool ok = true;
        for (size_t i = 0; i < 2; ++i) {
            const size_t w = IOSurfaceGetWidthOfPlane(dither.source, i);
            const size_t h = IOSurfaceGetHeightOfPlane(dither.source, i);
            const size_t row = w * IOSurfaceGetBytesPerElementOfPlane(dither.source, i);
            const size_t sbpr = IOSurfaceGetBytesPerRowOfPlane(dither.source, i);
            const size_t dbpr = IOSurfaceGetBytesPerRowOfPlane(dither.destination, i);
            const auto *src = static_cast<const uint8_t *>(IOSurfaceGetBaseAddressOfPlane(dither.source, i));
            auto *dst = static_cast<uint8_t *>(IOSurfaceGetBaseAddressOfPlane(dither.destination, i));
            if (!src || !dst) {
                ok = false;
                break;
            }
            if (sbpr == dbpr) {
                memcpy(dst, src, (h - 1) * sbpr + row);
            } else {
                for (size_t r = 0; r < h; ++r)
                    memcpy(dst + r * dbpr, src + r * sbpr, row);
            }
        }
        IOSurfaceUnlock(dither.destination, 0, nullptr);
        IOSurfaceUnlock(dither.source, kIOSurfaceLockReadOnly, nullptr);
        if (!ok)
            return Failed;
    }
    token = ++serial;
    recordCompleted(token);
    return Success;
}

int Driver::schedule(Driver *d, const List<const Command *> *commands, List<uint64_t> *tokens) {
    if (!d ||
        !commands ||
        !commands->count ||
        commands->count > 2 ||
        !commands->items ||
        !tokens ||
        tokens->count != commands->count ||
        !tokens->items)
        return Invalid;
    bool hasDither = false;
    for (uint32_t i = 0; i < commands->count; ++i) {
        tokens->items[i] = 0;
        if (!commands->items[i])
            return Invalid;
        if (isDitherFunction(commands->items[i]->function))
            hasDither = true;
    }
    std::unique_lock session(d->queryLock, std::defer_lock);
    std::unique_lock guard(d->lock, std::defer_lock);
    if (hasDither)
        session.lock();
    guard.lock();
    if (d->encoding)
        return commands->count == 1 ? d->submitEncode(*commands->items[0], tokens->items[0]) : Invalid;
    if (!d->device)
        return Invalid;
    if (d->codec != kNVVideoCodecH264) {
        if (commands->count != 1)
            return Invalid;
        const auto &c = *commands->items[0];
        if (c.context != d->device.get() || !c.payload || c.dependency || c.next ||
            decodeCodec(c.function) != d->codec)
            return Invalid;
        if (d->codec == kNVVideoCodecHEVC)
            return d->submitHevc(*static_cast<const HevcPicture *>(c.payload), tokens->items[0]);
        if (d->codec == kNVVideoCodecVP9)
            return d->submitVp9(*static_cast<const Vp9Picture *>(c.payload), tokens->items[0]);
        return Invalid;
    }
    int decodeIndex = -1, ditherIndex = -1;
    for (uint32_t i = 0; i < commands->count; ++i) {
        const auto &c = *commands->items[i];
        if (isDitherFunction(c.function)) {
            if (ditherIndex >= 0 || d->contextCount != 2 || c.context != &d->catalog.transfer ||
                !c.payload || c.next)
                return Invalid;
            ditherIndex = static_cast<int>(i);
        } else {
            const auto *tail = c.next;
            if (decodeIndex >= 0 || !d->count || c.context != d->device.get() || !c.payload ||
                c.dependency || decodeCodec(c.function) != kNVVideoCodecH264 ||
                !tail || tail->next || tail->dependency ||
                tail->function.kind != 0x10 || tail->function.selector != 1 ||
                tail->function.engine != engineID || tail->context != c.context || !tail->payload)
                return Invalid;
            decodeIndex = static_cast<int>(i);
        }
    }
    const Command *decodeCmd = decodeIndex >= 0 ? commands->items[decodeIndex] : nullptr;
    if (ditherIndex >= 0) {
        const auto &dc = *commands->items[ditherIndex];
        if ((dc.dependency && dc.dependency != decodeCmd) ||
            !validDitherSurfaces(*static_cast<const Dither *>(dc.payload)))
            return Invalid;
    }
    if (decodeIndex >= 0) {
        const int rc = d->submit(*static_cast<const Picture *>(decodeCmd->payload),
                                 *static_cast<const Output *>(decodeCmd->next->payload),
                                 tokens->items[decodeIndex]);
        if (rc != Success)
            return rc;
    }
    if (ditherIndex >= 0) {
        const auto &dc = *commands->items[ditherIndex];
        return d->submitDither(*static_cast<const Dither *>(dc.payload), guard, tokens->items[ditherIndex]);
    }
    return Success;
}

}
