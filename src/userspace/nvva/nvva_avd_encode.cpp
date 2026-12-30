//
// nvva_avd_encode.cpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvva_avd.hpp"

namespace nvva::avd {

int Driver::submitEncode(const Command &c, uint64_t &token) {
    if (!device || c.context != device.get() || !stream || encodeCodec(c.function) != codec || serial == UINT64_MAX)
        return Invalid;
    auto *payload = gvaHevc ? static_cast<HevcEncodePayload *>(const_cast<void *>(c.payload)) : nullptr;
    uint32_t depth = encodeDepth;
    if (payload) {
        // AppleGVAHEVCEncoder negotiates the pixel format after creating the context.
        if (!payload->surface || payload->read != payload->write)
            return Invalid;
        depth = pixelDepth({IOSurfaceGetPixelFormat(payload->surface), nv12.layout});
        if (!depth || (encodeDepth && depth != encodeDepth))
            return Invalid;
    }
    EncodeFrame frame {};
    if (!frame.parse(c, width, height, depth, bytes) || frame.index >= streamCount || pending[frame.index].token)
        return Invalid;
    const size_t w = IOSurfaceGetWidth(frame.surface), h = IOSurfaceGetHeight(frame.surface);
    const uint32_t alignment = codec == kNVVideoCodecH264 ? 16 : 32;
    const auto *policy = nvVideoEncodeClass(encodeClass);
    if (!policy || !(policy->mask & codec))
        return UnsupportedContext;
    if (w > width ||
        h > height ||
        width - w >= (!(width & 63) ? 64U : alignment) ||
        height - h >= (!(height & 31) ? 32U : alignment) ||
        !nvEncodeDimensions(codec, static_cast<uint32_t>(w), static_cast<uint32_t>(h)))
        return Invalid;
    auto &p = frame.pic;
    p.width = static_cast<uint32_t>(w);
    p.height = static_cast<uint32_t>(h);
    if (codec == kNVVideoCodecHEVC) {
        p.level = 0;
        // The payload has no verified cadence. Allow 60 fps when Level 5.0 would understate the luma rate.
        constexpr uint64_t level5MaxLumaRate = 267386880;
        const uint32_t codedW = (p.width + 31) & ~31U, codedH = (p.height + 31) & ~31U;
        if (uint64_t(codedW) * codedH * 60 > level5MaxLumaRate && nvEncodeLevelForPicture(p) == 150)
            p.level = 153;
    }
    p.level = nvEncodeLevelForPicture(p);
    if (!p.level || (policy->tu10x() && !nvTu10xSupported(p)))
        return UnsupportedContext;
    const auto format = IOSurfaceGetPixelFormat(frame.surface);
    if (p.depth == 10 ? (format != 'x420' && format != 'xf20') : (format != '420v' && format != '420f'))
        return Invalid;
    auto &entry = pending[frame.index];
    // A rate-control retry must not advance NVENC's reference chain.
    if (payload && !p.idr && lastHevc.retry(*payload)) {
        token = entry.token = ++serial;
        return Success;
    }
    uint8_t headers[512];
    uint32_t prefix = 0;
    if (p.idr && (codec == kNVVideoCodecH264 || gvaHevc)) {
        prefix = encodeHeaders(p, format == '420f' || format == 'xf20', headers, sizeof(headers), encodeClass);
        if (!prefix || prefix >= bytes)
            return Invalid;
    }
    NVEncodeResult result {};
    const uint8_t *data = nullptr;
    auto *buffer = stream + static_cast<size_t>(frame.index) * streamStride(bytes);
    auto request = p;
    request.capacity -= prefix + 1;
    // A lost reference chain can only restart on a new caller-supplied IDR.
    if (!request.capacity || (!device->isOpen() && (!frame.callerIdr || !device->open(service))))
        return Failed;
    lastHevc.reset();
    if (!device->encode(request, frame.surface, data, result) || !frame.publish(buffer, headers, prefix, data, result))
        return Failed;
    if (payload) {
        encodeDepth = depth;
        lastHevc.remember(*payload, frame.read, result.cost);
    }
    token = entry.token = ++serial;
    return Success;
}

}
