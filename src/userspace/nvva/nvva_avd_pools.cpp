//
// nvva_avd_pools.cpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvva_avd.hpp"

namespace nvva::avd {

void Driver::releaseMbData() {
    for (auto &p : mbData) {
        free(p);
        p = nullptr;
    }
}

int Driver::streamInfo(Driver *d, StreamInfo *info) {
    if (!d || !info || !matches(info->format, raw) || !info->size)
        return Invalid;
    const auto &r = info->request;
    const Function function {r.kind, r.selector, r.engine};
    if (d->encodeMask & encodeCodec(function)) {
        if (info->size > (128U << 20))
            return Invalid;
    } else if (!(d->mask & decodeCodec(function)) || r.output || info->size > kNVVideoMaxStream)
        return Invalid;
    info->alignment = info->granularity = 4096;
    memset(info->padding, 0, sizeof(info->padding));
    return Success;
}

int Driver::allocateStream(Driver *d, StreamPool *pool) {
    if (!d || !pool || !pool->buffers || !matches(pool->format, raw) || !pool->size)
        return Invalid;
    std::lock_guard guard(d->lock);
    if (d->stream || (d->gvaHevc && (pool->count != 1 || pool->pool)))
        return Invalid;
    const bool encode =
        d->gvaHevc || d->encoding || (pool->pool == avcStreamPool && (d->encodeMask & kNVVideoCodecH264));
    if (encode) {
        if (!pool->count ||
            pool->count > poolLimit ||
            pool->size < 256 ||
            pool->size > (128U << 20) / pool->count ||
            (pool->pool != 0 && pool->pool != avcStreamPool) ||
            (d->device && (!d->encoding || pool->pool != (d->codec == kNVVideoCodecH264 ? avcStreamPool : 0U))))
            return Invalid;
    } else if (!d->mask || d->device || pool->pool || pool->count != 1 || pool->size > kNVVideoMaxStream)
        return Invalid;
    const auto stride = encode ? streamStride(pool->size) : pool->size;
    const size_t total = size_t(stride) * pool->count;
    void *base = nullptr;
    if (posix_memalign(&base, 4096, total))
        return NoMemory;
    memset(base, 0, total);
    d->stream = static_cast<uint8_t *>(base);
    d->bytes = pool->size;
    d->streamPool = pool->pool;
    d->streamCount = pool->count;
    for (unsigned i = 0; i < pool->count; ++i)
        pool->buffers[i] = d->stream + i * stride;
    return Success;
}

int Driver::freeStream(Driver *d, uint32_t pool) {
    if (!d)
        return Invalid;
    std::lock_guard guard(d->lock);
    if ((d->device && !d->encoding) || !d->stream || pool != d->streamPool)
        return Invalid;
    free(d->stream);
    d->stream = nullptr;
    d->lastHevc.reset();
    d->streamPool = d->streamCount = 0;
    d->bytes = 0;
    return Success;
}

static bool validAvcSize(uint32_t w, uint32_t h) {
    return w >= 48 && w <= 4096 && h >= 16 && h <= 4096 && !((w | h) & 15U);
}

int Driver::pixelInfo(Driver *d, PixelInfo *info) {
    if (!d || !info || info->planes != 2)
        return Invalid;
    const auto &r = info->request;
    const uint32_t codec = decodeCodec({r.kind, r.selector, r.engine});
    uint32_t bps = 1;
    if (codec == kNVVideoCodecHEVC && (d->mask & kNVVideoCodecHEVC)) {
        const uint32_t depth = pixelDepth(info->format);
        if (r.output > 8 || !depth || !validHevcSize(info->width, info->height))
            return Invalid;
        bps = depth > 8 ? 2 : 1;
    } else if (codec != kNVVideoCodecH264 ||
               r.output != 1 ||
               !matches(info->format, nv12) ||
               !validAvcSize(info->width, info->height))
        return Invalid;
    const auto &g = info->geometry;
    if (!g.width || !g.height || !g.pitch || !g.alignment)
        return Invalid;
    const uint32_t align = 128U * bps;
    for (unsigned i = 0; i < 2; ++i) {
        g.width[i] = info->width >> i;
        g.height[i] = info->height >> i;
        g.pitch[i] = (info->width * bps + align - 1U) & ~(align - 1U);
        g.alignment[i] = align;
    }
    return Success;
}

int Driver::allocateHevcPixels(Driver *d, PixelPool *pool) {
    if (!validHevcSize(pool->width, pool->height))
        return Invalid;
    uint32_t depth = 0;
    for (uint32_t i = 0; i < pool->count; ++i) {
        const auto &p = pool->records[i];
        const uint32_t recordDepth = pixelDepth(p.format);
        if (!recordDepth || p.planes != 2 || (i && recordDepth != depth))
            return Invalid;
        depth = recordDepth;
    }
    if (d->device && d->codec == kNVVideoCodecHEVC && depth != d->decodeDepth)
        return Invalid;
    return Success;
}

int Driver::allocatePixels(Driver *d, PixelPool *pool) {
    if (!d || !pool || !pool->records || !pool->count || pool->count > poolLimit)
        return Invalid;
    std::lock_guard guard(d->lock);
    if (d->gvaHevc) {
        if (!d->encoding || !d->device || d->qpMap || pool->pool != hevcQpPool || pool->count != 1 || pool->height != 1)
            return Invalid;
        auto &p = pool->records[0];
        const auto cells = [&](unsigned block) {
            return ((d->width + block - 1) / block) * ((d->height + block - 1) / block);
        };
        if (p.planes > 1 ||
            !matches(p.format, raw) ||
            !p.addresses ||
            (pool->width != 4 * cells(64) && pool->width != 4 * cells(32)))
            return Invalid;
        d->qpMap.reset(new (std::nothrow) uint32_t[pool->width / 4] {});
        if (!d->qpMap)
            return NoMemory;
        p.planes = 1;
        p.addresses[0] = d->qpMap.get();
        return Success;
    }
    if (pool->pool == macroblockPool) {
        if (!d->encoding || !d->device || d->count)
            return Invalid;
        if (pool->width != d->width || pool->height != d->height || d->codec != kNVVideoCodecH264)
            return Invalid;
        for (unsigned i = 0; i < pool->count; ++i)
            if (pool->records[i].planes > 1 || !matches(pool->records[i].format, raw) || !pool->records[i].addresses)
                return Invalid;
        const size_t blocks = size_t((d->width + 15) / 16) * ((d->height + 15) / 16);
        const size_t size = (blocks * 64 + 64 + 4095) & ~size_t(4095);
        for (unsigned i = 0; i < pool->count; ++i) {
            if (posix_memalign(&d->mbData[i], 4096, size)) {
                d->mbData[i] = nullptr;
                d->releaseMbData();
                return NoMemory;
            }
            memset(d->mbData[i], 0, size);
        }
        for (unsigned i = 0; i < pool->count; ++i) {
            pool->records[i].planes = 1;
            pool->records[i].addresses[0] = d->mbData[i];
        }
        d->count = pool->count;
        return Success;
    }
    if ((d->mask & kNVVideoCodecHEVC) && (pool->pool == 8 || (pool->pool == 1 && d->codec == kNVVideoCodecHEVC)))
        return allocateHevcPixels(d, pool);
    if (pool->pool != 1 || !validAvcSize(pool->width, pool->height))
        return Invalid;
    if (!d->device || d->encoding || d->codec != kNVVideoCodecH264 || d->count)
        return Invalid;
    for (uint32_t i = 0; i < pool->count; ++i) {
        const auto &p = pool->records[i];
        if (!matches(p.format, nv12) || p.planes != 2)
            return Invalid;
    }
    // NVDEC owns the tiled DPB. QT0 supplies the linear output in the linked command.
    d->width = pool->width;
    d->height = pool->height;
    d->count = pool->count;
    return Success;
}

int Driver::freePixels(Driver *d, uint32_t pool) {
    if (!d)
        return Invalid;
    std::lock_guard guard(d->lock);
    if (d->gvaHevc) {
        if (pool != hevcQpPool || !d->qpMap)
            return Invalid;
        d->qpMap.reset();
        return Success;
    }
    if (pool == macroblockPool && (d->encodeMask & kNVVideoCodecH264)) {
        if (!d->device || !d->encoding || d->codec != kNVVideoCodecH264 || !d->count)
            return Invalid;
        d->releaseMbData();
    } else if ((d->mask & kNVVideoCodecHEVC) && (pool == 8 || (pool == 1 && d->codec == kNVVideoCodecHEVC))) {
        return Success;
    } else if (pool != 1 || !d->device || d->encoding || d->codec != kNVVideoCodecH264 || !d->count)
        return Invalid;
    d->count = 0;
    return Success;
}

}
