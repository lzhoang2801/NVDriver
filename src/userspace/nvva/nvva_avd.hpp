//
// nvva_avd.hpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvva_avd_hpp
#define nvva_avd_hpp

#include "nvva_avd_abi.hpp"
#include "nvva_device.hpp"
#include "nvva_encode.hpp"
#include "nvva_hevc.hpp"
#include "nvva_vp9.hpp"

#include <cstdlib>
#include <memory>
#include <mutex>
#include <new>
#include <os/log.h>
#include <vector>

namespace nvva::avd {

enum Status { Success = 0, Failed = 1, Invalid = 5, NoMemory = 7, UnsupportedContext = 10 };
static constexpr uint32_t renderer = 0x1040008;
static constexpr uint32_t engineID = 0;
static constexpr Format raw {'rawb', 1}, nv12 {'NV12', 5}, x420 {'x420', 5}, f420 {'420f', 5}, xf20 {'xf20', 5};
static constexpr uint32_t hevcSelector = 0x800;
static constexpr uint32_t vp9Selector = 0x1000;

static bool matches(Format a, Format b) { return a.code == b.code && a.layout == b.layout; }

static bool direct(uint32_t kind, uint64_t selector, uint32_t engine) {
    return kind == 1 && selector == 0x200 && engine == engineID;
}

static bool hevcFunction(uint32_t kind, uint64_t selector, uint32_t engine) {
    return kind == 1 && selector == hevcSelector && engine == engineID;
}

static bool vp9Function(uint32_t kind, uint64_t selector, uint32_t engine) {
    return kind == 1 && selector == vp9Selector && engine == engineID;
}

static bool hevcOutput(Format f, uint32_t &depth) {
    if (!f.layout || f.layout != 5)
        return false;
    if (f.code == nv12.code || f.code == f420.code || f.code == 0x34323076U) {
        depth = 8;
        return true;
    }
    if (f.code == x420.code || f.code == xf20.code) {
        depth = 10;
        return true;
    }
    return false;
}

struct Catalog {
    Engine engine {engineID, "NVDEC"};
    const Engine *engines[1] {&engine};
    FunctionCaps output {{0x10, 1, engineID}, {UINT64_MAX, UINT64_MAX}, 1, {nv12}, 1, {nv12}, nullptr};
    FunctionCaps decode {{1, 0x200, engineID}, {}, 1, {raw}, 1, {nv12}, &output};
    // QT0 negotiates NV12 output separately even when the decode command already supplies the surface.
    FunctionCaps transfer {{2, 0x10, engineID}, {UINT64_MAX, UINT64_MAX}, 1, {nv12}, 1, {nv12}, nullptr};
    FunctionCaps hevc {{1, hevcSelector, engineID}, {0x2d000000, 0x2d000000}, 1, {raw}, 4, {nv12, x420, f420, xf20}, nullptr};
    FunctionCaps vp9 {{1, vp9Selector, engineID}, {0x2d000000, 0x2d000000}, 1, {raw}, 4, {nv12, x420, f420, xf20}, nullptr};
    FunctionCaps encodeAvc {
        {0x20, avcEncodeSelector, engineID}, {UINT64_MAX, UINT64_MAX}, 1, {nv12}, 1, {raw}, nullptr};
    FunctionCaps encodeHevc {
        {0x20, hevcEncodeSelector, engineID}, {UINT64_MAX, UINT64_MAX}, 2, {nv12, x420}, 1, {raw}, nullptr};
    const FunctionCaps *roots[6] {};
    Capabilities caps {{1, engines}, {0, roots}};

    explicit Catalog(uint32_t mask, uint32_t encodeMask = 0) {
        uint32_t n = 0;
        if (mask & kNVVideoCodecH264) {
            roots[n++] = &decode;
            roots[n++] = &transfer;
        }
        if (mask & kNVVideoCodecHEVC)
            roots[n++] = &hevc;
        if (mask & kNVVideoCodecVP9)
            roots[n++] = &vp9;
        if (encodeMask & kNVVideoCodecH264)
            roots[n++] = &encodeAvc;
        if (encodeMask & kNVVideoCodecHEVC)
            roots[n++] = &encodeHevc;
        caps.functions.count = n;
    }
    Catalog(const Catalog &) = delete;
    Catalog &operator=(const Catalog &) = delete;
};

struct Accelerator {
    Table table {};
    io_service_t service = 0;
    uint32_t mask = 0;
    Catalog catalog;

    uint32_t encodeMask, encodeClass;
    explicit Accelerator(uint32_t decodeMask, uint32_t enc, uint32_t cls)
        : mask(decodeMask), catalog(decodeMask, enc), encodeMask(enc), encodeClass(cls) {}

    ~Accelerator() {
        if (service)
            IOObjectRelease(service);
    }
};

struct Completion {
    uint64_t token = 0, ticket = 0;
    IOSurfaceRef surface = nullptr;

    void release() {
        if (surface)
            CFRelease(surface);
        surface = nullptr;
        token = ticket = 0;
    }
    ~Completion() { release(); }
};

struct Driver {
    Catalog catalog;
    uint32_t mask = 0;
    io_service_t service = 0;
    std::mutex lock;
    std::mutex queryLock;
    std::unique_ptr<NVVADevice> device;
    NVVAH264 parser;
    NVVAHEVC hevc;
    std::unique_ptr<NVHEVCPicture> hevcPicture;
    std::vector<uint8_t> hevcStream;
    std::vector<NVVAHevcSlice> hevcSlices;
    uint32_t codec = 0;
    uint32_t hevcWidth = 0, hevcHeight = 0, hevcDepth = 0;
    uint32_t vp9Width = 0, vp9Height = 0, vp9Depth = 0;
    std::unique_ptr<NVVP9Picture> vp9Picture;
    uint32_t contextCount = 0;
    uint8_t *stream = nullptr;
    uint32_t bytes = 0;
    uint32_t width = 0, height = 0, count = 0;
    void *mbData[32] {};
    Completion pending[32];
    uint64_t serial = 0;

    uint32_t encodeMask, encodeClass, encodeDepth = 0, streamPool = 0, streamCount = 0;
    bool encoding = false;
    bool gvaHevc = false;
    std::unique_ptr<uint32_t[]> qpMap;
    struct {
        IOSurfaceRef input, recon;
        int32_t poc;
        uint32_t read, write, cost;
        uint64_t ticket;
    } lastHevc {};

    explicit Driver(uint32_t m, uint32_t enc = 0, uint32_t cls = 0)
        : catalog(m, enc), mask(m), encodeMask(enc), encodeClass(cls) {}

    ~Driver() {
        device.reset();
        releaseMbData();
        free(stream);
        if (service)
            IOObjectRelease(service);
    }

    void releaseMbData() {
        for (auto &p : mbData) {
            free(p);
            p = nullptr;
        }
    }

    static int create(Driver **out, const DriverCreate *in) {
        if (!out)
            return Invalid;
        *out = nullptr;
        if (!in || (in->index && in->index != UINT32_MAX) || !in->table || in->table->create != create ||
            !in->table->owner)
            return Invalid;
        auto *owner = static_cast<Accelerator *>(in->table->owner);
        if (&owner->table != in->table || !owner->service ||
            (in->index == UINT32_MAX && !(owner->encodeMask & kNVVideoCodecHEVC)))
            return Invalid;
        std::unique_ptr<Driver> driver(new (std::nothrow) Driver(owner->mask, owner->encodeMask, owner->encodeClass));
        if (!driver)
            return NoMemory;
        if (IOObjectRetain(owner->service) != KERN_SUCCESS)
            return Failed;
        driver->service = owner->service;
        driver->gvaHevc = in->index == UINT32_MAX;
        if (driver->gvaHevc)
            os_log(OS_LOG_DEFAULT, "NVVADriver GVA HEVC driver, NVENC class 0x%x", owner->encodeClass);
        *out = driver.release();
        return Success;
    }

    static int destroy(Driver *d) {
        if (!d)
            return Invalid;
        {
            std::lock_guard queries(d->queryLock);
            std::lock_guard guard(d->lock);
            d->device.reset();
        }
        delete d;
        return Success;
    }

    static int createContexts(Driver *d, ContextInit *init) {
        if (!d || !init || !init->contexts)
            return Invalid;
        const auto &c = *init->contexts;
        if (!c.handles ||
            (c.functions.count != 1 && c.functions.count != 2) ||
            !c.functions.items ||
            !c.functions.items[0])
            return UnsupportedContext;
        const auto &f = *c.functions.items[0];
        uint32_t codec = 0, depth = 8, w = 0, h = 0;
        const uint32_t enc = encodeCodec(f);
        if (d->gvaHevc && enc != kNVVideoCodecHEVC)
            return UnsupportedContext;
        if (enc && (enc & d->encodeMask)) {
            const auto &r = *reinterpret_cast<const FunctionRequest *>(&f);
            if (c.functions.count != 1 ||
                r.next ||
                !nvEncodeDimensions(enc, r.width, r.height) ||
                !hevcOutput(r.input, depth) ||
                (enc == kNVVideoCodecH264 && depth != 8) ||
                !matches({r.pixelFormat, r.outputLayout}, raw))
                return UnsupportedContext;
            codec = enc;
            w = r.width;
            h = r.height;
        } else if (direct(f.kind, f.selector, f.engine) && (d->mask & kNVVideoCodecH264)) {
            codec = kNVVideoCodecH264;
        } else if (hevcFunction(f.kind, f.selector, f.engine) && (d->mask & kNVVideoCodecHEVC)) {
            const auto &r = *reinterpret_cast<const FunctionRequest *>(&f);
            if (c.functions.count != 1 || !hevcOutput({r.pixelFormat, 5}, depth) || !validHevcSize(r.width, r.height))
                return UnsupportedContext;
            codec = kNVVideoCodecHEVC;
            w = r.width;
            h = r.height;
        } else if (vp9Function(f.kind, f.selector, f.engine) && (d->mask & kNVVideoCodecVP9)) {
            const auto &r = *reinterpret_cast<const FunctionRequest *>(&f);
            if (c.functions.count != 1 || !hevcOutput({r.pixelFormat, 5}, depth) || !validVp9Size(r.width, r.height))
                return UnsupportedContext;
            codec = kNVVideoCodecVP9;
            w = r.width;
            h = r.height;
        } else {
            return UnsupportedContext;
        }
        if (codec == kNVVideoCodecH264 && c.functions.count == 2) {
            const auto *transfer = c.functions.items[1];
            if (!transfer || transfer->kind != 2 || transfer->selector != 0x10 || transfer->engine != engineID)
                return UnsupportedContext;
        }
        std::lock_guard guard(d->lock);
        if (d->device ||
            (!enc && (!d->stream || d->streamPool)) ||
            (enc && d->stream && d->streamPool != (enc == kNVVideoCodecH264 ? 0x16U : 0U)))
            return Invalid;
        std::unique_ptr<NVVADevice> device(new (std::nothrow) NVVADevice);
        if (!device)
            return NoMemory;
        if (!device->open(d->service))
            return Failed;
        d->device = std::move(device);
        d->encoding = enc != 0;
        if (enc) {
            d->width = w;
            d->height = h;
            d->encodeDepth = d->gvaHevc ? 0 : depth;
        }
        d->codec = codec;
        d->hevcWidth = codec == kNVVideoCodecHEVC ? w : 0;
        d->hevcHeight = codec == kNVVideoCodecHEVC ? h : 0;
        d->hevcDepth = codec == kNVVideoCodecHEVC ? depth : 0;
        d->vp9Width = codec == kNVVideoCodecVP9 ? w : 0;
        d->vp9Height = codec == kNVVideoCodecVP9 ? h : 0;
        d->vp9Depth = codec == kNVVideoCodecVP9 ? depth : 0;
        d->contextCount = c.functions.count;
        c.handles[0] = d->device.get();
        if (d->contextCount == 2)
            c.handles[1] = &d->catalog.transfer;
        init->caps = &d->catalog.caps;
        return Success;
    }

    static int deleteContexts(Driver *d, const List<void *> *contexts) {
        if (!d || !contexts || !contexts->items)
            return Invalid;
        std::lock_guard queries(d->queryLock);
        std::lock_guard guard(d->lock);
        if (!d->device ||
            contexts->count != d->contextCount ||
            contexts->items[0] != d->device.get() ||
            (d->contextCount == 2 && contexts->items[1] != &d->catalog.transfer))
            return Invalid;
        d->contextCount = 0;
        d->device.reset();
        d->parser = NVVAH264 {};
        d->hevc = NVVAHEVC {};
        d->encoding = false;
        d->codec = 0;
        d->hevcWidth = d->hevcHeight = d->hevcDepth = 0;
        d->vp9Width = d->vp9Height = d->vp9Depth = 0;
        for (auto &entry : d->pending)
            entry.release();
        d->qpMap.reset();
        d->lastHevc = {};
        d->releaseMbData();
        d->count = 0;
        return Success;
    }

    static int allocateEncodeStream(Driver *d, StreamPool *pool) {
        if (d->gvaHevc && (pool->count != 1 || pool->pool))
            return Invalid;
        if (!pool->buffers ||
            !matches(pool->format, raw) ||
            !pool->count ||
            pool->count > 32 ||
            pool->size < 256 ||
            pool->size > (128U << 20) / pool->count ||
            (pool->pool != 0 && pool->pool != 0x16))
            return Invalid;
        if (d->stream || (d->device && (!d->encoding || pool->pool != (d->codec == kNVVideoCodecH264 ? 0x16U : 0U))))
            return Invalid;
        const auto stride = (pool->size + 4095U) & ~4095U;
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

    int submitEncode(const Command &c, uint64_t &token) {
        if (!device || c.context != device.get() || !stream || encodeCodec(c.function) != codec || serial == UINT64_MAX)
            return Invalid;
        auto *payload = gvaHevc ? static_cast<HevcEncodePayload *>(const_cast<void *>(c.payload)) : nullptr;
        uint32_t depth = encodeDepth;
        if (payload) {
            // The context predates pixel format negotiation in AppleGVAHEVCEncoder.
            if (!payload->surface || !hevcOutput({IOSurfaceGetPixelFormat(payload->surface), 5}, depth) ||
                (encodeDepth && depth != encodeDepth) || payload->read != payload->write)
                return Invalid;
        }
        EncodeFrame frame {};
        if (!frame.parse(c, width, height, depth, bytes) ||
            frame.index >= streamCount ||
            pending[frame.index].token)
            return Invalid;
        const size_t w = IOSurfaceGetWidth(frame.surface), h = IOSurfaceGetHeight(frame.surface);
        const uint32_t alignment = codec == kNVVideoCodecH264 ? 16 : 32;
        const bool tu = encodeClass == 0xc4b7;
        if (w > width ||
            h > height ||
            width - w >= (tu && !(width & 63) ? 64U : alignment) ||
            height - h >= (tu && !(height & 31) ? 32U : alignment) ||
            !nvEncodeDimensions(codec, static_cast<uint32_t>(w), static_cast<uint32_t>(h)))
            return Invalid;
        auto &p = frame.pic;
        p.width = static_cast<uint32_t>(w);
        p.height = static_cast<uint32_t>(h);
        if (tu) {
            if (codec == kNVVideoCodecHEVC)
                p.level = 0;
            p.level = nvTu10xLevel(p);
            if (!nvTu10xSupported(p))
                return UnsupportedContext;
        } else if (p.qp > 51)
            return Invalid;
        const auto format = IOSurfaceGetPixelFormat(frame.surface);
        if (p.depth == 10 ? (format != 'x420' && format != 'xf20') : (format != '420v' && format != '420f'))
            return Invalid;
        auto &entry = pending[frame.index];
        if (payload && !p.idr && payload->recon && lastHevc.input == payload->surface && lastHevc.recon == payload->recon &&
            lastHevc.poc == payload->poc && lastHevc.write == payload->read) {
            // A rate-control retry must not advance NVENC's private reference chain.
            payload->read = lastHevc.read;
            payload->stats[15] = lastHevc.cost;
            entry.ticket = lastHevc.ticket;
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
        uint64_t ticket = 0;
        auto *buffer = stream + frame.index * ((bytes + 4095U) & ~4095U);
        auto request = p;
        request.capacity -= prefix + 1;
        if (!request.capacity || !device->encode(request, frame.surface, data, result, ticket) ||
            !frame.publish(buffer, headers, prefix, data, result))
            return Failed;
        if (payload) {
            if (!encodeDepth)
                os_log(OS_LOG_DEFAULT, "NVVADriver GVA HEVC first frame %ux%u depth %u, headers %u, slice %u",
                       p.width, p.height, depth, prefix, result.bytes);
            encodeDepth = depth;
            lastHevc = {payload->surface, payload->recon, payload->poc, frame.read, uint32_t(payload->write), result.cost, ticket};
        }
        entry.ticket = ticket;
        token = entry.token = ++serial;
        return Success;
    }

    static int streamInfo(Driver *d, StreamInfo *info) {
        if (d &&
            info &&
            (d->encodeMask & encodeCodec({info->request.kind, info->request.selector, info->request.engine})) &&
            matches(info->format, raw) &&
            info->size &&
            info->size <= (128U << 20)) {
            info->alignment = info->granularity = 4096;
            memset(info->padding, 0, sizeof(info->padding));
            return Success;
        }
        if (!d ||
            !info ||
            !(direct(info->request.kind, info->request.selector, info->request.engine) ||
              hevcFunction(info->request.kind, info->request.selector, info->request.engine) ||
              vp9Function(info->request.kind, info->request.selector, info->request.engine)) ||
            info->request.output ||
            !matches(info->format, raw) ||
            !info->size ||
            info->size > kNVVideoMaxStream)
            return Invalid;
        info->alignment = info->granularity = 4096;
        for (auto &n : info->padding)
            n = 0;
        return Success;
    }

    static int allocateStream(Driver *d, StreamPool *pool) {
        if (!d || !pool)
            return Invalid;
        std::lock_guard guard(d->lock);
        if ((pool->pool == 0x16 && (d->encodeMask & kNVVideoCodecH264)) || d->encoding)
            return allocateEncodeStream(d, pool);
        if (pool->pool ||
            !matches(pool->format, raw) ||
            pool->count != 1 ||
            !pool->buffers ||
            !pool->size ||
            pool->size > kNVVideoMaxStream)
            return Invalid;
        if (d->stream)
            return Invalid;
        void *storage = nullptr;
        if (posix_memalign(&storage, 4096, pool->size))
            return NoMemory;
        d->bytes = pool->size;
        d->stream = static_cast<uint8_t *>(storage);
        memset(d->stream, 0, d->bytes);
        d->streamCount = 1;
        pool->buffers[0] = d->stream;
        return Success;
    }

    static int freeStream(Driver *d, uint32_t pool) {
        if (!d)
            return Invalid;
        std::lock_guard guard(d->lock);
        if ((d->device && !d->encoding) || !d->stream || pool != d->streamPool)
            return Invalid;
        free(d->stream);
        d->stream = nullptr;
        d->lastHevc = {};
        d->streamPool = d->streamCount = 0;
        d->bytes = 0;
        return Success;
    }

    static bool validSize(uint32_t w, uint32_t h) {
        return w >= 48 && w <= 4096 && h >= 16 && h <= 4096 && !((w | h) & 15U);
    }

    static bool validVp9Size(uint32_t w, uint32_t h) {
        return w >= 1 && w <= kNVVP9MaxDimension && h >= 1 && h <= kNVVP9MaxDimension;
    }

    static bool validHevcSize(uint32_t w, uint32_t h) {
        return w >= 48 && w <= kNVHEVCMaxDimension && h >= 16 && h <= kNVHEVCMaxDimension && !((w | h) & 1U);
    }

    static int hevcPixelInfo(PixelInfo *info) {
        uint32_t depth = 0;
        if (info->request.output > 8 || !hevcOutput(info->format, depth) || info->planes != 2 ||
            !validHevcSize(info->width, info->height))
            return Invalid;
        const auto &g = info->geometry;
        if (!g.width || !g.height || !g.pitch || !g.alignment)
            return Invalid;
        const uint32_t bps = depth > 8 ? 2 : 1, align = 128U * bps;
        for (unsigned i = 0; i < 2; ++i) {
            g.width[i] = (info->width + i) >> i;
            g.height[i] = (info->height + i) >> i;
            g.pitch[i] = (info->width * bps + align - 1U) & ~(align - 1U);
            g.alignment[i] = align;
        }
        return Success;
    }

    static int pixelInfo(Driver *d, PixelInfo *info) {
        if (d && info && (d->mask & kNVVideoCodecHEVC) &&
            hevcFunction(info->request.kind, info->request.selector, info->request.engine))
            return hevcPixelInfo(info);
        if (!d ||
            !info ||
            !direct(info->request.kind, info->request.selector, info->request.engine) ||
            info->request.output != 1 ||
            !matches(info->format, nv12) ||
            info->planes != 2 ||
            !validSize(info->width, info->height))
            return Invalid;
        const auto &g = info->geometry;
        if (!g.width || !g.height || !g.pitch || !g.alignment)
            return Invalid;
        for (unsigned i = 0; i < 2; ++i) {
            g.width[i] = info->width >> i;
            g.height[i] = info->height >> i;
            g.pitch[i] = (info->width + 127U) & ~127U;
            g.alignment[i] = 128;
        }
        return Success;
    }

    static int allocateHevcPixels(Driver *d, PixelPool *pool) {
        if (!validHevcSize(pool->width, pool->height) || !pool->records || !pool->count || pool->count > 32)
            return Invalid;
        std::lock_guard guard(d->lock);
        uint32_t depth = 0;
        for (uint32_t i = 0; i < pool->count; ++i) {
            const auto &p = pool->records[i];
            uint32_t recordDepth = 0;
            if (!hevcOutput(p.format, recordDepth) || p.planes != 2 || (i && recordDepth != depth))
                return Invalid;
            depth = recordDepth;
        }
        if (d->device && d->codec == kNVVideoCodecHEVC && depth != d->hevcDepth)
            return Invalid;
        return Success;
    }

    static int allocatePixels(Driver *d, PixelPool *pool) {
        if (d && pool && d->gvaHevc) {
            std::lock_guard guard(d->lock);
            if (!d->encoding || !d->device || d->qpMap || pool->pool != 27 || pool->count != 1 ||
                !pool->records || pool->height != 1)
                return Invalid;
            auto &p = pool->records[0];
            const auto cells = [&](unsigned block) {
                return ((d->width + block - 1) / block) * ((d->height + block - 1) / block);
            };
            if (p.planes > 1 || !matches(p.format, raw) || !p.addresses ||
                (pool->width != 4 * cells(64) && pool->width != 4 * cells(32)))
                return Invalid;
            d->qpMap.reset(new (std::nothrow) uint32_t[pool->width / 4] {});
            if (!d->qpMap)
                return NoMemory;
            p.planes = 1;
            p.addresses[0] = d->qpMap.get();
            return Success;
        }
        if (d && pool && pool->pool == 14) {
            std::lock_guard guard(d->lock);
            if (!d->encoding || !d->device || !pool->count || pool->count > 32 || !pool->records || d->count)
                return Invalid;
            if (pool->width != d->width || pool->height != d->height || d->codec != kNVVideoCodecH264)
                return Invalid;
            for (unsigned i = 0; i < pool->count; ++i)
                if (pool->records[i].planes > 1 ||
                    !matches(pool->records[i].format, raw) ||
                    !pool->records[i].addresses)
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
        if (d && pool && (d->mask & kNVVideoCodecHEVC) &&
            (pool->pool == 8 || (pool->pool == 1 && d->codec == kNVVideoCodecHEVC)))
            return allocateHevcPixels(d, pool);
        if (!d ||
            !pool ||
            pool->pool != 1 ||
            !validSize(pool->width, pool->height) ||
            !pool->records ||
            !pool->count ||
            pool->count > 32)
            return Invalid;
        std::lock_guard guard(d->lock);
        if (!d->device || d->count)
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

    static int freePixels(Driver *d, uint32_t pool) {
        if (d && d->gvaHevc) {
            std::lock_guard guard(d->lock);
            if (pool != 27 || !d->qpMap)
                return Invalid;
            d->qpMap.reset();
            return Success;
        }
        if (d && pool == 14 && (d->encodeMask & kNVVideoCodecH264)) {
            std::lock_guard guard(d->lock);
            if (d->device && !d->encoding)
                return Invalid;
            d->releaseMbData();
            d->count = 0;
            return Success;
        }
        if (d && (d->mask & kNVVideoCodecHEVC) && (pool == 8 || (pool == 1 && d->codec == kNVVideoCodecHEVC)))
            return Success;
        if (!d || pool != 1)
            return Invalid;
        std::lock_guard guard(d->lock);
        if (!d->count)
            return Invalid;
        d->count = 0;
        return Success;
    }

    int submit(const Picture &pic, const Output &out, uint64_t &token) {
        if (pic.pool != 1 ||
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

    int submitHevc(const HevcPicture &pic, uint64_t &token) {
        if (!pic.surface ||
            !pic.sps ||
            !pic.pps ||
            !pic.slices ||
            !pic.sliceCount ||
            pic.sliceCount > kNVHEVCMaxSlices ||
            !stream ||
            serial == UINT64_MAX)
            return Invalid;
        Completion *entry = nullptr;
        for (auto &candidate : pending) {
            if (!candidate.token) {
                entry = &candidate;
                break;
            }
        }
        if (!entry)
            return Invalid;
        hevcSlices.resize(pic.sliceCount);
        uint64_t needed = 0;
        for (uint32_t i = 0; i < pic.sliceCount; ++i) {
            const auto &s = pic.slices[i];
            if (!s.nal ||
                s.nalLength < 3 ||
                s.nalOffset > bytes ||
                s.nalLength > bytes - s.nalOffset ||
                s.nal != stream + s.nalOffset)
                return Invalid;
            hevcSlices[i] = {s.nal, s.nalLength};
            needed += 3ULL + s.nalLength;
        }
        if (needed > kNVVideoMaxStream)
            return Invalid;
        if (hevcStream.size() < needed)
            hevcStream.resize(static_cast<size_t>(needed));
        if (!hevcPicture) {
            hevcPicture.reset(new (std::nothrow) NVHEVCPicture);
            if (!hevcPicture)
                return NoMemory;
        }
        NVVAHevcFormat format {};
        if (!NVVAHEVC::readFormat(pic.sps, format) || format.bitDepth != hevcDepth || format.width < hevcWidth ||
            format.height < hevcHeight)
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

    int submitVp9(const Vp9Picture &pic, uint64_t &token) {
        if (!pic.surface || !stream || serial == UINT64_MAX || pic.tilesPresent)
            return Invalid;
        Completion *entry = nullptr;
        for (auto &candidate : pending) {
            if (!candidate.token) {
                entry = &candidate;
                break;
            }
        }
        if (!entry)
            return Invalid;
        if (!vp9Picture) {
            vp9Picture.reset(new (std::nothrow) NVVP9Picture);
            if (!vp9Picture)
                return NoMemory;
        }
        const uint8_t *frame = nullptr;
        if (vp9::build(pic, stream, bytes, vp9Width, vp9Height, vp9Depth, *vp9Picture, frame) != vp9::Build::Ok)
            return Invalid;
        CFRetain(pic.surface);
        if (!device->decodeVp9(*vp9Picture, frame, vp9Picture->frameBytes, pic.surface, entry->ticket)) {
            CFRelease(pic.surface);
            return Failed;
        }
        entry->surface = pic.surface;
        token = entry->token = ++serial;
        return Success;
    }

    static int scheduleVp9(Driver *d, const Command &c, uint64_t &token) {
        if (!d->device ||
            !vp9Function(c.function.kind, c.function.selector, c.function.engine) ||
            c.context != d->device.get() ||
            !c.payload ||
            c.dependency ||
            c.next)
            return Invalid;
        return d->submitVp9(*static_cast<const Vp9Picture *>(c.payload), token);
    }

    static int scheduleHevc(Driver *d, const Command &c, uint64_t &token) {
        if (!d->device ||
            !hevcFunction(c.function.kind, c.function.selector, c.function.engine) ||
            c.context != d->device.get() ||
            !c.payload ||
            c.dependency ||
            c.next)
            return Invalid;
        return d->submitHevc(*static_cast<const HevcPicture *>(c.payload), token);
    }

    static int schedule(Driver *d, const List<const Command *> *commands, List<uint64_t> *tokens) {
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
        if (d->encoding) {
            const int status = d->submitEncode(c, tokens->items[0]);
            if (d->gvaHevc && status != Success)
                os_log_error(OS_LOG_DEFAULT, "NVVADriver GVA HEVC schedule failed %d", status);
            return status;
        }
        if (d->codec == kNVVideoCodecHEVC)
            return scheduleHevc(d, c, tokens->items[0]);
        if (d->codec == kNVVideoCodecVP9)
            return scheduleVp9(d, c, tokens->items[0]);
        const auto *tail = c.next;
        if (!d->device ||
            !d->count ||
            !direct(c.function.kind, c.function.selector, c.function.engine) ||
            c.context != d->device.get() ||
            !c.payload ||
            c.dependency ||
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

    static int query(Driver *d, List<Query> *queries) {
        if (!d || !queries || queries->count != 1 || !queries->items)
            return Invalid;
        std::lock_guard session(d->queryLock);
        std::unique_lock guard(d->lock);
        auto &q = queries->items[0];
        q.status = 3;
        q.detail = 4;
        if (!q.token || q.engine != engineID || q.wait > 1)
            return Invalid;
        for (auto &entry : d->pending) {
            if (entry.token == q.token) {
                if (!d->device)
                    return Invalid;
                if (d->device->pending(entry.ticket)) {
                    if (!q.wait)
                        return Invalid;
                    // Keep the context alive while allowing schedule to enqueue the next picture.
                    guard.unlock();
                    const bool done = d->device->wait(entry.ticket);
                    guard.lock();
                    if (!done)
                        return Failed;
                }
                if (!d->device->retire(entry.ticket))
                    return Failed;
                entry.release();
                q.status = 1;
                q.detail = 0;
                return Success;
            }
        }
        return Invalid;
    }

    static int unsupported(Driver *, void *) { return Invalid; }

    static int setContext(Driver *d, void *arg) {
        const auto *list = static_cast<const List<ContextParam> *>(arg);
        if (!d || !list || !list->count || list->count > 8 || !list->items)
            return Invalid;
        std::lock_guard guard(d->lock);
        if (d->encoding && d->device) {
            if (d->gvaHevc) {
                const auto &item = list->items[0];
                return list->count == 1 && encodeCodec(item.function) == kNVVideoCodecHEVC &&
                               item.context == d->device.get() && item.key == 1 && item.value
                           ? Success
                           : Invalid;
            }
            for (uint32_t i = 0; i < list->count; ++i)
                if (encodeCodec(list->items[i].function) != d->codec ||
                    list->items[i].context != d->device.get() ||
                    (list->items[i].key != 4 && list->items[i].key != 5))
                    return Invalid;
            return Success;
        }
        if (d->codec != kNVVideoCodecHEVC || !d->device)
            return Invalid;
        for (uint32_t i = 0; i < list->count; ++i) {
            const auto &item = list->items[i];
            if (!hevcFunction(item.function.kind, item.function.selector, item.function.engine) ||
                item.context != d->device.get() ||
                item.key != 1)
                return Invalid;
        }
        return Success;
    }

    static int setDriver(Driver *d, const List<Parameter> *params) {
        if (!d ||
            !params ||
            params->count != 1 ||
            !params->items ||
            params->items[0].key != 6 ||
            !params->items[0].value)
            return Invalid;
        // QT0's frame-rate hint does not control NVDEC clocks.
        return Success;
    }

    static int getDriver(Driver *d, List<Parameter> *params) {
        if (!d || !params || params->count != 1 || !params->items || params->items[0].key != 14)
            return Invalid;
        params->items[0].value = &d->catalog.caps;
        return Success;
    }
};

}

#endif
