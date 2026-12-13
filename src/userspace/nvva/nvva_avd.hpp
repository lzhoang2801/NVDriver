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
#include "nvva_hevc.hpp"
#include "nvva_vp9.hpp"

#include <cstdlib>
#include <memory>
#include <mutex>
#include <new>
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
    const FunctionCaps *roots[4] {};
    Capabilities caps {{1, engines}, {0, roots}};

    explicit Catalog(uint32_t mask) {
        uint32_t n = 0;
        if (mask & kNVVideoCodecH264) {
            roots[n++] = &decode;
            roots[n++] = &transfer;
        }
        if (mask & kNVVideoCodecHEVC)
            roots[n++] = &hevc;
        if (mask & kNVVideoCodecVP9)
            roots[n++] = &vp9;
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

    explicit Accelerator(uint32_t decodeMask) : mask(decodeMask), catalog(decodeMask) {}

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
    Completion pending[32];
    uint64_t serial = 0;

    explicit Driver(uint32_t m) : catalog(m), mask(m) {}

    ~Driver() {
        device.reset();
        free(stream);
        if (service)
            IOObjectRelease(service);
    }

    static int create(Driver **out, const DriverCreate *in) {
        if (!out)
            return Invalid;
        *out = nullptr;
        if (!in || in->index || !in->table || in->table->create != create || !in->table->owner)
            return Invalid;
        auto *owner = static_cast<Accelerator *>(in->table->owner);
        if (&owner->table != in->table || !owner->service)
            return Invalid;
        std::unique_ptr<Driver> driver(new (std::nothrow) Driver(owner->mask));
        if (!driver)
            return NoMemory;
        if (IOObjectRetain(owner->service) != KERN_SUCCESS)
            return Failed;
        driver->service = owner->service;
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
        if (direct(f.kind, f.selector, f.engine) && (d->mask & kNVVideoCodecH264)) {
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
        if (d->device || !d->stream)
            return Invalid;
        std::unique_ptr<NVVADevice> device(new (std::nothrow) NVVADevice);
        if (!device)
            return NoMemory;
        if (!device->open(d->service))
            return Failed;
        d->device = std::move(device);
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
        d->codec = 0;
        d->hevcWidth = d->hevcHeight = d->hevcDepth = 0;
        d->vp9Width = d->vp9Height = d->vp9Depth = 0;
        for (auto &entry : d->pending)
            entry.release();
        d->count = 0;
        return Success;
    }

    static int streamInfo(Driver *d, StreamInfo *info) {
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
        if (!d ||
            !pool ||
            pool->pool ||
            !matches(pool->format, raw) ||
            pool->count != 1 ||
            !pool->buffers ||
            !pool->size ||
            pool->size > kNVVideoMaxStream)
            return Invalid;
        std::lock_guard guard(d->lock);
        if (d->stream)
            return Invalid;
        void *storage = nullptr;
        if (posix_memalign(&storage, 4096, pool->size))
            return NoMemory;
        d->bytes = pool->size;
        d->stream = static_cast<uint8_t *>(storage);
        memset(d->stream, 0, d->bytes);
        pool->buffers[0] = d->stream;
        return Success;
    }

    static int freeStream(Driver *d, uint32_t pool) {
        if (!d || pool)
            return Invalid;
        std::lock_guard guard(d->lock);
        if (d->device || !d->stream)
            return Invalid;
        free(d->stream);
        d->stream = nullptr;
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
