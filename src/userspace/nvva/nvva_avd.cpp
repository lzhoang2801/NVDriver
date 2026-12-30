//
// nvva_avd.cpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvva_avd.hpp"

namespace nvva::avd {

Driver::~Driver() {
    device.reset();
    releaseMbData();
    free(stream);
    if (service)
        IOObjectRelease(service);
}

int Driver::create(Driver **out, const DriverCreate *in) {
    if (!out)
        return Invalid;
    *out = nullptr;
    if (!in || (in->index && in->index != UINT32_MAX) || !in->table || in->table->create != create || !in->table->owner)
        return Invalid;
    auto *owner = static_cast<Accelerator *>(in->table->owner);
    const bool gvaHevc = in->index == UINT32_MAX;
    if (&owner->table != in->table || !owner->service || (gvaHevc && !(owner->encodeMask & kNVVideoCodecHEVC)))
        return Invalid;
    std::unique_ptr<Driver> driver(new (std::nothrow)
                                       Driver(owner->mask, owner->encodeMask, owner->encodeClass, owner->vp9Minimum));
    if (!driver)
        return NoMemory;
    if (IOObjectRetain(owner->service) != KERN_SUCCESS)
        return Failed;
    driver->service = owner->service;
    driver->gvaHevc = gvaHevc;
    *out = driver.release();
    return Success;
}

int Driver::destroy(Driver *d) {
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

int Driver::createContexts(Driver *d, ContextInit *init) {
    if (!d || !init || !init->contexts)
        return Invalid;
    const auto &c = *init->contexts;
    if (!c.handles || (c.functions.count != 1 && c.functions.count != 2) || !c.functions.items || !c.functions.items[0])
        return UnsupportedContext;
    const auto &f = *c.functions.items[0];
    const uint32_t enc = encodeCodec(f);
    const uint32_t codec = enc ? enc : decodeCodec(f);
    if ((d->gvaHevc && enc != kNVVideoCodecHEVC) || !(codec & (enc ? d->encodeMask : d->mask)))
        return UnsupportedContext;
    uint32_t depth = 8, w = 0, h = 0;
    if (enc || codec != kNVVideoCodecH264) {
        const auto &r = *reinterpret_cast<const FunctionRequest *>(&f);
        if (c.functions.count != 1)
            return UnsupportedContext;
        w = r.width;
        h = r.height;
        if (enc) {
            depth = pixelDepth(r.input);
            if (r.next ||
                !nvEncodeDimensions(enc, w, h) ||
                !depth ||
                (enc == kNVVideoCodecH264 && depth != 8) ||
                !matches({r.pixelFormat, r.outputLayout}, raw))
                return UnsupportedContext;
        } else {
            depth = pixelDepth({r.pixelFormat, nv12.layout});
            const bool valid =
                codec == kNVVideoCodecHEVC
                    ? validHevcSize(w, h)
                    : w >= d->vp9Minimum && w <= kNVVP9MaxDimension && h >= d->vp9Minimum && h <= kNVVP9MaxDimension;
            if (!depth || !valid)
                return UnsupportedContext;
        }
    } else if (c.functions.count == 2) {
        const auto *transfer = c.functions.items[1];
        if (!transfer || transfer->kind != 2 || transfer->selector != 0x10 || transfer->engine != engineID)
            return UnsupportedContext;
    }
    std::lock_guard guard(d->lock);
    if (d->device ||
        (!enc && (!d->stream || d->streamPool)) ||
        (enc && d->stream && d->streamPool != (enc == kNVVideoCodecH264 ? avcStreamPool : 0U)))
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
    d->decodeWidth = w;
    d->decodeHeight = h;
    d->decodeDepth = depth;
    d->contextCount = c.functions.count;
    c.handles[0] = d->device.get();
    if (d->contextCount == 2)
        c.handles[1] = &d->catalog.transfer;
    init->caps = &d->catalog.caps;
    return Success;
}

int Driver::deleteContexts(Driver *d, const List<void *> *contexts) {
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
    d->vp9 = vp9::State {};
    d->encoding = false;
    d->codec = 0;
    d->decodeWidth = d->decodeHeight = d->decodeDepth = 0;
    d->encodeDepth = 0;
    for (auto &entry : d->pending)
        entry.release();
    memset(d->completed, 0, sizeof(d->completed));
    d->completedHead = 0;
    d->qpMap.reset();
    d->lastHevc.reset();
    d->hevcPicture.reset();
    d->vp9Picture.reset();
    d->hevcStream.reset();
    d->hevcSlices.reset();
    d->releaseMbData();
    d->count = 0;
    return Success;
}

void Driver::recordCompleted(uint64_t token) {
    completed[completedHead & 63U] = token;
    ++completedHead;
}

bool Driver::isCompleted(uint64_t token) const {
    for (uint64_t entry : completed)
        if (entry == token)
            return true;
    return false;
}

int Driver::query(Driver *d, List<Query> *queries) {
    if (!d || !queries || !queries->count || queries->count > 4 || !queries->items)
        return Invalid;
    bool needWait = false;
    for (uint32_t i = 0; i < queries->count; ++i) {
        auto &q = queries->items[i];
        q.status = 3;
        q.detail = 4;
        if (!q.token || q.engine != engineID || q.wait > 1)
            return Invalid;
        needWait = needWait || q.wait != 0;
    }
    std::unique_lock session(d->queryLock, std::defer_lock);
    std::unique_lock guard(d->lock, std::defer_lock);
    if (needWait) {
        session.lock();
        guard.lock();
    } else if (!session.try_lock() || !guard.try_lock()) {
        for (uint32_t i = 0; i < queries->count; ++i) {
            queries->items[i].status = 2;
            queries->items[i].detail = 0;
        }
        return Success;
    }
    for (uint32_t i = 0; i < queries->count; ++i) {
        auto &q = queries->items[i];
        if (d->isCompleted(q.token)) {
            q.status = 1;
            q.detail = 0;
            continue;
        }
        bool matched = false;
        for (auto &entry : d->pending) {
            if (entry.token != q.token)
                continue;
            matched = true;
            if (!entry.done) {
                if (!d->device)
                    return Invalid;
                bool busy = false;
                const bool done = d->device->finish(entry.ticket, guard, q.wait ? nullptr : &busy);
                if (busy) {
                    q.status = 2;
                    q.detail = 0;
                    break;
                }
                entry.release();
                if (!done)
                    return Failed;
            } else {
                entry.release();
            }
            q.status = 1;
            q.detail = 0;
            break;
        }
        if (!matched)
            return Invalid;
    }
    return Success;
}

int Driver::setContext(Driver *d, void *arg) {
    const auto *list = static_cast<const List<ContextParam> *>(arg);
    if (!d || !list || !list->count || list->count > 8 || !list->items)
        return Invalid;
    std::lock_guard guard(d->lock);
    if (d->encoding && d->device) {
        if (d->gvaHevc) {
            const auto &item = list->items[0];
            return list->count == 1 &&
                           encodeCodec(item.function) == kNVVideoCodecHEVC &&
                           item.context == d->device.get() &&
                           item.key == 1 &&
                           item.value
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
        if (decodeCodec(item.function) != kNVVideoCodecHEVC || item.context != d->device.get() || item.key != 1)
            return Invalid;
    }
    return Success;
}

int Driver::unsupported(Driver *, void *) { return Invalid; }

int Driver::setDriver(Driver *d, const List<Parameter> *params) {
    if (!d || !params || params->count != 1 || !params->items || params->items[0].key != 6 || !params->items[0].value)
        return Invalid;
    // QT0's frame-rate hint does not control NVDEC clocks.
    return Success;
}

int Driver::getDriver(Driver *d, List<Parameter> *params) {
    if (!d || !params || params->count != 1 || !params->items || params->items[0].key != 14)
        return Invalid;
    params->items[0].value = &d->catalog.caps;
    return Success;
}

}
