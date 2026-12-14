//
// NVVideoContext.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoContext.hpp"
#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVCommandQueue.hpp"
#include "NVGeForce/NVDisplayAndMemory.hpp"
#include "NVGeForce/NVEventMachine.hpp"
#include "NVGeForce/NVVideoDecode.hpp"

OSDefineMetaClassAndStructors(NVVideoContext, super);

template <typename T> static inline T &accelField(void *object, size_t offset) {
    return *reinterpret_cast<T *>(static_cast<uint8_t *>(object) + offset);
}

class NVVideoResource {
    IOAccelResource2 *_resource = nullptr;
    IOAccelMemoryMap *_map = nullptr;

public:
    NVVideoResource() = default;
    NVVideoResource(const NVVideoResource &) = delete;
    NVVideoResource &operator=(const NVVideoResource &) = delete;

    ~NVVideoResource() {
        if (_resource) {
            _resource->complete();
            _resource->release();
        }
    }

    bool prepare(IOAccelResource2 *res, NVTask *task) {
        res->retain();
        if (!res->prepare()) {
            res->release();
            return false;
        }
        _resource = res;
        _map = accelField<IOAccelMemoryMap *>(res, 0x40);
        return _map && accelField<IOAccelTask *>(_map, 0x90) == task && _map->getGPUVirtualAddress() && memory();
    }

    IOAccelMemory *memory() const { return accelField<IOAccelMemory *>(_map, 0x18); }

    bool snapshot(const NVVideoDecode &request, NVH264Picture &picture, uint8_t *stream) const {
        const uint64_t off = request.inputOffset;
        const uint64_t size = request.inputBytes;
        IOMemoryDescriptor *md = nvGetSysMemoryDescriptor(memory());
        if (!md ||
            off > _map->getLength() ||
            size > _map->getLength() - off ||
            off > md->getLength() ||
            size > md->getLength() - off)
            return false;
        // Validate only the private snapshot. The client can still write its resource during submission.
        IOMemoryMap *mapping = md->createMappingInTask(kernel_task, 0, kIOMapAnywhere | kIOMapReadOnly, off, size);
        if (!mapping)
            return false;
        const auto *src = reinterpret_cast<const uint8_t *>(mapping->getVirtualAddress());
        const bool valid = src && mapping->getLength() >= size;
        if (valid) {
            memcpy(&picture, src, sizeof(picture));
            memcpy(stream, src + sizeof(picture), size - sizeof(picture));
        }
        mapping->release();
        return valid && nvValidateH264(picture, stream, static_cast<uint32_t>(size - sizeof(picture)));
    }

    bool plane(const IOSurface *surface,
               unsigned index,
               const NVH264Picture &p,
               const NVH264Layout &layout,
               NVPagingTexBlitDesc &d) const {
        const size_t offset = surface->getPlaneOffset(index);
        const size_t size = surface->getPlaneSize(index);
        const size_t pitch = surface->getPlaneBytesPerRow(index);
        const size_t base = surface->getClientAlignedOffset();
        const uint64_t length = _map->getLength();
        if (surface->getPlaneWidth(index) != (p.width >> index) ||
            surface->getPlaneHeight(index) != (p.height >> index) ||
            surface->getPlaneBytesPerElement(index) != (1U << index) ||
            pitch < p.width ||
            pitch > UINT32_MAX ||
            (p.height >> index) > size / pitch ||
            offset > surface->getAllocSize() ||
            size > surface->getAllocSize() - offset ||
            base > UINT32_MAX ||
            offset > UINT32_MAX - base ||
            accelField<uint32_t>(_resource, 0xfc) != base + offset ||
            base + offset > length ||
            size > length - (base + offset))
            return false;
        d.linearOffsetBytes = base + offset;
        d.linearRowPitch = static_cast<uint32_t>(pitch);
        d.tiledOffsetBytes = p.slot * layout.stride + index * layout.luma;
        d.tiledRowPitch = layout.pitch;
        d.tiledFullWidthBytes = layout.pitch;
        d.tiledFullHeightEl = (16U * p.heightMB) >> index;
        d.tiledDepthEl = 1;
        d.lineBytes = p.width;
        d.heightEl = p.height >> index;
        d.yLog2 = 1;
        d.blackwellGobKind = static_cast<uint8_t>(index + 1);
        return true;
    }

    IOAccelResource2 *bind(NVChannel *channel, IOAccelEvent *dependencies) {
        nvMergeResourceEventsIntoBarrier(channel, _resource, dependencies, true);
        _resource->addToChannel(channel, 1U);
        auto *bound = _resource;
        _resource = nullptr;
        return bound;
    }
};

// NVDEC offset methods carry a 32-bit address in 256-byte units.
static constexpr uint64_t kNVVideoVaSize = 1ULL << 40;

struct NVVideoBuffer {
    NVRMMemoryHandle *memory;
    uint64_t va;
    uint64_t size;
    void *cpu;

    void release(NVAccelerator *accel, NVRMVASpaceHandle *vas) {
        if (va)
            nvrm_kpi_unmap_gpu_va(accel->getRmAdapter(), vas, memory, va);
        if (memory)
            nvrm_kpi_free_memory(accel->getRmAdapter(), memory);
        *this = NVVideoBuffer {};
    }

    bool allocate(NVAccelerator *accel, NVRMVASpaceHandle *vas, uint64_t bytes, bool vram) {
        auto *rm = accel->getRmAdapter();
        const uint32_t flags =
            vram ? (NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_GPU_CACHED) : (NVRM_MEM_FLAG_SYSMEM | NVRM_MEM_FLAG_CACHED);
        NVRMMemoryDesc desc {};
        if ((vram && !accel->canAdmitVramAllocation(bytes)) ||
            nvrm_kpi_alloc_memory(rm, bytes, flags, &memory, &desc) != kIOReturnSuccess)
            return false;
        cpu = desc.kernelCpuAddr;
        size = desc.sizeBytes;
        if (size < bytes ||
            (!vram && (!cpu || (reinterpret_cast<uintptr_t>(cpu) & 4095U))) ||
            nvrm_kpi_map_gpu_va(rm, vas, memory, 0, 0, size, 0, &va) != kIOReturnSuccess ||
            !va ||
            (va & 255) ||
            va >= kNVVideoVaSize ||
            size > kNVVideoVaSize - va) {
            release(accel, vas);
            return false;
        }
        if (vram)
            accel->accountVramAlloc(size);
        return true;
    }
};

struct NVVideoOutput {
    NVVideoBuffer mapping;
    IOAccelMemory *backing;
    IOMemoryDescriptor *descriptor;
    uint64_t length;
    uint64_t used;
    bool busy;

    void release(NVAccelerator *accel, NVRMVASpaceHandle *vas) {
        mapping.release(accel, vas);
        if (backing) {
            backing->complete();
            backing->release();
        }
        *this = NVVideoOutput {};
    }

    bool pin(NVRMOpenAdapter *rm, NVRMVASpaceHandle *vas, IOAccelMemory *mem, uint64_t bytes) {
        // Keep the backing wired until after the private VA has been unmapped.
        if (!mem->prepare())
            return false;
        mem->retain();
        backing = mem;
        descriptor = nvGetSysMemoryDescriptor(mem);
        length = bytes;
        uint64_t *pages = nullptr;
        uint32_t count = 0;
        if (!descriptor ||
            !nvExtractPagesFromAccelMemory(mem, bytes, &pages, &count) ||
            nvrm_kpi_import_phys_memory_owned(rm, pages, count, nvSysMemoryImportFlags(mem), &mapping.memory) !=
                kIOReturnSuccess)
            return false;
        mapping.size = static_cast<uint64_t>(count) << 12;
        return nvrm_kpi_map_gpu_va(rm, vas, mapping.memory, 0, 0, mapping.size, 0, &mapping.va) == kIOReturnSuccess &&
               mapping.va;
    }
};

struct NVVideoFlight {
    NVVideoBuffer upload;
    NVVideoOutput *output;
    IOAccelResource2 *planes[2];
    uint32_t stamp;
    uint8_t slot;

    void retire(NVChannel *channel) {
        for (auto *&plane : planes) {
            if (plane) {
                plane->removeFromChannel(channel);
                plane->complete();
                OSSafeReleaseNULL(plane);
            }
        }
        if (output)
            output->busy = false;
        output = nullptr;
    }

    bool valid(uint32_t macroblocks) const {
        const auto *buffer = static_cast<const volatile NVVideoUpload *>(upload.cpu);
        const auto &report = buffer->status;
        return buffer->completed == 1 &&
               !report.error_status &&
               !report.slice_header_error_code &&
               !report.mbs_in_error &&
               report.mbs_correctly_decoded == macroblocks;
    }
};

struct NVVideoSession {
    NVAccelerator *accel;
    NVRMVASpaceHandle *vas;
    NVChannel *decode;
    NVChannel *copy;
    uint64_t stamps;
    uint32_t generation;
    uint64_t frame, retired;
    uint32_t valid;
    uint16_t widthMB, heightMB;
    uint8_t maxRefs;
    bool failed;
    NVVideoFlight queue[kNVVideoDepth];
    NVVideoOutput outputs[kNVVideoOutputCount];
    NVVideoBuffer dpb;
    NVH264Picture picture;
    NVH264Layout layout;
    NVH264Reference refs[17];

    uint32_t resetGeneration() const {
        auto *base = static_cast<uint8_t *>(accel->getStampCpuPtr());
        return __atomic_load_n(reinterpret_cast<volatile uint32_t *>(base + NVAccelerator::kNVGlobalResetGenOff),
                               __ATOMIC_ACQUIRE);
    }

    void stop() {
        failed = true;
        if (decode)
            decode->shutdown();
        if (copy)
            copy->shutdown();
        for (auto &job : queue)
            job.retire(copy);
        for (auto &output : outputs)
            output.release(accel, vas);
    }

    void destroy() {
        stop();
        OSSafeReleaseNULL(copy);
        OSSafeReleaseNULL(decode);
        if (dpb.memory)
            accel->accountVramFree(dpb.size);
        dpb.release(accel, vas);
        for (auto &job : queue)
            job.upload.release(accel, vas);
        if (stamps)
            nvrm_kpi_unmap_gpu_va(accel->getRmAdapter(), vas, accel->getStampRmMemory(), stamps);
        if (vas)
            nvrm_kpi_vaspace_free(accel->getRmAdapter(), vas);
    }

    bool init(NVAccelerator *owner) {
        accel = owner;
        auto *rm = accel->getRmAdapter();
        if (!accel->getStampRmMemory() ||
            !accel->getStampCpuPtr() ||
            accel->getStampMemSize() < NVAccelerator::kNVGlobalResetGenOff + 4 ||
            nvrm_kpi_vaspace_alloc(rm, 0, kNVVideoVaSize, &vas) != kIOReturnSuccess ||
            nvrm_kpi_map_gpu_va(rm, vas, accel->getStampRmMemory(), 0, 0, accel->getStampMemSize(), 0, &stamps) !=
                kIOReturnSuccess ||
            !stamps)
            return false;
        generation = resetGeneration();
        decode = NVChannel::withAccelerator(accel, NVRM_ENGINE_NVDEC, 1024, vas, stamps);
        if (!decode)
            return false;
        copy = NVChannel::withAccelerator(accel, NVRM_ENGINE_COPY, 1024, vas, stamps);
        return copy != nullptr;
    }

    NVVideoOutput *outputFor(IOAccelMemory *mem, uint64_t bytes) {
        if (!bytes || bytes > mem->getLength() || mem->getLength() > (128U << 20))
            return nullptr;
        NVVideoOutput *victim = nullptr;
        for (auto &entry : outputs) {
            if (entry.backing == mem) {
                if (entry.busy)
                    return nullptr;
                if (entry.descriptor == nvGetSysMemoryDescriptor(mem) && entry.length == bytes)
                    return &entry;
                victim = &entry;
                break;
            }
            if (!entry.busy && (!victim || entry.used < victim->used))
                victim = &entry;
        }
        if (!victim)
            return nullptr;
        victim->release(accel, vas);
        if (!victim->pin(accel->getRmAdapter(), vas, mem, bytes))
            return nullptr;
        return victim;
    }

    bool load(const NVVideoDecode &request, const NVVideoResource &input, NVVideoBuffer &upload) {
        const uint32_t bytes = request.inputBytes - sizeof(picture);
        const uint32_t padded = NVH264Layout::align(bytes, 256) + 16;
        const uint32_t allocation = NVH264Layout::align(sizeof(NVVideoUpload) + padded, 4096);
        if (allocation > upload.size) {
            upload.release(accel, vas);
            if (!upload.allocate(accel, vas, allocation, false))
                return false;
        }
        auto *stream = static_cast<uint8_t *>(upload.cpu) + sizeof(NVVideoUpload);
        if (!input.snapshot(request, picture, stream))
            return false;
        memset(stream + bytes, 0, padded - bytes);
        if (!dpb.memory) {
            if (!picture.idr || !layout.derive(picture))
                return false;
            widthMB = picture.widthMB;
            heightMB = picture.heightMB;
            maxRefs = picture.maxRefs;
        } else if (picture.widthMB != widthMB || picture.heightMB != heightMB || picture.maxRefs != maxRefs)
            return false;
        for (unsigned i = 0; i < picture.refCount; i++) {
            const auto &r = picture.refs[i];
            const auto &prev = refs[r.slot];
            if (!(valid & (1U << r.slot)) ||
                prev.frameNum != r.frameNum ||
                prev.top != r.top ||
                prev.bottom != r.bottom)
                return false;
        }
        return true;
    }

    IOReturn clear(vendevtBarrierRec &barrier) {
        if (!dpb.allocate(accel, vas, layout.bytes, true))
            return kIOReturnNoMemory;
        copy->incrementStamp();
        vendevtCommandRec stamp {};
        copy->writeStampCommand(nullptr, &stamp);
        const IOReturn rc = copy->emitPagingZero(dpb.va, dpb.size, nullptr, &stamp);
        if (rc != kIOReturnSuccess)
            copy->abortUnsentStamp(stamp.value);
        barrier.count = 1;
        barrier.entries[0] = vendevtBarrierEntry {stamp.stampIndex, stamp.value};
        return rc;
    }

    IOReturn submitDecode(NVVideoBuffer &upload) {
        vendevtBarrierRec barrier {};
        if (!dpb.memory) {
            const IOReturn rc = clear(barrier);
            if (rc != kIOReturnSuccess)
                return rc;
        }
        // A recycled picture slot may still be the source of a copy on the other channel.
        for (uint64_t i = retired; i < frame; ++i) {
            const auto &prev = queue[i % kNVVideoDepth];
            if (prev.slot == picture.slot) {
                barrier.count = 1;
                barrier.entries[0] = vendevtBarrierEntry {copy->getStampIndex(), prev.stamp};
            }
        }
        auto *buffer = static_cast<NVVideoUpload *>(upload.cpu);
        buffer->pack(picture, layout);
        const uint32_t words = buffer->encode(picture, layout, upload.va, dpb.va, static_cast<uint32_t>(frame));
        NVGpfifoWireEntry entry {upload.va + offsetof(NVVideoUpload, commands), words, 1};
        IOReturn rc = decode->submitGpfifoWithPrologue(&entry, 1, true, &barrier, true, false, false, -1, 0);
        if (rc != kIOReturnSuccess)
            return rc;
        decode->incrementStamp();
        vendevtCommandRec stamp {};
        decode->writeStampCommand(nullptr, &stamp);
        rc = decode->emitBarrierAndStamp(nullptr, &stamp, true);
        if (rc != kIOReturnSuccess)
            decode->abortUnsentStamp(stamp.value);
        return rc;
    }

    IOReturn transfer(NVVideoResource *planes, NVVideoFlight &job, const NVPagingTexBlitDesc *blits) {
        IOAccelEvent deps {};
        accel->getEventMachine()->initEvent(&deps);
        for (unsigned i = 0; i < 2; i++)
            job.planes[i] = planes[i].bind(copy, &deps);
        decode->setEventStamp(&deps);
        vendevtBarrierRec barrier {};
        copy->writeEventBarrierCommand(nullptr, &deps, &barrier);
        copy->incrementStamp();
        vendevtCommandRec stamp {};
        copy->writeStampCommand(nullptr, &stamp);
        IOReturn rc =
            copy->emitPagingCopyTexture(job.output->mapping.va, dpb.va, blits, 2, false, true, &barrier, &stamp);
        if (rc != kIOReturnSuccess) {
            copy->abortUnsentStamp(stamp.value);
            return rc;
        }
        job.stamp = stamp.value;
        job.slot = picture.slot;
        job.output->used = frame + 1;
        job.output->busy = true;
        // Later submissions use speculative DPB state. Check every predecessor before publishing a result.
        valid = 0;
        for (unsigned i = 0; i < picture.refCount; i++)
            valid |= 1U << picture.refs[i].slot;
        if (picture.reference) {
            valid |= 1U << picture.slot;
            refs[picture.slot] = NVH264Reference {picture.top, picture.bottom, picture.frameNum, picture.slot, 0};
        }
        ++frame;
        return kIOReturnSuccess;
    }

    IOReturn retire(uint32_t index, IOAccelEvent *slots) {
        const uint64_t end = retired + (index + kNVVideoDepth - retired % kNVVideoDepth) % kNVVideoDepth;
        if (failed || index >= kNVVideoDepth || end >= frame)
            return kIOReturnBadArgument;
        if (generation != resetGeneration()) {
            stop();
            return kIOReturnAborted;
        }
        const uint32_t completed = copy->getCompletedStamp();
        if (static_cast<int32_t>(completed - queue[index].stamp) < 0)
            return kIOReturnNotReady;
        for (; retired <= end; ++retired) {
            const unsigned current = retired % kNVVideoDepth;
            auto &job = queue[current];
            if (generation != resetGeneration() || !job.valid(widthMB * heightMB)) {
                stop();
                return kIOReturnIOError;
            }
            job.retire(copy);
            accel->getEventMachine()->initEvent(&slots[current]);
        }
        return kIOReturnSuccess;
    }
};

NVVideoContext *NVVideoContext::withAccelerator(NVAccelerator *accel) {
    if (!accel || !accel->getGpuInfo().nvdecEngineCount || !accel->getGpuInfo().classes.clsCopy)
        return nullptr;
    auto *context = OSTypeAlloc(NVVideoContext);
    if (context)
        context->_accel = accel;
    return context;
}

void NVVideoContext::releaseSession() {
    if (_session) {
        _session->destroy();
        IOFree(_session, sizeof(NVVideoSession));
        _session = nullptr;
    }
}

void NVVideoContext::free() {
    releaseSession();
    super::free();
}

void NVVideoContext::contextStop() {
    releaseSession();
    super::contextStop();
}

void NVVideoContext::processSidebandToken(IOAccelCommandStreamInfo &info) {
    const auto token = accelField<uint16_t>(&info, 0x20);
    if (token != kNVVideoDecodeH264 && token != kNVVideoRetireH264) {
        super::processSidebandToken(info);
        return;
    }
    NVVideoDecode request {};
    if (accelField<uint16_t>(&info, 0x22) != 2U + sizeof(request) / 4 || accelField<uint32_t>(&info, 0x24) != 0) {
        setContextError(kIOReturnBadArgument);
        return;
    }
    memcpy(&request, accelField<const void *>(&info, 0x28), sizeof(request));
    IOReturn rc = kIOReturnBadArgument;
    if (token == kNVVideoDecodeH264) {
        rc = decode(request);
    } else {
        auto *slots = accelField<IOAccelEvent *>(this, 0x6a8);
        if (_session && slots && request.fenceIndex < accelField<uint32_t>(this, 0x6d8) / sizeof(IOAccelEvent))
            rc = _session->retire(request.fenceIndex, slots);
    }
    if (rc != kIOReturnSuccess)
        setContextError(rc);
}

void NVVideoContext::discardSidebandToken(IOAccelCommandStreamInfo &info) {
    const auto token = accelField<uint16_t>(&info, 0x20);
    if (token != kNVVideoDecodeH264 && token != kNVVideoRetireH264)
        super::discardSidebandToken(info);
}

IOReturn NVVideoContext::decode(const NVVideoDecode &request) {
    auto *task = OSDynamicCast(NVTask, getGPUTask());
    auto *events = _accel->getEventMachine();
    auto *slots = accelField<IOAccelEvent *>(this, 0x6a8);
    if (!task || !task->getRmVASpace() || !events || !slots || (_session && _session->failed))
        return kIOReturnNotReady;
    if (request.fenceIndex >= kNVVideoDepth ||
        request.fenceIndex >= accelField<uint32_t>(this, 0x6d8) / sizeof(IOAccelEvent) ||
        request.inputBytes <= sizeof(NVH264Picture) ||
        request.inputBytes > sizeof(NVH264Picture) + kNVVideoMaxStream ||
        (request.inputOffset & 4095U))
        return kIOReturnBadArgument;

    void *object = nullptr;
    NVVideoResource input;
    if (!lookupResource(request.inputResource, &object) ||
        !object ||
        accelField<uint8_t>(object, 0x14) != 0 ||
        !input.prepare(static_cast<IOAccelResource2 *>(object), task))
        return kIOReturnBadArgument;

    NVVideoResource planes[2];
    IOAccelResource2 *store = nullptr;
    for (unsigned i = 0; i < 2; i++) {
        if (!lookupResource(i ? request.chromaResource : request.lumaResource, &object) ||
            !object ||
            accelField<uint8_t>(object, 0x14) != 0x82U ||
            accelField<uint32_t>(object, 0xf8) != i)
            return kIOReturnBadArgument;
        auto *res = static_cast<IOAccelResource2 *>(object);
        auto *backing = NVResource::resolveStorageResource(res);
        if (!backing ||
            (store && store != backing) ||
            accelField<uint8_t>(backing, 0x14) != 0x80U ||
            !planes[i].prepare(res, task))
            return kIOReturnBadArgument;
        store = backing;
    }
    auto *cache = accelField<void *>(store, 0xe0);
    const auto *surface = cache ? accelField<const IOSurface *>(cache, 0x10) : nullptr;
    if (!surface ||
        surface->getPlaneCount() != 2 ||
        surface->getPixelFormat() != '420v' ||
        planes[0].memory() != planes[1].memory() ||
        planes[0].memory() == input.memory())
        return kIOReturnBadArgument;

    if (!_session) {
        _session = static_cast<NVVideoSession *>(IOMallocZero(sizeof(NVVideoSession)));
        if (!_session)
            return kIOReturnNoMemory;
        if (!_session->init(_accel)) {
            _session->stop();
            return kIOReturnNoResources;
        }
    }
    auto &s = *_session;
    if (s.generation != s.resetGeneration()) {
        s.stop();
        return kIOReturnAborted;
    }
    if (request.fenceIndex != s.frame % kNVVideoDepth || s.frame - s.retired >= kNVVideoDepth)
        return kIOReturnBadArgument;
    auto &job = s.queue[request.fenceIndex];
    NVPagingTexBlitDesc blits[2] {};
    if (!s.load(request, input, job.upload) ||
        surface->getWidth() != s.picture.width ||
        surface->getHeight() != s.picture.height ||
        !planes[0].plane(surface, 0, s.picture, s.layout, blits[0]) ||
        !planes[1].plane(surface, 1, s.picture, s.layout, blits[1]) ||
        surface->getPlaneOffset(0) + surface->getPlaneSize(0) > surface->getPlaneOffset(1))
        return kIOReturnBadArgument;

    const uint64_t bytes =
        blits[1].linearOffsetBytes + static_cast<uint64_t>(blits[1].linearRowPitch) * blits[1].heightEl;
    job.output = s.outputFor(planes[0].memory(), bytes);
    IOReturn rc = job.output ? s.submitDecode(job.upload) : kIOReturnNoResources;
    if (rc == kIOReturnSuccess)
        rc = s.transfer(planes, job, blits);
    if (rc == kIOReturnSuccess) {
        auto &event = accelField<IOAccelEvent>(this, 0x5d0);
        s.copy->setEventStamp(&event);
        events->copyEvent(&event, &slots[request.fenceIndex]);
    } else {
        // Stop both readers before releasing a mapping after a partial submission.
        s.stop();
    }
    return rc;
}
