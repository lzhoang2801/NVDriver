//
// NVVideoResources.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoResources.hpp"
#include "ioaccel_abi/ioaccel_video.hpp"
#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVEventMachine.hpp"
#include "NVGeForce/NVDisplayAndMemory.hpp"

NVVideoResource::~NVVideoResource() {
    if (_resource) {
        _resource->complete();
        _resource->release();
    }
}

bool NVVideoResource::prepareBuffer(const IOAccelContext2 &context, NVTask *task, uint32_t id) {
    void *object = nullptr;
    if (!context.lookupResource(id, &object) || !object)
        return false;
    auto *resource = static_cast<IOAccelResource2 *>(object);
    return IOAccelVideoABI::resourceType(resource) == 0 && prepare(resource, task);
}

IOAccelMemory *NVVideoResource::memory() const { return IOAccelVideoABI::memory(_map); }

bool NVVideoResource::prepare(IOAccelResource2 *res, NVTask *task) {
    if (_resource)
        return false;
    res->retain();
    if (!res->prepare()) {
        res->release();
        return false;
    }
    _resource = res;
    _map = IOAccelVideoABI::mapping(res);
    return _map && IOAccelVideoABI::owner(_map) == task && _map->getGPUVirtualAddress() && memory();
}

NVVideoMapping::NVVideoMapping(const NVVideoResource &resource, uint64_t offset, uint64_t bytes, bool write)
    : NVVideoMapping(
          resource._map && offset <= resource._map->getLength() && bytes <= resource._map->getLength() - offset
              ? resource.memory()
              : nullptr,
          offset,
          bytes,
          write) {}

NVVideoMapping::NVVideoMapping(const IOAccelMemory *memory, uint64_t offset, uint64_t bytes, bool write) {
    if (!memory || !bytes)
        return;
    auto *md = nvGetSysMemoryDescriptor(memory);
    if (!md ||
        offset > md->getLength() ||
        bytes > md->getLength() - offset ||
        offset > memory->getLength() ||
        bytes > memory->getLength() - offset)
        return;
    const IOOptionBits options = write ? kIOMapAnywhere : (kIOMapAnywhere | kIOMapReadOnly);
    mapping = md->createMappingInTask(kernel_task, 0, options, offset, bytes);
    if (mapping && mapping->getLength() < bytes)
        OSSafeReleaseNULL(mapping);
}

NVVideoMapping::~NVVideoMapping() { OSSafeReleaseNULL(mapping); }

uint8_t *NVVideoMapping::bytes() const {
    return mapping ? reinterpret_cast<uint8_t *>(mapping->getVirtualAddress()) : nullptr;
}

bool NVVideoResource::snapshot(const NVVideoRequest &request, void *header, size_t headerBytes, uint8_t *stream) const {
    const auto size = request.inputBytes;
    if (size < headerBytes || (size != headerBytes && !stream))
        return false;
    NVVideoMapping mapping(*this, request.inputOffset, size, false);
    const auto *src = mapping.bytes();
    if (!src)
        return false;
    // Validate only the private snapshot. The client can still write its resource during submission.
    memcpy(header, src, headerBytes);
    if (size > headerBytes)
        memcpy(stream, src + headerBytes, size - headerBytes);
    return true;
}

bool NVVideoResource::plane(const IOSurface *surface,
                            unsigned index,
                            const NVVideoPlaneGeometry &g,
                            NVPagingTexBlitDesc &d) const {
    const size_t offset = surface->getPlaneOffset(index);
    const size_t size = surface->getPlaneSize(index);
    const size_t pitch = surface->getPlaneBytesPerRow(index);
    const size_t base = surface->getClientAlignedOffset();
    const uint64_t length = _map->getLength();
    const uint32_t elementBytes = g.bps << index;
    const uint32_t planeWidth = (g.copyWidth + index) >> index;
    const uint32_t planeHeight = (g.copyHeight + index) >> index;
    if (surface->getPlaneWidth(index) != ((g.surfaceWidth + index) >> index) ||
        surface->getPlaneHeight(index) != ((g.surfaceHeight + index) >> index) ||
        surface->getPlaneBytesPerElement(index) != elementBytes ||
        !pitch ||
        pitch < static_cast<uint64_t>(planeWidth) * elementBytes ||
        pitch > UINT32_MAX ||
        planeHeight > size / pitch ||
        offset > surface->getAllocSize() ||
        size > surface->getAllocSize() - offset ||
        base > UINT32_MAX ||
        offset > UINT32_MAX - base ||
        IOAccelVideoABI::planeOffset(_resource) != base + offset ||
        base + offset > length ||
        size > length - (base + offset))
        return false;
    d.linearOffsetBytes = base + offset;
    d.linearRowPitch = static_cast<uint32_t>(pitch);
    d.tiledOffsetBytes = g.tiledOffset[index];
    d.tiledRowPitch = g.tiledPitch;
    d.tiledFullWidthBytes = g.tiledPitch;
    d.tiledFullHeightEl = g.tiledHeight[index];
    d.tiledDepthEl = 1;
    d.lineBytes = planeWidth * elementBytes;
    d.heightEl = planeHeight;
    d.yLog2 = 1;
    d.blackwellGobKind = static_cast<uint8_t>(elementBytes == 1 ? 1 : elementBytes == 2 ? 2 : 0);
    return true;
}

IOAccelResource2 *NVVideoResource::bind(NVChannel *channel, IOAccelEvent *dependencies) {
    nvMergeResourceEventsIntoBarrier(channel, _resource, dependencies, true);
    _resource->addToChannel(channel, 1U);
    auto *bound = _resource;
    _resource = nullptr;
    return bound;
}

bool NVVideoPlanes::prepare(const IOAccelContext2 &context,
                            NVTask *task,
                            const NVVideoRequest &request,
                            const NVVideoResource &buffer) {
    void *object = nullptr;
    IOAccelResource2 *store = nullptr;
    for (unsigned i = 0; i < 2; i++) {
        if (!context.lookupResource(i ? request.chromaResource : request.lumaResource, &object) || !object)
            return false;
        auto *res = static_cast<IOAccelResource2 *>(object);
        if (IOAccelVideoABI::resourceType(res) != 0x82U || IOAccelVideoABI::planeIndex(res) != i)
            return false;
        auto *backing = NVResource::resolveStorageResource(res);
        if (!backing ||
            (store && store != backing) ||
            (IOAccelVideoABI::resourceType(backing) & ~0x40U) != 0x80U ||
            !resources[i].prepare(res, task))
            return false;
        store = backing;
    }
    storage = OSDynamicCast(NVResource, store);
    auto *cache = IOAccelVideoABI::surfaceCache(store);
    surface = cache ? IOAccelVideoABI::surface(cache) : nullptr;
    // Only a storage with the layout of the surface has its planes where IOSurface placed them.
    return surface &&
           storage &&
           !storage->hasLinearShadow() &&
           surface->getPlaneCount() == 2 &&
           resources[0].memory() == resources[1].memory() &&
           resources[0].memory() != buffer.memory();
}

bool NVVideoPlanes::describe(const NVVideoPlaneGeometry &geometry) {
    return resources[0].plane(surface, 0, geometry, blits[0]) &&
           resources[1].plane(surface, 1, geometry, blits[1]) &&
           surface->getPlaneOffset(0) + surface->getPlaneSize(0) <= surface->getPlaneOffset(1);
}

uint64_t NVVideoPlanes::length() const {
    return blits[1].linearOffsetBytes + static_cast<uint64_t>(blits[1].linearRowPitch) * blits[1].heightEl;
}

const IOAccelMemory *NVVideoPlanes::waitForSystemCopy(NVChannel *channel, NVEventMachine *events) const {
    if (!storage->updateSystemCopy())
        return nullptr;
    IOAccelEvent dependencies {};
    events->initEvent(&dependencies);
    for (const auto &plane : resources)
        nvMergeResourceEventsIntoBarrier(channel, plane._resource, &dependencies, false);
    if (!events->isEventHardwareComplete(&dependencies)) {
        auto pending = dependencies;
        events->finishEvent(&pending);
        if (!events->isEventHardwareComplete(&dependencies))
            return nullptr;
    }
    return storage->systemMemory();
}

bool NVVideoPlanes::matchesDepth(uint32_t depth) const {
    const auto format = surface->getPixelFormat();
    return depth > 8 ? (format == 'x420' || format == 'xf20') : (format == '420v' || format == '420f');
}

void NVVideoBuffer::reset() {
    if (!memory)
        return;
    auto *rm = owner->getRmAdapter();
    if (va)
        nvrm_kpi_unmap_gpu_va(rm, space, memory, va);
    if (shared) {
        nvrm_kpi_release_memory(rm, memory);
    } else {
        if (vram)
            owner->accountVramFree(size);
        nvrm_kpi_free_memory(rm, memory);
    }
    owner = nullptr;
    space = nullptr;
    memory = nullptr;
    va = size = 0;
    cpu = nullptr;
    vram = shared = false;
}

bool NVVideoBuffer::map(NVAccelerator *accel, NVRMVASpaceHandle *vas, uint64_t bytes, uint64_t offset) {
    owner = accel;
    space = vas;
    if (size < bytes ||
        nvrm_kpi_map_gpu_va(owner->getRmAdapter(), space, memory, 0, offset, size, 0, &va) != kIOReturnSuccess ||
        !va ||
        (va & 255) ||
        va >= kNVVideoVaSize ||
        size > kNVVideoVaSize - va) {
        reset();
        return false;
    }
    return true;
}

bool NVVideoBuffer::allocate(NVAccelerator *accel, NVRMVASpaceHandle *vas, uint64_t bytes, bool videoMemory) {
    reset();
    auto *rm = accel->getRmAdapter();
    const uint32_t flags =
        videoMemory ? (NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_GPU_CACHED) : (NVRM_MEM_FLAG_SYSMEM | NVRM_MEM_FLAG_CACHED);
    NVRMMemoryDesc desc {};
    if ((videoMemory && !accel->canAdmitVramAllocation(bytes)) ||
        nvrm_kpi_alloc_memory(rm, bytes, flags, &memory, &desc) != kIOReturnSuccess)
        return false;
    cpu = desc.kernelCpuAddr;
    size = desc.sizeBytes;
    if (!map(accel, vas, bytes))
        return false;
    if (!videoMemory && (!cpu || (reinterpret_cast<uintptr_t>(cpu) & 4095U))) {
        reset();
        return false;
    }
    vram = videoMemory;
    if (vram)
        accel->accountVramAlloc(size);
    return true;
}

void NVVideoOutput::reset() {
    mapping.reset();
    if (backing) {
        if (!OSDynamicCast(NVVidMemory, backing))
            backing->complete();
        OSSafeReleaseNULL(backing);
    }
    descriptor = nullptr;
    length = offset = used = 0;
}

bool NVVideoOutput::matches(uint64_t bytes) const {
    if (!backing || !mapping.address() || length != bytes)
        return false;
    if (auto *vid = OSDynamicCast(NVVidMemory, backing))
        return mapping.memory == vid->getRmMemory() && offset == vid->getRmSubOffset();
    return descriptor == nvGetSysMemoryDescriptor(backing);
}

void NVVideoOutput::dropReplaced() {
    if (backing && !busy && !matches(length))
        reset();
}

bool NVVideoOutput::pin(NVAccelerator *accel, NVRMVASpaceHandle *vas, IOAccelMemory *mem, uint64_t bytes) {
    auto *rm = accel->getRmAdapter();
    if (busy)
        return false;
    reset();
    if (auto *vid = OSDynamicCast(NVVidMemory, mem)) {
        // The resources of the picture hold residency while a copy is in flight. Between pictures the allocation may be
        // evicted: the reference only keeps it valid for the private VA, and matches() notices the replacement.
        mapping.memory = vid->retainRmMemory();
        if (!mapping.memory)
            return false;
        mem->retain();
        backing = mem;
        length = bytes;
        offset = vid->getRmSubOffset();
        mapping.owner = accel;
        mapping.vram = mapping.shared = true;
        mapping.size = vid->getLogicalSizeBytes();
        if (!mapping.map(accel, vas, bytes, offset)) {
            reset();
            return false;
        }
        return true;
    }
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
            kIOReturnSuccess) {
        reset();
        return false;
    }
    mapping.size = static_cast<uint64_t>(count) << 12;
    if (!mapping.map(accel, vas, bytes)) {
        reset();
        return false;
    }
    return true;
}
