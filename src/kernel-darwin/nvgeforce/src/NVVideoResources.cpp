//
// NVVideoResources.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoResources.hpp"
#include "NVGeForce/NVVideoCapabilities.hpp"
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

bool NVVideoResource::prepare(IOAccelResource2 *res, NVTask *task, bool decodeOutput) {
    if (_resource)
        return false;
    res->retain();
    auto *plane = decodeOutput ? OSDynamicCast(NVResource, res) : nullptr;
    const bool prepared = decodeOutput ? plane && plane->prepareForAccess(true) : res->prepare();
    if (!prepared) {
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

NVVideoMapping::NVVideoMapping(IOAccelMemory *memory, uint64_t offset, uint64_t bytes, bool write) {
    auto *md = nvGetSysMemoryDescriptor(memory);
    if (!md ||
        !bytes ||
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
    const uint32_t planeWidth = (g.surfaceWidth + index) >> index;
    const uint32_t planeHeight = (g.surfaceHeight + index) >> index;
    // Plane size includes extended pixels before the visible offset. The last row needs no trailing pitch.
    if (!planeHeight || !planeWidth || !pitch || pitch > UINT32_MAX)
        return false;
    const uint64_t rowBytes = uint64_t(planeWidth) * elementBytes;
    const uint64_t span = (planeHeight - 1) * pitch + rowBytes;
    const auto allocation = surface->getAllocSize();
    if (surface->getPlaneWidth(index) != planeWidth ||
        surface->getPlaneHeight(index) != planeHeight ||
        surface->getPlaneBytesPerElement(index) != elementBytes ||
        pitch < rowBytes ||
        size > allocation ||
        span > size ||
        offset > allocation ||
        span > allocation - offset ||
        (!index && offset + span > surface->getPlaneOffset(1)) ||
        base > UINT32_MAX ||
        offset > UINT32_MAX - base ||
        IOAccelVideoABI::planeOffset(_resource) != base + offset ||
        base + offset > length ||
        span > length - (base + offset))
        return false;
    d.linearOffsetBytes = base + offset;
    d.linearRowPitch = static_cast<uint32_t>(pitch);
    d.tiledOffsetBytes = g.tiledOffset[index];
    d.tiledRowPitch = g.tiledPitch;
    d.tiledFullWidthBytes = g.tiledPitch;
    d.tiledFullHeightEl = g.tiledHeight[index];
    d.tiledDepthEl = 1;
    d.lineBytes = ((g.copyWidth + index) >> index) * elementBytes;
    d.heightEl = (g.copyHeight + index) >> index;
    d.yLog2 = 1;
    d.blackwellGobKind = nvVideoGobKind(elementBytes);
    return true;
}

IOAccelResource2 *NVVideoResource::bind(NVChannel *channel, IOAccelEvent *dependencies, bool write) {
    nvMergeResourceEventsIntoBarrier(channel, _resource, dependencies, write);
    _resource->addToChannel(channel, write ? 1U : 0U);
    auto *bound = _resource;
    _resource = nullptr;
    return bound;
}

bool NVVideoPlanes::prepare(const IOAccelContext2 &context,
                            NVTask *task,
                            const NVVideoRequest &request,
                            const NVVideoResource &buffer,
                            bool decodeOutput) {
    void *object = nullptr;
    for (unsigned i = 0; i < 2; i++) {
        if (!context.lookupResource(i ? request.chromaResource : request.lumaResource, &object) || !object)
            return false;
        auto *res = static_cast<IOAccelResource2 *>(object);
        if (IOAccelVideoABI::resourceType(res) != 0x82U || IOAccelVideoABI::planeIndex(res) != i)
            return false;
        auto *backing = OSDynamicCast(NVResource, NVResource::resolveStorageResource(res));
        if (!backing ||
            (storage && storage != backing) ||
            (IOAccelVideoABI::resourceType(backing) != 0x80U && IOAccelVideoABI::resourceType(backing) != 0xc0U) ||
            !resources[i].prepare(res, task, decodeOutput))
            return false;
        storage = backing;
    }
    auto *cache = IOAccelVideoABI::surfaceCache(storage);
    surface = cache ? IOAccelVideoABI::surface(cache) : nullptr;
    return surface &&
           surface->getPlaneCount() == 2 &&
           resources[0].memory() == storage->preparedMemory() &&
           resources[0].memory() == resources[1].memory() &&
           resources[0].memory() != buffer.memory();
}

bool NVVideoPlanes::describe(const NVVideoPlaneGeometry &geometry) {
    fullFrame = geometry.copyWidth == geometry.surfaceWidth && geometry.copyHeight == geometry.surfaceHeight;
    if (!fullFrame && !storage->canReadVideoOutput())
        return false;
    return geometry.copyWidth &&
           geometry.copyHeight &&
           geometry.copyWidth <= geometry.surfaceWidth &&
           geometry.copyHeight <= geometry.surfaceHeight &&
           resources[0].plane(surface, 0, geometry, blits[0]) &&
           resources[1].plane(surface, 1, geometry, blits[1]);
}

uint64_t NVVideoPlanes::length() const {
    const auto &uv = blits[1];
    return uv.linearOffsetBytes + uint64_t(uv.linearRowPitch) * (uv.heightEl - 1) + uv.lineBytes;
}

bool NVVideoPlanes::waitForRead(NVChannel *channel, NVEventMachine *events) const {
    alignas(8) IOAccelEvent dependencies {};
    events->initEvent(&dependencies);
    for (const auto &plane : resources)
        nvMergeResourceEventsIntoBarrier(channel, plane._resource, &dependencies, false);
    if (events->isEventHardwareComplete(&dependencies))
        return true;
    auto pending = dependencies;
    events->finishEvent(&pending);
    return events->isEventHardwareComplete(&dependencies);
}

bool NVVideoPlanes::matchesDepth(uint32_t depth) const {
    const auto format = surface->getPixelFormat();
    return depth > 8 ? (format == 'x420' || format == 'xf20') : (format == '420v' || format == '420f');
}

void NVVideoBuffer::reset() {
    if (external) {
        external->unmapVideoBacking(static_cast<NVVidMemory *>(backing), space, va);
        OSSafeReleaseNULL(external);
        backing = nullptr;
    }
    if (memory) {
        auto *rm = owner->getRmAdapter();
        if (va && backing) {
            if (owner->unmapImport(backing, memory, space, va))
                backing = nullptr;
        } else if (va)
            nvrm_kpi_unmap_gpu_va(rm, space, memory, va);
        if (vram)
            owner->accountVramFree(size);
        nvrm_kpi_free_memory(rm, memory);
    }
    if (backing) {
        backing->complete();
        OSSafeReleaseNULL(backing);
    }
    owner = nullptr;
    space = nullptr;
    memory = nullptr;
    va = size = 0;
    cpu = nullptr;
    vram = false;
}

bool NVVideoBuffer::map(NVAccelerator *accel, NVRMVASpaceHandle *vas, uint64_t bytes, uint32_t flags) {
    owner = accel;
    space = vas;
    if (size < bytes ||
        nvrm_kpi_map_gpu_va(owner->getRmAdapter(), space, memory, 0, 0, size, flags, &va) != kIOReturnSuccess ||
        !validRange(bytes)) {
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
    if (!map(accel, vas, bytes, 0))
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

bool NVVideoOutput::matches(uint64_t bytes) const {
    return mapping.backing &&
           mapping.address() &&
           length == bytes &&
           descriptor == nvGetSysMemoryDescriptor(mapping.backing);
}

bool NVVideoOutput::pin(NVAccelerator *accel, NVRMVASpaceHandle *vas, const NVVideoPlanes &planes) {
    if (busy)
        return false;
    const bool pinned = mapping.pin(accel, vas, planes, 0);
    descriptor = pinned && !mapping.inVram() ? nvGetSysMemoryDescriptor(mapping.backing) : nullptr;
    length = pinned ? planes.length() : 0;
    used = 0;
    return pinned;
}

bool NVVideoBuffer::pin(NVAccelerator *accel, NVRMVASpaceHandle *vas, const NVVideoPlanes &planes, uint32_t flags) {
    reset();
    const uint64_t bytes = planes.length();
    auto *mem = planes.resources[0].memory();
    if (!mem || !bytes || bytes > mem->getLength() || mem != planes.storage->preparedMemory())
        return false;
    if (!planes.storage->isGpuBackedBySysmem()) {
        auto *vid = OSDynamicCast(NVVidMemory, mem);
        if (!vid || !planes.storage->mapVideoBacking(vid, vas, flags, va))
            return false;
        external = planes.storage;
        external->retain();
        backing = vid;
        space = vas;
        size = vid->getLogicalSizeBytes();
        vram = true;
        if (!validRange(bytes)) {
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
    auto *descriptor = nvGetSysMemoryDescriptor(mem);
    uint64_t *pages = nullptr;
    uint32_t count = 0;
    if (!descriptor ||
        bytes > descriptor->getLength() ||
        !nvExtractPagesFromAccelMemory(mem, bytes, &pages, &count) ||
        nvrm_kpi_import_phys_memory_owned(accel->getRmAdapter(), pages, count, nvSysMemoryImportFlags(mem), &memory) !=
            kIOReturnSuccess) {
        reset();
        return false;
    }
    size = static_cast<uint64_t>(count) << 12;
    return map(accel, vas, bytes, flags);
}
