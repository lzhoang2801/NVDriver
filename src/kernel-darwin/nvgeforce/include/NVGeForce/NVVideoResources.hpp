//
// NVVideoResources.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideoresources_hpp
#define nvgeforce_nvvideoresources_hpp

#include "NVCommandQueue.hpp"
#include "NVVideoABI.hpp"

class NVTask;
class NVResource;

struct NVVideoPlaneGeometry {
    uint32_t surfaceWidth, surfaceHeight;
    uint32_t copyWidth, copyHeight;
    uint32_t bps;
    uint32_t tiledPitch;
    uint64_t tiledOffset[2];
    uint32_t tiledHeight[2];
};

class NVEventMachine;

class NVVideoResource {
    friend struct NVVideoPlanes;
    friend class NVVideoMapping;
    IOAccelResource2 *_resource = nullptr;
    IOAccelMemoryMap *_map = nullptr;

public:
    NVVideoResource() = default;
    NVVideoResource(const NVVideoResource &) = delete;
    NVVideoResource &operator=(const NVVideoResource &) = delete;

    ~NVVideoResource();

    bool prepareBuffer(const IOAccelContext2 &context, NVTask *task, uint32_t id);
    bool prepare(IOAccelResource2 *resource, NVTask *task, bool decodeOutput = false);
    IOAccelMemory *memory() const;
    bool snapshot(const NVVideoRequest &request, void *header, size_t headerBytes, uint8_t *stream) const;
    bool plane(const IOSurface *surface, unsigned index, const NVVideoPlaneGeometry &g, NVPagingTexBlitDesc &d) const;
    IOAccelResource2 *bind(NVChannel *channel, IOAccelEvent *dependencies, bool write = true);
};

class NVVideoMapping {
    IOMemoryMap *mapping = nullptr;

public:
    NVVideoMapping(const NVVideoResource &resource, uint64_t offset, uint64_t bytes, bool write);
    NVVideoMapping(IOAccelMemory *memory, uint64_t offset, uint64_t bytes, bool write);
    NVVideoMapping(const NVVideoMapping &) = delete;
    NVVideoMapping &operator=(const NVVideoMapping &) = delete;
    ~NVVideoMapping();
    uint8_t *bytes() const;
};

struct NVVideoPlanes {
    NVVideoResource resources[2];
    NVResource *storage = nullptr;
    const IOSurface *surface = nullptr;
    NVPagingTexBlitDesc blits[2] {};
    bool fullFrame = false;

    bool prepare(const IOAccelContext2 &context,
                 NVTask *task,
                 const NVVideoRequest &request,
                 const NVVideoResource &buffer,
                 bool decodeOutput = false);
    bool describe(const NVVideoPlaneGeometry &geometry);
    uint64_t length() const;
    bool matchesDepth(uint32_t depth) const;
    bool waitForRead(NVChannel *channel, NVEventMachine *events) const;
};

// NVDEC offset methods carry a 32-bit address in 256-byte units.
static constexpr uint64_t kNVVideoVaSize = 1ULL << 40;

class NVVideoBuffer {
    friend class NVVideoOutput;
    IOAccelMemory *backing = nullptr;
    NVResource *external = nullptr;
    NVAccelerator *owner = nullptr;
    NVRMVASpaceHandle *space = nullptr;
    NVRMMemoryHandle *memory = nullptr;
    uint64_t va = 0, size = 0;
    void *cpu = nullptr;
    bool vram = false;

    bool validRange(uint64_t bytes) const {
        return va && !(va & 255) && va < kNVVideoVaSize && size >= bytes && size <= kNVVideoVaSize - va;
    }
    bool map(NVAccelerator *accel, NVRMVASpaceHandle *vas, uint64_t bytes, uint32_t flags);

public:
    NVVideoBuffer() = default;
    NVVideoBuffer(const NVVideoBuffer &) = delete;
    NVVideoBuffer &operator=(const NVVideoBuffer &) = delete;
    ~NVVideoBuffer() { reset(); }

    uint64_t address() const { return va; }
    uint64_t length() const { return size; }
    void *bytes() const { return cpu; }
    bool inVram() const { return vram; }
    void reset();
    bool pin(NVAccelerator *accel, NVRMVASpaceHandle *vas, const NVVideoPlanes &planes, uint32_t flags);
    bool allocate(NVAccelerator *accel, NVRMVASpaceHandle *vas, uint64_t bytes, bool videoMemory);
};

class NVVideoOutput {
    NVVideoBuffer mapping;
    IOMemoryDescriptor *descriptor = nullptr;
    uint64_t length = 0;
    uint64_t used = 0;
    bool busy = false;

public:
    bool owns(IOAccelMemory *mem) const { return mapping.backing == mem; }
    bool matches(uint64_t bytes) const;
    uint64_t address() const { return mapping.address(); }
    bool inFlight() const { return busy; }
    uint64_t lastUse() const { return used; }
    void submit(uint64_t serial) {
        used = serial;
        busy = true;
    }
    bool inVram() const { return mapping.inVram(); }
    void retire() {
        if (mapping.inVram())
            mapping.reset();
        busy = false;
    }
    bool pin(NVAccelerator *accel, NVRMVASpaceHandle *vas, const NVVideoPlanes &planes);
};

#endif
