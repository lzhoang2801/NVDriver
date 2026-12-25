//
// nvva_device.cpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvva_device.hpp"

#include <dlfcn.h>
#include <string.h>

struct NVVAResourceArgs {
    uint32_t type, cache;
    uint16_t width, height;
    uint32_t pitch, reserved[4];
    uint8_t version, pad[3];
    uint32_t flags;
    uint64_t alignment, address, length;
    uint32_t surface, plane;
    uint64_t surfaceFlags, virtualSize, residentSize, extra;
};
static_assert(sizeof(NVVAResourceArgs) == 0x68);

struct NVVAToken {
    uint16_t tag, dwords;
    uint32_t offset;
};

struct NVVAStream {
    NVVAToken start, operation;
    NVVideoRequest request;
    NVVAToken end;
};
static_assert(sizeof(NVVAStream) == 56);

struct NVVAAccel {
    void *(*deviceCreate)(io_service_t);
    void *(*sharedCreate)(void *);
    void *(*contextCreate)(void *);
    void *(*resourceCreate)(void *, NVVAResourceArgs *, size_t);
    void *(*getBytes)(void *);
    uint64_t (*getSize)(void *);
    void (*addResource)(void *, void *, unsigned, uint32_t *);
    io_connect_t (*connect)(void *);
    IOReturn (*submit)(void *, uint32_t, uint32_t *, uint32_t *);
    IOReturn (*finish)(void *, unsigned);
    void (*releaseResource)(void *);
    void (*releaseContext)(void *);
    void (*releaseShared)(void *);
    void (*releaseDevice)(void *);

    bool load() {
        void *lib = dlopen("/System/Library/PrivateFrameworks/IOAccelerator.framework/Versions/A/IOAccelerator",
                           RTLD_NOW | RTLD_LOCAL);
        if (!lib)
            return false;
#define NVVA_BIND(fn, sym) (fn = reinterpret_cast<decltype(fn)>(dlsym(lib, "IOAccel" #sym)))
        return NVVA_BIND(deviceCreate, DeviceCreate) &&
               NVVA_BIND(sharedCreate, SharedCreate) &&
               NVVA_BIND(contextCreate, VideoContextCreate) &&
               NVVA_BIND(resourceCreate, ResourceCreate) &&
               NVVA_BIND(getBytes, ResourceGetDataBytes) &&
               NVVA_BIND(getSize, ResourceGetDataSize) &&
               NVVA_BIND(addResource, ContextAddResource) &&
               NVVA_BIND(connect, VideoContextGetConnect) &&
               NVVA_BIND(submit, VideoContextSubmitDataBuffers) &&
               NVVA_BIND(finish, VideoContextFinishFenceEvent) &&
               NVVA_BIND(releaseResource, ResourceRelease) &&
               NVVA_BIND(releaseContext, VideoContextRelease) &&
               NVVA_BIND(releaseShared, SharedRelease) &&
               NVVA_BIND(releaseDevice, DeviceRelease);
#undef NVVA_BIND
    }
};

static NVVAAccel api {};

static CFTypeRef copyProperty(io_service_t svc, CFStringRef key) {
    CFTypeRef mirror = IORegistryEntryCreateCFProperty(svc, CFSTR("NVCLASS"), nullptr, 0);
    CFTypeRef obj = nullptr;
    if (mirror && CFGetTypeID(mirror) == CFDictionaryGetTypeID()) {
        obj = CFDictionaryGetValue(static_cast<CFDictionaryRef>(mirror), key);
        if (obj)
            CFRetain(obj);
    }
    if (mirror)
        CFRelease(mirror);
    return obj ? obj : IORegistryEntryCreateCFProperty(svc, key, nullptr, 0);
}

static bool number(io_service_t svc, CFStringRef key, uint32_t &out) {
    CFTypeRef obj = copyProperty(svc, key);
    if (!obj)
        return false;
    int64_t value = 0;
    const bool ok = CFGetTypeID(obj) == CFNumberGetTypeID() &&
                    CFNumberGetValue(static_cast<CFNumberRef>(obj), kCFNumberSInt64Type, &value) &&
                    value >= 0 &&
                    value <= UINT32_MAX;
    if (ok)
        out = static_cast<uint32_t>(value);
    CFRelease(obj);
    return ok;
}

NVVADevice::~NVVADevice() { close(); }

void NVVADevice::close() {
    if (context) {
        auto conn = api.connect(context);
        if (events)
            IOConnectUnmapMemory64(conn, 2, mach_task_self(), events);
        if (side)
            IOConnectUnmapMemory64(conn, 0, mach_task_self(), side);
        api.releaseContext(context);
    }
    for (auto &surface : surfaces)
        surface.release();
    if (input)
        api.releaseResource(input);
    if (shared)
        api.releaseShared(shared);
    if (device)
        api.releaseDevice(device);
    if (service)
        IOObjectRelease(service);
    service = 0;
    device = shared = context = input = nullptr;
    side = events = 0;
    resetGeneration = 0;
    submitted = retired = 0;
}

bool NVVADevice::submit() const {
    uint32_t flags = 0, error = 0;
    return api.submit(context, 0, &flags, &error) == kIOReturnSuccess && !error && !(flags & 0xa0000000U);
}

bool NVVADevice::supportsDecode(io_service_t svc) { return decodeMask(svc) != 0; }

uint32_t NVVADevice::decodeMask(io_service_t svc, uint32_t *decodeClass) {
    if (!svc || !IOObjectConformsTo(svc, "NVAccelerator"))
        return 0;
    uint32_t arch = 0, cls = 0;
    uint32_t copy = 0, count = 0, mask = 0;
    if (!number(svc, CFSTR("NVArch"), arch) ||
        !number(svc, CFSTR("NVClassNvdec"), cls) ||
        !number(svc, CFSTR("NVClassCopy"), copy) ||
        !number(svc, CFSTR("NVNvdecEngineCount"), count) ||
        !number(svc, CFSTR("NVVideoDecodeMask"), mask) ||
        !cls ||
        !copy ||
        !count ||
        count > 8)
        return 0;
    if (decodeClass)
        *decodeClass = cls;
    return mask & nvVideoImplementedDecodeMask(arch, cls);
}

bool NVVADevice::open(io_service_t selected) {
    static const bool loaded = api.load();
    if (!loaded || service || !selected)
        return false;
    if (openContext(selected))
        return true;
    close();
    return false;
}

bool NVVADevice::openContext(io_service_t selected) {
    if (IOObjectRetain(selected) != KERN_SUCCESS)
        return false;
    service = selected;
    if ((!supportsDecode(service) && !encodeMask(service)) ||
        !number(service, CFSTR("NVChannelResetGen"), resetGeneration))
        return false;
    device = api.deviceCreate(service);
    shared = device ? api.sharedCreate(device) : nullptr;
    context = shared ? api.contextCreate(shared) : nullptr;
    if (!context)
        return false;
    const auto conn = api.connect(context);
    uint64_t bytes = 0;
    return IOConnectMapMemory64(conn, 0, mach_task_self(), &side, &bytes, kIOMapAnywhere) == KERN_SUCCESS &&
           side &&
           bytes >= 16 + sizeof(NVVAStream) &&
           IOConnectMapMemory64(conn, 2, mach_task_self(), &events, &bytes, kIOMapAnywhere) == KERN_SUCCESS &&
           events &&
           bytes >= 64 * kNVVideoDepth &&
           submit();
}

NVVADevice::Surface::~Surface() { release(); }

void NVVADevice::Surface::release() {
    for (auto *&plane : planes) {
        if (plane)
            api.releaseResource(plane);
        plane = nullptr;
    }
    if (surface)
        CFRelease(surface);
    surface = nullptr;
    lastUse = 0;
}

NVVADevice::Surface *NVVADevice::bindSurface(IOSurfaceRef surface) {
    const auto width = IOSurfaceGetWidth(surface);
    const auto height = IOSurfaceGetHeight(surface);
    Surface *output = nullptr;
    // A retained surface cannot recycle its ID. An outstanding copy still owns both plane resources.
    for (auto &entry : surfaces) {
        if (entry.surface == surface)
            return entry.lastUse <= retired ? &entry : nullptr;
        if (entry.lastUse <= retired && (!output || entry.lastUse < output->lastUse))
            output = &entry;
    }
    if (!output)
        return nullptr;
    for (unsigned i = 0; i < 2; i++) {
        if (IOSurfaceGetBytesPerRowOfPlane(surface, i) > UINT32_MAX ||
            IOSurfaceGetWidthOfPlane(surface, i) != ((width + i) >> i) ||
            IOSurfaceGetHeightOfPlane(surface, i) != ((height + i) >> i))
            return nullptr;
    }
    output->release();
    for (unsigned i = 0; i < 2; i++) {
        NVVAResourceArgs args {};
        args.type = 0x82;
        args.version = 1;
        args.width = (width + i) >> i;
        args.height = (height + i) >> i;
        args.pitch = static_cast<uint32_t>(IOSurfaceGetBytesPerRowOfPlane(surface, i));
        args.surface = IOSurfaceGetID(surface);
        args.plane = i;
        args.virtualSize = args.residentSize = (IOSurfaceGetAllocSize(surface) + 4095ULL) & ~4095ULL;
        output->planes[i] = api.resourceCreate(shared, &args, sizeof(args));
        if (!output->planes[i]) {
            output->release();
            return nullptr;
        }
    }
    CFRetain(surface);
    output->surface = surface;
    return output;
}

bool NVVADevice::decodeSurface(NVVAH264 &parser,
                               const uint8_t *data,
                               size_t length,
                               IOSurfaceRef surface,
                               const NVVAFrame &expected,
                               uint64_t &ticket) {
    if (!context || !data || !length || length > kNVVideoMaxStream)
        return false;
    const auto &format = parser.format();
    if (!surface ||
        (IOSurfaceGetPixelFormat(surface) != '420v' && IOSurfaceGetPixelFormat(surface) != '420f') ||
        IOSurfaceGetPlaneCount(surface) != 2 ||
        IOSurfaceGetWidth(surface) != format.width ||
        IOSurfaceGetHeight(surface) != format.height)
        return false;
    const size_t size = (sizeof(NVH264Picture) + length + 4095U) & ~size_t(4095);
    if (!stage(size))
        return false;
    auto *bytes = static_cast<uint8_t *>(api.getBytes(input));
    if (!bytes)
        return false;
    NVH264Picture pic {};
    if (!parser.parse(data, length, pic, bytes + sizeof(pic), size - sizeof(pic), expected.top) ||
        pic.sliceCount != expected.slices ||
        pic.frameNum != expected.frameNum ||
        pic.top != expected.top ||
        pic.bottom != expected.bottom)
        return false;
    if (!ensureRoom())
        return false;
    memcpy(bytes, &pic, sizeof(pic));
    const auto sizeBytes = static_cast<uint32_t>(sizeof(pic)) + pic.offsets[pic.sliceCount];
    return launch(kNVVideoDecode, kNVVideoCodecH264, sizeBytes, surface, ticket);
}

bool NVVADevice::stage(size_t size) {
    if (!input || api.getSize(input) < size) {
        if (input)
            api.releaseResource(input);
        input = nullptr;
        NVVAResourceArgs args {};
        args.version = 1;
        args.virtualSize = args.residentSize = size;
        input = api.resourceCreate(shared, &args, sizeof(args));
    }
    return input && api.getSize(input) >= size;
}

bool NVVADevice::ensureRoom() {
    if (submitted == UINT64_MAX)
        return false;
    if (submitted - retired < kNVVideoDepth)
        return true;
    std::lock_guard fence(fenceLock);
    return wait(retired + 1) && retire(retired + 1);
}

class NVVAReadLock {
    IOSurfaceRef surface = nullptr;

public:
    NVVAReadLock() = default;
    NVVAReadLock(const NVVAReadLock &) = delete;
    NVVAReadLock &operator=(const NVVAReadLock &) = delete;
    ~NVVAReadLock() {
        if (surface)
            IOSurfaceUnlock(surface, kIOSurfaceLockReadOnly, nullptr);
    }
    bool acquire(IOSurfaceRef source) {
        if (surface || IOSurfaceLock(source, kIOSurfaceLockReadOnly, nullptr) != kIOReturnSuccess)
            return false;
        surface = source;
        return true;
    }
};

bool NVVADevice::launch(uint16_t op, uint32_t codec, uint32_t bytes, IOSurfaceRef surface, uint64_t &ticket) {
    auto *output = bindSurface(surface);
    NVVAReadLock source;
    if (!output || (op == kNVVideoEncode && !source.acquire(surface)))
        return false;
    NVVAStream stream {{0x100, 2, 0}, {op, kNVVideoRequestDwords, 0}, {}, {0x200, 0, 0}};
    auto &req = stream.request;
    req.codec = codec;
    req.inputBytes = bytes;
    req.fenceIndex = submitted % kNVVideoDepth;
    api.addResource(context, input, 0x100, &req.inputResource);
    api.addResource(context, output->planes[0], 0x100, &req.lumaResource);
    api.addResource(context, output->planes[1], 0x100, &req.chromaResource);
    if (!req.inputResource ||
        !req.lumaResource ||
        !req.chromaResource ||
        req.lumaResource == req.chromaResource ||
        req.inputResource == req.lumaResource ||
        req.inputResource == req.chromaResource)
        return false;
    memcpy(reinterpret_cast<void *>(side + 16), &stream, sizeof(stream));
    // An untouched event also satisfies finish. Require a new channel stamp from this submit.
    const auto *slot = event(req.fenceIndex);
    const uint64_t before = *slot;
    if (!submit())
        return false;
    const uint64_t after = *slot;
    if (after == before || static_cast<uint32_t>(after) >= 128)
        return false;
    ticket = ++submitted;
    output->lastUse = ticket;
    return true;
}

template <typename Picture>
bool NVVADevice::decodePicture(uint32_t codec,
                               const Picture &picture,
                               const uint8_t *data,
                               size_t length,
                               IOSurfaceRef surface,
                               uint64_t &ticket) {
    const bool vp9 = codec == kNVVideoCodecVP9;
    const bool av1 = codec == kNVVideoCodecAV1;
    const uint32_t maxDimension = vp9 ? kNVVP9MaxDimension : av1 ? kNVAV1MaxDimension : kNVHEVCMaxDimension;
    if (!context ||
        !data ||
        !length ||
        length > (vp9 ? kNVVP9MaxStream : kNVVideoMaxStream) ||
        !surface ||
        IOSurfaceGetPlaneCount(surface) != 2)
        return false;
    const uint32_t format = IOSurfaceGetPixelFormat(surface);
    const size_t width = IOSurfaceGetWidth(surface), height = IOSurfaceGetHeight(surface);
    if ((picture.bitDepth > 8 ? (format != 'x420' && format != 'xf20') : (format != '420v' && format != '420f')) ||
        width < 16 ||
        height < 16 ||
        width > maxDimension ||
        height > maxDimension ||
        (!vp9 && !av1 && ((width | height) & 1U)))
        return false;

    // VP9 needs the preceding frame's entropy counts before staging another frame.
    const size_t bytes = sizeof(picture) + length;
    if ((vp9 && !drain()) || !stage((bytes + 4095U) & ~size_t(4095)))
        return false;
    auto *dst = static_cast<uint8_t *>(api.getBytes(input));
    if (!dst || !ensureRoom())
        return false;
    memcpy(dst, &picture, sizeof(picture));
    memcpy(dst + sizeof(picture), data, length);
    return launch(kNVVideoDecode, codec, static_cast<uint32_t>(bytes), surface, ticket);
}

bool NVVADevice::decodeHevc(
    const NVHEVCPicture &picture, const uint8_t *data, size_t length, IOSurfaceRef surface, uint64_t &ticket) {
    return decodePicture(kNVVideoCodecHEVC, picture, data, length, surface, ticket);
}

bool NVVADevice::decodeVp9(
    const NVVP9Picture &picture, const uint8_t *frame, size_t length, IOSurfaceRef surface, uint64_t &ticket) {
    return length == picture.frameBytes && decodePicture(kNVVideoCodecVP9, picture, frame, length, surface, ticket);
}

bool NVVADevice::decodeAv1(
    const NVAV1Picture &picture, const uint8_t *frame, size_t length, IOSurfaceRef surface, uint64_t &ticket) {
    return length == picture.streamBytes && decodePicture(kNVVideoCodecAV1, picture, frame, length, surface, ticket);
}

bool NVVADevice::drain() {
    std::lock_guard fence(fenceLock);
    return submitted == retired || (wait(submitted) && retire(submitted));
}

const volatile uint64_t *NVVADevice::event(unsigned index) const {
    return reinterpret_cast<const volatile uint64_t *>(events + 64U * index);
}

bool NVVADevice::wait(uint64_t ticket) const {
    return ticket && context && api.finish(context, (ticket - 1) % kNVVideoDepth) == kIOReturnSuccess;
}

bool NVVADevice::retire(uint64_t ticket, bool *busy) {
    uint32_t current = 0;
    if (!ticket ||
        ticket > submitted ||
        !number(service, CFSTR("NVChannelResetGen"), current) ||
        current != resetGeneration)
        return false;
    if (ticket <= retired)
        return true;
    NVVAStream stream {{0x100, 2, 0}, {kNVVideoDecodeRetire, kNVVideoRequestDwords, 0}, {}, {0x200, 0, 0}};
    stream.request.fenceIndex = (ticket - 1) % kNVVideoDepth;
    memcpy(reinterpret_cast<void *>(side + 16), &stream, sizeof(stream));
    // Only the kernel can clear this read-only slot after checking the decode reports.
    if (!submit())
        return false;
    if (*event(stream.request.fenceIndex) != UINT32_MAX) {
        if (busy)
            *busy = true;
        return false;
    }
    retired = ticket;
    return true;
}

uint32_t NVVADevice::encodeMask(io_service_t svc, uint32_t *encodeClass) {
    uint32_t arch = 0, cls = 0, count = 0, mask = 0;
    if (!svc ||
        !IOObjectConformsTo(svc, "NVAccelerator") ||
        !number(svc, CFSTR("NVArch"), arch) ||
        !number(svc, CFSTR("NVClassNvenc"), cls) ||
        !number(svc, CFSTR("NVNvencEngineCount"), count) ||
        !count ||
        count > 8 ||
        !number(svc, CFSTR("NVVideoEncodeMask"), mask))
        return 0;
    if (encodeClass)
        *encodeClass = cls;
    return mask & nvVideoImplementedEncodeMask(arch, cls);
}

bool NVVADevice::encode(
    NVEncodePicture &picture, IOSurfaceRef surface, const uint8_t *&data, NVEncodeResult &result, uint64_t &ticket) {
    if (!surface ||
        !context ||
        submitted != retired ||
        submitted >= UINT32_MAX ||
        !nvEncodeDimensions(picture.codec, picture.width, picture.height) ||
        !picture.capacity ||
        picture.capacity > (128U << 20) ||
        IOSurfaceGetPlaneCount(surface) != 2 ||
        IOSurfaceGetWidth(surface) != picture.width ||
        IOSurfaceGetHeight(surface) != picture.height)
        return false;
    const size_t bytes = sizeof(NVEncodeResult) + picture.capacity;
    const size_t required = bytes > sizeof(picture) ? bytes : sizeof(picture);
    if (!stage((required + 4095U) & ~size_t(4095)))
        return false;
    auto *storage = static_cast<uint8_t *>(api.getBytes(input));
    if (!storage)
        return false;
    picture.reference = picture.idr ? kNVEncodeNoRef : static_cast<uint32_t>((submitted - 1) & 1);
    memcpy(storage, &picture, sizeof(picture));
    if (!launch(kNVVideoEncode, picture.codec, sizeof(picture), surface, ticket))
        return false;
    uint32_t generation = 0;
    if (!wait(ticket) || !number(service, CFSTR("NVChannelResetGen"), generation) || generation != resetGeneration)
        return false;
    NVVAStream stream {{0x100, 2, 0}, {kNVVideoEncodeRetire, kNVVideoRequestDwords, 0}, {}, {0x200, 0, 0}};
    auto &r = stream.request;
    r.codec = picture.codec;
    r.fenceIndex = (ticket - 1) % kNVVideoDepth;
    r.inputBytes = static_cast<uint32_t>(bytes);
    api.addResource(context, input, 0x100, &r.inputResource);
    memcpy(reinterpret_cast<void *>(side + 16), &stream, sizeof(stream));
    if (!r.inputResource || !submit() || *event(r.fenceIndex) != UINT32_MAX)
        return false;
    retired = ticket;
    memcpy(&result, storage, sizeof(result));
    data = storage + sizeof(result);
    return result.bytes && result.bytes <= picture.capacity;
}
