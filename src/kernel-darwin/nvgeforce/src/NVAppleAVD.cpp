//
// NVAppleAVD.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVAppleAVD.hpp"
#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVVideoAV1.hpp"
#include "NVGeForce/NVVideoCapabilities.hpp"
#include "NVGeForce/NVVideoRegistry.hpp"
#include "NVGeForce/NVVideoSession.hpp"
#include <kern/task.h>
#include <libkern/copyio.h>
#include <libkern/sysctl.h>
#include <libkern/version.h>

static bool supportsAVD(NVAccelerator *owner) {
    const auto &gpu = owner->getGpuInfo();
    if (!gpu.nvdecEngineCount ||
        !gpu.classes.clsCopy ||
        !nvVideoDecodeSupported(gpu.arch, gpu.classes.clsNvdec, kNVVideoCodecAV1))
        return false;
    char build[64] {};
    size_t length = sizeof(build);
    return !sysctlbyname("kern.osversion", build, &length, nullptr, 0) &&
           length < sizeof(build) &&
           NVAVD::supported(version_major, build);
}

static IOReturn readDescriptor(IOMemoryDescriptor *memory, uint64_t offset, void *dst, size_t bytes) {
    auto rc = memory->prepare(kIODirectionOut);
    if (rc != kIOReturnSuccess)
        return rc;
    const auto copied = memory->readBytes(offset, dst, bytes);
    rc = memory->complete(kIODirectionOut);
    return rc == kIOReturnSuccess && copied != bytes ? kIOReturnVMError : rc;
}

using NVAVD::DecodeStage;
using NVAVD::MapReason;

struct NVAV1Error {
    uint32_t status;
    uint32_t sliceHeader;
};

struct NVAVDMapping {
    NVAVD::MappingKey key {};
    IOMemoryDescriptor *memory = nullptr;
    IOMemoryMap *map = nullptr;
    IOSurface *surface = nullptr;
    uint32_t size = 0;
    bool remappable = false;

    void reset() {
        OSSafeReleaseNULL(map);
        OSSafeReleaseNULL(memory);
        OSSafeReleaseNULL(surface);
        key = NVAVD::MappingKey {};
        size = 0;
        remappable = false;
    }

    bool allocate(task_t task, uint32_t bytes) {
        const uint64_t rounded = nvAV1Align(bytes, PAGE_SIZE);
        auto *buffer = IOBufferMemoryDescriptor::inTaskWithOptions(
            kernel_task, kIODirectionInOut | kIOMemoryKernelUserShared, rounded, PAGE_SIZE);
        if (!buffer)
            return false;
        memory = buffer;
        auto *storage = buffer->getBytesNoCopy();
        if (!storage)
            return false;
        memset(storage, 0, rounded);
        map = buffer->createMappingInTask(task, 0, kIOMapAnywhere);
        if (!map || map->getLength() < bytes)
            return false;
        key.address = map->getAddress();
        size = bytes;
        return key.address != 0;
    }

    IOReturn snapshot(uint32_t offset, uint32_t bytes, void *dst) const {
        if (!memory || offset > size || bytes > size - offset)
            return kIOReturnBadArgument;
        const uint64_t base = surface && !key.address ? surface->getClientAlignedOffset() : 0;
        return readDescriptor(memory, base + offset, dst, bytes);
    }
};

class NVAV1Session final : public NVVideoSession {
    NVAV1Tracker current {}, next {};
    NVAV1Frame picture {};
    NVAV1Plan plan {};
    NVAV1Layout layout {}, candidate {};
    NVAV1GrainScratch grain {};
    NVVideoBuffer upload, stage;
    NVPagingTexBlitDesc planes[2] {};
    uint64_t offsets[2] {}, pitches[2] {};
    // A decoded DPB slot can still predict other frames if its IOSurface delivery failed.
    bool delivered[kNVAV1DpbSlots] {};
    bool packed = false;

    bool describe(IOSurface *surface, const NVAV1Layout &geometry) {
        if (!surface ||
            surface->getPlaneCount() != 2 ||
            !NVAVD::matchesFormat(surface->getPixelFormat(), next.state().seq.bitDepth, packed) ||
            surface->getWidth() < plan.outputWidth ||
            surface->getHeight() < plan.outputHeight)
            return false;
        const auto length = surface->getAllocSize();
        uint64_t previousVisibleEnd = 0;
        for (unsigned i = 0; i < 2; ++i) {
            const uint32_t width = (plan.outputWidth + i) >> i, height = (plan.outputHeight + i) >> i;
            const uint32_t element = geometry.bps << i;
            const uint64_t rowBytes = packed ? ((width + 2) / 3) * (4U << i) : width * element;
            const uint64_t offset = surface->getPlaneOffset(i), size = surface->getPlaneSize(i);
            const uint64_t pitch = surface->getPlaneBytesPerRow(i);
            if (!width || !height || !pitch || pitch > UINT32_MAX)
                return false;
            // Extended pixels can precede the visible offset. The final row only needs its visible bytes.
            const uint64_t span = uint64_t(height - 1) * pitch + rowBytes;
            if (surface->getPlaneBytesPerElement(i) != (packed ? 4U << i : element) ||
                surface->getPlaneWidth(i) < width ||
                surface->getPlaneHeight(i) < height ||
                pitch < rowBytes ||
                size > length ||
                span > size ||
                offset > length ||
                span > length - offset ||
                offset < previousVisibleEnd)
                return false;
            previousVisibleEnd = offset + span;
            offsets[i] = offset;
            pitches[i] = pitch;
            auto &d = planes[i];
            d.linearOffsetBytes = i ? geometry.lumaBytes : 0;
            d.linearRowPitch = geometry.pitch;
            d.tiledOffsetBytes = geometry.stride * plan.outputSlot + d.linearOffsetBytes;
            d.tiledRowPitch = d.tiledFullWidthBytes = geometry.pitch;
            d.tiledFullHeightEl = geometry.alignedH >> i;
            d.tiledDepthEl = 1;
            d.lineBytes = width * element;
            d.heightEl = height;
            d.yLog2 = 1;
            d.blackwellGobKind = nvVideoGobKind(element);
        }
        return true;
    }

public:
    IOReturn writeOutput(IOSurface *surface) {
        // Only private staging memory is ever exposed to COPY. Lock after DMA to retire prior surface readers.
        IOReturn rc = surface->lockSurface(0, nullptr);
        if (rc != kIOReturnSuccess)
            return rc;
        auto *md = surface->getMemoryDescriptor();
        const auto base = surface->getClientAlignedOffset(), length = surface->getAllocSize();
        IOMemoryMap *map = nullptr;
        if (md && base <= md->getLength() && length <= md->getLength() - base)
            map = md->createMappingInTask(kernel_task, 0, kIOMapAnywhere, base, length);
        if (map && map->getVirtualAddress() && map->getLength() >= length) {
            for (unsigned i = 0; i < 2; ++i) {
                const auto &d = planes[i];
                for (uint32_t y = 0; y < d.heightEl; ++y) {
                    const auto *row = static_cast<const uint8_t *>(stage.bytes()) +
                                      d.linearOffsetBytes +
                                      static_cast<uint64_t>(y) * d.linearRowPitch;
                    auto *dst = reinterpret_cast<uint8_t *>(map->getVirtualAddress()) + offsets[i] + y * pitches[i];
                    if (packed)
                        NVAVD::packRow(reinterpret_cast<const uint16_t *>(row), dst, d.lineBytes / 2, i != 0);
                    else
                        memcpy(dst, row, d.lineBytes);
                }
            }
        } else {
            rc = kIOReturnNoMemory;
        }
        OSSafeReleaseNULL(map);
        const auto unlocked = surface->unlockSurface(0, nullptr);
        delivered[plan.slot] = rc == kIOReturnSuccess && unlocked == kIOReturnSuccess;
        return rc == kIOReturnSuccess ? unlocked : rc;
    }

private:
    IOReturn run(NVVideoAv1Upload *buffer, DecodeStage &failure, NVAV1Error &hw) {
        vendevtBarrierRec barrier {};
        if (!dpb.address()) {
            const auto clear = clearVram(layout.bytes, barrier);
            if (clear != kIOReturnSuccess) {
                failure = dpb.address() ? DecodeStage::CopyClear : DecodeStage::VramAllocation;
                return clear;
            }
        }
        const auto cls = accel->getGpuInfo().classes.clsNvdec;
        buffer->pack(picture, next.state(), plan, layout, grain, cls);
        const auto words =
            buffer->encode(plan, layout, upload.address(), upload.address() + sizeof(*buffer), dpb.address(), cls);
        failure = DecodeStage::CommandCapacity;
        if (!words)
            return kIOReturnNoSpace;
        const NVGpfifoWireEntry entry {upload.address() + offsetof(NVVideoAv1Upload, commands), words, 1U};
        uint32_t stamp = 0;
        failure = DecodeStage::NvdecSubmit;
        IOReturn rc = submit(entry, barrier, &stamp);
        if (rc != kIOReturnSuccess)
            return rc;
        failure = DecodeStage::Retirement;
        rc = engine->waitForStampValue(stamp);
        if (rc != kIOReturnSuccess || stateLost())
            return rc != kIOReturnSuccess ? rc : kIOReturnAborted;
        const volatile auto &report = *buffer;
        if (report.completed != 1)
            return kIOReturnNotResponding;
        current = next;
        delivered[plan.slot] = false;
        hw.status = report.status.error_status;
        hw.sliceHeader = report.status.slice_header_error_code;
        if (hw.status || hw.sliceHeader) {
            current.invalidateReferences(picture.refreshFrameFlags);
            return kIOReturnBadMedia;
        }
        vendevtCommandRec done {};
        copy->incrementStamp();
        copy->writeStampCommand(nullptr, &done);
        rc = copy->emitPagingCopyTexture(stage.address(), dpb.address(), planes, 2, false, true, nullptr, &done);
        if (rc != kIOReturnSuccess)
            copy->abortUnsentStamp(done.value);
        else
            rc = copy->waitForStampValue(done.value);
        if (rc == kIOReturnSuccess && stateLost())
            return kIOReturnAborted;
        return rc;
    }

public:
    using NVVideoSession::close;

    IOReturn init(NVAccelerator *owner, DecodeStage &failure) {
        InitStage initStage;
        const auto rc = NVVideoSession::init(owner, NVRM_ENGINE_NVDEC, kNVVideoCodecAV1, initStage);
        if (rc != kIOReturnSuccess) {
            switch (initStage) {
            case InitStage::Stamps:
                failure = DecodeStage::Stamps;
                break;
            case InitStage::VaSpace:
                failure = DecodeStage::VaSpace;
                break;
            case InitStage::Engine:
                failure = DecodeStage::NvdecChannel;
                break;
            case InitStage::Copy:
                failure = DecodeStage::CopyChannel;
                break;
            }
        }
        return rc;
    }

    explicit NVAV1Session(const NVAV1SeqHeader &config) : current(config) {}

    bool stale() const { return failed || stateLost(); }

    IOReturn decode(const NVAV1Admit &limits,
                    const NVAVDMapping &sample,
                    uint32_t offset,
                    uint32_t size,
                    bool show,
                    IOSurface *surface,
                    DecodeStage &failure,
                    NVAV1Error &hw) {
        const auto padded = nvAV1Align(size, 256) + 64;
        const auto required = nvAV1Align(sizeof(NVVideoAv1Upload) + padded, PAGE_SIZE);
        failure = DecodeStage::Upload;
        if (required > upload.length() && !upload.allocate(accel, vas, required, false))
            return kIOReturnNoMemory;
        auto *buffer = static_cast<NVVideoAv1Upload *>(upload.bytes());
        auto *data = reinterpret_cast<uint8_t *>(buffer + 1);
        failure = DecodeStage::Snapshot;
        const auto snapshot = sample.snapshot(offset, size, data);
        if (snapshot != kIOReturnSuccess)
            return snapshot;
        next = current;
        using ParseStage = NVAV1Tracker::ParseStage;
        ParseStage parse;
        if (!next.admit(data, size, limits, picture, plan, &parse)) {
            switch (parse) {
            case ParseStage::Obu:
                failure = DecodeStage::Obu;
                break;
            case ParseStage::FrameHeader:
                failure = DecodeStage::FrameHeader;
                break;
            case ParseStage::Tiles:
                failure = DecodeStage::Tiles;
                break;
            case ParseStage::FramePlan:
                failure = DecodeStage::FramePlan;
                break;
            }
            return kIOReturnBadArgument;
        }
        failure = DecodeStage::ShowMismatch;
        if (show != bool(plan.showExisting))
            return kIOReturnBadArgument;
        if (show) {
            failure = DecodeStage::MissingReference;
            if (!dpb.address() || stateLost())
                return kIOReturnAborted;
            if (!delivered[plan.slot])
                return kIOReturnBadArgument;
            current = next;
            return kIOReturnSuccess;
        }
        const auto &seq = next.state().seq;
        const bool display = seq.filmGrainParamsPresent != 0;
        const bool replace = !layout.bytes || display != bool(layout.displaySlots);
        if (replace) {
            failure = DecodeStage::LayoutTransition;
            if (!picture.frameIsIntra || (layout.bytes && picture.refreshFrameFlags != 0xff))
                return kIOReturnBadArgument;
            failure = DecodeStage::LayoutDerivation;
            if (!candidate.derive(limits.sessionWidth,
                                  limits.sessionHeight,
                                  limits.bitDepth,
                                  display,
                                  accel->getGpuInfo().classes.clsNvdec))
                return kIOReturnUnsupported;
        }
        const auto &geometry = replace ? candidate : layout;
        failure = DecodeStage::SurfaceDescription;
        if (!describe(surface, geometry))
            return kIOReturnBadArgument;
        failure = DecodeStage::Staging;
        if (stage.length() < geometry.stride && !stage.allocate(accel, vas, geometry.stride, false))
            return kIOReturnNoMemory;
        if (replace) {
            dpb.reset();
            layout = candidate;
        }
        memset(data + picture.totalTileBytes, 0, padded - picture.totalTileBytes);
        const auto rc = run(buffer, failure, hw);
        if (rc != kIOReturnSuccess && rc != kIOReturnBadMedia)
            failed = true;
        return rc;
    }
};

class AppleAVD final : public IOService {
    OSDeclareDefaultStructors(AppleAVD);

public:
    IOReturn newUserClient(
        task_t task, void *security, UInt32 type, OSDictionary *properties, IOUserClient **handler) override;
};

class AppleAVDUserClient final : public IOUserClient {
    OSDeclareDefaultStructors(AppleAVDUserClient);
    friend class AppleAVD;

    NVAccelerator *owner = nullptr;
    IOSurfaceRoot *root = nullptr;
    task_t task = nullptr;
    IOLock *methodLock = nullptr;
    NVAVD::Admission admission;
    NVAVD::Message message;
    NVAVDMapping ring, info, state;
    NVAVDMapping mappings[256];
    uint64_t mapped = 0;
    NVAV1Admit limits {};
    NVAV1SeqHeader config {};
    NVAV1Session *session = nullptr;
    OSAsyncReference64 reference {};
    bool registered = false;

    void destroyDecoder() {
        if (session)
            session->close();
        session = nullptr;
        limits = NVAV1Admit {};
        config = NVAV1SeqHeader {};
        ring.reset();
        info.reset();
    }

    void destroyConnection() {
        destroyDecoder();
        for (auto &m : mappings)
            m.reset();
        mapped = 0;
        state.reset();
        if (registered)
            releaseAsyncReference64(reference);
        registered = false;
    }

    IOReturn create();
    IOReturn mapBuffer();
    NVAVDMapping *find(const NVAVD::MappingKey &key);
    IOReturn decode(DecodeStage &failure, uint64_t &extent, NVAV1Error &hw);
    IOReturn dispatch(uint32_t selector, IOExternalMethodArguments &args);

public:
    IOReturn externalMethod(
        uint32_t selector, IOExternalMethodArguments *args, IOExternalMethodDispatch *, OSObject *, void *) override;
    IOReturn clientClose() override;
    void stop(IOService *provider) override;
    void free() override;
};

OSDefineMetaClassAndStructors(AppleAVD, IOService);
OSDefineMetaClassAndStructors(AppleAVDUserClient, IOUserClient);

IOReturn AppleAVDUserClient::create() {
    const auto w = message.read<uint32_t>(0), h = message.read<uint32_t>(4), depth = message.read<uint32_t>(0x10);
    const auto bytes = message.read<uint32_t>(8);
    const auto addr = message.read<uint64_t>(0x148);
    if (message.read<uint32_t>(0x15c) != 4 ||
        w < kNVAV1MinDimension ||
        h < kNVAV1MinDimension ||
        w > kNVAV1MaxDimension ||
        h > kNVAV1MaxDimension ||
        (depth != 0 && depth != 2) ||
        bytes > message.read<uint32_t>(0x150) ||
        bytes > kNVVideoMaxStream ||
        (bytes && (!addr || addr > UINT64_MAX - bytes)))
        return kIOReturnUnsupported;
    const NVAV1Admit requested {w, h, depth + 8};
    NVAV1SeqHeader header {};
    if (bytes) {
        auto *data = static_cast<uint8_t *>(IOMalloc(bytes));
        if (!data)
            return kIOReturnNoMemory;
        const bool ok = !copyin(addr, data, bytes) && header.configure(data, bytes, requested);
        IOFree(data, bytes);
        if (!ok)
            return kIOReturnBadArgument;
    }
    NVAVDMapping newRing, newInfo, newState;
    if (!newRing.allocate(task, NVAVD::kRingBytes) ||
        !newInfo.allocate(task, 0xfc) ||
        (!state.memory && !newState.allocate(task, 0x3c))) {
        newRing.reset();
        newInfo.reset();
        newState.reset();
        return kIOReturnNoMemory;
    }
    destroyDecoder();
    limits = requested;
    config = header;
    ring = newRing;
    info = newInfo;
    if (!state.memory)
        state = newState;
    message.created(ring.key.address, info.key.address, state.key.address);
    return kIOReturnSuccess;
}

NVAVDMapping *AppleAVDUserClient::find(const NVAVD::MappingKey &key) {
    for (auto &m : mappings)
        if (m.memory && m.key.matches(key))
            return &m;
    return nullptr;
}

IOReturn AppleAVDUserClient::mapBuffer() {
    const auto id = message.read<uint32_t>(0), kind = message.read<uint32_t>(0x10), type = message.read<uint32_t>(0x14);
    const auto addr = message.read<uint64_t>(0x18), capacity = message.read<uint64_t>(0x20);
    // Address-backed CPBs carry a mode at +8. Only the submit request specifies the sample length.
    auto extent = message.read<uint64_t>(8);
    if ((addr && type != 3) || !extent)
        extent = capacity;
    NVAVDMapping m;
    const auto fail = [&](MapReason reason, IOReturn rc) {
        m.reset();
        NVGFX_LOG("AV1 map failed reason=%u error=0x%x type=%u kind=%u extent=%llu",
                  static_cast<unsigned>(reason),
                  static_cast<unsigned>(rc),
                  type,
                  kind,
                  static_cast<unsigned long long>(extent));
        return rc;
    };
    if ((type != 3 && type != 5 && type != 6 && type != 7) ||
        (kind != 0 && kind != 1 && kind != 3) ||
        (type != 3 && !capacity) ||
        (capacity && extent > capacity))
        return fail(MapReason::Arguments, kIOReturnBadArgument);
    const bool hasSurface = id && id != UINT32_MAX;
    m.key = NVAVD::MappingKey {addr, id, 0};
    m.remappable = type == 3 && hasSurface;
    NVAVDMapping *slot = nullptr;
    uint64_t sharedBytes = 0;
    for (auto &entry : mappings) {
        if (entry.memory && entry.key.matches(m.key)) {
            // A late unmap must not consume a different CPB at a reused address.
            if (!m.remappable || !entry.remappable)
                return fail(MapReason::Duplicate, kIOReturnBadArgument);
            slot = &entry;
            break;
        }
        if (entry.map)
            sharedBytes += entry.map->getLength();
        if (!slot && !entry.memory)
            slot = &entry;
    }
    if (!slot)
        return fail(MapReason::NoSlot, kIOReturnNoResources);
    if (hasSurface) {
        m.surface = root->lookupSurface(id, task);
        if (!m.surface)
            return fail(MapReason::SurfaceLookup, kIOReturnNotFound);
        if (!extent)
            extent = m.surface->getAllocSize();
    }
    if (!extent ||
        extent > (256ULL << 20) ||
        (m.surface && extent > m.surface->getAllocSize()) ||
        addr > UINT64_MAX - extent)
        return fail(MapReason::Extent, kIOReturnBadArgument);
    constexpr uint64_t kMaxMappedBytes = 4ULL << 30;
    const auto retained = mapped - slot->size;
    if (retained > kMaxMappedBytes - extent)
        return fail(MapReason::Budget, kIOReturnBadArgument);
    m.size = static_cast<uint32_t>(extent);
    if (m.surface && (!addr || m.remappable)) {
        auto *descriptor = m.surface->getMemoryDescriptor();
        const auto base = m.surface->getClientAlignedOffset();
        if (!descriptor || base > descriptor->getLength() || extent > descriptor->getLength() - base)
            return fail(MapReason::Descriptor, kIOReturnBadArgument);
        if (!addr) {
            descriptor->retain();
            m.memory = descriptor;
        }
    }
    if (addr)
        m.memory = IOMemoryDescriptor::withAddressRange(addr, extent, kIODirectionOut, task);
    else if (!m.surface) {
        if (extent > (64ULL << 20) ||
            sharedBytes + nvAV1Align(extent, PAGE_SIZE) > NVAVD::kFrameCount * kNVVideoMaxStream)
            return fail(MapReason::SharedBudget, kIOReturnNoMemory);
        if (!m.allocate(task, m.size))
            return fail(MapReason::SharedAllocation, kIOReturnNoMemory);
        if (find(m.key))
            return fail(MapReason::Duplicate, kIOReturnBadArgument);
    }
    if (!m.memory || extent > m.memory->getLength())
        return fail(MapReason::Descriptor, kIOReturnBadArgument);
    slot->reset();
    *slot = m;
    mapped = retained + extent;
    message.write(0, m.key.address);
    message.write(0x10, extent);
    message.write(0x2c, m.size);
    message.write(0x94, id);
    message.write(0x98, id);
    message.write(0xa8, type);
    message.write(0xac, kind);
    return kIOReturnSuccess;
}

IOReturn AppleAVDUserClient::decode(DecodeStage &failure, uint64_t &extent, NVAV1Error &hw) {
    const auto status = message.read<uint32_t>(0x130);
    const bool show = status == NVAVD::kShowExisting;
    const auto offset = message.read<uint32_t>(0x15c), size = message.read<uint32_t>(0x160);
    auto *sample = find(message.key(0x10));
    extent = sample ? sample->size : 0;
    failure = DecodeStage::Status;
    if (status && !show)
        return kIOReturnBadArgument;
    failure = DecodeStage::SampleKey;
    if (!sample)
        return kIOReturnBadArgument;
    failure = DecodeStage::SampleRange;
    if (!size || size > kNVVideoMaxStream || offset > extent || size > extent - offset)
        return kIOReturnBadArgument;
    IOSurface *output = nullptr;
    if (!show) {
        const auto id = message.read<uint32_t>(0x128);
        const bool single = message.read<uint8_t>(0x158) != 0;
        failure = DecodeStage::OutputID;
        if (!id || id == UINT32_MAX || id != message.read<uint32_t>(single ? 0x150 : 0x154))
            return kIOReturnBadArgument;
        failure = DecodeStage::OutputMapping;
        for (auto &m : mappings)
            if (m.surface && m.key.surface == id) {
                output = m.surface;
                break;
            }
        if (!output || output == sample->surface)
            return kIOReturnBadArgument;
    }
    {
        failure = DecodeStage::GpuAdmission;
        NVAccelerator::AccelLock accelLock(owner);
        NVAccelerator::GpuUse use(owner);
        if (!use)
            return kIOReturnNotReady;
        if (session && session->stale()) {
            session->close();
            session = nullptr;
        }
        if (!session) {
            failure = DecodeStage::MissingSession;
            if (show)
                return kIOReturnNotReady;
            failure = DecodeStage::SessionAllocation;
            session = new NVAV1Session(config);
            if (!session)
                return kIOReturnNoMemory;
            const auto rc = session->init(owner, failure);
            if (rc != kIOReturnSuccess) {
                session->close();
                session = nullptr;
                return rc;
            }
        }
        const auto rc = session->decode(limits, *sample, offset, size, show, output, failure, hw);
        if (rc != kIOReturnSuccess || show) {
            if (session->stale()) {
                session->close();
                session = nullptr;
            }
            return rc;
        }
    }
    failure = DecodeStage::OutputDelivery;
    return session->writeOutput(output);
}

IOReturn AppleAVDUserClient::dispatch(uint32_t selector, IOExternalMethodArguments &args) {
    if (selector == 8) {
        const auto fn = message.read<uint64_t>(0);
        if (!fn || !args.asyncReference || args.asyncReferenceCount != kOSAsyncRef64Count)
            return kIOReturnBadArgument;
        if (registered)
            releaseAsyncReference64(reference);
        setAsyncReference64(reference, args.asyncWakePort, fn, message.read<uint64_t>(8), task);
        registered = true;
        return kIOReturnSuccess;
    }
    if (selector == 0)
        return create();
    if (selector == 4) {
        const auto key = message.key(0);
        auto *m = key.index ? nullptr : find(key);
        if (!m)
            return kIOReturnNotFound;
        mapped -= m->size;
        m->reset();
        return kIOReturnSuccess;
    }
    if (!ring.memory)
        return kIOReturnNotReady;
    switch (selector) {
    case 1:
        destroyDecoder();
        return kIOReturnSuccess;
    case 2: {
        const auto frameID = message.read<uint32_t>(0x12c);
        DecodeStage failure;
        uint64_t extent;
        NVAV1Error hw {};
        const auto rc = decode(failure, extent, hw);
        if (rc != kIOReturnSuccess)
            NVGFX_LOG("AV1 decode failed stage=%u error=0x%x frame=%u width=%u height=%u offset=%u size=%u extent=%llu "
                      "hwErr=0x%x sliceErr=0x%x",
                      static_cast<unsigned>(failure),
                      static_cast<unsigned>(rc),
                      frameID,
                      limits.sessionWidth,
                      limits.sessionHeight,
                      message.read<uint32_t>(0x15c),
                      message.read<uint32_t>(0x160),
                      static_cast<unsigned long long>(extent),
                      hw.status,
                      hw.sliceHeader);
        if (!registered || admission.closed())
            return rc;
        io_user_reference_t event[6] {0, frameID, rc == kIOReturnSuccess ? 0U : 1U, frameID & 15U, 0, 0};
        return sendAsyncResult64(reference, kIOReturnSuccess, event, 6);
    }
    case 3:
        return mapBuffer();
    default:
        return kIOReturnUnsupported;
    }
}

IOReturn AppleAVDUserClient::externalMethod(
    uint32_t selector, IOExternalMethodArguments *args, IOExternalMethodDispatch *, OSObject *, void *) {
    if (!args || current_task() != task || args->scalarInputCount || args->scalarOutputCount)
        return kIOReturnBadArgument;
    auto *in = args->structureInputDescriptor, *out = args->structureOutputDescriptor;
    const uint64_t input = in ? in->getLength() : args->structureInputSize;
    const uint64_t output = out ? out->getLength() : args->structureOutputSize;
    if (!NVAVD::accepts(selector, input, output, args->asyncWakePort != MACH_PORT_NULL) ||
        (!in && !args->structureInput) ||
        (!out && !args->structureOutput))
        return kIOReturnUnsupported;
    if (!methodLock || isInactive() || admission.closed())
        return kIOReturnNotOpen;
    NVScopedLock guard(methodLock);
    if (!admission.begin())
        return kIOReturnNotOpen;
    IOReturn rc = kIOReturnBadArgument;
    if (!in || readDescriptor(in, 0, message.input, input) == kIOReturnSuccess) {
        if (!in)
            memcpy(message.input, args->structureInput, input);
        memset(message.output, 0, output);
        rc = dispatch(selector, *args);
        if (rc == kIOReturnSuccess) {
            if (!out)
                memcpy(args->structureOutput, message.output, output);
            else if (out->prepare(kIODirectionIn) == kIOReturnSuccess) {
                const auto copied = out->writeBytes(0, message.output, output);
                if (out->complete(kIODirectionIn) != kIOReturnSuccess || copied != output)
                    rc = kIOReturnVMError;
                else
                    args->structureOutputDescriptorSize = static_cast<uint32_t>(output);
            } else
                rc = kIOReturnVMError;
        }
    }
    const bool teardown = admission.end();
    guard.unlock();
    if (teardown)
        destroyConnection();
    return rc;
}

IOReturn AppleAVDUserClient::clientClose() {
    // IOUserClient holds its IPC write lock here. Channel shutdown can wait for GPU work.
    admission.markClosed();
    terminate();
    return kIOReturnSuccess;
}

void AppleAVDUserClient::stop(IOService *provider) {
    if (admission.claimTeardown())
        destroyConnection();
    IOUserClient::stop(provider);
}

void AppleAVDUserClient::free() {
    if (admission.claimTeardown())
        destroyConnection();
    if (methodLock)
        IOLockFree(methodLock);
    OSSafeReleaseNULL(root);
    OSSafeReleaseNULL(owner);
    if (task)
        task_deallocate(task);
    IOUserClient::free();
}

IOReturn AppleAVD::newUserClient(
    task_t task, void *security, UInt32 type, OSDictionary *properties, IOUserClient **handler) {
    auto *owner = OSDynamicCast(NVAccelerator, getProvider());
    if (!handler || !task || task != current_task() || isInactive() || !owner || !supportsAVD(owner))
        return kIOReturnUnsupported;
    auto *client = new AppleAVDUserClient();
    if (!client)
        return kIOReturnNoMemory;
    auto *match = serviceMatching("IOSurfaceRoot");
    client->root = match ? static_cast<IOSurfaceRoot *>(copyMatchingService(match)) : nullptr;
    OSSafeReleaseNULL(match);
    if (!client->root || !client->initWithTask(task, security, type, properties)) {
        client->release();
        return kIOReturnError;
    }
    client->methodLock = IOLockAlloc();
    if (!client->methodLock) {
        client->release();
        return kIOReturnNoMemory;
    }
    task_reference(task);
    client->task = task;
    owner->retain();
    client->owner = owner;
    if (!client->attach(this) || !client->start(this)) {
        if (client->getProvider())
            client->detach(this);
        client->release();
        return kIOReturnError;
    }
    *handler = client;
    return kIOReturnSuccess;
}

IOService *NVAVD::publish(NVAccelerator *owner) {
    if (!supportsAVD(owner))
        return nullptr;
    auto *service = new AppleAVD();
    if (!service)
        return nullptr;
    if (!service->init() ||
        !nvVideoPublishAV1Properties(service) ||
        !service->attach(owner) ||
        !service->start(owner)) {
        NVGFX_LOG("Could not publish AV1 decoder service");
        if (service->getProvider())
            service->detach(owner);
        service->release();
        return nullptr;
    }
    service->registerService();
    return service;
}
