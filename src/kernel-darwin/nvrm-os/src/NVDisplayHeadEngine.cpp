//
// NVDisplayHeadEngine.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <string.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOPlatformExpert.h>
#include <IOKit/graphics/IOGraphicsInterfaceTypes.h>
#include <pexpert/pexpert.h>

#include "NVRMOpen/NVDisplayFramebuffer.hpp"

extern "C" {
#include <os-interface.h>
#include <class/clc57e.h>
}

static __attribute__((noinline)) void initHeadLayerCscDefaults(struct NvKmsKapiHeadRequestedConfig &hc,
                                                               const NVRMHeadDisplayState *preserveHead) {
    for (uint32_t l = 0U; l < NVKMS_KAPI_LAYER_MAX; ++l) {
        if (preserveHead != nullptr && l < NVRM_DISPLAY_MAX_FLIP_LAYERS && preserveHead->layer(l).cscActive) {
            hc.layerRequestedConfig[l].config.csc = preserveHead->layer(l).csc;
        } else {
            hc.layerRequestedConfig[l].config.csc = makeIdentityCscMatrix();
        }
        hc.layerRequestedConfig[l].config.cscUseMain = NV_FALSE;
    }
}

void NVHeadTeardownHandles::Scanout::release(NVRMOpenAdapter *adapter, NvKmsKapiDevice *device) const {
    const auto &kapi = adapter->nvkmsKapiTable;
    for (auto *surface : views) {
        if (surface)
            kapi.destroySurface(device, surface);
    }
    if (memory)
        kapi.freeMemory(device, memory);
    if (aperture.range)
        aperture.range->release();
}

struct NVFramebufferMapping {
    NVFramebufferMapping *next;
    IODeviceMemory *range;
    struct NvKmsKapiMemory *memory;
    void *cpu;
    NVRMMemoryHandle *offline;
    IOBufferMemoryDescriptor *wired;
    IOMemoryMap *firmwareMap;
};

#ifdef DEBUG
uint32_t NVRMOpenRegistry::retiredScanoutsLocked(NVRMOpenAdapter *adapter) {
    NVScopedLock guard(getKernelMapLock());
    uint32_t retired = 0;
    for (auto *entry = adapter->scanoutBackings; entry; entry = entry->next) {
        if (entry->offline || entry->wired)
            continue;
        bool active = false;
        for (const auto &head : adapter->heads)
            active |= head.committed().scanout.aperture.range == entry->range;
        if (!active)
            ++retired;
    }
    return retired;
}
#endif

static NVFramebufferMapping *createFramebufferMapping(NVRMOpenAdapter *adapter,
                                                      uint64_t base,
                                                      uint64_t bytes,
                                                      struct NvKmsKapiMemory *mem,
                                                      void *cpu,
                                                      NVRMMemoryHandle *offline,
                                                      IOBufferMemoryDescriptor *wired = nullptr) {
    auto *entry = static_cast<NVFramebufferMapping *>(IOMallocZero(sizeof(NVFramebufferMapping)));
    if (!entry) {
        return nullptr;
    }
    auto *range = IODeviceMemory::withRange(base, bytes);
    if (!range) {
        IOFree(entry, sizeof(*entry));
        return nullptr;
    }
    entry->range = range;
    entry->memory = mem;
    entry->cpu = cpu;
    entry->offline = offline;
    entry->wired = wired;
    range->retain();
    NVScopedLock guard(NVRMOpenRegistry::getKernelMapLock());
    entry->next = adapter->scanoutBackings;
    adapter->scanoutBackings = entry;
    return entry;
}

// A firmware descriptor and the platform's physical console can retire in either order.
static bool releaseConsoleWindow(NVRMOpenAdapter *adapter, NvKmsKapiDevice *dev) {
    using Window = NVRMOpenAdapter::ConsoleWindow;
    NVScopedLock aperture(adapter->bar1MapLock);
    if (adapter->consoleWindow != Window::Preserved)
        return adapter->consoleWindow == Window::Released;
    if (adapter->bootConsole.kind == BootConsole::Kind::EfiBar1Base) {
        auto *platform = IOService::getPlatform();
        PE_Video video {};
        NVScopedLock access(NVRMOpenRegistry::getConsoleAccessLock());
        if (!platform ||
            platform->getConsoleInfo(&video) != kIOReturnSuccess ||
            !video.v_baseAddr ||
            (video.v_baseAddr & ~3ULL) == adapter->bootConsole.video.v_baseAddr)
            return false;
    }
    adapter->consoleWindow = Window::Released;
    if (adapter->nvkmsKapiTable.framebufferConsoleDisabled)
        adapter->nvkmsKapiTable.framebufferConsoleDisabled(dev);
    return true;
}

static void freeScanoutBacking(NVRMOpenAdapter *adapter, NvKmsKapiDevice *dev, NVFramebufferMapping *entry) {
    entry->range->release();
    if (entry->wired) {
        entry->wired->release();
    } else if (entry->offline) {
        NVRMOpenRegistry::rmMemoryRelease(adapter, entry->offline);
    } else {
        const auto &kapi = adapter->nvkmsKapiTable;
        if (entry->firmwareMap) {
            entry->firmwareMap->release();
            NVScopedLock aperture(adapter->bar1MapLock);
            adapter->consoleWindow = NVRMOpenAdapter::ConsoleWindow::Preserved;
        } else {
            kapi.unmapMemory(dev, entry->memory, NVKMS_KAPI_MAPPING_TYPE_KERNEL, entry->cpu);
        }
        kapi.freeMemory(dev, entry->memory);
    }
    IOFree(entry, sizeof(*entry));
}

bool NVRMOpenRegistry::drainScanoutBackings(NVRMOpenAdapter *adapter, struct NvKmsKapiDevice *dev) {
    NVFramebufferMapping *drop = nullptr;
    bool drained;
    {
        NVScopedLock guard(getKernelMapLock());
        for (auto **link = &adapter->scanoutBackings; *link;) {
            auto *entry = *link;
            // The list owns a reference. A published head, an in-flight caller or any map owns another.
            if ((!entry->offline && !entry->wired && !dev) || entry->range->getRetainCount() != 1) {
                link = &entry->next;
                continue;
            }
            *link = entry->next;
            entry->next = drop;
            drop = entry;
        }
        drained = !adapter->scanoutBackings;
    }
    while (drop) {
        auto *next = drop->next;
        freeScanoutBacking(adapter, dev, drop);
        drop = next;
    }
    if (dev &&
        adapter->bootConsole.kind == BootConsole::Kind::EfiBar1Base &&
        __atomic_load_n(&adapter->consoleDisabled, __ATOMIC_ACQUIRE) &&
        !releaseConsoleWindow(adapter, dev))
        return false;
    return drained;
}

static bool depthSwitchClearSize(const NVRMHeadDisplayState::Committed &old, IOIndex depth, size_t &size) {
    if (old.backingDepth == depth) {
        return true;
    }
    const uint64_t bytes = static_cast<uint64_t>(old.scanoutPitch) * old.activeScanoutHeight;
    if (old.backingDepth > 1 ||
        depth > 1 ||
        !old.activeScanoutWidth ||
        !bytes ||
        old.activeScanoutWidth > old.scanoutPitch / sizeof(uint32_t) ||
        bytes > old.scanout.capacityBytes ||
        (old.scanout.aperture.range &&
         (!old.scanout.aperture.cpu || old.scanout.capacityBytes > old.scanout.aperture.range->getLength()))) {
        return false;
    }
    // A HiDPI CPU frame can extend beyond the physical scanout.
    size = old.scanout.aperture.range ? static_cast<size_t>(old.scanout.capacityBytes) : 0;
    return true;
}

static bool scanoutRangeFits(uint64_t bar, uint64_t capacity, uint64_t base, uint64_t mapped, uint64_t bytes) {
    return bar &&
           base >= bar &&
           !(base & PAGE_MASK) &&
           bytes &&
           bytes <= mapped &&
           bytes <= capacity &&
           base - bar <= capacity - bytes &&
           bytes - 1ULL <= UINT64_MAX - base;
}

static constexpr uint32_t kPitchUnitBytes = 64U;
static constexpr uint32_t kMaxScanoutPitch = DRF_MASK(NVC57E_SET_PLANAR_STORAGE_PITCH) * kPitchUnitBytes;

uint32_t NVDisplayHeadController::bootConsolePitch(uint32_t width, uint32_t height) const {
    const auto *info = _adapter->nvkmsResInfo;
    const auto &video = _adapter->bootConsole.video;
    const auto pitch = static_cast<uint32_t>(video.v_rowBytes);
    if (!info ||
        video.v_width != width ||
        video.v_height != height ||
        pitch != alignPitch256(pitch, 1U) ||
        pitch > kMaxScanoutPitch ||
        info->vtFbBaseAddress != _adapter->info.bar1PhysAddr ||
        info->vtFbBaseAddress != video.v_baseAddr ||
        info->vtFbSize != _adapter->bootConsole.bytes) {
        return 0;
    }
    return pitch;
}

static NvKmsSurfaceMemoryFormat scanoutFormat(IOIndex depth) {
    return depth == 2   ? NvKmsSurfaceMemoryFormatRF16GF16BF16AF16
           : depth == 1 ? NvKmsSurfaceMemoryFormatA2B10G10R10
                        : NvKmsSurfaceMemoryFormatA8R8G8B8;
}

static NvKmsKapiSurface *createPitchView(const NvKmsKapiFunctionsTable &kapi,
                                         NvKmsKapiDevice *dev,
                                         NvKmsKapiMemory *memory,
                                         NvKmsSurfaceMemoryFormat format,
                                         uint32_t width,
                                         uint32_t height,
                                         uint32_t pitch) {
    struct NvKmsKapiCreateSurfaceParams surfParams {};
    surfParams.planes[0].memory = memory;
    surfParams.planes[0].pitch = pitch;
    surfParams.width = width;
    surfParams.height = height;
    surfParams.format = format;
    surfParams.explicit_layout = NV_TRUE;
    surfParams.layout = NvKmsSurfaceMemoryLayoutPitch;

    return kapi.createSurface(dev, &surfParams);
}

static NvKmsKapiMemory *allocatePitchMemory(NVRMOpenAdapter *adapter, NvKmsKapiDevice *dev, uint64_t bytes) {
    NvU8 compressible = 0;
    NvKmsKapiAllocateMemoryParams params {};
    params.layout = NvKmsSurfaceMemoryLayoutPitch;
    params.type = NVKMS_KAPI_ALLOCATION_TYPE_SCANOUT;
    params.size = round_page(bytes);
    params.useVideoMemory = NV_TRUE;
    params.compressible = &compressible;
    return adapter->nvkmsKapiTable.allocateMemory(dev, &params);
}

struct MappedPitchView {
    NvKmsKapiMemory *memory;
    NvKmsKapiSurface *surface;
    void *cpu;

    bool allocate(NVRMOpenAdapter *adapter,
                  NvKmsKapiDevice *dev,
                  NvKmsSurfaceMemoryFormat format,
                  uint32_t width,
                  uint32_t height,
                  uint32_t pitch) {
        const auto &kapi = adapter->nvkmsKapiTable;
        memory = allocatePitchMemory(adapter, dev, static_cast<uint64_t>(pitch) * height);
        if (!memory)
            return false;
        surface = createPitchView(kapi, dev, memory, format, width, height, pitch);
        if (!surface)
            return false;
        NVScopedLock aperture(adapter->bar1MapLock);
        return kapi.mapMemory(dev, memory, NVKMS_KAPI_MAPPING_TYPE_KERNEL, &cpu) && cpu;
    }

    void release(const NvKmsKapiFunctionsTable &kapi, NvKmsKapiDevice *dev) const {
        if (surface)
            kapi.destroySurface(dev, surface);
        if (cpu)
            kapi.unmapMemory(dev, memory, NVKMS_KAPI_MAPPING_TYPE_KERNEL, cpu);
        if (memory)
            kapi.freeMemory(dev, memory);
    }
};

static uint32_t cursorWidth(const NvKmsKapiDeviceResourcesInfo &info) {
    const uint32_t width = info.caps.maxCursorSizeInPixels;
    static constexpr uint32_t kMinCursorWidth = 64U;
    if (width < kMinCursorWidth || (width & (width - 1U)))
        return 0;
    return width > kIOFBMaxCursorWidth ? kIOFBMaxCursorWidth : width;
}

// The device is drained. A surviving surface handle does not establish that its DMA descriptor was rebound.
void NVRMHeadDisplayState::restoreViews(NVRMOpenAdapter *adapter) {
    const auto &kapi = adapter->nvkmsKapiTable;
    auto *dev = adapter->nvkmsKapiDevice;
    if (!adapter->nvkmsResInfo)
        return;
    const auto &info = *adapter->nvkmsResInfo;
    const bool preserved = adapter->vramPreserved;
    NVScopedLock guard(adapter->displayFlipLock);
    auto &scanout = _state.scanout;
    for (uint32_t i = 0; i < scanout.kViewCount; ++i) {
        auto *old = scanout.views[i];
        if (!old)
            continue;
        const auto depth = _state.scanoutDepth == 2 ? 2 : static_cast<int32_t>(i);
        const bool reusable = preserved && _state.storage == Storage::Suspended;
        guard.unlock();
        NvKmsKapiSurface *view = nullptr;
        if (reusable)
            view = createPitchView(kapi,
                                   dev,
                                   scanout.memory,
                                   scanoutFormat(depth),
                                   _state.activeScanoutWidth,
                                   _state.activeScanoutHeight,
                                   _state.scanoutPitch);
        guard.lock();
        scanout.views[i] = view;
        guard.unlock();
        kapi.destroySurface(dev, old);
        guard.lock();
    }
    restoreStorage(preserved && scanout.view(_state.scanoutDepth));
    resetCursorLatches();
    retiringOlut = nullptr;
    const auto renew = [&](NvKmsKapiSurface *&slot,
                           NvKmsKapiMemory *&memory,
                           void *&cpu,
                           NvKmsSurfaceMemoryFormat format,
                           uint32_t width,
                           uint32_t height,
                           uint32_t pitch) {
        if (!slot)
            return;
        MappedPitchView prior {memory, slot, cpu};
        guard.unlock();
        MappedPitchView next {};
        if (preserved) {
            next.surface = createPitchView(kapi, dev, prior.memory, format, width, height, pitch);
            if (next.surface) {
                next.memory = prior.memory;
                next.cpu = prior.cpu;
                prior.memory = nullptr;
                prior.cpu = nullptr;
            } else if (next.allocate(adapter, dev, format, width, height, pitch)) {
                memcpy(next.cpu, prior.cpu, static_cast<size_t>(pitch) * height);
                __asm__ volatile("sfence" ::: "memory");
            } else {
                next.release(kapi, dev);
                next = MappedPitchView {};
            }
        }
        guard.lock();
        memory = next.memory;
        slot = next.surface;
        cpu = next.cpu;
        if (olut.lutSurface == prior.surface) {
            olut.lutSurface = slot;
            if (!slot) {
                olut.enabled = false;
                _pipeOlut = false;
            }
        }
        if (pendingOlut.lutSurface == prior.surface) {
            pendingOlut.lutSurface = slot;
            if (!slot)
                pendingOlut.enabled = false;
        }
        guard.unlock();
        prior.release(kapi, dev);
        guard.lock();
    };
    const auto dim = cursorWidth(info);
    for (uint32_t i = 0; i < kCursorSlots; ++i)
        renew(cursorSurf[i],
              cursorMem[i],
              cursorCpu[i],
              NvKmsSurfaceMemoryFormatA8R8G8B8,
              dim,
              dim,
              alignPitch256(dim, sizeof(uint32_t)));
    if (!cursorSurf[requestedCursor.slot])
        resetCursor();
    const auto renewLuts = [&](const auto &caps, auto &surfaces, auto &memories, auto &addresses) {
        const auto pixels = caps.lutEntries + (caps.vssSupport ? NVRMOpenRegistry::kVssHeaderPixels : 0U);
        const auto pitch = alignPitch256(pixels, NVRMOpenRegistry::kLutPixelBytes);
        for (size_t i = 0; i < sizeof(surfaces) / sizeof(surfaces[0]); ++i)
            renew(surfaces[i], memories[i], addresses[i], NvKmsSurfaceMemoryFormatR16G16B16A16, pixels, 1, pitch);
    };
    renewLuts(info.lutCaps.olut, olutSurf, olutMem, olutCpu);
    renewLuts(info.lutCaps.layer[NVKMS_KAPI_LAYER_PRIMARY_IDX].ilut, ilutSurf, ilutMem, ilutCpu);
    if (!ilutSurf[ilutSlot])
        ilutEnabled = false;
}

bool NVRMOpenRegistry::nvkmsPrepareLutsLocked(
    NVRMOpenAdapter *adapter, NvKmsKapiDevice *dev, uint32_t headIndex, bool output, bool input, IOLock *fbLock) {
    auto &head = adapter->heads[headIndex];
    const auto &kapi = adapter->nvkmsKapiTable;
    if (!adapter->nvkmsResInfo)
        return false;
    const auto &caps = adapter->nvkmsResInfo->lutCaps;
    const auto unlock = [&] {
        IOLockUnlock(adapter->displayFlipLock);
        if (fbLock)
            IOLockUnlock(fbLock);
    };
    const auto lock = [&] {
        if (fbLock)
            IOLockLock(fbLock);
        IOLockLock(adapter->displayFlipLock);
    };
    // Slots only accumulate while the device reference is held. Reselect after each unlocked allocation.
    while (__atomic_load_n(&adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) &&
           !__atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        const auto out = head.nextOlutSlot();
        const auto in = head.ilutSlot ^ 1U;
        const bool isOlut = output && !head.olutSurf[out];
        if (!isOlut && (!input || head.ilutSurf[in]))
            return true;
        const auto &lut = isOlut ? caps.olut : caps.layer[NVKMS_KAPI_LAYER_PRIMARY_IDX].ilut;
        if (!lut.supported || !lut.lutEntries)
            return false;
        const auto pixels = lut.lutEntries + (lut.vssSupport ? kVssHeaderPixels : 0U);
        const auto pitch = alignPitch256(pixels, kLutPixelBytes);
        unlock();
        drainScanoutBackings(adapter, dev);
        MappedPitchView image {};
        const bool mapped = image.allocate(adapter, dev, NvKmsSurfaceMemoryFormatR16G16B16A16, pixels, 1, pitch);
        lock();
#ifdef DEBUG
        if (image.surface)
            logBar1Locked(adapter, Bar1Owner::Lut, round_page(pitch), !mapped);
#endif
        auto &slot = isOlut ? head.olutSurf[out] : head.ilutSurf[in];
        if (mapped &&
            !slot &&
            __atomic_load_n(&adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) &&
            !__atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
            slot = image.surface;
            (isOlut ? head.olutMem[out] : head.ilutMem[in]) = image.memory;
            (isOlut ? head.olutCpu[out] : head.ilutCpu[in]) = image.cpu;
            continue;
        }
        unlock();
        image.release(kapi, dev);
        lock();
        if (!slot)
            return false;
    }
    return false;
}

static uint64_t frameBytes(const NVDisplayModeEntry &mode, IOIndex depth) {
    const auto pitch = depth == 0 ? mode.strideBytes : alignPitch256(mode.width, depth == 2 ? 8U : 4U);
    return static_cast<uint64_t>(pitch) * mode.height;
}

static NVFramebufferMapping *mapAperture(NVRMOpenAdapter *adapter,
                                         NvKmsKapiDevice *dev,
                                         const NVHeadTeardownHandles::Scanout &scanout) {
    const auto &kapi = adapter->nvkmsKapiTable;
    // A Darwin descriptor can outlive every view and the head's own RM handle.
    auto *alias = kapi.dupMemory(dev, dev, scanout.memory);
    if (!alias)
        return nullptr;
    void *cpu = nullptr;
    const auto bytes = scanout.capacityBytes;
    NVScopedLock aperture(adapter->bar1MapLock);
    const bool mapped = kapi.mapMemory(dev, alias, NVKMS_KAPI_MAPPING_TYPE_KERNEL, &cpu);
    if (mapped && cpu) {
        uint64_t base = 0, length = 0;
        if (NVRMOpenRegistry::lookupKernelMappingPhys(cpu, base, length) &&
            scanoutRangeFits(adapter->info.bar1PhysAddr, adapter->info.bar1Length, base, length, round_page(bytes))) {
            if (auto *entry = createFramebufferMapping(adapter, base, bytes, alias, cpu, nullptr)) {
                return entry;
            }
        }
        kapi.unmapMemory(dev, alias, NVKMS_KAPI_MAPPING_TYPE_KERNEL, cpu);
    }
    kapi.freeMemory(dev, alias);
    return nullptr;
}

void NVRMOpenRegistry::reclaimScanoutApertures(NVRMOpenAdapter *adapter, NvKmsKapiDevice *dev) {
    NVScopedLock guard(adapter->displayFlipLock);
    for (auto &head : adapter->heads) {
        const auto &scanout = head.committed().scanout;
        auto *range = scanout.aperture.range;
        // The head and retirement list are the last two owners after a transient CPU consumer exits.
        constexpr int kDriverReferences = 2;
        if (!head.cpuApertureOptional ||
            head.clearing ||
            head.preparingScanout ||
            !range ||
            range->getRetainCount() != kDriverReferences)
            continue;
        head.setAperture({});
        range->release();
    }
    guard.unlock();
    drainScanoutBackings(adapter, dev);
}

static __attribute__((noinline)) IOReturn prepareScanout(NVRMOpenAdapter *adapter,
                                                         NvKmsKapiDevice *dev,
                                                         const NVDisplayModeEntry &mode,
                                                         IOIndex depth,
                                                         uint32_t pitch,
                                                         const NVFramebufferMapping *boot,
                                                         bool gpuOnly,
                                                         NVHeadTeardownHandles &td) {
    auto &out = td.scanout;
    const auto width = mode.scanoutWidth();
    const auto height = mode.scanoutHeight();
    const auto capacity = boot ? static_cast<uint64_t>(pitch) * height
                               : scanoutCapacity(width, height, depth == 2 ? 8U : 4U, frameBytes(mode, depth));
    auto *memory = boot      ? adapter->nvkmsKapiTable.dupMemory(dev, dev, boot->memory)
                   : gpuOnly ? NVRMOpenRegistry::nvkmsAllocateBlackScanout(adapter, dev, round_page(capacity))
                             : allocatePitchMemory(adapter, dev, capacity);
    if (!memory)
        return kIOReturnNoMemory;
    const auto &kapi = adapter->nvkmsKapiTable;
    out.memory = memory;
    out.capacityBytes = capacity;
    auto *view = createPitchView(kapi, dev, memory, scanoutFormat(depth), width, height, pitch);
    if (!view)
        return kIOReturnNoResources;
    out.views[depth == 1] = view;
    if (gpuOnly) {
        out.knownBlack = true;
        return kIOReturnSuccess;
    }
    if (boot) {
        boot->range->retain();
        out.aperture = NVHeadTeardownHandles::Aperture {boot->range, boot->cpu};
    } else {
        auto *entry = mapAperture(adapter, dev, out);
        if (!entry) {
            td.apertureFailed = true;
            return kIOReturnNoResources;
        }
        out.aperture = NVHeadTeardownHandles::Aperture {entry->range, entry->cpu};
    }
    auto *cpu = static_cast<uint8_t *>(out.aperture.cpu);
    if (!boot) {
        memset(cpu, 0, round_page(capacity));
    } else if (pitch > width * sizeof(uint32_t)) {
        // Preserve visible GOP pixels while removing firmware padding.
        const auto visible = width * sizeof(uint32_t);
        for (uint32_t y = 0; y < height; ++y)
            memset(cpu + static_cast<uint64_t>(y) * pitch + visible, 0, pitch - visible);
    }
    __asm__ volatile("sfence" ::: "memory");
    return kIOReturnSuccess;
}

void NVDisplayHeadController::prepareOfflineRange() {
    using NVRMOpenRegistry::kOfflineRangeBytes;
    if (_adapter->info.runtimePower) {
        auto *wired = IOBufferMemoryDescriptor::inTaskWithOptions(
            kernel_task,
            kIODirectionInOut | kIOMemoryPhysicallyContiguous | kIOMemoryMapperNone,
            kOfflineRangeBytes,
            PAGE_SIZE);
        if (!wired)
            return;
        IOByteCount length = 0;
        const auto base = wired->getPhysicalSegment(0, &length, kIOMemoryMapperNone);
        if (base && length >= kOfflineRangeBytes) {
            memset(wired->getBytesNoCopy(), 0, kOfflineRangeBytes);
            // A retained IODeviceMemory can outlive the head that published it.
            if (auto *entry =
                    createFramebufferMapping(_adapter, base, kOfflineRangeBytes, nullptr, nullptr, nullptr, wired)) {
                _offlineRange = entry->range;
                return;
            }
        }
        wired->release();
        return;
    }
    constexpr uint32_t flags = NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_CPU_VISIBLE | NVRM_MEM_FLAG_CONTIGUOUS;
    NVRMMemoryDesc desc {};
    NVRMMemoryHandle *mem = nullptr;
    if (NVRMOpenRegistry::rmMemoryAlloc(_adapter, kOfflineRangeBytes, flags, &mem, &desc) != kIOReturnSuccess || !mem) {
        return;
    }
    uint64_t base = 0, length = 0;
    if (desc.sizeBytes >= kOfflineRangeBytes &&
        NVRMOpenRegistry::lookupKernelMappingPhys(desc.kernelCpuAddr, base, length) &&
        base == desc.bar1BusAddr &&
        scanoutRangeFits(_adapter->info.bar1PhysAddr, _adapter->info.bar1Length, base, length, kOfflineRangeBytes)) {
        if (auto *entry = createFramebufferMapping(_adapter, base, kOfflineRangeBytes, nullptr, nullptr, mem)) {
            _offlineRange = entry->range;
            return;
        }
    }
    NVRMOpenRegistry::rmMemoryRelease(_adapter, mem);
}

bool NVDisplayHeadController::init(NVRMOpenAdapter *adapter, uint32_t headIndex, IOLock *fbLock) {
    _fbLock = fbLock;
    _adapter = adapter;
    _headIndex = headIndex;
    _gammaCache = static_cast<GammaTable *>(IOMallocZero(2U * sizeof(GammaTable)));
    return _gammaCache != nullptr;
}

void NVDisplayHeadController::destroy() {
    if (_boot || _offlineRange) {
        if (_boot)
            _boot->range->release();
        _boot = nullptr;
        OSSafeReleaseNULL(_offlineRange);
        NVNvkmsDeviceRef dev(_adapter);
        NVRMOpenRegistry::drainScanoutBackings(_adapter, dev.get());
    }
    if (_cursorStaging) {
        IOFree(_cursorStaging, kCursorBytes);
        _cursorStaging = nullptr;
    }
    if (_gammaCache) {
        IOFree(_gammaCache, 2U * sizeof(GammaTable));
        _gammaCache = nullptr;
    }
}

void NVDisplayHeadController::detachRanges(IODeviceMemory *&boot, IODeviceMemory *&offline) {
    boot = _boot ? _boot->range : nullptr;
    offline = _offlineRange;
    _boot = nullptr;
    _offlineRange = nullptr;
}

static NVFramebufferMapping *borrowBootConsole(NVRMOpenAdapter *adapter, NvKmsKapiDevice *dev) {
    const auto &console = adapter->bootConsole;
    const auto &video = console.video;
    const auto bytes = console.bytes;
    const auto *info = adapter->nvkmsResInfo;
    if (console.kind != BootConsole::Kind::EfiBar1Base ||
        !info ||
        info->vtFbSize != bytes ||
        info->vtFbBaseAddress != video.v_baseAddr ||
        video.v_width > UINT16_MAX ||
        video.v_height > UINT16_MAX ||
        video.v_depth != 32 ||
        (bytes & PAGE_MASK) ||
        video.v_baseAddr != adapter->info.bar1PhysAddr ||
        !scanoutRangeFits(adapter->info.bar1PhysAddr, adapter->info.bar1Length, video.v_baseAddr, bytes, bytes))
        return nullptr;
    NVScopedLock lock(adapter->bar1MapLock);
    if (adapter->consoleWindow != NVRMOpenAdapter::ConsoleWindow::Preserved)
        return nullptr;
    auto *memory = NVRMOpenRegistry::nvkmsImportConsole(adapter, dev, bytes);
    if (!memory)
        return nullptr;
    // RM already pins these PTEs. Keep the private WC map independent of the exported descriptor's retain count.
    auto *range = IODeviceMemory::withRange(video.v_baseAddr, bytes);
    auto *map = range ? range->map(kIOMapWriteCombineCache) : nullptr;
    OSSafeReleaseNULL(range);
    if (map && map->getVirtualAddress() && map->getLength() >= bytes) {
        auto *cpu = reinterpret_cast<void *>(map->getVirtualAddress());
        if (auto *boot = createFramebufferMapping(adapter, video.v_baseAddr, bytes, memory, cpu, nullptr)) {
            boot->firmwareMap = map;
            adapter->consoleWindow = NVRMOpenAdapter::ConsoleWindow::Borrowed;
            return boot;
        }
    }
    OSSafeReleaseNULL(map);
    adapter->nvkmsKapiTable.freeMemory(dev, memory);
    return nullptr;
}

void NVDisplayHeadController::probeBootConsole() {
    if (!ownsBootConsole())
        return;
    NVNvkmsDeviceRef device(_adapter);
    if (device.get())
        _boot = borrowBootConsole(_adapter, device.get());
}

void NVDisplayHeadController::onSinkReset() {
    _gammaDirty = false;
    _selected.mode.modeId = NVDisplayModeCatalog::kOfflineModeId;
    _detailed = false;
    _depth = 0;
    _hdr = HdrState {};
    _output = NVDisplayOutput {};
    _linkReadbackValid = false;
    _digitalSignal = NvKmsDpyAttributeDigitalSignalValue {};
    _limitedRange = false;
    _colorBpc = 0;
    _pixelEncoding = kIOPixelEncodingNotSupported;
    NVScopedLock guard(_adapter->displayFlipLock);
    _adapter->heads[_headIndex].detachSink();
}

void NVDisplayHeadController::onCapsChanged() {
    _selected.mode.modeId = NVDisplayModeCatalog::kOfflineModeId;
    _detailed = false;
    _depth = 0;
    _hdr = HdrState {};
    _linkReadbackValid = false;
    _digitalSignal = NvKmsDpyAttributeDigitalSignalValue {};
    _limitedRange = false;
    _colorBpc = 0;
    _pixelEncoding = kIOPixelEncodingNotSupported;
}

void NVDisplayHeadController::syncFallbackAndDefaultSelection(NVDisplayModeCatalog &catalog) {
    if (!catalog.count() && _boot && !__atomic_load_n(&_adapter->consoleDisabled, __ATOMIC_ACQUIRE)) {
        const auto &video = _adapter->bootConsole.video;
        NVDisplayModeEntry m {};
        m.modeId = 1;
        m.width = static_cast<uint16_t>(video.v_width);
        m.height = static_cast<uint16_t>(video.v_height);
        m.strideBytes = static_cast<uint32_t>(video.v_rowBytes);
        m.preferred = true;
        catalog.replaceStandard(&m, 1);
    }

    const auto *preferred = catalog.preferredMode();
    if (!current() || usesFirmware() != (preferred && !preferred->hasKapiMode)) {
        if (preferred) {
            _selected.mode = *preferred;
        } else {
            _selected.mode.modeId = NVDisplayModeCatalog::kOfflineModeId;
        }
        _detailed = false;
        _depth = 0;
    }
    if (_boot && !usesFirmware() && __atomic_load_n(&_adapter->consoleDisabled, __ATOMIC_ACQUIRE)) {
        _boot->range->release();
        _boot = nullptr;
    }
}

static bool sameSignal(const NVDisplayModeEntry &mode, const NVDisplayModeEntry &other) {
    return mode.hasKapiMode == other.hasKapiMode &&
           (!mode.hasKapiMode ||
            NVDisplayModeCatalog::sameSignalTimings(mode.kapiMode.timings, other.kapiMode.timings));
}

static bool matchesDisplay(NVRMOpenAdapter *adapter, uint32_t index, NvKmsKapiDisplay display) {
    NVScopedLock guard(adapter->displayTopologyLock);
    return adapter->bindings[index].display == display;
}

static NVDisplayOutput::Choice negotiateOutput(IOLock *fbLock,
                                               const NVDisplayOutput &policy,
                                               NvKmsKapiDevice *dev,
                                               NvKmsKapiDisplay display,
                                               const NvKmsKapiDisplayModeTimings &timings,
                                               bool hdr) {
    const auto output = policy;
    const auto wire = timings;
    IOLockUnlock(fbLock);
    auto color = output.choose(dev, display, wire, hdr);
    if (color.valid && color.format == NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_RGB && !color.limited)
        color.limited = NVRMOpenRegistry::nvkmsNeedsLimitedRgb(dev, display, wire);
    IOLockLock(fbLock);
    return color;
}

static bool validateSdr(IOLock *fbLock,
                        const NvKmsKapiFunctionsTable &kapi,
                        NvKmsKapiDevice *dev,
                        NvKmsKapiDisplay display,
                        const NvKmsKapiDisplayMode &mode) {
    const auto wire = mode;
    IOLockUnlock(fbLock);
    const bool valid = kapi.validateDisplayMode && kapi.validateDisplayMode(dev, display, &wire);
    IOLockLock(fbLock);
    return valid;
}

NVDisplayModeRef NVDisplayHeadController::resolve(const NVDisplayModeCatalog &catalog, IODisplayModeID id) const {
    const auto ref = catalog.find(id);
    if (ref.mode || id != modeId())
        return ref;
    return {current(), _detailed ? &_selected.timing : nullptr};
}

bool NVDisplayHeadController::disable(NVHeadTeardownHandles &td, bool blank) {
    if (_adapter == nullptr || _headIndex >= _adapter->numHwHeads) {
        return false;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        if (!dev && head.committed().scanout.memory)
            return false;
        if (blank && (!head.committed().modeActive || head.committed().dpmsOff)) {
            _linkReadbackValid = false;
            _digitalSignal = NvKmsDpyAttributeDigitalSignalValue {};
            return true;
        }
        if (head.committed().modeActive && !head.committed().dpmsOff) {
            if (dev == nullptr ||
                __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE) ||
                _adapter->displayFlipScratch == nullptr) {
                return false;
            }
            NVRMDisplayFlipScratch *scratch = _adapter->displayFlipScratch;
            memset(scratch, 0, sizeof(*scratch));
            scratch->cfg.headsMask = (1U << _headIndex);
            struct NvKmsKapiHeadRequestedConfig &hc = scratch->cfg.headRequestedConfig[_headIndex];
            initHeadLayerCscDefaults(hc, blank ? &head : nullptr);
            hc.modeSetConfig.bActive = NV_FALSE;
            if (blank) {
                hc.modeSetConfig.numDisplays = 1;
                hc.modeSetConfig.displays[0] = head.committed().activeDisplay;
                hc.modeSetConfig.mode = head.committed().activeMode;
            }
            hc.modeSetConfig.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
            hc.flags.activeChanged = NV_TRUE;
            hc.flags.displaysChanged = !blank;
            if (!kapi.applyModeSetConfig(dev, &scratch->cfg, &scratch->reply, NV_TRUE) ||
                scratch->reply.flipResult != NV_KMS_FLIP_RESULT_SUCCESS) {
                return false;
            }
        }
        td.dev = devRef.detach();
        if (blank) {
            head.commitBlank(td);
        } else {
            head.commitDisable(td);
        }
    }
    _linkReadbackValid = false;
    _digitalSignal = NvKmsDpyAttributeDigitalSignalValue {};
    td.syncRouting = true;
    return true;
}

void NVDisplayHeadController::releaseTeardown(const NVHeadTeardownHandles &td) {
    if (!_adapter) {
        return;
    }
    if (td.syncRouting) {
        NVDADisplayFramebuffer::syncPeerVblanks(_adapter, _headIndex);
    }
    if (td.notify) {
        NVRMOpenRegistry::nvkmsNotifyHeadEvent(_adapter, _headIndex, NVRM_DISPLAY_EVENT_MODESET, td.sequence);
    }
    for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
        if (td.retireCachedSurf[i] != nullptr) {
            NVRMOpenRegistry::nvkmsDisplaySurfaceDestroy(_adapter, td.retireCachedSurf[i]);
        }
        if (td.activeCachedSurf[i] != nullptr) {
            NVRMOpenRegistry::nvkmsDisplaySurfaceDestroy(_adapter, td.activeCachedSurf[i]);
        }
    }
    auto *dev = td.dev;
    if (!dev) {
        return;
    }
    td.scanout.release(_adapter, dev);
    NVRMOpenRegistry::drainScanoutBackings(_adapter, dev);
    NVRMOpenRegistry::releaseNvkmsDevice(_adapter);
}

NVDisplayHeadController::Transition NVDisplayHeadController::planTransition(const NVRMHeadDisplayState &head,
                                                                            NvKmsKapiDisplay display,
                                                                            const NVDisplayModeEntry &entry,
                                                                            IOIndex depth,
                                                                            HeadChange change,
                                                                            bool reuseStorage,
                                                                            bool linkChanged) const {
    const bool active = head.drives(display);
    const bool hdr = hdrEnabled(entry);
    const bool hdrChanged = head.committed().hdrEnabled != hdr ||
                            (hdr && memcmp(&head.committed().hdrMeta, &hdrMetadata(), sizeof(hdrMetadata())));
    const auto &wire = entry.kapiMode.timings;
    if (change == HeadChange::Color) {
        if (!active)
            return Transition::NoOp;
        if (!NVDisplayModeCatalog::sameSignalTimings(head.committed().activeMode.timings, wire))
            return Transition::FullModeset;
        return hdrChanged || linkChanged ? Transition::ColorUpdate : Transition::NoOp;
    }
    if (!active ||
        !reuseStorage ||
        (_gammaDirty && !head.pipeOwnsOlut()) ||
        head.committed().activeMode.timings.hVisible != wire.hVisible ||
        head.committed().activeMode.timings.vVisible != wire.vVisible ||
        hdrChanged ||
        head.layer(NVKMS_KAPI_LAYER_PRIMARY_IDX).fp16 != (depth == 2)) {
        return Transition::FullModeset;
    }
    const bool depthChanged = head.committed().scanoutDepth != depth;
    const bool pipePrimary = head.layer(NVKMS_KAPI_LAYER_PRIMARY_IDX).surface != nullptr;
    if (memcmp(&entry.viewport, &_selected.mode.viewport, sizeof(entry.viewport))) {
        return Transition::FullModeset;
    }
    if (!linkChanged && NVDisplayModeCatalog::sameSignalTimings(head.committed().activeMode.timings, wire)) {
        if (!depthChanged || pipePrimary) {
            return Transition::NoOp;
        }
        return !head.flip.busy() && _adapter->flipEventsEnabled ? Transition::ScanoutUpdate : Transition::FullModeset;
    }
    if (depthChanged && !pipePrimary) {
        return Transition::FullModeset;
    }
    // Only a latched primary can be replayed without changing the pipe's reader pins.
    return !head.flip.busy() && head.activeLayers() == (1U << NVKMS_KAPI_LAYER_PRIMARY_IDX)
               ? Transition::RetimeKeepPrimary
               : Transition::FullModeset;
}

static void configureScanoutPrimary(NvKmsKapiHeadRequestedConfig &hc,
                                    const NVDisplayModeEntry &entry,
                                    IOIndex depth,
                                    NvKmsKapiSurface *surface) {
    struct NvKmsKapiLayerRequestedConfig &primary = hc.layerRequestedConfig[NVKMS_KAPI_LAYER_PRIMARY_IDX];
    primary.config.surface = surface;
    primary.config.compParams.compMode = NVKMS_COMPOSITION_BLENDING_MODE_OPAQUE;
    primary.config.minPresentInterval = 1;
    primary.config.srcX = 0;
    primary.config.srcY = 0;
    primary.config.srcWidth = static_cast<NvU16>(entry.scanoutWidth());
    primary.config.srcHeight = static_cast<NvU16>(entry.scanoutHeight());
    primary.config.dstX = 0;
    primary.config.dstY = 0;
    // Scale the composed desktop at the head. NVKMS can withhold per-window scaling entirely.
    primary.config.dstWidth = primary.config.srcWidth;
    primary.config.dstHeight = primary.config.srcHeight;
    primary.flags.surfaceChanged = NV_TRUE;
    primary.flags.srcXYChanged = NV_TRUE;
    primary.flags.srcWHChanged = NV_TRUE;
    primary.flags.dstXYChanged = NV_TRUE;
    primary.flags.dstWHChanged = NV_TRUE;
    primary.flags.cscChanged = NV_TRUE;
    if (depth == 1) {
        primary.config.matrixOverrides.fmtCtm = makeSwapRbCscMatrix(false);
        primary.config.matrixOverrides.enabled.fmtCtm = NV_TRUE;
    } else {
        primary.config.matrixOverrides.enabled.fmtCtm = NV_FALSE;
    }
    primary.flags.matrixOverridesChanged = NV_TRUE;
    if (depth == 2) {
        primary.config.inputTf = NVKMS_INPUT_TF_LINEAR;
        primary.config.ilut.enabled = NV_FALSE;
        primary.flags.inputTfChanged = NV_TRUE;
        primary.flags.ilutChanged = NV_TRUE;
    }
}

IOReturn NVDisplayHeadController::applyHeadUpdate(NvKmsKapiDevice *dev,
                                                  const NVDisplayModeEntry &entry,
                                                  Transition transition,
                                                  bool limited,
                                                  bool replayingPreservedScanout) {
    auto &head = _adapter->heads[_headIndex];
    auto &scratch = *_adapter->displayFlipScratch;
    auto &hc = scratch.cfg.headRequestedConfig[_headIndex];
    const bool colorOnly = transition == Transition::ColorUpdate;
    const bool scanoutOnly = transition == Transition::ScanoutUpdate;
    const bool keepPrimary = colorOnly || transition == Transition::RetimeKeepPrimary;
    const bool wasHdr = head.committed().hdrEnabled;
    auto &cfg = hc.modeSetConfig;
    const bool hdr = hdrEnabled(entry);
    cfg.hdrInfoFrame.enabled = hdr;
    cfg.hdrInfoFrame.eotf = hdr ? NVKMS_INFOFRAME_EOTF_ST2084 : NVKMS_INFOFRAME_EOTF_SDR_GAMMA;
    cfg.hdrInfoFrame.staticMetadata = hdr ? hdrMetadata() : NvKmsHDRStaticMetadata {};
    hc.flags.hdrInfoFrameChanged = !scanoutOnly && (hdr || wasHdr);
    hc.flags.colorimetryChanged = !scanoutOnly && (!colorOnly || hdr != wasHdr || hc.flags.colorFormatChanged);

    // HDR-dirty flips recompute quantization. SET_MODE can replay the latched primary with limited RGB.
    const bool flipOnly = scanoutOnly || (colorOnly &&
                                          !(limited && hc.flags.hdrInfoFrameChanged) &&
                                          !hc.flags.colorFormatChanged &&
                                          !hc.flags.colorBpcChanged &&
                                          NVRMOpenRegistry::nvkmsSupportsFlipSynchronizedInfoframes(dev));
    cfg.vrrEnabled = head.vrrSupported() && (head.vrrAttribute() || entry.vrrMaxStretch);
    if (flipOnly) {
        hc.flags.vrrEnabledChanged = cfg.vrrEnabled != head.committed().vrrEnabled;
    } else {
        hc.flags.activeChanged = NV_TRUE;
        hc.flags.displaysChanged = NV_TRUE;
        hc.flags.modeChanged = NV_TRUE;
        hc.flags.vrrEnabledChanged = NV_TRUE;
        hc.flags.olutFpNormScaleChanged = NV_TRUE;
    }
    head.configureAux(hc, !flipOnly);
    if (hdr != wasHdr && !keepPrimary && head.pipeOwnsOlut() && !hc.flags.olutChanged) {
        // A detached pipe's output curve encodes the previous transfer function.
        cfg.olut = decltype(cfg.olut) {};
        hc.flags.olutChanged = NV_TRUE;
    }
    const bool uploadGamma = !flipOnly && _gammaDirty && !(keepPrimary && head.pipeOwnsOlut());
    if (uploadGamma) {
        if (!uploadCachedOlut(cfg.olut)) {
            return kIOReturnIOError;
        }
        hc.flags.olutChanged = NV_TRUE;
    }

    if (flipOnly) {
        if (!NVRMOpenRegistry::nvkmsArmPrimaryFlip(_adapter, _headIndex, dev, hc)) {
            return kIOReturnNotReady;
        }
    } else if (keepPrimary) {
        if (!NVRMOpenRegistry::nvkmsConfigurePrimary(head, hc, true)) {
            return kIOReturnNotReady;
        }
    }
    if (!NVRMOpenRegistry::nvkmsApplyHead(
            _adapter, dev, _headIndex, !flipOnly && limited, entry.viewport, replayingPreservedScanout) ||
        scratch.reply.flipResult != NV_KMS_FLIP_RESULT_SUCCESS) {
        if (replayingPreservedScanout)
            head.restoreStorage(false);
#ifdef DEBUG
        NVRM_DBG("head[%u] apply failed %ux%u format=%u bpc=%u limited=%u hdr=%u validateFirst=%u result=%u",
                 _headIndex,
                 entry.width,
                 entry.height,
                 cfg.colorFormat,
                 cfg.colorBpc,
                 limited,
                 hdr,
                 replayingPreservedScanout,
                 scratch.reply.flipResult);
#endif
        return kIOReturnIOError;
    }
    if (uploadGamma) {
        _gammaDirty = false;
    }
    return kIOReturnSuccess;
}

static uint16_t choiceEncoding(const NVDisplayOutput::Choice &choice) {
    if (choice.yuv420)
        return kIOPixelEncodingYCbCr420;
    if (choice.format == NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_YCbCr422)
        return kIOPixelEncodingYCbCr422;
    if (choice.format == NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_YCbCr444)
        return kIOPixelEncodingYCbCr444;
    return kIOPixelEncodingRGB444;
}

IOReturn NVDisplayHeadController::reconcile(NVDisplaySink sink,
                                            const NVDisplayModeEntry &entry,
                                            IOIndex depth,
                                            NVHeadTeardownHandles &td,
                                            HeadChange change,
                                            const IODetailedTimingInformationV2 *detailedTiming) {
    if (!_adapter || __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }
    const bool replacing = &entry != &_selected.mode;
    auto acceptSelection = [this, replacing, &entry, detailedTiming, depth] {
        if (replacing) {
            _selected.mode = entry;
            _detailed = detailedTiming != nullptr;
            if (_detailed)
                _selected.timing = *detailedTiming;
        }
        _depth = depth;
    };
    if (!entry.hasKapiMode) {
        // Firmware can only keep its original 32-bit scanout until the first real modeset.
        const bool available =
            usesFirmware() && _boot && depth == 0 && !__atomic_load_n(&_adapter->consoleDisabled, __ATOMIC_ACQUIRE);
        if (available)
            acceptSelection();
        return available ? kIOReturnSuccess : kIOReturnUnsupported;
    }
    if (_dpmsOff) {
        if (change == HeadChange::Power && !disable(td, true)) {
            return kIOReturnIOError;
        }
        acceptSelection();
        return kIOReturnSuccess;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (!dev || _headIndex >= _adapter->numHwHeads || !_adapter->displayFlipScratch || !sink.display) {
        return kIOReturnNotReady;
    }

    const auto width = entry.scanoutWidth();
    const auto height = entry.scanoutHeight();
    const auto pixelBytes = depth == 2 ? 8U : 4U;
    const auto standardPitch = alignPitch256(width, pixelBytes);
    if (depth < 0 ||
        depth > 2 ||
        !width ||
        !height ||
        width > UINT16_MAX ||
        height > UINT16_MAX ||
        standardPitch > kMaxScanoutPitch ||
        !entry.width ||
        !entry.height ||
        entry.width > UINT16_MAX ||
        entry.height > UINT16_MAX ||
        (!depth && entry.strideBytes < entry.width * pixelBytes))
        return kIOReturnBadArgument;

    if (sink.internal) {
        IOLockUnlock(_fbLock);
        const auto route = NVRMOpenRegistry::nvkmsPanelRoute(_adapter, sink.display);
        IOLockLock(_fbLock);
        if (route != MUX_STATE_DISCRETE)
            return change == HeadChange::Power && route == MUX_STATE_INTEGRATED ? kIOReturnNoDevice : kIOReturnNotReady;
    }
    const bool hdr = hdrEnabled(entry);
    const auto color = negotiateOutput(_fbLock, _output, dev, sink.display, entry.kapiMode.timings, hdr);
    if (_dpmsOff || !matchesDisplay(_adapter, _headIndex, sink.display))
        return kIOReturnNotReady;
    if (!color.valid) {
#ifdef DEBUG
        NVRM_DBG("head[%u] output preflight failed %ux%u clock=%u hdr=%u",
                 _headIndex,
                 entry.width,
                 entry.height,
                 entry.kapiMode.timings.pixelClockHz,
                 hdr);
#endif
        return kIOReturnUnsupportedMode;
    }

    NVScopedLock flipGuard(_adapter->displayFlipLock);
    if (!__atomic_load_n(&_adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE))
        return kIOReturnNotReady;
    auto &head = _adapter->heads[_headIndex];
    const auto &old = head.committed();
    // A previously writable, unmapped image needs fresh black storage on a format change.
    const bool reuseStorage = head.canReuseScanout(sink.display, width, height, depth) &&
                              old.scanout.capacityBytes >= frameBytes(entry, depth) &&
                              (old.backingDepth == depth || old.scanout.knownBlack || old.scanout.aperture.range);
    const bool formatChanged = !old.modeActive || color.format != old.colorFormat || color.limited != old.limitedRgb;
    const bool bpcChanged = !old.modeActive || color.bpc != old.colorBpc;
    const bool linkChanged = formatChanged || bpcChanged;
    const bool gpuOnly = head.cpuApertureOptional;
    if (reuseStorage && !old.scanout.aperture.range && !gpuOnly) {
        const auto rc = attachAperture(dev, flipGuard);
        if (rc != kIOReturnSuccess) {
            td.apertureFailed = rc == kIOReturnNoResources;
            return rc;
        }
    }
    if (reuseStorage && !old.scanout.view(depth)) {
        head.preparingScanout = true;
        flipGuard.unlock();
        IOLockUnlock(_fbLock);
        auto *view = createPitchView(
            _adapter->nvkmsKapiTable, dev, old.scanout.memory, scanoutFormat(depth), width, height, old.scanoutPitch);
        IOLockLock(_fbLock);
        flipGuard.lock();
        head.preparingScanout = false;
        if (!view)
            return kIOReturnNoResources;
        if (!__atomic_load_n(&_adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
            td.dev = devRef.detach();
            td.scanout.views[depth == 1] = view;
            return kIOReturnNotReady;
        }
        head.cacheScanoutView(depth, view);
    }
    auto transition = planTransition(head, sink.display, entry, depth, change, reuseStorage, linkChanged);
    if (color.format == NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN && transition != Transition::NoOp) {
        flipGuard.unlock();
        const bool valid = !hdr && validateSdr(_fbLock, _adapter->nvkmsKapiTable, dev, sink.display, entry.kapiMode);
        if (_dpmsOff || !matchesDisplay(_adapter, _headIndex, sink.display))
            return kIOReturnNotReady;
        if (!valid)
            return kIOReturnUnsupportedMode;
        flipGuard.lock();
        if (!__atomic_load_n(&_adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE))
            return kIOReturnNotReady;
        transition = planTransition(head, sink.display, entry, depth, change, reuseStorage, linkChanged);
    }
    const bool colorOnly = transition == Transition::ColorUpdate;
    if (colorOnly && (!reuseStorage ||
                      head.flip.busy() ||
                      head.hasPendingAux() ||
                      (head.activeLayers() & ~(1U << NVKMS_KAPI_LAYER_PRIMARY_IDX)))) {
        return kIOReturnBusy;
    }
    if (transition == Transition::NoOp) {
        const auto previous = head.vrrMaxStretch();
        head.setModeVrr(entry.vrrMaxStretch);
        if (head.vrrPending()) {
            const auto rc = NVRMOpenRegistry::nvkmsCommitAuxLocked(_adapter, _headIndex, dev);
            if (rc != kIOReturnSuccess) {
                head.setModeVrr(previous);
                return rc;
            }
        }
        if (reuseStorage) {
            head.selectScanoutDepth(depth);
        }
        acceptSelection();
        if (!_linkReadbackValid && head.drives(sink.display)) {
            flipGuard.unlock();
            refreshLinkColor(sink.display);
        }
        return kIOReturnSuccess;
    }
    uint32_t pitch = 0;
    if (!reuseStorage) {
        td.dev = devRef.detach();
        head.preparingScanout = true;
        if (!gpuOnly &&
            !old.scanout.memory &&
            ownsBootConsole() &&
            !entry.compositorBacked() &&
            depth == 0 &&
            (NVRMOpenRegistry::getNvkmsBootDisplays(dev) & sink.display))
            pitch = bootConsolePitch(entry.width, entry.height);
        const auto needed = gpuOnly ? 0 : scanoutCapacity(width, height, pixelBytes, frameBytes(entry, depth));
        head.pendingApertureBytes = pitch ? 0 : needed;
        // Refresh serialization pins the catalog, selection and storage while both display gates are open.
        flipGuard.unlock();
        IOLockUnlock(_fbLock);
        NVRMOpenRegistry::drainScanoutBackings(_adapter, dev);
        IOReturn prepared = kIOReturnSuccess;
        if (pitch) {
            auto *boot = _boot ? _boot : borrowBootConsole(_adapter, dev);
            if (!boot || prepareScanout(_adapter, dev, entry, depth, pitch, boot, false, td) != kIOReturnSuccess) {
                td.scanout.release(_adapter, dev);
                memset(&td.scanout, 0, sizeof(td.scanout));
                pitch = 0;
                flipGuard.lock();
                head.pendingApertureBytes = needed;
                flipGuard.unlock();
            }
            if (boot && boot != _boot) {
                boot->range->release();
                if (!pitch)
                    NVRMOpenRegistry::drainScanoutBackings(_adapter, dev);
            }
        }
        if (!pitch) {
            pitch = standardPitch;
            prepared = prepareScanout(_adapter, dev, entry, depth, pitch, nullptr, gpuOnly, td);
        }
        IOLockLock(_fbLock);
        flipGuard.lock();
        head.pendingApertureBytes = 0;
        head.preparingScanout = false;
        if (prepared != kIOReturnSuccess) {
#ifdef DEBUG
            if (td.apertureFailed)
                NVRMOpenRegistry::logBar1Locked(
                    _adapter, NVRMOpenRegistry::Bar1Owner::Scanout, td.scanout.capacityBytes, true);
#endif
            return prepared;
        }
        if (!__atomic_load_n(&_adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE))
            return kIOReturnNotReady;
    }

    const bool keepPrimary = colorOnly || transition == Transition::RetimeKeepPrimary;
    if (_gammaDirty && transition == Transition::FullModeset) {
        head.preparingScanout = true;
        const bool ready = NVRMOpenRegistry::nvkmsPrepareLutsLocked(_adapter, dev, _headIndex, true, false, _fbLock);
        head.preparingScanout = false;
        if (!ready)
            return kIOReturnNoResources;
    }
    NVRMDisplayFlipScratch *scratch = _adapter->displayFlipScratch;
    memset(scratch, 0, sizeof(*scratch));

    // The first commit claims every head, with zero displays on all peers.
    scratch->cfg.headsMask = _adapter->firstModesetCommitted ? (1U << _headIndex) : (1U << _adapter->numHwHeads) - 1U;

    struct NvKmsKapiHeadRequestedConfig &hc = scratch->cfg.headRequestedConfig[_headIndex];
    // KmsSetMode loads every CSC11 matrix, including unchanged layers.
    initHeadLayerCscDefaults(hc, transition == Transition::FullModeset ? nullptr : &head);
    hc.modeSetConfig.bActive = NV_TRUE;
    hc.modeSetConfig.numDisplays = 1;
    hc.modeSetConfig.displays[0] = sink.display;
    hc.modeSetConfig.mode = colorOnly ? head.committed().activeMode : entry.kapiMode;
    hc.modeSetConfig.olutFpNormScale = NVKMS_OLUT_FP_NORM_SCALE_DEFAULT;
    hc.modeSetConfig.colorFormat = color.format;
    hc.modeSetConfig.colorBpc = color.bpc;
    hc.modeSetConfig.colorimetry = color.colorimetry == kIOColorimetryBT2100  ? NVKMS_OUTPUT_COLORIMETRY_BT2100
                                   : color.colorimetry == kIOColorimetryBT709 ? NVKMS_OUTPUT_COLORIMETRY_BT709
                                   : color.colorimetry == kIOColorimetryBT601 ? NVKMS_OUTPUT_COLORIMETRY_BT601
                                                                              : NVKMS_OUTPUT_COLORIMETRY_DEFAULT;
    hc.flags.colorFormatChanged = formatChanged;
    hc.flags.colorBpcChanged = bpcChanged;
    size_t clearBytes = 0;
    if (!keepPrimary) {
        if (reuseStorage && !depthSwitchClearSize(old, depth, clearBytes)) {
            return kIOReturnBadArgument;
        }
        configureScanoutPrimary(hc, entry, depth, (reuseStorage ? old.scanout : td.scanout).view(depth));
    }
    const auto rc = applyHeadUpdate(dev, entry, transition, color.limited, reuseStorage && !old.modeActive);
    if (rc != kIOReturnSuccess) {
        return rc;
    }
    if (_boot) {
        _boot->range->release();
        _boot = nullptr;
    }
    _adapter->firstModesetCommitted = true;
    const bool handoff = !__atomic_exchange_n(&_adapter->consoleDisabled, true, __ATOMIC_ACQ_REL);
    head.setModeVrr(entry.vrrMaxStretch);
    head.acceptMode(hc, entry.scanoutWidth(), entry.scanoutHeight(), depth, td, pitch, keepPrimary, color.limited);
    acceptSelection();
    // Readers can enter while the framebuffer gate is dropped for clearing or console handoff.
    _linkReadbackValid = false;
    _digitalSignal = NvKmsDpyAttributeDigitalSignalValue {};
    _pixelEncoding = color.bpc ? choiceEncoding(color) : kIOPixelEncodingNotSupported;
    _colorBpc = color.bpc;
    _limitedRange = color.limited;
    const bool queryVrr = hc.flags.modeChanged && head.vrrSupported();
    if (hc.flags.modeChanged)
        head.vrrMinHz = 0;
    else
        head.flip.accept(1U << NVKMS_KAPI_LAYER_PRIMARY_IDX);
#ifdef DEBUG
    if (hc.flags.modeChanged)
        NVRMOpenRegistry::logBar1Locked(
            _adapter, NVRMOpenRegistry::Bar1Owner::Scanout, head.committed().scanout.capacityBytes, false);
#endif
    td.syncRouting = hc.flags.modeChanged;
    td.restorePanel = hc.flags.modeChanged;
    if (clearBytes) {
        // Finish consuming shared scratch before opening the gates. Reject flips until the accepted depth is black.
        head.clearing = true;
        flipGuard.unlock();
        IOLockUnlock(_fbLock);
        memset(old.scanout.aperture.cpu, 0, clearBytes);
        __asm__ volatile("sfence" ::: "memory");
        IOLockLock(_fbLock);
        flipGuard.lock();
        head.clearing = false;
    }
    flipGuard.unlock();
    if (handoff || queryVrr) {
        IOLockUnlock(_fbLock);
        if (handoff)
            releaseConsoleWindow(_adapter, dev);
        int64_t minimum = 0;
        const bool queried =
            queryVrr && NVRMOpenRegistry::nvkmsQueryDpyAttribute(
                            _adapter, sink.display, NV_KMS_DPY_ATTRIBUTE_VRR_MIN_REFRESH_RATE, &minimum);
        IOLockLock(_fbLock);
        if (queried && minimum > 0 && minimum <= UINT32_MAX) {
            flipGuard.lock();
            head.vrrMinHz = static_cast<uint32_t>(minimum);
            flipGuard.unlock();
        }
    }
    refreshLinkColor(sink.display);
    return kIOReturnSuccess;
}

void NVDisplayHeadController::refreshLinkColor(NvKmsKapiDisplay display) {
    IOLockUnlock(_fbLock);
    const auto state = NVRMOpenRegistry::nvkmsReadLinkState(_adapter, display);
    IOLockLock(_fbLock);
#ifdef DEBUG
    if (NVRMOpenRegistry::gDebugLogging) {
        NVScopedLock guard(_adapter->displayFlipLock);
        NVRM_DBG("head[%u] display=%x readback valid=%u format=%u bpc=%u range=%u digitalSignal=%u hdr=%u",
                 _headIndex,
                 display,
                 state.valid,
                 state.format,
                 state.bpc,
                 state.range,
                 state.digitalSignal,
                 _adapter->heads[_headIndex].committed().hdrEnabled);
    }
#endif
    _linkReadbackValid = state.valid;
    if (!state.valid)
        return;

    switch (state.format) {
    case NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_FORMAT_RGB:
        _pixelEncoding = kIOPixelEncodingRGB444;
        break;
    case NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_FORMAT_YCbCr422:
        _pixelEncoding = kIOPixelEncodingYCbCr422;
        break;
    case NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_FORMAT_YCbCr444:
        _pixelEncoding = kIOPixelEncodingYCbCr444;
        break;
    case NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_FORMAT_YCbCr420:
        _pixelEncoding = kIOPixelEncodingYCbCr420;
        break;
    }
    _colorBpc = state.bpc;
    _limitedRange = state.range == NV_KMS_DPY_ATTRIBUTE_COLOR_RANGE_LIMITED;
    _digitalSignal = state.digitalSignal;
}

void NVDisplayHeadController::describeOutput(NvKmsKapiDisplay display,
                                             const NVDisplayModeEntry &mode,
                                             uint16_t &encoding,
                                             uint32_t &bpc) const {
    if (_linkReadbackValid && current() && current()->hdr10 == mode.hdr10 && sameSignal(*current(), mode)) {
        NVScopedLock flip(_adapter->displayFlipLock);
        if (_adapter->heads[_headIndex].drives(display)) {
            encoding = _pixelEncoding;
            bpc = _colorBpc;
            return;
        }
    }

    encoding = kIOPixelEncodingNotSupported;
    bpc = 0;
    if (mode.needs420) {
        auto policy = _output;
        policy.request(kConnectionColorMode, NVDisplayOutput::Auto);
        if (!mode.hdr10 && policy.samePolicy(_output)) {
            encoding = kIOPixelEncodingYCbCr420;
            bpc = 8U;
        }
        return;
    }
    const auto color = _output.choose(nullptr, 0, mode.kapiMode.timings, hdrEnabled(mode));
    if (color.valid && color.bpc) {
        encoding = choiceEncoding(color);
        bpc = color.bpc;
    }
}

bool NVDisplayHeadController::uploadCachedOlut(decltype(NvKmsKapiHeadModeSetConfig::olut) &lut) {
    NVRMDisplayLutUpdate gamma {};
    const auto &table = _gammaCache[_gammaSlot];
    gamma.red = table.samples[0];
    gamma.green = table.samples[1];
    gamma.blue = table.samples[2];
    gamma.entryCount = table.count;
    gamma.bitWidth = 16U;
    gamma.enabled = 1U;
    if (!NVRMOpenRegistry::nvkmsUploadLutSurface(
            _adapter, _headIndex, true, gamma, &lut.lutSurface, &lut.vssSegments, &lut.lutEntries)) {
        return false;
    }
    lut.enabled = NV_TRUE;
    return true;
}

IOReturn NVDisplayHeadController::commitOlutUpdate() {
    if (_adapter == nullptr || _headIndex >= _adapter->numHwHeads || _adapter->displayFlipScratch == nullptr) {
        return kIOReturnSuccess;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        return kIOReturnSuccess;
    }
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    if (!__atomic_load_n(&_adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnSuccess;
    }
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    if (!head.hasActiveSink() || head.pipeOwnsOlut()) {
        return kIOReturnSuccess;
    }
    if (!NVRMOpenRegistry::nvkmsPrepareLutsLocked(_adapter, dev, _headIndex, true, false, _fbLock))
        return kIOReturnNoResources;
    if (!head.hasActiveSink() || head.pipeOwnsOlut())
        return kIOReturnSuccess;
    decltype(NvKmsKapiHeadModeSetConfig::olut) lut {};
    if (!uploadCachedOlut(lut)) {
        return kIOReturnUnsupported;
    }
    const auto previous = head.pendingOlut;
    head.pendingOlut = lut;
    const auto rc = NVRMOpenRegistry::nvkmsCommitAuxLocked(_adapter, _headIndex, dev);
    if (rc == kIOReturnSuccess) {
        _gammaDirty = false;
    } else {
        head.pendingOlut = previous;
    }
    return rc;
}

IOReturn NVDisplayHeadController::selectMode(NVDisplaySink sink,
                                             const NVDisplayModeCatalog &catalog,
                                             IODisplayModeID displayMode,
                                             IOIndex depth,
                                             NVHeadTeardownHandles &td) {
    if (depth < 0 || depth > catalog.maxDepthIndex() || displayMode == 0 || displayMode == -1) {
        return kIOReturnBadArgument;
    }
    if (displayMode == NVDisplayModeCatalog::kOfflineModeId) {
        if (!current()) {
            NVScopedLock guard(_adapter->displayFlipLock);
            if (!_adapter->heads[_headIndex].committed().modeActive) {
                return kIOReturnSuccess;
            }
        }
        if (!disable(td)) {
            return kIOReturnIOError;
        }
        _detailed = false;
        _selected.mode.modeId = NVDisplayModeCatalog::kOfflineModeId;
        _depth = 0;
        if (!_output.caps().hdrDepths)
            _hdr = HdrState {};
        return kIOReturnSuccess;
    }
    const auto ref = resolve(catalog, displayMode);
    if (!ref.mode) {
        return kIOReturnBadArgument;
    }
    return reconcile(sink, *ref.mode, depth, td, HeadChange::Mode, ref.timing);
}

IOReturn NVDisplayHeadController::replay(NVDisplaySink sink, NVHeadTeardownHandles &td) {
    const auto *mode = current();
    return sink.display && mode ? reconcile(sink, *mode, _depth, td) : kIOReturnSuccess;
}

bool NVDisplayHeadController::deferReplay(bool connected) {
    // Admit the next hotplug even when wake could not allocate or resolve a snapshot.
    _dpmsOff = false;
    if (!connected || !current())
        return false;
    NVScopedLock guard(_adapter->displayFlipLock);
    _adapter->heads[_headIndex].replayFailed = true;
    return true;
}

IOReturn NVDisplayHeadController::applyDpms(NVDisplaySink sink, bool dpmsOff, NVHeadTeardownHandles &td) {
    const bool previous = _dpmsOff;
    _dpmsOff = dpmsOff;
    const auto *mode = current();
    const auto rc = sink.display && mode ? reconcile(sink, *mode, _depth, td, HeadChange::Power) : kIOReturnSuccess;
    if (dpmsOff && rc != kIOReturnSuccess) {
        _dpmsOff = previous;
        return rc;
    }
    // A blank request supersedes the previous wake, even if the head is already blank.
    NVScopedLock guard(_adapter->displayFlipLock);
    _adapter->heads[_headIndex].replayFailed = !dpmsOff && rc != kIOReturnSuccess;
    return rc;
}

IOReturn NVDisplayHeadController::applyHdr(NVDisplaySink sink, const IOFBHDRMetaData *hdr, NVHeadTeardownHandles &td) {
    if (hdr && !_output.caps().hdrDepths) {
        return kIOReturnUnsupported;
    }
    NvKmsHDRStaticMetadata metadata {};
    if (hdr) {
        metadata.displayPrimaries[0].x = hdr->v1.displayPrimary_X0;
        metadata.displayPrimaries[0].y = hdr->v1.displayPrimary_Y0;
        metadata.displayPrimaries[1].x = hdr->v1.displayPrimary_X1;
        metadata.displayPrimaries[1].y = hdr->v1.displayPrimary_Y1;
        metadata.displayPrimaries[2].x = hdr->v1.displayPrimary_X2;
        metadata.displayPrimaries[2].y = hdr->v1.displayPrimary_Y2;
        metadata.whitePoint.x = hdr->v1.displayPrimary_X;
        metadata.whitePoint.y = hdr->v1.displayPrimary_Y;
        metadata.maxDisplayMasteringLuminance = hdr->v1.desiredLuminance_Max;
        metadata.minDisplayMasteringLuminance = hdr->v1.desiredLuminance_Min;
        metadata.maxCLL = hdr->v1.desiredLightLevel_Max;
        metadata.maxFALL = hdr->v1.desiredLightLevel_Avg;
    }

    const auto previous = _hdr;
    _hdr = HdrState {hdr != nullptr, metadata};
    const auto *mode = current();
    if (!mode || !sink.display) {
        return kIOReturnSuccess;
    }
    const IOReturn rc = reconcile(sink, *mode, _depth, td, HeadChange::Color);
    if (rc != kIOReturnSuccess) {
        _hdr = previous;
    }
    return rc;
}

bool NVDisplayHeadController::activeScanoutLocked(NvKmsKapiDisplay display, IODeviceMemory *&range) const {
    const auto *mode = current();
    range = nullptr;
    if (!mode)
        return false;
    if (!mode->hasKapiMode) {
        if (_depth || !online(false) || _boot->range->getLength() < frameBytes(*mode, _depth))
            return false;
        range = _boot->range;
        return true;
    }
    if (!display || _headIndex >= _adapter->numHwHeads)
        return false;
    const auto &head = _adapter->heads[_headIndex];
    if (!head.hasScanout(display, mode->scanoutWidth(), mode->scanoutHeight(), _depth))
        return false;
    const auto &scanout = head.committed().scanout;
    if (scanout.aperture.range && scanout.aperture.range->getLength() >= frameBytes(*mode, _depth))
        range = scanout.aperture.range;
    return true;
}

bool NVDisplayHeadController::hasActiveScanout(NvKmsKapiDisplay display, bool requireAperture) const {
    NVScopedLock guard(_adapter->displayFlipLock);
    IODeviceMemory *range;
    const bool active = activeScanoutLocked(display, range);
    return active && (!requireAperture || range);
}

IODeviceMemory *NVDisplayHeadController::copyActiveAperture(NvKmsKapiDisplay display) const {
    NVScopedLock guard(_adapter->displayFlipLock);
    IODeviceMemory *range;
    if (!activeScanoutLocked(display, range))
        return nullptr;
    if (range)
        range->retain();
    return range;
}

IOReturn NVDisplayHeadController::ensureAperture(NvKmsKapiDisplay display, NvKmsKapiDevice *dev, NVScopedLock &guard) {
    auto &head = _adapter->heads[_headIndex];
    IODeviceMemory *range;
    if (!activeScanoutLocked(display, range) || range)
        return kIOReturnSuccess;
    if (!dev || __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE))
        return kIOReturnNotReady;
    const auto &scanout = head.committed().scanout;
    if (scanout.aperture.range || scanout.capacityBytes < frameBytes(*current(), _depth))
        return kIOReturnNoResources;
    return attachAperture(dev, guard);
}

IOReturn NVDisplayHeadController::attachAperture(NvKmsKapiDevice *dev, NVScopedLock &guard) {
    auto &head = _adapter->heads[_headIndex];
    const auto &scanout = head.committed().scanout;
    head.preparingScanout = true;
    head.pendingApertureBytes = scanout.capacityBytes;
    guard.unlock();
    IOLockUnlock(_fbLock);
    NVRMOpenRegistry::drainScanoutBackings(_adapter, dev);
    auto *entry = mapAperture(_adapter, dev, scanout);
    IOLockLock(_fbLock);
    guard.lock();
    head.pendingApertureBytes = 0;
    head.preparingScanout = false;
    const bool ready = __atomic_load_n(&_adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) &&
                       !__atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE);
    if (entry && ready)
        head.setAperture({entry->range, entry->cpu});
    else if (entry)
        entry->range->release();
#ifdef DEBUG
    NVRMOpenRegistry::logBar1Locked(_adapter, NVRMOpenRegistry::Bar1Owner::Handback, scanout.capacityBytes, !entry);
#endif
    if (!ready)
        return kIOReturnNotReady;
    return entry ? kIOReturnSuccess : kIOReturnNoResources;
}

IOReturn NVDisplayHeadController::setWsaaState(NvKmsKapiDisplay display, uint32_t state) {
    NVNvkmsDeviceRef dev(_adapter);
    NVScopedLock guard(_adapter->displayFlipLock);
    switch (state & kIOWSAA_StateMask) {
    case kIOWSAA_From_Accelerated:
    case kIOWSAA_Unaccelerated: {
        const auto rc = ensureAperture(display, dev.get(), guard);
        if (rc != kIOReturnSuccess)
            return rc;
        break;
    }
    case kIOWSAA_Accelerated:
    case kIOWSAA_To_Accelerated:
        if (__atomic_load_n(&_adapter->displayOnly, __ATOMIC_ACQUIRE))
            return kIOReturnUnsupported;
        break;
    case kIOWSAA_Sleep:
        break;
    default:
        return kIOReturnUnsupported;
    }
    _wsaaState = state;
    // Sleep changes dispatch state without transferring ownership to a CPU consumer.
    if ((state & kIOWSAA_StateMask) != kIOWSAA_Sleep)
        _adapter->heads[_headIndex].cpuApertureOptional = wsaaAccelerated();
    if (wsaaAccelerated() && dev.get()) {
        guard.unlock();
        IOLockUnlock(_fbLock);
        NVRMOpenRegistry::reclaimScanoutApertures(_adapter, dev.get());
        IOLockLock(_fbLock);
    }
    return kIOReturnSuccess;
}

bool NVDisplayHeadController::hasAcceleratorBacking(NvKmsKapiDisplay display) const {
    return _offlineRange || hasActiveScanout(display, true);
}

IODeviceMemory *NVDisplayHeadController::copyVRAMRange(NvKmsKapiDisplay display) {
    NVNvkmsDeviceRef dev(_adapter);
    NVScopedLock guard(_adapter->displayFlipLock);
    if (ensureAperture(display, dev.get(), guard) != kIOReturnSuccess)
        return nullptr;
    IODeviceMemory *range;
    if (!activeScanoutLocked(display, range) && !current() && !_adapter->heads[_headIndex].committed().scanout.memory)
        range = _offlineRange;
    if (range)
        range->retain();
    return range;
}

void NVDisplayHeadController::applyScanoutPitch(NvKmsKapiDisplay display,
                                                const NVDisplayModeEntry &mode,
                                                IOIndex depth,
                                                IOPixelInformation &info) const {
    NVScopedLock guard(_adapter->displayFlipLock);
    const auto &head = _adapter->heads[_headIndex];
    if (!mode.compositorBacked() && head.canReuseScanout(display, mode.width, mode.height, depth)) {
        info.bytesPerRow = head.committed().scanoutPitch;
    }
}

bool NVDisplayHeadController::isVrrSupported() const {
    NVScopedLock guard(_adapter->displayFlipLock);
    return _adapter->heads[_headIndex].vrrSupported();
}

bool NVDisplayHeadController::disableAcceleration() {
    auto caps = _output.caps();
    caps.vrr = NVRMVrrRange {};
    caps.hdrDepths = 0;
    _output.update(caps);
    _hdr = HdrState {};
    NVScopedLock guard(_adapter->displayFlipLock);
    auto &head = _adapter->heads[_headIndex];
    head.setVrrSupported(false, false);
    const bool reconcile = head.cpuApertureOptional || head.vrrPending();
    // Require a CPU aperture on the replacement scanout, not on the outgoing accelerated mode.
    head.cpuApertureOptional = false;
    _wsaaState = kIOWSAA_Unaccelerated;
    return reconcile;
}

void NVDisplayHeadController::setVrrSupported(bool supported, bool newSink) {
    NVScopedLock guard(_adapter->displayFlipLock);
    _adapter->heads[_headIndex].setVrrSupported(supported, newSink);
}

IOReturn NVDisplayHeadController::setVrrRequested(bool requested) {
    NVNvkmsDeviceRef dev(_adapter);
    NVScopedLock guard(_adapter->displayFlipLock);
    auto &head = _adapter->heads[_headIndex];
    if (requested && !head.vrrSupported()) {
        return kIOReturnUnsupported;
    }
    const bool previous = head.vrrAttribute();
    head.requestVrr(requested);
    if (!head.vrrPending() || !head.hasActiveSink()) {
        return kIOReturnSuccess;
    }
    if (!dev.get() ||
        !__atomic_load_n(&_adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        head.requestVrr(previous);
        return kIOReturnNotReady;
    }
    const auto rc = NVRMOpenRegistry::nvkmsCommitAuxLocked(_adapter, _headIndex, dev.get());
    if (rc != kIOReturnSuccess) {
        head.requestVrr(previous);
    }
    return rc;
}

NVDisplayLinkState NVDisplayHeadController::copyLinkState(NvKmsKapiDisplay display) const {
    NVDisplayLinkState link {};
    link.display = display;
    link.online = online(display != 0);
    link.modeId = link.online ? modeId() : -1;
    link.depths = _output.depths();
    const auto *mode = current();
    if (!link.online || !mode || !_adapter || _headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return link;
    }
    if (usesFirmware()) {
        link.active = !_dpmsOff;
        return link;
    }
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    const auto &head = _adapter->heads[_headIndex];
    link.active = head.drives(display);
    link.hdrEnabled = link.active && head.committed().hdrEnabled;
    if (link.active) {
        link.colorBpc = _colorBpc;
        link.encoding = _pixelEncoding;
    }
    link.linkReadbackValid = link.active && _linkReadbackValid;
    if (link.linkReadbackValid)
        link.digitalSignal = _digitalSignal;
    if (link.active && _detailed && mode->vrrMaxStretch && head.vrrSupported()) {
        const auto &timing = _selected.timing;
        link.verticalBlankingExtension = timing.verticalBlankingExtension;
        const auto vbe = static_cast<uint16_t>(timing.verticalBlankingExtension);
        link.vrrMaxStretch = mode->vrrMaxStretch;
        link.vrrMaxShrink = timing.__reservedB[1] ? timing.__reservedB[1] : vbe;
    }
    link.timings = link.active ? head.committed().activeMode.timings : mode->kapiMode.timings;
    return link;
}

IOReturn NVDisplayHeadController::setGamma(UInt32 channelCount, UInt32 dataCount, UInt32 dataWidth, const void *data) {
    if (!data ||
        !dataCount ||
        dataCount > kMaxGammaEntries ||
        (channelCount != 1 && channelCount != 3) ||
        !dataWidth ||
        dataWidth > 16) {
        return kIOReturnBadArgument;
    }
    const uint32_t maxRaw = (1U << dataWidth) - 1U;
    const auto *bytes = static_cast<const uint8_t *>(data);
    auto &next = _gammaCache[_gammaSlot ^ 1U];
    for (unsigned c = 0; c < 3; ++c) {
        auto *dst = next.samples[c];
        const uint32_t offset = channelCount == 1 ? 0 : c * dataCount;
        for (uint32_t i = 0; i < dataCount; ++i) {
            uint16_t sample = 0;
            if (dataWidth <= 8) {
                sample = bytes[offset + i];
            } else {
                memcpy(&sample, bytes + 2 * (offset + i), sizeof(sample));
            }
            const uint32_t raw = sample > maxRaw ? maxRaw : sample;
            dst[i] = static_cast<uint16_t>((raw * 65535U + (maxRaw >> 1)) / maxRaw);
        }
    }
    next.count = dataCount;
    const bool wasDirty = _gammaDirty;
    _gammaSlot ^= 1U;
    _gammaDirty = true;
    const auto rc = commitOlutUpdate();
    if (rc != kIOReturnSuccess) {
        _gammaSlot ^= 1U;
        _gammaDirty = wasDirty;
    }
    return rc;
}

static inline NvS16 clampToS16(int64_t v) {
    if (v < -32768) {
        return -32768;
    }
    if (v > 32767) {
        return 32767;
    }
    return static_cast<NvS16>(v);
}

uint32_t NVDisplayHeadController::cursorDimension() const {
    if (_adapter == nullptr ||
        _headIndex >= _adapter->numHwHeads ||
        !__atomic_load_n(&_adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) ||
        _adapter->nvkmsKapiDevice == nullptr ||
        _adapter->nvkmsResInfo == nullptr) {
        return 0;
    }
    return cursorWidth(*_adapter->nvkmsResInfo);
}

uint8_t *NVDisplayHeadController::cursorStaging() {
    if (!_cursorStaging) {
        _cursorStaging = static_cast<uint8_t *>(IOMalloc(kCursorBytes));
    }
    return _cursorStaging;
}

IOReturn NVDisplayHeadController::commitCursor(NvKmsKapiDevice *dev, const NVRMHeadDisplayState::Cursor &next) {
    auto &requested = _adapter->heads[_headIndex].requestedCursor;
    const auto previous = requested;
    requested = next;
    const auto rc = NVRMOpenRegistry::nvkmsCommitAuxLocked(_adapter, _headIndex, dev);
    if (rc != kIOReturnSuccess) {
        requested = previous;
    }
    return rc;
}

IOReturn NVDisplayHeadController::setCursorImage(
    uint32_t cursorDim, uint32_t srcW, uint32_t srcH, uint16_t hotX, uint16_t hotY) {
    if (!srcW || srcW > cursorDim || !srcH || srcH > cursorDim) {
        return kIOReturnBadArgument;
    }
    const uint32_t pitchBytes = alignPitch256(cursorDim, 4U);
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        return kIOReturnUnsupported;
    }

    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    if (!_adapter->displayFlipScratch ||
        !__atomic_load_n(&_adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }
    const uint32_t nextSlot = head.nextCursorSlot(os_get_monotonic_time_ns());
    if (nextSlot == NVRMHeadDisplayState::kCursorSlots) {
        return kIOReturnBusy;
    }
    if (!head.cursorSurf[nextSlot]) {
        flipGuard.unlock();
        IOLockUnlock(_fbLock);
        NVRMOpenRegistry::drainScanoutBackings(_adapter, dev);
        MappedPitchView image {};
        const bool mapped =
            image.allocate(_adapter, dev, NvKmsSurfaceMemoryFormatA8R8G8B8, cursorDim, cursorDim, pitchBytes);
        IOLockLock(_fbLock);
        flipGuard.lock();
        const bool ready = __atomic_load_n(&_adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) &&
                           !__atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE);
#ifdef DEBUG
        if (image.surface)
            NVRMOpenRegistry::logBar1Locked(
                _adapter, NVRMOpenRegistry::Bar1Owner::Cursor, static_cast<uint64_t>(pitchBytes) * cursorDim, !mapped);
#endif
        if (!mapped ||
            !ready ||
            head.cursorSurf[nextSlot] ||
            head.nextCursorSlot(os_get_monotonic_time_ns()) != nextSlot) {
            flipGuard.unlock();
            IOLockUnlock(_fbLock);
            const auto error = !ready          ? kIOReturnNotReady
                               : !image.memory ? kIOReturnNoMemory
                               : mapped        ? kIOReturnBusy
                                               : kIOReturnNoResources;
            image.release(_adapter->nvkmsKapiTable, dev);
            IOLockLock(_fbLock);
            return error;
        }
        head.cursorMem[nextSlot] = image.memory;
        head.cursorSurf[nextSlot] = image.surface;
        head.cursorCpu[nextSlot] = image.cpu;
    }

    auto *dst = static_cast<uint8_t *>(head.cursorCpu[nextSlot]);
    memset(dst, 0, static_cast<size_t>(pitchBytes) * cursorDim);
    const auto rotation = current() ? current()->rotation : 0U;
    for (uint32_t y = 0; y < srcH; ++y) {
        const auto *row = _cursorStaging + static_cast<size_t>(y) * srcW * 4U;
        if (!rotation) {
            memcpy(dst + static_cast<size_t>(y) * pitchBytes, row, srcW * 4U);
            continue;
        }
        for (uint32_t x = 0; x < srcW; ++x) {
            const auto u = rotation & kIOScaleInvertX ? cursorDim - x - 1U : x;
            const auto v = rotation & kIOScaleInvertY ? cursorDim - y - 1U : y;
            const auto offset = rotation & kIOScaleSwapAxes ? u * pitchBytes + v * 4U : v * pitchBytes + u * 4U;
            memcpy(dst + offset, row + x * 4U, 4U);
        }
    }
    __asm__ __volatile__("sfence" ::: "memory");
    auto next = head.requestedCursor;
    next.slot = nextSlot;
    next.hotX = hotX;
    next.hotY = hotY;
    next.valid = true;
    return commitCursor(dev, next);
}

IOReturn NVDisplayHeadController::setCursorState(SInt32 x, SInt32 y, bool visible) {
    if (!_adapter || _headIndex >= _adapter->numHwHeads || !_adapter->displayFlipScratch) {
        return kIOReturnUnsupported;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    if (!devRef.get() ||
        !__atomic_load_n(&_adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }
    auto next = _adapter->heads[_headIndex].requestedCursor;
    int64_t u = x, v = y;
    if (const auto *mode = current(); mode && mode->compositorBacked() && mode->width > 0U && mode->height > 0U) {
        // IOFramebuffer supplies the image origin. Invert the whole padded cursor before swapping axes.
        const auto dim = cursorDimension();
        const bool swap = mode->rotation & kIOScaleSwapAxes;
        const auto width = swap ? mode->scanoutHeight() : mode->scanoutWidth();
        const auto height = swap ? mode->scanoutWidth() : mode->scanoutHeight();
        u = (u + next.hotX) * width / mode->width - next.hotX;
        v = (v + next.hotY) * height / mode->height - next.hotY;
        if (mode->rotation & kIOScaleInvertX) {
            u = static_cast<int64_t>(width) - u - dim;
        }
        if (mode->rotation & kIOScaleInvertY) {
            v = static_cast<int64_t>(height) - v - dim;
        }
        if (swap) {
            const auto tmp = u;
            u = v;
            v = tmp;
        }
    }
    next.x = clampToS16(u);
    next.y = clampToS16(v);
    next.visible = visible;
    return commitCursor(devRef.get(), next);
}
