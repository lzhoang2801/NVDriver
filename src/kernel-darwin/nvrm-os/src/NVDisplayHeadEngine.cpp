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

struct NVFramebufferMapping {
    NVFramebufferMapping *next;
    IODeviceMemory *range;
    struct NvKmsKapiMemory *memory;
    void *cpu;
    NVRMMemoryHandle *offline;
};

#ifdef DEBUG
uint32_t NVRMOpenRegistry::retiredScanoutsLocked(NVRMOpenAdapter *adapter) {
    NVScopedLock guard(getKernelMapLock());
    uint32_t retired = 0;
    for (auto *entry = adapter->scanoutBackings; entry; entry = entry->next) {
        if (entry->offline)
            continue;
        bool active = false;
        for (const auto &head : adapter->heads)
            active |= head.committed().scanout.range == entry->range;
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
                                                      NVRMMemoryHandle *offline) {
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
    range->retain();
    NVScopedLock guard(NVRMOpenRegistry::getKernelMapLock());
    entry->next = adapter->scanoutBackings;
    adapter->scanoutBackings = entry;
    return entry;
}

static void freeScanoutBacking(NVRMOpenAdapter *adapter, NvKmsKapiDevice *dev, NVFramebufferMapping *entry) {
    entry->range->release();
    if (entry->offline) {
        NVRMOpenRegistry::rmMemoryRelease(adapter, entry->offline);
    } else {
        const auto &kapi = adapter->nvkmsKapiTable;
        kapi.unmapMemory(dev, entry->memory, NVKMS_KAPI_MAPPING_TYPE_KERNEL, entry->cpu);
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
            if ((!entry->offline && !dev) || entry->range->getRetainCount() != 1) {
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
    return drained;
}

static bool depthSwitchClearSize(const NVRMHeadDisplayState::Committed &old, IOIndex depth, size_t &size) {
    if (old.backingDepth == depth) {
        return true;
    }
    const uint64_t bytes = static_cast<uint64_t>(old.scanoutPitch) * old.activeScanoutHeight;
    if (old.backingDepth > 1 ||
        depth > 1 ||
        !old.scanout.cpu ||
        !old.scanout.range ||
        !old.activeScanoutWidth ||
        !bytes ||
        old.activeScanoutWidth > old.scanoutPitch / sizeof(uint32_t) ||
        bytes > old.scanout.range->getLength()) {
        return false;
    }
    size = static_cast<size_t>(bytes);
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

uint32_t NVDisplayHeadController::bootConsolePitch(uint32_t width, uint32_t height) const {
    const auto *info = _adapter->nvkmsResInfo;
    if (!_bootRange ||
        !info ||
        _bootWidth != width ||
        _bootHeight != height ||
        (_bootPitch & 255U) ||
        (_bootPitch >> 6) > 8191U ||
        info->vtFbBaseAddress != _adapter->info.bar1PhysAddr ||
        info->vtFbBaseAddress != _bootRange->getPhysicalSegment(0, nullptr) ||
        info->vtFbSize != _bootRange->getLength()) {
        return 0;
    }
    return _bootPitch;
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

static __attribute__((noinline)) IOReturn allocMappedPitchSurface(NVRMOpenAdapter *adapter,
                                                                  NvKmsKapiDevice *dev,
                                                                  NvKmsSurfaceMemoryFormat format,
                                                                  uint32_t width,
                                                                  uint32_t height,
                                                                  uint32_t pitch,
                                                                  uint64_t surfSize,
                                                                  bool boot,
                                                                  NvKmsKapiMemory *&mem,
                                                                  NvKmsKapiSurface *&surf,
                                                                  void *&mapping) {
    const auto &kapi = adapter->nvkmsKapiTable;
    if (surfSize < static_cast<uint64_t>(pitch) * height) {
        return kIOReturnBadArgument;
    }
    NvU8 compressible = 0;
    struct NvKmsKapiAllocateMemoryParams memParams {};
    memParams.layout = NvKmsSurfaceMemoryLayoutPitch;
    memParams.type = NVKMS_KAPI_ALLOCATION_TYPE_SCANOUT;
    memParams.size = (surfSize + 4095ULL) & ~4095ULL;
    memParams.useVideoMemory = NV_TRUE;
    memParams.compressible = &compressible;

    struct NvKmsKapiMemory *newMem =
        boot ? NVRMOpenRegistry::nvkmsImportConsole(adapter, dev, surfSize) : kapi.allocateMemory(dev, &memParams);
    if (newMem == nullptr) {
        return kIOReturnNoMemory;
    }

    auto *newSurf = createPitchView(kapi, dev, newMem, format, width, height, pitch);
    void *cpu = nullptr;
    if (!newSurf || !kapi.mapMemory(dev, newMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, &cpu) || !cpu) {
        if (newSurf) {
            kapi.destroySurface(dev, newSurf);
        }
        kapi.freeMemory(dev, newMem);
        return kIOReturnNoResources;
    }
    mem = newMem;
    surf = newSurf;
    mapping = cpu;
    return kIOReturnSuccess;
}

static uint64_t apertureBytes(const NVDisplayModeEntry &mode, IOIndex depth) {
    return static_cast<uint64_t>(alignPitch256(mode.width, depth == 2 ? 8U : 4U)) * mode.height;
}

static __attribute__((noinline)) IOReturn allocAndMapScanoutSurface(NVRMOpenAdapter *adapter,
                                                                    struct NvKmsKapiDevice *dev,
                                                                    const NVDisplayModeEntry &mode,
                                                                    IOIndex depth,
                                                                    NVHeadTeardownHandles::Scanout &out,
                                                                    uint32_t &pitch) {
    const struct NvKmsKapiFunctionsTable &kapi = adapter->nvkmsKapiTable;
    const uint32_t width = mode.scanoutWidth();
    const uint32_t height = mode.scanoutHeight();
    const uint32_t bytesPerPixel = (depth == 2) ? 8U : 4U;
    if (width == 0U || height == 0U || width > UINT16_MAX || height > UINT16_MAX) {
        return kIOReturnBadArgument;
    }
    const bool boot = pitch != 0;
    if (!boot) {
        pitch = alignPitch256(width, bytesPerPixel);
    }
    if ((pitch >> 6) > 8191U) {
        return kIOReturnUnsupported;
    }
    const auto logical = apertureBytes(mode, depth);
    const uint64_t surfSize =
        boot ? static_cast<uint64_t>(pitch) * height : scanoutCapacity(width, height, bytesPerPixel, logical);
    if (logical > surfSize)
        return kIOReturnBadArgument;
    NvKmsKapiMemory *newMem = nullptr;
    NvKmsKapiSurface *newSurf = nullptr;
    void *cpu = nullptr;
    const IOReturn rc = allocMappedPitchSurface(
        adapter, dev, scanoutFormat(depth), width, height, pitch, surfSize, boot, newMem, newSurf, cpu);
    if (rc != kIOReturnSuccess) {
        return rc;
    }
    uint64_t base = 0;
    uint64_t length = 0;
    IODeviceMemory *range = nullptr;
    if (NVRMOpenRegistry::lookupKernelMappingPhys(cpu, &base, &length, true) &&
        scanoutRangeFits(
            adapter->info.bar1PhysAddr, adapter->info.bar1Length, base, length, (surfSize + 4095ULL) & ~4095ULL) &&
        (!boot || base - adapter->info.bar1PhysAddr >= surfSize)) {
        if (auto *entry = createFramebufferMapping(adapter, base, surfSize, newMem, cpu, nullptr))
            range = entry->range;
    }
    if (!range) {
        kapi.destroySurface(dev, newSurf);
        kapi.unmapMemory(dev, newMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, cpu);
        kapi.freeMemory(dev, newMem);
        return kIOReturnNoResources;
    }
    if (!boot) {
        memset(cpu, 0, static_cast<size_t>((surfSize + 4095ULL) & ~4095ULL));
    } else if (pitch > width * 4U) {
        // Keep the visible GOP pixels in VRAM and clear only firmware padding before exposing the aperture.
        auto *padding = static_cast<uint8_t *>(cpu) + width * 4U;
        for (uint32_t y = 0; y < height; ++y) {
            memset(padding + static_cast<uint64_t>(y) * pitch, 0, pitch - width * 4U);
        }
    }
    __asm__ volatile("sfence" ::: "memory");
    out.range = range;
    out.memory = newMem;
    out.cpu = cpu;
    out.views[depth == 1] = newSurf;
    return kIOReturnSuccess;
}

void NVDisplayHeadController::prepareOfflineRange() {
    using NVRMOpenRegistry::kOfflineRangeBytes;
    constexpr uint32_t flags = NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_CPU_VISIBLE | NVRM_MEM_FLAG_CONTIGUOUS;
    NVRMMemoryDesc desc {};
    NVRMMemoryHandle *mem = nullptr;
    if (NVRMOpenRegistry::rmMemoryAlloc(_adapter, kOfflineRangeBytes, flags, &mem, &desc) != kIOReturnSuccess || !mem) {
        return;
    }
    uint64_t base = 0, length = 0;
    if (desc.sizeBytes >= kOfflineRangeBytes &&
        NVRMOpenRegistry::lookupKernelMappingPhys(desc.kernelCpuAddr, &base, &length, true) &&
        base == desc.bar1BusAddr &&
        scanoutRangeFits(_adapter->info.bar1PhysAddr, _adapter->info.bar1Length, base, length, kOfflineRangeBytes)) {
        if (auto *entry = createFramebufferMapping(_adapter, base, kOfflineRangeBytes, nullptr, nullptr, mem)) {
            _offlineRange = entry->range;
            return;
        }
    }
    NVRMOpenRegistry::rmMemoryRelease(_adapter, mem);
}

bool NVDisplayHeadController::init(NVRMOpenAdapter *adapter, uint32_t headIndex) {
    _adapter = adapter;
    _headIndex = headIndex;
    _gammaCache = static_cast<GammaTable *>(IOMallocZero(2U * sizeof(GammaTable)));
    return _gammaCache != nullptr;
}

void NVDisplayHeadController::destroy() {
    OSSafeReleaseNULL(_bootRange);
    if (_offlineRange) {
        OSSafeReleaseNULL(_offlineRange);
        NVRMOpenRegistry::drainScanoutBackings(_adapter, nullptr);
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
    boot = _bootRange;
    offline = _offlineRange;
    _bootRange = nullptr;
    _offlineRange = nullptr;
}

void NVDisplayHeadController::probeBootConsole() {
    const auto &console = _adapter->bootConsole;
    const auto &info = console.video;
    const auto bytes = console.bytes;
    if (!ownsBootConsole() ||
        console.kind != BootConsole::Kind::EfiBar1Base ||
        info.v_width > UINT16_MAX ||
        info.v_height > UINT16_MAX ||
        info.v_depth != 32 ||
        (bytes & PAGE_MASK) ||
        (info.v_baseAddr & PAGE_MASK))
        return;
    _bootRange = IODeviceMemory::withRange(info.v_baseAddr, bytes);
    _bootWidth = static_cast<uint16_t>(info.v_width);
    _bootHeight = static_cast<uint16_t>(info.v_height);
    _bootPitch = static_cast<uint32_t>(info.v_rowBytes);
}

void NVDisplayHeadController::onSinkReset() {
    _gammaDirty = false;
    _selected.mode.modeId = NVDisplayModeCatalog::kOfflineModeId;
    _detailed = false;
    _depth = 0;
    _hdr = HdrState {};
    _output = NVDisplayOutput {};
    _limitedRange = false;
    _colorBpc = 8U;
    _pixelEncoding = kIOPixelEncodingRGB444;
    NVScopedLock guard(_adapter->displayFlipLock);
    _adapter->heads[_headIndex].detachSink();
}

void NVDisplayHeadController::syncFallbackAndDefaultSelection(NVDisplayModeCatalog &catalog) {
    if (!catalog.count() && _bootRange && !__atomic_load_n(&_adapter->consoleDisabled, __ATOMIC_ACQUIRE)) {
        NVDisplayModeEntry m {};
        m.modeId = 1;
        m.width = _bootWidth;
        m.height = _bootHeight;
        m.strideBytes = _bootPitch;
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
}

NVDisplayModeRef NVDisplayHeadController::resolve(const NVDisplayModeCatalog &catalog, IODisplayModeID id) const {
    const auto ref = catalog.find(id);
    if (ref.mode || id != modeId() || !current()) {
        return ref;
    }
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
        if (blank && (!head.committed().modeActive || head.committed().dpmsOff)) {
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
    td.scanout.release(_adapter->nvkmsKapiTable, dev);
    NVRMOpenRegistry::drainScanoutBackings(_adapter, dev);
    NVRMOpenRegistry::releaseNvkmsDevice(_adapter);
}

NVDisplayHeadController::Transition NVDisplayHeadController::planTransition(const NVRMHeadDisplayState &head,
                                                                            NvKmsKapiDisplay display,
                                                                            const NVDisplayModeEntry &entry,
                                                                            IOIndex depth,
                                                                            HeadChange change,
                                                                            bool keepAperture,
                                                                            bool linkChanged) const {
    const bool active = head.drives(display);
    const bool hdr = hdrEnabled(entry);
    const bool hdrChanged = head.committed().hdrEnabled != hdr ||
                            (hdr && memcmp(&head.committed().hdrMeta, &hdrMetadata(), sizeof(hdrMetadata())));
    if (change == HeadChange::Color) {
        return active && hdrChanged ? Transition::ColorUpdate : Transition::NoOp;
    }
    if (change == HeadChange::Power && active) {
        return Transition::NoOp;
    }
    const auto &wire = entry.kapiMode.timings;
    if (!active ||
        !keepAperture ||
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
    if (hdr) {
        cfg.hdrInfoFrame.staticMetadata = hdrMetadata();
    }
    cfg.colorimetry = hdr ? NVKMS_OUTPUT_COLORIMETRY_BT2100 : NVKMS_OUTPUT_COLORIMETRY_DEFAULT;
    hc.flags.hdrInfoFrameChanged = !scanoutOnly && (hdr || wasHdr);
    hc.flags.colorimetryChanged = colorOnly ? hdr != wasHdr : hc.flags.hdrInfoFrameChanged;
    // A same-depth HDR toggle can still require a modeset to reapply the RGB range.
    if (_limitedRange && hc.flags.colorimetryChanged) {
        hc.flags.colorFormatChanged = NV_TRUE;
    }

    const bool flipOnly = scanoutOnly || (colorOnly &&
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
        NVRM_DBG("head[%u]: apply %ux%u failed", _headIndex, entry.width, entry.height);
        return kIOReturnIOError;
    }
    if (uploadGamma) {
        _gammaDirty = false;
    }
    return kIOReturnSuccess;
}

IOReturn NVDisplayHeadController::reconcile(
    NVDisplaySink sink, const NVDisplayModeEntry &entry, IOIndex depth, NVHeadTeardownHandles &td, HeadChange change) {
    if (!_adapter || __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }
    if (!entry.hasKapiMode) {
        // Firmware can only keep its original 32-bit scanout until the first real modeset.
        const bool available = usesFirmware() &&
                               _bootRange &&
                               depth == 0 &&
                               !__atomic_load_n(&_adapter->consoleDisabled, __ATOMIC_ACQUIRE);
        return available ? kIOReturnSuccess : kIOReturnUnsupported;
    }
    if (_dpmsOff) {
        if (change == HeadChange::Power && !disable(td, true)) {
            return kIOReturnIOError;
        }
        return kIOReturnSuccess;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (!dev || _headIndex >= _adapter->numHwHeads || !_adapter->displayFlipScratch || !sink.display) {
        return kIOReturnNotReady;
    }

    if (sink.internal && !NVRMOpenRegistry::nvkmsOwnsPanel(_adapter, sink.display)) {
        return kIOReturnNotReady;
    }
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    if (!__atomic_load_n(&_adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }
    auto &head = _adapter->heads[_headIndex];
    const auto &old = head.committed();
    const bool keepAperture = head.canReuseScanout(sink.display, entry.scanoutWidth(), entry.scanoutHeight(), depth) &&
                              old.scanout.range->getLength() >= apertureBytes(entry, depth);
    const auto color = _output.choose(dev, sink.display, entry.kapiMode.timings, hdrEnabled(entry));
    const bool formatChanged = !old.modeActive || color.format != old.colorFormat || color.limited != old.limitedRgb;
    const bool bpcChanged = !old.modeActive || color.bpc != old.colorBpc;
    if (!color.bpc && color.format != NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN) {
        return kIOReturnUnsupported;
    }
    const auto transition =
        planTransition(head, sink.display, entry, depth, change, keepAperture, formatChanged || bpcChanged);
    const bool colorOnly = transition == Transition::ColorUpdate;
    if (colorOnly && (!keepAperture ||
                      head.flip.busy() ||
                      head.hasPendingAux() ||
                      (head.activeLayers() & ~(1U << NVKMS_KAPI_LAYER_PRIMARY_IDX)))) {
        return kIOReturnBusy;
    }
    if (keepAperture && !old.scanout.view(depth)) {
        auto *view = createPitchView(_adapter->nvkmsKapiTable,
                                     dev,
                                     old.scanout.memory,
                                     scanoutFormat(depth),
                                     entry.scanoutWidth(),
                                     entry.scanoutHeight(),
                                     old.scanoutPitch);
        if (!view) {
            return kIOReturnNoResources;
        }
        head.cacheScanoutView(depth, view);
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
        if (keepAperture) {
            head.selectScanoutDepth(depth);
        }
        return kIOReturnSuccess;
    }
    uint32_t pitch = 0;
    if (!keepAperture) {
        if (_bootRange &&
            !entry.compositorBacked() &&
            depth == 0 &&
            !_adapter->firstModesetCommitted &&
            (NVRMOpenRegistry::getNvkmsBootDisplays(dev) & sink.display) != 0U) {
            pitch = bootConsolePitch(entry.width, entry.height);
        }
        // NVKMS releases the firmware mapping at first commit. Serialize the import with that handoff.
        if (pitch && allocAndMapScanoutSurface(_adapter, dev, entry, depth, td.scanout, pitch) != kIOReturnSuccess) {
            pitch = 0;
        }
        if (!pitch) {
            flipGuard.unlock();
            const IOReturn rc = allocAndMapScanoutSurface(_adapter, dev, entry, depth, td.scanout, pitch);
            if (rc != kIOReturnSuccess) {
                return rc;
            }
            flipGuard.lock();
        }
        td.dev = devRef.detach();
        if (!__atomic_load_n(&_adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
            return kIOReturnNotReady;
        }
    }

    const bool keepPrimary = colorOnly || transition == Transition::RetimeKeepPrimary;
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
    hc.flags.colorFormatChanged = formatChanged;
    hc.flags.colorBpcChanged = bpcChanged;
    size_t clearBytes = 0;
    if (!keepPrimary) {
        if (keepAperture && !depthSwitchClearSize(old, depth, clearBytes)) {
            return kIOReturnBadArgument;
        }
        configureScanoutPrimary(hc, entry, depth, (keepAperture ? old.scanout : td.scanout).view(depth));
    }
    const auto rc = applyHeadUpdate(dev, entry, transition, color.limited, keepAperture && !old.modeActive);
    if (rc != kIOReturnSuccess) {
        return rc;
    }
    if (clearBytes) {
        // A rejected update must preserve the old image. The head still pins the accepted aperture here.
        memset(old.scanout.cpu, 0, clearBytes);
        __asm__ volatile("sfence" ::: "memory");
    }
    _adapter->firstModesetCommitted = true;
    const bool needDisableConsole = !__atomic_exchange_n(&_adapter->consoleDisabled, true, __ATOMIC_ACQ_REL);
    head.setModeVrr(entry.vrrMaxStretch);
    head.acceptMode(hc, entry.scanoutWidth(), entry.scanoutHeight(), depth, td, pitch, keepPrimary, color.limited);
    if (hc.flags.modeChanged) {
        int64_t minimum = 0;
        const bool queried =
            head.vrrSupported() && NVRMOpenRegistry::nvkmsQueryDpyAttribute(
                                       _adapter, sink.display, NV_KMS_DPY_ATTRIBUTE_VRR_MIN_REFRESH_RATE, &minimum);
        head.vrrMinHz = queried && minimum > 0 && minimum <= UINT32_MAX ? static_cast<uint32_t>(minimum) : 0U;
    } else {
        head.flip.accept(1U << NVKMS_KAPI_LAYER_PRIMARY_IDX);
    }
    td.syncRouting = hc.flags.modeChanged;
    td.restorePanel = hc.flags.modeChanged;
    flipGuard.unlock();
    if (needDisableConsole && _adapter->nvkmsKapiTable.framebufferConsoleDisabled) {
        _adapter->nvkmsKapiTable.framebufferConsoleDisabled(dev);
    }
    refreshLinkColor(sink.display);
    return kIOReturnSuccess;
}

void NVDisplayHeadController::refreshLinkColor(NvKmsKapiDisplay display) {
    int64_t format = 0;
    if (NVRMOpenRegistry::nvkmsQueryDpyAttribute(
            _adapter, display, NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_FORMAT, &format)) {
        switch (format) {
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
    }
    int64_t bpcVal = 0;
    if (NVRMOpenRegistry::nvkmsQueryDpyAttribute(_adapter, display, NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC, &bpcVal) &&
        (bpcVal == 6 || bpcVal == 8 || bpcVal == 10 || bpcVal == 12)) {
        _colorBpc = static_cast<uint32_t>(bpcVal);
    }
    int64_t range = -1;
    if (NVRMOpenRegistry::nvkmsQueryDpyAttribute(_adapter, display, NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_RANGE, &range)) {
        _limitedRange = range == NV_KMS_DPY_ATTRIBUTE_COLOR_RANGE_LIMITED;
    }
    NVRM_DBG("head[%u] display=%x output format=%lld bpc=%lld range=%lld depths=%x",
             _headIndex,
             display,
             format,
             bpcVal,
             range,
             _output.depths());
}

void NVDisplayHeadController::describeOutput(NvKmsKapiDisplay display,
                                             const NVDisplayModeEntry &mode,
                                             uint16_t &encoding,
                                             uint32_t &bpc) const {
    const auto &timing = mode.kapiMode.timings;
    if (current() &&
        !hdrEnabled(*current()) &&
        NVDisplayModeCatalog::sameSignalTimings(current()->kapiMode.timings, timing)) {
        encoding = _pixelEncoding;
        bpc = _colorBpc;
        return;
    }
    NVNvkmsDeviceRef dev(_adapter);
    const auto choice = _output.choose(dev.get(), display, timing, false);
    const bool packed = _output.hdmi() && choice.format == NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
    encoding = packed                                                                  ? kIOPixelEncodingYCbCr420
               : choice.format == NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_YCbCr422 ? kIOPixelEncodingYCbCr422
               : choice.format == NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_YCbCr444 ? kIOPixelEncodingYCbCr444
                                                                                       : kIOPixelEncodingRGB444;
    bpc = choice.bpc ? choice.bpc : _colorBpc;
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
    if (depth < 0 || depth > 2 || displayMode == 0 || displayMode == -1) {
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
        return kIOReturnSuccess;
    }
    const auto ref = resolve(catalog, displayMode);
    if (!ref.mode) {
        return kIOReturnBadArgument;
    }
    const auto rc = reconcile(sink, *ref.mode, depth, td);
    if (rc == kIOReturnSuccess) {
        _selected.mode = *ref.mode;
        _detailed = ref.timing != nullptr;
        if (_detailed) {
            _selected.timing = *ref.timing;
        }
        _depth = depth;
    }
    return rc;
}

IOReturn NVDisplayHeadController::replay(NVDisplaySink sink, NVHeadTeardownHandles &td) {
    const auto *mode = current();
    return sink.display && mode ? reconcile(sink, *mode, _depth, td) : kIOReturnSuccess;
}

IOReturn NVDisplayHeadController::applyDpms(NVDisplaySink sink, bool dpmsOff, NVHeadTeardownHandles &td) {
    _dpmsOff = dpmsOff;
    const auto *mode = current();
    if (!sink.display || !mode) {
        return kIOReturnSuccess;
    }
    const auto rc = reconcile(sink, *mode, _depth, td, HeadChange::Power);
    if (!dpmsOff && rc != kIOReturnSuccess) {
        NVScopedLock guard(_adapter->displayFlipLock);
        _adapter->heads[_headIndex].replayFailed = true;
    }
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

IODeviceMemory *NVDisplayHeadController::activeScanoutLocked(NvKmsKapiDisplay display) const {
    const auto *mode = current();
    if (!mode) {
        return nullptr;
    }
    if (!mode->hasKapiMode) {
        return !_depth && !__atomic_load_n(&_adapter->consoleDisabled, __ATOMIC_ACQUIRE) ? _bootRange : nullptr;
    }
    if (!display || _headIndex >= _adapter->numHwHeads) {
        return nullptr;
    }
    const auto &head = _adapter->heads[_headIndex];
    return head.hasScanout(display, mode->scanoutWidth(), mode->scanoutHeight(), _depth)
               ? head.committed().scanout.range
               : nullptr;
}

bool NVDisplayHeadController::hasActiveScanout(NvKmsKapiDisplay display) const {
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    return activeScanoutLocked(display) != nullptr;
}

IODeviceMemory *NVDisplayHeadController::copyActiveScanout(NvKmsKapiDisplay display) const {
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    auto *range = activeScanoutLocked(display);
    if (range) {
        range->retain();
    }
    return range;
}

bool NVDisplayHeadController::hasAcceleratorBacking(NvKmsKapiDisplay display) const {
    // Accelerator matching can precede the first open, even when every connector is occupied.
    return _offlineRange || hasActiveScanout(display);
}

IODeviceMemory *NVDisplayHeadController::copyVRAMRange(NvKmsKapiDisplay display) const {
    if (auto *range = copyActiveScanout(display)) {
        return range;
    }
    // Matching can race the first hotplug before the selected mode has a scanout.
    if (_offlineRange) {
        _offlineRange->retain();
    }
    return _offlineRange;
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
    link.online = display || usesFirmware();
    link.modeId = link.online ? modeId() : -1;
    link.depths = _output.depths();
    link.colorBpc = _colorBpc;
    link.encoding = _pixelEncoding;
    const auto *mode = current();
    if (!link.online || !mode || !_adapter || _headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return link;
    }
    if (usesFirmware()) {
        link.active = !_dpmsOff && !__atomic_load_n(&_adapter->consoleDisabled, __ATOMIC_ACQUIRE);
        return link;
    }
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    const auto &head = _adapter->heads[_headIndex];
    link.active = head.drives(display);
    link.hdrEnabled = link.active && head.committed().hdrEnabled;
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
        const auto rc = allocMappedPitchSurface(_adapter,
                                                dev,
                                                NvKmsSurfaceMemoryFormatA8R8G8B8,
                                                cursorDim,
                                                cursorDim,
                                                pitchBytes,
                                                static_cast<uint64_t>(pitchBytes) * cursorDim,
                                                false,
                                                head.cursorMem[nextSlot],
                                                head.cursorSurf[nextSlot],
                                                head.cursorCpu[nextSlot]);
        if (rc != kIOReturnSuccess) {
            return rc;
        }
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
