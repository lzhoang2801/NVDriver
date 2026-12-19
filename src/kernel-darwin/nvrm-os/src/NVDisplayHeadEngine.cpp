//
// NVDisplayHeadEngine.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <string.h>
#include <kern/thread.h>
#include <kern/thread_call.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOPlatformExpert.h>
#include <IOKit/graphics/IOGraphicsInterfaceTypes.h>
#include <pexpert/pexpert.h>

#include "NVRMOpen/NVDisplayFramebuffer.hpp"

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

struct NVScanoutBacking {
    NVScanoutBacking *next;
    IODeviceMemory *range;
    struct NvKmsKapiMemory *memory;
    void *cpu;
    NVRMMemoryHandle *offline;
};

static IODeviceMemory *makeScanoutRange(NVRMOpenAdapter *adapter,
                                        uint64_t base,
                                        uint64_t bytes,
                                        struct NvKmsKapiMemory *mem,
                                        void *cpu,
                                        NVRMMemoryHandle *offline) {
    auto *entry = static_cast<NVScanoutBacking *>(IOMallocZero(sizeof(NVScanoutBacking)));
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
    return range;
}

void NVRMOpenRegistry::drainScanoutBackings(NVRMOpenAdapter *adapter, struct NvKmsKapiDevice *dev, bool stopped) {
    NVScanoutBacking *drop = nullptr;
    {
        NVScopedLock guard(getKernelMapLock());
        for (auto **link = &adapter->scanoutBackings; *link;) {
            auto *entry = *link;
            // The list owns a reference. A published head, an in-flight caller or any map owns another.
            if ((!entry->offline && !dev) || (!stopped && entry->range->getRetainCount() != 1)) {
                link = &entry->next;
                continue;
            }
            *link = entry->next;
            entry->next = drop;
            drop = entry;
        }
    }
    while (drop) {
        auto *next = drop->next;
        if (stopped && drop->range->getRetainCount() != 1) {
            // IOFramebuffer has stopped and dropped its own kernel map. Revoke surviving client mappings.
            drop->range->redirect(kernel_task, true);
        }
        drop->range->release();
        if (drop->offline) {
            rmMemoryRelease(adapter, drop->offline);
        } else {
            const auto &kapi = adapter->nvkmsKapiTable;
            kapi.unmapMemory(dev, drop->memory, NVKMS_KAPI_MAPPING_TYPE_KERNEL, drop->cpu);
            kapi.freeMemory(dev, drop->memory);
        }
        IOFree(drop, sizeof(*drop));
        drop = next;
    }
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

static __attribute__((noinline)) IOReturn allocMappedPitchSurface(NVRMOpenAdapter *adapter,
                                                                  NvKmsKapiDevice *dev,
                                                                  NvKmsSurfaceMemoryFormat format,
                                                                  uint32_t width,
                                                                  uint32_t height,
                                                                  uint32_t pitch,
                                                                  bool boot,
                                                                  NvKmsKapiMemory *&mem,
                                                                  NvKmsKapiSurface *&surf,
                                                                  void *&mapping) {
    const auto &kapi = adapter->nvkmsKapiTable;
    const uint64_t surfSize = static_cast<uint64_t>(pitch) * height;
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

    struct NvKmsKapiCreateSurfaceParams surfParams {};
    surfParams.planes[0].memory = newMem;
    surfParams.planes[0].pitch = pitch;
    surfParams.width = width;
    surfParams.height = height;
    surfParams.format = format;
    surfParams.explicit_layout = NV_TRUE;
    surfParams.layout = NvKmsSurfaceMemoryLayoutPitch;

    struct NvKmsKapiSurface *newSurf = kapi.createSurface(dev, &surfParams);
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

static __attribute__((noinline)) IOReturn allocAndMapScanoutSurface(NVRMOpenAdapter *adapter,
                                                                    struct NvKmsKapiDevice *dev,
                                                                    uint32_t width,
                                                                    uint32_t height,
                                                                    IOIndex depth,
                                                                    IODeviceMemory **outRange,
                                                                    struct NvKmsKapiSurface **outSurf,
                                                                    uint32_t &pitch) {
    const struct NvKmsKapiFunctionsTable &kapi = adapter->nvkmsKapiTable;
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
    const enum NvKmsSurfaceMemoryFormat format =
        (depth == 2) ? NvKmsSurfaceMemoryFormatRF16GF16BF16AF16
                     : ((depth == 1) ? NvKmsSurfaceMemoryFormatA2B10G10R10 : NvKmsSurfaceMemoryFormatA8R8G8B8);
    const uint64_t surfSize = static_cast<uint64_t>(pitch) * static_cast<uint64_t>(height);
    NvKmsKapiMemory *newMem = nullptr;
    NvKmsKapiSurface *newSurf = nullptr;
    void *cpu = nullptr;
    const IOReturn rc = allocMappedPitchSurface(adapter, dev, format, width, height, pitch, boot, newMem, newSurf, cpu);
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
        range = makeScanoutRange(adapter, base, surfSize, newMem, cpu, nullptr);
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
    *outRange = range;
    *outSurf = newSurf;
    return kIOReturnSuccess;
}

void NVDisplayHeadController::prepareOfflineRange() {
    constexpr uint64_t bytes = 65536ULL;
    constexpr uint32_t flags = NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_CPU_VISIBLE | NVRM_MEM_FLAG_CONTIGUOUS;
    NVRMMemoryDesc desc {};
    NVRMMemoryHandle *mem = nullptr;
    if (NVRMOpenRegistry::rmMemoryAlloc(_adapter, bytes, flags, &mem, &desc) != kIOReturnSuccess || !mem) {
        return;
    }
    uint64_t base = 0, length = 0;
    if (desc.sizeBytes >= bytes &&
        NVRMOpenRegistry::lookupKernelMappingPhys(desc.kernelCpuAddr, &base, &length, true) &&
        base == desc.bar1BusAddr &&
        scanoutRangeFits(_adapter->info.bar1PhysAddr, _adapter->info.bar1Length, base, length, bytes)) {
        memset(desc.kernelCpuAddr, 0, bytes);
        __asm__ volatile("sfence" ::: "memory");
        if (auto *range = makeScanoutRange(_adapter, base, bytes, nullptr, nullptr, mem)) {
            _offlineRange = range;
            return;
        }
    }
    NVRMOpenRegistry::rmMemoryRelease(_adapter, mem);
}

bool NVDisplayHeadController::init(NVRMOpenAdapter *adapter, uint32_t headIndex, OSObject *owner) {
    _adapter = adapter;
    _headIndex = headIndex;
    _owner = owner;
    _cursorLock = IOSimpleLockAlloc();
    _cursorCall = thread_call_allocate(cursorCommitTrampoline, this);
    _gammaCache = static_cast<uint16_t *>(IOMallocZero(sizeof(uint16_t) * 3U * kMaxGammaEntries));
    return _cursorLock != nullptr && _cursorCall != nullptr && _gammaCache != nullptr;
}

void NVDisplayHeadController::destroy() {
    drainCursorWorker();
    bool cursorIdle = true;
    if (_cursorLock != nullptr) {
        IOInterruptState s = IOSimpleLockLockDisableInterrupt(_cursorLock);
        cursorIdle = (_cursorInFlight == 0U && !_cursorQueued);
        IOSimpleLockUnlockEnableInterrupt(_cursorLock, s);
    }
    if (cursorIdle) {
        if (_cursorCall != nullptr) {
            thread_call_cancel(_cursorCall);
            for (uint32_t i = 0U; i < 100U && !thread_call_free(_cursorCall); ++i) {
                IOSleep(1);
            }
            _cursorCall = nullptr;
        }
        if (_cursorLock != nullptr) {
            IOSimpleLockFree(_cursorLock);
            _cursorLock = nullptr;
        }
    }
    OSSafeReleaseNULL(_bootRange);
    if (_offlineRange) {
        OSSafeReleaseNULL(_offlineRange);
        NVRMOpenRegistry::drainScanoutBackings(_adapter, nullptr, false);
    }
    if (_gammaCache) {
        IOFree(_gammaCache, sizeof(uint16_t) * 3U * kMaxGammaEntries);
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
    PE_Video info {};
    if (!ownsBootConsole() ||
        !NVRMOpenRegistry::adapterOwnsBootConsole(_adapter, &info) ||
        info.v_width > UINT16_MAX ||
        info.v_height > UINT16_MAX ||
        info.v_depth != 32 ||
        info.v_rowBytes < 4ULL * info.v_width ||
        info.v_rowBytes > UINT32_MAX) {
        return;
    }
    const uint64_t bytes = static_cast<uint64_t>(info.v_rowBytes) * info.v_height;
    if ((bytes & PAGE_MASK) ||
        !scanoutRangeFits(_adapter->info.bar1PhysAddr, _adapter->info.bar1Length, info.v_baseAddr, bytes, bytes)) {
        return;
    }
    _bootRange = IODeviceMemory::withRange(info.v_baseAddr, bytes);
    _bootWidth = static_cast<uint16_t>(info.v_width);
    _bootHeight = static_cast<uint16_t>(info.v_height);
    _bootPitch = static_cast<uint32_t>(info.v_rowBytes);
}

void NVDisplayHeadController::onSinkReset() {
    _gammaDirty = false;
    _gammaCount = 0;
    _selected.mode.modeId = NVDisplayModeCatalog::kOfflineModeId;
    _detailed = false;
    _depth = 0;
    _dpmsOff = false;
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
        if (td.scanoutRange) {
            td.scanoutRange->release();
        }
        return;
    }
    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    if (td.scanoutSurf != nullptr) {
        kapi.destroySurface(dev, td.scanoutSurf);
    }
    if (td.scanoutRange) {
        td.scanoutRange->release();
    }
    NVRMOpenRegistry::drainScanoutBackings(_adapter, dev, false);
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
    const auto &hdr = _hdr;
    const bool hdrChanged = head.committed().hdrEnabled != hdr.enabled ||
                            (hdr.enabled && memcmp(&head.committed().hdrMeta, &hdr.metadata, sizeof(hdr.metadata)));
    if (change == HeadChange::Color) {
        return active && hdrChanged ? Transition::AuxFlip : Transition::NoOp;
    }
    if (change == HeadChange::Power && active) {
        return Transition::NoOp;
    }
    const auto &wire = entry.kapiMode.timings;
    if (!keepAperture ||
        !active ||
        _gammaDirty ||
        head.committed().activeMode.timings.hVisible != wire.hVisible ||
        head.committed().activeMode.timings.vVisible != wire.vVisible ||
        head.committed().vrrEnabled != head.vrrRequested() ||
        hdrChanged ||
        head.layer(NVKMS_KAPI_LAYER_PRIMARY_IDX).fp16 != (depth == 2)) {
        return Transition::FullModeset;
    }
    if (!linkChanged && NVDisplayModeCatalog::sameSignalTimings(head.committed().activeMode.timings, wire)) {
        return Transition::NoOp;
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
    primary.config.srcWidth = static_cast<NvU16>(entry.width);
    primary.config.srcHeight = static_cast<NvU16>(entry.height);
    primary.config.dstX = 0;
    primary.config.dstY = 0;
    primary.config.dstWidth = entry.kapiMode.timings.hVisible;
    primary.config.dstHeight = entry.kapiMode.timings.vVisible;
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
        NVRM_LOG("head[%u]: reconcile skipped; GPU does not own internal panel 0x%x",
                 _headIndex,
                 static_cast<unsigned>(sink.display));
        return kIOReturnNotReady;
    }
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    if (!_adapter->nvkmsKapiReady || __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }
    auto &head = _adapter->heads[_headIndex];
    const bool keepAperture = head.hasScanout(sink.display, entry.width, entry.height, depth);
    const auto color = chooseOutput(dev, sink.display, entry);
    const auto &old = head.committed();
    const bool formatChanged = !old.modeActive || color.format != old.colorFormat || color.limited != old.limitedRgb;
    const bool bpcChanged = !old.modeActive || color.bpc != old.colorBpc;
    if (!color.bpc && color.format != NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN) {
        return kIOReturnUnsupported;
    }
    const auto transition =
        planTransition(head, sink.display, entry, depth, change, keepAperture, formatChanged || bpcChanged);
    if (transition == Transition::NoOp) {
        return kIOReturnSuccess;
    }
    const bool colorOnly = transition == Transition::AuxFlip;
    if (colorOnly && (!keepAperture ||
                      head.flip.busy() ||
                      head.hasPendingUpdates() ||
                      head.layer(0).surface ||
                      head.layer(1).surface)) {
        return kIOReturnBusy;
    }
    const bool keepPrimary = colorOnly || transition == Transition::RetimeKeepPrimary;
    uint32_t pitch = 0;
    if (!keepAperture) {
        if (_bootRange &&
            depth == 0 &&
            !_adapter->firstModesetCommitted &&
            (NVRMOpenRegistry::getNvkmsBootDisplays(dev) & sink.display) != 0U) {
            pitch = bootConsolePitch(entry.width, entry.height);
        }
        // NVKMS releases the firmware mapping at first commit. Serialize the import with that handoff.
        if (pitch && allocAndMapScanoutSurface(
                         _adapter, dev, entry.width, entry.height, depth, &td.scanoutRange, &td.scanoutSurf, pitch) !=
                         kIOReturnSuccess) {
            pitch = 0;
        }
        if (!pitch) {
            flipGuard.unlock();
            const IOReturn rc = allocAndMapScanoutSurface(
                _adapter, dev, entry.width, entry.height, depth, &td.scanoutRange, &td.scanoutSurf, pitch);
            if (rc != kIOReturnSuccess) {
                return rc;
            }
            flipGuard.lock();
        }
        td.dev = devRef.detach();
        if (!_adapter->nvkmsKapiReady || __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
            return kIOReturnNotReady;
        }
    }

    NVRMDisplayFlipScratch *scratch = _adapter->displayFlipScratch;
    memset(scratch, 0, sizeof(*scratch));

    // The first commit claims every head, with zero displays on all peers.
    scratch->cfg.headsMask = _adapter->firstModesetCommitted ? (1U << _headIndex) : (1U << _adapter->numHwHeads) - 1U;

    struct NvKmsKapiHeadRequestedConfig &hc = scratch->cfg.headRequestedConfig[_headIndex];
    // KmsSetMode unconditionally loads every layer's CSC11 matrix; identity prevents black scanout.
    initHeadLayerCscDefaults(hc, keepPrimary ? &head : nullptr);
    hc.modeSetConfig.bActive = NV_TRUE;
    hc.modeSetConfig.numDisplays = 1;
    hc.modeSetConfig.displays[0] = sink.display;
    hc.modeSetConfig.mode = colorOnly ? head.committed().activeMode : entry.kapiMode;
    hc.modeSetConfig.vrrEnabled = head.vrrRequested();
    hc.modeSetConfig.olutFpNormScale = NVKMS_OLUT_FP_NORM_SCALE_DEFAULT;
    hc.modeSetConfig.colorFormat = color.format;
    hc.modeSetConfig.colorBpc = color.bpc;
    hc.flags.activeChanged = !colorOnly;
    hc.flags.displaysChanged = !colorOnly;
    hc.flags.modeChanged = !colorOnly;
    hc.flags.vrrEnabledChanged = !colorOnly;
    hc.flags.olutFpNormScaleChanged = NV_TRUE;

    auto &cfg = hc.modeSetConfig;
    cfg.hdrInfoFrame.enabled = _hdr.enabled;
    cfg.hdrInfoFrame.eotf = _hdr.enabled ? NVKMS_INFOFRAME_EOTF_ST2084 : NVKMS_INFOFRAME_EOTF_SDR_GAMMA;
    cfg.hdrInfoFrame.staticMetadata = _hdr.metadata;
    cfg.colorimetry = _hdr.enabled ? NVKMS_OUTPUT_COLORIMETRY_BT2100 : NVKMS_OUTPUT_COLORIMETRY_DEFAULT;
    hc.flags.hdrInfoFrameChanged = colorOnly || _hdr.enabled || head.committed().hdrEnabled;
    hc.flags.colorimetryChanged = hc.flags.hdrInfoFrameChanged;
    hc.flags.colorFormatChanged = formatChanged || (_limitedRange && hc.flags.colorimetryChanged);
    hc.flags.colorBpcChanged = bpcChanged;

    head.configureAux(hc, true);
    if (!colorOnly && _gammaDirty) {
        if (!uploadCachedOlut(cfg.olut)) {
            return kIOReturnIOError;
        }
        hc.flags.olutChanged = NV_TRUE;
    }

    if (keepPrimary) {
        if (!NVRMOpenRegistry::nvkmsConfigurePrimary(head, hc, true)) {
            return kIOReturnNotReady;
        }
    } else {
        configureScanoutPrimary(hc, entry, depth, keepAperture ? head.committed().scanoutSurf : td.scanoutSurf);
    }
    if (!NVRMOpenRegistry::nvkmsApplyHead(_adapter, dev, _headIndex, color.limited) ||
        scratch->reply.flipResult != NV_KMS_FLIP_RESULT_SUCCESS) {
        NVRM_LOG("head[%u]: modeset %ux%u depth=%d failed (flipResult=%d)",
                 _headIndex,
                 entry.width,
                 entry.height,
                 static_cast<int>(depth),
                 static_cast<int>(scratch->reply.flipResult));
        return kIOReturnIOError;
    }
    if (!colorOnly) {
        _gammaDirty = false;
    }
    _adapter->firstModesetCommitted = true;
    const bool needDisableConsole = !__atomic_exchange_n(&_adapter->consoleDisabled, true, __ATOMIC_ACQ_REL);
    head.acceptMode(hc, entry.width, entry.height, depth, td, pitch, keepPrimary, color.limited);
    flipGuard.unlock();
    if (needDisableConsole && _adapter->nvkmsKapiTable.framebufferConsoleDisabled) {
        _adapter->nvkmsKapiTable.framebufferConsoleDisabled(dev);
    }
    td.syncRouting = true;
    td.restorePanel = !colorOnly;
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
    NVRM_DBG("head[%u] display=%x output format=%lld bpc=%lld range=%lld", _headIndex, display, format, bpcVal, range);
}

NVDisplayOutput::Choice NVDisplayHeadController::chooseOutput(NvKmsKapiDevice *dev,
                                                              NvKmsKapiDisplay display,
                                                              const NVDisplayModeEntry &entry) const {
    const auto &wire = entry.kapiMode.timings;
    return _output.choose(
        wire.pixelClockHz, _hdr.enabled, _output.hdmi() && NVRMOpenRegistry::nvkmsNeeds420(dev, display, wire));
}

void NVDisplayHeadController::describeOutput(NvKmsKapiDisplay display,
                                             const NVDisplayModeEntry &mode,
                                             uint16_t &encoding,
                                             uint32_t &bpc) const {
    const auto &timing = mode.kapiMode.timings;
    if (current() && NVDisplayModeCatalog::sameSignalTimings(current()->kapiMode.timings, timing)) {
        encoding = _pixelEncoding;
        bpc = _colorBpc;
        return;
    }
    NVNvkmsDeviceRef dev(_adapter);
    const auto choice = chooseOutput(dev.get(), display, mode);
    const bool packed = _output.hdmi() && choice.format == NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
    encoding = packed                                                                  ? kIOPixelEncodingYCbCr420
               : choice.format == NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_YCbCr422 ? kIOPixelEncodingYCbCr422
               : choice.format == NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_YCbCr444 ? kIOPixelEncodingYCbCr444
                                                                                       : kIOPixelEncodingRGB444;
    bpc = choice.bpc ? choice.bpc : _colorBpc;
}

bool NVDisplayHeadController::uploadCachedOlut(decltype(NvKmsKapiHeadModeSetConfig::olut) &lut) {
    if (!NVRMOpenRegistry::nvkmsUploadLutSurface(_adapter,
                                                 _headIndex,
                                                 true,
                                                 _gammaCache,
                                                 _gammaCache + kMaxGammaEntries,
                                                 _gammaCache + 2U * kMaxGammaEntries,
                                                 _gammaCount,
                                                 16U,
                                                 true,
                                                 &lut.lutSurface,
                                                 &lut.vssSegments,
                                                 &lut.lutEntries)) {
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
    if (!_adapter->nvkmsKapiReady || __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnSuccess;
    }
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    if (!head.hasActiveSink()) {
        return kIOReturnSuccess;
    }
    decltype(NvKmsKapiHeadModeSetConfig::olut) lut {};
    if (!uploadCachedOlut(lut)) {
        return kIOReturnUnsupported;
    }
    head.requestOlut(lut);
    _gammaDirty = false;
    return NVRMOpenRegistry::nvkmsCommitAuxLocked(_adapter, _headIndex, dev);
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
    if (!sink.display) {
        return kIOReturnSuccess;
    }
    const bool previous = _dpmsOff;
    _dpmsOff = dpmsOff;
    const auto *mode = current();
    if (!mode) {
        return kIOReturnSuccess;
    }
    const IOReturn rc = reconcile(sink, *mode, _depth, td, HeadChange::Power);
    if (rc != kIOReturnSuccess) {
        _dpmsOff = previous;
    }
    return rc;
}

IOReturn NVDisplayHeadController::applyHdr(NVDisplaySink sink, const IOFBHDRMetaData *hdr, NVHeadTeardownHandles &td) {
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
    return head.hasScanout(display, mode->width, mode->height, _depth) ? head.committed().scanoutRange : nullptr;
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
    // Only the offline accelerator match uses a placeholder. Active VRAM and aperture share the same base.
    if (_selected.mode.modeId == NVDisplayModeCatalog::kOfflineModeId && !display && _offlineRange) {
        _offlineRange->retain();
        return _offlineRange;
    }
    return copyActiveScanout(display);
}

void NVDisplayHeadController::applyScanoutPitch(NvKmsKapiDisplay display,
                                                const NVDisplayModeEntry &mode,
                                                IOIndex depth,
                                                IOPixelInformation &info) const {
    NVScopedLock guard(_adapter->displayFlipLock);
    const auto &head = _adapter->heads[_headIndex];
    if (head.hasScanout(display, mode.width, mode.height, depth)) {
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

void NVDisplayHeadController::setVrrRequested(bool requested) {
    NVScopedLock guard(_adapter->displayFlipLock);
    _adapter->heads[_headIndex].requestVrr(requested);
}

NVDisplayLinkState NVDisplayHeadController::copyLinkState(NvKmsKapiDisplay display) const {
    NVDisplayLinkState link {};
    link.display = display;
    link.online = display || usesFirmware();
    link.modeId = link.online ? modeId() : -1;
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
    for (unsigned c = 0; c < 3; ++c) {
        auto *dst = _gammaCache + c * kMaxGammaEntries;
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
    _gammaCount = dataCount;
    _gammaDirty = true;
    return commitOlutUpdate();
}

static inline NvS16 clampToS16(int32_t v) {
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
        !_adapter->nvkmsKapiReady ||
        _adapter->nvkmsKapiDevice == nullptr ||
        _adapter->nvkmsResInfo == nullptr) {
        return 0;
    }
    const uint32_t cursorDim = _adapter->nvkmsResInfo->caps.maxCursorSizeInPixels;

    return cursorDim == 256U ? cursorDim : 0U;
}

IOReturn NVDisplayHeadController::setCursorImage(uint32_t cursorDim,
                                                 const uint8_t *staging,
                                                 uint32_t srcW,
                                                 uint32_t srcH) {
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
        !_adapter->nvkmsKapiReady ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }
    const uint32_t nextSlot = head.nextCursorSlot();
    if (!head.cursorSurf[nextSlot]) {
        const auto rc = allocMappedPitchSurface(_adapter,
                                                dev,
                                                NvKmsSurfaceMemoryFormatA8R8G8B8,
                                                cursorDim,
                                                cursorDim,
                                                pitchBytes,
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
    for (uint32_t y = 0; y < srcH; ++y) {
        memcpy(dst + (static_cast<size_t>(y) * pitchBytes), staging + (static_cast<size_t>(y) * srcW * 4U), srcW * 4U);
    }
    __asm__ __volatile__("sfence" ::: "memory");
    if (_cursorLock != nullptr) {
        IOInterruptState s = IOSimpleLockLockDisableInterrupt(_cursorLock);
        if (_pendingCursorDirty) {
            _committedCursorSeq = _pendingCursorSeq;
            head.requestCursorPosition(_pendingCursorX, _pendingCursorY, _pendingCursorVisible);
            _pendingCursorDirty = false;
        }
        IOSimpleLockUnlockEnableInterrupt(_cursorLock, s);
    }
    head.requestCursorImage(nextSlot);
    return NVRMOpenRegistry::nvkmsCommitAuxLocked(_adapter, _headIndex, dev, true);
}

void NVDisplayHeadController::cursorCommitTrampoline(thread_call_param_t p0, thread_call_param_t p1) {
    (void)p1;
    auto *self = static_cast<NVDisplayHeadController *>(p0);
    if (self != nullptr) {
        self->cursorCommitWorker();
    }
}

void NVDisplayHeadController::cursorCommitWorker() {
    OSObject *owner = _owner;
    if (_cursorLock == nullptr) {
        if (owner != nullptr) {
            owner->release();
        }
        return;
    }
    for (;;) {
        bool stopping = false;
        bool dirty = false;
        NvS16 x = 0;
        NvS16 y = 0;
        bool visible = false;
        uint64_t seq = 0ULL;
        {
            IOInterruptState s = IOSimpleLockLockDisableInterrupt(_cursorLock);
            stopping = _cursorStopping;
            if (!stopping && _pendingCursorDirty) {
                dirty = true;
                x = _pendingCursorX;
                y = _pendingCursorY;
                visible = _pendingCursorVisible;
                seq = _pendingCursorSeq;
                _pendingCursorDirty = false;
                ++_cursorInFlight;
            } else {
                _cursorQueued = false;
            }
            IOSimpleLockUnlockEnableInterrupt(_cursorLock, s);
        }
        if (stopping || !dirty) {
            if (owner != nullptr) {
                owner->release();
            }
            return;
        }
        if (_adapter != nullptr && _headIndex < _adapter->numHwHeads && _adapter->displayFlipScratch != nullptr) {
            NVNvkmsDeviceRef devRef(_adapter);
            NVScopedLock flipGuard(_adapter->displayFlipLock);
            if (devRef.get() != nullptr &&
                _adapter->nvkmsKapiDevice == devRef.get() &&
                _adapter->nvkmsKapiReady &&
                !__atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE) &&
                seq > _committedCursorSeq) {
                _committedCursorSeq = seq;
                _adapter->heads[_headIndex].requestCursorPosition(x, y, visible);
                (void)NVRMOpenRegistry::nvkmsCommitAuxLocked(_adapter, _headIndex, devRef.get(), true);
            }
        }
        {
            IOInterruptState s = IOSimpleLockLockDisableInterrupt(_cursorLock);
            if (_cursorInFlight > 0U) {
                --_cursorInFlight;
            }
            if (_cursorStopping || !_pendingCursorDirty) {
                _cursorQueued = false;
                IOSimpleLockUnlockEnableInterrupt(_cursorLock, s);
                if (owner != nullptr) {
                    owner->release();
                }
                return;
            }
            IOSimpleLockUnlockEnableInterrupt(_cursorLock, s);
        }
    }
}

void NVDisplayHeadController::drainCursorWorker() {
    if (_cursorLock == nullptr) {
        return;
    }
    {
        IOInterruptState s = IOSimpleLockLockDisableInterrupt(_cursorLock);
        _cursorStopping = true;
        _pendingCursorDirty = false;
        IOSimpleLockUnlockEnableInterrupt(_cursorLock, s);
    }
    for (uint32_t i = 0U; i < 3000U; ++i) {
        if (_cursorCall != nullptr && thread_call_cancel(_cursorCall)) {
            IOInterruptState s = IOSimpleLockLockDisableInterrupt(_cursorLock);
            _cursorQueued = false;
            IOSimpleLockUnlockEnableInterrupt(_cursorLock, s);
            if (_owner != nullptr) {
                _owner->release();
            }
        }
        IOInterruptState s = IOSimpleLockLockDisableInterrupt(_cursorLock);
        const bool busy = (_cursorInFlight > 0U) || _cursorQueued;
        IOSimpleLockUnlockEnableInterrupt(_cursorLock, s);
        if (!busy) {
            IOSleep(1);
            break;
        }
        IOSleep(1);
    }
}

IOReturn NVDisplayHeadController::setCursorState(SInt32 x, SInt32 y, bool visible) {
    if (!_adapter || _headIndex >= _adapter->numHwHeads || !_adapter->displayFlipScratch) {
        return kIOReturnUnsupported;
    }
    if (_cursorLock != nullptr && _cursorCall != nullptr) {
        bool schedule = false;
        bool stopping = false;
        {
            IOInterruptState s = IOSimpleLockLockDisableInterrupt(_cursorLock);
            stopping = _cursorStopping;
            if (!stopping) {
                _pendingCursorX = clampToS16(x);
                _pendingCursorY = clampToS16(y);
                _pendingCursorVisible = visible;
                _pendingCursorDirty = true;
                ++_pendingCursorSeq;
                if (!_cursorQueued) {
                    _cursorQueued = true;
                    ++_cursorInFlight;
                    schedule = true;
                }
            }
            IOSimpleLockUnlockEnableInterrupt(_cursorLock, s);
        }
        if (stopping) {
            return kIOReturnNotReady;
        }
        if (schedule) {
            if (_owner != nullptr) {
                _owner->retain();
            }
            if (thread_call_enter(_cursorCall) && _owner != nullptr) {
                _owner->release();
            }
            IOInterruptState s = IOSimpleLockLockDisableInterrupt(_cursorLock);
            if (_cursorInFlight > 0U) {
                --_cursorInFlight;
            }
            IOSimpleLockUnlockEnableInterrupt(_cursorLock, s);
        }
        return kIOReturnSuccess;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    if (!devRef.get() || !_adapter->nvkmsKapiReady || __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }
    _adapter->heads[_headIndex].requestCursorPosition(clampToS16(x), clampToS16(y), visible);
    return NVRMOpenRegistry::nvkmsCommitAuxLocked(_adapter, _headIndex, devRef.get(), true);
}
