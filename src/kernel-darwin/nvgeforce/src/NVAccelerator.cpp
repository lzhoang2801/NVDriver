//
// NVAccelerator.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <string.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IODMACommand.h>
#include <IOKit/IOMapper.h>
#include <kern/clock.h>
#include <kern/sched_prim.h>

#include "../../../NVGpuCapabilities.h"
#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVVideoCapabilities.hpp"
#include "NVGeForce/NVVideoRegistry.hpp"
#include "NVGeForce/NVCommandQueue.hpp"
#include "NVGeForce/NVEventMachine.hpp"
#include "NVGeForce/NVDisplayAndMemory.hpp"
#include "NVGeForce/NVVideoContext.hpp"

OSDefineMetaClassAndStructors(NVStatistics, IOAccelStatistics2);

bool NVStatistics::init(IOGraphicsAccelerator2 *accel) {
    if (!super::init(accel)) {
        return false;
    }
    _accel = OSDynamicCast(NVAccelerator, accel);
    return true;
}

void NVStatistics::writePerformanceStats(OSDictionary *dict, bool reset) {
    super::writePerformanceStats(dict, reset);
    if (_accel != nullptr && dict != nullptr) {
        _accel->writeTelemetryStats(dict);
    }
}

OSDefineMetaClassAndStructors(NVAccelerator, super);

static constexpr uint32_t kNVStampMemorySize = 16384U;

static void freeLock(IOLock *&lock) {
    if (lock) {
        IOLockFree(lock);
        lock = nullptr;
    }
}

static void setDictNumber32(OSDictionary *dict, const char *key, uint32_t value) {
    if (OSNumber *num = OSNumber::withNumber(static_cast<unsigned long long>(value), 32)) {
        dict->setObject(key, num);
        num->release();
    }
}

static void setDictNumber64(OSDictionary *dict, const char *key, uint64_t value) {
    if (OSNumber *num = OSNumber::withNumber(static_cast<unsigned long long>(value), 64)) {
        dict->setObject(key, num);
        num->release();
    }
}

NVRMMemoryHandle *NVAccelerator::importDmaMemory(IOBufferMemoryDescriptor *mem, uint32_t cache) {
    constexpr uint32_t kDmaAddressBits = 47;
    const auto bytes = mem->getLength();
    if (!bytes || (bytes & PAGE_MASK) || bytes / PAGE_SIZE > UINT32_MAX)
        return nullptr;
    IOMapper *mapper = IOMapper::copyMapperForDevice(_pciDevice);
    auto *dma = IODMACommand::withSpecification(
        kIODMACommandOutputHost64, kDmaAddressBits, PAGE_SIZE, IODMACommand::kMapped, 0, PAGE_SIZE, mapper);
    OSSafeReleaseNULL(mapper);
    if (!dma || dma->setMemoryDescriptor(mem, true) != kIOReturnSuccess) {
        OSSafeReleaseNULL(dma);
        return nullptr;
    }

    const auto count = static_cast<uint32_t>(bytes / PAGE_SIZE);
    uint64_t stampPages[kNVStampMemorySize / PAGE_SIZE];
    auto *pages = bytes <= kNVStampMemorySize ? stampPages : IONew(uint64_t, count);
    NVRMMemoryHandle *handle = nullptr;
    if (pages) {
        UInt64 offset = 0;
        uint32_t i = 0;
        for (; i < count; ++i) {
            IODMACommand::Segment64 segment {};
            UInt32 n = 1;
            if (dma->gen64IOVMSegments(&offset, &segment, &n) != kIOReturnSuccess ||
                n != 1 ||
                segment.fLength != PAGE_SIZE)
                break;
            pages[i] = segment.fIOVMAddr;
        }
        if (i == count && nvrm_kpi_import_dma_memory(
                              _rmAdapter, dma, pages, count, NVRM_MEM_FLAG_SYSMEM | cache, &handle) != kIOReturnSuccess)
            handle = nullptr;
        if (pages != stampPages)
            IODelete(pages, uint64_t, count);
    }
    if (!handle) {
        dma->clearMemoryDescriptor(true);
        dma->release();
    }
    return handle;
}

IOBufferMemoryDescriptor *NVAccelerator::allocateDmaBuffer(uint32_t bytes,
                                                           uint32_t cache,
                                                           NVRMMemoryHandle *&handle,
                                                           uint64_t &gpuVa) {
    IOOptionBits options = kIODirectionInOut;
    if (cache == NVRM_MEM_FLAG_WRITE_COMB)
        options |= kIOMapWriteCombineCache;
    auto *mem = IOBufferMemoryDescriptor::inTaskWithOptions(kernel_task, options, bytes, PAGE_SIZE);
    if (!mem || mem->prepare(kIODirectionInOut) != kIOReturnSuccess) {
        OSSafeReleaseNULL(mem);
        return nullptr;
    }
    auto *imported = importDmaMemory(mem, cache);
    if (!imported) {
        mem->complete(kIODirectionInOut);
        mem->release();
        return nullptr;
    }
    uint64_t va = 0;
    if (nvrm_kpi_map_gpu_va(_rmAdapter, nullptr, imported, 0, 0, bytes, 0, &va) != kIOReturnSuccess || !va) {
        nvrm_kpi_free_memory(_rmAdapter, imported);
        return nullptr;
    }
    handle = imported;
    gpuVa = va;
    return mem;
}

void NVAccelerator::destroyStampMemory() {
    if (_rmAdapter != nullptr && _stampRmMem != nullptr) {
        if (_stampGpuVa != 0) {
            nvrm_kpi_unmap_gpu_va(_rmAdapter, nullptr, _stampRmMem, _stampGpuVa);
            _stampGpuVa = 0;
        }
        nvrm_kpi_free_memory(_rmAdapter, _stampRmMem);
        _stampRmMem = nullptr;
    } else if (_stampMem) {
        _stampMem->complete(kIODirectionInOut);
        _stampMem->release();
    }
    _stampMem = nullptr;
}

void NVAccelerator::destroyTsPoolMemory() {
    if (_rmAdapter != nullptr && _tsPoolRmMem != nullptr) {
        if (_tsPoolGpuVa != 0) {
            nvrm_kpi_unmap_gpu_va(_rmAdapter, nullptr, _tsPoolRmMem, _tsPoolGpuVa);
            _tsPoolGpuVa = 0;
        }
        nvrm_kpi_free_memory(_rmAdapter, _tsPoolRmMem);
        _tsPoolRmMem = nullptr;
    }
    _tsPoolMem = nullptr;
}

uint8_t *NVAccelerator::getTsPoolCpuPtr() const {
    return (_tsPoolMem != nullptr) ? static_cast<uint8_t *>(_tsPoolMem->getBytesNoCopy()) : nullptr;
}

void NVAccelerator::initPagingStageRing() {
    NVRMMemoryHandle *stageRm = nullptr;
    uint64_t gpuVa = 0;
    auto *mem = allocateDmaBuffer(kPagingStageRingBytes, NVRM_MEM_FLAG_WRITE_COMB, stageRm, gpuVa);
    if (!mem)
        return;

    auto *stageRanges =
        static_cast<NVPagingLinearCopyRange *>(IOMallocZero(sizeof(NVPagingLinearCopyRange) * kPagingMaxStagedOps));
    auto *stageBlits =
        static_cast<NVPagingTexBlitDesc *>(IOMallocZero(sizeof(NVPagingTexBlitDesc) * kPagingMaxStagedOps));
    auto *stageBounce = static_cast<uint8_t *>(IOMallocZero(kPagingStageMaxOpBytes));
    IOLock *uploadLock = IOLockAlloc();
    if (stageRanges == nullptr || stageBlits == nullptr || stageBounce == nullptr || uploadLock == nullptr) {
        if (uploadLock != nullptr)
            IOLockFree(uploadLock);
        if (stageBounce != nullptr)
            IOFree(stageBounce, kPagingStageMaxOpBytes);
        if (stageRanges != nullptr)
            IOFree(stageRanges, sizeof(NVPagingLinearCopyRange) * kPagingMaxStagedOps);
        if (stageBlits != nullptr)
            IOFree(stageBlits, sizeof(NVPagingTexBlitDesc) * kPagingMaxStagedOps);
        nvrm_kpi_unmap_gpu_va(_rmAdapter, nullptr, stageRm, gpuVa);
        nvrm_kpi_free_memory(_rmAdapter, stageRm);
        return;
    }

    _pagingUploadLock = uploadLock;
    _pagingStageRm = stageRm;
    _pagingStageCpu = static_cast<uint8_t *>(mem->getBytesNoCopy());
    _pagingStageBounce = stageBounce;
    _pagingStageGpuVa = gpuVa;
    _pagingStagePutTotal = 0;
    _pagingStageRetiredTotal = 0;
    _pagingStageRanges = stageRanges;
    _pagingStageBlits = stageBlits;
}

void NVAccelerator::destroyPagingStageRing() {
    if (_pagingUploadLock != nullptr) {
        IOLockFree(_pagingUploadLock);
        _pagingUploadLock = nullptr;
    }
    if (_pagingStageBounce != nullptr) {
        IOFree(_pagingStageBounce, kPagingStageMaxOpBytes);
        _pagingStageBounce = nullptr;
    }
    if (_pagingStageRanges != nullptr) {
        IOFree(_pagingStageRanges, sizeof(NVPagingLinearCopyRange) * kPagingMaxStagedOps);
        _pagingStageRanges = nullptr;
    }
    if (_pagingStageBlits != nullptr) {
        IOFree(_pagingStageBlits, sizeof(NVPagingTexBlitDesc) * kPagingMaxStagedOps);
        _pagingStageBlits = nullptr;
    }
    if (_rmAdapter != nullptr && _pagingStageRm != nullptr) {
        if (_pagingStageGpuVa != 0) {
            nvrm_kpi_unmap_gpu_va(_rmAdapter, nullptr, _pagingStageRm, _pagingStageGpuVa);
            _pagingStageGpuVa = 0;
        }
        nvrm_kpi_free_memory(_rmAdapter, _pagingStageRm);
        _pagingStageRm = nullptr;
    }
    _pagingStageCpu = nullptr;
    _pagingStagePutTotal = 0;
    _pagingStageRetiredTotal = 0;
}

bool NVAccelerator::compareName(OSString *name, OSString **matched) const {
    // The HEVC encoder compares the matched port with Metal's acceleratorPort.
    if (!name ||
        !name->isEqualTo("AMDRadeonX6000_AMDNavi23GraphicsAccelerator") ||
        !_gpuInfo.nvencEngineCount ||
        !_gpuInfo.classes.clsCopy ||
        !nvVideoEncodeSupported(_gpuInfo.arch, _gpuInfo.classes.clsNvenc, kNVVideoCodecHEVC))
        return super::compareName(name, matched);
    if (matched) {
        name->retain();
        *matched = name;
    }
    return true;
}

bool NVAccelerator::start(IOService *provider) {
    _pciDevice = OSDynamicCast(IOPCIDevice, provider);
    if (_pciDevice == nullptr) {
        NVGFX_LOG("Provider is not IOPCIDevice");
        return false;
    }

    const uint32_t kpiVer = nvrm_kpi_get_version();
    if (kpiVer != NVRM_OPEN_KPI_VERSION) {
        NVGFX_LOG("NVRMOpen KPI version mismatch (got %u, expected %u)", kpiVer, NVRM_OPEN_KPI_VERSION);
        return false;
    }

    const uint8_t bus = _pciDevice->getBusNumber();
    const uint8_t dev = _pciDevice->getDeviceNumber();
    const uint8_t fn = _pciDevice->getFunctionNumber();

    _rmAdapter = nvrm_kpi_lookup_adapter_by_bdf(0, bus, dev, fn);
    if (_rmAdapter == nullptr) {
        NVGFX_LOG("NVRMOpen adapter not found for PCI %02x:%02x.%x", bus, dev, fn);
        return false;
    }

    if (nvrm_kpi_get_gpu_info(_rmAdapter, &_gpuInfo) != kIOReturnSuccess) {
        NVGFX_LOG("Failed to query NVRMGpuInfo from NVRMOpen");
        return false;
    }

    if (_gpuInfo.arch == NVRM_ARCH_UNSUPPORTED) {
        NVGFX_LOG("Rejecting unsupported architecture");
        return false;
    }

    _stampMem = IOBufferMemoryDescriptor::inTaskWithOptions(
        kernel_task,
        kIODirectionInOut | kIOMemoryKernelUserShared | kIOMemoryPhysicallyContiguous,
        kNVStampMemorySize,
        PAGE_SIZE);
    if (_stampMem == nullptr || _stampMem->prepare(kIODirectionInOut) != kIOReturnSuccess) {
        OSSafeReleaseNULL(_stampMem);
        NVGFX_LOG("Failed to allocate lock-free stamp memory");
        return false;
    }
    memset(_stampMem->getBytesNoCopy(), 0, kNVStampMemorySize);
    _stampMemSize = kNVStampMemorySize;

    _statusPageMem = IOBufferMemoryDescriptor::inTaskWithOptions(
        kernel_task, kIODirectionInOut | kIOMemoryKernelUserShared, 4096U, 4096U);
    if (_statusPageMem != nullptr && _statusPageMem->prepare(kIODirectionInOut) == kIOReturnSuccess) {
        memset(_statusPageMem->getBytesNoCopy(), 0, 4096U);
        _statusPage = static_cast<NVSharedStatusPage *>(_statusPageMem->getBytesNoCopy());
        _statusPage->magic = kNVStatusPageMagic;
        _statusPage->version = kNVStatusPageVersion;
        _statusPage->channelResetGen = 0U;
        _statusPage->ptimerSeq = 0U;
    } else {
        OSSafeReleaseNULL(_statusPageMem);
        _statusPage = nullptr;
    }

    _stampAllocLock = IOLockAlloc();
    _pagingLock = IOLockAlloc();
    _sysPagingCacheLock = IOLockAlloc();
    _pmLock = IOLockAlloc();
    _statusLock = IOLockAlloc();
    _propertyLock = IOLockAlloc();
    _mappingLock = IOLockAlloc();
    _vramSlabLock = IOLockAlloc();
    _vasPoolLock = IOLockAlloc();
    _vasRefillCall = nullptr;
    _vasPoolCount = 0;
    _vasRefillScheduled = false;
    _vasRefillRunning = false;
    _vasPoolStopping = false;
    _vasPoolWaiters = 0;
    _vramSlabs = static_cast<NVVramSlab *>(IOMallocZero(sizeof(NVVramSlab) * kMaxVramSlabs));
    auto rollback = [this] {
        if (_vasRefillCall != nullptr) {
            thread_call_cancel(_vasRefillCall);
            thread_call_free(_vasRefillCall);
            _vasRefillCall = nullptr;
        }
        if (_vramSlabs) {
            IOFree(_vramSlabs, sizeof(NVVramSlab) * kMaxVramSlabs);
            _vramSlabs = nullptr;
        }
        freeLock(_vasPoolLock);
        freeLock(_vramSlabLock);
        freeLock(_statusLock);
        freeLock(_pmLock);
        freeLock(_sysPagingCacheLock);
        freeLock(_pagingLock);
        freeLock(_stampAllocLock);
        if (_statusPageMem) {
            _statusPageMem->complete(kIODirectionInOut);
            OSSafeReleaseNULL(_statusPageMem);
            _statusPage = nullptr;
        }
        destroyTsPoolMemory();
        destroyStampMemory();
    };
    if (_stampAllocLock == nullptr ||
        _pagingLock == nullptr ||
        _sysPagingCacheLock == nullptr ||
        _pmLock == nullptr ||
        _statusLock == nullptr ||
        _propertyLock == nullptr ||
        _mappingLock == nullptr ||
        _vramSlabLock == nullptr ||
        _vasPoolLock == nullptr ||
        _vramSlabs == nullptr) {
        rollback();
        return false;
    }
    _sysPagingCacheHead = nullptr;
    _sysPagingCacheTail = nullptr;
    _sysPagingCacheCount = 0;
    _sysPagingPressureMisses = 0;
    _sysPagingCacheBytes = 0;
    _sysPagingCacheEnabled = true;
    _stampBitmap[0] = 0;
    _stampBitmap[1] = 0;
    memset(_stampSlotGen, 0, sizeof(_stampSlotGen));
    memset(_stampChannels, 0, sizeof(_stampChannels));
    memset(_pagingRetireRing, 0, sizeof(_pagingRetireRing));
    _pagingRetireHead = 0;
    _pagingRetireTail = 0;
    _rcWorkLoop = IOWorkLoop::workLoop();
    _vasRefillCall = thread_call_allocate(&NVAccelerator::vasPoolRefillTrampoline, this);
    if (_rcWorkLoop != nullptr) {
        _rcEventSource = IOInterruptEventSource::interruptEventSource(this, &NVAccelerator::rcRecoveryAction);
        if (_rcEventSource != nullptr) {
            if (_rcWorkLoop->addEventSource(_rcEventSource) == kIOReturnSuccess) {
                _rcEventSource->enable();
            } else {
                OSSafeReleaseNULL(_rcEventSource);
            }
        }
    }

    _stampRmMem = importDmaMemory(_stampMem, NVRM_MEM_FLAG_CACHED);
    if (!_stampRmMem ||
        nvrm_kpi_map_gpu_va(_rmAdapter, nullptr, _stampRmMem, 0, 0, _stampMemSize, 0, &_stampGpuVa) !=
            kIOReturnSuccess ||
        !_stampGpuVa) {
        _stampGpuVa = 0;
        NVGFX_LOG("Warning: failed to map stamp page into GMMU (continuing without GPU stamp VA)");
    }
    _tsPoolMem = allocateDmaBuffer(kNVTsPoolSize, NVRM_MEM_FLAG_CACHED, _tsPoolRmMem, _tsPoolGpuVa);

    if (nvrm_kpi_register_event_cb(_rmAdapter, &NVAccelerator::rmCompletionCallback, this) != kIOReturnSuccess) {
        NVGFX_LOG("Failed to register RM completion callback");
        _gpuInfo.nvdecEngineCount = 0;
        _gpuInfo.nvencEngineCount = 0;
    }
    const bool started = super::start(provider);
    if (started) {
        _pagingChannel =
            NVChannel::withAccelerator(this, NVRM_ENGINE_COPY, 1024U, nullptr, _stampGpuVa, true, _tsPoolGpuVa);
        if (!_pagingChannel)
            _pagingChannel =
                NVChannel::withAccelerator(this, NVRM_ENGINE_GR, 1024U, nullptr, _stampGpuVa, true, _tsPoolGpuVa);
    }
    if (!started || !_pagingChannel) {
        nvrm_kpi_unregister_event_cb(_rmAdapter, &NVAccelerator::rmCompletionCallback, this);
        NVGFX_LOG("Failed to start %s", started ? "paging channel" : "IOGraphicsAccelerator2");
        if (_rcEventSource != nullptr) {
            _rcEventSource->disable();
            if (_rcWorkLoop != nullptr) {
                _rcWorkLoop->removeEventSource(_rcEventSource);
            }
            OSSafeReleaseNULL(_rcEventSource);
        }
        OSSafeReleaseNULL(_rcWorkLoop);
        _sysPagingCacheEnabled = false;
        if (started)
            super::stop(provider);
        rollback();
        return false;
    }

    initPagingStageRing();
    setPtimerActive(true);

    applyAcceleratorProperties();
    nvrm_kpi_register_pm_hooks(
        _rmAdapter, &NVAccelerator::pmPreSuspendCallback, &NVAccelerator::pmPostResumeCallback, this);
    // Enable the accelerator before publishing so headless GPUs never block in acceleratorWaitEnabled().
    enableAccelerator();
    // IOGraphicsAccelerator2::start() leaves service registration to the concrete subclass.
    registerService();
    scheduleVasPoolRefill();
    return true;
}

void NVAccelerator::stop(IOService *provider) {
    if (_rmAdapter) {
        nvrm_kpi_unregister_pm_hooks(_rmAdapter, this);
    }
    disableAccelerator();
    __atomic_store_n(&_pmQuiesced, true, __ATOMIC_RELEASE);
    drainWarmVasPool(true);
    if (!drainAllPagingOps()) {
        NVGFX_LOG("NVAccelerator: paging stop unconfirmed, retaining outstanding DMA storage");
    }
    flushSysPagingCache(true);

    if (_rmAdapter != nullptr) {
        nvrm_kpi_unregister_event_cb(_rmAdapter, &NVAccelerator::rmCompletionCallback, this);
    }

    if (_rcEventSource != nullptr) {
        _rcEventSource->disable();
        if (_rcWorkLoop != nullptr) {
            // Acquires the workloop gate so any in-flight RC recovery drains before teardown.
            _rcWorkLoop->removeEventSource(_rcEventSource);
        }
        OSSafeReleaseNULL(_rcEventSource);
    }
    OSSafeReleaseNULL(_rcWorkLoop);

    super::stop(provider);
    endGpuUse();
}

NVAccelerator::GpuUse::GpuUse(NVAccelerator *accel) {
    if (!accel || !accel->_stampAllocLock)
        return;
    NVScopedLock guard(accel->_stampAllocLock);
    if (!accel->_gpuUsers || __atomic_load_n(&accel->_pmQuiesced, __ATOMIC_ACQUIRE))
        return;
    // PM must also join producers that have not published their last stamp yet.
    accel->retain();
    ++accel->_gpuUsers;
    _accel = accel;
}

NVAccelerator::GpuUse::~GpuUse() {
    if (_accel) {
        _accel->endGpuUse();
        _accel->release();
    }
}

void NVAccelerator::endGpuUse() {
    NVScopedLock guard(_stampAllocLock);
    if (--_gpuUsers) {
        if (_gpuUsers == 1 && __atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE))
            IOLockWakeup(_stampAllocLock, &_gpuUsers, false);
        return;
    }
    guard.unlock();
    releaseStoppedResources();
}

void NVAccelerator::releaseStoppedResources() {
    drainWarmVasPool(true);
    if (!drainVideoSessions() || !drainAllPagingOps()) {
        NVGFX_LOG("NVAccelerator: cannot dismantle live DMA mappings");
        return;
    }
    retryVramRetirements();
    flushSysPagingCache(true);
    if (!drainImports()) {
        NVGFX_LOG("NVAccelerator: retaining wired imports with outstanding mappings");
        return;
    }
    if (!destroyVramSlabPool()) {
        NVGFX_LOG("NVAccelerator: retaining VRAM with outstanding mappings");
        return;
    }
    destroyPagingStageRing();
    if (_pagingChannel) {
        _pagingChannel->shutdown();
        OSSafeReleaseNULL(_pagingChannel);
    }
    destroyTsPoolMemory();
    destroyStampMemory();
    drainStampChannelRegistry();
    freeLock(_sysPagingCacheLock);
    setPtimerActive(false);
    freeLock(_pmLock);
    freeLock(_statusLock);
    _stampBitmap[0] = 0;
    _stampBitmap[1] = 0;
    memset(_stampSlotGen, 0, sizeof(_stampSlotGen));
    memset(_stampChannels, 0, sizeof(_stampChannels));
    if (_statusPageMem != nullptr) {
        _statusPageMem->complete(kIODirectionInOut);
        OSSafeReleaseNULL(_statusPageMem);
        _statusPage = nullptr;
    }
    _eventMachine = nullptr;
    _rmAdapter = nullptr;
    _pciDevice = nullptr;
}

void NVAccelerator::free() {
    if (_vramSlabs)
        releaseStoppedResources();
    freeLock(_stampAllocLock);
    freeLock(_pagingLock);
    freeLock(_vramSlabLock);
    freeLock(_vasPoolLock);
    freeLock(_propertyLock);
    freeLock(_mappingLock);
    super::free();
}

void NVAccelerator::acceleratorDidLock(const char *caller, int line) {
    super::acceleratorDidLock(caller, line);
    __atomic_store_n(&_acceleratorLockOwner, current_thread(), __ATOMIC_RELEASE);
}

void NVAccelerator::acceleratorWillUnlock(const char *caller, int line) {
    __atomic_store_n(&_acceleratorLockOwner, THREAD_NULL, __ATOMIC_RELEASE);
    super::acceleratorWillUnlock(caller, line);
}

bool NVAccelerator::beginExternalMapOperation() {
    if (!_mappingLock || __atomic_load_n(&_acceleratorLockOwner, __ATOMIC_ACQUIRE) == current_thread()) {
        return false;
    }
    NVScopedLock guard(_mappingLock);
    ++_externalMapOperations;
    return true;
}

void NVAccelerator::endExternalMapOperation() {
    NVScopedLock guard(_mappingLock);
    --_externalMapOperations;
}

void *NVAccelerator::getStampCpuPtr() const { return (_stampMem != nullptr) ? _stampMem->getBytesNoCopy() : nullptr; }

uint32_t NVAccelerator::getStampOffset(int stampIndex) const {
    if (stampIndex < 0) {
        return UINT32_MAX;
    }
    uint32_t offset = static_cast<uint32_t>(stampIndex) * 4U;
    if (_eventMachine != nullptr) {
        offset = _eventMachine->getStampOffset(stampIndex);
    }
    if (offset + sizeof(uint32_t) > _stampMemSize) {
        return UINT32_MAX;
    }
    return offset;
}

uint64_t NVAccelerator::getStampGpuVa(int stampIndex) const {
    if (_stampGpuVa == 0) {
        return 0;
    }
    const uint32_t offset = getStampOffset(stampIndex);
    if (offset == UINT32_MAX) {
        return 0;
    }
    return _stampGpuVa + static_cast<uint64_t>(offset);
}

int NVAccelerator::allocStampIndex(bool allowReserve) {
    if (!_stampAllocLock) {
        return 0;
    }
    // Keep 8 stamps reserved for kernel paging and per-task fallback shared channels.
    static constexpr uint32_t kNVReservedStamps = 8U;
    const uint32_t limit = allowReserve ? kNVNumStamps : (kNVNumStamps - kNVReservedStamps);
    NVScopedLock guard(_stampAllocLock);
    for (uint32_t i = 0; i < limit; ++i) {
        const uint32_t word = i >> 6;
        const uint64_t bit = 1ULL << (i & 63U);
        if ((_stampBitmap[word] & bit) == 0) {
            _stampBitmap[word] |= bit;
            uint32_t gen = _stampSlotGen[i] + 1U;
            if (gen == 0U) {
                gen = 1U;
            }
            __atomic_store_n(&_stampSlotGen[i], gen, __ATOMIC_RELEASE);
            return static_cast<int>(i);
        }
    }
    return -1;
}

void NVAccelerator::freeStampIndex(int stampIndex) {
    if (!_stampAllocLock || stampIndex < 0 || static_cast<uint32_t>(stampIndex) >= kNVNumStamps) {
        return;
    }
    const uint32_t idx = static_cast<uint32_t>(stampIndex);
    NVScopedLock guard(_stampAllocLock);
    if (!_stampChannels[idx]) {
        _stampBitmap[idx >> 6] &= ~(1ULL << (idx & 63U));
    }
}

bool NVAccelerator::registerChannelForStamp(int stampIndex, NVChannel *channel) {
    if (!_stampAllocLock || !channel || stampIndex < 0 || static_cast<uint32_t>(stampIndex) >= kNVNumStamps) {
        return false;
    }
    const uint32_t idx = static_cast<uint32_t>(stampIndex);
    NVScopedLock guard(_stampAllocLock);
    if (__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE) || _stampChannels[idx]) {
        return false;
    }
    channel->retain();
    _stampChannels[idx] = channel;
    return true;
}

void NVAccelerator::unregisterChannelForStamp(int stampIndex, NVChannel *channel) {
    if (!_stampAllocLock || !channel || stampIndex < 0 || static_cast<uint32_t>(stampIndex) >= kNVNumStamps) {
        return;
    }
    const uint32_t idx = static_cast<uint32_t>(stampIndex);
    NVChannel *detached = nullptr;
    {
        NVScopedLock guard(_stampAllocLock);
        if (_stampChannels[idx] == channel) {
            detached = _stampChannels[idx];
            _stampChannels[idx] = nullptr;
        }
    }
    if (detached) {
        detached->release();
    }
}

NVChannel *NVAccelerator::lookupChannelForStamp(int stampIndex) {
    if (!_stampAllocLock || stampIndex < 0 || static_cast<uint32_t>(stampIndex) >= kNVNumStamps) {
        return nullptr;
    }
    NVScopedLock guard(_stampAllocLock);
    NVChannel *ch = _stampChannels[static_cast<uint32_t>(stampIndex)];
    if (ch) {
        ch->retain();
    }
    return ch;
}

uint64_t NVAccelerator::channelWaitEpoch() const { return __atomic_load_n(&_channelWaitEpoch, __ATOMIC_ACQUIRE); }

void NVAccelerator::waitForChannelProgress(IOLock *ringLock, uint64_t epoch, uint64_t deadline) {
    __atomic_fetch_add(&_totalChannelWaiters, 1U, __ATOMIC_SEQ_CST);
    if (assert_wait_deadline(&_channelWaitEpoch, THREAD_UNINT, deadline) == THREAD_WAITING) {
        // Replay an interrupt between the caller's predicate check and wait registration.
        if (channelWaitEpoch() != epoch) {
            thread_wakeup(&_channelWaitEpoch);
        }
        IOLockUnlock(ringLock);
        thread_block(THREAD_CONTINUE_NULL);
        IOLockLock(ringLock);
    }
    __atomic_fetch_sub(&_totalChannelWaiters, 1U, __ATOMIC_RELEASE);
}

void NVAccelerator::wakeAllChannels() {
    // The interrupt filter cannot take the channel registry mutex or follow channel pointers.
    __atomic_fetch_add(&_channelWaitEpoch, 1ULL, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&_totalChannelWaiters, __ATOMIC_SEQ_CST) != 0U) {
        thread_wakeup(&_channelWaitEpoch);
    }
}

void NVAccelerator::recordChannelReset(int stampIndex) {
    auto *base = static_cast<volatile uint8_t *>(getStampCpuPtr());
    if (base == nullptr) {
        return;
    }
    if (stampIndex >= 0 && static_cast<uint32_t>(stampIndex) < kNVNumStamps) {
        const uint32_t off = kNVStampResetGenOffset + static_cast<uint32_t>(stampIndex) * sizeof(uint32_t);
        if (off + sizeof(uint32_t) <= _stampMemSize) {
            __atomic_fetch_add(reinterpret_cast<volatile uint32_t *>(base + off), 1U, __ATOMIC_RELEASE);
        }
    }
    uint32_t globalGen = 0;
    if (kNVGlobalResetGenOff + sizeof(uint32_t) <= _stampMemSize) {
        globalGen = __atomic_add_fetch(
            reinterpret_cast<volatile uint32_t *>(base + kNVGlobalResetGenOff), 1U, __ATOMIC_RELEASE);
    }
    if (_statusPage != nullptr) {
        uint32_t previous = __atomic_load_n(&_statusPage->channelResetGen, __ATOMIC_ACQUIRE);
        while (static_cast<int32_t>(globalGen - previous) > 0) {
            if (__atomic_compare_exchange_n(
                    &_statusPage->channelResetGen, &previous, globalGen, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                break;
            }
        }
    }
}

bool NVAccelerator::publishResetGenerationLocked() {
    const auto *base = static_cast<const uint8_t *>(getStampCpuPtr());
    if (!base || kNVGlobalResetGenOff + sizeof(uint32_t) > _stampMemSize)
        return false;
    const auto *reset = reinterpret_cast<const uint32_t *>(base + kNVGlobalResetGenOff);
    return setProperty("NVChannelResetGen", static_cast<uint64_t>(__atomic_load_n(reset, __ATOMIC_ACQUIRE)), 32);
}

void NVAccelerator::notifyChannelReset() {
    NVScopedLock properties(_propertyLock);
    if (!publishResetGenerationLocked())
        return;
    publishPropertyMirror();
    properties.unlock();
    messageClients(kIOMessageServicePropertyChange);
    NVScopedLock guard(_statusLock);
    publishPtimerLocked(0, 0);
    if (!_ptimerSuspended) {
        calibratePtimerLocked();
    }
}

void NVAccelerator::writeTelemetryStats(OSDictionary *dict) {
    GpuUse use(this);
    if (!use || dict == nullptr || _rmAdapter == nullptr) {
        return;
    }
    static_assert(sizeof(NVRMGpuTelemetry) == 80);
    NVRMGpuTelemetry tel {};
    if (nvrm_kpi_get_live_telemetry(_rmAdapter, &tel) != kIOReturnSuccess) {
        return;
    }

    if ((tel.validMask & NVRM_TELEMETRY_VALID_UTIL) != 0) {
        setDictNumber32(dict, "Device Utilization %", tel.gpuUtilPct);
        setDictNumber32(dict, "Memory Utilization %", tel.memUtilPct);
        setDictNumber32(dict, "NVDEC Utilization %", tel.nvdecUtilPct);
        setDictNumber32(dict, "NVENC Utilization %", tel.nvencUtilPct);
    }
    if ((tel.validMask & NVRM_TELEMETRY_VALID_CLOCKS) != 0) {
        if (tel.gpcClkKHz != 0) {
            setDictNumber32(dict, "Core Clock(MHz)", tel.gpcClkKHz / 1000U);
        }
        if (tel.dramClkKHz != 0) {
            setDictNumber32(dict, "Memory Clock(MHz)", tel.dramClkKHz / 1000U);
        }
    }
    if ((tel.validMask & NVRM_TELEMETRY_VALID_TEMP) != 0) {
        const int32_t tempC = tel.gpuTempMilliC / 1000;
        if (tempC >= 0) {
            setDictNumber32(dict, "Temperature(C)", static_cast<uint32_t>(tempC));
        }
    }
    if ((tel.validMask & NVRM_TELEMETRY_VALID_POWER) != 0) {
        const auto measured = tel.avgPowerMilliW ? tel.avgPowerMilliW : tel.instPowerMilliW;
        if (measured || tel.policyTgpMilliW)
            setDictNumber32(dict, "Total Power(mW)", measured ? measured : tel.policyTgpMilliW);
        if (tel.enforcedLimitMilliW)
            setDictNumber32(dict, "Power Limit(mW)", tel.enforcedLimitMilliW);
#ifdef DEBUG
        if (tel.avgPowerMilliW)
            setDictNumber32(dict, "Average Power(mW)", tel.avgPowerMilliW);
        if (tel.instPowerMilliW)
            setDictNumber32(dict, "Instantaneous Power(mW)", tel.instPowerMilliW);
        if (tel.policyTgpMilliW)
            setDictNumber32(dict, "Policy TGP(mW)", tel.policyTgpMilliW);
        if (tel.requestedLimitMilliW)
            setDictNumber32(dict, "Requested Power Limit(mW)", tel.requestedLimitMilliW);
#endif
    }
    if ((tel.validMask & NVRM_TELEMETRY_VALID_PSTATE) != 0 && tel.currentPstate != 0) {
        setDictNumber32(dict, "Performance State", static_cast<uint32_t>(__builtin_ctz(tel.currentPstate)));
    }
    if ((tel.validMask & NVRM_TELEMETRY_VALID_THROTTLE) != 0) {
        setDictNumber32(dict, "Throttle Reasons", tel.throttleReasons);
    }
    if ((tel.validMask & NVRM_TELEMETRY_VALID_VRAM) != 0 && tel.totalVramBytes != 0) {
        const uint64_t used =
            (tel.totalVramBytes >= tel.freeVramBytes) ? (tel.totalVramBytes - tel.freeVramBytes) : 0ULL;
        setDictNumber64(dict, "vramFreeBytes", tel.freeVramBytes);
        setDictNumber64(dict, "vramUsedBytes", used);
    }
#ifdef DEBUG
    uint64_t reserved = 0, total = 0, available = 0, largest = UINT64_MAX;
    if (nvrm_kpi_get_bar1_usage(_rmAdapter, &reserved, &total, &available, &largest)) {
        setDictNumber64(dict, "BAR1 RM total bytes", total);
        setDictNumber64(dict, "BAR1 RM available bytes", available);
    }
    if (largest != UINT64_MAX) {
        setDictNumber64(dict, "BAR1 RM largest free bytes", largest);
    }
    setDictNumber64(dict, "BAR1 WC reserved bytes", reserved);
    bool acPlugged = true;
    bool batteryPresent = false;
    if (nvrm_kpi_get_power_source(_rmAdapter, &acPlugged, &batteryPresent))
        setDictNumber32(dict, "PowerSourceAC", acPlugged ? 1U : 0U);
    setDictNumber32(dict, "BatteryPresent", batteryPresent ? 1U : 0U);
    if (tel.validMask & NVRM_TELEMETRY_NOTEBOOK_DIAGNOSTICS) {
        // Sample each owner independently. Missing data means the lock was busy.
        if (IOLockTryLock(_stampAllocLock)) {
            // Stop may already have released the service reference while this reader is pinned.
            const bool active = !__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE);
            const uint32_t producers = active ? _gpuUsers - 2U : 0;
            uint32_t channels = 0;
            for (auto *channel : _stampChannels)
                channels += channel != nullptr;
            IOLockUnlock(_stampAllocLock);
            if (active)
                setDictNumber32(dict, "Other GPU users", producers);
            setDictNumber32(dict, "Registered GPU channels", channels);
        }
        if (IOLockTryLock(_mappingLock)) {
            const uint32_t operations = _externalMapOperations;
            const bool video = _deferredVideo != nullptr;
            uint32_t users = 0, apertures = 0;
            for (auto *res = _bar1Resources; res; res = res->_bar1Next) {
                users += res->_bar1UserDesc != nullptr;
                apertures += res->_apertureDesc != nullptr;
            }
            IOLockUnlock(_mappingLock);
            setDictNumber32(dict, "Active map operations", operations);
            setDictNumber32(dict, "Deferred video teardown", video);
            setDictNumber32(dict, "BAR1 user descriptors", users);
            setDictNumber32(dict, "BAR1 aperture descriptors", apertures);
        }
        if (IOLockTryLock(_pagingLock)) {
            const auto outstanding = _pagingRetireTail - _pagingRetireHead;
            IOLockUnlock(_pagingLock);
            setDictNumber64(dict, "Pending paging retirements", outstanding);
        }
    }
    setDictNumber64(dict, "Paging mapping cache hits", __atomic_load_n(&_sysPagingCacheHits, __ATOMIC_RELAXED));
    setDictNumber64(dict,
                    "Paging mappings retained on promotion",
                    __atomic_load_n(&_sysPagingPromotionsRetained, __ATOMIC_RELAXED));
#endif
}

void NVAccelerator::rcRecoveryAction(OSObject *owner, IOInterruptEventSource *sender, int count) {
    (void)sender;
    (void)count;
    auto *self = OSDynamicCast(NVAccelerator, owner);
    if (self != nullptr) {
        self->handleRcError();
    }
}

void NVAccelerator::scheduleRcRecovery() {
    if (_rcEventSource != nullptr) {
        _rcEventSource->interruptOccurred(nullptr, this, 0);
    }
}

bool NVAccelerator::canAdmitVramAllocation(uint64_t bytes) {
    return hasVramCapacity(bytes) || (trimVram(true) && hasVramCapacity(bytes));
}

IOReturn NVAccelerator::allocateVramBacking(uint64_t bytes,
                                            uint32_t flags,
                                            NVRMMemoryHandle **rm,
                                            NVRMMemoryDesc *desc) {
    if (__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE) || !canAdmitVramAllocation(bytes))
        return kIOReturnNoMemory;
    IOReturn rc = nvrm_kpi_alloc_memory(_rmAdapter, bytes, flags, rm, desc);
    if (rc == kIOReturnNoMemory && trimVram(true))
        rc = nvrm_kpi_alloc_memory(_rmAdapter, bytes, flags, rm, desc);
    return rc;
}

bool NVAccelerator::hasVramCapacity(uint64_t bytes) const {
    if (bytes == 0) {
        return false;
    }
    constexpr uint64_t kVramReserveBytes = 128ULL * 1024ULL * 1024ULL;
    if (_rmAdapter != nullptr) {
        NVRMGpuTelemetry tel {};
        if (nvrm_kpi_get_telemetry(_rmAdapter, &tel) == kIOReturnSuccess &&
            (tel.validMask & NVRM_TELEMETRY_VALID_VRAM) != 0 &&
            tel.totalVramBytes > 0) {
            constexpr uint64_t kLiveReserveBytes = 64ULL * 1024ULL * 1024ULL;
            return (tel.freeVramBytes > kLiveReserveBytes) && (bytes <= tel.freeVramBytes - kLiveReserveBytes);
        }
    }
    // Without a RAM or heap measurement, let RM decide whether the allocation fits.
    if (!_gpuInfo.vramSizeBytes)
        return true;
    if (_gpuInfo.vramSizeBytes <= kVramReserveBytes) {
        return false;
    }
    const uint64_t used = __atomic_load_n(&_vramAllocatedBytes, __ATOMIC_ACQUIRE);
    const uint64_t limit = _gpuInfo.vramSizeBytes - kVramReserveBytes;
    return (used < limit) && (bytes <= limit - used);
}

void NVAccelerator::accountVramAlloc(uint64_t bytes) {
    if (bytes > 0) {
        __atomic_fetch_add(&_vramAllocatedBytes, bytes, __ATOMIC_RELAXED);
    }
}

void NVAccelerator::accountVramFree(uint64_t bytes) {
    if (bytes == 0) {
        return;
    }
    uint64_t cur = __atomic_load_n(&_vramAllocatedBytes, __ATOMIC_RELAXED);
    while (cur > 0) {
        const uint64_t next = (cur > bytes) ? (cur - bytes) : 0ULL;
        if (__atomic_compare_exchange_n(&_vramAllocatedBytes, &cur, next, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            break;
        }
    }
}

bool NVAccelerator::unmapImport(IOAccelMemory *backing,
                                NVRMMemoryHandle *memory,
                                NVRMVASpaceHandle *vaspace,
                                uint64_t va) {
    const bool accepted = nvrm_kpi_unmap_gpu_va_checked(_rmAdapter, vaspace, memory, va) == kIOReturnSuccess;
    if (!backing || !nvrm_kpi_has_gpu_mappings(_rmAdapter, memory))
        return accepted;

    // An RM import describes pages but does not own their IOAccel wire or DMA command.
    backing->retain();
    const bool pinned = backing->prepare();
    auto *entry = pinned ? static_cast<PendingImport *>(IOMalloc(sizeof(PendingImport))) : nullptr;
    NVScopedLock guard(_sysPagingCacheLock);
    if (!nvrm_kpi_has_gpu_mappings(_rmAdapter, memory)) {
        // Resume drained the translation while the caller still held its original wire.
        guard.unlock();
        if (entry)
            IOFree(entry, sizeof(*entry));
        if (pinned)
            backing->complete();
        backing->release();
        return accepted;
    }
    if (auto *sys = OSDynamicCast(NVSysMemory, backing))
        ++sys->_pendingUnmaps;
    if (!entry) {
        NVGFX_LOG("Cannot track pending GPU unmap, retaining imported memory until reboot");
        return false;
    }
    nvrm_kpi_retain_memory(memory);
    if (vaspace)
        nvrm_kpi_vaspace_retain(vaspace);
    *entry = PendingImport {_pendingImports, backing, memory, vaspace, accepted ? 0 : va};
    _pendingImports = entry;
    return accepted;
}

bool NVAccelerator::drainImports() {
    NVScopedLock guard(_sysPagingCacheLock);
    auto *pending = _pendingImports;
    _pendingImports = nullptr;
    guard.unlock();
    while (pending) {
        auto *entry = pending;
        pending = entry->next;
        if (entry->retryVa && nvrm_kpi_unmap_gpu_va_checked(
                                  _rmAdapter, entry->vaspace, entry->memory, entry->retryVa) == kIOReturnSuccess)
            entry->retryVa = 0;
        if (nvrm_kpi_has_gpu_mappings(_rmAdapter, entry->memory)) {
            guard.lock();
            entry->next = _pendingImports;
            _pendingImports = entry;
            guard.unlock();
            continue;
        }
        nvrm_kpi_release_memory(_rmAdapter, entry->memory);
        if (entry->vaspace)
            nvrm_kpi_vaspace_free(_rmAdapter, entry->vaspace);
        entry->backing->complete();
        if (auto *sys = OSDynamicCast(NVSysMemory, entry->backing)) {
            guard.lock();
            --sys->_pendingUnmaps;
            guard.unlock();
        }
        entry->backing->release();
        IOFree(entry, sizeof(*entry));
    }
    guard.lock();
    return !_pendingImports;
}

void NVAccelerator::releasePagingSlot(NVPagingSlot &slot) {
    if (_rmAdapter != nullptr && slot.rmMem != nullptr && !slot.cachedSysPin) {
        if (slot.gpuVa != 0 && !slot.cachedPagingVa) {
            if (slot.accelMem)
                unmapImport(slot.accelMem, slot.rmMem, nullptr, slot.gpuVa);
            else
                nvrm_kpi_unmap_gpu_va(_rmAdapter, nullptr, slot.rmMem, slot.gpuVa);
        }
        if (slot.accelMem != nullptr) {
            nvrm_kpi_free_memory(_rmAdapter, slot.rmMem);
        } else {
            nvrm_kpi_release_memory(_rmAdapter, slot.rmMem);
        }
    }
    if (slot.slabSlot) {
        NVScopedLock guard(_vramSlabLock);
        auto &slab = _vramSlabs[slot.slabSlot - 1];
        --slab.pagingPins;
        if (!slab.pagingPins && !slab.live && slab.discard) {
            guard.unlock();
            trimVram(false);
        }
    }
    if (slot.accelMem != nullptr) {
        if (slot.cachedSysPin) {
            releaseSysPagingPin(static_cast<NVSysMemory *>(slot.accelMem));
        } else {
            slot.accelMem->complete();
        }
        slot.accelMem->release();
    }
    memset(&slot, 0, sizeof(slot));
}

bool NVAccelerator::finishPagingCopy(NVPagingSlot &first, NVPagingSlot &second, bool submitted) {
    const bool trim = first.trimCache || second.trimCache;
    if (!submitted) {
        releasePagingSlot(second);
        releasePagingSlot(first);
    }
    // The retire ring pins both submitted mappings while unrelated idle mappings are torn down.
    if (trim) {
        evictSysPagingOverBudget();
    }
    return submitted;
}

void NVAccelerator::releasePagingRetireEntries(NVPagingRetireOp *ops, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        releasePagingSlot(ops[i].slots[0]);
        releasePagingSlot(ops[i].slots[1]);
        ops[i].active = false;
    }
}

uint32_t NVAccelerator::collectRetiredPagingOpsLocked(NVPagingRetireOp *outOps, uint32_t maxOps) {
    if (_pagingChannel == nullptr || _pagingRetireHead == _pagingRetireTail) {
        return 0;
    }
    const uint32_t curStamp = _pagingChannel->getCompletedStamp();
    uint32_t collected = 0;
    while (_pagingRetireHead != _pagingRetireTail && collected < maxOps) {
        NVPagingRetireOp &op = _pagingRetireRing[_pagingRetireHead & (kPagingRetireRingSize - 1U)];
        if (op.active && static_cast<int32_t>(curStamp - op.stampValue) < 0) {
            break;
        }
        if (op.active) {
            if (op.stageEndTotal > _pagingStageRetiredTotal) {
                _pagingStageRetiredTotal = op.stageEndTotal;
            }
            if (op.scrub) {
                const bool completed = _pagingChannel->stampCompletedByHardware(op.stampValue);
                NVScopedLock guard(_vramSlabLock);
                op.scrub->finishScrub(completed);
            }
            outOps[collected++] = op;
            memset(&op, 0, sizeof(op));
        }
        ++_pagingRetireHead;
    }
    return collected;
}

void NVAccelerator::flushCompletedPagingOpsLocked() {
    NVPagingRetireOp batch[kPagingRetireBatch];
    for (;;) {
        const uint32_t count = collectRetiredPagingOpsLocked(batch, kPagingRetireBatch);
        if (count == 0) {
            break;
        }
        IOLockUnlock(_pagingLock);
        releasePagingRetireEntries(batch, count);
        IOLockLock(_pagingLock);
    }
}

bool NVAccelerator::waitForPendingPagingMemLocked(IOAccelMemory *mem) {
    if (mem == nullptr || _pagingChannel == nullptr) {
        return false;
    }
    bool found = false;
    uint32_t targetStamp = 0;
    for (uint64_t idx = _pagingRetireHead; idx != _pagingRetireTail; ++idx) {
        const NVPagingRetireOp &op = _pagingRetireRing[idx & (kPagingRetireRingSize - 1U)];
        if (op.active && (op.slots[0].accelMem == mem || op.slots[1].accelMem == mem)) {
            if (!found || static_cast<int32_t>(op.stampValue - targetStamp) > 0) {
                targetStamp = op.stampValue;
                found = true;
            }
        }
    }
    if (!found) {
        return true;
    }
    IOLockUnlock(_pagingLock);
    const IOReturn rc = _pagingChannel->waitForStampValue(targetStamp);
    if (rc == kIOReturnTimeout) {
        NVGFX_LOG("NVAccelerator: drainPagingForRmMemory timed out; resetting paging channel");
        _pagingChannel->restart();
    }
    IOLockLock(_pagingLock);
    flushCompletedPagingOpsLocked();
    return rc == kIOReturnSuccess;
}

bool NVAccelerator::reservePagingStageLocked(uint32_t bytes, uint32_t *outRingOff, uint64_t *outEndTotal) {
    if (_pagingStageCpu == nullptr ||
        _pagingStageGpuVa == 0 ||
        bytes == 0 ||
        bytes > kPagingStageRingBytes ||
        outRingOff == nullptr ||
        outEndTotal == nullptr) {
        return false;
    }
    const uint32_t aligned = (bytes + kPagingStageAlign - 1U) & ~(kPagingStageAlign - 1U);
    if (aligned > kPagingStageRingBytes) {
        return false;
    }

    for (;;) {
        if (__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE)) {
            return false;
        }
        uint64_t put = _pagingStagePutTotal;
        uint32_t off = static_cast<uint32_t>(put & (kPagingStageRingBytes - 1U));
        if (off + aligned > kPagingStageRingBytes) {
            put += static_cast<uint64_t>(kPagingStageRingBytes - off);
            off = 0;
        }
        const uint64_t endTotal = put + static_cast<uint64_t>(aligned);
        if ((endTotal - _pagingStageRetiredTotal) <= kPagingStageRingBytes &&
            (_pagingRetireTail - _pagingRetireHead) < kPagingRetireRingSize) {
            *outRingOff = off;
            *outEndTotal = endTotal;
            return true;
        }
        if (_pagingRetireHead == _pagingRetireTail) {
            _pagingStageRetiredTotal = _pagingStagePutTotal;
            continue;
        }
        if (!waitForPagingRetireProgressLocked("stage")) {
            return false;
        }
    }
}

void NVAccelerator::linkSysPagingLocked(NVSysMemory *sysMem, bool reused) {
    if (sysMem == nullptr || sysMem->_pagingCached) {
        return;
    }
    const bool pressure = _sysPagingCacheCount >= kSysPagingMaxEntries ||
                          _sysPagingCacheBytes + sysMem->_pagingMappedBytes > kSysPagingMaxTotalBytes;
    // Resist one-pass scans, but admit every fourth miss at the front so a new working set can replace old entries.
    const bool cold = !reused && pressure && (++_sysPagingPressureMisses % 4u != 0);
    auto *prev = cold ? _sysPagingCacheTail : nullptr;
    auto *next = cold ? nullptr : _sysPagingCacheHead;
    sysMem->_pagingCachePrev = prev;
    sysMem->_pagingCacheNext = next;
    if (prev) {
        prev->_pagingCacheNext = sysMem;
    } else {
        _sysPagingCacheHead = sysMem;
    }
    if (next) {
        next->_pagingCachePrev = sysMem;
    } else {
        _sysPagingCacheTail = sysMem;
    }
    sysMem->_pagingCached = true;
    ++_sysPagingCacheCount;
    _sysPagingCacheBytes += sysMem->_pagingMappedBytes;
}

void NVAccelerator::unlinkSysPagingLocked(NVSysMemory *sysMem) {
    if (sysMem == nullptr || !sysMem->_pagingCached) {
        return;
    }
    if (sysMem->_pagingCachePrev != nullptr) {
        sysMem->_pagingCachePrev->_pagingCacheNext = sysMem->_pagingCacheNext;
    } else if (_sysPagingCacheHead == sysMem) {
        _sysPagingCacheHead = sysMem->_pagingCacheNext;
    }
    if (sysMem->_pagingCacheNext != nullptr) {
        sysMem->_pagingCacheNext->_pagingCachePrev = sysMem->_pagingCachePrev;
    } else if (_sysPagingCacheTail == sysMem) {
        _sysPagingCacheTail = sysMem->_pagingCachePrev;
    }
    sysMem->_pagingCachePrev = nullptr;
    sysMem->_pagingCacheNext = nullptr;
    sysMem->_pagingCached = false;
    if (_sysPagingCacheCount > 0) {
        --_sysPagingCacheCount;
    }
    _sysPagingCacheBytes = (_sysPagingCacheBytes >= sysMem->_pagingMappedBytes)
                               ? (_sysPagingCacheBytes - sysMem->_pagingMappedBytes)
                               : 0ULL;
}

bool NVAccelerator::isSysPagingCached(NVSysMemory *sysMem) {
    if (sysMem == nullptr || _sysPagingCacheLock == nullptr) {
        return false;
    }
    IOLockLock(_sysPagingCacheLock);
    const bool hit = (_sysPagingCacheEnabled &&
                      sysMem->_pagingCached &&
                      !sysMem->_pagingCacheClosed &&
                      sysMem->_pagingRmMem != nullptr &&
                      sysMem->_pagingGpuVa != 0);
    IOLockUnlock(_sysPagingCacheLock);
    return hit;
}

void NVAccelerator::releaseSysPagingPin(NVSysMemory *sysMem) {
    if (sysMem == nullptr || _sysPagingCacheLock == nullptr) {
        return;
    }
    IOLockLock(_sysPagingCacheLock);
    if (sysMem->_pagingActivePins)
        --sysMem->_pagingActivePins;
    const bool retire = !sysMem->_pagingActivePins && !sysMem->_pagingCached;
    IOLockUnlock(_sysPagingCacheLock);
    if (retire)
        evictSysPagingCacheEntry(sysMem, false);
}

void NVAccelerator::finishSysPagingPromotion(NVSysMemory *sysMem, IOAccelSysMemory *shadow) {
    if (sysMem == shadow && _sysPagingCacheLock != nullptr) {
        const uint64_t length = sysMem->getLength();
        IOLockLock(_sysPagingCacheLock);
        const bool keep = _sysPagingCacheEnabled &&
                          sysMem->_pagingCached &&
                          sysMem->_pagingHasCacheRef &&
                          sysMem->_pagingActivePins == 0 &&
                          !sysMem->_pagingCacheClosed &&
                          !sysMem->_pagingTeardownOwner &&
                          sysMem->_pagingRmMem &&
                          sysMem->_pagingGpuVa &&
                          length != 0 &&
                          sysMem->_pagingMappedBytes >= length &&
                          _sysPagingCacheBytes <= kSysPagingMaxTotalBytes &&
                          _sysPagingCacheCount <= kSysPagingMaxEntries;
#ifdef DEBUG
        if (keep) {
            __atomic_add_fetch(&_sysPagingPromotionsRetained, 1ULL, __ATOMIC_RELAXED);
        }
#endif
        IOLockUnlock(_sysPagingCacheLock);
        if (keep) {
            return;
        }
    }
    evictSysPagingCacheEntry(sysMem, false);
}

void NVAccelerator::reopenSysPagingCacheEntry(NVSysMemory *sysMem) {
    if (sysMem == nullptr || _sysPagingCacheLock == nullptr) {
        return;
    }
    IOLockLock(_sysPagingCacheLock);
    sysMem->_pagingCacheClosed = false;
    sysMem->_pagingTouchCount = 0;
    IOLockUnlock(_sysPagingCacheLock);
}

bool NVAccelerator::evictSysPagingCacheEntry(NVSysMemory *sysMem, bool closeCache) {
    if (!sysMem || !_sysPagingCacheLock)
        return true;
    NVScopedLock guard(_sysPagingCacheLock);
    if (closeCache)
        sysMem->_pagingCacheClosed = true;
    ++sysMem->_pagingCacheGen;
    unlinkSysPagingLocked(sysMem);
    // The last pin performs teardown. A purge must not race an unsubmitted transfer or another complete().
    if (sysMem->_pagingActivePins) {
        auto *rm = sysMem->_pagingRmMem;
        nvrm_kpi_retain_memory(rm);
        guard.unlock();
        drainPagingForRmMemory(rm);
        nvrm_kpi_release_memory(_rmAdapter, rm);
        guard.lock();
    }
    if (sysMem->_pagingActivePins)
        return false;
    if (sysMem->_pagingTeardownOwner)
        return sysMem->_pagingTeardownOwner == current_thread();

    NVRMMemoryHandle *oldRm = sysMem->_pagingRmMem;
    if (!oldRm)
        return !sysMem->_pendingUnmaps;
    const uint64_t oldVa = sysMem->_pagingGpuVa;
    const bool hadCacheRef = sysMem->_pagingHasCacheRef;
    sysMem->_pagingRmMem = nullptr;
    sysMem->_pagingGpuVa = 0;
    sysMem->_pagingMappedBytes = 0;
    sysMem->_pagingHasCacheRef = false;
    sysMem->_pagingTeardownOwner = current_thread();
    guard.unlock();

    if (_rmAdapter != nullptr) {
        if (oldVa != 0) {
            unmapImport(sysMem, oldRm, nullptr, oldVa);
        }
        nvrm_kpi_free_memory(_rmAdapter, oldRm);
    }
    sysMem->complete();

    guard.lock();
    sysMem->_pagingTeardownOwner = nullptr;
    const bool detached = !sysMem->_pendingUnmaps;
    guard.unlock();

    if (hadCacheRef)
        sysMem->release();
    return detached;
}

void NVAccelerator::evictSysPagingOverBudget() {
    if (_sysPagingCacheLock == nullptr) {
        return;
    }
    NVSysMemory *victims[kSysPagingEvictBatch];
    for (;;) {
        uint32_t count = 0;
        IOLockLock(_sysPagingCacheLock);
        if (_sysPagingCacheCount <= kSysPagingMaxEntries && _sysPagingCacheBytes <= kSysPagingMaxTotalBytes) {
            IOLockUnlock(_sysPagingCacheLock);
            break;
        }
        NVSysMemory *cur = _sysPagingCacheTail;
        while (cur != nullptr &&
               count < kSysPagingEvictBatch &&
               (_sysPagingCacheCount > kSysPagingMaxEntries || _sysPagingCacheBytes > kSysPagingMaxTotalBytes)) {
            NVSysMemory *prev = cur->_pagingCachePrev;
            if (cur->_pagingActivePins == 0 && !cur->_pagingTeardownOwner) {
                cur->retain();
                unlinkSysPagingLocked(cur);
                victims[count++] = cur;
            }
            cur = prev;
        }
        IOLockUnlock(_sysPagingCacheLock);
        if (count == 0) {
            break;
        }
        for (uint32_t i = 0; i < count; ++i) {
            evictSysPagingCacheEntry(victims[i], false);
            victims[i]->release();
        }
    }
}

void NVAccelerator::flushSysPagingCache(bool disableFuture) {
    if (_sysPagingCacheLock == nullptr) {
        return;
    }
    NVSysMemory *batch[kSysPagingEvictBatch];
    for (;;) {
        uint32_t count = 0;
        IOLockLock(_sysPagingCacheLock);
        if (disableFuture) {
            _sysPagingCacheEnabled = false;
        }
        while (_sysPagingCacheTail != nullptr && count < kSysPagingEvictBatch) {
            NVSysMemory *victim = _sysPagingCacheTail;
            victim->retain();
            unlinkSysPagingLocked(victim);
            batch[count++] = victim;
        }
        IOLockUnlock(_sysPagingCacheLock);
        if (count == 0) {
            break;
        }
        for (uint32_t i = 0; i < count; ++i) {
            evictSysPagingCacheEntry(batch[i], disableFuture);
            batch[i]->release();
        }
    }
}

bool NVAccelerator::getOrCacheSysPagingSlot(NVSysMemory *sysMem, uint64_t fullBytes, NVPagingSlot *outSlot) {
    if (sysMem == nullptr ||
        outSlot == nullptr ||
        _rmAdapter == nullptr ||
        _sysPagingCacheLock == nullptr ||
        fullBytes == 0 ||
        fullBytes > kSysPagingMaxEntryBytes) {
        return false;
    }

    uint32_t startGen = 0;
    IOLockLock(_sysPagingCacheLock);
    if (!_sysPagingCacheEnabled || sysMem->_pagingCacheClosed) {
        IOLockUnlock(_sysPagingCacheLock);
        return false;
    }
    if (sysMem->_pagingCached &&
        sysMem->_pagingRmMem != nullptr &&
        sysMem->_pagingGpuVa != 0 &&
        sysMem->_pagingMappedBytes >= fullBytes) {
        unlinkSysPagingLocked(sysMem);
        linkSysPagingLocked(sysMem, true);
        ++sysMem->_pagingActivePins;
        NVRMMemoryHandle *rm = sysMem->_pagingRmMem;
#ifdef DEBUG
        __atomic_add_fetch(&_sysPagingCacheHits, 1ULL, __ATOMIC_RELAXED);
#endif
        const uint64_t va = sysMem->_pagingGpuVa;
        sysMem->retain();
        IOLockUnlock(_sysPagingCacheLock);

        outSlot->rmMem = rm;
        outSlot->gpuVa = va;
        outSlot->baseByteOff = 0;
        outSlot->accelMem = sysMem;
        outSlot->cachedPagingVa = true;
        outSlot->cachedSysPin = true;
        return true;
    }
    if (sysMem->_pagingTeardownOwner) {
        IOLockUnlock(_sysPagingCacheLock);
        return false;
    }
    startGen = sysMem->_pagingCacheGen;
    IOLockUnlock(_sysPagingCacheLock);

    sysMem->retain();
    if (!sysMem->prepare()) {
        sysMem->release();
        return false;
    }

    uint64_t *physPages = nullptr;
    uint32_t pageCount = 0;
    if (!nvExtractPagesFromAccelMemory(sysMem, fullBytes, &physPages, &pageCount)) {
        sysMem->complete();
        sysMem->release();
        return false;
    }

    NVRMMemoryHandle *sysRm = nullptr;
    const uint32_t importFlags = nvSysMemoryImportFlags(sysMem);
    const IOReturn importRc = nvrm_kpi_import_phys_memory_owned(_rmAdapter, physPages, pageCount, importFlags, &sysRm);
    if (importRc != kIOReturnSuccess || sysRm == nullptr) {
        sysMem->complete();
        sysMem->release();
        return false;
    }

    uint64_t gpuVa = 0;
    const uint64_t mappedBytes = static_cast<uint64_t>(pageCount) << 12;
    const IOReturn mapRc = nvrm_kpi_map_gpu_va(_rmAdapter, nullptr, sysRm, 0, 0, mappedBytes, 0, &gpuVa);
    if (mapRc != kIOReturnSuccess || gpuVa == 0) {
        nvrm_kpi_free_memory(_rmAdapter, sysRm);
        sysMem->complete();
        sysMem->release();
        return false;
    }

    bool duplicateCached = false;
    IOLockLock(_sysPagingCacheLock);
    if (_sysPagingCacheEnabled &&
        !sysMem->_pagingCacheClosed &&
        !sysMem->_pagingTeardownOwner &&
        sysMem->_pagingCacheGen == startGen) {
        if (sysMem->_pagingCached &&
            sysMem->_pagingRmMem != nullptr &&
            sysMem->_pagingGpuVa != 0 &&
            sysMem->_pagingMappedBytes >= fullBytes) {
            unlinkSysPagingLocked(sysMem);
            linkSysPagingLocked(sysMem, true);
            ++sysMem->_pagingActivePins;
            outSlot->rmMem = sysMem->_pagingRmMem;
            outSlot->gpuVa = sysMem->_pagingGpuVa;
            outSlot->baseByteOff = 0;
            outSlot->accelMem = sysMem;
            outSlot->cachedPagingVa = true;
            outSlot->cachedSysPin = true;
            sysMem->retain();
            duplicateCached = true;
        } else if (sysMem->_pagingRmMem == nullptr) {
            sysMem->_pagingRmMem = sysRm;
            sysMem->_pagingGpuVa = gpuVa;
            sysMem->_pagingMappedBytes = mappedBytes;
            sysMem->_pagingHasCacheRef = true;
            sysMem->retain();
            linkSysPagingLocked(sysMem, false);
            ++sysMem->_pagingActivePins;
            outSlot->rmMem = sysRm;
            outSlot->gpuVa = gpuVa;
            outSlot->baseByteOff = 0;
            outSlot->accelMem = sysMem;
            outSlot->cachedPagingVa = true;
            outSlot->cachedSysPin = true;
            outSlot->trimCache =
                _sysPagingCacheCount > kSysPagingMaxEntries || _sysPagingCacheBytes > kSysPagingMaxTotalBytes;
            IOLockUnlock(_sysPagingCacheLock);
            return true;
        }
    }
    IOLockUnlock(_sysPagingCacheLock);

    if (duplicateCached) {
        unmapImport(sysMem, sysRm, nullptr, gpuVa);
        nvrm_kpi_free_memory(_rmAdapter, sysRm);
        sysMem->complete();
        sysMem->release();
        return true;
    }

    outSlot->rmMem = sysRm;
    outSlot->gpuVa = gpuVa;
    outSlot->baseByteOff = 0;
    outSlot->accelMem = sysMem;
    outSlot->cachedPagingVa = false;
    outSlot->cachedSysPin = false;
    return true;
}

bool NVAccelerator::preparePagingSlot(IOAccelMemory *accelMem,
                                      NVRMMemoryHandle *vidRm,
                                      bool isSysmem,
                                      uint64_t mapStartOff,
                                      uint64_t mapBytes,
                                      NVPagingSlot *outSlot) {
    if (outSlot == nullptr || _rmAdapter == nullptr || mapBytes == 0) {
        return false;
    }
    memset(outSlot, 0, sizeof(*outSlot));

    if (!isSysmem && vidRm != nullptr) {
        uint64_t gpuVa = 0;
        if (auto *vidMem = OSDynamicCast(NVVidMemory, accelMem)) {
            if (!vidMem->acquirePagingGpuVa(vidRm, &gpuVa, outSlot->slabSlot) || gpuVa == 0) {
                return false;
            }
            outSlot->pagingTag = vidMem->getPagingTag();
            outSlot->cachedPagingVa = true;
        } else {
            const IOReturn mapRc = nvrm_kpi_map_gpu_va(_rmAdapter, nullptr, vidRm, 0, 0, mapBytes, 0, &gpuVa);
            if (mapRc != kIOReturnSuccess || gpuVa == 0) {
                return false;
            }
        }
        nvrm_kpi_retain_memory(vidRm);
        outSlot->rmMem = vidRm;
        outSlot->gpuVa = gpuVa;
        return true;
    }

    if (accelMem == nullptr) {
        return false;
    }
    if (auto *nvSys = OSDynamicCast(NVSysMemory, accelMem)) {
        const uint64_t fullBytes = nvSys->getLength();
        if (fullBytes > 0 &&
            fullBytes <= kSysPagingMaxEntryBytes &&
            mapStartOff <= fullBytes &&
            mapBytes <= fullBytes - mapStartOff &&
            getOrCacheSysPagingSlot(nvSys, fullBytes, outSlot)) {
            return true;
        }
    }
    accelMem->retain();
    // Keep sysmem wired until the transfer retires.
    if (!accelMem->prepare()) {
        accelMem->release();
        return false;
    }

    uint64_t *physPages = nullptr;
    uint32_t pageCount = 0;
    uint64_t baseByteOff = 0;
    if (!nvExtractPageRangeFromAccelMemory(accelMem, mapStartOff, mapBytes, &physPages, &pageCount, &baseByteOff)) {
        accelMem->complete();
        accelMem->release();
        return false;
    }

    NVRMMemoryHandle *sysRm = nullptr;
    const uint32_t importFlags = nvSysMemoryImportFlags(accelMem);
    const IOReturn importRc = nvrm_kpi_import_phys_memory_owned(_rmAdapter, physPages, pageCount, importFlags, &sysRm);
    if (importRc != kIOReturnSuccess || sysRm == nullptr) {
        accelMem->complete();
        accelMem->release();
        return false;
    }

    uint64_t gpuVa = 0;
    const IOReturn mapRc =
        nvrm_kpi_map_gpu_va(_rmAdapter, nullptr, sysRm, 0, 0, static_cast<uint64_t>(pageCount) << 12, 0, &gpuVa);
    if (mapRc != kIOReturnSuccess || gpuVa == 0) {
        nvrm_kpi_free_memory(_rmAdapter, sysRm);
        accelMem->complete();
        accelMem->release();
        return false;
    }

    outSlot->rmMem = sysRm;
    outSlot->gpuVa = gpuVa;
    outSlot->baseByteOff = baseByteOff;
    outSlot->accelMem = accelMem;
    outSlot->cachedPagingVa = false;
    outSlot->cachedSysPin = false;
    return true;
}

bool NVAccelerator::submitPagingZero(NVVidMemory *vidMem,
                                     NVRMMemoryHandle *vidRm,
                                     uint64_t sizeBytes,
                                     const IOAccelEvent *waitEv,
                                     IOAccelEvent *outStampEv) {
    GpuUse submission(this);
    if (!submission ||
        _pagingChannel == nullptr ||
        _pagingLock == nullptr ||
        _rmAdapter == nullptr ||
        vidRm == nullptr ||
        sizeBytes == 0) {
        return false;
    }

    NVPagingSlot dstSlot {};
    if (!preparePagingSlot(vidMem, vidRm, false, 0ULL, sizeBytes, &dstSlot)) {
        return false;
    }

    IOLockLock(_pagingLock);
    flushCompletedPagingOpsLocked();
    while ((_pagingRetireTail - _pagingRetireHead) >= kPagingRetireRingSize) {
        if (!waitForPagingRetireProgressLocked("zero")) {
            IOLockUnlock(_pagingLock);
            releasePagingSlot(dstSlot);
            return false;
        }
    }

    vendevtBarrierRec barrier {};
    if (waitEv != nullptr && _eventMachine != nullptr) {
        IOAccelEvent filtered {};
        _eventMachine->initEvent(&filtered);
        _pagingChannel->mergeEventExcluding(const_cast<IOAccelEvent *>(waitEv), &filtered);
        _pagingChannel->writeEventBarrierCommand(nullptr, &filtered, &barrier);
    }
    if (__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE)) {
        IOLockUnlock(_pagingLock);
        releasePagingSlot(dstSlot);
        return false;
    }

    _pagingChannel->incrementStamp();
    vendevtCommandRec stampRec {};
    stampRec.stampIndex = -1;
    _pagingChannel->writeStampCommand(nullptr, &stampRec);

    const IOReturn rc = _pagingChannel->emitPagingZero(dstSlot.gpuVa, sizeBytes, &barrier, &stampRec);
    if (rc == kIOReturnSuccess) {
        if (outStampEv != nullptr) {
            _pagingChannel->setEventStamp(outStampEv);
        }
        NVPagingRetireOp &entry = _pagingRetireRing[_pagingRetireTail & (kPagingRetireRingSize - 1U)];
        memset(&entry, 0, sizeof(entry));
        entry.active = true;
        entry.stampValue = stampRec.value;
        entry.slots[0] = dstSlot;
        ++_pagingRetireTail;
    }
    IOLockUnlock(_pagingLock);

    if (rc != kIOReturnSuccess) {
        if (stampRec.stampIndex >= 0) {
            _pagingChannel->abortUnsentStamp(stampRec.value);
        }
        releasePagingSlot(dstSlot);
        return false;
    }
    return true;
}

bool NVAccelerator::NVVramSlab::take(uint32_t count, VramAllocation &out) {
    if (discard || !count || count > pages - live - dirty)
        return false;
    constexpr uint32_t bigPages = kVramBigPageBytes / kVramPageBytes;
    const uint32_t alignment = count >= bigPages ? bigPages : 1;
    for (uint32_t first = 0; first + count <= pages;) {
        uint32_t i = first;
        while (i < first + count && state[i] == Page::Clean)
            ++i;
        if (i == first + count) {
            for (i = first; i < first + count; ++i)
                state[i] = Page::Live;
            live += count;
            out = backing;
            out.offset = first * kVramPageBytes;
            out.pagingVa += out.offset;
            out.desc.sizeBytes = pages == 1 ? backing.desc.sizeBytes : count * kVramPageBytes;
            return true;
        }
        first = (i / alignment + 1) * alignment;
    }
    return false;
}

uint32_t NVAccelerator::NVVramSlab::beginScrub(NVPagingZeroRange *ranges) {
    uint32_t count = 0;
    for (uint32_t i = 0; i < pages && count < kScrubRanges;) {
        if (state[i] != Page::Dirty) {
            ++i;
            continue;
        }
        const uint32_t first = i;
        do {
            state[i++] = Page::Scrubbing;
        } while (i < pages && state[i] == Page::Dirty);
        const uint64_t length = pages == 1 ? backing.desc.sizeBytes : (i - first) * kVramPageBytes;
        ranges[count++] = NVPagingZeroRange {first * kVramPageBytes, length};
    }
    busy = count != 0;
    return count;
}

void NVAccelerator::NVVramSlab::finishScrub(bool completed) {
    // One submission owns exactly these pages. A forced stamp retires DMA but never certifies zeros.
    for (uint32_t i = 0; i < pages; ++i) {
        if (state[i] == Page::Scrubbing) {
            state[i] = completed ? Page::Clean : Page::Dirty;
            if (completed)
                --dirty;
        }
    }
    busy = false;
    if (!completed)
        discard = true;
}

bool NVAccelerator::submitVramScrub(NVVramSlab &slab,
                                    const NVPagingZeroRange *ranges,
                                    uint32_t count,
                                    bool waitForSpace) {
    NVScopedLock guard(_pagingLock);
    flushCompletedPagingOpsLocked();
    while (_pagingRetireTail - _pagingRetireHead >= kPagingRetireRingSize) {
        if (!waitForSpace ||
            __atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE) ||
            !waitForPagingRetireProgressLocked("VRAM scrub"))
            return false;
    }
    if (__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE))
        return false;
    _pagingChannel->incrementStamp();
    vendevtCommandRec stamp {};
    stamp.stampIndex = -1;
    _pagingChannel->writeStampCommand(nullptr, &stamp);
    if (_pagingChannel->emitPagingZeroRanges(slab.backing.pagingVa, ranges, count, nullptr, &stamp) !=
        kIOReturnSuccess) {
        guard.unlock();
        if (stamp.stampIndex >= 0)
            _pagingChannel->abortUnsentStamp(stamp.value);
        return false;
    }
    auto &entry = _pagingRetireRing[_pagingRetireTail++ & (kPagingRetireRingSize - 1)];
    entry.active = true;
    entry.stampValue = stamp.value;
    entry.scrub = &slab;
    entry.slots[0].rmMem = slab.backing.rm;
    entry.slots[0].cachedPagingVa = true;
    nvrm_kpi_retain_memory(slab.backing.rm);
    return true;
}

NVAccelerator::VramResult NVAccelerator::allocVram(uint64_t bytes, VramAllocation &out) {
    if (__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE))
        return VramResult::Failed;
    if (!_pagingChannel || !bytes || bytes > kMaxCachedVramBytes || bytes % kVramPageBytes)
        return VramResult::Bypass;

    const bool small = bytes <= NV_VRAM_SUBALLOC_MAX_BYTES;
    if (!small && bytes % kVramBigPageBytes)
        return VramResult::Bypass;
    const uint64_t size = small ? kVramSlabBytes : bytes;
    const uint32_t pages = small ? kVramSlabPages : 1;
    const uint32_t count = small ? static_cast<uint32_t>(bytes / kVramPageBytes) : 1;
    {
        NVScopedLock guard(_pagingLock);
        flushCompletedPagingOpsLocked();
    }
    int32_t index = -1;
    VramAllocation backing {};
    {
        NVScopedLock guard(_vramSlabLock);
        if (!_vramSlabs || __atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE))
            return VramResult::Failed;
        int32_t idle = -1;
        for (uint32_t i = 0; i < kMaxVramSlabs; ++i) {
            auto &slab = _vramSlabs[i];
            if (slab.loading)
                continue;
            if (!slab.backing.rm) {
                if (index < 0)
                    index = static_cast<int32_t>(i);
                continue;
            }
            if (slab.pages != pages || slab.backing.desc.sizeBytes != size)
                continue;
            if (slab.take(count, out))
                return VramResult::Ready;
            if (!slab.live && !slab.pagingPins && !slab.busy && !slab.discard && slab.dirty)
                idle = static_cast<int32_t>(i);
        }
        // Refill a fragmented idle slab only after checking every clean range.
        if (idle >= 0)
            index = idle;
        if (index < 0)
            return VramResult::Bypass;
        _vramSlabs[index].loading = true;
        backing = _vramSlabs[index].backing;
    }

    auto &slab = _vramSlabs[index];
    if (!backing.rm) {
        backing.index = index;
        uint32_t flags = NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_WRITE_COMB | NVRM_MEM_FLAG_GPU_CACHED;
        if (size % kVramSlabBytes == 0)
            flags |= NVRM_MEM_FLAG_HUGE_PAGE;
        if (!small)
            flags |= NVRM_MEM_FLAG_ALLOW_4K;
        if (allocateVramBacking(size, flags, &backing.rm, &backing.desc) != kIOReturnSuccess ||
            backing.desc.sizeBytes != size ||
            nvrm_kpi_map_gpu_va(_rmAdapter, nullptr, backing.rm, 0, 0, size, 0, &backing.pagingVa) !=
                kIOReturnSuccess ||
            !backing.pagingVa) {
            if (backing.rm)
                nvrm_kpi_free_memory(_rmAdapter, backing.rm);
            NVScopedLock guard(_vramSlabLock);
            slab.loading = false;
            return small ? VramResult::Bypass : VramResult::Failed;
        }

        accountVramAlloc(size);
    }
    {
        NVScopedLock guard(_vramSlabLock);
        slab.backing = backing;
        slab.pages = pages;
        slab.dirty = pages;
        slab.busy = true;
        for (uint32_t i = 0; i < pages; ++i)
            slab.state[i] = NVVramSlab::Page::Scrubbing;
    }
    const NVPagingZeroRange full {0, size};
    const bool submitted = submitVramScrub(slab, &full, 1, true);
    const bool retired = submitted && drainPagingForRmMemory(backing.rm);
    {
        NVScopedLock guard(_vramSlabLock);
        slab.loading = false;
        if (!submitted)
            slab.finishScrub(false);
        if (retired && !__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE) && slab.take(count, out))
            return VramResult::Ready;
        slab.discard = true;
    }
    trimVram(false);
    return VramResult::Failed;
}

void NVAccelerator::returnVram(const VramAllocation &allocation, bool evicted) {
    NVPagingZeroRange ranges[kScrubRanges];
    auto &slab = _vramSlabs[allocation.index];
    uint32_t count = 0;
    {
        NVScopedLock guard(_vramSlabLock);
        const uint64_t unit = slab.pages == 1 ? slab.backing.desc.sizeBytes : kVramPageBytes;
        const uint64_t offset = allocation.offset;
        const uint64_t size = allocation.desc.sizeBytes;
        if (!unit ||
            slab.backing.rm != allocation.rm ||
            !size ||
            offset % unit ||
            size % unit ||
            offset > slab.backing.desc.sizeBytes ||
            size > slab.backing.desc.sizeBytes - offset)
            return;
        const uint32_t first = static_cast<uint32_t>(offset / unit);
        const uint32_t end = first + static_cast<uint32_t>(size / unit);
        for (uint32_t i = first; i < end; ++i) {
            if (slab.state[i] != NVVramSlab::Page::Live)
                return;
        }
        for (uint32_t i = first; i < end; ++i)
            slab.state[i] = NVVramSlab::Page::Dirty;
        slab.live -= end - first;
        slab.dirty += end - first;
        if (slab.pagingPins || evicted || __atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE))
            slab.discard = true;
        if (!slab.live && !slab.discard) {
            uint32_t idle = 1;
            uint64_t idleBytes = slab.backing.desc.sizeBytes;
            for (uint32_t i = 0; i < kMaxVramSlabs; ++i) {
                auto &other = _vramSlabs[i];
                if (&other == &slab || !other.backing.rm || other.live || other.discard || other.loading)
                    continue;
                if (idle >= kWarmEmptyVramSlabs || other.backing.desc.sizeBytes > kWarmEmptyVramBytes - idleBytes) {
                    other.discard = true;
                } else {
                    ++idle;
                    idleBytes += other.backing.desc.sizeBytes;
                }
            }
        }
        // An idle small slab can hand out the rest of its clean pages before a single batched clear.
        const bool exhausted = slab.live + slab.dirty == slab.pages;
        const bool batch = slab.live && slab.dirty >= NV_VRAM_SUBALLOC_MAX_BYTES / kVramPageBytes;
        if (!slab.discard && !slab.busy && (exhausted || batch))
            count = slab.beginScrub(ranges);
    }
    if (count && !submitVramScrub(slab, ranges, count, false)) {
        NVScopedLock guard(_vramSlabLock);
        slab.finishScrub(false);
    }
}

bool NVAccelerator::trimVram(bool all) {
    bool freed = all && !__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE) && retryVramRetirements();
    NVScopedLock guard(_vramSlabLock);
    if (!_vramSlabs || !_rmAdapter)
        return false;
    for (uint32_t i = 0; i < kMaxVramSlabs; ++i) {
        auto &slab = _vramSlabs[i];
        if (!slab.backing.rm || slab.live || slab.pagingPins || slab.loading || (!all && !slab.discard))
            continue;
        slab.discard = true;
        if (slab.busy && !all)
            continue;
        slab.loading = true;
        const auto backing = slab.backing;
        const bool pending = slab.busy;
        guard.unlock();
        if (pending) {
            // A return may have claimed its ranges before enqueueing the clear.
            drainPagingForRmMemory(backing.rm);
            guard.lock();
            if (slab.busy) {
                slab.loading = false;
                continue;
            }
            guard.unlock();
        }
        const bool detached =
            nvrm_kpi_unmap_gpu_va_checked(_rmAdapter, nullptr, backing.rm, backing.pagingVa) == kIOReturnSuccess;
        if (detached) {
            nvrm_kpi_release_memory(_rmAdapter, backing.rm);
            accountVramFree(backing.desc.sizeBytes);
            freed = true;
        }
        guard.lock();
        if (detached) {
            memset(&slab, 0, sizeof(slab));
        } else {
            slab.loading = false;
        }
    }
    return freed;
}

bool NVAccelerator::destroyVramSlabPool() {
    trimVram(true);
    NVScopedLock guard(_vramSlabLock);
    if (_pendingVram || _retiringBatches)
        return false;
    for (uint32_t i = 0; i < kMaxVramSlabs; ++i) {
        if (_vramSlabs[i].loading || _vramSlabs[i].backing.rm)
            return false;
    }
    auto *pool = _vramSlabs;
    _vramSlabs = nullptr;
    guard.unlock();
    IOFree(pool, sizeof(NVVramSlab) * kMaxVramSlabs);
    return true;
}

void NVAccelerator::unwireAllVidMemory() {
    GpuUse use(this);
    super::unwireAllVidMemory();
    if (use)
        trimVram(true);
}

bool NVAccelerator::submitPagingCopyLinear(IOAccelMemory *srcMem,
                                           NVRMMemoryHandle *srcVidRm,
                                           uint64_t srcOff,
                                           IOAccelMemory *dstMem,
                                           NVRMMemoryHandle *dstVidRm,
                                           uint64_t dstOff,
                                           uint64_t length,
                                           const IOAccelEvent *waitEv,
                                           IOAccelEvent *outStampEv,
                                           NVBlockFence *fence) {
    NVPagingLinearCopyRange range {srcOff, dstOff, length};
    return submitPagingCopyLinearMulti(srcMem, srcVidRm, dstMem, dstVidRm, &range, 1U, waitEv, outStampEv, fence);
}

static IOMemoryMap *nvMapSysMdSubRange(IOMemoryDescriptor *md,
                                       uint64_t byteOff,
                                       uint64_t byteLen,
                                       uint64_t *outMappedBaseOff,
                                       const uint8_t **outPtr,
                                       uint64_t *outPtrLen) {
    if (md == nullptr || byteLen == 0 || outMappedBaseOff == nullptr || outPtr == nullptr || outPtrLen == nullptr) {
        return nullptr;
    }
    const uint64_t mdLen = md->getLength();
    if (byteOff > mdLen || byteLen > mdLen - byteOff) {
        return nullptr;
    }
    const uint64_t pageOff = byteOff & ~4095ULL;
    const uint64_t endOff = byteOff + byteLen;
    const uint64_t pageEnd = (endOff > UINT64_MAX - 4095ULL) ? mdLen : ((endOff + 4095ULL) & ~4095ULL);
    const uint64_t mapLen = ((pageEnd > mdLen) ? mdLen : pageEnd) - pageOff;
    if (mapLen == 0) {
        return nullptr;
    }
    // Map only the touched sub-range into kernel_task so unwired descriptors avoid full-buffer wiring.
    IOMemoryMap *map = md->createMappingInTask(kernel_task, 0, kIOMapAnywhere | kIOMapReadOnly, pageOff, mapLen);
    if (map == nullptr) {
        return nullptr;
    }
    const IOVirtualAddress va = map->getVirtualAddress();
    const IOByteCount len = map->getLength();
    const uint64_t delta = byteOff - pageOff;
    if (va == 0 || delta > len || byteLen > len - delta) {
        map->release();
        return nullptr;
    }
    *outMappedBaseOff = pageOff;
    *outPtr = reinterpret_cast<const uint8_t *>(va);
    *outPtrLen = static_cast<uint64_t>(len);
    return map;
}

__attribute__((noinline)) bool NVAccelerator::waitForPagingRetireProgressLocked(const char *opLabel) {
    if (!_pagingChannel) {
        return false;
    }
    if (_pagingRetireHead == _pagingRetireTail) {
        return true;
    }
    const uint64_t waitedHead = _pagingRetireHead;
    const NVPagingRetireOp &headOp = _pagingRetireRing[waitedHead & (kPagingRetireRingSize - 1U)];
    if (!headOp.active) {
        ++_pagingRetireHead;
        return true;
    }
    const uint32_t oldest = headOp.stampValue;
    IOLockUnlock(_pagingLock);
    const auto rc = _pagingChannel->waitForStampValue(oldest);
    if (rc == kIOReturnTimeout) {
        NVGFX_LOG("NVAccelerator: paging %s timed out", opLabel);
        _pagingChannel->restart();
    }
    IOLockLock(_pagingLock);
    flushCompletedPagingOpsLocked();
    return _pagingRetireHead != waitedHead;
}

__attribute__((noinline)) NVAccelerator::StagedUpload NVAccelerator::trySubmitStagedLinearUpload(
    IOAccelMemory *srcMem,
    IOAccelMemory *dstMem,
    NVRMMemoryHandle *dstVidRm,
    uint64_t dstTotalBytes,
    uint64_t minSrcOff,
    uint64_t maxSrcEnd,
    const NVPagingLinearCopyRange *ranges,
    uint32_t rangeCount,
    const IOAccelEvent *waitEv,
    IOAccelEvent *outStampEv,
    NVBlockFence *fence) {
    IOMemoryDescriptor *srcMd = nvGetSysMemoryDescriptor(srcMem);
    if (srcMd == nullptr) {
        return StagedUpload::Fallback;
    }
    NVPagingSlot dstSlot {};
    if (!preparePagingSlot(dstMem, dstVidRm, false, 0ULL, dstTotalBytes, &dstSlot)) {
        return StagedUpload::Fallback;
    }
    srcMem->retain();
    IOLockLock(_pagingUploadLock);
    IOLockLock(_pagingLock);
    flushCompletedPagingOpsLocked();
    const bool ready = waitForPendingPagingMemLocked(srcMem);
    IOLockUnlock(_pagingLock);
    if (!ready) {
        IOLockUnlock(_pagingUploadLock);
        srcMem->release();
        releasePagingSlot(dstSlot);
        return StagedUpload::Failed;
    }

    // Copy from pageable sysmem outside _pagingLock so VM faults cannot re-enter pageoff.
    bool stageOk = true;
    uint32_t stagedCount = 0;
    uint32_t localOff = 0;
    if ((maxSrcEnd - minSrcOff) <= kPagingStageMaxOpBytes) {
        uint64_t winBaseOff = 0;
        const uint8_t *winPtr = nullptr;
        uint64_t winLen = 0;
        IOMemoryMap *winMap =
            nvMapSysMdSubRange(srcMd, minSrcOff, maxSrcEnd - minSrcOff, &winBaseOff, &winPtr, &winLen);
        if (winMap == nullptr) {
            stageOk = false;
        } else {
            for (uint32_t i = 0; i < rangeCount; ++i) {
                if (ranges[i].length == 0) {
                    continue;
                }
                const uint64_t relOff = ranges[i].srcOff - winBaseOff;
                const uint64_t len = ranges[i].length;
                if (relOff > winLen ||
                    len > winLen - relOff ||
                    localOff > kPagingStageMaxOpBytes ||
                    len > kPagingStageMaxOpBytes - localOff) {
                    stageOk = false;
                    break;
                }
                memcpy(_pagingStageBounce + localOff, winPtr + relOff, static_cast<size_t>(len));
                _pagingStageRanges[stagedCount].srcOff = localOff;
                _pagingStageRanges[stagedCount].dstOff = ranges[i].dstOff;
                _pagingStageRanges[stagedCount].length = len;
                ++stagedCount;
                localOff += (static_cast<uint32_t>(len) + kPagingStageAlign - 1U) & ~(kPagingStageAlign - 1U);
            }
            winMap->release();
        }
    } else {
        for (uint32_t i = 0; i < rangeCount; ++i) {
            if (ranges[i].length == 0) {
                continue;
            }
            const uint64_t len = ranges[i].length;
            if (localOff > kPagingStageMaxOpBytes || len > kPagingStageMaxOpBytes - localOff) {
                stageOk = false;
                break;
            }
            uint64_t sliceBaseOff = 0;
            const uint8_t *slicePtr = nullptr;
            uint64_t sliceLen = 0;
            IOMemoryMap *sliceMap =
                nvMapSysMdSubRange(srcMd, ranges[i].srcOff, len, &sliceBaseOff, &slicePtr, &sliceLen);
            if (sliceMap == nullptr) {
                stageOk = false;
                break;
            }
            const uint64_t relOff = ranges[i].srcOff - sliceBaseOff;
            memcpy(_pagingStageBounce + localOff, slicePtr + relOff, static_cast<size_t>(len));
            sliceMap->release();
            _pagingStageRanges[stagedCount].srcOff = localOff;
            _pagingStageRanges[stagedCount].dstOff = ranges[i].dstOff;
            _pagingStageRanges[stagedCount].length = len;
            ++stagedCount;
            localOff += (static_cast<uint32_t>(len) + kPagingStageAlign - 1U) & ~(kPagingStageAlign - 1U);
        }
    }

    IOReturn rc = kIOReturnError;
    bool hasAbortedStamp = false;
    uint32_t abortedStampVal = 0;
    if (stageOk && stagedCount > 0 && localOff > 0 && localOff <= kPagingStageMaxOpBytes) {
        IOLockLock(_pagingLock);
        flushCompletedPagingOpsLocked();
        uint32_t ringOff = 0;
        uint64_t stageEndTotal = 0;
        if (reservePagingStageLocked(localOff, &ringOff, &stageEndTotal)) {
            memcpy(_pagingStageCpu + ringOff, _pagingStageBounce, localOff);
            __asm__ __volatile__("sfence" ::: "memory");
            vendevtBarrierRec barrier {};
            if (waitEv != nullptr && _eventMachine != nullptr) {
                IOAccelEvent filtered {};
                _eventMachine->initEvent(&filtered);
                _pagingChannel->mergeEventExcluding(const_cast<IOAccelEvent *>(waitEv), &filtered);
                _pagingChannel->writeEventBarrierCommand(nullptr, &filtered, &barrier);
            }

            _pagingChannel->incrementStamp();
            vendevtCommandRec stampRec {};
            stampRec.stampIndex = -1;
            _pagingChannel->writeStampCommand(nullptr, &stampRec);

            rc = _pagingChannel->emitPagingCopyLinearMulti(_pagingStageGpuVa + ringOff,
                                                           dstSlot.gpuVa,
                                                           _pagingStageRanges,
                                                           stagedCount,
                                                           true,
                                                           false,
                                                           &barrier,
                                                           &stampRec,
                                                           fence);
            if (rc == kIOReturnSuccess) {
                _pagingStagePutTotal = stageEndTotal;
                if (outStampEv != nullptr) {
                    _pagingChannel->setEventStamp(outStampEv);
                }
                NVPagingRetireOp &entry = _pagingRetireRing[_pagingRetireTail & (kPagingRetireRingSize - 1U)];
                memset(&entry, 0, sizeof(entry));
                entry.active = true;
                entry.stampValue = stampRec.value;
                entry.stageEndTotal = stageEndTotal;
                entry.slots[0] = dstSlot;
                ++_pagingRetireTail;
            } else if (stampRec.stampIndex >= 0) {
                hasAbortedStamp = true;
                abortedStampVal = stampRec.value;
            }
        }
        IOLockUnlock(_pagingLock);
    }
    IOLockUnlock(_pagingUploadLock);
    srcMem->release();

    if (rc == kIOReturnSuccess) {
        return StagedUpload::Submitted;
    }
    if (hasAbortedStamp) {
        _pagingChannel->abortUnsentStamp(abortedStampVal);
    }
    releasePagingSlot(dstSlot);
    return hasAbortedStamp ? StagedUpload::Failed : StagedUpload::Fallback;
}

__attribute__((noinline)) bool NVAccelerator::emitPagingLinearCopy(const NVPagingSlot &srcSlot,
                                                                   const NVPagingSlot &dstSlot,
                                                                   const NVPagingLinearCopyRange *ranges,
                                                                   uint32_t rangeCount,
                                                                   bool srcIsSysmem,
                                                                   bool dstIsSysmem,
                                                                   const IOAccelEvent *waitEv,
                                                                   IOAccelEvent *outStampEv,
                                                                   NVBlockFence *fence) {
    static constexpr uint32_t kSmallAdjRanges = 4U;
    NVPagingLinearCopyRange inlineAdj[kSmallAdjRanges];
    NVPagingLinearCopyRange *adjRanges = nullptr;
    const NVPagingLinearCopyRange *useRanges = ranges;
    if (srcSlot.baseByteOff != 0 || dstSlot.baseByteOff != 0) {
        if (rangeCount <= kSmallAdjRanges) {
            adjRanges = inlineAdj;
        } else {
            adjRanges = static_cast<NVPagingLinearCopyRange *>(IOMalloc(sizeof(NVPagingLinearCopyRange) * rangeCount));
            if (adjRanges == nullptr) {
                return false;
            }
        }
        for (uint32_t i = 0; i < rangeCount; ++i) {
            adjRanges[i].srcOff = ranges[i].srcOff - srcSlot.baseByteOff;
            adjRanges[i].dstOff = ranges[i].dstOff - dstSlot.baseByteOff;
            adjRanges[i].length = ranges[i].length;
        }
        useRanges = adjRanges;
    }

    IOLockLock(_pagingLock);
    flushCompletedPagingOpsLocked();
    bool slotReady = true;
    while ((_pagingRetireTail - _pagingRetireHead) >= kPagingRetireRingSize) {
        if (!waitForPagingRetireProgressLocked("linear copy")) {
            slotReady = false;
            break;
        }
    }

    IOReturn rc = kIOReturnNotReady;
    bool hasAbortedStamp = false;
    uint32_t abortedStampVal = 0;
    if (slotReady && !__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE)) {
        vendevtBarrierRec barrier {};
        if (waitEv != nullptr && _eventMachine != nullptr) {
            IOAccelEvent filtered {};
            _eventMachine->initEvent(&filtered);
            _pagingChannel->mergeEventExcluding(const_cast<IOAccelEvent *>(waitEv), &filtered);
            _pagingChannel->writeEventBarrierCommand(nullptr, &filtered, &barrier);
        }

        _pagingChannel->incrementStamp();
        vendevtCommandRec stampRec {};
        stampRec.stampIndex = -1;
        _pagingChannel->writeStampCommand(nullptr, &stampRec);

        rc = _pagingChannel->emitPagingCopyLinearMulti(
            srcSlot.gpuVa, dstSlot.gpuVa, useRanges, rangeCount, srcIsSysmem, dstIsSysmem, &barrier, &stampRec, fence);
        if (rc == kIOReturnSuccess) {
            if (outStampEv != nullptr) {
                _pagingChannel->setEventStamp(outStampEv);
            }
            NVPagingRetireOp &entry = _pagingRetireRing[_pagingRetireTail & (kPagingRetireRingSize - 1U)];
            memset(&entry, 0, sizeof(entry));
            entry.active = true;
            entry.stampValue = stampRec.value;
            entry.slots[0] = srcSlot;
            entry.slots[1] = dstSlot;
            ++_pagingRetireTail;
        } else if (stampRec.stampIndex >= 0) {
            hasAbortedStamp = true;
            abortedStampVal = stampRec.value;
        }
    }
    IOLockUnlock(_pagingLock);

    if (hasAbortedStamp) {
        _pagingChannel->abortUnsentStamp(abortedStampVal);
    }
    if (adjRanges != nullptr && adjRanges != inlineAdj) {
        IOFree(adjRanges, sizeof(NVPagingLinearCopyRange) * rangeCount);
    }
    return (rc == kIOReturnSuccess);
}

bool NVAccelerator::submitPagingCopyLinearMulti(IOAccelMemory *srcMem,
                                                NVRMMemoryHandle *srcVidRm,
                                                IOAccelMemory *dstMem,
                                                NVRMMemoryHandle *dstVidRm,
                                                const NVPagingLinearCopyRange *ranges,
                                                uint32_t rangeCount,
                                                const IOAccelEvent *waitEv,
                                                IOAccelEvent *outStampEv,
                                                NVBlockFence *fence) {
    GpuUse submission(this);
    if (!submission ||
        _pagingChannel == nullptr ||
        _pagingLock == nullptr ||
        _rmAdapter == nullptr ||
        ranges == nullptr ||
        rangeCount == 0 ||
        (srcMem == nullptr && srcVidRm == nullptr) ||
        (dstMem == nullptr && dstVidRm == nullptr)) {
        return false;
    }

    uint64_t minSrcOff = UINT64_MAX;
    uint64_t maxSrcEnd = 0;
    uint64_t minDstOff = UINT64_MAX;
    uint64_t maxDstEnd = 0;
    uint64_t totalCopyBytes = 0;
    uint32_t packedStageBytes = 0;
    bool hasNonEmpty = false;
    for (uint32_t i = 0; i < rangeCount; ++i) {
        if (ranges[i].length == 0) {
            continue;
        }
        hasNonEmpty = true;
        if (ranges[i].srcOff > UINT64_MAX - ranges[i].length || ranges[i].dstOff > UINT64_MAX - ranges[i].length) {
            return false;
        }
        const uint64_t srcEnd = ranges[i].srcOff + ranges[i].length;
        const uint64_t dstEnd = ranges[i].dstOff + ranges[i].length;
        if (ranges[i].srcOff < minSrcOff)
            minSrcOff = ranges[i].srcOff;
        if (srcEnd > maxSrcEnd)
            maxSrcEnd = srcEnd;
        if (ranges[i].dstOff < minDstOff)
            minDstOff = ranges[i].dstOff;
        if (dstEnd > maxDstEnd)
            maxDstEnd = dstEnd;
        if (totalCopyBytes <= kPagingStageMaxOpBytes) {
            totalCopyBytes += ranges[i].length;
            if (ranges[i].length <= kPagingStageMaxOpBytes) {
                const uint32_t sliceAligned =
                    (static_cast<uint32_t>(ranges[i].length) + kPagingStageAlign - 1U) & ~(kPagingStageAlign - 1U);
                packedStageBytes += sliceAligned;
            }
        }
    }
    if (!hasNonEmpty) {
        return false;
    }

    const bool srcIsSysmem = (srcVidRm == nullptr);
    const bool dstIsSysmem = (dstVidRm == nullptr);
    const uint64_t srcTotalBytes = (srcMem != nullptr && srcMem->getLength() > 0) ? srcMem->getLength() : maxSrcEnd;
    const uint64_t dstTotalBytes = (dstMem != nullptr && dstMem->getLength() > 0) ? dstMem->getLength() : maxDstEnd;
    if (maxSrcEnd > srcTotalBytes || maxDstEnd > dstTotalBytes) {
        return false;
    }

    // CPU staging must not read sysmem before the last GPU producer completes.
    const bool waitEvCompleted =
        (waitEv == nullptr || _eventMachine == nullptr || _eventMachine->testEvent(const_cast<IOAccelEvent *>(waitEv)));
    bool useStagingRing = (waitEvCompleted &&
                           srcIsSysmem &&
                           !dstIsSysmem &&
                           _pagingStageCpu != nullptr &&
                           _pagingStageGpuVa != 0 &&
                           _pagingStageBounce != nullptr &&
                           _pagingStageRanges != nullptr &&
                           _pagingUploadLock != nullptr &&
                           srcMem != nullptr &&
                           rangeCount <= kPagingMaxStagedOps &&
                           totalCopyBytes <= kPagingStageMaxOpBytes &&
                           packedStageBytes > 0 &&
                           packedStageBytes <= kPagingStageMaxOpBytes);
    if (useStagingRing && srcTotalBytes <= kSysPagingMaxEntryBytes) {
        if (auto *srcSys = OSDynamicCast(NVSysMemory, srcMem)) {
            if (isSysPagingCached(srcSys) || srcSys->bumpPagingTouchCount() >= 2U) {
                useStagingRing = false;
            }
        }
    }
    if (useStagingRing) {
        const auto result = trySubmitStagedLinearUpload(srcMem,
                                                        dstMem,
                                                        dstVidRm,
                                                        dstTotalBytes,
                                                        minSrcOff,
                                                        maxSrcEnd,
                                                        ranges,
                                                        rangeCount,
                                                        waitEv,
                                                        outStampEv,
                                                        fence);
        if (result != StagedUpload::Fallback) {
            return result == StagedUpload::Submitted;
        }
    }

    const uint64_t srcMapStart = srcIsSysmem ? minSrcOff : 0ULL;
    const uint64_t srcMapLen = srcIsSysmem ? (maxSrcEnd - minSrcOff) : srcTotalBytes;
    const uint64_t dstMapStart = dstIsSysmem ? minDstOff : 0ULL;
    const uint64_t dstMapLen = dstIsSysmem ? (maxDstEnd - minDstOff) : dstTotalBytes;

    NVPagingSlot srcSlot {};
    NVPagingSlot dstSlot {};
    if (!preparePagingSlot(srcMem, srcVidRm, srcIsSysmem, srcMapStart, srcMapLen, &srcSlot)) {
        return false;
    }
    const bool submitted =
        preparePagingSlot(dstMem, dstVidRm, dstIsSysmem, dstMapStart, dstMapLen, &dstSlot) &&
        emitPagingLinearCopy(srcSlot, dstSlot, ranges, rangeCount, srcIsSysmem, dstIsSysmem, waitEv, outStampEv, fence);
    return finishPagingCopy(srcSlot, dstSlot, submitted);
}

__attribute__((noinline)) NVAccelerator::StagedUpload NVAccelerator::trySubmitStagedTextureUpload(
    IOAccelMemory *linearMem,
    IOAccelMemory *tiledMem,
    NVRMMemoryHandle *tiledVidRm,
    uint64_t tiledBytes,
    uint64_t minLinOff,
    uint64_t maxLinEnd,
    const NVPagingTexBlitDesc *blits,
    uint32_t blitCount,
    const IOAccelEvent *waitEv,
    IOAccelEvent *outStampEv,
    NVBlockFence *fence) {
    IOMemoryDescriptor *srcMd = nvGetSysMemoryDescriptor(linearMem);
    if (srcMd == nullptr) {
        return StagedUpload::Fallback;
    }
    NVPagingSlot tiledSlot {};
    if (!preparePagingSlot(tiledMem, tiledVidRm, false, 0ULL, tiledBytes, &tiledSlot)) {
        return StagedUpload::Fallback;
    }
    linearMem->retain();
    IOLockLock(_pagingUploadLock);
    IOLockLock(_pagingLock);
    flushCompletedPagingOpsLocked();
    const bool ready = waitForPendingPagingMemLocked(linearMem);
    IOLockUnlock(_pagingLock);
    if (!ready) {
        IOLockUnlock(_pagingUploadLock);
        linearMem->release();
        releasePagingSlot(tiledSlot);
        return StagedUpload::Failed;
    }

    bool stageOk = true;
    uint32_t stagedCount = 0;
    uint32_t localOff = 0;
    if ((maxLinEnd - minLinOff) <= kPagingStageMaxOpBytes) {
        uint64_t winBaseOff = 0;
        const uint8_t *winPtr = nullptr;
        uint64_t winLen = 0;
        IOMemoryMap *winMap =
            nvMapSysMdSubRange(srcMd, minLinOff, maxLinEnd - minLinOff, &winBaseOff, &winPtr, &winLen);
        if (winMap == nullptr) {
            stageOk = false;
        } else {
            for (uint32_t i = 0; i < blitCount && stageOk; ++i) {
                if (blits[i].lineBytes == 0 || blits[i].heightEl == 0) {
                    continue;
                }
                const uint32_t packedPitch = (blits[i].lineBytes + 63U) & ~63U;
                const uint32_t sliceBytes =
                    (packedPitch * blits[i].heightEl + kPagingStageAlign - 1U) & ~(kPagingStageAlign - 1U);
                if (localOff > kPagingStageMaxOpBytes || sliceBytes > kPagingStageMaxOpBytes - localOff) {
                    stageOk = false;
                    break;
                }
                uint8_t *dstBase = _pagingStageBounce + localOff;
                if (blits[i].linearRowPitch == packedPitch) {
                    const uint64_t span =
                        (blits[i].heightEl > 1U)
                            ? (static_cast<uint64_t>(blits[i].heightEl - 1U) * static_cast<uint64_t>(packedPitch) +
                               static_cast<uint64_t>(blits[i].lineBytes))
                            : static_cast<uint64_t>(blits[i].lineBytes);
                    const uint64_t relOff = blits[i].linearOffsetBytes - winBaseOff;
                    if (relOff > winLen || span > winLen - relOff) {
                        stageOk = false;
                    } else {
                        memcpy(dstBase, winPtr + relOff, static_cast<size_t>(span));
                    }
                } else {
                    for (uint32_t row = 0; row < blits[i].heightEl; ++row) {
                        const uint64_t srcOff =
                            blits[i].linearOffsetBytes +
                            static_cast<uint64_t>(row) * static_cast<uint64_t>(blits[i].linearRowPitch);
                        const uint64_t relOff = srcOff - winBaseOff;
                        if (relOff > winLen || blits[i].lineBytes > winLen - relOff) {
                            stageOk = false;
                            break;
                        }
                        memcpy(dstBase + static_cast<size_t>(row) * packedPitch, winPtr + relOff, blits[i].lineBytes);
                    }
                }
                if (stageOk) {
                    _pagingStageBlits[stagedCount] = blits[i];
                    _pagingStageBlits[stagedCount].linearOffsetBytes = localOff;
                    _pagingStageBlits[stagedCount].linearRowPitch = packedPitch;
                    ++stagedCount;
                    localOff += sliceBytes;
                }
            }
            winMap->release();
        }
    } else {
        for (uint32_t i = 0; i < blitCount && stageOk; ++i) {
            if (blits[i].lineBytes == 0 || blits[i].heightEl == 0) {
                continue;
            }
            const uint32_t packedPitch = (blits[i].lineBytes + 63U) & ~63U;
            const uint32_t sliceBytes =
                (packedPitch * blits[i].heightEl + kPagingStageAlign - 1U) & ~(kPagingStageAlign - 1U);
            const uint64_t span =
                (blits[i].heightEl > 1U)
                    ? (static_cast<uint64_t>(blits[i].heightEl - 1U) * static_cast<uint64_t>(blits[i].linearRowPitch) +
                       static_cast<uint64_t>(blits[i].lineBytes))
                    : static_cast<uint64_t>(blits[i].lineBytes);
            if (span > kPagingStageMaxOpBytes ||
                localOff > kPagingStageMaxOpBytes ||
                sliceBytes > kPagingStageMaxOpBytes - localOff) {
                stageOk = false;
                break;
            }
            uint64_t blitBaseOff = 0;
            const uint8_t *blitPtr = nullptr;
            uint64_t blitLen = 0;
            IOMemoryMap *blitMap =
                nvMapSysMdSubRange(srcMd, blits[i].linearOffsetBytes, span, &blitBaseOff, &blitPtr, &blitLen);
            if (blitMap == nullptr) {
                stageOk = false;
                break;
            }
            uint8_t *dstBase = _pagingStageBounce + localOff;
            if (blits[i].linearRowPitch == packedPitch) {
                const uint64_t relOff = blits[i].linearOffsetBytes - blitBaseOff;
                memcpy(dstBase, blitPtr + relOff, static_cast<size_t>(span));
            } else {
                for (uint32_t row = 0; row < blits[i].heightEl; ++row) {
                    const uint64_t srcOff = blits[i].linearOffsetBytes +
                                            static_cast<uint64_t>(row) * static_cast<uint64_t>(blits[i].linearRowPitch);
                    const uint64_t relOff = srcOff - blitBaseOff;
                    memcpy(dstBase + static_cast<size_t>(row) * packedPitch, blitPtr + relOff, blits[i].lineBytes);
                }
            }
            blitMap->release();
            _pagingStageBlits[stagedCount] = blits[i];
            _pagingStageBlits[stagedCount].linearOffsetBytes = localOff;
            _pagingStageBlits[stagedCount].linearRowPitch = packedPitch;
            ++stagedCount;
            localOff += sliceBytes;
        }
    }

    IOReturn rc = kIOReturnError;
    bool hasAbortedStamp = false;
    uint32_t abortedStampVal = 0;
    if (stageOk && stagedCount > 0 && localOff > 0 && localOff <= kPagingStageMaxOpBytes) {
        IOLockLock(_pagingLock);
        flushCompletedPagingOpsLocked();
        uint32_t ringOff = 0;
        uint64_t stageEndTotal = 0;
        if (reservePagingStageLocked(localOff, &ringOff, &stageEndTotal)) {
            memcpy(_pagingStageCpu + ringOff, _pagingStageBounce, localOff);
            __asm__ __volatile__("sfence" ::: "memory");
            vendevtBarrierRec barrier {};
            if (waitEv != nullptr && _eventMachine != nullptr) {
                IOAccelEvent filtered {};
                _eventMachine->initEvent(&filtered);
                _pagingChannel->mergeEventExcluding(const_cast<IOAccelEvent *>(waitEv), &filtered);
                _pagingChannel->writeEventBarrierCommand(nullptr, &filtered, &barrier);
            }

            _pagingChannel->incrementStamp();
            vendevtCommandRec stampRec {};
            stampRec.stampIndex = -1;
            _pagingChannel->writeStampCommand(nullptr, &stampRec);

            rc = _pagingChannel->emitPagingCopyTexture(_pagingStageGpuVa + ringOff,
                                                       tiledSlot.gpuVa,
                                                       _pagingStageBlits,
                                                       stagedCount,
                                                       true,
                                                       false,
                                                       &barrier,
                                                       &stampRec,
                                                       fence);
            if (rc == kIOReturnSuccess) {
                _pagingStagePutTotal = stageEndTotal;
                if (outStampEv != nullptr) {
                    _pagingChannel->setEventStamp(outStampEv);
                }
                NVPagingRetireOp &entry = _pagingRetireRing[_pagingRetireTail & (kPagingRetireRingSize - 1U)];
                memset(&entry, 0, sizeof(entry));
                entry.active = true;
                entry.stampValue = stampRec.value;
                entry.stageEndTotal = stageEndTotal;
                entry.slots[0] = tiledSlot;
                ++_pagingRetireTail;
            } else if (stampRec.stampIndex >= 0) {
                hasAbortedStamp = true;
                abortedStampVal = stampRec.value;
            }
        }
        IOLockUnlock(_pagingLock);
    }
    IOLockUnlock(_pagingUploadLock);
    linearMem->release();

    if (rc == kIOReturnSuccess) {
        return StagedUpload::Submitted;
    }
    if (hasAbortedStamp) {
        _pagingChannel->abortUnsentStamp(abortedStampVal);
    }
    releasePagingSlot(tiledSlot);
    return hasAbortedStamp ? StagedUpload::Failed : StagedUpload::Fallback;
}

__attribute__((noinline)) bool NVAccelerator::emitPagingTextureCopy(const NVPagingSlot &linearSlot,
                                                                    const NVPagingSlot &tiledSlot,
                                                                    const NVPagingTexBlitDesc *blits,
                                                                    uint32_t blitCount,
                                                                    bool linearToTiled,
                                                                    bool linearIsSysmem,
                                                                    bool tiledIsSysmem,
                                                                    const IOAccelEvent *waitEv,
                                                                    IOAccelEvent *outStampEv,
                                                                    NVBlockFence *fence) {
    static constexpr uint32_t kSmallAdjBlits = 4U;
    NVPagingTexBlitDesc inlineAdjBlits[kSmallAdjBlits];
    NVPagingTexBlitDesc *adjBlits = nullptr;
    const NVPagingTexBlitDesc *useBlits = blits;
    if (linearSlot.baseByteOff != 0) {
        if (blitCount <= kSmallAdjBlits) {
            adjBlits = inlineAdjBlits;
        } else {
            adjBlits = static_cast<NVPagingTexBlitDesc *>(IOMalloc(sizeof(NVPagingTexBlitDesc) * blitCount));
            if (adjBlits == nullptr) {
                return false;
            }
        }
        for (uint32_t i = 0; i < blitCount; ++i) {
            adjBlits[i] = blits[i];
            if (blits[i].lineBytes > 0 && blits[i].heightEl > 0) {
                adjBlits[i].linearOffsetBytes = blits[i].linearOffsetBytes - linearSlot.baseByteOff;
            }
        }
        useBlits = adjBlits;
    }

    IOLockLock(_pagingLock);
    flushCompletedPagingOpsLocked();
    bool slotReady = true;
    while ((_pagingRetireTail - _pagingRetireHead) >= kPagingRetireRingSize) {
        if (!waitForPagingRetireProgressLocked("texture copy")) {
            slotReady = false;
            break;
        }
    }

    IOReturn rc = kIOReturnNotReady;
    bool hasAbortedStamp = false;
    uint32_t abortedStampVal = 0;
    if (slotReady && !__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE)) {
        vendevtBarrierRec barrier {};
        if (waitEv != nullptr && _eventMachine != nullptr) {
            IOAccelEvent filtered {};
            _eventMachine->initEvent(&filtered);
            _pagingChannel->mergeEventExcluding(const_cast<IOAccelEvent *>(waitEv), &filtered);
            _pagingChannel->writeEventBarrierCommand(nullptr, &filtered, &barrier);
        }

        _pagingChannel->incrementStamp();
        vendevtCommandRec stampRec {};
        stampRec.stampIndex = -1;
        _pagingChannel->writeStampCommand(nullptr, &stampRec);

        const bool srcIsSysmem = linearToTiled ? linearIsSysmem : tiledIsSysmem;
        const bool dstIsSysmem = linearToTiled ? tiledIsSysmem : linearIsSysmem;
        rc = _pagingChannel->emitPagingCopyTexture(linearSlot.gpuVa,
                                                   tiledSlot.gpuVa,
                                                   useBlits,
                                                   blitCount,
                                                   srcIsSysmem,
                                                   dstIsSysmem,
                                                   &barrier,
                                                   &stampRec,
                                                   fence);
        if (rc == kIOReturnSuccess) {
            if (outStampEv != nullptr) {
                _pagingChannel->setEventStamp(outStampEv);
            }
            NVPagingRetireOp &entry = _pagingRetireRing[_pagingRetireTail & (kPagingRetireRingSize - 1U)];
            memset(&entry, 0, sizeof(entry));
            entry.active = true;
            entry.stampValue = stampRec.value;
            entry.slots[0] = linearSlot;
            entry.slots[1] = tiledSlot;
            ++_pagingRetireTail;
        } else if (stampRec.stampIndex >= 0) {
            hasAbortedStamp = true;
            abortedStampVal = stampRec.value;
        }
    }
    IOLockUnlock(_pagingLock);

    if (hasAbortedStamp) {
        _pagingChannel->abortUnsentStamp(abortedStampVal);
    }
    if (adjBlits != nullptr && adjBlits != inlineAdjBlits) {
        IOFree(adjBlits, sizeof(NVPagingTexBlitDesc) * blitCount);
    }
    return (rc == kIOReturnSuccess);
}

bool NVAccelerator::submitPagingCopyTexture(IOAccelMemory *linearMem,
                                            IOAccelMemory *tiledMem,
                                            NVRMMemoryHandle *tiledVidRm,
                                            const NVPagingTexBlitDesc *blits,
                                            uint32_t blitCount,
                                            bool linearToTiled,
                                            const IOAccelEvent *waitEv,
                                            IOAccelEvent *outStampEv,
                                            NVRMMemoryHandle *linearVidRm,
                                            NVBlockFence *fence) {
    GpuUse submission(this);
    if (!submission ||
        _pagingChannel == nullptr ||
        _pagingLock == nullptr ||
        _rmAdapter == nullptr ||
        (linearMem == nullptr && linearVidRm == nullptr) ||
        (tiledMem == nullptr && tiledVidRm == nullptr) ||
        blits == nullptr ||
        blitCount == 0) {
        return false;
    }

    const bool linearIsSysmem = (linearVidRm == nullptr);
    const bool tiledIsSysmem = (tiledVidRm == nullptr);
    const uint64_t linearBytes = (linearMem != nullptr) ? linearMem->getLength() : 0;
    const uint64_t tiledBytes = (tiledMem != nullptr) ? tiledMem->getLength() : 0;
    if (linearBytes == 0 || tiledBytes == 0) {
        return false;
    }

    uint64_t minLinOff = UINT64_MAX;
    uint64_t maxLinEnd = 0;
    uint64_t totalPackedStageBytes = 0;
    bool hasNonEmpty = false;
    for (uint32_t i = 0; i < blitCount; ++i) {
        if (blits[i].lineBytes == 0 || blits[i].heightEl == 0) {
            continue;
        }
        hasNonEmpty = true;
        const uint64_t span =
            (blits[i].heightEl > 1U)
                ? (static_cast<uint64_t>(blits[i].heightEl - 1U) * static_cast<uint64_t>(blits[i].linearRowPitch) +
                   static_cast<uint64_t>(blits[i].lineBytes))
                : static_cast<uint64_t>(blits[i].lineBytes);
        if (blits[i].linearOffsetBytes > linearBytes || span > linearBytes - blits[i].linearOffsetBytes) {
            return false;
        }
        if (blits[i].linearOffsetBytes < minLinOff)
            minLinOff = blits[i].linearOffsetBytes;
        const uint64_t linEnd = blits[i].linearOffsetBytes + span;
        if (linEnd > maxLinEnd)
            maxLinEnd = linEnd;
        if (totalPackedStageBytes <= kPagingStageMaxOpBytes) {
            const uint64_t packedPitch = (static_cast<uint64_t>(blits[i].lineBytes) + 63ULL) & ~63ULL;
            const uint64_t packedSlice =
                (packedPitch * static_cast<uint64_t>(blits[i].heightEl) + kPagingStageAlign - 1ULL) &
                ~(kPagingStageAlign - 1ULL);
            totalPackedStageBytes += packedSlice;
        }
    }
    if (!hasNonEmpty) {
        return false;
    }

    const bool waitEvCompleted =
        (waitEv == nullptr || _eventMachine == nullptr || _eventMachine->testEvent(const_cast<IOAccelEvent *>(waitEv)));
    bool useTexStagingRing = (waitEvCompleted &&
                              linearToTiled &&
                              linearIsSysmem &&
                              !tiledIsSysmem &&
                              _pagingStageCpu != nullptr &&
                              _pagingStageGpuVa != 0 &&
                              _pagingStageBounce != nullptr &&
                              _pagingStageBlits != nullptr &&
                              _pagingUploadLock != nullptr &&
                              linearMem != nullptr &&
                              blitCount <= kPagingMaxStagedOps &&
                              totalPackedStageBytes > 0 &&
                              totalPackedStageBytes <= kPagingStageMaxOpBytes);
    if (useTexStagingRing && linearBytes <= kSysPagingMaxEntryBytes) {
        if (auto *linSys = OSDynamicCast(NVSysMemory, linearMem)) {
            if (isSysPagingCached(linSys) || linSys->bumpPagingTouchCount() >= 2U) {
                useTexStagingRing = false;
            }
        }
    }
    if (useTexStagingRing) {
        const auto result = trySubmitStagedTextureUpload(linearMem,
                                                         tiledMem,
                                                         tiledVidRm,
                                                         tiledBytes,
                                                         minLinOff,
                                                         maxLinEnd,
                                                         blits,
                                                         blitCount,
                                                         waitEv,
                                                         outStampEv,
                                                         fence);
        if (result != StagedUpload::Fallback) {
            return result == StagedUpload::Submitted;
        }
    }

    const uint64_t linMapStart = linearIsSysmem ? minLinOff : 0ULL;
    const uint64_t linMapLen = linearIsSysmem ? (maxLinEnd - minLinOff) : linearBytes;

    NVPagingSlot linearSlot {};
    NVPagingSlot tiledSlot {};
    if (!preparePagingSlot(linearMem, linearVidRm, linearIsSysmem, linMapStart, linMapLen, &linearSlot)) {
        return false;
    }
    const bool submitted = preparePagingSlot(tiledMem, tiledVidRm, tiledIsSysmem, 0ULL, tiledBytes, &tiledSlot) &&
                           emitPagingTextureCopy(linearSlot,
                                                 tiledSlot,
                                                 blits,
                                                 blitCount,
                                                 linearToTiled,
                                                 linearIsSysmem,
                                                 tiledIsSysmem,
                                                 waitEv,
                                                 outStampEv,
                                                 fence);
    return finishPagingCopy(linearSlot, tiledSlot, submitted);
}

bool NVAccelerator::drainPagingForTag(uint64_t tag, NVRMMemoryHandle *rmMem) {
    if (!_pagingLock) {
        return !_pagingChannel;
    }
    NVScopedLock guard(_pagingLock);
    flushCompletedPagingOpsLocked();
    const uint64_t first = _pagingRetireHead;
    uint64_t required = 0;
    uint32_t stamp = 0;
    for (uint64_t idx = first; idx != _pagingRetireTail; ++idx) {
        const auto &op = _pagingRetireRing[idx & (kPagingRetireRingSize - 1U)];
        if (op.active && ((!tag && !rmMem) ||
                          (tag && (op.slots[0].pagingTag == tag || op.slots[1].pagingTag == tag)) ||
                          (rmMem && (op.slots[0].rmMem == rmMem || op.slots[1].rmMem == rmMem)))) {
            required = idx - first + 1;
            stamp = op.stampValue;
        }
    }
    if (!required || !_pagingChannel) {
        return !required;
    }
    IOLockUnlock(_pagingLock);
    if (_pagingChannel->waitForStampValue(stamp) == kIOReturnTimeout) {
        _pagingChannel->restart();
    }
    IOLockLock(_pagingLock);
    flushCompletedPagingOpsLocked();
    // A reset request alone never retires references. The FIFO head must pass this exact use.
    return _pagingRetireHead - first >= required;
}

bool NVAccelerator::drainPagingForAccelMem(IOAccelMemory *mem) {
    if (_pagingLock == nullptr || _pagingChannel == nullptr || mem == nullptr) {
        return false;
    }
    NVScopedLock guard(_pagingLock);
    flushCompletedPagingOpsLocked();
    return waitForPendingPagingMemLocked(mem);
}

bool NVAccelerator::drainAllPagingOps() { return drainPagingForTag(0, nullptr); }

__attribute__((noinline)) void NVAccelerator::forEachActiveChannel(void (*fn)(NVChannel *)) {
    if (_stampAllocLock == nullptr || fn == nullptr) {
        return;
    }
    static constexpr uint32_t kChannelBatch = 16U;
    NVChannel *batch[kChannelBatch];
    for (uint32_t base = 0; base < kNVNumStamps; base += kChannelBatch) {
        uint32_t count = 0;
        const uint32_t end = (base + kChannelBatch < kNVNumStamps) ? (base + kChannelBatch) : kNVNumStamps;
        IOLockLock(_stampAllocLock);
        for (uint32_t i = base; i < end; ++i) {
            if (_stampChannels[i] != nullptr) {
                _stampChannels[i]->retain();
                batch[count++] = _stampChannels[i];
            }
        }
        IOLockUnlock(_stampAllocLock);
        for (uint32_t i = 0; i < count; ++i) {
            fn(batch[i]);
            batch[i]->release();
        }
    }
}

__attribute__((noinline)) void NVAccelerator::drainStampChannelRegistry() {
    if (_stampAllocLock == nullptr) {
        return;
    }
    static constexpr uint32_t kChannelBatch = 16U;
    NVChannel *batch[kChannelBatch];
    for (uint32_t base = 0; base < kNVNumStamps; base += kChannelBatch) {
        uint32_t count = 0;
        const uint32_t end = (base + kChannelBatch < kNVNumStamps) ? (base + kChannelBatch) : kNVNumStamps;
        IOLockLock(_stampAllocLock);
        for (uint32_t i = base; i < end; ++i) {
            if (_stampChannels[i] != nullptr) {
                batch[count++] = _stampChannels[i];
                _stampChannels[i] = nullptr;
            }
        }
        IOLockUnlock(_stampAllocLock);
        for (uint32_t i = 0; i < count; ++i) {
            batch[i]->release();
        }
    }
}

void NVAccelerator::handleRcError() {
    GpuUse use(this);
    if (!use)
        return;
    forEachActiveChannel([](NVChannel *ch) { ch->recoverIfFaulted(); });
    drainVideoSessions();
    if (_eventMachine != nullptr) {
        _eventMachine->signalWaitingStamps();
    }
    signalStampsUpdated();
}

void NVAccelerator::rmCompletionCallback(void *context, uint32_t engineMask) {
    auto *self = static_cast<NVAccelerator *>(context);
    if (self && self->_eventMachine) {
        self->_eventMachine->onHardwareInterrupt(engineMask);
    }
}

void NVAccelerator::publishPropertyMirror() {
    static const char *const keys[] {
        "NVChipName",
        "NVArch",
        "NVSMVersion",
        "NVPMCBoot0",
        "NVHasTensorCores",
        // An absent count is unknown. Only a successful GR query can report zero cores.
        "NVRTCoreCount",
        "NVFragmentInterlockCbuf",
        "NVWcSysmemUncached",
        "NVBar1Length",
        "NVBar1WcRingCap",
        "NVCompressionSupported",
        "NVZcullInfo",
        "NVChannelResetGen",
        "NVPMResumeGen",
        "NVClassGpfifo",
        "NVClassEng3D",
        "NVClassCompute",
        "NVClassCopy",
        "NVTPCCount",
        "NVClassNvdec",
        "NVNvdecEngineCount",
        "NVClassNvenc",
        "NVNvencEngineCount",
        "NVChipset",
        "NVVideoDecodeMask",
        "NVVideoEncodeMask",
    };
    OSDictionary *mirror = OSDictionary::withCapacity(sizeof(keys) / sizeof(keys[0]) + 1);
    if (!mirror)
        return;
    auto copyKey = [mirror](IORegistryEntry *entry, const char *key) {
        OSObject *value = entry->copyProperty(key);
        const bool ok = !value || mirror->setObject(key, value);
        OSSafeReleaseNULL(value);
        return ok;
    };
    bool ok = true;
    for (const char *key : keys)
        ok = ok && copyKey(this, key);
    if (ok && (!_pciDevice || copyKey(_pciDevice, "NVBar1StaticBytes")))
        setProperty("NVCLASS", mirror);
    mirror->release();
}

void NVAccelerator::updateDisplayProperties() {
    NVScopedLock properties(_propertyLock);
    const bool hasDisplay = _gpuInfo.displayCapability == NVRM_DISPLAY_CAPABLE;
    publishPropertyMirror();
    setProperty("GPUDCCDisplayable", hasDisplay ? kOSBooleanTrue : kOSBooleanFalse);
    if (OSDictionary *pipeCaps = OSDictionary::withCapacity(2)) {
        pipeCaps->setObject("DisplayPipeSupported", hasDisplay ? kOSBooleanTrue : kOSBooleanFalse);
        pipeCaps->setObject("TransactionsSupported", hasDisplay ? kOSBooleanTrue : kOSBooleanFalse);
        setProperty("IOAccelDisplayPipeCapabilities", pipeCaps);
        pipeCaps->release();
    }
}

static void publishPcieSlot(NVAccelerator *accel, IOPCIDevice *device) {
    constexpr auto key = "AAPL,slot-name";
    if (accel->getProperty(key) ||
        device->getProperty(key, gIOServicePlane, kIORegistryIterateRecursively | kIORegistryIterateParents))
        return;

    // Use only the port directly above this endpoint. An upstream switch can occupy a different slot.
    IOService *bridge = device->getProvider();
    if (!bridge || !bridge->metaCast("IOPCI2PCIBridge"))
        return;
    auto *port = OSDynamicCast(IOPCIDevice, bridge->getProvider());
    if (!port)
        return;
    auto readNumber = [port](const char *name) {
        OSObject *value = port->copyProperty(name);
        auto *number = OSDynamicCast(OSNumber, value);
        const uint32_t result = number ? number->unsigned32BitValue() : 0U;
        OSSafeReleaseNULL(value);
        return result;
    };
    const uint32_t caps = readNumber(kIOPCIExpressCapabilitiesKey);
    const uint32_t type = (caps >> 4) & 0xf;
    if ((type != 4 && type != 6) || !(caps & (1U << 8)) || !(readNumber(kIOPCIExpressSlotStatusKey) & (1U << 6)))
        return;
    const uint32_t slot = readNumber(kIOPCIExpressSlotCapabilitiesKey) >> 19;
    if (slot) {
        char name[sizeof("Slot-8191")];
        const int length = snprintf(name, sizeof(name), "Slot-%u", slot);
        if (length > 0 && static_cast<size_t>(length) < sizeof(name))
            accel->setProperty(key, name, static_cast<unsigned>(length + 1));
    }
}

void NVAccelerator::applyAcceleratorProperties() {
    setProperty("NVChipName", _gpuInfo.chipName);
    setProperty("VRAM,totalMB", static_cast<uint64_t>(_gpuInfo.vramSizeBytes >> 20), 32);
    if (OSData *vramData = OSData::withBytes(&_gpuInfo.vramSizeBytes, sizeof(_gpuInfo.vramSizeBytes))) {
        setProperty("VRAM,totalsize", vramData);
        vramData->release();
    }
    setProperty("NVArch", static_cast<uint64_t>(_gpuInfo.arch), 32);
    setProperty("NVSMVersion", static_cast<uint64_t>(_gpuInfo.smVersion), 32);
    setProperty("NVPMCBoot0", static_cast<uint64_t>(_gpuInfo.pmcBoot0), 32);
    const uint16_t chipset = _gpuInfo.chipset;
    setProperty("NVChipset", static_cast<uint64_t>(chipset), 32);
    const auto *profile = nv_gpu_profile_for_chipset(chipset);
    const bool hasTensorCores = profile && profile->sm == _gpuInfo.smVersion && nv_gpu_matrix_k(profile, chipset);
    setProperty("NVHasTensorCores", hasTensorCores ? kOSBooleanTrue : kOSBooleanFalse);
    if (_gpuInfo.rtCoreCountValid)
        setProperty("NVRTCoreCount", static_cast<uint64_t>(_gpuInfo.rtCoreCount), 32);
    setProperty("NVFragmentInterlockCbuf", static_cast<uint64_t>(NV_FRAGMENT_INTERLOCK_CBUF_INDEX), 32);
    setProperty("NVBar1Length", static_cast<uint64_t>(_gpuInfo.bar1Length), 64);
    setProperty("NVBar1WcRingCap", static_cast<uint64_t>(_gpuInfo.bar1WcBudgetBytes), 64);
    if (_gpuInfo.zcull.subregionCount)
        setProperty("NVZcullInfo", &_gpuInfo.zcull, sizeof(_gpuInfo.zcull));
    setProperty("NVCompressionSupported", (_gpuInfo.compressionSupported != 0) ? kOSBooleanTrue : kOSBooleanFalse);
    {
        NVScopedLock properties(_propertyLock);
        publishResetGenerationLocked();
        setProperty("NVPMResumeGen", static_cast<uint64_t>(_pmResumeGen), 32);
    }
    setProperty("NVClassGpfifo", static_cast<uint64_t>(_gpuInfo.classes.clsGpfifo), 32);
    setProperty("NVClassEng3D", static_cast<uint64_t>(_gpuInfo.classes.clsEng3D), 32);
    setProperty("NVClassCompute", static_cast<uint64_t>(_gpuInfo.classes.clsCompute), 32);
    setProperty("NVClassCopy", static_cast<uint64_t>(_gpuInfo.classes.clsCopy), 32);
    const auto decodeClass = _gpuInfo.nvdecEngineCount && _gpuInfo.classes.clsCopy ? _gpuInfo.classes.clsNvdec : 0U;
    setProperty("NVClassNvdec", static_cast<uint64_t>(decodeClass), 32);
    setProperty("NVNvdecEngineCount", static_cast<uint64_t>(_gpuInfo.nvdecEngineCount), 32);
    nvVideoPublishDecodeProperties(this, _gpuInfo.arch, decodeClass);
    const auto encodeClass = _gpuInfo.nvencEngineCount && _gpuInfo.classes.clsCopy ? _gpuInfo.classes.clsNvenc : 0U;
    if (nvVideoImplementedDecodeMask(_gpuInfo.arch, decodeClass) ||
        nvVideoImplementedEncodeMask(_gpuInfo.arch, encodeClass)) {
        setProperty("IOVARendererID", 0x1040008ULL, 32);
        setProperty("IODVDBundleName", "NVVADriver");
        setProperty("IOGVACodec", "NVDEC");
    }
    nvVideoPublishEncodeProperties(this, _gpuInfo.arch, encodeClass);
    if (_gpuInfo.nvencEngineCount) {
        setProperty("NVClassNvenc", static_cast<uint64_t>(_gpuInfo.classes.clsNvenc), 32);
        setProperty("NVNvencEngineCount", static_cast<uint64_t>(_gpuInfo.nvencEngineCount), 32);
    }
    if (_pciDevice != nullptr) {
        publishPcieSlot(this, _pciDevice);
        OSObject *count = _pciDevice->copyProperty("NVTPCCount");
        if (OSDynamicCast(OSNumber, count))
            setProperty("NVTPCCount", count);
        OSSafeReleaseNULL(count);
    }
    updateDisplayProperties();
}

uint32_t NVAccelerator::tmpTotalVRAM() {
    return (_gpuInfo.vramSizeBytes > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(_gpuInfo.vramSizeBytes);
}

uint64_t NVAccelerator::totalTextureMemory() { return _gpuInfo.vramSizeBytes; }

IOMemoryDescriptor *NVAccelerator::getStampMemory(unsigned int *outOffset) {
    // IOAccelDevice2::deviceStart() retains the returned descriptor and adds *outOffset to the user mapping.
    if (outOffset != nullptr) {
        *outOffset = 0;
    }
    return _stampMem;
}

IOAccelEventMachine2 *NVAccelerator::newEventMachine() {
    NVEventMachine *em = NVEventMachine::withAccelerator(this);
    _eventMachine = em;
    return em;
}

IOAccelTask *NVAccelerator::createUserGPUTask() {
    GpuUse use(this);
    return use ? NVTask::withAccelerator(this, false) : nullptr;
}

IOAccelTask *NVAccelerator::createKernelGPUTask() { return NVTask::withAccelerator(this, true); }

bool NVAccelerator::configIsHeadless() { return _gpuInfo.displayCapability == NVRM_DISPLAYLESS; }

void NVAccelerator::populateAccelConfig(IOAccelConfig *config) {
    if (config == nullptr) {
        return;
    }
    // Preserve IOGraphicsAccelerator2 defaults outside the verified fields.
    auto *raw = reinterpret_cast<uint8_t *>(config);
    *reinterpret_cast<const char **>(raw + 0x00) = _gpuInfo.chipName;
    constexpr uint32_t kHeadless = 1U << 11;
    auto &flags = *reinterpret_cast<uint32_t *>(raw + 0x08);
    flags = (flags & ~kHeadless) | 0x00440100U | (configIsHeadless() ? kHeadless : 0U);
    *reinterpret_cast<uint32_t *>(raw + 0x0c) = 0x0FU;
    *reinterpret_cast<uint32_t *>(raw + 0x18) = kNVNumStamps;
    *reinterpret_cast<uint64_t *>(raw + 0x20) = _gpuInfo.vramSizeBytes;
    *reinterpret_cast<uint32_t *>(raw + 0x28) = 4U;
    *reinterpret_cast<uint16_t *>(raw + 0x30) = 16384U;
    *reinterpret_cast<uint16_t *>(raw + 0x32) = 16384U;
    raw[0x46] = 1;
    raw[0x47] = 1;
    // Enable IODMACommand pooling (0x40), per-pipe workloop (0x08), WSAA swap-copy (0x02), and coalescing (0x01).
    *reinterpret_cast<uint32_t *>(raw + 0x64) |= 0x4BU;
    updateDisplayProperties();
}

uint64_t NVAccelerator::calcMaxGPUPhysicalMemoryBytes(unsigned long long totalSysMem) {
    constexpr uint64_t kMinBudget = 512ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kThreshBytes = 1536ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    if (totalSysMem < kThreshBytes) {
        return kMinBudget;
    }
    const uint64_t third = totalSysMem / 3ULL;
    return (third + kGiB - 1ULL) & ~(kGiB - 1ULL);
}

void NVAccelerator::pmPreSuspendCallback(void *context) {
    auto *self = static_cast<NVAccelerator *>(context);
    if (self != nullptr) {
        self->handlePreSuspend();
    }
}

void NVAccelerator::pmPostResumeCallback(void *context, bool vramPreserved) {
    auto *self = static_cast<NVAccelerator *>(context);
    if (self != nullptr) {
        self->handlePostResume(vramPreserved);
    }
}

void NVAccelerator::advancePowerGeneration() {
    // Odd generations close userspace admission until the channels and their mappings are ready.
    ++_pmResumeGen;
    if (_statusPage)
        __atomic_store_n(&_statusPage->pmResumeGen, _pmResumeGen, __ATOMIC_RELEASE);
    NVScopedLock properties(_propertyLock);
    if (setProperty("NVPMResumeGen", static_cast<uint64_t>(_pmResumeGen), 32))
        publishPropertyMirror();
}

void NVAccelerator::handlePreSuspend() {
    if (!_pmLock) {
        return;
    }
    NVScopedLock pmGuard(_pmLock);
    if (__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE)) {
        return;
    }
    {
        NVScopedLock stampGuard(_stampAllocLock);
        __atomic_store_n(&_pmQuiesced, true, __ATOMIC_RELEASE);
        stampGuard.unlock();
        advancePowerGeneration();
        stampGuard.lock();
        while (_gpuUsers > 1)
            IOLockSleep(_stampAllocLock, &_gpuUsers, THREAD_UNINT);
    }

    setPtimerActive(false);
    drainWarmVasPool(false);
    redirectBar1Mappings(true);
    forEachActiveChannel([](NVChannel *ch) { ch->quiesceForSleep(); });
    drainVideoSessions();
    if (drainAllPagingOps()) {
        flushSysPagingCache(false);
        drainImports();
        trimVram(true);
    }
}

void NVAccelerator::handlePostResume(bool vramPreserved) {
    if (!_pmLock) {
        return;
    }
    NVScopedLock pmGuard(_pmLock);
    if (!__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE)) {
        return;
    }
    if (!vramPreserved)
        ++_vramLossGeneration;
    drainImports();
    setPtimerActive(true);
    forEachActiveChannel([](NVChannel *ch) { ch->resumeFromSleep(); });
    redirectBar1Mappings(false);
    advancePowerGeneration();
    {
        NVScopedLock stampGuard(_stampAllocLock);
        __atomic_store_n(&_pmQuiesced, false, __ATOMIC_RELEASE);
    }
    drainVideoSessions();
    trimVram(true);
    if (_eventMachine != nullptr) {
        _eventMachine->signalWaitingStamps();
    }
    signalStampsUpdated();
    if (_vasPoolLock != nullptr) {
        IOLockLock(_vasPoolLock);
        if (_vasRefillCall != nullptr) {
            _vasPoolStopping = false;
            scheduleVasPoolRefillLocked();
        }
        IOLockUnlock(_vasPoolLock);
    }
}

bool NVAccelerator::allocAndMapUserVaspace(NVWarmVaspaceEntry *out) {
    if (out == nullptr || _rmAdapter == nullptr || __atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE)) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    NVRMVASpaceHandle *vas = nullptr;
    if (nvrm_kpi_vaspace_alloc(_rmAdapter, 0, 0, &vas) != kIOReturnSuccess || vas == nullptr) {
        return false;
    }
    uint64_t stampVa = 0;
    uint64_t tsPoolVa = 0;
    if (getStampRmMemory() != nullptr && _stampMemSize > 0) {
        uint64_t mappedVa = 0;
        if (nvrm_kpi_map_gpu_va(_rmAdapter, vas, getStampRmMemory(), 0, 0, _stampMemSize, 0, &mappedVa) !=
            kIOReturnSuccess) {
            nvrm_kpi_vaspace_free(_rmAdapter, vas);
            return false;
        }
        stampVa = mappedVa;
        if (_tsPoolRmMem != nullptr && getTsPoolSize() > 0) {
            uint64_t tsMappedVa = 0;
            if (nvrm_kpi_map_gpu_va(_rmAdapter, vas, _tsPoolRmMem, 0, 0, getTsPoolSize(), 0, &tsMappedVa) ==
                kIOReturnSuccess) {
                tsPoolVa = tsMappedVa;
            }
        }
    }
    out->vaspace = vas;
    out->stampGpuVa = stampVa;
    out->tsPoolGpuVa = tsPoolVa;
    return true;
}

void NVAccelerator::freeWarmVaspaceEntry(const NVWarmVaspaceEntry &entry) {
    if (entry.vaspace == nullptr || _rmAdapter == nullptr) {
        return;
    }
    if (entry.tsPoolGpuVa != 0 && _tsPoolRmMem != nullptr) {
        nvrm_kpi_unmap_gpu_va(_rmAdapter, entry.vaspace, _tsPoolRmMem, entry.tsPoolGpuVa);
    }
    if (entry.stampGpuVa != 0 && getStampRmMemory() != nullptr) {
        nvrm_kpi_unmap_gpu_va(_rmAdapter, entry.vaspace, getStampRmMemory(), entry.stampGpuVa);
    }
    nvrm_kpi_vaspace_free(_rmAdapter, entry.vaspace);
}

void NVAccelerator::scheduleVasPoolRefillLocked() {
    if (_vasPoolStopping || _vasRefillScheduled || _vasRefillRunning || _vasRefillCall == nullptr ||
        _vasPoolCount >= kMaxWarmVasPool || __atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE)) {
        return;
    }
    _vasRefillScheduled = true;
    thread_call_enter(_vasRefillCall);
}

void NVAccelerator::scheduleVasPoolRefill() {
    if (_vasPoolLock == nullptr) {
        return;
    }
    IOLockLock(_vasPoolLock);
    scheduleVasPoolRefillLocked();
    IOLockUnlock(_vasPoolLock);
}

void NVAccelerator::vasPoolRefillTrampoline(thread_call_param_t p0, thread_call_param_t p1) {
    (void)p1;
    auto *self = static_cast<NVAccelerator *>(p0);
    if (self != nullptr) {
        self->runVasPoolRefill();
    }
}

void NVAccelerator::runVasPoolRefill() {
    if (_vasPoolLock == nullptr) {
        return;
    }
    IOLockLock(_vasPoolLock);
    _vasRefillScheduled = false;
    _vasRefillRunning = true;
    while (!_vasPoolStopping && _vasPoolCount < kMaxWarmVasPool && !__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE)) {
        IOLockUnlock(_vasPoolLock);
        NVWarmVaspaceEntry entry {};
        const bool ok = allocAndMapUserVaspace(&entry);
        IOLockLock(_vasPoolLock);
        if (!ok) {
            break;
        }
        if (_vasPoolStopping || _vasPoolCount >= kMaxWarmVasPool || __atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE)) {
            IOLockUnlock(_vasPoolLock);
            freeWarmVaspaceEntry(entry);
            IOLockLock(_vasPoolLock);
            break;
        }
        _vasPool[_vasPoolCount++] = entry;
    }
    _vasRefillRunning = false;
    if (_vasPoolStopping || _vasPoolWaiters > 0) {
        IOLockWakeup(_vasPoolLock, &_vasRefillRunning, false);
    }
    IOLockUnlock(_vasPoolLock);
}

void NVAccelerator::drainWarmVasPool(bool permanentStop) {
    if (_vasPoolLock == nullptr) {
        return;
    }
    thread_call_t freeCall = nullptr;
    NVWarmVaspaceEntry drained[kMaxWarmVasPool] {};
    uint32_t drainedCount = 0U;
    IOLockLock(_vasPoolLock);
    _vasPoolStopping = true;
    if (_vasRefillCall != nullptr && thread_call_cancel(_vasRefillCall)) {
        _vasRefillScheduled = false;
    }
    ++_vasPoolWaiters;
    while (_vasRefillRunning || _vasRefillScheduled) {
        IOLockSleep(_vasPoolLock, &_vasRefillRunning, THREAD_UNINT);
    }
    --_vasPoolWaiters;
    if (permanentStop && _vasRefillCall != nullptr) {
        thread_call_cancel(_vasRefillCall);
        freeCall = _vasRefillCall;
        _vasRefillCall = nullptr;
        _vasRefillScheduled = false;
    }
    drainedCount = _vasPoolCount;
    for (uint32_t i = 0; i < drainedCount; ++i) {
        drained[i] = _vasPool[i];
    }
    memset(_vasPool, 0, sizeof(_vasPool));
    _vasPoolCount = 0;
    IOLockUnlock(_vasPoolLock);

    for (uint32_t i = 0; i < drainedCount; ++i) {
        freeWarmVaspaceEntry(drained[i]);
    }
    if (freeCall != nullptr) {
        for (uint32_t i = 0U; i < 100U && !thread_call_free(freeCall); ++i) {
            IOSleep(1);
        }
    }
}

IOReturn NVAccelerator::acquireUserVaspace(NVRMVASpaceHandle **outVaspace,
                                           uint64_t *outStampGpuVa,
                                           uint64_t *outTsPoolGpuVa) {
    if (outVaspace == nullptr || outStampGpuVa == nullptr || outTsPoolGpuVa == nullptr || _rmAdapter == nullptr) {
        return kIOReturnBadArgument;
    }
    *outVaspace = nullptr;
    *outStampGpuVa = 0;
    *outTsPoolGpuVa = 0;

    if (_vasPoolLock != nullptr) {
        IOLockLock(_vasPoolLock);
        if (_vasPoolCount > 0U && !_vasPoolStopping && !__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE)) {
            const NVWarmVaspaceEntry entry = _vasPool[--_vasPoolCount];
            memset(&_vasPool[_vasPoolCount], 0, sizeof(entry));
            scheduleVasPoolRefillLocked();
            IOLockUnlock(_vasPoolLock);
            *outVaspace = entry.vaspace;
            *outStampGpuVa = entry.stampGpuVa;
            *outTsPoolGpuVa = entry.tsPoolGpuVa;
            return kIOReturnSuccess;
        }
        IOLockUnlock(_vasPoolLock);
    }

    NVWarmVaspaceEntry fresh {};
    if (!allocAndMapUserVaspace(&fresh)) {
        return kIOReturnNoResources;
    }
    *outVaspace = fresh.vaspace;
    *outStampGpuVa = fresh.stampGpuVa;
    *outTsPoolGpuVa = fresh.tsPoolGpuVa;
    scheduleVasPoolRefill();
    return kIOReturnSuccess;
}

void NVAccelerator::systemWillSleep() {
    super::systemWillSleep();
    handlePreSuspend();
}

void NVAccelerator::setPtimerActive(bool active) {
    NVScopedLock guard(_statusLock);
    _ptimerSuspended = !active;
    publishPtimerLocked(0, 0);
    if (active) {
        calibratePtimerLocked();
    }
}

void NVAccelerator::calibratePtimerLocked() {
    if (_rmAdapter == nullptr) {
        return;
    }
    uint64_t bestSpan = UINT64_MAX;
    uint64_t bestHost = 0;
    uint64_t bestGpuNs = 0;
    bool gotSample = false;

    // The shortest host interval gives the tightest bound on GPU timestamp error.
    for (uint32_t i = 0; i < 3U; ++i) {
        const uint64_t t0 = mach_absolute_time();
        uint64_t gpuNs = 0;
        const IOReturn rc = nvrm_kpi_read_ptimer(_rmAdapter, &gpuNs);
        const uint64_t t1 = mach_absolute_time();
        if (rc == kIOReturnSuccess && gpuNs != 0 && t1 >= t0) {
            const uint64_t span = t1 - t0;
            if (!gotSample || span < bestSpan) {
                bestSpan = span;
                bestHost = t0 + (span >> 1);
                bestGpuNs = gpuNs;
                gotSample = true;
            }
        }
    }

    if (gotSample) {
        uint64_t hostNs = 0;
        absolutetime_to_nanoseconds(bestHost, &hostNs);
        publishPtimerLocked(hostNs, bestGpuNs);
    }
}

void NVAccelerator::publishPtimerLocked(uint64_t hostNs, uint64_t gpuNs) {
    _ptimerCalibHostNs = hostNs;
    _ptimerCalibGpuNs = gpuNs;
    if (_statusPage != nullptr) {
        const uint32_t seq = __atomic_load_n(&_statusPage->ptimerSeq, __ATOMIC_RELAXED);
        __atomic_store_n(&_statusPage->ptimerSeq, seq + 1U, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        __atomic_store_n(&_statusPage->ptimerCalibHostNs, hostNs, __ATOMIC_RELAXED);
        __atomic_store_n(&_statusPage->ptimerCalibGpuNs, gpuNs, __ATOMIC_RELAXED);
        __atomic_store_n(&_statusPage->ptimerSeq, seq + 2U, __ATOMIC_RELEASE);
    }
}

bool NVAccelerator::gpuPtimerRangeToHostTicks(uint64_t startNs,
                                              uint64_t endNs,
                                              uint64_t &startTicks,
                                              uint64_t &endTicks) {
    if (_statusLock == nullptr || startNs == 0 || endNs < startNs) {
        return false;
    }
    NVScopedLock guard(_statusLock);
    if (_ptimerSuspended) {
        return false;
    }
    uint64_t nowNs = 0;
    absolutetime_to_nanoseconds(mach_absolute_time(), &nowNs);
    if (_ptimerCalibHostNs == 0 || nowNs - _ptimerCalibHostNs >= 1000000000ULL) {
        const uint64_t oldHost = _ptimerCalibHostNs;
        calibratePtimerLocked();
        if (_ptimerCalibHostNs == oldHost) {
            return false;
        }
        absolutetime_to_nanoseconds(mach_absolute_time(), &nowNs);
    }
    // Map both endpoints against one correlation and reject a completion ahead of its host observation.
    uint64_t hostEnd = 0;
    if (endNs >= _ptimerCalibGpuNs) {
        const uint64_t delta = endNs - _ptimerCalibGpuNs;
        if (_ptimerCalibHostNs > nowNs || delta > nowNs - _ptimerCalibHostNs) {
            return false;
        }
        hostEnd = _ptimerCalibHostNs + delta;
    } else {
        const uint64_t delta = _ptimerCalibGpuNs - endNs;
        if (delta >= _ptimerCalibHostNs) {
            return false;
        }
        hostEnd = _ptimerCalibHostNs - delta;
    }
    const uint64_t span = endNs - startNs;
    if (span >= hostEnd) {
        return false;
    }
    nanoseconds_to_absolutetime(hostEnd - span, &startTicks);
    nanoseconds_to_absolutetime(hostEnd, &endTicks);
    return true;
}

IOAccelFenceMachine *NVAccelerator::getFenceMachine() const {
    return *reinterpret_cast<IOAccelFenceMachine *const *>(reinterpret_cast<const uint8_t *>(this) + 0x390U);
}

void NVAccelerator::systemDidWake() {
    if (_rmAdapter && nvrm_kpi_power_resume(_rmAdapter) != kIOReturnSuccess) {
        return;
    }
    super::systemDidWake();
    handlePostResume(true);
}

bool NVAccelerator::configureDevice(IOPCIDevice *pci) {
    (void)pci;
    return (_rmAdapter != nullptr);
}

void NVAccelerator::teardownDevice(IOPCIDevice *pci) { (void)pci; }

IOAccelDisplayMachine *NVAccelerator::newDisplayMachine() { return OSTypeAlloc(NVDisplayMachine); }

IOAccelDisplayPipe *NVAccelerator::newDisplayPipe() {
    // IOGraphicsAccelerator2::createDisplayPipe() calls init() on the returned object.
    return OSTypeAlloc(NVDisplayPipe);
}

IOAccelShared2 *NVAccelerator::newShared() { return NVShared::withAccelerator(this); }

IOAccelCommandQueue *NVAccelerator::newCommandQueue() { return NVCommandQueue::withAccelerator(this); }

IOAccelBlockFence *NVAccelerator::newBlockFence() { return NVBlockFence::withAccelerator(this); }

IOAccelGLContext2 *NVAccelerator::newGLContext() { return nullptr; }

IOAccelCLContext2 *NVAccelerator::newCLContext() { return nullptr; }

IOAccelSurface *NVAccelerator::newSurface() { return nullptr; }

IOAccel2DContext2 *NVAccelerator::new2DContext() { return nullptr; }

IOAccelVideoContext2 *NVAccelerator::newVideoContext() { return NVVideoContext::withAccelerator(this); }

IOAccelSysMemory *NVAccelerator::newSysMemory() { return NVSysMemory::withAccelerator(this); }

IOAccelVidMemory *NVAccelerator::newVidMemory() { return NVVidMemory::withAccelerator(this); }

IOAccelResource2 *NVAccelerator::newResource() { return NVResource::withAccelerator(this); }

IOAccelStatistics2 *NVAccelerator::newStatistics() {
    // IOGraphicsAccelerator2::start() calls init(this) on the returned object.
    return OSTypeAlloc(NVStatistics);
}

IOAccelMemoryMap *NVAccelerator::newMemoryMap() { return NVMemoryMap::withAccelerator(this); }

unsigned int NVAccelerator::resourceTypeForIOSurface(IOSurface *surface) {
    if (_rmAdapter != nullptr &&
        nvClassifyIOSurfaceForVram(surface, _gpuInfo.smVersion, nullptr, nullptr, nullptr, nullptr, nullptr)) {
        return 0xC0U;
    }
    return 0x80U;
}

bool NVAccelerator::submitSwapCopy(IOAccelEvent *ev, IOAccelResource2 *src, IOAccelResource2 *dst) {
    if (src == nullptr || dst == nullptr || _pagingChannel == nullptr || _eventMachine == nullptr) {
        return false;
    }
    struct SwapBuffer {
        NVRMOpenAdapter *adapter;
        IOAccelResource2 *prepared = nullptr;
        NVResource *storage = nullptr;
        NVResource *wrapper = nullptr;
        IOAccelMemory *memory = nullptr;
        NVRMMemoryHandle *vid = nullptr;
        uint32_t format = 0U;

        bool prepare(IOAccelResource2 *resource) {
            if (!resource->prepare()) {
                return false;
            }
            prepared = resource;
            storage = OSDynamicCast(NVResource, NVResource::resolveStorageResource(resource));
            if (!storage || !storage->resolveDisplayPixelFormat(&format)) {
                return false;
            }
            if (resource != storage) {
                wrapper = OSDynamicCast(NVResource, resource);
            }
            memory = storage->preparedMemory();
            if (auto *vram = OSDynamicCast(NVVidMemory, memory)) {
                vid = vram->retainRmMemory();
                return vid != nullptr;
            }
            return memory != nullptr;
        }

        ~SwapBuffer() {
            if (vid) {
                nvrm_kpi_release_memory(adapter, vid);
            }
            if (prepared) {
                prepared->complete();
            }
        }

        void gather(NVEventMachine *events, IOAccelEvent *wait) const {
            IOAccelEvent pending {};
            storage->gatherResourceEvents(&pending);
            events->mergeEvent(&pending, wait);
            if (wrapper) {
                wrapper->gatherResourceEvents(&pending);
                events->mergeEvent(&pending, wait);
            }
        }

        void record(const IOAccelEvent *event) const {
            storage->recordPagingEventOnResource(event);
            if (wrapper) {
                wrapper->recordPagingEventOnResource(event);
            }
        }
    };

    SwapBuffer from {_rmAdapter};
    SwapBuffer to {_rmAdapter};
    if (!from.prepare(src) || !to.prepare(dst) || from.format != to.format) {
        return false;
    }

    const uint32_t width = from.storage->getWidth();
    const uint32_t height = from.storage->getHeight();
    if (!width || !height || width != to.storage->getWidth() || height != to.storage->getHeight()) {
        return false;
    }

    const uint32_t bpp = from.format == NVRM_DISPLAY_FMT_RF16GF16BF16AF16 ? 8U : 4U;
    const uint64_t lineBytes = static_cast<uint64_t>(width) * bpp;
    const bool linearToTiled =
        to.storage->hasLinearShadow() && (!to.storage->hasPitchLinearCache() || !from.storage->hasLinearShadow());
    const auto &linear = linearToTiled ? from : to;
    const auto &other = linearToTiled ? to : from;
    const bool pitched = linear.storage->hasPitchLinearCache();
    const uint32_t pitch = pitched ? linear.storage->getPitch() : linear.storage->getLinearPitch();
    const uint64_t bytes = static_cast<uint64_t>(pitch) * height;
    const bool validBacking =
        pitched ? linear.vid && !linear.storage->isFallenBackToSysMem() : linear.storage->isLinearSwapBuffer();
    if (!validBacking || pitch < lineBytes || bytes > linear.memory->getLength()) {
        return false;
    }

    IOAccelEvent waitEv {};
    IOAccelEvent swapEv {};
    _eventMachine->initEvent(&waitEv);
    _eventMachine->initEvent(&swapEv);
    from.gather(_eventMachine, &waitEv);
    to.gather(_eventMachine, &waitEv);

    if (const auto *shadow = other.storage->getLinearShadowInfo()) {
        const auto &level = shadow->levels[0];
        if (!other.vid ||
            other.storage->isFallenBackToSysMem() ||
            shadow->bpp != bpp ||
            level.widthEl != width ||
            level.heightEl != height ||
            level.depthEl != 1U ||
            level.tiledRowStrideBytes < lineBytes ||
            level.yLog2 > 5U) {
            return false;
        }
        const bool pitchLinear = other.storage->hasPitchLinearCache();
        const uint32_t rows = pitchLinear ? 1U : 8U << level.yLog2;
        const uint64_t tiledBytes =
            static_cast<uint64_t>(level.tiledRowStrideBytes) * ((height + rows - 1U) & ~(rows - 1U));
        const uint64_t length = other.memory->getLength();
        if (level.tiledOffsetBytes > length || tiledBytes > length - level.tiledOffsetBytes) {
            return false;
        }

        NVPagingTexBlitDesc blit {};
        blit.tiledOffsetBytes = level.tiledOffsetBytes;
        blit.linearRowPitch = pitch;
        blit.tiledRowPitch = level.tiledRowStrideBytes;
        blit.lineBytes = static_cast<uint32_t>(lineBytes);
        blit.heightEl = height;
        blit.tiledFullWidthBytes = level.tiledRowStrideBytes;
        blit.tiledFullHeightEl = height;
        blit.tiledDepthEl = level.depthEl;
        blit.yLog2 = level.yLog2;
        blit.zLog2 = level.zLog2;
        blit.blackwellGobKind = level.blackwellGobKind;
        blit.linearToTiled = linearToTiled;
        blit.pitchLinear = pitchLinear;
        if (!submitPagingCopyTexture(
                linear.memory, other.memory, other.vid, &blit, 1U, linearToTiled, &waitEv, &swapEv, linear.vid)) {
            return false;
        }
    } else {
        if (!from.storage->isLinearSwapBuffer() ||
            pitch != from.storage->getLinearPitch() ||
            bytes > from.memory->getLength() ||
            !submitPagingCopyLinear(from.memory, from.vid, 0, to.memory, to.vid, 0, bytes, &waitEv, &swapEv)) {
            return false;
        }
    }

    from.record(&swapEv);
    to.record(&swapEv);
    if (ev) {
        _eventMachine->mergeEvent(&swapEv, ev);
    }
    dst->dirtyLevel(0U, 0U);
    if (to.vid) {
        to.storage->markGpuVidWrite();
    }
    return true;
}

IODMACommand *NVAccelerator::createIODMACommand() {
    IOMapper *mapper = (_pciDevice != nullptr) ? IOMapper::copyMapperForDevice(_pciDevice) : nullptr;
    IODMACommand *cmd =
        IODMACommand::withSpecification(kIODMACommandOutputHost64, 47, 0, IODMACommand::kMapped, 0, 4096, mapper);
    OSSafeReleaseNULL(mapper);
    return cmd;
}
