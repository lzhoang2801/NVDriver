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
#include <IOKit/IOMessage.h>
#include <kern/clock.h>
#include <kern/sched_prim.h>
#include <libkern/OSAtomic.h>

#include "../../../NVGpuCapabilities.h"
#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVAppleAVD.hpp"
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

static constexpr size_t kAccelLockOffset = 0x88;
static constexpr size_t kAccelLockWaitersOffset = 0x90;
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

NVRMMemoryHandle *NVAccelerator::importDmaMemory(IOMemoryDescriptor *mem, uint64_t bytes, uint32_t flags) {
    constexpr uint32_t kDmaAddressBits = 47;
    if (!mem || !bytes || (bytes & PAGE_MASK) || bytes > mem->getLength() || bytes / PAGE_SIZE > kNVMaxImportPages)
        return nullptr;
    // RM owns both the descriptor wire and the command that produced the imported IOVAs.
    mem->retain();
    if (mem->prepare(kIODirectionInOut) != kIOReturnSuccess) {
        mem->release();
        return nullptr;
    }
    IOMapper *mapper = IOMapper::copyMapperForDevice(_pciDevice);
    auto *dma = IODMACommand::withSpecification(
        kIODMACommandOutputHost64, kDmaAddressBits, PAGE_SIZE, IODMACommand::kMapped, 0, 1, mapper);
    OSSafeReleaseNULL(mapper);
    const auto count = static_cast<uint32_t>(bytes / PAGE_SIZE);
    uint64_t stampPages[kNVStampMemorySize / PAGE_SIZE];
    uint64_t *pages = nullptr;
    if (dma && dma->setMemoryDescriptor(mem, true) == kIOReturnSuccess)
        pages = bytes <= kNVStampMemorySize ? stampPages : IONew(uint64_t, count);
    NVRMMemoryHandle *handle = nullptr;
    if (pages) {
        UInt64 offset = 0;
        uint32_t i = 0;
        for (; i < count; ++i) {
            IODMACommand::Segment64 segment {};
            UInt32 n = 1;
            if (dma->gen64IOVMSegments(&offset, &segment, &n) != kIOReturnSuccess ||
                n != 1 ||
                segment.fLength != PAGE_SIZE ||
                !segment.fIOVMAddr ||
                (segment.fIOVMAddr & PAGE_MASK))
                break;
            pages[i] = segment.fIOVMAddr;
        }
        if (i == count && nvrm_kpi_import_dma_memory(_rmAdapter, dma, pages, count, flags, &handle) != kIOReturnSuccess)
            handle = nullptr;
        if (pages != stampPages)
            IODelete(pages, uint64_t, count);
    }
    if (!handle) {
        if (dma) {
            dma->clearMemoryDescriptor(true);
            dma->release();
        }
        mem->complete(kIODirectionInOut);
        mem->release();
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
    if (!mem)
        return nullptr;
    auto *imported = importDmaMemory(mem, bytes, NVRM_MEM_FLAG_SYSMEM | cache);
    mem->release();
    if (!imported)
        return nullptr;
    uint64_t va = 0;
    if (nvrm_kpi_map_gpu_va(_rmAdapter, nullptr, imported, 0, 0, bytes, 0, &va) != kIOReturnSuccess || !va) {
        nvrm_kpi_free_memory(_rmAdapter, imported);
        return nullptr;
    }
    handle = imported;
    gpuVa = va;
    return mem;
}

void NVAccelerator::destroyStampMemory(NVRMOpenAdapter *adapter) {
    if (adapter && _stampRmMem) {
        if (_stampGpuVa != 0) {
            nvrm_kpi_unmap_gpu_va(adapter, nullptr, _stampRmMem, _stampGpuVa);
            _stampGpuVa = 0;
        }
        nvrm_kpi_free_memory(adapter, _stampRmMem);
        _stampRmMem = nullptr;
    }
    OSSafeReleaseNULL(_stampMem);
}

void NVAccelerator::destroyTsPoolMemory(NVRMOpenAdapter *adapter) {
    if (adapter && _tsPoolRmMem) {
        if (_tsPoolGpuVa != 0) {
            nvrm_kpi_unmap_gpu_va(adapter, nullptr, _tsPoolRmMem, _tsPoolGpuVa);
            _tsPoolGpuVa = 0;
        }
        nvrm_kpi_free_memory(adapter, _tsPoolRmMem);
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
    IOLock *uploadLock = IOLockAlloc();
    if (stageRanges == nullptr || stageBlits == nullptr || uploadLock == nullptr) {
        if (uploadLock != nullptr)
            IOLockFree(uploadLock);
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
    const auto failStart = [provider] {
        provider->messageClients(NVRM_MSG_ACCELERATOR_START_FAILED);
        return false;
    };

    const uint32_t kpiVer = nvrm_kpi_get_version();
    if (kpiVer != NVRM_OPEN_KPI_VERSION) {
        NVGFX_LOG("NVRMOpen KPI version mismatch (got %u, expected %u)", kpiVer, NVRM_OPEN_KPI_VERSION);
        return failStart();
    }

    const uint8_t bus = _pciDevice->getBusNumber();
    const uint8_t dev = _pciDevice->getDeviceNumber();
    const uint8_t fn = _pciDevice->getFunctionNumber();

    _rmAdapter = nvrm_kpi_lookup_adapter_by_bdf(0, bus, dev, fn);
    if (_rmAdapter == nullptr) {
        NVGFX_LOG("NVRMOpen adapter not found for PCI %02x:%02x.%x", bus, dev, fn);
        return failStart();
    }

    if (nvrm_kpi_get_gpu_info(_rmAdapter, &_gpuInfo) != kIOReturnSuccess) {
        NVGFX_LOG("Failed to query NVRMGpuInfo from NVRMOpen");
        return failStart();
    }

    if (_gpuInfo.arch == NVRM_ARCH_UNSUPPORTED) {
        NVGFX_LOG("Rejecting unsupported architecture");
        return failStart();
    }

    _stampMem = IOBufferMemoryDescriptor::inTaskWithOptions(
        kernel_task,
        kIODirectionInOut | kIOMemoryKernelUserShared | kIOMemoryPhysicallyContiguous,
        kNVStampMemorySize,
        PAGE_SIZE);
    if (_stampMem == nullptr) {
        NVGFX_LOG("Failed to allocate lock-free stamp memory");
        return failStart();
    }
    memset(_stampMem->getBytesNoCopy(), 0, kNVStampMemorySize);
    _stampMemSize = kNVStampMemorySize;
    _stampRmMem = importDmaMemory(_stampMem, _stampMemSize, NVRM_MEM_FLAG_SYSMEM | NVRM_MEM_FLAG_CACHED);
    if (!_stampRmMem ||
        nvrm_kpi_map_gpu_va(_rmAdapter, nullptr, _stampRmMem, 0, 0, _stampMemSize, 0, &_stampGpuVa) !=
            kIOReturnSuccess ||
        !_stampGpuVa) {
        _stampGpuVa = 0;
        destroyStampMemory(_rmAdapter);
        NVGFX_LOG("Failed to map stamp memory into GMMU");
        return failStart();
    }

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

    _idleDrainCall =
        thread_call_allocate_with_options(idleDrainAction, this, THREAD_CALL_PRIORITY_KERNEL, THREAD_CALL_OPTIONS_ONCE);
    _stampAllocLock = IOLockAlloc();
    _pagingLock = IOLockAlloc();
    _sysPagingCacheLock = IOLockAlloc();
    _pmLock = IOLockAlloc();
    _statusLock = IOLockAlloc();
    _propertyLock = IOLockAlloc();
    _mappingLock = IOLockAlloc();
    _vramSlabLock = IOLockAlloc();
    _vramSlabs = static_cast<NVVramSlab *>(IOMallocZero(sizeof(NVVramSlab) * kMaxVramSlabs));
    auto rollback = [this] {
        if (_vramSlabs) {
            IOFree(_vramSlabs, sizeof(NVVramSlab) * kMaxVramSlabs);
            _vramSlabs = nullptr;
        }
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
        destroyTsPoolMemory(_rmAdapter);
        destroyStampMemory(_rmAdapter);
    };
    if (!_idleDrainCall ||
        _stampAllocLock == nullptr ||
        _pagingLock == nullptr ||
        _sysPagingCacheLock == nullptr ||
        _pmLock == nullptr ||
        _statusLock == nullptr ||
        _propertyLock == nullptr ||
        _mappingLock == nullptr ||
        _vramSlabLock == nullptr ||
        _vramSlabs == nullptr) {
        rollback();
        return failStart();
    }
    _sysPagingCacheHead = nullptr;
    _sysPagingCacheTail = nullptr;
    _sysPagingCacheCount = 0;
    _sysPagingPressureMisses = 0;
    _sysPagingCacheBytes = 0;
    _stampBitmap[0] = 0;
    _stampBitmap[1] = 0;
    memset(_stampSlotGen, 0, sizeof(_stampSlotGen));
    memset(_stampChannels, 0, sizeof(_stampChannels));
    memset(_pagingRetireRing, 0, sizeof(_pagingRetireRing));
    _pagingRetireHead = 0;
    _pagingRetireTail = 0;
    _rcWorkLoop = IOWorkLoop::workLoop();
    if (_rcWorkLoop)
        _rcEventSource = IOInterruptEventSource::interruptEventSource(this, &NVAccelerator::rcRecoveryAction);
    if (!_rcEventSource || _rcWorkLoop->addEventSource(_rcEventSource) != kIOReturnSuccess) {
        NVGFX_LOG("Failed to start RC recovery worker");
        OSSafeReleaseNULL(_rcEventSource);
        OSSafeReleaseNULL(_rcWorkLoop);
        rollback();
        return failStart();
    }
    _rcEventSource->enable();

    _sysPagingCacheEnabled = true;
    _tsPoolMem = allocateDmaBuffer(kNVTsPoolSize, NVRM_MEM_FLAG_CACHED, _tsPoolRmMem, _tsPoolGpuVa);

    const bool started = super::start(provider);
    if (started) {
        _pagingChannel =
            NVChannel::withAccelerator(this, NVRM_ENGINE_COPY, 1024U, nullptr, _stampGpuVa, true, _tsPoolGpuVa);
        if (!_pagingChannel)
            _pagingChannel =
                NVChannel::withAccelerator(this, NVRM_ENGINE_GR, 1024U, nullptr, _stampGpuVa, true, _tsPoolGpuVa);
    }
    if (!started || !_pagingChannel) {
        NVGFX_LOG("Failed to start %s", started ? "paging channel" : "IOGraphicsAccelerator2");
        _rcEventSource->disable();
        _rcWorkLoop->removeEventSource(_rcEventSource);
        OSSafeReleaseNULL(_rcEventSource);
        OSSafeReleaseNULL(_rcWorkLoop);
        _sysPagingCacheEnabled = false;
        if (started)
            super::stop(provider);
        rollback();
        return failStart();
    }

    if (nvrm_kpi_register_event_cb(_rmAdapter, &NVAccelerator::rmCompletionCallback, this) != kIOReturnSuccess) {
        NVGFX_LOG("Failed to register RM completion callback");
        _gpuInfo.nvdecEngineCount = 0;
        _gpuInfo.nvencEngineCount = 0;
    }
    initPagingStageRing();
    setPtimerActive(true);

    applyAcceleratorProperties();
    if (nvrm_kpi_register_pm_hooks(_rmAdapter,
                                   &NVAccelerator::pmPreSuspendCallback,
                                   &NVAccelerator::pmPostResumeCallback,
                                   &NVAccelerator::runtimeIdle,
                                   this) != kIOReturnSuccess) {
        NVGFX_LOG("Failed to register accelerator power hooks");
        stop(provider);
        return failStart();
    }
    // Enable the accelerator before publishing so headless GPUs never block in acceleratorWaitEnabled().
    enableAccelerator();
    _appleAVD = NVAVD::publish(this);
    // IOGraphicsAccelerator2::start() leaves service registration to the concrete subclass.
    registerService();
    return true;
}

void NVAccelerator::stop(IOService *provider) {
    if (_appleAVD) {
        _appleAVD->terminate();
        OSSafeReleaseNULL(_appleAVD);
    }
    if (_rmAdapter) {
        nvrm_kpi_unregister_pm_hooks(_rmAdapter, this);
    }
    disableAccelerator();
    {
        NVScopedLock pmGuard(_pmLock);
        closeAdmissionAndJoin(true);
    }
    {
        NVScopedLock guard(_stampAllocLock);
        if (thread_call_cancel(_idleDrainCall))
            --_idleDrainCalls;
        while (_idleDrainCalls)
            IOLockSleep(_stampAllocLock, &_idleDrainCalls, THREAD_UNINT);
    }
    {
        AccelLock accelLock(this);
        if (!drainAllPagingOps())
            NVGFX_LOG("NVAccelerator: paging stop unconfirmed, retaining outstanding DMA storage");
        flushSysPagingCache(true);
        drainImports();
        drainVideoSessions();
    }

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

    // Shutdown signals IOAccel fences. Their final pass in stop() still reads stamp and timestamp buffers.
    auto *stamps = _stampMem;
    auto *tsPool = _tsPoolMem;
    if (stamps)
        stamps->retain();
    if (tsPool)
        tsPool->retain();
    endGpuUse();
    super::stop(provider);
    if (tsPool)
        tsPool->release();
    if (stamps)
        stamps->release();
}

NVAccelerator::GpuUse::GpuUse(NVAccelerator *accel, bool wake) : _wake(wake) {
    if (!accel || !accel->_stampAllocLock || __atomic_load_n(&accel->_pmQuiesced, __ATOMIC_ACQUIRE))
        return;
    if (accel->_gpuInfo.runtimePower) {
        // Stop must also join the intervals before local admission and after the last local use.
        __atomic_fetch_add(&accel->_runtimeUsers, 1U, __ATOMIC_SEQ_CST);
        if (__atomic_load_n(&accel->_pmQuiesced, __ATOMIC_SEQ_CST) || !nvrm_kpi_runtime_get(accel->_rmAdapter, wake)) {
            accel->endRuntimeUse();
            return;
        }
        _runtimeHeld = true;
    }
    NVScopedLock guard(accel->_stampAllocLock);
    if (!accel->_gpuUsers || accel->_stopping || __atomic_load_n(&accel->_pmQuiesced, __ATOMIC_ACQUIRE)) {
        guard.unlock();
        if (_runtimeHeld) {
            nvrm_kpi_runtime_put(accel->_rmAdapter, wake);
            accel->endRuntimeUse();
            _runtimeHeld = false;
        }
        return;
    }
    accel->retain();
    ++accel->_gpuUsers;
    _accel = accel;
}

NVAccelerator::GpuUse::~GpuUse() {
    if (_accel) {
        _accel->endGpuUse();
        if (_runtimeHeld) {
            nvrm_kpi_runtime_put(_accel->_rmAdapter, _wake);
            _accel->endRuntimeUse();
        }
        _accel->release();
    }
}

void NVAccelerator::endRuntimeUse() {
    NVScopedLock guard(_stampAllocLock);
    if (!__atomic_sub_fetch(&_runtimeUsers, 1U, __ATOMIC_SEQ_CST) && _stopping)
        IOLockWakeup(_stampAllocLock, &_gpuUsers, false);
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

bool NVAccelerator::beginChannelShutdownDrain() {
    NVScopedLock guard(_stampAllocLock);
    if (_stopChannelShutdowns)
        return false;
    ++_drainingChannels;
    return true;
}

void NVAccelerator::endChannelShutdownDrain() {
    NVScopedLock guard(_stampAllocLock);
    if (!--_drainingChannels && _stopChannelShutdowns)
        IOLockWakeup(_stampAllocLock, &_drainingChannels, false);
}

void NVAccelerator::joinChannelShutdownDrains() {
    NVScopedLock guard(_stampAllocLock);
    _stopChannelShutdowns = true;
    while (_drainingChannels)
        IOLockSleep(_stampAllocLock, &_drainingChannels, THREAD_UNINT);
}

void NVAccelerator::releaseStoppedResources() {
    if (_pagingChannel)
        _pagingChannel->shutdown();
    forEachActiveChannel([&](NVChannel *ch) {
        if (ch != _pagingChannel)
            ch->shutdown();
    });
    // A concurrent shutdown may still be reporting fences, even after leaving the registry.
    joinChannelShutdownDrains();
    bool stopped = !_pagingChannel || _pagingChannel->stopped();
    forEachActiveChannel([&](NVChannel *ch) {
        if (!ch->stopped()) {
            NVGFX_LOG("NVAccelerator: channel stop unconfirmed on stamp %d", ch->getStampIndex());
            stopped = false;
        }
    });
    if (!stopped) {
        // The registry and its locks live in this object. Keep them reachable by the live channels.
        retain();
        NVGFX_LOG("NVAccelerator: channel stop unconfirmed, retaining registry and shared DMA storage until reboot");
        return;
    }
    {
        NVScopedLock guard(_mappingLock);
        if (_bar1Resources) {
            NVGFX_LOG("NVAccelerator: retaining backing until BAR1 aliases retire");
            return;
        }
    }
    {
        AccelLock accelLock(this);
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
    }
    destroyPagingStageRing();
    drainStampChannelRegistry();
    OSSafeReleaseNULL(_pagingChannel);
    // Task teardown borrows both handles under either the accelerator mutex or an external map operation.
    auto *adapter = _rmAdapter;
    for (;;) {
        {
            NVScopedLock guard(_mappingLock);
            while (_externalMapOperations)
                IOLockSleep(_mappingLock, &_externalMapOperations, THREAD_UNINT);
        }
        AccelLock accelLock(this);
        NVScopedLock guard(_mappingLock);
        if (!_externalMapOperations) {
            _rmAdapter = nullptr;
            break;
        }
    }
    destroyTsPoolMemory(adapter);
    destroyStampMemory(adapter);
    freeLock(_sysPagingCacheLock);
    setPtimerActive(false);
    freeLock(_pmLock);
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
    _pciDevice = nullptr;
}

void NVAccelerator::free() {
    if (_idleDrainCall)
        thread_call_free(_idleDrainCall);
    if (_vramSlabs)
        releaseStoppedResources();
    freeLock(_stampAllocLock);
    freeLock(_pagingLock);
    freeLock(_vramSlabLock);
    freeLock(_propertyLock);
    freeLock(_mappingLock);
    freeLock(_statusLock);
    super::free();
}

NVAccelerator::AccelLock::AccelLock(NVAccelerator *accel) {
    if (accel && !accel->isAcceleratorLockedByCurrentThread()) {
        accel->lockAccelerator();
        _accel = accel;
    }
}

NVAccelerator::AccelLock::~AccelLock() {
    if (_accel)
        _accel->unlockAccelerator();
}

void NVAccelerator::lockAccelerator() {
    auto *waiters = &accelField<SInt32>(this, kAccelLockWaitersOffset);
    OSIncrementAtomic(waiters);
    IOLockLock(accelField<IOLock *>(this, kAccelLockOffset));
    OSDecrementAtomic(waiters);
    lock_busy();
    acceleratorDidLock("NVAccelerator", __LINE__);
}

void NVAccelerator::unlockAccelerator() {
    acceleratorWillUnlock("NVAccelerator", __LINE__);
    unlock_busy();
    IOLockUnlock(accelField<IOLock *>(this, kAccelLockOffset));
}

bool NVAccelerator::isAcceleratorLockedByCurrentThread() const {
    return __atomic_load_n(&_acceleratorLockOwner, __ATOMIC_ACQUIRE) == current_thread();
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
    if (!_mappingLock || isAcceleratorLockedByCurrentThread()) {
        return false;
    }
    NVScopedLock guard(_mappingLock);
    ++_externalMapOperations;
    return true;
}

void NVAccelerator::endExternalMapOperation() {
    NVScopedLock guard(_mappingLock);
    if (--_externalMapOperations)
        return;
    if (__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE))
        IOLockWakeup(_mappingLock, &_externalMapOperations, false);
    guard.unlock();
    pokeRuntimeIdle();
}

void NVAccelerator::pokeRuntimeIdle() {
    if (!_gpuInfo.runtimePower)
        return;
    // Stop must join notifications from owners outside GpuUse.
    __atomic_fetch_add(&_runtimeUsers, 1U, __ATOMIC_SEQ_CST);
    if (!__atomic_load_n(&_pmQuiesced, __ATOMIC_SEQ_CST))
        nvrm_kpi_runtime_poke_idle(_rmAdapter);
    endRuntimeUse();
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
        while (_idleChannel == channel)
            IOLockSleep(_stampAllocLock, &_idleChannel, THREAD_UNINT);
        // Final shutdown keeps the registry intact until every channel has confirmed stop.
        if (_gpuUsers && _stampChannels[idx] == channel) {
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
    GpuUse use(this, false);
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
    setDictNumber64(dict, "Paging staged bytes", __atomic_load_n(&_pagingStagedBytes, __ATOMIC_RELAXED));
    setDictNumber64(dict, "Paging range import pages", __atomic_load_n(&_pagingRangeImportPages, __ATOMIC_RELAXED));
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
    __atomic_store_n(&_recoveryPending, true, __ATOMIC_RELEASE);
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
        return false;

    // Only the original IOAccel wire keeps these IOVAs mapped.
    auto *sys = OSDynamicCast(NVSysMemory, backing);
    auto *entry = static_cast<PendingImport *>(IOMalloc(sizeof(PendingImport)));
    NVScopedLock guard(_sysPagingCacheLock);
    if (!nvrm_kpi_has_gpu_mappings(_rmAdapter, memory)) {
        // Resume drained the translation while the caller still held its original wire.
        guard.unlock();
        if (entry)
            IOFree(entry, sizeof(*entry));
        return false;
    }
    if (sys)
        ++sys->_pendingUnmaps;
    if (!entry) {
        NVGFX_LOG("Cannot track pending GPU unmap, retaining IOAccel wire until reboot");
        return true;
    }
    nvrm_kpi_retain_memory(memory);
    if (vaspace)
        nvrm_kpi_vaspace_retain(vaspace);
    *entry = PendingImport {_pendingImports, backing, memory, vaspace, accepted ? 0 : va};
    _pendingImports = entry;
    return true;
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
        if (slot.accelMem != nullptr) {
            if (slot.gpuVa && unmapImport(slot.accelMem, slot.rmMem, nullptr, slot.gpuVa))
                slot.accelMem = nullptr;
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
        if (static_cast<int32_t>(curStamp - op.stampValue) < 0) {
            break;
        }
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
        ++_pagingRetireHead;
    }
    return collected;
}

bool NVAccelerator::pagingIdleLocked() const {
    return !_pagingRetireBatches &&
           _pagingRetireHead == _pagingRetireTail &&
           _pagingStagePutTotal == _pagingStageRetiredTotal;
}

void NVAccelerator::flushCompletedPagingOpsLocked() {
    NVPagingRetireOp batch[kPagingRetireBatch];
    for (;;) {
        const uint32_t count = collectRetiredPagingOpsLocked(batch, kPagingRetireBatch);
        if (count == 0) {
            break;
        }
        ++_pagingRetireBatches;
        IOLockUnlock(_pagingLock);
        releasePagingRetireEntries(batch, count);
        IOLockLock(_pagingLock);
        --_pagingRetireBatches;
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
        if (op.slots[0].accelMem == mem || op.slots[1].accelMem == mem) {
            if (!found || static_cast<int32_t>(op.stampValue - targetStamp) > 0) {
                targetStamp = op.stampValue;
                found = true;
            }
        }
    }
    // Capture the source stamp before retirement can discard a forced completion.
    flushCompletedPagingOpsLocked();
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
    NVScopedLock guard(_sysPagingCacheLock);
    if (!sysMem->_pagingActivePins)
        return;
    --sysMem->_pagingActivePins;
    --_sysPagingPins;
    const bool cached = sysMem->_pagingCached;
    if (sysMem->_pagingActivePins || (cached && !sysPagingOverBudgetLocked()))
        return;
    guard.unlock();
    if (cached)
        evictSysPagingOverBudget();
    else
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
                          !sysPagingOverBudgetLocked();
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

    const bool transferred = _rmAdapter && oldVa && unmapImport(sysMem, oldRm, nullptr, oldVa);
    if (_rmAdapter)
        nvrm_kpi_free_memory(_rmAdapter, oldRm);
    if (!transferred)
        sysMem->complete();

    guard.lock();
    sysMem->_pagingTeardownOwner = nullptr;
    const bool detached = !sysMem->_pendingUnmaps;
    guard.unlock();

    if (hadCacheRef && !transferred)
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
        NVSysMemory *cur = _sysPagingCacheTail;
        while (cur != nullptr && count < kSysPagingEvictBatch && sysPagingOverBudgetLocked()) {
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

bool NVAccelerator::getOrCacheSysPagingSlot(
    NVSysMemory *sysMem, uint64_t fullBytes, uint64_t mapBytes, bool readback, NVPagingSlot *outSlot) {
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
        ++_sysPagingPins;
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
        outSlot->cachedSysPin = true;
        return true;
    }
    // Only repeated readbacks need a full mapping for small windows. Uploads can use the staging ring.
    const bool smallWindow = mapBytes <= kPagingStageMaxOpBytes && fullBytes > kPagingStageMaxOpBytes;
    if (sysMem->_pagingTeardownOwner || (smallWindow && (!readback || sysMem->bumpPagingTouchCount() < 2U))) {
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
            ++_sysPagingPins;
            outSlot->rmMem = sysMem->_pagingRmMem;
            outSlot->gpuVa = sysMem->_pagingGpuVa;
            outSlot->baseByteOff = 0;
            outSlot->accelMem = sysMem;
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
            ++_sysPagingPins;
            outSlot->rmMem = sysRm;
            outSlot->gpuVa = gpuVa;
            outSlot->baseByteOff = 0;
            outSlot->accelMem = sysMem;
            outSlot->cachedSysPin = true;
            outSlot->trimCache = sysPagingOverBudgetLocked();
            IOLockUnlock(_sysPagingCacheLock);
            return true;
        }
    }
    IOLockUnlock(_sysPagingCacheLock);

    if (duplicateCached) {
        const bool transferred = unmapImport(sysMem, sysRm, nullptr, gpuVa);
        nvrm_kpi_free_memory(_rmAdapter, sysRm);
        if (!transferred) {
            sysMem->complete();
            sysMem->release();
        }
        return true;
    }

    outSlot->rmMem = sysRm;
    outSlot->gpuVa = gpuVa;
    outSlot->baseByteOff = 0;
    outSlot->accelMem = sysMem;
    outSlot->cachedSysPin = false;
    return true;
}

bool NVAccelerator::preparePagingSlot(IOAccelMemory *accelMem,
                                      NVRMMemoryHandle *vidRm,
                                      bool readback,
                                      uint64_t mapStartOff,
                                      uint64_t mapBytes,
                                      NVPagingSlot *outSlot) {
    if (outSlot == nullptr || _rmAdapter == nullptr || mapBytes == 0) {
        return false;
    }
    memset(outSlot, 0, sizeof(*outSlot));

    if (vidRm != nullptr) {
        uint64_t gpuVa = 0;
        auto *vidMem = OSDynamicCast(NVVidMemory, accelMem);
        if (!vidMem || !vidMem->acquirePagingGpuVa(vidRm, &gpuVa, outSlot->slabSlot) || gpuVa == 0) {
            return false;
        }
        outSlot->pagingTag = vidMem->getPagingTag();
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
            getOrCacheSysPagingSlot(nvSys, fullBytes, mapBytes, readback, outSlot)) {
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

#ifdef DEBUG
    __atomic_add_fetch(&_pagingRangeImportPages, pageCount, __ATOMIC_RELAXED);
#endif
    outSlot->rmMem = sysRm;
    outSlot->gpuVa = gpuVa;
    outSlot->baseByteOff = baseByteOff;
    outSlot->accelMem = accelMem;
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
    if (_pagingChannel->emitPagingZeroRanges(slab.backing.pagingVa, ranges, count, &stamp) != kIOReturnSuccess) {
        guard.unlock();
        if (stamp.stampIndex >= 0)
            _pagingChannel->abortUnsentStamp(stamp.value);
        return false;
    }
    auto &entry = _pagingRetireRing[_pagingRetireTail++ & (kPagingRetireRingSize - 1)];
    entry.stampValue = stamp.value;
    entry.scrub = &slab;
    entry.slots[0].rmMem = slab.backing.rm;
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

uint32_t NVAccelerator::packStagedLinearUpload(IOMemoryDescriptor *srcMd,
                                               uint8_t *stage,
                                               uint32_t packedBytes,
                                               uint64_t minSrcOff,
                                               uint64_t maxSrcEnd,
                                               const NVPagingLinearCopyRange *ranges,
                                               uint32_t rangeCount) {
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
                    localOff > packedBytes ||
                    len > packedBytes - localOff) {
                    stageOk = false;
                    break;
                }
                memcpy(stage + localOff, winPtr + relOff, static_cast<size_t>(len));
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
            if (localOff > packedBytes || len > packedBytes - localOff) {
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
            memcpy(stage + localOff, slicePtr + relOff, static_cast<size_t>(len));
            sliceMap->release();
            _pagingStageRanges[stagedCount].srcOff = localOff;
            _pagingStageRanges[stagedCount].dstOff = ranges[i].dstOff;
            _pagingStageRanges[stagedCount].length = len;
            ++stagedCount;
            localOff += (static_cast<uint32_t>(len) + kPagingStageAlign - 1U) & ~(kPagingStageAlign - 1U);
        }
    }

    return stageOk && localOff == packedBytes ? stagedCount : 0;
}

__attribute__((noinline)) NVAccelerator::StagedUpload NVAccelerator::trySubmitStagedUpload(
    IOAccelMemory *srcMem,
    IOAccelMemory *dstMem,
    NVRMMemoryHandle *dstVidRm,
    uint64_t dstTotalBytes,
    uint64_t minSrcOff,
    uint64_t maxSrcEnd,
    const NVPagingLinearCopyRange *ranges,
    const NVPagingTexBlitDesc *blits,
    uint32_t count,
    uint32_t packedBytes,
    const IOAccelEvent *waitEv,
    IOAccelEvent *outStampEv,
    NVBlockFence *fence) {
    if (waitEv) {
        if (!_eventMachine)
            return StagedUpload::Failed;
        alignas(8) IOAccelEvent prior = *waitEv;
        if (!_eventMachine->testEvent(&prior))
            return StagedUpload::Fallback;
        // A forced stamp releases waiters but cannot authorize a CPU read.
        if (!_eventMachine->isEventHardwareComplete(&prior))
            return StagedUpload::Failed;
    }
    const uint64_t fullBytes = srcMem->getLength();
    if (fullBytes <= kSysPagingMaxEntryBytes) {
        if (auto *sys = OSDynamicCast(NVSysMemory, srcMem)) {
            if (isSysPagingCached(sys) || (fullBytes <= kPagingStageMaxOpBytes && sys->bumpPagingTouchCount() >= 2U))
                return StagedUpload::Fallback;
        }
    }
    IOMemoryDescriptor *srcMd = nvGetSysMemoryDescriptor(srcMem);
    if (!srcMd)
        return StagedUpload::Fallback;
    NVPagingSlot dstSlot {};
    if (!preparePagingSlot(dstMem, dstVidRm, false, 0ULL, dstTotalBytes, &dstSlot))
        return StagedUpload::Fallback;

    srcMem->retain();
    vendevtCommandRec stampRec {};
    stampRec.stampIndex = -1;
    const auto submit = [&]() -> StagedUpload {
        NVScopedLock upload(_pagingUploadLock);
        NVScopedLock paging(_pagingLock);
        uint32_t ringOff = 0;
        uint64_t stageEndTotal = 0;
        if (!waitForPendingPagingMemLocked(srcMem) || !reservePagingStageLocked(packedBytes, &ringOff, &stageEndTotal))
            return StagedUpload::Failed;

        // Only the upload lock owns the unpublished span. Pageable reads may fault back into paging.
        paging.unlock();
        uint8_t *stage = _pagingStageCpu + ringOff;
        const uint32_t stagedCount =
            blits ? packStagedTextureUpload(srcMd, stage, packedBytes, minSrcOff, maxSrcEnd, blits, count)
                  : packStagedLinearUpload(srcMd, stage, packedBytes, minSrcOff, maxSrcEnd, ranges, count);
        // Drain WC stores even if a later mapping failed and the span will be reused.
        __asm__ __volatile__("sfence" ::: "memory");
        if (!stagedCount)
            return StagedUpload::Fallback;

        paging.lock();
        flushCompletedPagingOpsLocked();
        // Other CE producers can fill the retirement FIFO while the source is mapped.
        while (_pagingRetireTail - _pagingRetireHead >= kPagingRetireRingSize) {
            if (__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE) || !waitForPagingRetireProgressLocked("stage"))
                return StagedUpload::Failed;
        }
        if (__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE))
            return StagedUpload::Failed;

        vendevtBarrierRec barrier {};
        if (waitEv) {
            IOAccelEvent filtered {};
            _eventMachine->initEvent(&filtered);
            _pagingChannel->mergeEventExcluding(const_cast<IOAccelEvent *>(waitEv), &filtered);
            _pagingChannel->writeEventBarrierCommand(nullptr, &filtered, &barrier);
        }
        _pagingChannel->incrementStamp();
        _pagingChannel->writeStampCommand(nullptr, &stampRec);
        const uint64_t srcVa = _pagingStageGpuVa + ringOff;
        const auto rc =
            blits ? _pagingChannel->emitPagingCopyTexture(
                        srcVa, dstSlot.gpuVa, _pagingStageBlits, stagedCount, true, false, &barrier, &stampRec, fence)
                  : _pagingChannel->emitPagingCopyLinearMulti(
                        srcVa, dstSlot.gpuVa, _pagingStageRanges, stagedCount, true, false, &barrier, &stampRec, fence);
        if (rc != kIOReturnSuccess)
            return StagedUpload::Failed;

        _pagingStagePutTotal = stageEndTotal;
        if (outStampEv)
            _pagingChannel->setEventStamp(outStampEv);
        NVPagingRetireOp &entry = _pagingRetireRing[_pagingRetireTail & (kPagingRetireRingSize - 1U)];
        memset(&entry, 0, sizeof(entry));
        entry.stampValue = stampRec.value;
        entry.stageEndTotal = stageEndTotal;
        entry.slots[0] = dstSlot;
        ++_pagingRetireTail;
#ifdef DEBUG
        __atomic_add_fetch(&_pagingStagedBytes, packedBytes, __ATOMIC_RELAXED);
#endif
        return StagedUpload::Submitted;
    };
    const auto result = submit();
    srcMem->release();
    if (result != StagedUpload::Submitted) {
        if (stampRec.stampIndex >= 0)
            _pagingChannel->abortUnsentStamp(stampRec.value);
        releasePagingSlot(dstSlot);
    }
    return result;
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

    if (srcIsSysmem &&
        !dstIsSysmem &&
        _pagingStageCpu &&
        _pagingStageGpuVa &&
        _pagingStageRanges &&
        _pagingUploadLock &&
        srcMem &&
        rangeCount <= kPagingMaxStagedOps &&
        totalCopyBytes <= kPagingStageMaxOpBytes &&
        packedStageBytes > 0 &&
        packedStageBytes <= kPagingStageMaxOpBytes) {
        const auto result = trySubmitStagedUpload(srcMem,
                                                  dstMem,
                                                  dstVidRm,
                                                  dstTotalBytes,
                                                  minSrcOff,
                                                  maxSrcEnd,
                                                  ranges,
                                                  nullptr,
                                                  rangeCount,
                                                  packedStageBytes,
                                                  waitEv,
                                                  outStampEv,
                                                  fence);
        if (result != StagedUpload::Fallback)
            return result == StagedUpload::Submitted;
    }

    const uint64_t srcMapStart = srcIsSysmem ? minSrcOff : 0ULL;
    const uint64_t srcMapLen = srcIsSysmem ? (maxSrcEnd - minSrcOff) : srcTotalBytes;
    const uint64_t dstMapStart = dstIsSysmem ? minDstOff : 0ULL;
    const uint64_t dstMapLen = dstIsSysmem ? (maxDstEnd - minDstOff) : dstTotalBytes;

    NVPagingSlot srcSlot {};
    NVPagingSlot dstSlot {};
    if (!preparePagingSlot(srcMem, srcVidRm, false, srcMapStart, srcMapLen, &srcSlot)) {
        return false;
    }
    const bool submitted =
        preparePagingSlot(dstMem, dstVidRm, !srcIsSysmem, dstMapStart, dstMapLen, &dstSlot) &&
        emitPagingLinearCopy(srcSlot, dstSlot, ranges, rangeCount, srcIsSysmem, dstIsSysmem, waitEv, outStampEv, fence);
    return finishPagingCopy(srcSlot, dstSlot, submitted);
}

uint32_t NVAccelerator::packStagedTextureUpload(IOMemoryDescriptor *srcMd,
                                                uint8_t *stage,
                                                uint32_t packedBytes,
                                                uint64_t minLinOff,
                                                uint64_t maxLinEnd,
                                                const NVPagingTexBlitDesc *blits,
                                                uint32_t blitCount) {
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
                if (localOff > packedBytes || sliceBytes > packedBytes - localOff) {
                    stageOk = false;
                    break;
                }
                uint8_t *dstBase = stage + localOff;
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
            if (span > kPagingStageMaxOpBytes || localOff > packedBytes || sliceBytes > packedBytes - localOff) {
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
            uint8_t *dstBase = stage + localOff;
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

    return stageOk && localOff == packedBytes ? stagedCount : 0;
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

    if (linearToTiled &&
        linearIsSysmem &&
        !tiledIsSysmem &&
        _pagingStageCpu &&
        _pagingStageGpuVa &&
        _pagingStageBlits &&
        _pagingUploadLock &&
        linearMem &&
        blitCount <= kPagingMaxStagedOps &&
        totalPackedStageBytes > 0 &&
        totalPackedStageBytes <= kPagingStageMaxOpBytes) {
        const auto result = trySubmitStagedUpload(linearMem,
                                                  tiledMem,
                                                  tiledVidRm,
                                                  tiledBytes,
                                                  minLinOff,
                                                  maxLinEnd,
                                                  nullptr,
                                                  blits,
                                                  blitCount,
                                                  static_cast<uint32_t>(totalPackedStageBytes),
                                                  waitEv,
                                                  outStampEv,
                                                  fence);
        if (result != StagedUpload::Fallback)
            return result == StagedUpload::Submitted;
    }

    const uint64_t linMapStart = linearIsSysmem ? minLinOff : 0ULL;
    const uint64_t linMapLen = linearIsSysmem ? (maxLinEnd - minLinOff) : linearBytes;

    NVPagingSlot linearSlot {};
    NVPagingSlot tiledSlot {};
    const bool readback = !linearToTiled && !tiledIsSysmem;
    if (!preparePagingSlot(linearMem, linearVidRm, readback, linMapStart, linMapLen, &linearSlot)) {
        return false;
    }
    const bool submitted = preparePagingSlot(tiledMem, tiledVidRm, false, 0ULL, tiledBytes, &tiledSlot) &&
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
        if ((!tag && !rmMem) ||
            (tag && (op.slots[0].pagingTag == tag || op.slots[1].pagingTag == tag)) ||
            (rmMem && (op.slots[0].rmMem == rmMem || op.slots[1].rmMem == rmMem))) {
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
    return waitForPendingPagingMemLocked(mem);
}

bool NVAccelerator::drainAllPagingOps() { return drainPagingForTag(0, nullptr); }

template <typename Visit> void NVAccelerator::forEachActiveChannel(Visit visit) {
    if (!_stampAllocLock) {
        return;
    }
    static constexpr uint32_t kChannelBatch = 16U;
    NVChannel *batch[kChannelBatch];
    for (uint32_t base = 0; base < kNVNumStamps; base += kChannelBatch) {
        uint32_t count = 0;
        const uint32_t end = (base + kChannelBatch < kNVNumStamps) ? (base + kChannelBatch) : kNVNumStamps;
        NVScopedLock guard(_stampAllocLock);
        for (uint32_t i = base; i < end; ++i) {
            if (_stampChannels[i] != nullptr) {
                _stampChannels[i]->retain();
                batch[count++] = _stampChannels[i];
            }
        }
        guard.unlock();
        for (uint32_t i = 0; i < count; ++i) {
            visit(batch[i]);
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
    AccelLock accelLock(this);
    GpuUse use(this);
    if (!use)
        return;
    // A new interrupt during this pass must remain pending for the next workloop action.
    __atomic_store_n(&_recoveryPending, false, __ATOMIC_RELEASE);
    forEachActiveChannel([](NVChannel *ch) { ch->recoverIfFaulted(); });
    drainVideoSessions();
    if (_eventMachine != nullptr) {
        _eventMachine->signalWaitingStamps();
    }
    signalStampsUpdated();
}

void NVAccelerator::rmCompletionCallback(void *context, uint32_t engineMask) {
    auto *self = static_cast<NVAccelerator *>(context);
    if (!self)
        return;
    if (self->_eventMachine && (engineMask & (NVRM_EVENT_MASK_FIFO_COMPLETE | NVRM_EVENT_MASK_RC_ERROR))) {
        self->_eventMachine->onHardwareInterrupt(engineMask);
    }
    if (engineMask & NVRM_EVENT_MASK_RUNTIME_DISABLED) {
        self->scheduleIdleDrain();
        // Outstanding GPU and BAR1 votes still use the original runtime accounting mode.
        NVScopedLock properties(self->_propertyLock);
        self->setProperty("NVRuntimePower", kOSBooleanFalse);
        self->publishPropertyMirror();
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
        "NVRuntimePower",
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
    auto readNumber = [port](const char *name, uint32_t &out) {
        OSObject *value = port->copyProperty(name);
        auto *number = OSDynamicCast(OSNumber, value);
        const bool valid = number != nullptr;
        if (valid)
            out = number->unsigned32BitValue();
        OSSafeReleaseNULL(value);
        return valid;
    };
    uint32_t caps, slotStatus, slotCaps;
    if (!readNumber(kIOPCIExpressCapabilitiesKey, caps))
        return;
    const uint32_t type = (caps >> 4) & 0xf;
    if ((type != 4 && type != 6) || !(caps & (1U << 8)))
        return;
    if (!readNumber(kIOPCIExpressSlotStatusKey, slotStatus) || !(slotStatus & (1U << 6)))
        return;
    if (!readNumber(kIOPCIExpressSlotCapabilitiesKey, slotCaps))
        return;
    const uint32_t slot = slotCaps >> 19;
    char name[sizeof("Slot-8191")];
    const int length = snprintf(name, sizeof(name), "Slot-%u", slot);
    if (length > 0 && static_cast<size_t>(length) < sizeof(name))
        accel->setProperty(key, name, static_cast<unsigned>(length + 1));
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
        setProperty("NVRuntimePower", nvrm_kpi_runtime_is_enabled(_rmAdapter) ? kOSBooleanTrue : kOSBooleanFalse);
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

bool NVAccelerator::runtimeIdle(void *context, bool allowDrain) {
    auto *self = static_cast<NVAccelerator *>(context);
    if (!self || !self->_eventMachine)
        return false;
    const auto admissionIdle = [self] {
        NVScopedLock guard(self->_stampAllocLock);
        return !self->_stopping &&
               self->_gpuUsers == 1 &&
               !__atomic_load_n(&self->_pmQuiesced, __ATOMIC_ACQUIRE) &&
               !__atomic_load_n(&self->_recoveryPending, __ATOMIC_ACQUIRE);
    };
    if (!admissionIdle())
        return false;
    {
        NVScopedLock guard(self->_pagingLock);
        if (!self->pagingIdleLocked()) {
            guard.unlock();
            if (allowDrain)
                self->scheduleIdleDrain();
            return false;
        }
    }
    {
        NVScopedLock guard(self->_sysPagingCacheLock);
        const bool hasPendingImports = self->_pendingImports != nullptr;
        if (hasPendingImports || self->_sysPagingPins) {
            guard.unlock();
            if (allowDrain && hasPendingImports)
                self->scheduleIdleDrain();
            return false;
        }
    }
    {
        NVScopedLock guard(self->_vramSlabLock);
        if (!self->_vramSlabs || self->_pendingVram || self->_retiringBatches)
            return false;
        for (uint32_t i = 0; i < kMaxVramSlabs; ++i) {
            const auto &slab = self->_vramSlabs[i];
            if (slab.busy || slab.loading || slab.pagingPins)
                return false;
        }
    }
    {
        NVScopedLock guard(self->_mappingLock);
        if (self->_externalMapOperations || self->_bar1Resources || self->_deferredVideo)
            return false;
    }
    // The serialized PM hook borrows the registry reference. A final release here could enter RM.
    NVScopedLock guard(self->_stampAllocLock);
    for (auto *channel : self->_stampChannels) {
        if (!channel)
            continue;
        self->_idleChannel = channel;
        guard.unlock();
        const bool idle = channel->runtimeIdle();
        guard.lock();
        self->_idleChannel = nullptr;
        IOLockWakeup(self->_stampAllocLock, &self->_idleChannel, false);
        if (!idle)
            return false;
    }
    guard.unlock();
    return admissionIdle();
}

void NVAccelerator::scheduleIdleDrain() {
    NVScopedLock guard(_stampAllocLock);
    if (!_stopping && !__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE) && !thread_call_enter(_idleDrainCall))
        ++_idleDrainCalls;
}

void NVAccelerator::idleDrainAction(thread_call_param_t context, thread_call_param_t) {
    static_cast<NVAccelerator *>(context)->idleDrainWorker();
}

void NVAccelerator::idleDrainWorker() {
    bool drained = false;
    {
        AccelLock accelLock(this);
        GpuUse use(this, false);
        if (use) {
            {
                NVScopedLock guard(_pagingLock);
                flushCompletedPagingOpsLocked();
                drained = pagingIdleLocked();
            }
            if (_resumeCleanupPending) {
                _resumeCleanupPending = false;
                flushSysPagingCache(false);
                trimVram(true);
            }
            drained &= drainImports();
            drainVideoSessions();
        }
    }
    // An incomplete stamp or unmap must wait for progress instead of requeueing itself.
    if (drained)
        pokeRuntimeIdle();
    NVScopedLock guard(_stampAllocLock);
    if (!--_idleDrainCalls && _stopping)
        IOLockWakeup(_stampAllocLock, &_idleDrainCalls, false);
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

void NVAccelerator::closeAdmissionAndJoin(bool stopping) {
    NVScopedLock guard(_stampAllocLock);
    _stopping = stopping;
    __atomic_store_n(&_pmQuiesced, true, __ATOMIC_SEQ_CST);
    if (!stopping) {
        guard.unlock();
        advancePowerGeneration();
        guard.lock();
    }
    while (_gpuUsers > 1 || (stopping && __atomic_load_n(&_runtimeUsers, __ATOMIC_SEQ_CST)))
        IOLockSleep(_stampAllocLock, &_gpuUsers, THREAD_UNINT);
}

void NVAccelerator::handlePreSuspend() {
    if (!_pmLock) {
        return;
    }
    NVScopedLock pmGuard(_pmLock);
    if (__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE)) {
        return;
    }
    closeAdmissionAndJoin(false);
    setPtimerActive(false);
    redirectBar1Mappings(true);
    forEachActiveChannel([](NVChannel *ch) { ch->quiesceForSleep(); });
    // Headless suspend has no accelerator lock. Keep the quiesced channels' backing pinned until resume.
    if (!isAcceleratorLockedByCurrentThread())
        return;
    if (!drainVideoSessions())
        NVGFX_LOG("NVAccelerator: suspend retaining video mappings after unconfirmed channel stop");
    if (!drainAllPagingOps()) {
        NVGFX_LOG("NVAccelerator: suspend retaining paging and import backing after incomplete DMA drain");
        return;
    }
    flushSysPagingCache(false);
    if (!drainImports())
        NVGFX_LOG("NVAccelerator: suspend retaining wired imports with outstanding GPU mappings");
    trimVram(true);
}

void NVAccelerator::handlePostResume(bool vramPreserved) {
    if (!_pmLock) {
        return;
    }
    NVScopedLock pmGuard(_pmLock);
    if (_stopping || !__atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE)) {
        return;
    }
    if (!vramPreserved)
        ++_vramLossGeneration;
    setPtimerActive(true);
    forEachActiveChannel([](NVChannel *ch) { ch->resumeFromSleep(); });
    redirectBar1Mappings(false);
    advancePowerGeneration();
    {
        NVScopedLock stampGuard(_stampAllocLock);
        // The next close must join both the resume notifications and any admitted cleanup.
        ++_gpuUsers;
        _resumeCleanupPending = true;
        __atomic_store_n(&_pmQuiesced, false, __ATOMIC_RELEASE);
    }
    pmGuard.unlock();
    if (__atomic_load_n(&_recoveryPending, __ATOMIC_ACQUIRE))
        scheduleRcRecovery();
    scheduleIdleDrain();
    if (_eventMachine != nullptr) {
        _eventMachine->signalWaitingStamps();
    }
    signalStampsUpdated();
    endGpuUse();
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
        guard.unlock();
        GpuUse use(this, false);
        if (!use)
            return false;
        guard.lock();
        if (_ptimerSuspended)
            return false;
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
    NVMultiPlaneIOSurfaceInfo info;
    if (_rmAdapter && (nvClassifyIOSurfaceForVram(surface, nullptr, nullptr, nullptr, nullptr, nullptr) ||
                       nvClassifyMultiPlaneIOSurfaceForVram(surface, info))) {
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
            storage->gatherPriorEvents(&pending);
            events->mergeEvent(&pending, wait);
            if (wrapper) {
                wrapper->gatherPriorEvents(&pending);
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
        IODMACommand::withSpecification(kIODMACommandOutputHost64, 47, 0, IODMACommand::kMapped, 0, 1, mapper);
    OSSafeReleaseNULL(mapper);
    return cmd;
}
