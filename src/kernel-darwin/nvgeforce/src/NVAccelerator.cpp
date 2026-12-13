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
#include <pexpert/pexpert.h>

#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVVideoCodecs.hpp"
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

static void syncDisplayConnectedMask(NVAccelerator *accel,
                                     NVRMOpenAdapter *adapter,
                                     uint8_t *cachedMask,
                                     NVSharedStatusPage *statusPage,
                                     bool updateProperty) {
    if (accel == nullptr || adapter == nullptr || cachedMask == nullptr) {
        return;
    }
    const uint8_t mask = nvrm_kpi_get_display_connected_mask(adapter);
    const uint8_t prev = __atomic_exchange_n(cachedMask, mask, __ATOMIC_ACQ_REL);
    if (statusPage != nullptr) {
        __atomic_store_n(&statusPage->displayConnectedMask, static_cast<uint32_t>(mask), __ATOMIC_RELEASE);
    }
    if (updateProperty && mask != prev) {
        accel->setProperty("NVDisplayConnectedMask", static_cast<uint64_t>(mask), 32);
        accel->setProperty("GPUDCCDisplayable", (mask != 0U) ? kOSBooleanTrue : kOSBooleanFalse);
    }
}

bool NVAccelerator::mapStampMemoryToGpu() {
    if (_stampMem == nullptr || _rmAdapter == nullptr || _stampMemSize == 0) {
        return false;
    }
    const uint32_t pageCount = _stampMemSize >> 12;
    if (pageCount == 0 || pageCount > 16U) {
        return false;
    }

    IOMapper *mapper = (_pciDevice != nullptr) ? IOMapper::copyMapperForDevice(_pciDevice) : nullptr;
    IODMACommand *dmaCmd =
        IODMACommand::withSpecification(kIODMACommandOutputHost64, 47, 4096, IODMACommand::kMapped, 0, 4096, mapper);
    OSSafeReleaseNULL(mapper);
    if (dmaCmd == nullptr) {
        return false;
    }
    if (dmaCmd->setMemoryDescriptor(_stampMem, true) != kIOReturnSuccess) {
        dmaCmd->release();
        return false;
    }

    uint64_t physPages[16] {};
    UInt64 offset = 0;
    for (uint32_t i = 0; i < pageCount; ++i) {
        IODMACommand::Segment64 seg {};
        UInt32 numSegs = 1;
        if (dmaCmd->gen64IOVMSegments(&offset, &seg, &numSegs) != kIOReturnSuccess ||
            numSegs == 0 ||
            seg.fLength != 4096U) {
            dmaCmd->clearMemoryDescriptor(true);
            dmaCmd->release();
            return false;
        }
        physPages[i] = seg.fIOVMAddr;
    }

    if (nvrm_kpi_import_phys_memory(
            _rmAdapter, physPages, pageCount, NVRM_MEM_FLAG_SYSMEM | NVRM_MEM_FLAG_CACHED, &_stampRmMem) !=
        kIOReturnSuccess) {
        _stampRmMem = nullptr;
        dmaCmd->clearMemoryDescriptor(true);
        dmaCmd->release();
        return false;
    }

    if (nvrm_kpi_map_gpu_va(_rmAdapter, nullptr, _stampRmMem, 0, 0, _stampMemSize, 0, &_stampGpuVa) !=
        kIOReturnSuccess) {
        nvrm_kpi_free_memory(_rmAdapter, _stampRmMem);
        _stampRmMem = nullptr;
        _stampGpuVa = 0;
        dmaCmd->clearMemoryDescriptor(true);
        dmaCmd->release();
        return false;
    }
    _stampDmaCmd = dmaCmd;
    return true;
}

void NVAccelerator::unmapStampMemoryFromGpu() {
    if (_rmAdapter != nullptr && _stampRmMem != nullptr) {
        if (_stampGpuVa != 0) {
            nvrm_kpi_unmap_gpu_va(_rmAdapter, nullptr, _stampRmMem, _stampGpuVa);
            _stampGpuVa = 0;
        }
        nvrm_kpi_free_memory(_rmAdapter, _stampRmMem);
        _stampRmMem = nullptr;
    }
    if (_stampDmaCmd != nullptr) {
        _stampDmaCmd->clearMemoryDescriptor(true);
        OSSafeReleaseNULL(_stampDmaCmd);
    }
}

bool NVAccelerator::initTsPoolMemory() {
    if (_rmAdapter == nullptr || _tsPoolMem != nullptr) {
        return (_tsPoolGpuVa != 0);
    }
    IOBufferMemoryDescriptor *mem =
        IOBufferMemoryDescriptor::inTaskWithOptions(kernel_task, kIODirectionInOut, kNVTsPoolSize, 4096);
    if (mem == nullptr || mem->prepare(kIODirectionInOut) != kIOReturnSuccess) {
        OSSafeReleaseNULL(mem);
        return false;
    }
    memset(mem->getBytesNoCopy(), 0, kNVTsPoolSize);

    IOMapper *mapper = (_pciDevice != nullptr) ? IOMapper::copyMapperForDevice(_pciDevice) : nullptr;
    IODMACommand *dmaCmd =
        IODMACommand::withSpecification(kIODMACommandOutputHost64, 47, 4096, IODMACommand::kMapped, 0, 4096, mapper);
    OSSafeReleaseNULL(mapper);
    if (dmaCmd == nullptr || dmaCmd->setMemoryDescriptor(mem, true) != kIOReturnSuccess) {
        OSSafeReleaseNULL(dmaCmd);
        mem->complete(kIODirectionInOut);
        mem->release();
        return false;
    }

    const uint32_t pageCount = kNVTsPoolSize >> 12;
    auto *physPages = static_cast<uint64_t *>(IOMallocZero(sizeof(uint64_t) * pageCount));
    if (physPages == nullptr) {
        dmaCmd->clearMemoryDescriptor(true);
        dmaCmd->release();
        mem->complete(kIODirectionInOut);
        mem->release();
        return false;
    }
    UInt64 offset = 0;
    bool segOk = true;
    for (uint32_t i = 0; i < pageCount; ++i) {
        IODMACommand::Segment64 seg {};
        UInt32 numSegs = 1;
        if (dmaCmd->gen64IOVMSegments(&offset, &seg, &numSegs) != kIOReturnSuccess ||
            numSegs == 0 ||
            seg.fLength != 4096U) {
            segOk = false;
            break;
        }
        physPages[i] = seg.fIOVMAddr;
    }

    NVRMMemoryHandle *tsRm = nullptr;
    IOReturn importRc = kIOReturnError;
    if (segOk) {
        importRc = nvrm_kpi_import_phys_memory_owned(
            _rmAdapter, physPages, pageCount, NVRM_MEM_FLAG_SYSMEM | NVRM_MEM_FLAG_CACHED, &tsRm);
    } else {
        IOFree(physPages, sizeof(uint64_t) * pageCount);
    }
    if (importRc != kIOReturnSuccess || tsRm == nullptr) {
        dmaCmd->clearMemoryDescriptor(true);
        dmaCmd->release();
        mem->complete(kIODirectionInOut);
        mem->release();
        return false;
    }

    uint64_t gpuVa = 0;
    if (nvrm_kpi_map_gpu_va(_rmAdapter, nullptr, tsRm, 0, 0, kNVTsPoolSize, 0, &gpuVa) != kIOReturnSuccess ||
        gpuVa == 0) {
        nvrm_kpi_free_memory(_rmAdapter, tsRm);
        dmaCmd->clearMemoryDescriptor(true);
        dmaCmd->release();
        mem->complete(kIODirectionInOut);
        mem->release();
        return false;
    }

    _tsPoolMem = mem;
    _tsPoolDmaCmd = dmaCmd;
    _tsPoolRmMem = tsRm;
    _tsPoolGpuVa = gpuVa;
    return true;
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
    if (_tsPoolDmaCmd != nullptr) {
        _tsPoolDmaCmd->clearMemoryDescriptor(true);
        OSSafeReleaseNULL(_tsPoolDmaCmd);
    }
    if (_tsPoolMem != nullptr) {
        _tsPoolMem->complete(kIODirectionInOut);
        OSSafeReleaseNULL(_tsPoolMem);
    }
}

uint8_t *NVAccelerator::getTsPoolCpuPtr() const {
    return (_tsPoolMem != nullptr) ? static_cast<uint8_t *>(_tsPoolMem->getBytesNoCopy()) : nullptr;
}

bool NVAccelerator::initPagingStageRing() {
    if (_rmAdapter == nullptr || _pagingStageMem != nullptr) {
        return (_pagingStageGpuVa != 0);
    }
    IOBufferMemoryDescriptor *mem = IOBufferMemoryDescriptor::inTaskWithOptions(
        kernel_task, kIODirectionInOut | kIOMapWriteCombineCache, kPagingStageRingBytes, 4096);
    if (mem == nullptr || mem->prepare(kIODirectionInOut) != kIOReturnSuccess) {
        OSSafeReleaseNULL(mem);
        return false;
    }

    IOMapper *mapper = (_pciDevice != nullptr) ? IOMapper::copyMapperForDevice(_pciDevice) : nullptr;
    IODMACommand *dmaCmd =
        IODMACommand::withSpecification(kIODMACommandOutputHost64, 47, 4096, IODMACommand::kMapped, 0, 4096, mapper);
    OSSafeReleaseNULL(mapper);
    if (dmaCmd == nullptr || dmaCmd->setMemoryDescriptor(mem, true) != kIOReturnSuccess) {
        OSSafeReleaseNULL(dmaCmd);
        mem->complete(kIODirectionInOut);
        mem->release();
        return false;
    }

    const uint32_t pageCount = kPagingStageRingBytes >> 12;
    auto *physPages = static_cast<uint64_t *>(IOMallocZero(sizeof(uint64_t) * pageCount));
    if (physPages == nullptr) {
        dmaCmd->clearMemoryDescriptor(true);
        dmaCmd->release();
        mem->complete(kIODirectionInOut);
        mem->release();
        return false;
    }

    UInt64 offset = 0;
    bool segOk = true;
    for (uint32_t i = 0; i < pageCount; ++i) {
        IODMACommand::Segment64 seg {};
        UInt32 numSegs = 1;
        if (dmaCmd->gen64IOVMSegments(&offset, &seg, &numSegs) != kIOReturnSuccess ||
            numSegs == 0 ||
            seg.fLength != 4096U) {
            segOk = false;
            break;
        }
        physPages[i] = seg.fIOVMAddr;
    }

    NVRMMemoryHandle *stageRm = nullptr;
    IOReturn importRc = kIOReturnError;
    if (segOk) {
        importRc = nvrm_kpi_import_phys_memory(
            _rmAdapter, physPages, pageCount, NVRM_MEM_FLAG_SYSMEM | NVRM_MEM_FLAG_WRITE_COMB, &stageRm);
    }
    IOFree(physPages, sizeof(uint64_t) * pageCount);
    if (importRc != kIOReturnSuccess || stageRm == nullptr) {
        dmaCmd->clearMemoryDescriptor(true);
        dmaCmd->release();
        mem->complete(kIODirectionInOut);
        mem->release();
        return false;
    }

    uint64_t gpuVa = 0;
    if (nvrm_kpi_map_gpu_va(_rmAdapter, nullptr, stageRm, 0, 0, kPagingStageRingBytes, 0, &gpuVa) != kIOReturnSuccess ||
        gpuVa == 0) {
        nvrm_kpi_free_memory(_rmAdapter, stageRm);
        dmaCmd->clearMemoryDescriptor(true);
        dmaCmd->release();
        mem->complete(kIODirectionInOut);
        mem->release();
        return false;
    }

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
        dmaCmd->clearMemoryDescriptor(true);
        dmaCmd->release();
        mem->complete(kIODirectionInOut);
        mem->release();
        return false;
    }

    _pagingUploadLock = uploadLock;
    _pagingStageMem = mem;
    _pagingStageDma = dmaCmd;
    _pagingStageRm = stageRm;
    _pagingStageCpu = static_cast<uint8_t *>(mem->getBytesNoCopy());
    _pagingStageBounce = stageBounce;
    _pagingStageGpuVa = gpuVa;
    _pagingStagePutTotal = 0;
    _pagingStageRetiredTotal = 0;
    _pagingStageRanges = stageRanges;
    _pagingStageBlits = stageBlits;
    return true;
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
    if (_pagingStageDma != nullptr) {
        _pagingStageDma->clearMemoryDescriptor(true);
        OSSafeReleaseNULL(_pagingStageDma);
    }
    if (_pagingStageMem != nullptr) {
        _pagingStageMem->complete(kIODirectionInOut);
        OSSafeReleaseNULL(_pagingStageMem);
    }
    _pagingStageCpu = nullptr;
    _pagingStagePutTotal = 0;
    _pagingStageRetiredTotal = 0;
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
        4096);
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
        _statusPage->displayConnectedMask = _gpuInfo.displayConnectedMask;
        _statusPage->ptimerSeq = 0U;
    } else {
        OSSafeReleaseNULL(_statusPageMem);
        _statusPage = nullptr;
    }

    _stampAllocLock = IOLockAlloc();
    _pagingLock = IOLockAlloc();
    _sysPagingCacheLock = IOLockAlloc();
    _eventSemLock = IOLockAlloc();
    _pmLock = IOLockAlloc();
    _statusLock = IOLockAlloc();
    _mappingLock = IOLockAlloc();
    _vramSlabLock = IOLockAlloc();
    _hwEventSems = static_cast<NVHwEventSemSlot *>(IOMallocZero(sizeof(NVHwEventSemSlot) * kNVMaxHwEventSems));
    _vramSlabs = static_cast<NVVramSlab *>(IOMallocZero(sizeof(NVVramSlab) * kMaxVramSlabs));
    if (_stampAllocLock == nullptr ||
        _pagingLock == nullptr ||
        _sysPagingCacheLock == nullptr ||
        _eventSemLock == nullptr ||
        _pmLock == nullptr ||
        _statusLock == nullptr ||
        _mappingLock == nullptr ||
        _vramSlabLock == nullptr ||
        _hwEventSems == nullptr ||
        _vramSlabs == nullptr) {
        if (_vramSlabs != nullptr) {
            IOFree(_vramSlabs, sizeof(NVVramSlab) * kMaxVramSlabs);
            _vramSlabs = nullptr;
        }
        if (_hwEventSems != nullptr) {
            IOFree(_hwEventSems, sizeof(NVHwEventSemSlot) * kNVMaxHwEventSems);
            _hwEventSems = nullptr;
        }
        if (_vramSlabLock != nullptr) {
            IOLockFree(_vramSlabLock);
            _vramSlabLock = nullptr;
        }
        if (_statusLock != nullptr) {
            IOLockFree(_statusLock);
            _statusLock = nullptr;
        }
        if (_pmLock != nullptr) {
            IOLockFree(_pmLock);
            _pmLock = nullptr;
        }
        if (_eventSemLock != nullptr) {
            IOLockFree(_eventSemLock);
            _eventSemLock = nullptr;
        }
        if (_sysPagingCacheLock != nullptr) {
            IOLockFree(_sysPagingCacheLock);
            _sysPagingCacheLock = nullptr;
        }
        if (_pagingLock != nullptr) {
            IOLockFree(_pagingLock);
            _pagingLock = nullptr;
        }
        if (_stampAllocLock != nullptr) {
            IOLockFree(_stampAllocLock);
            _stampAllocLock = nullptr;
        }
        if (_statusPageMem != nullptr) {
            _statusPageMem->complete(kIODirectionInOut);
            OSSafeReleaseNULL(_statusPageMem);
            _statusPage = nullptr;
        }
        _stampMem->complete(kIODirectionInOut);
        OSSafeReleaseNULL(_stampMem);
        return false;
    }
    _sysPagingCacheHead = nullptr;
    _sysPagingCacheTail = nullptr;
    _sysPagingCacheCount = 0;
    _sysPagingCacheBytes = 0;
    _sysPagingCacheEnabled = true;
    _eventSemEpoch = 0;
    _stampBitmap[0] = 0;
    _stampBitmap[1] = 0;
    memset(_stampChannels, 0, sizeof(_stampChannels));
    memset(_pagingRetireRing, 0, sizeof(_pagingRetireRing));
    _pagingRetireHead = 0;
    _pagingRetireTail = 0;
    _pagingRetireNextSeq = 0;
    _rcWorkLoop = IOWorkLoop::workLoop();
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

    if (!mapStampMemoryToGpu()) {
        NVGFX_LOG("Warning: failed to map stamp page into GMMU (continuing without GPU stamp VA)");
    }
    (void)initTsPoolMemory();

    if (!super::start(provider)) {
        NVGFX_LOG("IOGraphicsAccelerator2::start() returned false");
        destroyTsPoolMemory();
        unmapStampMemoryFromGpu();
        if (_rcEventSource != nullptr) {
            _rcEventSource->disable();
            if (_rcWorkLoop != nullptr) {
                _rcWorkLoop->removeEventSource(_rcEventSource);
            }
            OSSafeReleaseNULL(_rcEventSource);
        }
        OSSafeReleaseNULL(_rcWorkLoop);
        IOLockFree(_pagingLock);
        _pagingLock = nullptr;
        if (_sysPagingCacheLock != nullptr) {
            IOLockFree(_sysPagingCacheLock);
            _sysPagingCacheLock = nullptr;
        }
        _sysPagingCacheEnabled = false;
        IOLockFree(_stampAllocLock);
        _stampAllocLock = nullptr;
        if (_eventSemLock != nullptr) {
            IOLockFree(_eventSemLock);
            _eventSemLock = nullptr;
        }
        if (_pmLock != nullptr) {
            IOLockFree(_pmLock);
            _pmLock = nullptr;
        }
        if (_statusLock != nullptr) {
            IOLockFree(_statusLock);
            _statusLock = nullptr;
        }
        if (_vramSlabLock != nullptr) {
            IOLockFree(_vramSlabLock);
            _vramSlabLock = nullptr;
        }
        if (_vramSlabs != nullptr) {
            IOFree(_vramSlabs, sizeof(NVVramSlab) * kMaxVramSlabs);
            _vramSlabs = nullptr;
        }
        if (_hwEventSems != nullptr) {
            IOFree(_hwEventSems, sizeof(NVHwEventSemSlot) * kNVMaxHwEventSems);
            _hwEventSems = nullptr;
        }
        if (_statusPageMem != nullptr) {
            _statusPageMem->complete(kIODirectionInOut);
            OSSafeReleaseNULL(_statusPageMem);
            _statusPage = nullptr;
        }
        _stampMem->complete(kIODirectionInOut);
        OSSafeReleaseNULL(_stampMem);
        return false;
    }

    _pagingChannel = NVChannel::withAccelerator(this, 1U, 1024U, nullptr, _stampGpuVa, true, _tsPoolGpuVa);
    if (_pagingChannel == nullptr) {
        _pagingChannel = NVChannel::withAccelerator(this, 0U, 1024U, nullptr, _stampGpuVa, true, _tsPoolGpuVa);
    }
    (void)initPagingStageRing();
    setPtimerActive(true);

    if (nvrm_kpi_register_event_cb(_rmAdapter, &NVAccelerator::rmCompletionCallback, this) != kIOReturnSuccess) {
        NVGFX_LOG("Failed to register RM completion callback");
        _gpuInfo.nvdecEngineCount = 0;
        _gpuInfo.nvencEngineCount = 0;
    }
    applyAcceleratorProperties();
    nvrm_kpi_register_pm_hooks(
        _rmAdapter, &NVAccelerator::pmPreSuspendCallback, &NVAccelerator::pmPostResumeCallback, this);
    syncDisplayConnectedMask(this, _rmAdapter, &_gpuInfo.displayConnectedMask, _statusPage, true);
    // Enable the accelerator before publishing so headless GPUs never block in acceleratorWaitEnabled().
    enableAccelerator();
    // IOGraphicsAccelerator2::start() leaves service registration to the concrete subclass.
    registerService();
    return true;
}

void NVAccelerator::stop(IOService *provider) {
    disableAccelerator();
    drainAllPagingOps();
    flushSysPagingCache(true);

    if (_rmAdapter != nullptr) {
        nvrm_kpi_unregister_pm_hooks(_rmAdapter, this);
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

    drainAllPagingOps();
    destroyVramSlabPool();
    flushSysPagingCache(true);
    destroyPagingStageRing();
    if (_pagingChannel) {
        _pagingChannel->shutdown();
        OSSafeReleaseNULL(_pagingChannel);
    }
    destroyTsPoolMemory();
    unmapStampMemoryFromGpu();
    drainStampChannelRegistry();
    freeLock(_sysPagingCacheLock);
    freeLock(_pagingLock);
    freeLock(_stampAllocLock);
    freeLock(_eventSemLock);
    setPtimerActive(false);
    freeLock(_pmLock);
    freeLock(_statusLock);
    freeLock(_vramSlabLock);
    if (_vramSlabs != nullptr) {
        IOFree(_vramSlabs, sizeof(NVVramSlab) * kMaxVramSlabs);
        _vramSlabs = nullptr;
    }
    if (_hwEventSems != nullptr) {
        IOFree(_hwEventSems, sizeof(NVHwEventSemSlot) * kNVMaxHwEventSems);
        _hwEventSems = nullptr;
    }
    _stampBitmap[0] = 0;
    _stampBitmap[1] = 0;
    memset(_stampChannels, 0, sizeof(_stampChannels));
    if (_statusPageMem != nullptr) {
        _statusPageMem->complete(kIODirectionInOut);
        OSSafeReleaseNULL(_statusPageMem);
        _statusPage = nullptr;
    }
    if (_stampMem != nullptr) {
        _stampMem->complete(kIODirectionInOut);
        OSSafeReleaseNULL(_stampMem);
    }
    _eventMachine = nullptr;
    _rmAdapter = nullptr;
    _pciDevice = nullptr;
}

void NVAccelerator::free() {
    if (_mappingLock) {
        IOLockFree(_mappingLock);
        _mappingLock = nullptr;
    }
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
    if (_pmQuiesced || _stampChannels[idx]) {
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

void NVAccelerator::beginChannelWait() { __atomic_fetch_add(&_totalChannelWaiters, 1U, __ATOMIC_ACQ_REL); }

void NVAccelerator::endChannelWait() { __atomic_fetch_sub(&_totalChannelWaiters, 1U, __ATOMIC_RELEASE); }

void NVAccelerator::wakeAllChannels() {
    if (!_stampAllocLock || __atomic_load_n(&_totalChannelWaiters, __ATOMIC_ACQUIRE) == 0U) {
        return;
    }
    NVScopedLock guard(_stampAllocLock);
    for (uint32_t i = 0; i < kNVNumStamps; ++i) {
        if (_stampChannels[i]) {
            _stampChannels[i]->wakeWaiters();
        }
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

void NVAccelerator::notifyChannelReset() {
    auto *base = static_cast<volatile uint8_t *>(getStampCpuPtr());
    if (!base || kNVGlobalResetGenOff + sizeof(uint32_t) > _stampMemSize) {
        return;
    }
    const uint32_t globalGen =
        __atomic_load_n(reinterpret_cast<volatile uint32_t *>(base + kNVGlobalResetGenOff), __ATOMIC_ACQUIRE);
    setProperty("NVChannelResetGen", static_cast<uint64_t>(globalGen), 32);
    publishPropertyMirror();
    messageClients(kIOMessageServicePropertyChange);
    NVScopedLock guard(_statusLock);
    publishPtimerLocked(0, 0);
    if (!_ptimerSuspended) {
        calibratePtimerLocked();
    }
}

void NVAccelerator::writeTelemetryStats(OSDictionary *dict) {
    if (dict == nullptr || _rmAdapter == nullptr) {
        return;
    }
    NVRMGpuTelemetry tel {};
    if (nvrm_kpi_get_live_telemetry(_rmAdapter, &tel) != kIOReturnSuccess) {
        return;
    }

    if ((tel.validMask & NVRM_TELEMETRY_VALID_UTIL) != 0) {
        setDictNumber32(dict, "Device Utilization %", tel.gpuUtilPct);
        setDictNumber32(dict, "Memory Utilization %", tel.memUtilPct);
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
        if (tel.avgPowerMilliW != 0) {
            setDictNumber32(dict, "Total Power(mW)", tel.avgPowerMilliW);
        }
        if (tel.powerLimitMilliW != 0) {
            setDictNumber32(dict, "Power Limit(mW)", tel.powerLimitMilliW);
        }
    }
    if ((tel.validMask & NVRM_TELEMETRY_VALID_PSTATE) != 0 && tel.currentPstate != 0) {
        setDictNumber32(dict, "Performance State", static_cast<uint32_t>(__builtin_ctz(tel.currentPstate)));
    }
    if ((tel.validMask & NVRM_TELEMETRY_VALID_VRAM) != 0 && tel.totalVramBytes != 0) {
        const uint64_t used =
            (tel.totalVramBytes >= tel.freeVramBytes) ? (tel.totalVramBytes - tel.freeVramBytes) : 0ULL;
        setDictNumber64(dict, "vramFreeBytes", tel.freeVramBytes);
        setDictNumber64(dict, "vramUsedBytes", used);
    }
#ifdef DEBUG
    uint64_t reserved = 0, total = 0, available = 0;
    if (nvrm_kpi_get_bar1_usage(_rmAdapter, &reserved, &total, &available)) {
        setDictNumber64(dict, "BAR1 RM total bytes", total);
        setDictNumber64(dict, "BAR1 RM available bytes", available);
    }
    setDictNumber64(dict, "BAR1 WC reserved bytes", reserved);
    bool acPlugged = true;
    bool batteryPresent = false;
    nvrm_kpi_get_power_source(_rmAdapter, &acPlugged, &batteryPresent);
    setDictNumber32(dict, "PowerSourceAC", (acPlugged || !batteryPresent) ? 1U : 0U);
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

bool NVAccelerator::canAdmitVramAllocation(uint64_t bytes) const {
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

void NVAccelerator::releasePagingSlot(NVPagingSlot &slot) {
    if (_rmAdapter != nullptr && slot.rmMem != nullptr && !slot.cachedSysPin) {
        if (slot.gpuVa != 0 && !slot.cachedPagingVa) {
            nvrm_kpi_unmap_gpu_va(_rmAdapter, nullptr, slot.rmMem, slot.gpuVa);
        }
        if (slot.accelMem != nullptr) {
            nvrm_kpi_free_memory(_rmAdapter, slot.rmMem);
        } else {
            nvrm_kpi_release_memory(_rmAdapter, slot.rmMem);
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

void NVAccelerator::waitForPendingPagingMemLocked(IOAccelMemory *mem) {
    if (mem == nullptr || _pagingChannel == nullptr) {
        return;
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
        return;
    }
    IOLockUnlock(_pagingLock);
    if (_pagingChannel->waitForStampValue(targetStamp) == kIOReturnTimeout) {
        NVGFX_LOG("NVAccelerator: drainPagingForRmMemory timed out; resetting paging channel");
        _pagingChannel->restart();
    }
    IOLockLock(_pagingLock);
    flushCompletedPagingOpsLocked();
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

void NVAccelerator::linkSysPagingMruLocked(NVSysMemory *sysMem) {
    if (sysMem == nullptr || sysMem->_pagingCached) {
        return;
    }
    sysMem->_pagingCachePrev = nullptr;
    sysMem->_pagingCacheNext = _sysPagingCacheHead;
    if (_sysPagingCacheHead != nullptr) {
        _sysPagingCacheHead->_pagingCachePrev = sysMem;
    } else {
        _sysPagingCacheTail = sysMem;
    }
    _sysPagingCacheHead = sysMem;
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
    if (sysMem->_pagingActivePins > 0) {
        --sysMem->_pagingActivePins;
        if (sysMem->_pagingActivePins == 0) {
            IOLockWakeup(_sysPagingCacheLock, &sysMem->_pagingActivePins, false);
        }
    }
    IOLockUnlock(_sysPagingCacheLock);
}

void NVAccelerator::finishSysPagingPromotion(NVSysMemory *sysMem, IOAccelSysMemory *shadow) {
    if (sysMem == shadow && _sysPagingCacheLock != nullptr) {
        // Retire the promotion copy before exposing the same CPU shadow for reuse.
        drainPagingForAccelMem(sysMem);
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

void NVAccelerator::evictSysPagingCacheEntry(NVSysMemory *sysMem, bool closeCache) {
    if (sysMem == nullptr || _sysPagingCacheLock == nullptr) {
        return;
    }
    bool tookLocalRef = false;
    IOLockLock(_sysPagingCacheLock);
    if (closeCache) {
        sysMem->_pagingCacheClosed = true;
    }
    ++sysMem->_pagingCacheGen;
    if (sysMem->_pagingCached) {
        unlinkSysPagingLocked(sysMem);
    }
    // complete() can re-enter through unwire() and setPurgeable() on the teardown thread.
    if (sysMem->_pagingTeardownOwner == current_thread() ||
        (!sysMem->_pagingTeardownOwner && sysMem->_pagingRmMem == nullptr)) {
        IOLockUnlock(_sysPagingCacheLock);
        return;
    }
    if (sysMem->_pagingActivePins > 0 || sysMem->_pagingTeardownOwner) {
        // Active pins or concurrent teardown hold a live reference on sysMem.
        sysMem->retain();
        tookLocalRef = true;
    }
    while (sysMem->_pagingTeardownOwner || sysMem->_pagingActivePins > 0) {
        if (sysMem->_pagingActivePins > 0) {
            NVRMMemoryHandle *pinRm = sysMem->_pagingRmMem;
            IOLockUnlock(_sysPagingCacheLock);
            if (pinRm != nullptr) {
                drainPagingForRmMemory(pinRm);
            }
            IOLockLock(_sysPagingCacheLock);
            if (sysMem->_pagingActivePins > 0) {
                AbsoluteTime deadline;
                clock_interval_to_deadline(1, kMillisecondScale, &deadline);
                IOLockSleepDeadline(_sysPagingCacheLock, &sysMem->_pagingActivePins, deadline, THREAD_UNINT);
            }
        } else {
            IOLockSleep(_sysPagingCacheLock, &sysMem->_pagingTeardownOwner, THREAD_UNINT);
        }
    }

    NVRMMemoryHandle *oldRm = sysMem->_pagingRmMem;
    const uint64_t oldVa = sysMem->_pagingGpuVa;
    const bool hadCacheRef = sysMem->_pagingHasCacheRef;
    if (oldRm == nullptr) {
        IOLockUnlock(_sysPagingCacheLock);
        if (tookLocalRef) {
            sysMem->release();
        }
        return;
    }
    sysMem->_pagingRmMem = nullptr;
    sysMem->_pagingGpuVa = 0;
    sysMem->_pagingMappedBytes = 0;
    sysMem->_pagingHasCacheRef = false;
    sysMem->_pagingTeardownOwner = current_thread();
    IOLockUnlock(_sysPagingCacheLock);

    drainPagingForRmMemory(oldRm);
    if (_rmAdapter != nullptr) {
        if (oldVa != 0) {
            nvrm_kpi_unmap_gpu_va(_rmAdapter, nullptr, oldRm, oldVa);
        }
        nvrm_kpi_free_memory(_rmAdapter, oldRm);
    }
    sysMem->complete();

    IOLockLock(_sysPagingCacheLock);
    sysMem->_pagingTeardownOwner = nullptr;
    IOLockWakeup(_sysPagingCacheLock, &sysMem->_pagingTeardownOwner, false);
    IOLockUnlock(_sysPagingCacheLock);

    if (hadCacheRef) {
        sysMem->release();
    }
    if (tookLocalRef) {
        sysMem->release();
    }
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
        linkSysPagingMruLocked(sysMem);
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
            linkSysPagingMruLocked(sysMem);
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
            linkSysPagingMruLocked(sysMem);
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
        nvrm_kpi_unmap_gpu_va(_rmAdapter, nullptr, sysRm, gpuVa);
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
            if (!vidMem->acquirePagingGpuVa(vidRm, &gpuVa) || gpuVa == 0) {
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
    // Wire sysmem pages for the lifetime of the async paging transfer; complete() runs on retirement.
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
    if (_pagingChannel == nullptr ||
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
        entry.seq = ++_pagingRetireNextSeq;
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

bool NVAccelerator::submitPagingZeroRanges(NVRMMemoryHandle *slabRm,
                                           uint64_t baseGpuVa,
                                           const NVPagingZeroRange *ranges,
                                           uint32_t rangeCount,
                                           uint32_t *outStampVal,
                                           IOAccelEvent *outStampEv) {
    if (_pagingChannel == nullptr ||
        _pagingLock == nullptr ||
        _rmAdapter == nullptr ||
        slabRm == nullptr ||
        baseGpuVa == 0 ||
        ranges == nullptr ||
        rangeCount == 0) {
        return false;
    }

    nvrm_kpi_retain_memory(slabRm);
    NVPagingSlot dstSlot {};
    dstSlot.rmMem = slabRm;
    dstSlot.gpuVa = baseGpuVa;
    dstSlot.cachedPagingVa = true;

    IOLockLock(_pagingLock);
    flushCompletedPagingOpsLocked();
    while ((_pagingRetireTail - _pagingRetireHead) >= kPagingRetireRingSize) {
        if (!waitForPagingRetireProgressLocked("zero-ranges")) {
            IOLockUnlock(_pagingLock);
            releasePagingSlot(dstSlot);
            return false;
        }
    }

    _pagingChannel->incrementStamp();
    vendevtCommandRec stampRec {};
    stampRec.stampIndex = -1;
    _pagingChannel->writeStampCommand(nullptr, &stampRec);

    const IOReturn rc = _pagingChannel->emitPagingZeroRanges(baseGpuVa, ranges, rangeCount, nullptr, &stampRec);
    if (rc == kIOReturnSuccess) {
        if (outStampVal != nullptr) {
            *outStampVal = stampRec.value;
        }
        if (outStampEv != nullptr) {
            _pagingChannel->setEventStamp(outStampEv);
        }
        NVPagingRetireOp &entry = _pagingRetireRing[_pagingRetireTail & (kPagingRetireRingSize - 1U)];
        memset(&entry, 0, sizeof(entry));
        entry.active = true;
        entry.stampValue = stampRec.value;
        entry.seq = ++_pagingRetireNextSeq;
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

static bool testBitmapBit(const uint64_t bm[8], uint32_t bit) { return (bm[bit >> 6] & (1ULL << (bit & 63U))) != 0ULL; }

static void setBitmapRange(uint64_t bm[8], uint32_t start, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t b = start + i;
        bm[b >> 6] |= (1ULL << (b & 63U));
    }
}

static void clearBitmapRange(uint64_t bm[8], uint32_t start, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t b = start + i;
        bm[b >> 6] &= ~(1ULL << (b & 63U));
    }
}

static int32_t findCleanPagesInBitmap(const uint64_t used[8],
                                      const uint64_t dirty[8],
                                      const uint64_t scrubbing[8],
                                      uint32_t nPages,
                                      uint32_t alignPages) {
    uint64_t busy[8];
    for (uint32_t w = 0; w < 8U; ++w) {
        busy[w] = used[w] | dirty[w] | scrubbing[w];
    }
    uint32_t p = 0;
    while (p + nPages <= 512U) {
        if (alignPages > 1U && (p % alignPages) != 0U) {
            p += alignPages - (p % alignPages);
            continue;
        }
        bool ok = true;
        uint32_t failPos = p;
        for (uint32_t k = 0; k < nPages; ++k) {
            const uint32_t b = p + k;
            if ((busy[b >> 6] & (1ULL << (b & 63U))) != 0ULL) {
                ok = false;
                failPos = b;
                break;
            }
        }
        if (ok) {
            return static_cast<int32_t>(p);
        }
        p = failPos + 1U;
    }
    return -1;
}

void NVAccelerator::sweepVramSlabScrubsLocked() {
    if (_vramSlabs == nullptr || _pagingChannel == nullptr) {
        return;
    }
    const uint32_t curStamp = _pagingChannel->getCompletedStamp();
    for (uint32_t i = 0; i < kMaxVramSlabs; ++i) {
        NVVramSlab &s = _vramSlabs[i];
        if (!s.active) {
            continue;
        }
        if (s.initInFlight && static_cast<int32_t>(curStamp - s.initStamp) >= 0) {
            s.initInFlight = false;
        }
        if (s.scrubInFlight && s.scrubSubmitted && static_cast<int32_t>(curStamp - s.scrubStamp) >= 0) {
            memset(s.scrubbingBitmap, 0, sizeof(s.scrubbingBitmap));
            s.scrubbingPages = 0;
            s.scrubInFlight = false;
            s.scrubSubmitted = false;
        }
    }
}

bool NVAccelerator::allocVramSubAlloc(uint64_t sizeBytes,
                                      NVRMMemoryHandle **outRmMem,
                                      NVRMMemoryDesc *outDesc,
                                      uint64_t *outOffset,
                                      uint64_t *outBlockSize,
                                      int32_t *outSlabIdx,
                                      uint64_t *outSlabPagingVa,
                                      bool *outHasZeroEv,
                                      IOAccelEvent *outZeroEv) {
    if (_vramSlabLock == nullptr ||
        _vramSlabs == nullptr ||
        _rmAdapter == nullptr ||
        _pagingChannel == nullptr ||
        sizeBytes == 0 ||
        sizeBytes > kVramSubAllocMaxBytes ||
        outRmMem == nullptr ||
        outDesc == nullptr ||
        outOffset == nullptr ||
        outBlockSize == nullptr ||
        outSlabIdx == nullptr ||
        outSlabPagingVa == nullptr ||
        outHasZeroEv == nullptr ||
        outZeroEv == nullptr) {
        return false;
    }

    const uint32_t nPages = static_cast<uint32_t>((sizeBytes + kVramSubAllocPageBytes - 1ULL) >> 12);
    if (nPages == 0 || nPages > kVramSlabPages) {
        return false;
    }
    const uint32_t prefAlign = (nPages >= 16U) ? 16U : 1U;

    IOLockLock(_vramSlabLock);
    sweepVramSlabScrubsLocked();

    int32_t foundSlab = -1;
    int32_t foundPage = -1;
    for (uint32_t pass = 0; pass < ((prefAlign > 1U) ? 2U : 1U) && foundSlab < 0; ++pass) {
        const uint32_t align = (pass == 0) ? prefAlign : 1U;
        for (uint32_t i = 0; i < kMaxVramSlabs; ++i) {
            NVVramSlab &s = _vramSlabs[i];
            if (!s.active || s.rmMem == nullptr) {
                continue;
            }
            const uint32_t freeClean = kVramSlabPages - s.usedPages - s.dirtyPages - s.scrubbingPages;
            if (freeClean < nPages) {
                continue;
            }
            const int32_t startPage =
                findCleanPagesInBitmap(s.usedBitmap, s.dirtyBitmap, s.scrubbingBitmap, nPages, align);
            if (startPage >= 0) {
                foundSlab = static_cast<int32_t>(i);
                foundPage = startPage;
                break;
            }
        }
    }

    if (foundSlab >= 0) {
        NVVramSlab &s = _vramSlabs[foundSlab];
        setBitmapRange(s.usedBitmap, static_cast<uint32_t>(foundPage), nPages);
        s.usedPages += nPages;
        NVRMMemoryHandle *rm = s.rmMem;
        nvrm_kpi_retain_memory(rm);
        *outRmMem = rm;
        *outDesc = s.rmDesc;
        outDesc->sizeBytes = static_cast<uint64_t>(nPages) << 12;
        *outOffset = static_cast<uint64_t>(foundPage) << 12;
        *outBlockSize = static_cast<uint64_t>(nPages) << 12;
        *outSlabIdx = foundSlab;
        *outSlabPagingVa = s.pagingGpuVa;
        *outHasZeroEv = s.initInFlight;
        if (s.initInFlight) {
            *outZeroEv = s.initEvent;
        } else if (_eventMachine != nullptr) {
            _eventMachine->initEvent(outZeroEv);
        }
        IOLockUnlock(_vramSlabLock);
        return true;
    }

    bool hasEmptySlot = false;
    for (uint32_t i = 0; i < kMaxVramSlabs; ++i) {
        if (!_vramSlabs[i].active) {
            hasEmptySlot = true;
            break;
        }
    }
    IOLockUnlock(_vramSlabLock);

    if (!hasEmptySlot || !canAdmitVramAllocation(kVramSlabBytes)) {
        return false;
    }

    const uint32_t baseFlags = NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_WRITE_COMB | NVRM_MEM_FLAG_GPU_CACHED;
    NVRMMemoryHandle *newRm = nullptr;
    NVRMMemoryDesc newDesc {};
    const IOReturn rc =
        nvrm_kpi_alloc_memory(_rmAdapter, kVramSlabBytes, baseFlags | NVRM_MEM_FLAG_HUGE_PAGE, &newRm, &newDesc);
    if (rc != kIOReturnSuccess || newRm == nullptr) {
        return false;
    }

    uint64_t pagingVa = 0;
    if (nvrm_kpi_map_gpu_va(_rmAdapter, nullptr, newRm, 0, 0, kVramSlabBytes, 0, &pagingVa) != kIOReturnSuccess ||
        pagingVa == 0) {
        nvrm_kpi_free_memory(_rmAdapter, newRm);
        return false;
    }

    NVPagingZeroRange fullSlab {0ULL, kVramSlabBytes};
    uint32_t initStamp = 0;
    IOAccelEvent initEv {};
    if (_eventMachine != nullptr) {
        _eventMachine->initEvent(&initEv);
    }
    if (!submitPagingZeroRanges(newRm, pagingVa, &fullSlab, 1U, &initStamp, &initEv)) {
        nvrm_kpi_unmap_gpu_va(_rmAdapter, nullptr, newRm, pagingVa);
        nvrm_kpi_free_memory(_rmAdapter, newRm);
        return false;
    }

    IOLockLock(_vramSlabLock);
    int32_t slotIdx = -1;
    for (uint32_t i = 0; i < kMaxVramSlabs; ++i) {
        if (!_vramSlabs[i].active) {
            slotIdx = static_cast<int32_t>(i);
            break;
        }
    }
    if (slotIdx < 0) {
        IOLockUnlock(_vramSlabLock);
        drainPagingForRmMemory(newRm);
        nvrm_kpi_unmap_gpu_va(_rmAdapter, nullptr, newRm, pagingVa);
        nvrm_kpi_free_memory(_rmAdapter, newRm);
        return false;
    }

    NVVramSlab &s = _vramSlabs[slotIdx];
    memset(&s, 0, sizeof(s));
    s.rmMem = newRm;
    s.rmDesc = newDesc;
    s.pagingGpuVa = pagingVa;
    s.initStamp = initStamp;
    s.initEvent = initEv;
    s.initInFlight = true;
    s.active = true;
    setBitmapRange(s.usedBitmap, 0U, nPages);
    s.usedPages = nPages;
    nvrm_kpi_retain_memory(newRm);

    *outRmMem = newRm;
    *outDesc = newDesc;
    outDesc->sizeBytes = static_cast<uint64_t>(nPages) << 12;
    *outOffset = 0ULL;
    *outBlockSize = static_cast<uint64_t>(nPages) << 12;
    *outSlabIdx = slotIdx;
    *outSlabPagingVa = pagingVa;
    *outHasZeroEv = true;
    *outZeroEv = initEv;
    IOLockUnlock(_vramSlabLock);

    accountVramAlloc(newDesc.sizeBytes);
    return true;
}

void NVAccelerator::freeVramSubAlloc(int32_t slabIdx, uint64_t offset, uint64_t size) {
    if (_vramSlabLock == nullptr ||
        _vramSlabs == nullptr ||
        slabIdx < 0 ||
        static_cast<uint32_t>(slabIdx) >= kMaxVramSlabs ||
        size == 0 ||
        (offset & 4095ULL) != 0ULL) {
        return;
    }
    const uint32_t startPage = static_cast<uint32_t>(offset >> 12);
    const uint32_t nPages = static_cast<uint32_t>((size + kVramSubAllocPageBytes - 1ULL) >> 12);
    if (startPage >= kVramSlabPages || nPages == 0 || startPage + nPages > kVramSlabPages) {
        return;
    }

    NVRMMemoryHandle *destroyRm = nullptr;
    uint64_t destroyPagingVa = 0;
    uint64_t destroyBytes = 0;

    bool doScrub = false;
    NVRMMemoryHandle *scrubRm = nullptr;
    uint64_t scrubPagingVa = 0;
    uint64_t scrubBitmap[8] {};

    IOLockLock(_vramSlabLock);
    sweepVramSlabScrubsLocked();
    NVVramSlab &s = _vramSlabs[slabIdx];
    if (s.active) {
        clearBitmapRange(s.usedBitmap, startPage, nPages);
        setBitmapRange(s.dirtyBitmap, startPage, nPages);
        s.usedPages = (s.usedPages >= nPages) ? (s.usedPages - nPages) : 0U;
        s.dirtyPages += nPages;

        uint32_t otherEmptyCount = 0;
        if (s.usedPages == 0 && !s.scrubInFlight && !s.initInFlight) {
            for (uint32_t i = 0; i < kMaxVramSlabs; ++i) {
                if (i != static_cast<uint32_t>(slabIdx) && _vramSlabs[i].active && _vramSlabs[i].usedPages == 0) {
                    ++otherEmptyCount;
                }
            }
        }

        if (s.usedPages == 0 && !s.scrubInFlight && !s.initInFlight && otherEmptyCount >= kWarmEmptyVramSlabs) {
            destroyRm = s.rmMem;
            destroyPagingVa = s.pagingGpuVa;
            destroyBytes = s.rmDesc.sizeBytes;
            memset(&s, 0, sizeof(s));
        } else if (!s.scrubInFlight && (s.dirtyPages >= 128U || (s.usedPages == 0 && s.dirtyPages > 0))) {
            memcpy(scrubBitmap, s.dirtyBitmap, sizeof(scrubBitmap));
            memcpy(s.scrubbingBitmap, s.dirtyBitmap, sizeof(s.scrubbingBitmap));
            memset(s.dirtyBitmap, 0, sizeof(s.dirtyBitmap));
            s.scrubbingPages = s.dirtyPages;
            s.dirtyPages = 0;
            s.scrubInFlight = true;
            s.scrubSubmitted = false;
            scrubRm = s.rmMem;
            scrubPagingVa = s.pagingGpuVa;
            if (scrubRm != nullptr) {
                nvrm_kpi_retain_memory(scrubRm);
                doScrub = true;
            }
        }
    }
    IOLockUnlock(_vramSlabLock);

    if (destroyRm != nullptr && _rmAdapter != nullptr) {
        drainPagingForRmMemory(destroyRm);
        if (destroyPagingVa != 0) {
            nvrm_kpi_unmap_gpu_va(_rmAdapter, nullptr, destroyRm, destroyPagingVa);
        }
        nvrm_kpi_release_memory(_rmAdapter, destroyRm);
        accountVramFree(destroyBytes);
        return;
    }

    if (doScrub && scrubRm != nullptr) {
        scrubVramSlabPages(slabIdx, scrubRm, scrubPagingVa, scrubBitmap);
    }
}

__attribute__((noinline)) void NVAccelerator::scrubVramSlabPages(int32_t slabIdx,
                                                                 NVRMMemoryHandle *scrubRm,
                                                                 uint64_t scrubPagingVa,
                                                                 const uint64_t scrubBitmap[8]) {
    static constexpr uint32_t kScrubBatch = 16U;
    NVPagingZeroRange batch[kScrubBatch];
    uint32_t batchCount = 0;
    uint32_t lastStamp = 0;
    bool ok = true;

    uint32_t p = 0;
    while (p < kVramSlabPages && ok) {
        if (!testBitmapBit(scrubBitmap, p)) {
            ++p;
            continue;
        }
        const uint32_t runStart = p;
        while (p < kVramSlabPages && testBitmapBit(scrubBitmap, p)) {
            ++p;
        }
        batch[batchCount].offset = static_cast<uint64_t>(runStart) << 12;
        batch[batchCount].length = static_cast<uint64_t>(p - runStart) << 12;
        ++batchCount;
        if (batchCount == kScrubBatch) {
            ok = submitPagingZeroRanges(scrubRm, scrubPagingVa, batch, batchCount, &lastStamp, nullptr);
            batchCount = 0;
        }
    }
    if (ok && batchCount > 0) {
        ok = submitPagingZeroRanges(scrubRm, scrubPagingVa, batch, batchCount, &lastStamp, nullptr);
    }

    IOLockLock(_vramSlabLock);
    NVVramSlab &s2 = _vramSlabs[slabIdx];
    if (s2.active && s2.rmMem == scrubRm && s2.scrubInFlight) {
        if (ok) {
            s2.scrubStamp = lastStamp;
            s2.scrubSubmitted = true;
        } else {
            for (uint32_t w = 0; w < 8U; ++w) {
                s2.dirtyBitmap[w] |= s2.scrubbingBitmap[w];
                s2.scrubbingBitmap[w] = 0ULL;
            }
            s2.dirtyPages += s2.scrubbingPages;
            s2.scrubbingPages = 0;
            s2.scrubInFlight = false;
            s2.scrubSubmitted = false;
        }
    }
    IOLockUnlock(_vramSlabLock);
    if (_rmAdapter != nullptr) {
        nvrm_kpi_release_memory(_rmAdapter, scrubRm);
    }
}

void NVAccelerator::destroyVramSlabPool() {
    if (_vramSlabLock == nullptr || _vramSlabs == nullptr) {
        return;
    }
    for (uint32_t i = 0; i < kMaxVramSlabs; ++i) {
        NVRMMemoryHandle *rmMem = nullptr;
        uint64_t pagingGpuVa = 0;
        uint64_t sizeBytes = 0;
        IOLockLock(_vramSlabLock);
        if (_vramSlabs[i].active) {
            rmMem = _vramSlabs[i].rmMem;
            pagingGpuVa = _vramSlabs[i].pagingGpuVa;
            sizeBytes = _vramSlabs[i].rmDesc.sizeBytes;
            memset(&_vramSlabs[i], 0, sizeof(_vramSlabs[i]));
        }
        IOLockUnlock(_vramSlabLock);
        if (rmMem != nullptr && _rmAdapter != nullptr) {
            if (pagingGpuVa != 0) {
                nvrm_kpi_unmap_gpu_va(_rmAdapter, nullptr, rmMem, pagingGpuVa);
            }
            nvrm_kpi_release_memory(_rmAdapter, rmMem);
            accountVramFree(sizeBytes);
        }
    }
}

bool NVAccelerator::submitPagingCopyLinear(IOAccelMemory *srcMem,
                                           NVRMMemoryHandle *srcVidRm,
                                           uint64_t srcOff,
                                           IOAccelMemory *dstMem,
                                           NVRMMemoryHandle *dstVidRm,
                                           uint64_t dstOff,
                                           uint64_t length,
                                           const IOAccelEvent *waitEv,
                                           IOAccelEvent *outStampEv) {
    NVPagingLinearCopyRange range {srcOff, dstOff, length};
    return submitPagingCopyLinearMulti(srcMem, srcVidRm, dstMem, dstVidRm, &range, 1U, waitEv, outStampEv);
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
    const uint64_t waitedSeq = headOp.seq;
    const uint32_t oldest = headOp.stampValue;

    IOLockUnlock(_pagingLock);
    const IOReturn waitRc = _pagingChannel->waitForStampValue(oldest);
    bool channelReset = false;
    if (waitRc == kIOReturnTimeout) {
        NVGFX_LOG("NVAccelerator: paging %s wait timed out; resetting paging channel before retire", opLabel);
        _pagingChannel->restart();
        channelReset = true;
    }
    IOLockLock(_pagingLock);
    flushCompletedPagingOpsLocked();

    if (waitRc == kIOReturnAborted && _pagingRetireHead == waitedHead && _pagingRetireHead != _pagingRetireTail) {
        const NVPagingRetireOp &stillHead = _pagingRetireRing[_pagingRetireHead & (kPagingRetireRingSize - 1U)];
        if (stillHead.active && stillHead.seq == waitedSeq && stillHead.stampValue == oldest) {
            IOLockUnlock(_pagingLock);
            NVGFX_LOG("NVAccelerator: paging %s wait aborted; resetting paging channel before retire", opLabel);
            _pagingChannel->restart();
            channelReset = true;
            IOLockLock(_pagingLock);
            flushCompletedPagingOpsLocked();
        }
    }

    // Only force-retire the exact entry after channel reset; never touch a newly enqueued op.
    if (channelReset && _pagingRetireHead == waitedHead && _pagingRetireHead != _pagingRetireTail) {
        NVPagingRetireOp &op = _pagingRetireRing[_pagingRetireHead & (kPagingRetireRingSize - 1U)];
        if (op.active && op.seq == waitedSeq && op.stampValue == oldest) {
            if (op.stageEndTotal > _pagingStageRetiredTotal) {
                _pagingStageRetiredTotal = op.stageEndTotal;
            }
            NVPagingRetireOp forced = op;
            memset(&op, 0, sizeof(op));
            ++_pagingRetireHead;
            IOLockUnlock(_pagingLock);
            releasePagingRetireEntries(&forced, 1U);
            IOLockLock(_pagingLock);
            return true;
        }
    }
    if (waitRc == kIOReturnNotReady || (waitRc != kIOReturnSuccess && _pagingRetireHead == waitedHead)) {
        return false;
    }
    return true;
}

__attribute__((noinline)) bool NVAccelerator::trySubmitStagedLinearUpload(IOAccelMemory *srcMem,
                                                                          IOAccelMemory *dstMem,
                                                                          NVRMMemoryHandle *dstVidRm,
                                                                          uint64_t dstTotalBytes,
                                                                          uint64_t minSrcOff,
                                                                          uint64_t maxSrcEnd,
                                                                          const NVPagingLinearCopyRange *ranges,
                                                                          uint32_t rangeCount,
                                                                          const IOAccelEvent *waitEv,
                                                                          IOAccelEvent *outStampEv) {
    IOMemoryDescriptor *srcMd = nvGetSysMemoryDescriptor(srcMem);
    if (srcMd == nullptr) {
        return false;
    }
    NVPagingSlot dstSlot {};
    if (!preparePagingSlot(dstMem, dstVidRm, false, 0ULL, dstTotalBytes, &dstSlot)) {
        return false;
    }
    srcMem->retain();
    IOLockLock(_pagingUploadLock);
    IOLockLock(_pagingLock);
    flushCompletedPagingOpsLocked();
    waitForPendingPagingMemLocked(srcMem);
    IOLockUnlock(_pagingLock);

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
                                                           &stampRec);
            if (rc == kIOReturnSuccess) {
                _pagingStagePutTotal = stageEndTotal;
                if (outStampEv != nullptr) {
                    _pagingChannel->setEventStamp(outStampEv);
                }
                NVPagingRetireOp &entry = _pagingRetireRing[_pagingRetireTail & (kPagingRetireRingSize - 1U)];
                memset(&entry, 0, sizeof(entry));
                entry.active = true;
                entry.stampValue = stampRec.value;
                entry.seq = ++_pagingRetireNextSeq;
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
        return true;
    }
    if (hasAbortedStamp) {
        _pagingChannel->abortUnsentStamp(abortedStampVal);
    }
    releasePagingSlot(dstSlot);
    return false;
}

__attribute__((noinline)) bool NVAccelerator::emitPagingLinearCopy(const NVPagingSlot &srcSlot,
                                                                   const NVPagingSlot &dstSlot,
                                                                   const NVPagingLinearCopyRange *ranges,
                                                                   uint32_t rangeCount,
                                                                   bool srcIsSysmem,
                                                                   bool dstIsSysmem,
                                                                   const IOAccelEvent *waitEv,
                                                                   IOAccelEvent *outStampEv) {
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
    if (slotReady) {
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
            srcSlot.gpuVa, dstSlot.gpuVa, useRanges, rangeCount, srcIsSysmem, dstIsSysmem, &barrier, &stampRec);
        if (rc == kIOReturnSuccess) {
            if (outStampEv != nullptr) {
                _pagingChannel->setEventStamp(outStampEv);
            }
            NVPagingRetireOp &entry = _pagingRetireRing[_pagingRetireTail & (kPagingRetireRingSize - 1U)];
            memset(&entry, 0, sizeof(entry));
            entry.active = true;
            entry.stampValue = stampRec.value;
            entry.seq = ++_pagingRetireNextSeq;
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
                                                IOAccelEvent *outStampEv) {
    if (_pagingChannel == nullptr ||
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

    // Fast path: stage one-shot small sysmem->VRAM uploads through the WC ring only when
    // no prior GPU producer in waitEv is still in flight; otherwise route via GPU VA for HW acquire ordering.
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
    if (useStagingRing &&
        trySubmitStagedLinearUpload(
            srcMem, dstMem, dstVidRm, dstTotalBytes, minSrcOff, maxSrcEnd, ranges, rangeCount, waitEv, outStampEv)) {
        return true;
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
        emitPagingLinearCopy(srcSlot, dstSlot, ranges, rangeCount, srcIsSysmem, dstIsSysmem, waitEv, outStampEv);
    return finishPagingCopy(srcSlot, dstSlot, submitted);
}

__attribute__((noinline)) bool NVAccelerator::trySubmitStagedTextureUpload(IOAccelMemory *linearMem,
                                                                           IOAccelMemory *tiledMem,
                                                                           NVRMMemoryHandle *tiledVidRm,
                                                                           uint64_t tiledBytes,
                                                                           uint64_t minLinOff,
                                                                           uint64_t maxLinEnd,
                                                                           const NVPagingTexBlitDesc *blits,
                                                                           uint32_t blitCount,
                                                                           const IOAccelEvent *waitEv,
                                                                           IOAccelEvent *outStampEv) {
    IOMemoryDescriptor *srcMd = nvGetSysMemoryDescriptor(linearMem);
    if (srcMd == nullptr) {
        return false;
    }
    NVPagingSlot tiledSlot {};
    if (!preparePagingSlot(tiledMem, tiledVidRm, false, 0ULL, tiledBytes, &tiledSlot)) {
        return false;
    }
    linearMem->retain();
    IOLockLock(_pagingUploadLock);
    IOLockLock(_pagingLock);
    flushCompletedPagingOpsLocked();
    waitForPendingPagingMemLocked(linearMem);
    IOLockUnlock(_pagingLock);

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
                                                       &stampRec);
            if (rc == kIOReturnSuccess) {
                _pagingStagePutTotal = stageEndTotal;
                if (outStampEv != nullptr) {
                    _pagingChannel->setEventStamp(outStampEv);
                }
                NVPagingRetireOp &entry = _pagingRetireRing[_pagingRetireTail & (kPagingRetireRingSize - 1U)];
                memset(&entry, 0, sizeof(entry));
                entry.active = true;
                entry.stampValue = stampRec.value;
                entry.seq = ++_pagingRetireNextSeq;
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
        return true;
    }
    if (hasAbortedStamp) {
        _pagingChannel->abortUnsentStamp(abortedStampVal);
    }
    releasePagingSlot(tiledSlot);
    return false;
}

__attribute__((noinline)) bool NVAccelerator::emitPagingTextureCopy(const NVPagingSlot &linearSlot,
                                                                    const NVPagingSlot &tiledSlot,
                                                                    const NVPagingTexBlitDesc *blits,
                                                                    uint32_t blitCount,
                                                                    bool linearToTiled,
                                                                    bool linearIsSysmem,
                                                                    bool tiledIsSysmem,
                                                                    const IOAccelEvent *waitEv,
                                                                    IOAccelEvent *outStampEv) {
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
    if (slotReady) {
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
        rc = _pagingChannel->emitPagingCopyTexture(
            linearSlot.gpuVa, tiledSlot.gpuVa, useBlits, blitCount, srcIsSysmem, dstIsSysmem, &barrier, &stampRec);
        if (rc == kIOReturnSuccess) {
            if (outStampEv != nullptr) {
                _pagingChannel->setEventStamp(outStampEv);
            }
            NVPagingRetireOp &entry = _pagingRetireRing[_pagingRetireTail & (kPagingRetireRingSize - 1U)];
            memset(&entry, 0, sizeof(entry));
            entry.active = true;
            entry.stampValue = stampRec.value;
            entry.seq = ++_pagingRetireNextSeq;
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
                                            NVRMMemoryHandle *linearVidRm) {
    if (_pagingChannel == nullptr ||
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
    if (useTexStagingRing &&
        trySubmitStagedTextureUpload(
            linearMem, tiledMem, tiledVidRm, tiledBytes, minLinOff, maxLinEnd, blits, blitCount, waitEv, outStampEv)) {
        return true;
    }

    const uint64_t linMapStart = linearIsSysmem ? minLinOff : 0ULL;
    const uint64_t linMapLen = linearIsSysmem ? (maxLinEnd - minLinOff) : linearBytes;

    NVPagingSlot linearSlot {};
    NVPagingSlot tiledSlot {};
    if (!preparePagingSlot(linearMem, linearVidRm, linearIsSysmem, linMapStart, linMapLen, &linearSlot)) {
        return false;
    }
    const bool submitted =
        preparePagingSlot(tiledMem, tiledVidRm, tiledIsSysmem, 0ULL, tiledBytes, &tiledSlot) &&
        emitPagingTextureCopy(
            linearSlot, tiledSlot, blits, blitCount, linearToTiled, linearIsSysmem, tiledIsSysmem, waitEv, outStampEv);
    return finishPagingCopy(linearSlot, tiledSlot, submitted);
}

void NVAccelerator::drainPagingForTag(uint64_t tag, NVRMMemoryHandle *rmMem) {
    if (_pagingLock == nullptr || _pagingChannel == nullptr || (!tag && !rmMem)) {
        return;
    }
    const auto matches = [tag, rmMem](const NVPagingRetireOp &op) {
        return op.active && ((tag && (op.slots[0].pagingTag == tag || op.slots[1].pagingTag == tag)) ||
                             (rmMem && (op.slots[0].rmMem == rmMem || op.slots[1].rmMem == rmMem)));
    };
    uint64_t targetSeq = 0;
    uint32_t targetStamp = 0;

    IOLockLock(_pagingLock);
    flushCompletedPagingOpsLocked();
    for (uint64_t idx = _pagingRetireHead; idx != _pagingRetireTail; ++idx) {
        const NVPagingRetireOp &op = _pagingRetireRing[idx & (kPagingRetireRingSize - 1U)];
        if (matches(op)) {
            targetSeq = op.seq;
            targetStamp = op.stampValue;
        }
    }
    IOLockUnlock(_pagingLock);

    if (!targetSeq) {
        return;
    }

    const IOReturn rc = _pagingChannel->waitForStampValue(targetStamp);
    if (rc != kIOReturnSuccess && static_cast<int32_t>(_pagingChannel->getCompletedStamp() - targetStamp) < 0) {
        NVGFX_LOG("NVAccelerator: paging drain failed (0x%x), resetting paging channel", rc);
        _pagingChannel->restart();
    }

    NVPagingRetireOp batch[kPagingRetireBatch];
    IOLockLock(_pagingLock);
    flushCompletedPagingOpsLocked();
    // A wait or reset can drop the lock. Never force-retire a later submission.
    for (;;) {
        uint32_t count = 0;
        for (uint64_t idx = _pagingRetireHead; idx != _pagingRetireTail && count < kPagingRetireBatch; ++idx) {
            NVPagingRetireOp &op = _pagingRetireRing[idx & (kPagingRetireRingSize - 1U)];
            if (op.seq <= targetSeq && matches(op)) {
                batch[count++] = op;
                memset(&op, 0, sizeof(op));
            }
        }
        if (count == 0) {
            break;
        }
        IOLockUnlock(_pagingLock);
        releasePagingRetireEntries(batch, count);
        IOLockLock(_pagingLock);
    }
    IOLockUnlock(_pagingLock);
}

void NVAccelerator::drainPagingForAccelMem(IOAccelMemory *mem) {
    if (_pagingLock == nullptr || _pagingChannel == nullptr || mem == nullptr) {
        return;
    }
    IOLockLock(_pagingLock);
    flushCompletedPagingOpsLocked();
    waitForPendingPagingMemLocked(mem);
    IOLockUnlock(_pagingLock);
}

void NVAccelerator::drainAllPagingOps() {
    if (_pagingLock == nullptr) {
        return;
    }
    bool hasPending = false;
    uint32_t lastStamp = 0;

    IOLockLock(_pagingLock);
    for (uint64_t idx = _pagingRetireHead; idx != _pagingRetireTail; ++idx) {
        const NVPagingRetireOp &op = _pagingRetireRing[idx & (kPagingRetireRingSize - 1U)];
        if (op.active) {
            lastStamp = op.stampValue;
            hasPending = true;
        }
    }
    IOLockUnlock(_pagingLock);

    if (hasPending && _pagingChannel != nullptr) {
        if (_pagingChannel->waitForStampValue(lastStamp) == kIOReturnTimeout) {
            NVGFX_LOG("NVAccelerator: drainAllPagingOps timed out; resetting paging channel");
            _pagingChannel->restart();
        }
    }

    NVPagingRetireOp batch[kPagingRetireBatch];
    IOLockLock(_pagingLock);
    for (;;) {
        uint32_t count = 0;
        while (_pagingRetireHead != _pagingRetireTail && count < kPagingRetireBatch) {
            NVPagingRetireOp &op = _pagingRetireRing[_pagingRetireHead & (kPagingRetireRingSize - 1U)];
            if (op.active) {
                if (op.stageEndTotal > _pagingStageRetiredTotal) {
                    _pagingStageRetiredTotal = op.stageEndTotal;
                }
                batch[count++] = op;
                memset(&op, 0, sizeof(op));
            }
            ++_pagingRetireHead;
        }
        if (count == 0) {
            break;
        }
        IOLockUnlock(_pagingLock);
        releasePagingRetireEntries(batch, count);
        IOLockLock(_pagingLock);
    }
    _pagingStageRetiredTotal = _pagingStagePutTotal;
    IOLockUnlock(_pagingLock);
}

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
    forEachActiveChannel([](NVChannel *ch) { ch->recoverIfFaulted(); });
    if (_eventMachine != nullptr) {
        _eventMachine->signalWaitingStamps();
    }
    signalStampsUpdated();
}

void NVAccelerator::rmCompletionCallback(void *context, uint32_t engineMask) {
    auto *self = static_cast<NVAccelerator *>(context);
    if (self == nullptr) {
        return;
    }
    if ((engineMask & NVRM_EVENT_MASK_DISPLAY_HOTPLUG) != 0 && self->_rmAdapter != nullptr) {
        // DISPLAY_HOTPLUG is dispatched from kernel thread context; skip setProperty if combined with ISR bits.
        const bool threadOnlyEvent = (engineMask == NVRM_EVENT_MASK_DISPLAY_HOTPLUG);
        syncDisplayConnectedMask(
            self, self->_rmAdapter, &self->_gpuInfo.displayConnectedMask, self->_statusPage, threadOnlyEvent);
    }
    if ((engineMask & ~NVRM_EVENT_MASK_DISPLAY_HOTPLUG) != 0 && self->_eventMachine != nullptr) {
        self->_eventMachine->onHardwareInterrupt(engineMask);
    }
}

void NVAccelerator::publishPropertyMirror() {
    static const char *const keys[] = {
        "NVChipName", "NVArch", "NVSMVersion", "NVPMCBoot0", "NVHasTensorCores", "NVWcSysmemUncached",
        "NVBar1Length", "NVBar1WcRingCap", "NVCompressionSupported", "NVChannelResetGen", "NVClassGpfifo",
        "NVClassEng3D", "NVClassCompute", "NVClassCopy", "NVTPCCount", "NVDisplayConnectedMask", "NVClassNvdec",
        "NVNvdecEngineCount", "NVClassNvenc", "NVNvencEngineCount",
    };
    OSDictionary *mirror = OSDictionary::withCapacity(sizeof(keys) / sizeof(keys[0]));
    if (!mirror)
        return;
    for (const char *key : keys)
        if (OSObject *value = getProperty(key))
            mirror->setObject(key, value);
    setProperty("NVCLASS", mirror);
    mirror->release();
}

void NVAccelerator::updateDisplayProperties() {
    const uint8_t connectedMask = __atomic_load_n(&_gpuInfo.displayConnectedMask, __ATOMIC_ACQUIRE);
    const bool hasDisplay = (connectedMask != 0U);
    setProperty("NVDisplayConnectedMask", static_cast<uint64_t>(connectedMask), 32);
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
    updateDisplayProperties();
    setProperty("NVArch", static_cast<uint64_t>(_gpuInfo.arch), 32);
    setProperty("NVSMVersion", static_cast<uint64_t>(_gpuInfo.smVersion), 32);
    setProperty("NVPMCBoot0", static_cast<uint64_t>(_gpuInfo.pmcBoot0), 32);
    const uint32_t turingChip = (_gpuInfo.pmcBoot0 >> 20) & 0x1FFU;
    const bool hasTensorCores = !(_gpuInfo.smVersion == 75U && (turingChip == 0x167U || turingChip == 0x168U));
    setProperty("NVHasTensorCores", hasTensorCores ? kOSBooleanTrue : kOSBooleanFalse);
    setProperty("NVWcSysmemUncached", kOSBooleanTrue);
    setProperty("NVBar1Length", static_cast<uint64_t>(_gpuInfo.bar1Length), 64);
    setProperty("NVBar1WcRingCap", static_cast<uint64_t>(_gpuInfo.bar1WcBudgetBytes), 64);
    setProperty("NVCompressionSupported", (_gpuInfo.compressionSupported != 0) ? kOSBooleanTrue : kOSBooleanFalse);
    setProperty("NVChannelResetGen", 0ULL, 32);
    setProperty("NVClassGpfifo", static_cast<uint64_t>(_gpuInfo.classes.clsGpfifo), 32);
    setProperty("NVClassEng3D", static_cast<uint64_t>(_gpuInfo.classes.clsEng3D), 32);
    setProperty("NVClassCompute", static_cast<uint64_t>(_gpuInfo.classes.clsCompute), 32);
    setProperty("NVClassCopy", static_cast<uint64_t>(_gpuInfo.classes.clsCopy), 32);
    if (_gpuInfo.nvdecEngineCount) {
        setProperty("NVClassNvdec", static_cast<uint64_t>(_gpuInfo.classes.clsNvdec), 32);
        setProperty("NVNvdecEngineCount", static_cast<uint64_t>(_gpuInfo.nvdecEngineCount), 32);
        nvVideoPublishDecodeProperties(
            this, _gpuInfo.arch, _gpuInfo.classes.clsCopy ? _gpuInfo.classes.clsNvdec : 0U);
        if (_gpuInfo.classes.clsNvdec && _gpuInfo.classes.clsCopy) {
            // AppleGVA selects NVIDIA's VP4 compatibility route before querying the driver's codec list.
            setProperty("IOVARendererID", 0x1040008ULL, 32);
            setProperty("IODVDBundleName", "NVVADriver");
            setProperty("IOGVACodec", "NVDEC");
        }
    }
    if (_gpuInfo.nvencEngineCount) {
        setProperty("NVClassNvenc", static_cast<uint64_t>(_gpuInfo.classes.clsNvenc), 32);
        setProperty("NVNvencEngineCount", static_cast<uint64_t>(_gpuInfo.nvencEngineCount), 32);
    }
    if (_pciDevice != nullptr) {
        publishPcieSlot(this, _pciDevice);
        if (OSNumber *tpcNum = OSDynamicCast(OSNumber, _pciDevice->getProperty("NVTPCCount"))) {
            setProperty("NVTPCCount", tpcNum);
        }
    }
    publishPropertyMirror();

    int disableMetal = (_pciDevice != nullptr && _pciDevice->getProperty("disable-metal") != nullptr) ? 1 : 0;
    PE_parse_boot_argn("-nvnomtl", &disableMetal, sizeof(disableMetal));
    if (disableMetal) {
        removeProperty("IOGLBundleName");
        removeProperty("MetalPluginClassName");
        removeProperty("MetalPluginName");
    } else {
        setProperty("IOGLBundleName", "AppleMetalOpenGLRenderer");
        setProperty("MetalPluginName", "NVMTLDriver");
        setProperty("MetalPluginClassName", "NVMTLDevice");
    }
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

IOAccelTask *NVAccelerator::createUserGPUTask() { return NVTask::withAccelerator(this, false); }

IOAccelTask *NVAccelerator::createKernelGPUTask() { return NVTask::withAccelerator(this, true); }

void NVAccelerator::populateAccelConfig(IOAccelConfig *config) {
    if (config == nullptr) {
        return;
    }
    // Preserve IOGraphicsAccelerator2 defaults; only populate verified capability/limit fields.
    auto *raw = reinterpret_cast<uint8_t *>(config);
    *reinterpret_cast<const char **>(raw + 0x00) = _gpuInfo.chipName;
    *reinterpret_cast<uint32_t *>(raw + 0x08) |= 0x00440100U;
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

void NVAccelerator::pmPostResumeCallback(void *context) {
    auto *self = static_cast<NVAccelerator *>(context);
    if (self != nullptr) {
        self->handlePostResume();
    }
}

void NVAccelerator::handlePreSuspend() {
    if (!_pmLock) {
        return;
    }
    {
        NVScopedLock pmGuard(_pmLock);
        if (_pmQuiesced) {
            return;
        }
        NVScopedLock stampGuard(_stampAllocLock);
        _pmQuiesced = true;
    }

    setPtimerActive(false);
    drainAllPagingOps();
    forEachActiveChannel([](NVChannel *ch) { ch->quiesceForSleep(); });
}

void NVAccelerator::handlePostResume() {
    if (!_pmLock) {
        return;
    }
    {
        NVScopedLock pmGuard(_pmLock);
        if (!_pmQuiesced) {
            return;
        }
        NVScopedLock stampGuard(_stampAllocLock);
        _pmQuiesced = false;
    }

    setPtimerActive(true);
    syncDisplayConnectedMask(this, _rmAdapter, &_gpuInfo.displayConnectedMask, _statusPage, true);
    forEachActiveChannel([](NVChannel *ch) { ch->resumeFromSleep(); });
    if (_eventMachine != nullptr) {
        _eventMachine->signalWaitingStamps();
    }
    signalStampsUpdated();
}

void NVAccelerator::systemWillSleep() {
    handlePreSuspend();
    super::systemWillSleep();
    if (_rmAdapter != nullptr) {
        (void)nvrm_kpi_power_suspend(_rmAdapter);
    }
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

    // Bracket GPU PTIMER with mach_absolute_time(); pick the tightest sample to bound jitter.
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

static bool atomicMaxStore64(volatile uint64_t *ptr, uint64_t val) {
    uint64_t cur = __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
    while (val > cur) {
        if (__atomic_compare_exchange_n(ptr, &cur, val, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            return true;
        }
    }
    return false;
}

uint32_t NVAccelerator::getHwEventSemOffset(int slot) const {
    if (slot < 0 || static_cast<uint32_t>(slot) >= kNVMaxHwEventSems) {
        return UINT32_MAX;
    }
    const uint32_t off = kNVEventSemBaseOffset + static_cast<uint32_t>(slot) * 16U;
    if (off + 16U > kNVStampResetGenOffset || off + 16U > _stampMemSize) {
        return UINT32_MAX;
    }
    return off;
}

int NVAccelerator::allocOrLookupHwEventSem(uint64_t traceId, uint64_t completedVal, bool createIfMissing) {
    if (traceId == 0 || _eventSemLock == nullptr || _hwEventSems == nullptr || _stampMem == nullptr) {
        return -1;
    }
    auto *base = static_cast<volatile uint8_t *>(getStampCpuPtr());
    if (base == nullptr) {
        return -1;
    }

    IOLockLock(_eventSemLock);
    ++_eventSemEpoch;

    int found = -1;
    int freeSlot = -1;
    int lruSlot = -1;
    uint64_t lruEpoch = UINT64_MAX;

    for (uint32_t i = 0; i < kNVMaxHwEventSems; ++i) {
        NVHwEventSemSlot &e = _hwEventSems[i];
        if (e.traceId == traceId) {
            found = static_cast<int>(i);
            break;
        }
        if (e.traceId == 0) {
            if (freeSlot < 0) {
                freeSlot = static_cast<int>(i);
            }
            continue;
        }
        // Only recycle LRU entries after both the GPU signal and all GPU waiters have completed.
        if (e.pendingWaitPins != 0) {
            continue;
        }
        const uint32_t off = kNVEventSemBaseOffset + i * 16U;
        const uint64_t hwVal = __atomic_load_n(reinterpret_cast<volatile uint64_t *>(base + off), __ATOMIC_ACQUIRE);
        if (hwVal < e.maxSubmittedSignal) {
            continue;
        }
        if (e.hasWaitEvent) {
            if (_eventMachine == nullptr || !_eventMachine->testEvent(&e.lastWaitEvent)) {
                continue;
            }
        }
        if (e.lastUseEpoch < lruEpoch) {
            lruEpoch = e.lastUseEpoch;
            lruSlot = static_cast<int>(i);
        }
    }

    if (found >= 0) {
        NVHwEventSemSlot &e = _hwEventSems[found];
        e.lastUseEpoch = _eventSemEpoch;
        const uint32_t off = kNVEventSemBaseOffset + static_cast<uint32_t>(found) * 16U;
        auto *hwPtr = reinterpret_cast<volatile uint64_t *>(base + off);
        if (atomicMaxStore64(hwPtr, completedVal)) {
            __asm__ __volatile__("sfence" ::: "memory");
        }
        IOLockUnlock(_eventSemLock);
        return found;
    }

    if (!createIfMissing) {
        IOLockUnlock(_eventSemLock);
        return -1;
    }

    const int chosen = (freeSlot >= 0) ? freeSlot : lruSlot;
    if (chosen >= 0) {
        NVHwEventSemSlot &e = _hwEventSems[chosen];
        e.traceId = traceId;
        e.maxSubmittedSignal = completedVal;
        e.lastUseEpoch = _eventSemEpoch;
        e.signalStampMask[0] = 0ULL;
        e.signalStampMask[1] = 0ULL;
        e.pendingWaitPins = 0;
        e.hasWaitEvent = false;
        if (_eventMachine != nullptr) {
            _eventMachine->initEvent(&e.lastWaitEvent);
        } else {
            memset(&e.lastWaitEvent, 0, sizeof(e.lastWaitEvent));
        }
        const uint32_t off = kNVEventSemBaseOffset + static_cast<uint32_t>(chosen) * 16U;
        auto *hwPtr = reinterpret_cast<volatile uint64_t *>(base + off);
        __atomic_store_n(hwPtr, completedVal, __ATOMIC_RELEASE);
        __asm__ __volatile__("sfence" ::: "memory");
    }
    IOLockUnlock(_eventSemLock);
    return chosen;
}

int NVAccelerator::tryPinHwEventSemWait(uint64_t traceId, uint64_t completedVal, uint64_t waitVal) {
    if (traceId == 0 || _eventSemLock == nullptr || _hwEventSems == nullptr || _stampMem == nullptr) {
        return -1;
    }
    auto *base = static_cast<volatile uint8_t *>(getStampCpuPtr());
    if (base == nullptr) {
        return -1;
    }
    IOLockLock(_eventSemLock);
    int found = -1;
    for (uint32_t i = 0; i < kNVMaxHwEventSems; ++i) {
        if (_hwEventSems[i].traceId == traceId) {
            found = static_cast<int>(i);
            break;
        }
    }
    if (found < 0 || _hwEventSems[found].maxSubmittedSignal < waitVal) {
        IOLockUnlock(_eventSemLock);
        return -1;
    }
    NVHwEventSemSlot &e = _hwEventSems[found];
    const uint32_t off = kNVEventSemBaseOffset + static_cast<uint32_t>(found) * 16U;
    auto *hwPtr = reinterpret_cast<volatile uint64_t *>(base + off);
    if (atomicMaxStore64(hwPtr, completedVal)) {
        __asm__ __volatile__("sfence" ::: "memory");
    }
    ++e.pendingWaitPins;
    e.lastUseEpoch = ++_eventSemEpoch;
    IOLockUnlock(_eventSemLock);
    return found;
}

void NVAccelerator::commitHwEventSemWait(int slot, NVChannel *waitChannel) {
    if (slot < 0 ||
        static_cast<uint32_t>(slot) >= kNVMaxHwEventSems ||
        _eventSemLock == nullptr ||
        _hwEventSems == nullptr) {
        return;
    }
    IOLockLock(_eventSemLock);
    NVHwEventSemSlot &e = _hwEventSems[slot];
    if (waitChannel != nullptr && _eventMachine != nullptr) {
        if (!e.hasWaitEvent) {
            _eventMachine->initEvent(&e.lastWaitEvent);
            e.hasWaitEvent = true;
        }
        IOAccelEvent waitEv {};
        _eventMachine->initEvent(&waitEv);
        waitChannel->setEventStamp(&waitEv);
        _eventMachine->mergeEvent(&waitEv, &e.lastWaitEvent);
    }
    if (e.pendingWaitPins > 0) {
        --e.pendingWaitPins;
    }
    e.lastUseEpoch = ++_eventSemEpoch;
    IOLockUnlock(_eventSemLock);
}

void NVAccelerator::unpinHwEventSemWait(int slot) {
    if (slot < 0 ||
        static_cast<uint32_t>(slot) >= kNVMaxHwEventSems ||
        _eventSemLock == nullptr ||
        _hwEventSems == nullptr) {
        return;
    }
    IOLockLock(_eventSemLock);
    NVHwEventSemSlot &e = _hwEventSems[slot];
    if (e.pendingWaitPins > 0) {
        --e.pendingWaitPins;
    }
    IOLockUnlock(_eventSemLock);
}

void NVAccelerator::recordHwEventSemSignal(int slot, uint64_t signalVal, int32_t stampIndex) {
    if (slot < 0 ||
        static_cast<uint32_t>(slot) >= kNVMaxHwEventSems ||
        _eventSemLock == nullptr ||
        _hwEventSems == nullptr) {
        return;
    }
    IOLockLock(_eventSemLock);
    NVHwEventSemSlot &e = _hwEventSems[slot];
    if (signalVal > e.maxSubmittedSignal) {
        e.maxSubmittedSignal = signalVal;
    }
    if (stampIndex >= 0 && static_cast<uint32_t>(stampIndex) < kNVNumStamps) {
        const uint32_t idx = static_cast<uint32_t>(stampIndex);
        e.signalStampMask[idx >> 6] |= (1ULL << (idx & 63U));
    }
    e.lastUseEpoch = ++_eventSemEpoch;
    IOLockUnlock(_eventSemLock);
}

void NVAccelerator::unblockHwEventSemsForFaultedChannel(int32_t stampIndex) {
    if (stampIndex < 0 ||
        static_cast<uint32_t>(stampIndex) >= kNVNumStamps ||
        _eventSemLock == nullptr ||
        _hwEventSems == nullptr ||
        _stampMem == nullptr) {
        return;
    }
    auto *base = static_cast<volatile uint8_t *>(getStampCpuPtr());
    if (base == nullptr) {
        return;
    }
    const uint32_t idx = static_cast<uint32_t>(stampIndex);
    const uint32_t word = idx >> 6;
    const uint64_t bit = 1ULL << (idx & 63U);
    IOLockLock(_eventSemLock);
    bool updated = false;
    for (uint32_t i = 0; i < kNVMaxHwEventSems; ++i) {
        NVHwEventSemSlot &e = _hwEventSems[i];
        if (e.traceId != 0 && (e.signalStampMask[word] & bit) != 0) {
            const uint32_t off = kNVEventSemBaseOffset + i * 16U;
            auto *hwPtr = reinterpret_cast<volatile uint64_t *>(base + off);
            if (atomicMaxStore64(hwPtr, e.maxSubmittedSignal)) {
                updated = true;
            }
            e.signalStampMask[word] &= ~bit;
        }
    }
    if (updated) {
        __asm__ __volatile__("sfence" ::: "memory");
    }
    IOLockUnlock(_eventSemLock);
}

void NVAccelerator::systemDidWake() {
    if (_rmAdapter != nullptr) {
        (void)nvrm_kpi_power_resume(_rmAdapter);
    }
    super::systemDidWake();
    handlePostResume();
}

bool NVAccelerator::configureDevice(IOPCIDevice *pci) {
    (void)pci;
    return (_rmAdapter != nullptr);
}

void NVAccelerator::teardownDevice(IOPCIDevice *pci) { (void)pci; }

IOAccelDisplayMachine *NVAccelerator::newDisplayMachine() { return NVDisplayMachine::withAccelerator(this); }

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
    if (!src->prepare()) {
        return false;
    }
    if (!dst->prepare()) {
        src->complete();
        return false;
    }

    IOAccelResource2 *srcStore = NVResource::resolveStorageResource(src);
    IOAccelResource2 *dstStore = NVResource::resolveStorageResource(dst);
    auto *srcRes = OSDynamicCast(NVResource, srcStore);
    auto *dstRes = OSDynamicCast(NVResource, dstStore);
    if (srcRes == nullptr || dstRes == nullptr) {
        dst->complete();
        src->complete();
        return false;
    }

    auto resolveActiveMem = [](NVResource *res, IOAccelMemory **outMem, NVRMMemoryHandle **outVidRm) -> bool {
        const auto *raw = reinterpret_cast<const uint8_t *>(res);
        IOAccelMemory *mem = *reinterpret_cast<IOAccelMemory *const *>(raw + 0x88U);
        if (mem == nullptr) {
            mem = *reinterpret_cast<IOAccelSysMemory *const *>(raw + 0x80U);
        }
        if (mem == nullptr) {
            return false;
        }
        NVRMMemoryHandle *vidRm = nullptr;
        if (auto *vid = OSDynamicCast(NVVidMemory, mem)) {
            vidRm = vid->retainRmMemory();
            if (vidRm == nullptr) {
                return false;
            }
        }
        *outMem = mem;
        *outVidRm = vidRm;
        return true;
    };

    IOAccelMemory *srcMem = nullptr;
    IOAccelMemory *dstMem = nullptr;
    NVRMMemoryHandle *srcVidRm = nullptr;
    NVRMMemoryHandle *dstVidRm = nullptr;
    if (!resolveActiveMem(srcRes, &srcMem, &srcVidRm) || !resolveActiveMem(dstRes, &dstMem, &dstVidRm)) {
        if (srcVidRm != nullptr) {
            nvrm_kpi_release_memory(_rmAdapter, srcVidRm);
        }
        if (dstVidRm != nullptr) {
            nvrm_kpi_release_memory(_rmAdapter, dstVidRm);
        }
        dst->complete();
        src->complete();
        return false;
    }

    IOAccelEvent waitEv {};
    IOAccelEvent tmpEv {};
    IOAccelEvent swapEv {};
    _eventMachine->initEvent(&waitEv);
    _eventMachine->initEvent(&swapEv);
    srcRes->gatherResourceEvents(&tmpEv);
    _eventMachine->mergeEvent(&tmpEv, &waitEv);
    dstRes->gatherResourceEvents(&tmpEv);
    _eventMachine->mergeEvent(&tmpEv, &waitEv);
    if (auto *srcWrap = OSDynamicCast(NVResource, src)) {
        if (srcWrap != srcRes) {
            srcWrap->gatherResourceEvents(&tmpEv);
            _eventMachine->mergeEvent(&tmpEv, &waitEv);
        }
    }
    if (auto *dstWrap = OSDynamicCast(NVResource, dst)) {
        if (dstWrap != dstRes) {
            dstWrap->gatherResourceEvents(&tmpEv);
            _eventMachine->mergeEvent(&tmpEv, &waitEv);
        }
    }

    const NVTexLinearShadowInfo *srcLs = srcRes->getLinearShadowInfo();
    const NVTexLinearShadowInfo *dstLs = dstRes->getLinearShadowInfo();
    bool ok = false;
    if (srcLs != nullptr && dstLs == nullptr) {
        const NVTexLinearLevelInfo &lv = srcLs->levels[0];
        NVPagingTexBlitDesc blit {};
        blit.linearOffsetBytes = 0;
        blit.tiledOffsetBytes = lv.tiledOffsetBytes;
        blit.linearRowPitch = (dstRes->getLinearPitch() >= static_cast<uint32_t>(lv.widthEl) * srcLs->bpp)
                                  ? dstRes->getLinearPitch()
                                  : lv.linearRowPitch;
        blit.tiledRowPitch = lv.tiledRowStrideBytes;
        blit.lineBytes = static_cast<uint32_t>(lv.widthEl) * srcLs->bpp;
        blit.heightEl = lv.heightEl;
        blit.tiledFullWidthBytes = lv.tiledRowStrideBytes;
        blit.tiledFullHeightEl = lv.heightEl;
        blit.tiledDepthEl = (lv.depthEl > 0U) ? lv.depthEl : 1U;
        blit.yLog2 = lv.yLog2;
        blit.zLog2 = lv.zLog2;
        blit.blackwellGobKind = lv.blackwellGobKind;
        blit.linearToTiled = 0U;
        ok = submitPagingCopyTexture(dstMem, srcMem, srcVidRm, &blit, 1U, false, &waitEv, &swapEv, dstVidRm);
    } else if (srcLs == nullptr && dstLs != nullptr) {
        const NVTexLinearLevelInfo &lv = dstLs->levels[0];
        NVPagingTexBlitDesc blit {};
        blit.linearOffsetBytes = 0;
        blit.tiledOffsetBytes = lv.tiledOffsetBytes;
        blit.linearRowPitch = (srcRes->getLinearPitch() >= static_cast<uint32_t>(lv.widthEl) * dstLs->bpp)
                                  ? srcRes->getLinearPitch()
                                  : lv.linearRowPitch;
        blit.tiledRowPitch = lv.tiledRowStrideBytes;
        blit.lineBytes = static_cast<uint32_t>(lv.widthEl) * dstLs->bpp;
        blit.heightEl = lv.heightEl;
        blit.tiledFullWidthBytes = lv.tiledRowStrideBytes;
        blit.tiledFullHeightEl = lv.heightEl;
        blit.tiledDepthEl = (lv.depthEl > 0U) ? lv.depthEl : 1U;
        blit.yLog2 = lv.yLog2;
        blit.zLog2 = lv.zLog2;
        blit.blackwellGobKind = lv.blackwellGobKind;
        blit.linearToTiled = 1U;
        ok = submitPagingCopyTexture(srcMem, dstMem, dstVidRm, &blit, 1U, true, &waitEv, &swapEv, srcVidRm);
    } else {
        const uint64_t srcLen = srcMem->getLength();
        const uint64_t dstLen = dstMem->getLength();
        const uint64_t copyLen = (srcLen < dstLen) ? srcLen : dstLen;
        if (copyLen > 0) {
            ok = submitPagingCopyLinear(srcMem, srcVidRm, 0, dstMem, dstVidRm, 0, copyLen, &waitEv, &swapEv);
        }
    }

    if (ok) {
        srcRes->recordPagingEventOnResource(&swapEv);
        dstRes->recordPagingEventOnResource(&swapEv);
        if (auto *srcWrap = OSDynamicCast(NVResource, src)) {
            if (srcWrap != srcRes)
                srcWrap->recordPagingEventOnResource(&swapEv);
        }
        if (auto *dstWrap = OSDynamicCast(NVResource, dst)) {
            if (dstWrap != dstRes)
                dstWrap->recordPagingEventOnResource(&swapEv);
        }
        if (ev != nullptr) {
            _eventMachine->mergeEvent(&swapEv, ev);
        }
        dst->dirtyLevel(0U, 0U);
        dstRes->markGpuVidWrite();
    }

    if (srcVidRm != nullptr) {
        nvrm_kpi_release_memory(_rmAdapter, srcVidRm);
    }
    if (dstVidRm != nullptr) {
        nvrm_kpi_release_memory(_rmAdapter, dstVidRm);
    }
    dst->complete();
    src->complete();
    return ok;
}

IODMACommand *NVAccelerator::createIODMACommand() {
    IOMapper *mapper = (_pciDevice != nullptr) ? IOMapper::copyMapperForDevice(_pciDevice) : nullptr;
    IODMACommand *cmd =
        IODMACommand::withSpecification(kIODMACommandOutputHost64, 47, 0, IODMACommand::kMapped, 0, 4096, mapper);
    OSSafeReleaseNULL(mapper);
    return cmd;
}
