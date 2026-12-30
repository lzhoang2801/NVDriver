//
// NVSharedUserClient.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <string.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>

#include "NVGeForce/NVSharedUserClient.hpp"
#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVDisplayAndMemory.hpp"

OSDefineMetaClassAndStructors(NVSharedUserClient, super);

static constexpr size_t kAccelSharedUcSharedOff = 0x100U;
static constexpr size_t kAccelSharedGpuTaskOff = 0x88U;

static inline IOAccelShared2 *accelSharedUcShared(const IOAccelSharedUserClient2 *uc) {
    return accelField<IOAccelShared2 *>(uc, kAccelSharedUcSharedOff);
}

static inline IOAccelTask *accelSharedGpuTask(const IOAccelShared2 *shared) {
    return accelField<IOAccelTask *>(shared, kAccelSharedGpuTaskOff);
}

NVSharedUserClient *NVSharedUserClient::withAccelerator(NVAccelerator *accel) {
    if (!accel) {
        return nullptr;
    }
    auto *uc = OSTypeAlloc(NVSharedUserClient);
    if (!uc) {
        return nullptr;
    }
    uc->_accel = accel;
    return uc;
}

bool NVSharedUserClient::start(IOService *provider) {
    if (!super::start(provider)) {
        return false;
    }
    if (!_accel) {
        _accel = OSDynamicCast(NVAccelerator, provider);
    }
    if (!_vmLock) {
        _vmLock = IOLockAlloc();
        if (!_vmLock) {
            super::stop(provider);
            return false;
        }
    }
    __atomic_store_n(&_active, 1U, __ATOMIC_RELEASE);
    return true;
}

bool NVSharedUserClient::ensureClientBoundLocked() {
    if (__atomic_load_n(&_active, __ATOMIC_ACQUIRE) == 0U || !_accel) {
        return false;
    }
    if (!_nvShared) {
        _nvShared = OSDynamicCast(NVShared, accelSharedUcShared(this));
        if (_nvShared)
            _nvShared->retain();
    }
    if (_nvShared && !_nvTask) {
        _nvTask = OSDynamicCast(NVTask, accelSharedGpuTask(_nvShared));
        if (_nvTask)
            _nvTask->retain();
    }
    return (_nvShared != nullptr && _nvTask != nullptr && _nvTask->getRmVASpace() != nullptr);
}

NVSharedUserClient::VaNode *NVSharedUserClient::findVaNodeLocked(uint32_t handleId) {
    const uint32_t bucket = handleId & (kVaBuckets - 1U);
    for (VaNode *cur = _vaBuckets[bucket]; cur; cur = cur->next) {
        if (cur->handleId == handleId) {
            return cur;
        }
    }
    return nullptr;
}

NVSharedUserClient::VaNode *NVSharedUserClient::removeVaNodeLocked(uint32_t handleId) {
    const uint32_t bucket = handleId & (kVaBuckets - 1U);
    VaNode **pp = &_vaBuckets[bucket];
    while (*pp) {
        if ((*pp)->handleId == handleId) {
            VaNode *found = *pp;
            *pp = found->next;
            found->next = nullptr;
            if (_vaCount > 0) {
                --_vaCount;
            }
            return found;
        }
        pp = &(*pp)->next;
    }
    return nullptr;
}

void NVSharedUserClient::sharedStop() {
    // sharedStop() runs under IOAcceleratorFamily2's acceleratorLock; never touch _vmLock here.
    __atomic_store_n(&_active, 0U, __ATOMIC_RELEASE);
    super::sharedStop();
}

IOReturn NVSharedUserClient::clientClose(void) {
    __atomic_store_n(&_active, 0U, __ATOMIC_RELEASE);
    return super::clientClose();
}

void NVSharedUserClient::stop(IOService *provider) {
    __atomic_store_n(&_active, 0U, __ATOMIC_RELEASE);
    super::stop(provider);
}

void NVSharedUserClient::free() {
    if (_nvTask) {
        for (auto *head : _vaBuckets) {
            if (head)
                _nvTask->retireNvkRanges(head);
        }
    }
    OSSafeReleaseNULL(_nvShared);
    OSSafeReleaseNULL(_nvTask);
    if (_vmLock) {
        IOLockFree(_vmLock);
        _vmLock = nullptr;
    }
    _accel = nullptr;
    super::free();
}

IOReturn NVSharedUserClient::handleGetDeviceInfo(IOExternalMethodArguments *args) {
    if (!args || !args->structureOutput || args->structureOutputSize < sizeof(NVKernelDeviceInfoOut)) {
        return kIOReturnBadArgument;
    }
    const NVRMGpuInfo &gi = _accel->getGpuInfo();
    NVKernelDeviceInfoOut out {};
    out.abiVersion = NV_KERNEL_DARWIN_ABI_VERSION;
    out.kpiVersion = gi.kpiVersion;
    out.gpuIndex = gi.gpuIndex;
    out.gpuId = gi.gpuId;
    out.pciVendorId = gi.pciVendorId;
    out.pciDeviceId = gi.pciDeviceId;
    out.pciSubVendorId = gi.pciSubVendorId;
    out.pciSubDeviceId = gi.pciSubDeviceId;
    out.pciDomain = gi.pciDomain;
    out.pciBus = gi.pciBus;
    out.pciDevice = gi.pciDevice;
    out.pciFunction = gi.pciFunction;
    out.pciRevisionId = 0;
    out.pmcBoot0 = gi.pmcBoot0;
    out.arch = static_cast<uint32_t>(gi.arch);
    out.chipset = gi.chipset;
    out.smVersion = gi.smVersion;
    out.extendedBaseSupported = gi.extendedBaseSupported;
    out.compressionSupported = gi.compressionSupported;
    out.asyncComputeSupported = gi.asyncComputeSupported;
    out.nvdecEngineCount = gi.nvdecEngineCount;
    out.nvencEngineCount = gi.nvencEngineCount;
    out.gpcCount = gi.gpcCount;
    out.tpcCount = gi.tpcCount;
    out.rtCoreCount = gi.rtCoreCount;
    out.rtCoreCountValid = gi.rtCoreCountValid;
    out.clsGpfifo = gi.classes.clsGpfifo;
    out.clsEng3D = gi.classes.clsEng3D;
    out.clsCompute = gi.classes.clsCompute;
    out.clsCopy = gi.classes.clsCopy;
    out.clsEng2D = gi.classes.clsEng2D;
    out.clsM2mf = gi.classes.clsM2mf;
    out.clsNvdec = gi.classes.clsNvdec;
    out.clsNvenc = gi.classes.clsNvenc;
    out.vramSizeBytes = gi.vramSizeBytes;
    out.bar1LengthBytes = gi.bar1Length;
    out.bar1WcBudgetBytes = gi.bar1WcBudgetBytes;
    out.vaStart = NVTask::kNvkVaStart;
    out.vaEnd = NVTask::kNvkVaEnd;
    out.replayVaStart = NVTask::kNvkReplayVaStart;
    out.replayVaEnd = NVTask::kNvkReplayVaEnd;
    out.zcullWidthAlignPixels = gi.zcull.widthAlignPixels;
    out.zcullHeightAlignPixels = gi.zcull.heightAlignPixels;
    out.zcullPixelSquaresByAliquots = gi.zcull.pixelSquaresByAliquots;
    out.zcullAliquotTotal = gi.zcull.aliquotTotal;
    out.zcullRegionByteMultiplier = gi.zcull.zcullRegionByteMultiplier;
    out.zcullRegionHeaderSize = gi.zcull.zcullRegionHeaderSize;
    out.zcullSubregionHeaderSize = gi.zcull.zcullSubregionHeaderSize;
    out.zcullSubregionCount = gi.zcull.subregionCount;
    out.zcullSubregionWidthAlignPixels = gi.zcull.subregionWidthAlignPixels;
    out.zcullSubregionHeightAlignPixels = gi.zcull.subregionHeightAlignPixels;
    memcpy(out.chipName, gi.chipName, sizeof(out.chipName));
    out.chipName[sizeof(out.chipName) - 1] = '\0';

    memcpy(args->structureOutput, &out, sizeof(out));
    args->structureOutputSize = sizeof(out);
    return kIOReturnSuccess;
}

IOReturn NVSharedUserClient::handleVaReserve(IOExternalMethodArguments *args) {
    if (!args ||
        !args->structureInput ||
        args->structureInputSize < sizeof(NVKernelVaReserveIn) ||
        !args->structureOutput ||
        args->structureOutputSize < sizeof(NVKernelVaReserveOut)) {
        return kIOReturnBadArgument;
    }
    NVKernelVaReserveIn in {};
    memcpy(&in, args->structureInput, sizeof(in));

    const bool isReplay = (in.flags & NV_KABI_VA_FLAG_REPLAY) != 0;
    const bool isFixed = (in.flags & NV_KABI_VA_FLAG_FIXED) != 0;
    const uint32_t page = in.flags & (NV_KABI_VA_FLAG_PAGE_4KB | NV_KABI_VA_FLAG_PAGE_BIG | NV_KABI_VA_FLAG_PAGE_HUGE);
    if ((isFixed && !isReplay) ||
        isFixed != (in.fixedGpuVa != 0) ||
        ((in.flags & NV_KABI_VA_FLAG_GART) && page != NV_KABI_VA_FLAG_PAGE_4KB))
        return kIOReturnBadArgument;

    uint32_t rmFlags = NVRM_VA_FLAG_FIXED;
    if (in.flags & NV_KABI_VA_FLAG_SPARSE)
        rmFlags |= NVRM_VA_FLAG_SPARSE;
    uint64_t pageBytes;
    switch (page) {
    case NV_KABI_VA_FLAG_PAGE_4KB:
        pageBytes = NV_KABI_PAGE_SMALL_BYTES;
        rmFlags |= NVRM_VA_FLAG_PAGE_4KB;
        break;
    case NV_KABI_VA_FLAG_PAGE_BIG:
        pageBytes = NV_KABI_PAGE_BIG_BYTES;
        rmFlags |= NVRM_VA_FLAG_PAGE_BIG;
        break;
    case NV_KABI_VA_FLAG_PAGE_HUGE:
        pageBytes = NV_KABI_PAGE_HUGE_BYTES;
        rmFlags |= NVRM_VA_FLAG_PAGE_HUGE;
        break;
    default:
        return kIOReturnBadArgument;
    }
    const uint64_t align = in.alignBytes;
    if (!in.sizeBytes || (in.sizeBytes & (pageBytes - 1)) || align < pageBytes || (align & (align - 1)))
        return kIOReturnBadArgument;
    if (_vaCount >= kMaxVaCount)
        return kIOReturnNoResources;

    NVRMOpenAdapter *adapter = _accel->getRmAdapter();
    NVRMVASpaceHandle *vas = _nvTask->getRmVASpace();
    if (!adapter || !vas) {
        return kIOReturnNotReady;
    }

    auto *node = static_cast<VaNode *>(IOMallocZero(sizeof(VaNode)));
    if (!node) {
        return kIOReturnNoMemory;
    }

    uint64_t gpuVa = 0;
    const IOReturn allocRc = _nvTask->allocNvkVaRange(in.fixedGpuVa, in.sizeBytes, align, isReplay, isFixed, &gpuVa);
    if (allocRc != kIOReturnSuccess || gpuVa == 0) {
        IOFree(node, sizeof(VaNode));
        return allocRc != kIOReturnSuccess ? allocRc : kIOReturnIOError;
    }

    uint64_t reservedVa = 0;
    NVRMVaRangeHandle *rmRange = nullptr;
    const IOReturn rmRc =
        nvrm_kpi_vaspace_reserve_va(adapter, vas, gpuVa, in.sizeBytes, align, rmFlags, &reservedVa, &rmRange);
    if (rmRc != kIOReturnSuccess || !rmRange || reservedVa != gpuVa) {
        if (!rmRange || nvrm_kpi_vaspace_free_va(adapter, vas, rmRange) == kIOReturnSuccess)
            _nvTask->freeNvkVaRange(gpuVa, in.sizeBytes, isReplay);
        IOFree(node, sizeof(VaNode));
        return (rmRc != kIOReturnSuccess) ? rmRc : kIOReturnIOError;
    }

    uint32_t handleId;
    do {
        handleId = _nextVaHandleId++;
    } while (!handleId || findVaNodeLocked(handleId));
    const uint32_t bucket = handleId & (kVaBuckets - 1U);
    node->next = _vaBuckets[bucket];
    node->handleId = handleId;
    node->flags = in.flags;
    node->gpuVa = gpuVa;
    node->sizeBytes = in.sizeBytes;
    node->rmRange = rmRange;
    _vaBuckets[bucket] = node;
    ++_vaCount;

    NVKernelVaReserveOut out {};
    out.gpuVa = gpuVa;
    out.sizeBytes = in.sizeBytes;
    out.vaHandleId = handleId;
    memcpy(args->structureOutput, &out, sizeof(out));
    args->structureOutputSize = sizeof(out);
    return kIOReturnSuccess;
}

IOReturn NVSharedUserClient::handleVaFree(IOExternalMethodArguments *args) {
    if (!args || !args->structureInput || args->structureInputSize < sizeof(NVKernelVaFreeIn)) {
        return kIOReturnBadArgument;
    }
    NVKernelVaFreeIn in {};
    memcpy(&in, args->structureInput, sizeof(in));

    VaNode *node = removeVaNodeLocked(in.vaHandleId);
    if (!node) {
        return kIOReturnNotFound;
    }

    NVRMOpenAdapter *adapter = _accel->getRmAdapter();
    NVRMVASpaceHandle *vas = _nvTask->getRmVASpace();
    const IOReturn rc = nvrm_kpi_vaspace_free_va(adapter, vas, node->rmRange);
    if (rc == kIOReturnSuccess)
        _nvTask->freeNvkVaRange(node->gpuVa, node->sizeBytes, (node->flags & NV_KABI_VA_FLAG_REPLAY) != 0);
    IOFree(node, sizeof(VaNode));
    return rc;
}

IOReturn NVSharedUserClient::handleVaBind(IOExternalMethodArguments *args) {
    if (!args || !args->structureInput || args->structureInputSize < sizeof(NVKernelVaBindIn)) {
        return kIOReturnBadArgument;
    }
    NVKernelVaBindIn in {};
    memcpy(&in, args->structureInput, sizeof(in));

    VaNode *va = findVaNodeLocked(in.vaHandleId);
    if (!va || !va->rmRange) {
        return kIOReturnNotFound;
    }
    if (in.rangeBytes == 0 ||
        (in.vaOffsetBytes & 4095ULL) != 0 ||
        (in.memOffsetBytes & 4095ULL) != 0 ||
        (in.rangeBytes & 4095ULL) != 0 ||
        in.vaOffsetBytes > va->sizeBytes ||
        in.rangeBytes > va->sizeBytes - in.vaOffsetBytes) {
        return kIOReturnBadArgument;
    }

    NVRMMemoryHandle *rmMem = nullptr;
    uint64_t subOffset = 0;
    uint64_t logicalSize = 0;
    bool isVid = false;
    if (!_nvShared->lookupNvkResource(in.resourceId, rmMem, subOffset, logicalSize, isVid)) {
        return kIOReturnNotFound;
    }
    if (in.memOffsetBytes > logicalSize || in.rangeBytes > logicalSize - in.memOffsetBytes) {
        nvrm_kpi_release_memory(_accel->getRmAdapter(), rmMem);
        return kIOReturnBadArgument;
    }

    uint32_t rmMapFlags = 0;
    if (in.flags & NV_KABI_BIND_FLAG_READ_ONLY) {
        rmMapFlags |= NVRM_MAP_EX_FLAG_READ_ONLY;
    }
    if (in.flags & NV_KABI_BIND_FLAG_PTE_KIND_OVERRIDE) {
        rmMapFlags |= NVRM_MAP_EX_FLAG_PTE_KIND_OVERRIDE;
    }
    if (!isVid || (in.flags & NV_KABI_BIND_FLAG_PAGE_4KB)) {
        rmMapFlags |= NVRM_MAP_EX_FLAG_PAGE_4KB;
    } else if (in.flags & NV_KABI_BIND_FLAG_PAGE_HUGE) {
        rmMapFlags |= NVRM_MAP_EX_FLAG_PAGE_HUGE;
    } else if (in.flags & NV_KABI_BIND_FLAG_PAGE_BIG) {
        rmMapFlags |= NVRM_MAP_EX_FLAG_PAGE_BIG;
    }

    const uint64_t targetVa = va->gpuVa + in.vaOffsetBytes;
    uint64_t mappedVa = 0;
    const IOReturn mapRc = nvrm_kpi_map_gpu_va_ex(_accel->getRmAdapter(),
                                                  _nvTask->getRmVASpace(),
                                                  va->rmRange,
                                                  rmMem,
                                                  targetVa,
                                                  subOffset + in.memOffsetBytes,
                                                  in.rangeBytes,
                                                  rmMapFlags,
                                                  in.pteKind,
                                                  &mappedVa);
    nvrm_kpi_release_memory(_accel->getRmAdapter(), rmMem);
    if (mapRc != kIOReturnSuccess || mappedVa != targetVa) {
        return (mapRc != kIOReturnSuccess) ? mapRc : kIOReturnIOError;
    }
    return kIOReturnSuccess;
}

IOReturn NVSharedUserClient::handleVaUnbind(IOExternalMethodArguments *args) {
    if (!args || !args->structureInput || args->structureInputSize < sizeof(NVKernelVaUnbindIn)) {
        return kIOReturnBadArgument;
    }
    NVKernelVaUnbindIn in {};
    memcpy(&in, args->structureInput, sizeof(in));

    VaNode *va = findVaNodeLocked(in.vaHandleId);
    if (!va || !va->rmRange) {
        return kIOReturnNotFound;
    }
    if (in.rangeBytes == 0 ||
        (in.vaOffsetBytes & 4095ULL) != 0 ||
        (in.rangeBytes & 4095ULL) != 0 ||
        in.vaOffsetBytes > va->sizeBytes ||
        in.rangeBytes > va->sizeBytes - in.vaOffsetBytes) {
        return kIOReturnBadArgument;
    }

    const uint64_t targetVa = va->gpuVa + in.vaOffsetBytes;
    return nvrm_kpi_unmap_gpu_va_range(
        _accel->getRmAdapter(), _nvTask->getRmVASpace(), va->rmRange, targetVa, in.rangeBytes);
}

IOReturn NVSharedUserClient::handleReadPtimer(IOExternalMethodArguments *args) {
    if (!args || !args->structureOutput || args->structureOutputSize < sizeof(NVKernelReadPtimerOut)) {
        return kIOReturnBadArgument;
    }
    uint64_t gpuNs = 0;
    const IOReturn rc = nvrm_kpi_read_ptimer(_accel->getRmAdapter(), &gpuNs);
    if (rc != kIOReturnSuccess) {
        return rc;
    }
    NVKernelReadPtimerOut out {gpuNs};
    memcpy(args->structureOutput, &out, sizeof(out));
    args->structureOutputSize = sizeof(out);
    return kIOReturnSuccess;
}

IOReturn NVSharedUserClient::externalMethod(uint32_t selector,
                                            IOExternalMethodArguments *arguments,
                                            IOExternalMethodDispatch *dispatch,
                                            OSObject *target,
                                            void *reference) {
    if (selector < kNVSharedExtMethodBase) {
        return super::externalMethod(selector, arguments, dispatch, target, reference);
    }
    if (!_accel || !_vmLock) {
        return kIOReturnNotReady;
    }
    NVAccelerator::GpuUse use(_accel);
    if (!use) {
        return kIOReturnNotReady;
    }

    IOReturn rc = kIOReturnNotReady;
    if (__atomic_load_n(&_active, __ATOMIC_ACQUIRE) != 0U) {
        if (selector == kNVSharedSelGetDeviceInfo) {
            rc = handleGetDeviceInfo(arguments);
        } else if (selector == kNVSharedSelReadPtimer) {
            rc = handleReadPtimer(arguments);
        } else {
            NVScopedLock guard(_vmLock);
            if (ensureClientBoundLocked()) {
                switch (selector) {
                case kNVSharedSelVaReserve:
                    rc = handleVaReserve(arguments);
                    break;
                case kNVSharedSelVaFree:
                    rc = handleVaFree(arguments);
                    break;
                case kNVSharedSelVaBind:
                    rc = handleVaBind(arguments);
                    break;
                case kNVSharedSelVaUnbind:
                    rc = handleVaUnbind(arguments);
                    break;
                default:
                    rc = kIOReturnUnsupported;
                    break;
                }
            }
        }
    }

    return rc;
}
