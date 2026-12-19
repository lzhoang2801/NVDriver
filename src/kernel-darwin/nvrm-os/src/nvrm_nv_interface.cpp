//
// nvrm_nv_interface.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <string.h>

#include <libkern/libkern.h>
#include <libkern/OSAtomic.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IODMACommand.h>
#include <IOKit/IOMapper.h>
#include <IOKit/IOPlatformExpert.h>
#include <IOKit/IOService.h>
#include <IOKit/IOTimerEventSource.h>
#include <IOKit/acpi/IOACPIPlatformDevice.h>
#include <libkern/c++/OSArray.h>
#include <libkern/c++/OSData.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>
#include <kern/clock.h>
#include <kern/thread.h>
#include <kern/thread_call.h>
#include <machine/machine_routines.h>
#include <pexpert/pexpert.h>

#include "NVRMOpen/NVRMOpenInternal.hpp"

extern "C" {
#include <os-interface.h>
#include <nv-reg.h>
#include <nvlink_os.h>
#include <nbci.h>
#include <../interface/acpidsmguids.h>
}

struct nv_nano_timer {
    nv_state_t *nv;
    void *pTmrEvent;
    thread_call_t call;
    IOSimpleLock *lock;
    uint32_t refs;
    uint32_t running;
    thread_t runner;
    bool canceled;
    bool destroyed;
};

static void destroyNanoTimerObj(nv_nano_timer *timer, bool canSleep) {
    if (timer == nullptr) {
        return;
    }
    if (timer->call != nullptr) {
        boolean_t freed = thread_call_free(timer->call);
        if (!freed && canSleep) {
            for (uint32_t i = 0; i < 100U && !freed; ++i) {
                IOSleep(1);
                freed = thread_call_free(timer->call);
            }
        }
        if (!freed) {
            NVRM_LOG("nv_nano_timer: thread_call_free busy; leaving call intact");
        }
    }
    if (timer->lock != nullptr) {
        IOSimpleLockFree(timer->lock);
    }
    IOFree(timer, sizeof(nv_nano_timer_t));
}

static void nvrmNanoTimerTrampoline(thread_call_param_t p0, thread_call_param_t p1) {
    (void)p1;
    auto *timer = static_cast<nv_nano_timer *>(p0);
    if (timer == nullptr || timer->lock == nullptr) {
        return;
    }
    bool run = false;
    nv_state_t *nv = nullptr;
    void *ev = nullptr;
    {
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(timer->lock);
        if (!timer->destroyed && !timer->canceled && timer->nv != nullptr && timer->pTmrEvent != nullptr) {
            run = true;
            nv = timer->nv;
            ev = timer->pTmrEvent;
            ++timer->running;
            timer->runner = current_thread();
        }
        IOSimpleLockUnlockEnableInterrupt(timer->lock, s);
    }
    if (run) {
        rm_run_nano_timer_callback(nullptr, nv, ev);
    }
    bool freeNow = false;
    {
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(timer->lock);
        if (run && timer->running > 0U) {
            --timer->running;
            if (timer->running == 0U) {
                timer->runner = nullptr;
            }
        }
        if (timer->refs > 0U) {
            --timer->refs;
        }
        freeNow = (timer->refs == 0U);
        IOSimpleLockUnlockEnableInterrupt(timer->lock, s);
    }
    if (freeNow) {
        destroyNanoTimerObj(timer, false);
    }
}

extern "C" {

NvU32 NV_API_CALL nv_get_dev_minor(nv_state_t *nv) {
    if (nv == nullptr || nv->os_state == nullptr) {
        return 0;
    }
    auto *adapter = static_cast<NVRMOpenAdapter *>(nv->os_state);
    return adapter->info.gpuIndex;
}

nv_state_t *NV_API_CALL nv_get_adapter_state(NvU32 domain, NvU8 bus, NvU8 slot) {
    NVRMOpenAdapter *adapter = NVRMOpenRegistry::findByBDF(domain, bus, slot, 0);
    return (adapter != nullptr) ? &adapter->nv : nullptr;
}

nv_state_t *NV_API_CALL nv_get_ctl_state(void) { return NVRMOpenRegistry::getControlState(); }

void NV_API_CALL nv_set_dma_address_size(nv_state_t *nv, NvU32 phys_addr_bits) {
    if (nv == nullptr) {
        return;
    }
    if (phys_addr_bits >= 64) {
        nv->dma_mask = ~0ULL;
    } else if (phys_addr_bits > 0) {
        nv->dma_mask = (1ULL << phys_addr_bits) - 1ULL;
    }
}

static uint8_t dmaAddressBitsFromMask(uint64_t mask) {
    uint8_t bits = 0;
    while (mask != 0) {
        bits++;
        mask >>= 1;
    }
    if (bits < 32) {
        return 32;
    }
    return (bits > 64) ? 64 : bits;
}

NV_STATUS NV_API_CALL nv_alloc_pages(nv_state_t *nv,
                                     NvU32 page_count,
                                     NvU64 page_size,
                                     NvBool contiguous,
                                     NvU32 cache_type,
                                     NvBool zeroed,
                                     NvBool unencrypted,
                                     NvS32 node_id,
                                     NvU64 *pte_array,
                                     void **priv_data) {
    (void)unencrypted;
    (void)node_id;
    // nv may be NULL for client-associated system memory allocations.
    if (page_count == 0 || page_size == 0 || pte_array == nullptr || priv_data == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    if (ml_at_interrupt_context()) {
        return NV_ERR_INVALID_STATE;
    }

    // OGKM passes page_count in os_page_size (4 KiB) units; page_size is the requested compound granularity.
    const uint64_t totalBytes = static_cast<uint64_t>(page_count) * os_page_size;
    if (totalBytes / os_page_size != page_count) {
        return NV_ERR_INVALID_ARGUMENT;
    }

    // Discontiguous huge/big page requests fall back to RM_PAGE_SIZE (4 KiB) on NV_ERR_NO_MEMORY.
    if (!contiguous && page_size > os_page_size) {
        return NV_ERR_NO_MEMORY;
    }

    IOOptionBits options = kIODirectionInOut | kIOMemoryKernelUserShared;
    if (contiguous) {
        options |= kIOMemoryPhysicallyContiguous;
    }
    if (cache_type == NV_MEMORY_WRITECOMBINED) {
        options |= kIOMapWriteCombineCache;
    } else if (cache_type == NV_MEMORY_UNCACHED) {
        options |= kIOMapInhibitCache;
    } else {
        options |= kIOMapCopybackCache;
    }

    const bool forceDma32 = (nv != nullptr && nv->force_dma32_alloc != NV_FALSE);
    const uint64_t rawMask = forceDma32                             ? 0x00000000FFFFFFFFULL
                             : (nv != nullptr && nv->dma_mask != 0) ? nv->dma_mask
                                                                    : 0x0000FFFFFFFFFFFFULL;
    const uint64_t alignMask =
        (contiguous && page_size > os_page_size && (page_size & (page_size - 1ULL)) == 0 && page_size <= totalBytes)
            ? ~(page_size - 1ULL)
            : ~(os_page_size - 1ULL);
    const uint64_t physMask = rawMask & alignMask;

    IOBufferMemoryDescriptor *bmd = nullptr;
    if (!contiguous && !forceDma32 && rawMask >= 0x00007FFFFFFFFFFFULL) {
        bmd = IOBufferMemoryDescriptor::inTaskWithOptions(
            kernel_task, options, static_cast<vm_size_t>(totalBytes), static_cast<vm_offset_t>(os_page_size));
    } else {
        bmd = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(kernel_task, options, totalBytes, physMask);
    }
    if (bmd == nullptr) {
        return NV_ERR_NO_MEMORY;
    }

    if (bmd->prepare(kIODirectionInOut) != kIOReturnSuccess) {
        bmd->release();
        return NV_ERR_NO_MEMORY;
    }

    void *kaddr = bmd->getBytesNoCopy();
    if (zeroed && kaddr != nullptr) {
        memset(kaddr, 0, static_cast<size_t>(totalBytes));
    }
    if (kaddr != nullptr && (cache_type == NV_MEMORY_UNCACHED || cache_type == NV_MEMORY_WRITECOMBINED)) {
        auto *p = static_cast<uint8_t *>(kaddr);
        for (uint64_t off = 0; off < totalBytes; off += 64ULL) {
            __asm__ __volatile__("clflush (%0)" : : "r"(p + off) : "memory");
        }
        __asm__ __volatile__("mfence" ::: "memory");
    }

    const uint8_t addrBits = forceDma32 ? 32 : dmaAddressBitsFromMask(rawMask);
    const uint64_t maxSegSize = contiguous ? totalBytes : os_page_size;
    const UInt32 dmaAlign = static_cast<UInt32>(os_page_size);

    IOMapper *mapper = nullptr;
    if (nv != nullptr && nv->os_state != nullptr) {
        auto *adapter = static_cast<NVRMOpenAdapter *>(nv->os_state);
        if (adapter->pciDevice != nullptr) {
            mapper = IOMapper::copyMapperForDevice(adapter->pciDevice);
        }
    }

    IODMACommand *dmaCmd = IODMACommand::withSpecification(
        kIODMACommandOutputHost64, addrBits, maxSegSize, IODMACommand::kMapped, 0, dmaAlign, mapper);
    OSSafeReleaseNULL(mapper);
    if (dmaCmd == nullptr) {
        bmd->complete(kIODirectionInOut);
        bmd->release();
        return NV_ERR_NO_MEMORY;
    }

    if (dmaCmd->setMemoryDescriptor(bmd, true) != kIOReturnSuccess) {
        dmaCmd->release();
        bmd->complete(kIODirectionInOut);
        bmd->release();
        return NV_ERR_OPERATING_SYSTEM;
    }

    auto *alloc = static_cast<NVRMDmaAllocation *>(IOMalloc(sizeof(NVRMDmaAllocation)));
    if (alloc == nullptr) {
        dmaCmd->clearMemoryDescriptor(true);
        dmaCmd->release();
        bmd->complete(kIODirectionInOut);
        bmd->release();
        return NV_ERR_NO_MEMORY;
    }
    memset(alloc, 0, sizeof(*alloc));

    const uint32_t outCount = contiguous ? 1U : page_count;
    alloc->dmaAddrs = static_cast<uint64_t *>(IOMalloc(sizeof(uint64_t) * outCount));
    if (alloc->dmaAddrs == nullptr) {
        IOFree(alloc, sizeof(NVRMDmaAllocation));
        dmaCmd->clearMemoryDescriptor(true);
        dmaCmd->release();
        bmd->complete(kIODirectionInOut);
        bmd->release();
        return NV_ERR_NO_MEMORY;
    }

    UInt64 offset = 0;
    const uint64_t expectedSegLen = contiguous ? totalBytes : os_page_size;
    for (uint32_t i = 0; i < outCount; ++i) {
        IODMACommand::Segment64 seg {};
        UInt32 numSegs = 1;
        const IOReturn rc = dmaCmd->gen64IOVMSegments(&offset, &seg, &numSegs);
        if (rc != kIOReturnSuccess || numSegs == 0 || seg.fLength != expectedSegLen) {
            IOFree(alloc->dmaAddrs, sizeof(uint64_t) * outCount);
            IOFree(alloc, sizeof(NVRMDmaAllocation));
            dmaCmd->clearMemoryDescriptor(true);
            dmaCmd->release();
            bmd->complete(kIODirectionInOut);
            bmd->release();
            return NV_ERR_OPERATING_SYSTEM;
        }
        alloc->dmaAddrs[i] = seg.fIOVMAddr;
        pte_array[i] = seg.fIOVMAddr;
    }

    alloc->memDesc = bmd;
    alloc->dmaCmd = dmaCmd;
    alloc->kernelAddr = kaddr;
    alloc->pageCount = outCount;
    alloc->cacheMode = cache_type;
    alloc->contiguous = (contiguous != NV_FALSE);
    alloc->mappedToDevice = true;
    alloc->refCount = 1;

    *priv_data = alloc;
    return NV_OK;
}

NV_STATUS NV_API_CALL
nv_free_pages(nv_state_t *nv, NvU32 page_count, NvBool contiguous, NvU32 cache_type, void *priv_data) {
    (void)nv;
    (void)page_count;
    (void)contiguous;
    (void)cache_type;
    auto *alloc = static_cast<NVRMDmaAllocation *>(priv_data);
    if (alloc == nullptr) {
        return NV_OK;
    }
    if (OSDecrementAtomic(&alloc->refCount) > 1) {
        return NV_OK;
    }
    if (alloc->dmaCmd != nullptr) {
        alloc->dmaCmd->clearMemoryDescriptor(true);
        alloc->dmaCmd->release();
    }
    if (alloc->memDesc != nullptr) {
        alloc->memDesc->complete(kIODirectionInOut);
        alloc->memDesc->release();
    }
    if (alloc->dmaAddrs != nullptr && alloc->pageCount > 0) {
        IOFree(alloc->dmaAddrs, sizeof(uint64_t) * alloc->pageCount);
    }
    IOFree(alloc, sizeof(NVRMDmaAllocation));
    return NV_OK;
}

void NV_API_CALL nv_inc_alloc_refcount(void *priv_data) {
    auto *alloc = static_cast<NVRMDmaAllocation *>(priv_data);
    if (alloc != nullptr) {
        OSIncrementAtomic(&alloc->refCount);
    }
}

void NV_API_CALL nv_dec_alloc_refcount(nv_state_t *nv, void *priv_data) {
    auto *alloc = static_cast<NVRMDmaAllocation *>(priv_data);
    if (alloc != nullptr) {
        nv_free_pages(nv, alloc->pageCount, alloc->contiguous ? NV_TRUE : NV_FALSE, alloc->cacheMode, priv_data);
    }
}

void *NV_API_CALL nv_alloc_kernel_mapping(
    nv_state_t *nv, void *pAllocPrivate, NvU64 pageIndex, NvU32 pageOffset, NvU64 size, void **pPrivate) {
    (void)nv;
    (void)size;
    auto *alloc = static_cast<NVRMDmaAllocation *>(pAllocPrivate);
    if (alloc == nullptr || alloc->kernelAddr == nullptr) {
        return nullptr;
    }
    if (pPrivate != nullptr) {
        *pPrivate = alloc;
    }
    return static_cast<uint8_t *>(alloc->kernelAddr) + (pageIndex << os_page_shift) + pageOffset;
}

void NV_API_CALL nv_free_kernel_mapping(nv_state_t *nv, void *pAllocPrivate, void *address, void *pPrivate) {
    (void)nv;
    (void)pAllocPrivate;
    (void)address;
    (void)pPrivate;
}

NV_STATUS NV_API_CALL nv_alloc_user_mapping(nv_state_t *nv,
                                            void *pAllocPrivate,
                                            NvU64 pageIndex,
                                            NvU32 pageOffset,
                                            NvU64 size,
                                            NvU32 protect,
                                            NvU64 *pUserAddress,
                                            void **ppPrivate) {
    (void)nv;
    (void)pAllocPrivate;
    (void)pageIndex;
    (void)pageOffset;
    (void)size;
    (void)protect;
    (void)pUserAddress;
    (void)ppPrivate;
    return NV_ERR_NOT_SUPPORTED;
}

void NV_API_CALL nv_free_user_mapping(nv_state_t *nv, void *pAllocPrivate, NvU64 userAddress, void *pPrivate) {
    (void)nv;
    (void)pAllocPrivate;
    (void)userAddress;
    (void)pPrivate;
}

NV_STATUS NV_API_CALL nv_dma_map_alloc(
    nv_dma_device_t *dma_dev, NvU64 page_count, NvU64 *va_array, NvBool contig, NvBool b_user_pages, void **priv) {
    (void)dma_dev;
    (void)page_count;
    (void)va_array;
    (void)contig;
    (void)b_user_pages;
    (void)priv;
    // DMA addresses are already IOMMU-mapped by IODMACommand in nv_alloc_pages().
    return NV_OK;
}

NV_STATUS NV_API_CALL nv_dma_unmap_alloc(nv_dma_device_t *dma_dev, NvU64 page_count, NvU64 *va_array, void **priv) {
    (void)dma_dev;
    (void)page_count;
    (void)va_array;
    (void)priv;
    return NV_OK;
}

NvBool NV_API_CALL nv_requires_dma_remap(nv_state_t *nv) {
    (void)nv;
    return NV_FALSE;
}

NvBool NV_API_CALL nv_is_rm_firmware_active(nv_state_t *nv) {
    (void)nv;
    return NV_TRUE;
}

NvS32 NV_API_CALL nv_start_rc_timer(nv_state_t *nv) {
    if (nv == nullptr || nv->os_state == nullptr) {
        return -1;
    }
    auto *adapter = static_cast<NVRMOpenAdapter *>(nv->os_state);
    if (adapter->rcTimer != nullptr) {
        nv->rc_timer_enabled = 1;
        adapter->rcTimer->setTimeoutMS(1000);
    }
    return 0;
}

NvS32 NV_API_CALL nv_stop_rc_timer(nv_state_t *nv) {
    if (nv == nullptr || nv->os_state == nullptr) {
        return -1;
    }
    auto *adapter = static_cast<NVRMOpenAdapter *>(nv->os_state);
    nv->rc_timer_enabled = 0;
    if (adapter->rcTimer != nullptr) {
        adapter->rcTimer->cancelTimeout();
    }
    return 0;
}

void NV_API_CALL nv_create_nano_timer(nv_state_t *nv, void *pTmrEvent, nv_nano_timer_t **ppTimer) {
    if (ppTimer == nullptr) {
        return;
    }
    auto *timer = static_cast<nv_nano_timer_t *>(IOMallocZero(sizeof(nv_nano_timer_t)));
    if (timer == nullptr) {
        *ppTimer = nullptr;
        return;
    }
    timer->nv = nv;
    timer->pTmrEvent = pTmrEvent;
    timer->refs = 1U;
    timer->lock = IOSimpleLockAlloc();
    timer->call = thread_call_allocate(nvrmNanoTimerTrampoline, timer);
    if (timer->lock == nullptr || timer->call == nullptr) {
        destroyNanoTimerObj(timer, false);
        *ppTimer = nullptr;
        return;
    }
    *ppTimer = timer;
}

void NV_API_CALL nv_start_nano_timer(nv_state_t *nv, nv_nano_timer_t *timer, NvU64 timens) {
    (void)nv;
    if (timer == nullptr || timer->call == nullptr || timer->lock == nullptr) {
        return;
    }
    uint64_t now = 0;
    uint64_t deltaAbs = 0;
    clock_get_uptime(&now);
    nanoseconds_to_absolutetime(timens, &deltaAbs);
    {
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(timer->lock);
        if (timer->destroyed) {
            IOSimpleLockUnlockEnableInterrupt(timer->lock, s);
            return;
        }
        timer->canceled = false;
        ++timer->refs;
        IOSimpleLockUnlockEnableInterrupt(timer->lock, s);
    }
    if (thread_call_enter_delayed(timer->call, now + deltaAbs)) {
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(timer->lock);
        if (timer->refs > 0U) {
            --timer->refs;
        }
        const bool freeNow = (timer->refs == 0U);
        IOSimpleLockUnlockEnableInterrupt(timer->lock, s);
        if (freeNow) {
            destroyNanoTimerObj(timer, !ml_at_interrupt_context() && ml_get_interrupts_enabled());
        }
    }
}

void NV_API_CALL nv_cancel_nano_timer(nv_state_t *nv, nv_nano_timer_t *timer) {
    (void)nv;
    if (timer == nullptr || timer->lock == nullptr) {
        return;
    }
    {
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(timer->lock);
        timer->canceled = true;
        IOSimpleLockUnlockEnableInterrupt(timer->lock, s);
    }
    if (timer->call != nullptr && thread_call_cancel(timer->call)) {
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(timer->lock);
        if (timer->refs > 0U) {
            --timer->refs;
        }
        const bool freeNow = (timer->refs == 0U);
        IOSimpleLockUnlockEnableInterrupt(timer->lock, s);
        if (freeNow) {
            destroyNanoTimerObj(timer, !ml_at_interrupt_context() && ml_get_interrupts_enabled());
        }
    }
}

void NV_API_CALL nv_destroy_nano_timer(nv_state_t *nv, nv_nano_timer_t *timer) {
    (void)nv;
    if (timer == nullptr) {
        return;
    }
    if (timer->lock == nullptr) {
        destroyNanoTimerObj(timer, !ml_at_interrupt_context() && ml_get_interrupts_enabled());
        return;
    }
    {
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(timer->lock);
        timer->destroyed = true;
        timer->canceled = true;
        IOSimpleLockUnlockEnableInterrupt(timer->lock, s);
    }
    if (timer->call != nullptr && thread_call_cancel(timer->call)) {
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(timer->lock);
        if (timer->refs > 1U) {
            --timer->refs;
        }
        IOSimpleLockUnlockEnableInterrupt(timer->lock, s);
    }
    const bool canSleep = !ml_at_interrupt_context() && ml_get_interrupts_enabled();
    const thread_t self = current_thread();
    const uint32_t maxWait = canSleep ? 1000U : 200U;
    for (uint32_t i = 0; i < maxWait; ++i) {
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(timer->lock);
        const bool idle = (timer->refs <= 1U && timer->running == 0U);
        const bool isSelf = (timer->running > 0U && timer->runner == self);
        IOSimpleLockUnlockEnableInterrupt(timer->lock, s);
        if (idle || isSelf) {
            break;
        }
        if (canSleep) {
            IOSleep(1);
        } else {
            IODelay(50);
        }
    }
    bool freeNow = false;
    {
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(timer->lock);
        if (timer->refs > 0U) {
            --timer->refs;
        }
        freeNow = (timer->refs == 0U);
        IOSimpleLockUnlockEnableInterrupt(timer->lock, s);
    }
    if (freeNow) {
        destroyNanoTimerObj(timer, canSleep);
    }
}

void NV_API_CALL nv_get_screen_info(nv_state_t *nv,
                                    NvU64 *pPhysicalAddress,
                                    NvU32 *pFbWidth,
                                    NvU32 *pFbHeight,
                                    NvU32 *pFbDepth,
                                    NvU32 *pFbPitch,
                                    NvU64 *pFbSize) {
    const auto *adapter = (nv != nullptr) ? static_cast<const NVRMOpenAdapter *>(nv->os_state) : nullptr;
    PE_Video consoleInfo {};
    if (adapter != nullptr && NVRMOpenRegistry::adapterOwnsBootConsole(adapter, &consoleInfo)) {
        if (pPhysicalAddress)
            *pPhysicalAddress = static_cast<NvU64>(consoleInfo.v_baseAddr);
        if (pFbWidth)
            *pFbWidth = static_cast<NvU32>(consoleInfo.v_width);
        if (pFbHeight)
            *pFbHeight = static_cast<NvU32>(consoleInfo.v_height);
        if (pFbDepth)
            *pFbDepth = static_cast<NvU32>(consoleInfo.v_depth);
        if (pFbPitch)
            *pFbPitch = static_cast<NvU32>(consoleInfo.v_rowBytes);
        if (pFbSize)
            *pFbSize = static_cast<NvU64>(consoleInfo.v_height) * static_cast<NvU64>(consoleInfo.v_rowBytes);
        return;
    }
    if (pPhysicalAddress)
        *pPhysicalAddress = 0;
    if (pFbWidth)
        *pFbWidth = 0;
    if (pFbHeight)
        *pFbHeight = 0;
    if (pFbDepth)
        *pFbDepth = 0;
    if (pFbPitch)
        *pFbPitch = 0;
    if (pFbSize)
        *pFbSize = 0;
}

NV_STATUS NV_API_CALL nv_log_error(nv_state_t *nv, NvU32 error_number, const char *format, va_list ap) {
    char msg[512];
    vsnprintf(msg, sizeof(msg), format != nullptr ? format : "", ap);
    if (nv != nullptr) {
        NVRM_LOG("Xid (PCI:%04x:%02x:%02x.%x): %u, %s",
                 nv->pci_info.domain,
                 nv->pci_info.bus,
                 nv->pci_info.slot,
                 nv->pci_info.function,
                 error_number,
                 msg);
    } else {
        NVRM_LOG("Xid: %u, %s", error_number, msg);
    }
    return NV_OK;
}

void NV_API_CALL
nv_post_event(nv_event_t *event, NvHandle handle, NvU32 info32, NvU32 info16, NvU16 data, NvBool data_valid) {
    (void)event;
    (void)handle;
    (void)info32;
    (void)info16;
    (void)data;
    (void)data_valid;
}

NvS32 NV_API_CALL nv_get_event(nv_file_private_t *nvfp, nv_event_t *event, NvU32 *more_events) {
    (void)nvfp;
    (void)event;
    if (more_events != nullptr)
        *more_events = 0;
    return -1;
}

NvBool NV_API_CALL nv_is_gpu_accessible(nv_state_t *nv) {
    return (nv != nullptr && !NV_IS_DEVICE_INACCESSIBLE(nv)) ? NV_TRUE : NV_FALSE;
}
NvBool NV_API_CALL nv_match_gpu_os_info(nv_state_t *nv, void *os_info) {
    (void)nv;
    (void)os_info;
    return NV_FALSE;
}
static constexpr uint32_t kMaxKernelExportFds = 8U;
static constexpr NvS32 kKernelExportFdBase = 0x4E560000;

struct NVRMKernelExportFdSlot {
    nv_file_private_t nvfp;
    volatile SInt32 inUse;
    volatile SInt32 refs;
};

static NVRMKernelExportFdSlot gKernelExportSlots[kMaxKernelExportFds] {};
}

namespace NVRMOpenRegistry {

NvS32 allocKernelExportFd(nv_file_private_t **outNvfp) {
    if (outNvfp != nullptr) {
        *outNvfp = nullptr;
    }
    for (uint32_t i = 0; i < kMaxKernelExportFds; ++i) {
        if (OSCompareAndSwap(0, 1, &gKernelExportSlots[i].inUse)) {
            memset(&gKernelExportSlots[i].nvfp, 0, sizeof(nv_file_private_t));
            gKernelExportSlots[i].refs = 1;
            if (outNvfp != nullptr) {
                *outNvfp = &gKernelExportSlots[i].nvfp;
            }
            return kKernelExportFdBase + static_cast<NvS32>(i);
        }
    }
    return -1;
}

void releaseKernelExportFd(NvS32 fd) {
    if (fd < kKernelExportFdBase || fd >= kKernelExportFdBase + static_cast<NvS32>(kMaxKernelExportFds)) {
        return;
    }
    auto &slot = gKernelExportSlots[fd - kKernelExportFdBase];
    if (OSDecrementAtomic(&slot.refs) == 1) {
        memset(&slot.nvfp, 0, sizeof(nv_file_private_t));
        __atomic_store_n(&slot.inUse, 0, __ATOMIC_RELEASE);
    }
}

}

extern "C" {

nv_state_t *NV_API_CALL nv_get_state_ptr_from_nvfp(nv_file_private_t *nvfp) {
    if (nvfp != nullptr) {
        for (uint32_t i = 0; i < kMaxKernelExportFds; ++i) {
            if (&gKernelExportSlots[i].nvfp == nvfp &&
                __atomic_load_n(&gKernelExportSlots[i].inUse, __ATOMIC_ACQUIRE) != 0) {
                return NVRMOpenRegistry::getControlState();
            }
        }
    }
    return nullptr;
}
NvU64 NV_API_CALL nv_get_kern_phys_address(NvU64 address) {
    (void)address;
    return 0;
}
NvU64 NV_API_CALL nv_get_user_phys_address(NvU64 address) {
    (void)address;
    return 0;
}
NV_STATUS NV_API_CALL nv_alias_pages(nv_state_t *nv,
                                     NvU32 page_cnt,
                                     NvU64 page_size,
                                     NvU32 align,
                                     NvU32 cache,
                                     NvU64 guest_id,
                                     NvU64 *pte,
                                     NvBool contig,
                                     void **priv) {
    (void)nv;
    (void)page_cnt;
    (void)page_size;
    (void)align;
    (void)cache;
    (void)guest_id;
    (void)pte;
    (void)contig;
    (void)priv;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_get_carveout_info(NvU64 *base, NvU64 *size) {
    (void)base;
    (void)size;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL
nv_register_user_pages(nv_state_t *nv, NvU64 page_cnt, NvU64 *phys, void *priv_in, void **priv_out, NvBool unenc) {
    (void)nv;
    (void)page_cnt;
    (void)phys;
    (void)priv_in;
    (void)priv_out;
    (void)unenc;
    return NV_ERR_NOT_SUPPORTED;
}
void NV_API_CALL nv_unregister_user_pages(nv_state_t *nv, NvU64 page_cnt, void **priv_in, void **priv_out) {
    (void)nv;
    (void)page_cnt;
    (void)priv_in;
    (void)priv_out;
}
NV_STATUS NV_API_CALL nv_register_peer_io_mem(nv_state_t *nv, NvU64 *phys, NvU64 page_cnt, void **priv) {
    (void)nv;
    (void)phys;
    (void)page_cnt;
    (void)priv;
    return NV_ERR_NOT_SUPPORTED;
}
void NV_API_CALL nv_unregister_peer_io_mem(nv_state_t *nv, void *priv) {
    (void)nv;
    (void)priv;
}
NV_STATUS NV_API_CALL nv_register_sgt(nv_state_t *nv,
                                      NvU64 *phys,
                                      NvU64 page_cnt,
                                      NvU32 cache,
                                      void **priv,
                                      struct sg_table *sgt,
                                      void *gem,
                                      NvBool unenc) {
    (void)nv;
    (void)cache;
    (void)gem;
    (void)unenc;
    auto *imp = reinterpret_cast<NVRMSgtImport *>(sgt);
    if (imp == nullptr ||
        imp->physPages == nullptr ||
        phys == nullptr ||
        priv == nullptr ||
        page_cnt == 0 ||
        page_cnt > imp->pageCount) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    memcpy(phys, imp->physPages, sizeof(*phys) * page_cnt);
    *priv = imp;
    return NV_OK;
}

void NV_API_CALL nv_unregister_sgt(nv_state_t *nv, struct sg_table **sgtOut, void **gemOut, void *priv) {
    (void)nv;
    if (sgtOut != nullptr) {
        *sgtOut = reinterpret_cast<struct sg_table *>(priv);
    }
    if (gemOut != nullptr) {
        *gemOut = nullptr;
    }
}

NV_STATUS NV_API_CALL nv_register_phys_pages(nv_state_t *nv, NvU64 *phys, NvU64 page_cnt, NvU32 cache, void **priv) {
    (void)nv;
    (void)cache;
    if (phys == nullptr || page_cnt == 0 || priv == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    auto *imp = static_cast<NVRMSgtImport *>(IOMallocZero(sizeof(NVRMSgtImport)));
    if (imp == nullptr) {
        return NV_ERR_NO_MEMORY;
    }
    imp->pageCount = static_cast<uint32_t>(page_cnt);
    *priv = imp;
    return NV_OK;
}

void NV_API_CALL nv_unregister_phys_pages(nv_state_t *nv, void *priv) {
    (void)nv;
    if (priv != nullptr) {
        IOFree(priv, sizeof(NVRMSgtImport));
    }
}

NV_STATUS NV_API_CALL
nv_dma_map_sgt(nv_dma_device_t *dev, NvU64 page_cnt, NvU64 *va, NvU32 cache, NvBool unenc, void **priv) {
    (void)dev;
    (void)page_cnt;
    (void)va;
    (void)cache;
    (void)unenc;
    (void)priv;
    return NV_OK;
}
NV_STATUS NV_API_CALL nv_dma_map_peer(nv_dma_device_t *d1, nv_dma_device_t *d2, NvU8 bar, NvU64 cnt, NvU64 *va) {
    (void)d1;
    (void)d2;
    (void)bar;
    (void)cnt;
    (void)va;
    return NV_ERR_NOT_SUPPORTED;
}
void NV_API_CALL nv_dma_unmap_peer(nv_dma_device_t *d, NvU64 cnt, NvU64 va) {
    (void)d;
    (void)cnt;
    (void)va;
}
NV_STATUS NV_API_CALL nv_dma_map_mmio(nv_dma_device_t *d, NvU64 cnt, NvU64 *va) {
    (void)d;
    (void)cnt;
    (void)va;
    return NV_ERR_NOT_SUPPORTED;
}
void NV_API_CALL nv_dma_unmap_mmio(nv_dma_device_t *d, NvU64 cnt, NvU64 va) {
    (void)d;
    (void)cnt;
    (void)va;
}
void NV_API_CALL nv_dma_cache_invalidate(nv_dma_device_t *d, void *priv) {
    (void)d;
    (void)priv;
}
void *NV_API_CALL nv_dma_get_dev_pagemap(NvU64 addr) {
    (void)addr;
    return nullptr;
}
void NV_API_CALL nv_dma_put_dev_pagemap(void *pm) { (void)pm; }
NV_STATUS NV_API_CALL
nv_dma_init_sysmem_window_for_fabric_access(nv_state_t *nv, NvU64 a, NvU64 *b, NvU64 *c, NvBool *d) {
    (void)nv;
    (void)a;
    (void)b;
    (void)c;
    (void)d;
    return NV_ERR_NOT_SUPPORTED;
}
void NV_API_CALL nv_dma_destroy_sysmem_window_for_fabric_access(nv_state_t *nv, NvU64 a, NvU64 b) {
    (void)nv;
    (void)a;
    (void)b;
}
NvBool NV_API_CALL nv_grdma_pci_topology_supported(nv_state_t *nv, nv_dma_device_t *d) {
    (void)nv;
    (void)d;
    return NV_FALSE;
}
NvBool NV_API_CALL nv_dma_is_map_resource_usable(nv_dma_device_t *d) {
    (void)d;
    return NV_FALSE;
}
void *NV_API_CALL nv_i2c_add_adapter(nv_state_t *nv, NvU32 port) {
    (void)nv;
    (void)port;
    return nullptr;
}
void NV_API_CALL nv_i2c_del_adapter(nv_state_t *nv, void *adp) {
    (void)nv;
    (void)adp;
}
void NV_API_CALL nv_acpi_methods_init(NvU32 *handles) {
    if (handles)
        *handles = 0;
}
void NV_API_CALL nv_acpi_methods_uninit(void) {}
NV_STATUS NV_API_CALL nv_acpi_method(NvU32 a, NvU32 b, NvU32 c, void *d, NvU16 e, NvU32 *f, void *g, NvU16 *h) {
    (void)a;
    (void)b;
    (void)c;
    (void)d;
    (void)e;
    (void)f;
    (void)g;
    (void)h;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_acpi_d3cold_dsm_for_upstream_port(nv_state_t *nv, NvU8 *a, NvU32 b, NvU32 c, NvU32 *d) {
    (void)nv;
    (void)a;
    (void)b;
    (void)c;
    (void)d;
    return NV_ERR_NOT_SUPPORTED;
}
static NV_STATUS nvrmExtractAcpiObject(
    const OSObject *obj, uint8_t *out, uint32_t capacity, uint32_t &size, unsigned depth = 0) {
    if (const auto *arr = OSDynamicCast(OSArray, obj)) {
        if (depth >= 4U) {
            return NV_ERR_NOT_SUPPORTED;
        }
        for (unsigned i = 0; i < arr->getCount(); ++i) {
            const auto status = nvrmExtractAcpiObject(arr->getObject(i), out, capacity, size, depth + 1U);
            if (status != NV_OK) {
                return status;
            }
        }
        return NV_OK;
    }

    uint64_t value = 0;
    const void *bytes = nullptr;
    uint32_t length = 0;
    if (const auto *num = OSDynamicCast(OSNumber, obj)) {
        value = num->unsigned64BitValue();
        bytes = &value;
        length = value > UINT32_MAX ? 8U : 4U;
    } else if (const auto *data = OSDynamicCast(OSData, obj)) {
        bytes = data->getBytesNoCopy();
        length = data->getLength();
    } else {
        return NV_ERR_NOT_SUPPORTED;
    }
    if (length > capacity - size) {
        return NV_ERR_BUFFER_TOO_SMALL;
    }
    if (out && length) {
        memcpy(out + size, bytes, length);
    }
    size += length;
    return NV_OK;
}
}

namespace NVRMOpenRegistry {
IOACPIPlatformDevice *findPciAcpiDevice(IOPCIDevice *pci) {
    if (!pci) {
        return nullptr;
    }
    const IORegistryPlane *acpiPlane = IORegistryEntry::getPlane("IOACPIPlane");
    if (acpiPlane) {
        if (OSObject *prop = pci->copyProperty("acpi-path")) {
            IOACPIPlatformDevice *found = nullptr;
            if (auto *str = OSDynamicCast(OSString, prop)) {
                const char *path = str->getCStringNoCopy();
                if (path && *path) {
                    if (IORegistryEntry *entry = IORegistryEntry::fromPath(path, acpiPlane)) {
                        if (entry->metaCast("IOACPIPlatformDevice")) {
                            found = static_cast<IOACPIPlatformDevice *>(entry);
                        } else {
                            entry->release();
                        }
                    }
                }
            }
            prop->release();
            if (found) {
                return found;
            }
        }
    }
    if (OSObject *prop = pci->copyProperty("acpi-device")) {
        if (prop->metaCast("IOACPIPlatformDevice")) {
            return static_cast<IOACPIPlatformDevice *>(prop);
        }
        prop->release();
    }
    return nullptr;
}
}

extern "C" {

NV_STATUS NV_API_CALL nv_acpi_dsm_method(nv_state_t *nv,
                                         NvU8 *pAcpiDsmGuid,
                                         NvU32 acpiDsmRev,
                                         NvBool acpiNvpcfDsmFunction,
                                         NvU32 acpiDsmSubFunction,
                                         void *pInParams,
                                         NvU16 inParamSize,
                                         NvU32 *outStatus,
                                         void *pOutData,
                                         NvU16 *pSize) {
    if (outStatus) {
        *outStatus = 0;
    }
    if (!os_semaphore_may_sleep() || acpiNvpcfDsmFunction) {
        return NV_ERR_NOT_SUPPORTED;
    }
    if (!nv || !pAcpiDsmGuid || !pInParams || inParamSize > 1024U || !pOutData || !pSize) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    if (memcmp(pAcpiDsmGuid, &NBCI_DSM_GUID, sizeof(GUID)) != 0 &&
        memcmp(pAcpiDsmGuid, &NVHG_DSM_GUID, sizeof(GUID)) != 0) {
        return NV_ERR_NOT_SUPPORTED;
    }
    // NBCI and NVHG share these query IDs. Keep power and policy controls out of the display path.
    switch (acpiDsmSubFunction) {
    case NV_NBCI_FUNC_SUPPORT:
    case NV_NBCI_FUNC_PLATCAPS:
    case NV_NBCI_FUNC_DISPLAYSTATUS:
    case NV_NBCI_FUNC_MDTL:
    case NV_NBCI_FUNC_GETOBJBYTYPE:
    case NV_NBCI_FUNC_GETALLOBJS:
    case NV_NBCI_FUNC_GETBACKLIGHT:
        break;
    default:
        return NV_ERR_NOT_SUPPORTED;
    }
    auto *adapter = static_cast<NVRMOpenAdapter *>(nv->os_state);
    if (!adapter || !adapter->pciDevice) {
        return NV_ERR_NOT_SUPPORTED;
    }
    IOACPIPlatformDevice *acpiDev = NVRMOpenRegistry::findPciAcpiDevice(adapter->pciDevice);
    if (!acpiDev) {
        return NV_ERR_NOT_SUPPORTED;
    }
    OSData *arg0 = OSData::withBytes(pAcpiDsmGuid, sizeof(GUID));
    OSNumber *arg1 = OSNumber::withNumber(static_cast<uint64_t>(acpiDsmRev), 32);
    OSNumber *arg2 = OSNumber::withNumber(static_cast<uint64_t>(acpiDsmSubFunction), 32);
    OSData *arg3 = OSData::withBytes(pInParams, inParamSize);
    if (!arg0 || !arg1 || !arg2 || !arg3) {
        OSSafeReleaseNULL(arg0);
        OSSafeReleaseNULL(arg1);
        OSSafeReleaseNULL(arg2);
        OSSafeReleaseNULL(arg3);
        acpiDev->release();
        return NV_ERR_NO_MEMORY;
    }
    OSObject *params[4] {arg0, arg1, arg2, arg3};
    OSObject *result = nullptr;
    const IOReturn rc = acpiDev->evaluateObject("_DSM", &result, params, 4);
    arg0->release();
    arg1->release();
    arg2->release();
    arg3->release();
    acpiDev->release();
    if (rc != kIOReturnSuccess || !result) {
        OSSafeReleaseNULL(result);
        return NV_ERR_NOT_SUPPORTED;
    }
    if (outStatus) {
        if (auto *data = OSDynamicCast(OSData, result); data && data->getLength() >= 4U) {
            const auto *b = static_cast<const uint8_t *>(data->getBytesNoCopy());
            *outStatus = static_cast<uint32_t>(b[0]) |
                         (static_cast<uint32_t>(b[1]) << 8) |
                         (static_cast<uint32_t>(b[2]) << 16) |
                         (static_cast<uint32_t>(b[3]) << 24);
        } else if (auto *num = OSDynamicCast(OSNumber, result)) {
            *outStatus = num->unsigned32BitValue();
        }
    }
    // Measure first to return the required size and avoid partial writes on error.
    const uint32_t capacity = *pSize;
    uint32_t extracted = 0;
    NV_STATUS status = nvrmExtractAcpiObject(result, nullptr, UINT16_MAX, extracted);
    *pSize = 0;
    if (status == NV_OK && extracted <= UINT16_MAX) {
        *pSize = static_cast<NvU16>(extracted);
        if (extracted > capacity) {
            status = NV_ERR_BUFFER_TOO_SMALL;
        } else {
            uint32_t written = 0;
            status = nvrmExtractAcpiObject(result, static_cast<uint8_t *>(pOutData), extracted, written);
        }
    }
    result->release();
    return status;
}

NV_STATUS NV_API_CALL nv_acpi_ddc_method(nv_state_t *nv, void *pEdid, NvU32 *pLen, NvBool bRead) {
    (void)nv;
    (void)pEdid;
    (void)pLen;
    (void)bRead;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_acpi_dod_method(nv_state_t *nv, NvU32 *pOut, NvU32 *pLen) {
    if (!pLen) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    const NvU32 capacity = *pLen / sizeof(NvU32);
    *pLen = 0;
    if (!os_semaphore_may_sleep()) {
        return NV_ERR_NOT_SUPPORTED;
    }
    if (!nv || !pOut) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    auto *adapter = static_cast<NVRMOpenAdapter *>(nv->os_state);
    if (!adapter || !adapter->pciDevice) {
        return NV_ERR_NOT_SUPPORTED;
    }
    IOACPIPlatformDevice *acpiDev = NVRMOpenRegistry::findPciAcpiDevice(adapter->pciDevice);
    if (!acpiDev) {
        return NV_ERR_NOT_SUPPORTED;
    }
    OSObject *result = nullptr;
    const IOReturn rc = acpiDev->evaluateObject("_DOD", &result);
    acpiDev->release();
    if (rc != kIOReturnSuccess || !result) {
        OSSafeReleaseNULL(result);
        return NV_ERR_NOT_SUPPORTED;
    }
    const auto *entries = OSDynamicCast(OSArray, result);
    if (!entries || entries->getCount() > capacity) {
        result->release();
        return NV_ERR_GENERIC;
    }
    const unsigned count = entries->getCount();
    for (unsigned i = 0; i < count; ++i) {
        if (!OSDynamicCast(OSNumber, entries->getObject(i))) {
            result->release();
            return NV_ERR_GENERIC;
        }
    }
    for (unsigned i = 0; i < count; ++i) {
        pOut[i] = static_cast<OSNumber *>(entries->getObject(i))->unsigned32BitValue();
    }
    *pLen = count * sizeof(NvU32);
    result->release();
    return NV_OK;
}

NV_STATUS NV_API_CALL nv_acpi_rom_method(nv_state_t *nv, NvU32 *pOut, NvU32 *pLen) {
    (void)nv;
    (void)pOut;
    (void)pLen;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_acpi_get_powersource(NvU32 *ac) {
    if (ac != nullptr) {
        bool acPlugged = true;
        bool batteryPresent = false;
        NVRMOpenRegistry::queryPowerSource(&acPlugged, &batteryPresent);
        *ac = acPlugged ? 1U : 0U;
    }
    return NV_OK;
}

NvBool NV_API_CALL nv_acpi_is_battery_present(void) {
    bool acPlugged = true;
    bool batteryPresent = false;
    NVRMOpenRegistry::queryPowerSource(&acPlugged, &batteryPresent);
    return batteryPresent ? NV_TRUE : NV_FALSE;
}
NV_STATUS NV_API_CALL nv_acpi_mux_method(nv_state_t *nv, NvU32 *a, NvU32 b, const char *c) {
    (void)nv;
    (void)a;
    (void)b;
    (void)c;
    return NV_ERR_NOT_SUPPORTED;
}
nv_file_private_t *NV_API_CALL nv_get_file_private(NvS32 fd, void **os_priv) {
    if (os_priv != nullptr) {
        *os_priv = nullptr;
    }
    if (fd >= kKernelExportFdBase && fd < kKernelExportFdBase + static_cast<NvS32>(kMaxKernelExportFds)) {
        auto &slot = gKernelExportSlots[fd - kKernelExportFdBase];
        if (__atomic_load_n(&slot.inUse, __ATOMIC_ACQUIRE) != 0) {
            OSIncrementAtomic(&slot.refs);
            if (os_priv != nullptr) {
                *os_priv = &slot;
            }
            return &slot.nvfp;
        }
    }
    return nullptr;
}
void NV_API_CALL nv_put_file_private(void *os_priv) {
    auto *slot = static_cast<NVRMKernelExportFdSlot *>(os_priv);
    if (slot >= &gKernelExportSlots[0] && slot < &gKernelExportSlots[kMaxKernelExportFds]) {
        if (OSDecrementAtomic(&slot->refs) == 1) {
            memset(&slot->nvfp, 0, sizeof(nv_file_private_t));
            __atomic_store_n(&slot->inUse, 0, __ATOMIC_RELEASE);
        }
    }
}
NV_STATUS NV_API_CALL
nv_get_device_memory_config(nv_state_t *nv, NvU64 *a, NvU64 *b, NvU64 *c, NvU64 *d, NvU32 *e, NvS32 *f) {
    (void)nv;
    (void)a;
    (void)b;
    (void)c;
    (void)d;
    (void)e;
    (void)f;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_get_egm_info(nv_state_t *nv, NvU64 *a, NvU64 *b, NvS32 *c) {
    (void)nv;
    (void)a;
    (void)b;
    (void)c;
    return NV_ERR_NOT_SUPPORTED;
}
void NV_API_CALL nv_p2p_free_platform_data(void *data) { (void)data; }
NV_STATUS NV_API_CALL nv_revoke_gpu_mappings(nv_state_t *nv) {
    auto *adapter = (nv != nullptr) ? static_cast<NVRMOpenAdapter *>(nv->os_state) : nullptr;
    if (adapter != nullptr && adapter->mmapLock != nullptr) {
        IOLockLock(adapter->mmapLock);
        adapter->safeToMmap = false;
        adapter->allMappingsRevoked = true;
        __asm__ __volatile__("mfence" ::: "memory");
        IOLockUnlock(adapter->mmapLock);
    }
    return NV_OK;
}
void NV_API_CALL nv_acquire_mmap_lock(nv_state_t *nv) {
    auto *adapter = (nv != nullptr) ? static_cast<NVRMOpenAdapter *>(nv->os_state) : nullptr;
    if (adapter != nullptr && adapter->mmapLock != nullptr) {
        IOLockLock(adapter->mmapLock);
    }
}
void NV_API_CALL nv_release_mmap_lock(nv_state_t *nv) {
    auto *adapter = (nv != nullptr) ? static_cast<NVRMOpenAdapter *>(nv->os_state) : nullptr;
    if (adapter != nullptr && adapter->mmapLock != nullptr) {
        IOLockUnlock(adapter->mmapLock);
    }
}
NvBool NV_API_CALL nv_get_all_mappings_revoked_locked(nv_state_t *nv) {
    auto *adapter = (nv != nullptr) ? static_cast<NVRMOpenAdapter *>(nv->os_state) : nullptr;
    if (adapter != nullptr) {
        return adapter->allMappingsRevoked ? NV_TRUE : NV_FALSE;
    }
    return NV_FALSE;
}
void NV_API_CALL nv_set_safe_to_mmap_locked(nv_state_t *nv, NvBool safe) {
    auto *adapter = (nv != nullptr) ? static_cast<NVRMOpenAdapter *>(nv->os_state) : nullptr;
    if (adapter != nullptr) {
        adapter->safeToMmap = (safe != NV_FALSE);
        if (adapter->safeToMmap) {
            adapter->allMappingsRevoked = false;
        }
    }
}
nv_alloc_mapping_list_node_t **NV_API_CALL nv_acquire_file_va(nv_file_private_t *nvfp, NvBool w) {
    (void)nvfp;
    (void)w;
    return nullptr;
}
void NV_API_CALL nv_release_file_va(nv_file_private_t *nvfp, NvBool w) {
    (void)nvfp;
    (void)w;
}
NV_STATUS NV_API_CALL nv_indicate_idle(nv_state_t *nv) {
    (void)nv;
    return NV_OK;
}
NV_STATUS NV_API_CALL nv_indicate_not_idle(nv_state_t *nv) {
    (void)nv;
    return NV_OK;
}
void NV_API_CALL nv_idle_holdoff(nv_state_t *nv) { (void)nv; }
NvBool NV_API_CALL nv_dynamic_power_available(nv_state_t *nv) {
    (void)nv;
    return NV_FALSE;
}
void NV_API_CALL nv_audio_dynamic_power(nv_state_t *nv) { (void)nv; }
void NV_API_CALL nv_control_soc_irqs(nv_state_t *nv, NvBool bEnable) {
    (void)nv;
    (void)bEnable;
}
NV_STATUS NV_API_CALL nv_get_current_irq_priv_data(nv_state_t *nv, NvU32 *d) {
    (void)nv;
    (void)d;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_acquire_fabric_mgmt_cap(int fd, int *dup) {
    (void)fd;
    (void)dup;
    return NV_ERR_NOT_SUPPORTED;
}
int NV_API_CALL nv_cap_drv_init(void) { return 0; }
void NV_API_CALL nv_cap_drv_exit(void) {}
void NV_API_CALL nv_get_updated_emu_seg(NvU32 *start, NvU32 *end) {
    (void)start;
    (void)end;
}
void NV_API_CALL nv_set_gpu_pg_mask(nv_state_t *nv) { (void)nv; }
void NV_API_CALL nv_trigger_gpu_flr(nv_state_t *nv) {
    if (nv != nullptr && nv->handle != nullptr) {
        os_pci_trigger_flr(nv->handle);
    }
}
NV_STATUS NV_API_CALL nv_dma_import_sgt(nv_dma_device_t *d, struct sg_table *s, struct drm_gem_object *g) {
    (void)d;
    (void)g;
    auto *imp = reinterpret_cast<NVRMSgtImport *>(s);
    if (imp == nullptr || imp->physPages == nullptr || imp->pageCount == 0) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    OSIncrementAtomic(&imp->refCount);
    return NV_OK;
}

void NV_API_CALL nv_dma_release_sgt(struct sg_table *s, struct drm_gem_object *g) {
    (void)g;
    NVRMOpenRegistry::releaseSgtImport(reinterpret_cast<NVRMSgtImport *>(s));
}
NV_STATUS NV_API_CALL nv_dma_import_dma_buf(
    nv_dma_device_t *d, struct dma_buf *b, NvBool u, NvU32 *n, struct sg_table **s, nv_dma_buf_t **o) {
    (void)d;
    (void)b;
    (void)u;
    (void)n;
    (void)s;
    (void)o;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL
nv_dma_import_from_fd(nv_dma_device_t *d, NvS32 f, NvBool u, NvU32 *n, struct sg_table **s, nv_dma_buf_t **o) {
    (void)d;
    (void)f;
    (void)u;
    (void)n;
    (void)s;
    (void)o;
    return NV_ERR_NOT_SUPPORTED;
}
void NV_API_CALL nv_dma_release_dma_buf(nv_dma_buf_t *b) { (void)b; }
void NV_API_CALL nv_schedule_uvm_isr(nv_state_t *nv) { (void)nv; }
NV_STATUS NV_API_CALL nv_schedule_uvm_drain_p2p(NvU8 *uuid) {
    (void)uuid;
    return NV_OK;
}
void NV_API_CALL nv_schedule_uvm_resume_p2p(NvU8 *uuid) { (void)uuid; }
NvBool NV_API_CALL nv_platform_supports_s0ix(void) { return NV_FALSE; }
NvBool NV_API_CALL nv_s2idle_pm_configured(void) { return NV_FALSE; }
NvBool NV_API_CALL nv_pci_tegra_register_power_domain(nv_state_t *nv, NvBool b) {
    (void)nv;
    (void)b;
    return NV_FALSE;
}
NvBool NV_API_CALL nv_pci_tegra_pm_init(nv_state_t *nv) {
    (void)nv;
    return NV_FALSE;
}
void NV_API_CALL nv_pci_tegra_pm_deinit(nv_state_t *nv) { (void)nv; }
NV_STATUS NV_API_CALL nv_pci_read_gpu_pdi_from_dvsec(nv_state_t *nv, NvU64 *pdi) {
    (void)nv;
    (void)pdi;
    return NV_ERR_NOT_SUPPORTED;
}
NvBool NV_API_CALL nv_is_chassis_notebook(void) {
    bool acPlugged = true;
    bool batteryPresent = false;
    NVRMOpenRegistry::queryPowerSource(&acPlugged, &batteryPresent);
    return batteryPresent ? NV_TRUE : NV_FALSE;
}
void NV_API_CALL nv_allow_runtime_suspend(nv_state_t *nv) { (void)nv; }
void NV_API_CALL nv_disallow_runtime_suspend(nv_state_t *nv) { (void)nv; }
NV_STATUS NV_API_CALL nv_get_num_phys_pages(void *p, NvU32 *n) {
    (void)p;
    (void)n;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_get_phys_pages(void *p, void *q, NvU32 *n) {
    (void)p;
    (void)q;
    (void)n;
    return NV_ERR_NOT_SUPPORTED;
}
void NV_API_CALL nv_get_disp_smmu_stream_ids(nv_state_t *nv, NvU32 *a, NvU32 *b) {
    (void)nv;
    if (a)
        *a = 0;
    if (b)
        *b = 0;
}
nv_soc_irq_type_t NV_API_CALL nv_get_current_irq_type(nv_state_t *nv) {
    (void)nv;
    return NV_SOC_IRQ_INVALID_TYPE;
}
void NV_API_CALL nv_flush_coherent_cpu_cache_range(nv_state_t *nv, NvU64 va, NvU64 sz) {
    (void)nv;
    (void)va;
    (void)sz;
    __asm__ __volatile__("mfence" ::: "memory");
}
void NV_API_CALL nv_start_snapshot_timer(void (*cb)(void *)) { (void)cb; }
void NV_API_CALL nv_flush_snapshot_timer(void) {}
void NV_API_CALL nv_stop_snapshot_timer(void) {}
NV_STATUS NV_API_CALL nv_get_syncpoint_aperture(NvU32 id, NvU64 *b, NvU64 *s, NvU32 *st) {
    (void)id;
    (void)b;
    (void)s;
    (void)st;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_emit_tracepoint_gpu_op_event(nv_state_t *nv, const nv_gpu_op_event_t *ev) {
    (void)nv;
    (void)ev;
    return NV_OK;
}
void NV_API_CALL nv_pci_cxl_set_caching(nv_state_t *nv, NvBool b) {
    (void)nv;
    (void)b;
}
void NV_API_CALL nv_init_coherent_gpu_info(nv_state_t *nv) { (void)nv; }
void NV_API_CALL nv_init_gpu_numa_info(nv_state_t *nv) { (void)nv; }

static NvU32 gNvRegEnableGpuFirmware = 1;
static NvU32 gNvRegEnableMsi = 1;
static NvU32 gNvRegPreserveVideoMemoryAllocations = 1;

nv_parm_t nv_parms[] {
    {const_cast<char *>("EnableGpuFirmware"), &gNvRegEnableGpuFirmware},
    {const_cast<char *>("EnableMSI"), &gNvRegEnableMsi},
    {const_cast<char *>("PreserveVideoMemoryAllocations"), &gNvRegPreserveVideoMemoryAllocations},
    {nullptr, nullptr},
};

NV_STATUS NV_API_CALL nv_bpmp_send_mrq(
    nv_state_t *nv, NvU32 mrq, const void *in, NvU32 in_sz, void *out, NvU32 out_sz, NvS32 *out_err, NvS32 *out_ret) {
    (void)nv;
    (void)mrq;
    (void)in;
    (void)in_sz;
    (void)out;
    (void)out_sz;
    (void)out_err;
    (void)out_ret;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_i2c_transfer(nv_state_t *nv, NvU32 bus, NvU8 addr, nv_i2c_msg_t *msgs, int num) {
    (void)nv;
    (void)bus;
    (void)addr;
    (void)msgs;
    (void)num;
    return NV_ERR_NOT_SUPPORTED;
}
void NV_API_CALL nv_i2c_unregister_clients(nv_state_t *nv) { (void)nv; }
NV_STATUS NV_API_CALL nv_i2c_bus_status(nv_state_t *nv, NvU32 bus, NvS32 *scl, NvS32 *sda) {
    (void)nv;
    (void)bus;
    (void)scl;
    (void)sda;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_imp_get_import_data(TEGRA_IMP_IMPORT_DATA *data) {
    (void)data;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_imp_get_uefi_data(nv_state_t *nv, NvU32 *iso_bw, NvU32 *floor_bw) {
    (void)nv;
    (void)iso_bw;
    (void)floor_bw;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_imp_enable_disable_rfl(nv_state_t *nv, NvBool bEnable) {
    (void)nv;
    (void)bEnable;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_imp_icc_set_bw(nv_state_t *nv, NvU32 avg_bw, NvU32 floor_bw) {
    (void)nv;
    (void)avg_bw;
    (void)floor_bw;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_get_num_dpaux_instances(nv_state_t *nv, NvU32 *num_instances) {
    (void)nv;
    if (num_instances != nullptr) {
        *num_instances = 0;
    }
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_get_tegra_brightness_level(nv_state_t *nv, NvU32 *level) {
    (void)nv;
    (void)level;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_set_tegra_brightness_level(nv_state_t *nv, NvU32 level) {
    (void)nv;
    (void)level;
    return NV_ERR_NOT_SUPPORTED;
}
NvU32 NV_API_CALL nv_tegra_get_rm_interface_type(NvU32 client_id) {
    (void)client_id;
    return 0;
}
NV_STATUS NV_API_CALL nv_tegra_dce_register_ipc_client(NvU32 type,
                                                       void *data,
                                                       nvTegraDceClientIpcCallback cb,
                                                       NvU32 *id) {
    (void)type;
    (void)data;
    (void)cb;
    (void)id;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_tegra_dce_client_ipc_send_recv(NvU32 id, void *msg, NvU32 len) {
    (void)id;
    (void)msg;
    (void)len;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_tegra_dce_unregister_ipc_client(NvU32 id) {
    (void)id;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_enable_clk(nv_state_t *nv, TEGRASOC_WHICH_CLK clk) {
    (void)nv;
    (void)clk;
    return NV_ERR_NOT_SUPPORTED;
}
void NV_API_CALL nv_disable_clk(nv_state_t *nv, TEGRASOC_WHICH_CLK clk) {
    (void)nv;
    (void)clk;
}
NV_STATUS NV_API_CALL nv_get_max_freq(nv_state_t *nv, TEGRASOC_WHICH_CLK clk, NvU32 *freq) {
    (void)nv;
    (void)clk;
    (void)freq;
    return NV_ERR_NOT_SUPPORTED;
}
NV_STATUS NV_API_CALL nv_set_freq(nv_state_t *nv, TEGRASOC_WHICH_CLK clk, NvU32 freq) {
    (void)nv;
    (void)clk;
    (void)freq;
    return NV_ERR_NOT_SUPPORTED;
}

struct NvLinkAllocHeader {
    NvU64 totalBytes;
    NvU64 magic;
};
static constexpr NvU64 kNvLinkAllocMagic = 0x4E564C4B414C4C4FULL;

void *nvlink_malloc(NvLength size) {
    const NvU64 total = sizeof(NvLinkAllocHeader) + static_cast<NvU64>(size);
    auto *hdr = static_cast<NvLinkAllocHeader *>(IOMalloc(static_cast<vm_size_t>(total)));
    if (hdr == nullptr) {
        return nullptr;
    }
    hdr->totalBytes = total;
    hdr->magic = kNvLinkAllocMagic;
    return hdr + 1;
}

void nvlink_free(void *ptr) {
    if (ptr == nullptr) {
        return;
    }
    auto *hdr = static_cast<NvLinkAllocHeader *>(ptr) - 1;
    if (hdr->magic == kNvLinkAllocMagic) {
        hdr->magic = 0;
        IOFree(hdr, static_cast<vm_size_t>(hdr->totalBytes));
    }
}

void *nvlink_memset(void *dest, int value, NvLength size) { return memset(dest, value, static_cast<size_t>(size)); }

void *nvlink_memcpy(void *dest, const void *src, NvLength size) { return memcpy(dest, src, static_cast<size_t>(size)); }

NvLength nvlink_strlen(const char *str) { return str != nullptr ? static_cast<NvLength>(strlen(str)) : 0; }

void nvlink_sleep(unsigned int ms) { IOSleep(ms); }

void nvlink_assert(int expression) {
    if (!expression) {
        IOLog("NVRMOpen: nvlink_assert failed\n");
    }
}
}
