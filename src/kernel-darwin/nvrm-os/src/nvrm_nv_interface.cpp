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
#include <IOKit/IOMultiMemoryDescriptor.h>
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
#include <nvmisc.h>
#include <nvlink_os.h>
#include <nbci.h>
#include <nvop.h>
#include <jt.h>
#include <pfmReqHndlr.h>
#include <nvhybridacpi.h>
#include <kernel/platform/nvpcf.h>
#include <kernel/platform/platform_request_handler_utils.h>
#include <../interface/acpidsmguids.h>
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

struct NVRMDmaAllocation {
    IOMemoryDescriptor *memory;
    IOMemoryMap *mapping;
    IODMACommand *command;
    void *address;
    int32_t refs;

    void release() {
        if (OSDecrementAtomic(&refs) > 1)
            return;
        if (command) {
            command->clearMemoryDescriptor();
            command->release();
        }
        OSSafeReleaseNULL(mapping);
        if (memory) {
            memory->complete(kIODirectionInOut);
            memory->release();
        }
        IOFree(this, sizeof(*this));
    }

    NV_STATUS bind(nv_state_t *nv, uint64_t mask, uint32_t alignment, NvU64 *ptes, bool contiguous) {
        const uint64_t length = memory->getLength();
        const uint64_t segmentSize = contiguous ? length : alignment;
        IOMapper *mapper = nullptr;
        if (nv && nv->os_state) {
            auto *adapter = static_cast<NVRMOpenAdapter *>(nv->os_state);
            if (adapter->pciDevice)
                mapper = IOMapper::copyMapperForDevice(adapter->pciDevice);
        }
        // AppleVTD can consume an alignment-sized page list even for a shorter descriptor.
        if (mapper && alignment > length) {
            mapper->release();
            return NV_ERR_NO_MEMORY;
        }
        command = IODMACommand::withSpecification(kIODMACommandOutputHost64,
                                                  dmaAddressBitsFromMask(mask),
                                                  segmentSize,
                                                  IODMACommand::kMapped,
                                                  0,
                                                  alignment,
                                                  mapper);
        OSSafeReleaseNULL(mapper);
        if (!command)
            return NV_ERR_NO_MEMORY;
        const bool compound = !contiguous && alignment > os_page_size;
        auto failure = [compound](IOReturn status) {
            if (status == kIOReturnNoMemory ||
                status == kIOReturnNoResources ||
                (compound && status == kIOReturnNotAligned))
                return NV_ERR_NO_MEMORY;
            return NV_ERR_OPERATING_SYSTEM;
        };
        auto status = command->setMemoryDescriptor(memory);
        if (status != kIOReturnSuccess)
            return failure(status);

        // RM indexes a compound run by OS page.
        UInt64 offset = 0;
        while (offset < length) {
            const uint64_t bytes = min(segmentSize, length - offset);
            const uint64_t end = offset + bytes;
            IODMACommand::Segment64 segment {};
            UInt32 count = 1;
            status = command->gen64IOVMSegments(&offset, &segment, &count);
            if (status != kIOReturnSuccess)
                return failure(status);
            if (count != 1 || segment.fIOVMAddr > mask || bytes - 1 > mask - segment.fIOVMAddr)
                return NV_ERR_OPERATING_SYSTEM;
            if (offset != end || segment.fLength != bytes || (segment.fIOVMAddr & (alignment - 1)))
                return failure(kIOReturnNotAligned);
            *ptes++ = segment.fIOVMAddr;
            if (!contiguous)
                for (uint64_t i = os_page_size; i < bytes; i += os_page_size)
                    *ptes++ = segment.fIOVMAddr + i;
        }
        return NV_OK;
    }
};

static IOMemoryDescriptor *allocateCompoundPages(IOOptionBits options,
                                                 uint64_t bytes,
                                                 uint32_t runSize,
                                                 uint64_t mask) {
    const uint32_t count = static_cast<uint32_t>(bytes / runSize);
    auto **runs = IONew(IOMemoryDescriptor *, count);
    if (!runs)
        return nullptr;

    // Alignment above PAGE_SIZE forces a contiguous host allocation, so constrain one run at a time.
    uint32_t allocated = 0;
    while (allocated < count) {
        runs[allocated] =
            IOBufferMemoryDescriptor::inTaskWithPhysicalMask(kernel_task,
                                                             options | kIOMemoryHostPhysicallyContiguous,
                                                             runSize,
                                                             mask & ~(static_cast<uint64_t>(runSize) - 1));
        if (!runs[allocated])
            break;
        ++allocated;
    }
    auto *memory =
        allocated == count ? IOMultiMemoryDescriptor::withDescriptors(runs, count, kIODirectionInOut) : nullptr;
    while (allocated)
        runs[--allocated]->release();
    IODelete(runs, IOMemoryDescriptor *, count);
    return memory;
}

NV_STATUS NV_API_CALL nv_alloc_pages(nv_state_t *nv,
                                     NvU32 page_count,
                                     NvU64 requestedPageSize,
                                     NvBool contiguous,
                                     NvU32 cache_type,
                                     NvBool zeroed,
                                     NvBool unencrypted,
                                     NvS32 node_id,
                                     NvU64 *pte_array,
                                     void **priv_data) {
    (void)unencrypted;
    (void)node_id;
    // IOBufferMemoryDescriptor zeroes wired storage before applying the cache policy.
    (void)zeroed;
    if (!page_count || !requestedPageSize || !pte_array || !priv_data || (requestedPageSize & (requestedPageSize - 1)))
        return NV_ERR_INVALID_ARGUMENT;
    if (ml_at_interrupt_context())
        return NV_ERR_INVALID_STATE;
    if (requestedPageSize > UINT32_MAX)
        return NV_ERR_NO_MEMORY;

    const uint64_t bytes = static_cast<uint64_t>(page_count) * os_page_size;
    const uint32_t alignment = static_cast<uint32_t>(max(requestedPageSize, static_cast<NvU64>(os_page_size)));
    // RM retries incomplete compound runs with OS pages on NV_ERR_NO_MEMORY.
    const bool compound = !contiguous && alignment > os_page_size;
    if (alignment > bytes || (compound && bytes % alignment))
        return NV_ERR_NO_MEMORY;
    const bool multipleRuns = compound && bytes > alignment;
    constexpr uint64_t defaultMask = (1ULL << 48) - 1;
    constexpr uint64_t wideMask = (1ULL << 47) - 1;
    uint64_t mask = nv && nv->dma_mask ? nv->dma_mask : defaultMask;
    if (nv && nv->force_dma32_alloc)
        mask = UINT32_MAX;
    IOOptionBits options = kIODirectionInOut | kIOMemoryKernelUserShared;
    if (cache_type == NV_MEMORY_WRITECOMBINED)
        options |= kIOMapWriteCombineCache;
    else if (cache_type == NV_MEMORY_UNCACHED)
        options |= kIOMapInhibitCache;
    else
        options |= kIOMapCopybackCache;

    auto *alloc = static_cast<NVRMDmaAllocation *>(IOMallocZero(sizeof(NVRMDmaAllocation)));
    if (!alloc)
        return NV_ERR_NO_MEMORY;
    alloc->refs = 1;
    IOMemoryDescriptor *memory = nullptr;
    if (multipleRuns) {
        memory = allocateCompoundPages(options, bytes, alignment, mask);
    } else {
        if (contiguous)
            options |= kIOMemoryPhysicallyContiguous;
        auto *buffer = !contiguous && alignment == os_page_size && mask >= wideMask
                           ? IOBufferMemoryDescriptor::inTaskWithOptions(kernel_task, options, bytes, alignment)
                           : IOBufferMemoryDescriptor::inTaskWithPhysicalMask(
                                 kernel_task, options, bytes, mask & ~(static_cast<uint64_t>(alignment) - 1));
        if (buffer)
            alloc->address = buffer->getBytesNoCopy();
        memory = buffer;
    }
    if (!memory || memory->getLength() != bytes || memory->prepare(kIODirectionInOut) != kIOReturnSuccess) {
        OSSafeReleaseNULL(memory);
        alloc->release();
        return NV_ERR_NO_MEMORY;
    }
    alloc->memory = memory;
    if (multipleRuns) {
        alloc->mapping = memory->createMappingInTask(kernel_task, 0, kIOMapAnywhere | (options & kIOMapCacheMask));
        if (alloc->mapping)
            alloc->address = reinterpret_cast<void *>(alloc->mapping->getVirtualAddress());
    }
    if (!alloc->address) {
        alloc->release();
        return NV_ERR_NO_MEMORY;
    }
    const auto status = alloc->bind(nv, mask, alignment, pte_array, contiguous);
    if (status != NV_OK) {
        alloc->release();
        return status;
    }
    *priv_data = alloc;
    return NV_OK;
}

NV_STATUS NV_API_CALL nv_free_pages(nv_state_t *, NvU32, NvBool, NvU32, void *priv_data) {
    if (auto *alloc = static_cast<NVRMDmaAllocation *>(priv_data))
        alloc->release();
    return NV_OK;
}

void NV_API_CALL nv_inc_alloc_refcount(void *priv_data) {
    if (auto *alloc = static_cast<NVRMDmaAllocation *>(priv_data))
        OSIncrementAtomic(&alloc->refs);
}

void NV_API_CALL nv_dec_alloc_refcount(nv_state_t *, void *priv_data) {
    if (auto *alloc = static_cast<NVRMDmaAllocation *>(priv_data))
        alloc->release();
}

void *NV_API_CALL nv_alloc_kernel_mapping(
    nv_state_t *nv, void *pAllocPrivate, NvU64 pageIndex, NvU32 pageOffset, NvU64 size, void **pPrivate) {
    (void)nv;
    (void)size;
    auto *alloc = static_cast<NVRMDmaAllocation *>(pAllocPrivate);
    if (alloc == nullptr || alloc->address == nullptr) {
        return nullptr;
    }
    if (pPrivate != nullptr) {
        *pPrivate = alloc;
    }
    return static_cast<uint8_t *>(alloc->address) + (pageIndex << os_page_shift) + pageOffset;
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

NvS32 NV_API_CALL nv_start_rc_timer(nv_state_t *nv) {
    if (nv == nullptr || nv->os_state == nullptr) {
        return -1;
    }
    auto *adapter = static_cast<NVRMOpenAdapter *>(nv->os_state);
    if (adapter->rcTimer != nullptr) {
        nv->rc_timer_enabled = 1;
        if (__atomic_load_n(&adapter->rmAdapterInit, __ATOMIC_ACQUIRE) &&
            !__atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE))
            adapter->rcTimer->setTimeout(1, kSecondScale);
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

void NV_API_CALL nv_get_screen_info(nv_state_t *nv,
                                    NvU64 *pPhysicalAddress,
                                    NvU32 *pFbWidth,
                                    NvU32 *pFbHeight,
                                    NvU32 *pFbDepth,
                                    NvU32 *pFbPitch,
                                    NvU64 *pFbSize) {
    const auto *adapter = (nv != nullptr) ? static_cast<const NVRMOpenAdapter *>(nv->os_state) : nullptr;
    const auto *console = adapter ? &adapter->bootConsole : nullptr;
    // NV_IS_CONSOLE_MAPPED accepts only the EFI BAR1 base and the legacy VBIOS window in BAR2.
    if (console &&
        console->kind != BootConsole::Kind::EfiBar1Base &&
        console->kind != BootConsole::Kind::LegacyVbiosBar2)
        console = nullptr;
    if (pPhysicalAddress)
        *pPhysicalAddress = console ? console->video.v_baseAddr : 0;
    if (pFbWidth)
        *pFbWidth = console ? static_cast<NvU32>(console->video.v_width) : 0;
    if (pFbHeight)
        *pFbHeight = console ? static_cast<NvU32>(console->video.v_height) : 0;
    if (pFbDepth)
        *pFbDepth = console ? static_cast<NvU32>(console->video.v_depth) : 0;
    if (pFbPitch)
        *pFbPitch = console ? static_cast<NvU32>(console->video.v_rowBytes) : 0;
    if (pFbSize)
        *pFbSize = console ? console->bytes : 0;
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
NV_STATUS NV_API_CALL nv_alias_pages(nv_state_t *nv,
                                     NvU32 page_cnt,
                                     NvU64 requestedPageSize,
                                     NvU32 align,
                                     NvU32 cache,
                                     NvU64 guest_id,
                                     NvU64 *pte,
                                     NvBool contig,
                                     void **priv) {
    (void)nv;
    (void)page_cnt;
    (void)requestedPageSize;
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
IOACPIPlatformDevice *findPlatformBus() {
    auto *entry = IORegistryEntry::fromPath("IOACPIPlane:/_SB");
    if (entry && (!entry->metaCast("IOACPIPlatformDevice") || static_cast<IOACPIPlatformDevice *>(entry)->isInactive()))
        OSSafeReleaseNULL(entry);
    return static_cast<IOACPIPlatformDevice *>(entry);
}

IOACPIPlatformDevice *findNpcfDevice() {
    const auto activeDevice = [](OSObject *object) -> IOACPIPlatformDevice * {
        if (!object || !object->metaCast("IOACPIPlatformDevice"))
            return nullptr;
        auto *device = static_cast<IOACPIPlatformDevice *>(object);
        return device->isInactive() ? nullptr : device;
    };
    auto *entry = IORegistryEntry::fromPath("IOACPIPlane:/_SB/NPCF");
    if (auto *device = activeDevice(entry))
        return device;
    OSSafeReleaseNULL(entry);

    auto *match = IOService::nameMatching("NVDA0820");
    auto *services = match ? IOService::getMatchingServices(match) : nullptr;
    OSSafeReleaseNULL(match);
    if (!services)
        return nullptr;
    IOACPIPlatformDevice *device = nullptr;
    while (auto *object = services->getNextObject()) {
        device = activeDevice(object);
        if (device) {
            device->retain();
            break;
        }
    }
    services->release();
    return device;
}

IOACPIPlatformDevice *findPciAcpiDevice(IOPCIDevice *pci) {
    if (!pci) {
        return nullptr;
    }
    const auto takeDevice = [](OSObject *object) {
        if (object && !object->metaCast("IOACPIPlatformDevice")) {
            OSSafeReleaseNULL(object);
        }
        return static_cast<IOACPIPlatformDevice *>(object);
    };
    auto *device = takeDevice(pci->copyProperty("acpi-device"));
    if (!device) {
        OSObject *prop = pci->copyProperty("acpi-path");
        const auto *str = OSDynamicCast(OSString, prop);
        const char *path = str ? str->getCStringNoCopy() : nullptr;
        // fromPath consumes the plane prefix only when no explicit plane is supplied.
        if (path && strprefix(path, "IOACPIPlane:")) {
            device = takeDevice(IORegistryEntry::fromPath(path));
        }
        OSSafeReleaseNULL(prop);
    }
    if (device && device->isInactive()) {
        OSSafeReleaseNULL(device);
    }
    return device;
}
}

extern "C" {

static bool postPowerCallback(const void *data, NvU16 size) {
    // ACPI CALLBACKS_ARG contains the post-power notification bit and the auxiliary state in bits 7:4.
    constexpr NvU32 postPower = 1U << 2;
    constexpr NvU32 state = 0xFU << 4;
    NvU32 value = 0;
    if (size != sizeof(value))
        return false;
    memcpy(&value, data, sizeof(value));
    return !value || (value & ~state) == postPower;
}

// Firmware can omit the trailing cTGP and PPMD words from RM's sensor buffer.
static constexpr NvU16 kPshareBaseSize = 9U * sizeof(NvU32);
static constexpr NvU16 kPshareCtgpSize = kPshareBaseSize + sizeof(NvU32);
static constexpr NvU16 kPshareSize = kPshareCtgpSize + sizeof(NvU32);

static bool prhRequest(NvU32 rev, NvU32 function, const void *data, NvU16 size, NvU16 &minimum) {
    if (rev != PRH_2X_REVISION_ID && rev != PRH_REVISION_ID)
        return false;
    minimum = sizeof(NvU32);
    switch (function) {
    case PFM_REQ_HNDLR_FUNC_SUPPORT:
        minimum = 1;
        return size == sizeof(NvU32) || size == sizeof(NvU64);
    case PFM_REQ_HNDLR_FUNC_REQUESTDXSTATE:
        return rev == PRH_2X_REVISION_ID && size == sizeof(NvU32);
    case PFM_REQ_HNDLR_FUNC_GETCALLBACKS:
        return postPowerCallback(data, size);
    case PFM_REQ_HNDLR_FUNC_PCONTROL:
    case PFM_REQ_HNDLR_FUNC_PSHARESTATUS:
    case PFM_REQ_HNDLR_FUNC_GETEDPPLIMIT:
        return size == sizeof(NvU32);
    case PFM_REQ_HNDLR_FUNC_PSHAREPARAMS:
        minimum = kPshareBaseSize;
        return size == kPshareSize;
    case PFM_REQ_HNDLR_FUNC_SETEDPPLIMITINFO: {
        NvU32 version = 0;
        if (size != sizeof(NV0000_CTRL_PFM_REQ_HNDLR_EDPP_LIMIT_INFO_V1))
            return false;
        memcpy(&version, data, sizeof(version));
        return version == NV0000_CTRL_PFM_REQ_HNDLR_EDPP_VERSION_V10;
    }
    default:
        return false;
    }
}

static bool nvpcfQuery(NvU32 rev, NvU32 function, const void *data, NvU16 size, NvU16 &minimum) {
    const bool v1 = rev == NVPCF_ACPI_DSM_REVISION_ID;
    const bool v2 = rev == NVPCF_2X_ACPI_DSM_REVISION_ID;
    if (!v1 && !v2 && rev != NVPCF_3X_ACPI_DSM_REVISION_ID)
        return false;
    minimum = sizeof(NvU32);
    if (function == NVPCF0100_CTRL_CONFIG_DSM_2X_FUNC_GET_SUPPORTED)
        return size == minimum || size == sizeof(NvU64);
    if (!v1 && !v2)
        return false;
    switch (function) {
    case NVPCF0100_CTRL_CONFIG_DSM_2X_FUNC_GET_STATIC_CONFIG_TABLES:
        return size == NVPCF0100_CTRL_CONFIG_2X_BUFF_SIZE_MAX;
    case NVPCF0100_CTRL_CONFIG_DSM_2X_FUNC_GET_DYNAMIC_PARAMS: {
        if (v1) {
            CONTROLLER_DYNAMIC_TABLE_1X_ACPI request {};
            minimum = sizeof(request);
            if (size != minimum)
                return false;
            memcpy(&request, data, size);
            return request.header.version == NVPCF0100_CTRL_DYNAMIC_TABLE_1X_VERSION &&
                   request.header.size == sizeof(request.header) &&
                   request.header.entryCnt == 2 &&
                   request.entries[0] == NVPCF0100_CTRL_DYNAMIC_TABLE_1X_INPUT_CMD_GET_TPP;
        }
        minimum = NVPCF_DYNAMIC_PARAMS_2X_HEADER_SIZE_05 + NVPCF_DYNAMIC_PARAMS_2X_COMMON_SIZE_10;
        const auto *bytes = static_cast<const NvU8 *>(data);
        return size == minimum + NVPCF_DYNAMIC_PARAMS_2X_ENTRY_MAX * NVPCF_DYNAMIC_PARAMS_2X_ENTRY_SIZE_1C &&
               bytes[1] == NVPCF_DYNAMIC_PARAMS_2X_HEADER_SIZE_05 &&
               bytes[2] == NVPCF_DYNAMIC_PARAMS_2X_COMMON_SIZE_10 &&
               bytes[3] == NVPCF_DYNAMIC_PARAMS_2X_ENTRY_SIZE_1C &&
               !bytes[4] &&
               bytes[NVPCF_DYNAMIC_PARAMS_2X_HEADER_SIZE_05] == NVPCF_DYNAMIC_PARAMS_COMMON_2X_INPUT_PARAM0_CMD_GET;
    }
    case NVPCF0100_CTRL_CONFIG_DSM_2X_FUNC_GET_DC_SYSTEM_POWER_LIMITS_TABLE:
        minimum = NVPCF_DC_SYSTEM_POWER_LIMITS_TABLE_1X_HEADER_SIZE_04;
        return v2 && size == minimum + NVPCF_DC_SYSTEM_POWER_LIMITS_TABLE_VERSION_10_MAX_ENTRIES *
                                           NVPCF_DC_SYSTEM_POWER_LIMITS_TABLE_1X_ENTRY_SIZE_11;
    default:
        return false;
    }
}

static bool validPowerReply(OSObject *result, NvU16 minimum, bool prh, bool pcf, NvU32 rev, NvU32 function) {
    const auto *data = OSDynamicCast(OSData, result);
    const auto *number = OSDynamicCast(OSNumber, result);
    const auto *bytes = data ? static_cast<const NvU8 *>(data->getBytesNoCopy()) : nullptr;
    const auto length = data ? data->getLength() : 0;
    if (number) {
        if (minimum > sizeof(NvU32) || (pcf && number->unsigned64BitValue() > UINT32_MAX))
            return false;
    } else if (!bytes || length < minimum) {
        return false;
    }
    if (prh && function == PFM_REQ_HNDLR_FUNC_PSHAREPARAMS) {
        constexpr NvU32 version1 = 0x00010000;
        NvU32 status, version;
        memcpy(&status, bytes, sizeof(status));
        memcpy(&version, bytes + sizeof(status), sizeof(version));
        if (status >= NVHG_ERROR_UNSPECIFIED && status <= NVHG_ERROR_PARM_INVALID)
            return false;
        if (length == kPshareSize)
            return true;
        if (version != version1 || FLD_TEST_DRF(0000_CTRL_PFM_REQ_HNDLR, _PSHARE_PARAMS, _STATUS_PPMD, _TRUE, status))
            return false;
        return length == kPshareCtgpSize ||
               (length == kPshareBaseSize &&
                !FLD_TEST_DRF(0000_CTRL_PFM_REQ_HNDLR, _PSHARE_PARAMS, _STATUS_CTGP, _TRUE, status));
    }
    if (number || length == sizeof(NvU32)) {
        NvU32 value = 0;
        if (number)
            value = number->unsigned32BitValue();
        else
            memcpy(&value, bytes, sizeof(value));
        if (value >= NVHG_ERROR_UNSPECIFIED && value <= NVHG_ERROR_PARM_INVALID)
            return false;
    }
    if (!pcf)
        return true;
    switch (function) {
    case NVPCF0100_CTRL_CONFIG_DSM_2X_FUNC_GET_SUPPORTED:
        return number || length == sizeof(NvU32);
    case NVPCF0100_CTRL_CONFIG_DSM_1X_FUNC_GET_DYNAMIC_PARAMS:
        // RM only populates the 2.x cTGP offset while decoding a controller entry.
        if (rev == NVPCF_2X_ACPI_DSM_REVISION_ID)
            return bytes && bytes[offsetof(DYNAMIC_PARAMS_HEADER_2X_PACKED, entryCount)] != 0;
        return bytes &&
               bytes[0] == NVPCF0100_CTRL_DYNAMIC_TABLE_1X_VERSION &&
               bytes[1] == sizeof(NVPCF0100_CTRL_DYNAMIC_TABLE_1X_HEADER) &&
               bytes[2] == NVPCF0100_CTRL_DYNAMIC_TABLE_1X_ENTRY_MAX;
    case NVPCF0100_CTRL_CONFIG_DSM_2X_FUNC_GET_DC_SYSTEM_POWER_LIMITS_TABLE:
        return bytes && bytes[1] == minimum && bytes[3] && minimum + bytes[2] * bytes[3] <= length;
    default:
        return data != nullptr;
    }
}

static NV_STATUS evaluateDsm(bool runtimeWrite,
                             nv_state_t *nv,
                             const NvU8 *pAcpiDsmGuid,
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
    if (!os_semaphore_may_sleep()) {
        return NV_ERR_NOT_SUPPORTED;
    }
    if (!nv || !pAcpiDsmGuid || !pInParams || inParamSize > 1024U || !pOutData || !pSize) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    const bool nbci = memcmp(pAcpiDsmGuid, &NBCI_DSM_GUID, sizeof(GUID)) == 0;
    const bool optimus = memcmp(pAcpiDsmGuid, &NVOP_DSM_GUID, sizeof(GUID)) == 0;
    const bool jt = memcmp(pAcpiDsmGuid, &JT_DSM_GUID, sizeof(GUID)) == 0;
    const bool prh = memcmp(pAcpiDsmGuid, &PRH_DSM_GUID, sizeof(GUID)) == 0;
    const bool pcf = memcmp(pAcpiDsmGuid, &NVPCF_ACPI_DSM_GUID, sizeof(GUID)) == 0;
    if (pcf != bool(acpiNvpcfDsmFunction))
        return NV_ERR_NOT_SUPPORTED;
    auto *adapter = static_cast<NVRMOpenAdapter *>(nv->os_state);
    if (!adapter || !adapter->pciDevice)
        return NV_ERR_NOT_SUPPORTED;
    constexpr NvU32 ownerWrite = DRF_DEF(OP_FUNC, _OPTIMUSCAPS, _CFG_SPACE_OWNER_WR_EN, _TRUE);
    constexpr NvU32 driver = ownerWrite | DRF_DEF(OP_FUNC, _OPTIMUSCAPS, _CFG_SPACE_OWNER_TARGET, _DRIVER);
    static_assert(driver == 6U && ownerWrite == 4U);
    NvU32 input = 0;
    NvU16 minimum = 0;
    if (optimus || jt) {
        if (!NVRMOpenRegistry::isNotebookChassis() ||
            acpiDsmRev != (jt ? JT_REVISION_ID : NVOP_REVISION_ID) ||
            inParamSize != sizeof(NvU32))
            return NV_ERR_NOT_SUPPORTED;
        minimum = 1;
        if (acpiDsmSubFunction != 0) {
            memcpy(&input, pInParams, sizeof(input));
            if (acpiDsmSubFunction != (jt ? JT_FUNC_CAPS : NVOP_FUNC_OPTIMUSCAPS))
                return NV_ERR_NOT_SUPPORTED;
            if (input && !runtimeWrite) {
                if (jt || __atomic_load_n(&adapter->optimusOwner, __ATOMIC_ACQUIRE) != current_thread())
                    return NV_ERR_NOT_SUPPORTED;
                if (input == driver ? !adapter->runtimeCandidate
                                    : input != ownerWrite || !adapter->nvopCfgOwnerRequested)
                    return NV_ERR_NOT_SUPPORTED;
            }
            minimum = sizeof(NvU32);
        }
    } else if (prh || pcf) {
        if (!NVRMOpenRegistry::isNotebookChassis() ||
            !(pcf ? nvpcfQuery(acpiDsmRev, acpiDsmSubFunction, pInParams, inParamSize, minimum)
                  : prhRequest(acpiDsmRev, acpiDsmSubFunction, pInParams, inParamSize, minimum)))
            return NV_ERR_NOT_SUPPORTED;
    } else {
        if (nbci ? acpiDsmRev != NBCI_REVISION_ID
                 : (memcmp(pAcpiDsmGuid, &NVHG_DSM_GUID, sizeof(GUID)) != 0 || acpiDsmRev != NVHG_REVISION_ID))
            return NV_ERR_NOT_SUPPORTED;
        switch (acpiDsmSubFunction) {
        case NV_NBCI_FUNC_SUPPORT:
        case NV_NBCI_FUNC_PLATCAPS:
        case NV_NBCI_FUNC_DISPLAYSTATUS:
        case NV_NBCI_FUNC_MDTL:
        case NV_NBCI_FUNC_GETOBJBYTYPE:
        case NV_NBCI_FUNC_GETALLOBJS:
        case NV_NBCI_FUNC_GETBACKLIGHT:
            break;
        case NV_NBCI_FUNC_CALLBACKS:
            if (!NVRMOpenRegistry::isNotebookChassis() || !postPowerCallback(pInParams, inParamSize))
                return NV_ERR_NOT_SUPPORTED;
            minimum = sizeof(NvU32);
            break;
        default:
            return NV_ERR_NOT_SUPPORTED;
        }
    }
#ifdef DEBUG
    const bool trace =
        NVRMOpenRegistry::gDebugLogging &&
        (minimum || acpiDsmSubFunction == NV_NBCI_FUNC_SUPPORT || acpiDsmSubFunction == NV_NBCI_FUNC_GETBACKLIGHT);
    const char *guid = pcf ? "NVPCF" : prh ? "PRH" : jt ? "JT" : optimus ? "NVOP" : nbci ? "NBCI" : "NVHG";
#endif
    auto *acpiDev =
        pcf ? NVRMOpenRegistry::copyNpcfDevice(adapter) : NVRMOpenRegistry::findPciAcpiDevice(adapter->pciDevice);
    if (!acpiDev) {
#ifdef DEBUG
        if (trace) {
            NVRM_DBG("_DSM %s rev=0x%x func=0x%x: %s",
                     guid,
                     acpiDsmRev,
                     acpiDsmSubFunction,
                     pcf ? "no active NPCF device" : "no PCI ACPI device");
        }
#endif
        return NV_ERR_NOT_SUPPORTED;
    }
    OSData *arg0 = OSData::withBytes(pAcpiDsmGuid, sizeof(GUID));
    OSNumber *arg1 = OSNumber::withNumber(static_cast<uint64_t>(acpiDsmRev), 32);
    OSNumber *arg2 = OSNumber::withNumber(static_cast<uint64_t>(acpiDsmSubFunction), 32);
    // RM supplies uninitialized output storage for table reads. Never send its contents to AML.
    const bool table =
        pcf && (acpiDsmSubFunction == NVPCF0100_CTRL_CONFIG_DSM_2X_FUNC_GET_SUPPORTED ||
                acpiDsmSubFunction == NVPCF0100_CTRL_CONFIG_DSM_2X_FUNC_GET_STATIC_CONFIG_TABLES ||
                acpiDsmSubFunction == NVPCF0100_CTRL_CONFIG_DSM_2X_FUNC_GET_DC_SYSTEM_POWER_LIMITS_TABLE);
    static const NvU8 emptyTable[NVPCF0100_CTRL_CONFIG_2X_BUFF_SIZE_MAX] {};
    OSData *arg3 = OSData::withBytes(table ? emptyTable : pInParams, inParamSize);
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
    // AML may commit the write even if it returns no usable reply.
    if (optimus && input == driver)
        adapter->nvopCfgOwnerRequested = true;
    if (runtimeWrite && adapter->runtime.state == NVRMRuntimePower::Entering)
        adapter->runtime.nvopPowerDownArmed = true;
    const IOReturn rc = acpiDev->evaluateObject("_DSM", &result, params, 4);
    arg0->release();
    arg1->release();
    arg2->release();
    arg3->release();
    acpiDev->release();
    if (rc != kIOReturnSuccess || !result) {
#ifdef DEBUG
        if (trace) {
            NVRM_DBG("_DSM %s rev=0x%x func=0x%x: evaluate=0x%x result=%s",
                     guid,
                     acpiDsmRev,
                     acpiDsmSubFunction,
                     rc,
                     result ? "discarded" : "null");
        }
#endif
        OSSafeReleaseNULL(result);
        return NV_ERR_NOT_SUPPORTED;
    }
    if (minimum && !validPowerReply(result, minimum, prh, pcf, acpiDsmRev, acpiDsmSubFunction)) {
#ifdef DEBUG
        if (trace) {
            auto *data = OSDynamicCast(OSData, result);
            auto *number = OSDynamicCast(OSNumber, result);
            auto *array = OSDynamicCast(OSArray, result);
            const char *type = data ? "buffer" : number ? "integer" : array ? "package" : "object";
            NvU32 first = number ? number->unsigned32BitValue() : 0;
            if (data && data->getLength() >= sizeof(first) && data->getBytesNoCopy())
                memcpy(&first, data->getBytesNoCopy(), sizeof(first));
            NVRM_DBG("_DSM %s rev=0x%x func=0x%x: invalid %s bytes=%u minimum=%u count=%u low32=0x%08x",
                     guid,
                     acpiDsmRev,
                     acpiDsmSubFunction,
                     type,
                     data ? data->getLength() : 0U,
                     minimum,
                     array ? array->getCount() : 0U,
                     first);
        }
#endif
        if (acpiDsmSubFunction)
            NVRM_LOG("Invalid power _DSM response, revision 0x%x function 0x%x", acpiDsmRev, acpiDsmSubFunction);
        result->release();
        *pSize = 0;
        return NV_ERR_INVALID_DATA;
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
    if (optimus && input && !runtimeWrite && status == NV_OK) {
        NvU32 reply = 0;
        if (*pSize == sizeof(reply))
            memcpy(&reply, pOutData, sizeof(reply));
        if (input == ownerWrite &&
            *pSize == sizeof(reply) &&
            FLD_TEST_DRF(OP_FUNC, _OPTIMUSCAPS, _CFG_SPACE_OWNER_ACTUAL, _SBIOS, reply))
            adapter->nvopCfgOwnerRequested = false;
        adapter->nvopDriverCfgOwner =
            input == driver && FLD_TEST_DRF(OP_FUNC, _OPTIMUSCAPS, _CFG_SPACE_OWNER_ACTUAL, _DRIVER, reply);
        adapter->nvopDynamicPowerCap =
            input == driver &&
            FLD_TEST_DRF(OP_FUNC, _OPTIMUSCAPS, _OPTIMUS_CAPABILITIES, _DYNAMIC_POWER_CONTROL, reply);
    }
    result->release();
#ifdef DEBUG
    if (trace) {
        if (status != NV_OK && !*pSize) {
            NVRM_DBG("_DSM %s rev=0x%x func=0x%x: rejected object extract=0x%x",
                     guid,
                     acpiDsmRev,
                     acpiDsmSubFunction,
                     status);
        } else if (status == NV_OK && acpiDsmSubFunction == NV_NBCI_FUNC_SUPPORT) {
            NvU32 mask[2] {};
            memcpy(mask, pOutData, *pSize < sizeof(mask) ? *pSize : sizeof(mask));
            NVRM_DBG("_DSM %s rev=0x%x func=0x0: bytes=%u low32=0x%08x high32=0x%08x",
                     guid,
                     acpiDsmRev,
                     *pSize,
                     mask[0],
                     mask[1]);
        } else if (status == NV_OK && prh && acpiDsmSubFunction == PFM_REQ_HNDLR_FUNC_PSHAREPARAMS) {
            NvU32 header[2];
            memcpy(header, pOutData, sizeof(header));
            NVRM_DBG("_DSM PRH rev=0x%x func=0x%x: bytes=%u status=0x%08x version=0x%08x",
                     acpiDsmRev,
                     acpiDsmSubFunction,
                     *pSize,
                     header[0],
                     header[1]);
        } else {
            NVRM_DBG("_DSM %s rev=0x%x func=0x%x: extract=0x%x bytes=%u required=%u",
                     guid,
                     acpiDsmRev,
                     acpiDsmSubFunction,
                     status,
                     status == NV_OK ? *pSize : 0U,
                     *pSize);
        }
    }
#endif
    return status;
}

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
    return evaluateDsm(false,
                       nv,
                       pAcpiDsmGuid,
                       acpiDsmRev,
                       acpiNvpcfDsmFunction,
                       acpiDsmSubFunction,
                       pInParams,
                       inParamSize,
                       outStatus,
                       pOutData,
                       pSize);
}
}

bool NVRMOpenRegistry::setNvopPowerDown(NVRMOpenAdapter *adapter, bool arm) {
    auto &power = adapter->runtime;
    if (power.transitionOwner != current_thread() ||
        !power.gcoff ||
        !adapter->nvopDriverCfgOwner ||
        !adapter->nvopDynamicPowerCap ||
        power.state != (arm ? NVRMRuntimePower::Entering : NVRMRuntimePower::Waking))
        return false;
    constexpr NvU32 flags = DRF_DEF(OP_FUNC, _OPTIMUSCAPS, _FLAGS, _PRESENT);
    constexpr NvU32 down = flags | DRF_DEF(OP_FUNC, _OPTIMUSCAPS, _POWER_CONTROL, _POWER_DOWN_DGPU);
    constexpr NvU32 keep = flags | DRF_DEF(OP_FUNC, _OPTIMUSCAPS, _POWER_CONTROL, _DONOT_POWER_DOWN_DGPU);
    static_assert(down == 0x03000001U && keep == 0x02000001U);
    NvU32 input = arm ? down : keep;
    NvU32 reply = 0;
    NvU16 size = sizeof(reply);
    return evaluateDsm(true,
                       &adapter->nv,
                       reinterpret_cast<const NvU8 *>(&NVOP_DSM_GUID),
                       NVOP_REVISION_ID,
                       NV_FALSE,
                       NVOP_FUNC_OPTIMUSCAPS,
                       &input,
                       sizeof(input),
                       nullptr,
                       &reply,
                       &size) == NV_OK &&
           size == sizeof(reply) &&
           FLD_TEST_DRF(OP_FUNC, _OPTIMUSCAPS, _CFG_SPACE_OWNER_ACTUAL, _DRIVER, reply) &&
           FLD_TEST_DRF(OP_FUNC, _OPTIMUSCAPS, _OPTIMUS_CAPABILITIES, _DYNAMIC_POWER_CONTROL, reply);
}

extern "C" {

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
        const auto *entry = OSDynamicCast(OSNumber, entries->getObject(i));
        if (!entry || entry->unsigned64BitValue() > UINT32_MAX) {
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
    if (!ac)
        return NV_ERR_INVALID_ARGUMENT;
    bool plugged = false;
    if (!NVRMOpenRegistry::queryPowerSource(&plugged, nullptr))
        return NV_ERR_NOT_SUPPORTED;
    *ac = plugged ? 1U : 0U;
    return NV_OK;
}

NvBool NV_API_CALL nv_acpi_is_battery_present(void) {
    bool present = false;
    NVRMOpenRegistry::queryPowerSource(nullptr, &present);
    return present ? NV_TRUE : NV_FALSE;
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
NV_STATUS NV_API_CALL nv_revoke_gpu_mappings(nv_state_t *nv) {
    auto *adapter = (nv != nullptr) ? static_cast<NVRMOpenAdapter *>(nv->os_state) : nullptr;
    if (adapter != nullptr && adapter->mmapLock != nullptr) {
        NVScopedLock mappings(adapter->mmapLock);
        NVScopedLock guard(adapter->runtime.lock);
        // A queued idle revocation can arrive after demand has recovered the coarse reference.
        if (adapter->runtime.timer &&
            !adapter->runtime.systemTakeover &&
            adapter->runtime.state == NVRMRuntimePower::Active)
            return NV_OK;
        adapter->safeToMmap = false;
        adapter->allMappingsRevoked = true;
        __asm__ __volatile__("mfence" ::: "memory");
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
        adapter->safeToMmap = safe && !__atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE);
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
    NVRMOpenRegistry::runtimeIdle(static_cast<NVRMOpenAdapter *>(nv->os_state));
    return NV_OK;
}
NV_STATUS NV_API_CALL nv_indicate_not_idle(nv_state_t *nv) {
    return NVRMOpenRegistry::runtimeBusy(static_cast<NVRMOpenAdapter *>(nv->os_state), false);
}
void NV_API_CALL nv_idle_holdoff(nv_state_t *nv) {
    NVRMOpenRegistry::runtimeBusy(static_cast<NVRMOpenAdapter *>(nv->os_state), true);
}
NvBool NV_API_CALL nv_dynamic_power_available(nv_state_t *nv) {
    auto *adapter = nv ? static_cast<NVRMOpenAdapter *>(nv->os_state) : nullptr;
    return adapter && adapter->runtime.timer ? NV_TRUE : NV_FALSE;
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
void NV_API_CALL nv_get_updated_emu_seg(NvU32 *start, NvU32 *end) {
    (void)start;
    (void)end;
}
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
NvBool NV_API_CALL nv_is_chassis_notebook(void) { return NVRMOpenRegistry::isNotebookChassis() ? NV_TRUE : NV_FALSE; }
void NV_API_CALL nv_allow_runtime_suspend(nv_state_t *nv) {
    NVRMOpenRegistry::allowRuntimeSuspend(static_cast<NVRMOpenAdapter *>(nv->os_state), true);
}
void NV_API_CALL nv_disallow_runtime_suspend(nv_state_t *nv) {
    NVRMOpenRegistry::allowRuntimeSuspend(static_cast<NVRMOpenAdapter *>(nv->os_state), false);
}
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
