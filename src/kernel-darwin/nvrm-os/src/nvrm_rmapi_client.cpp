//
// nvrm_rmapi_client.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <string.h>

#include <libkern/OSAtomic.h>
#include <kern/clock.h>
#include <kern/thread.h>
#include <kern/sched_prim.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>

#include "NVRMOpen/NVRMOpenInternal.hpp"

extern "C" {
extern NvBool NV_API_CALL os_is_administrator(void);
#include <os/nv_memory_type.h>
#include <nvos.h>
#include <nv-kernel-rmapi-ops.h>
#include <nvmisc.h>
#include <alloc/alloc_channel.h>
#include <class/cl0000.h>
#include <class/cl0002.h>
#include <class/cl0005.h>
#include <class/cl003e.h>
#include <class/cl0040.h>
#include <class/cl0070.h>
#include <class/cl0071.h>
#include <class/cl0073.h>
#include <class/cl0076.h>
#include <class/cl0080.h>
#include <class/cl2080.h>
#include <class/cl402c.h>
#include <class/cl50a0.h>
#include <class/cl9010.h>
#include <class/cl90f1.h>
#include <class/cla06c.h>
#include <class/clb0b5sw.h>
#include <class/clc5b5.h>
#include <class/clc361.h>
#include <class/clc461.h>
#include <class/clc561.h>
#include <class/clc661.h>
#include <class/clc761.h>
#include <class/clc46f.h>
#include <class/clc56f.h>
#include <class/clc86f.h>
#include <class/clc96f.h>
#include <class/clca6f.h>
#include <ctrl/ctrl0000/ctrl0000gpu.h>
#include <ctrl/ctrl0000/ctrl0000system.h>
#include <ctrl/ctrl0000/ctrl0000unix.h>
#include <ctrl/ctrl0073/ctrl0073specific.h>
#include <ctrl/ctrl0073/ctrl0073system.h>
#include <ctrl/ctrl0073/ctrl0073dp.h>
#include <ctrl/ctrl0080/ctrl0080dma.h>
#include <ctrl/ctrl0080/ctrl0080fb.h>
#include <ctrl/ctrl0080/ctrl0080fifo.h>
#include <ctrl/ctrl0080/ctrl0080gpu.h>
#include <ctrl/ctrl2080/ctrl2080bios.h>
#include <ctrl/ctrl2080/ctrl2080ce.h>
#include <ctrl/ctrl2080/ctrl2080event.h>
#include <ctrl/ctrl2080/ctrl2080fb.h>
#include <ctrl/ctrl2080/ctrl2080fifo.h>
#include <ctrl/ctrl2080/ctrl2080gpu.h>
#include <ctrl/ctrl2080/ctrl2080gr.h>
#include <ctrl/ctrl2080/ctrl2080perf.h>
#include <ctrl/ctrl2080/ctrl2080gpumon.h>
#include <ctrl/ctrl2080/ctrl2080clk.h>
#include <ctrl/ctrl2080/ctrl2080thermal.h>
#include <ctrl/ctrl402c.h>
#include <ctrl/ctrl9010.h>
#include <ctrl/ctrl906f.h>
#include <ctrl/ctrla06c.h>
#include <ctrl/ctrla06f/ctrla06fgpfifo.h>
#include <ctrl/ctrlc36f.h>
#include <swref/published/turing/tu102/dev_mmu.h>
#define RUSD_CUSTOM_INTRINSICS 1
static inline void RusdFenceFunction(void) { __atomic_thread_fence(__ATOMIC_ACQUIRE); }
static inline void RusdCopyFunction(void *pDst, const void *pSrc, NvLength size) { memcpy(pDst, pSrc, size); }
#include <class/cl00de.h>
#include <ctrl/ctrl00de.h>
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wshorten-64-to-32"
#include <nvkms-kapi-private.h>
#pragma clang diagnostic pop
}

struct NVRMPendingUnmap {
    NVRMPendingUnmap *next;
    NVRMVASpaceHandle *vaspace;
    NVRMMemoryHandle *memory;
    uint64_t gpuVa;
};

struct NVRMVaReservation {
    uint64_t base;
    uint64_t length;
    uint64_t mappedVa;
    NvHandle hVirtual;
    NvHandle hMapped;
};

static constexpr uint32_t kVaReservationCount = 8;

struct NVRMVASpaceHandle {
    NVRMVASpaceHandle *nextDeferred;
    volatile SInt32 refCount;
    volatile SInt32 mappings;
    NvHandle hVASpace;
    NvHandle hVirtMem;
    uint64_t vaBase;
    uint64_t vaSize;
    IOLock *reservationLock;
    uint32_t nextReservation;
    NVRMVaReservation reservations[kVaReservationCount];
#ifdef DEBUG
    uint64_t reservationAttempts;
    uint64_t reservedBinds;
#endif
};

struct NVRMDisplaySurfaceHandle {
    NVRMDisplaySurfaceHandle *nextDeferred;
    uint64_t generation;
    struct NvKmsKapiMemory *mem;
    struct NvKmsKapiSurface *surf;
    NVRMMemoryHandle *backingRmMem;
    uint32_t width;
    uint32_t height;
    uint32_t pitch;
    uint32_t pixelFormat;
    uint8_t blockLinear;
    uint8_t log2GobsPerBlockY;
    bool swapRB;
    bool isFp16;
    volatile SInt32 refCount;
};

struct NVRMMemoryHandle {
    NVRMMemoryHandle *nextDeferred;
    IODMACommand *dma;
    void *wire;
    void (*releaseWire)(void *);
    NvHandle hMemory;
    void *kernelCpuAddr;
    uint64_t sizeBytes;
    uint64_t physOrDmaAddr;
    uint64_t bar1BusAddr;
    uint64_t bar1AccountedBytes;
    uint32_t flags;
    uint32_t pageCount;
    uint32_t pteKind;
    volatile SInt32 refCount;
    volatile SInt32 mappings;
    bool imported;
    bool smallPages;
};

struct NVRMVaSpan {
    uint64_t gpuVa;
    uint64_t length;
    NVRMMemoryHandle *memory;
};

struct NVRMVaRangeHandle {
    NVRMVaRangeHandle *nextDeferred;
    NVRMVASpaceHandle *vaspace;
    NvHandle hVirtual;
    uint64_t base;
    uint64_t size;
    uint32_t flags;
    IOLock *lock;
    NVRMVaSpan *spans;
    uint32_t spanCount;
    uint32_t spanCap;
};

struct NVRMChannelHandle {
    NVRMVASpaceHandle *vaspace;
    NVRMOpenAdapter *adapter;
    NvHandle hTsg;
    NvHandle hChannel;
    NvHandle hErrorMem;
    NvHandle hErrorCtxDma;
    NvHandle hPushbufMem;
    NvHandle hPushbufVirt;
    NvHandle hUserdMem;
    NVRMChannelHandle *nextDeferred;
    NVRMMemoryHandle *zcullMemory;
    uint64_t zcullMapBase;
    NVRMMemoryHandle *interlockMemory;
    uint64_t interlockVa;
    bool zcullReady;
    NvHandle hEngineObjs[6];
    uint32_t engineObjCount;
    NvHandle hVirtCtx;
    NvHandle hVaspace;
    void *errorCpuAddr;
    uint64_t errorGpuVa;
    void *pushbufMapCpu;
    uint64_t pushbufBaseGpuVa;
    uint64_t gpfifoGpuVa;
    void *gpfifoCpuAddr;
    uint32_t gpfifoEntries;
    uint64_t pushbufGpuVa;
    uint32_t *pushbufCpuAddr;
    uint32_t pushbufDwords;
    volatile uint32_t *userdCpuAddr;
    volatile uint32_t *doorbellCpuAddr;
    volatile uint32_t *workSubmitTokenNotif;
    uint32_t doorbellToken;
    uint32_t clsGpfifo;
    uint32_t engineType;
    uint32_t priorityLevel;
    NvU32 nvEngine;
};

namespace NVRMOpenRegistry {

static constexpr uint32_t kChannelPushbufBytes = 256U * 1024U;
static constexpr uint32_t kErrorNotifierBytes = 4096U;
static constexpr uint64_t kSmallPageSizeBytes = 4ULL << 10;
static constexpr uint64_t kBigPageSizeBytes = NV_VASPACE_BIG_PAGE_SIZE_64K;
static_assert(kOfflineRangeBytes == kBigPageSizeBytes);
static constexpr uint64_t kBigPageMask = kBigPageSizeBytes - 1u;
static constexpr uint64_t kHugePageSizeBytes = 2ULL << 20;
static constexpr uint64_t kHugePageMask = kHugePageSizeBytes - 1ULL;

static NV_STATUS rmAllocObj(
    NvHandle hRoot, NvHandle hParent, NvHandle hObject, NvV32 hClass, void *params, NvU32 paramsSize) {
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV04_ALLOC;
    ops.params.alloc.status = NV_ERR_GENERIC;
    ops.params.alloc.hRoot = hRoot;
    ops.params.alloc.hObjectParent = hParent;
    ops.params.alloc.hObjectNew = hObject;
    ops.params.alloc.hClass = hClass;
    ops.params.alloc.pAllocParms = NV_PTR_TO_NvP64(params);
    ops.params.alloc.paramsSize = paramsSize;
    rm_kernel_rmapi_op(nullptr, &ops);
    return ops.params.alloc.status;
}

static NV_STATUS rmAllocMem64(
    NvHandle hRoot, NvHandle hParent, NvHandle hMemory, NvV32 hClass, NvU32 flags, void **outAddr, NvU64 *inOutLimit) {
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV01_ALLOC_MEMORY;
    ops.params.allocMemory64.status = NV_ERR_GENERIC;
    ops.params.allocMemory64.hRoot = hRoot;
    ops.params.allocMemory64.hObjectParent = hParent;
    ops.params.allocMemory64.hObjectNew = hMemory;
    ops.params.allocMemory64.hClass = hClass;
    ops.params.allocMemory64.flags = flags;
    ops.params.allocMemory64.pMemory = NV_PTR_TO_NvP64((outAddr != nullptr) ? *outAddr : nullptr);
    ops.params.allocMemory64.limit = (inOutLimit != nullptr) ? *inOutLimit : 0;
    rm_kernel_rmapi_op(nullptr, &ops);
    if (ops.params.allocMemory64.status == NV_OK) {
        if (outAddr != nullptr) {
            *outAddr = NvP64_VALUE(ops.params.allocMemory64.pMemory);
        }
        if (inOutLimit != nullptr) {
            *inOutLimit = ops.params.allocMemory64.limit;
        }
    }
    return ops.params.allocMemory64.status;
}

static NV_STATUS rmAllocCtxDma(
    NvHandle hClient, NvHandle hDma, NvV32 hClass, NvU32 flags, NvHandle hMemory, NvU64 offset, NvU64 limit) {
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV04_ALLOC_CONTEXT_DMA;
    ops.params.allocContextDma2.status = NV_ERR_GENERIC;
    ops.params.allocContextDma2.hObjectParent = hClient;
    ops.params.allocContextDma2.hObjectNew = hDma;
    ops.params.allocContextDma2.hClass = hClass;
    ops.params.allocContextDma2.flags = flags;
    ops.params.allocContextDma2.hMemory = hMemory;
    ops.params.allocContextDma2.offset = offset;
    ops.params.allocContextDma2.limit = limit;
    rm_kernel_rmapi_op(nullptr, &ops);
    return ops.params.allocContextDma2.status;
}

static NV_STATUS rmControl(NvHandle hClient, NvHandle hObject, NvV32 cmd, void *params, NvU32 paramsSize) {
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV04_CONTROL;
    ops.params.control.status = NV_ERR_GENERIC;
    ops.params.control.hClient = hClient;
    ops.params.control.hObject = hObject;
    ops.params.control.cmd = cmd;
    ops.params.control.params = NV_PTR_TO_NvP64(params);
    ops.params.control.paramsSize = paramsSize;
    rm_kernel_rmapi_op(nullptr, &ops);
    return ops.params.control.status;
}

NV_STATUS rmSyncPowerSource(NVRMOpenAdapter *adapter, bool ac) {
    const NvU32 source = ac ? NV2080_CTRL_PERF_POWER_SOURCE_AC : NV2080_CTRL_PERF_POWER_SOURCE_BATTERY;
    NV2080_CTRL_PERF_GET_POWERSTATE_PARAMS current {};
    const auto rc = rmControl(
        adapter->rmClient, adapter->rmSubDevice, NV2080_CTRL_CMD_PERF_GET_POWERSTATE, &current, sizeof(current));
    if (rc != NV_OK)
        return rc;
    if (current.powerStateInfo.powerState != NV2080_CTRL_PERF_POWER_SOURCE_AC &&
        current.powerStateInfo.powerState != NV2080_CTRL_PERF_POWER_SOURCE_BATTERY)
        return NV_ERR_INVALID_DATA;
    if (current.powerStateInfo.powerState == source)
        return NV_OK;
    NV2080_CTRL_PERF_SET_POWERSTATE_PARAMS request {};
    request.powerStateInfo.powerState = source;
    return rmControl(
        adapter->rmClient, adapter->rmSubDevice, NV2080_CTRL_CMD_PERF_SET_POWERSTATE, &request, sizeof(request));
}

NV_STATUS rmReadCurrentPstate(NVRMOpenAdapter *adapter, uint32_t *pstate) {
    if (!__atomic_load_n(&adapter->rmClientReady, __ATOMIC_ACQUIRE))
        return NV_ERR_INVALID_STATE;
    NV2080_CTRL_PERF_GET_CURRENT_PSTATE_PARAMS params {};
    const auto rc = rmControl(
        adapter->rmClient, adapter->rmSubDevice, NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE, &params, sizeof(params));
    if (rc == NV_OK && pstate)
        *pstate = params.currPstate;
    return rc;
}

#ifdef DEBUG
void rmProbeNvpcf(NVRMOpenAdapter *adapter) {
    using Params = NV0000_CTRL_SYSTEM_NVPCF_GET_POWER_MODE_INFO_PARAMS;
    auto *info = static_cast<Params *>(IOMallocZero(sizeof(Params)));
    if (!info)
        return;
    const auto query = [&](NvU32 function) {
        info->gpuId = adapter->nv.gpu_id;
        info->subFunc = function;
        return rmControl(adapter->rmClient,
                         adapter->rmClient,
                         NV0000_CTRL_CMD_SYSTEM_NVPCF_GET_POWER_MODE_INFO,
                         info,
                         sizeof(*info));
    };
    auto status = query(NVPCF0100_CTRL_CONFIG_DSM_2X_FUNC_GET_SUPPORTED_CASE);
    const bool v2 = status != NV_ERR_NOT_SUPPORTED;
    if (!v2) {
        memset(info, 0, sizeof(*info));
        status = query(NVPCF0100_CTRL_CONFIG_DSM_1X_FUNC_GET_SUPPORTED_CASE);
    }
    const auto supported = status == NV_OK ? info->supportedFuncs : 0U;
    NVRM_DBG("GPU %u NVPCF %ux discovery=0x%x functions=0x%x", adapter->info.gpuIndex, v2 ? 2U : 1U, status, supported);
    if (status == NV_OK && (supported & NVBIT(NVPCF0100_CTRL_CONFIG_DSM_2X_FUNC_GET_STATIC_CONFIG_TABLES))) {
        status = query(v2 ? NVPCF0100_CTRL_CONFIG_DSM_2X_FUNC_GET_STATIC_CASE
                          : NVPCF0100_CTRL_CONFIG_DSM_1X_FUNC_GET_STATIC_CASE);
        NVRM_DBG("GPU %u NVPCF static=0x%x table=0x%x boostController=%u cpuTdpControl=%u mode=%u",
                 adapter->info.gpuIndex,
                 status,
                 info->version,
                 info->bIsBoostController,
                 v2 && (supported & NVBIT(NVPCF0100_CTRL_CONFIG_DSM_2X_FUNC_CPU_TDP_LIMIT_CONTROL)),
                 info->cpuTdpControlType);
        if (status == NV_OK && (supported & NVBIT(NVPCF0100_CTRL_CONFIG_DSM_2X_FUNC_GET_DYNAMIC_PARAMS))) {
            status = query(v2 ? NVPCF0100_CTRL_CONFIG_DSM_2X_FUNC_GET_DYNAMIC_CASE
                              : NVPCF0100_CTRL_CONFIG_DSM_1X_FUNC_GET_DYNAMIC_CASE);
            if (v2) {
                NVRM_DBG("GPU %u NVPCF dynamic=0x%x AC=%u DC=%u cTGP offsets(mW)=%d/%d",
                         adapter->info.gpuIndex,
                         status,
                         info->bEnableForAC,
                         info->bEnableForDC,
                         info->ctgpOffsetmW,
                         info->ctgpBattOffsetmW);
            } else {
                NVRM_DBG("GPU %u NVPCF dynamic=0x%x TPP=%u ratedTGP=%u",
                         adapter->info.gpuIndex,
                         status,
                         info->tpp,
                         info->ratedTgp);
            }
        }
    }
    if (v2 && (supported & NVBIT(NVPCF0100_CTRL_CONFIG_DSM_2X_FUNC_GET_DC_SYSTEM_POWER_LIMITS_TABLE))) {
        status = query(NVPCF0100_CTRL_CONFIG_DSM_2X_FUNC_GET_DC_SYSTEM_POWER_LIMITS_CASE);
        NVRM_DBG("GPU %u NVPCF battery limits=0x%x table=0x%x",
                 adapter->info.gpuIndex,
                 status,
                 info->sysPwrLimitsTableVersion);
    }
    IOFree(info, sizeof(*info));
}
#endif

static NV_STATUS rmFreeObj(NvHandle hRoot, NvHandle hParent, NvHandle hObject) {
    if (hObject == 0) {
        return NV_OK;
    }
    if (hRoot == 0) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV01_FREE;
    ops.params.free.status = NV_ERR_GENERIC;
    ops.params.free.hRoot = hRoot;
    ops.params.free.hObjectParent = hParent;
    ops.params.free.hObjectOld = hObject;
    rm_kernel_rmapi_op(nullptr, &ops);
    return ops.params.free.status;
}

static NV_STATUS rmMapMem(
    NvHandle hClient, NvHandle hDevice, NvHandle hMemory, NvU64 offset, NvU64 length, void **outAddr, NvU32 flags) {
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV04_MAP_MEMORY;
    ops.params.mapMemory.status = NV_ERR_GENERIC;
    ops.params.mapMemory.hClient = hClient;
    ops.params.mapMemory.hDevice = hDevice;
    ops.params.mapMemory.hMemory = hMemory;
    ops.params.mapMemory.offset = offset;
    ops.params.mapMemory.length = length;
    ops.params.mapMemory.flags = flags;
    rm_kernel_rmapi_op(nullptr, &ops);
    if (ops.params.mapMemory.status == NV_OK && outAddr != nullptr) {
        *outAddr = NvP64_VALUE(ops.params.mapMemory.pLinearAddress);
    }
    return ops.params.mapMemory.status;
}

static NV_STATUS rmUnmapMem(NvHandle hClient, NvHandle hDevice, NvHandle hMemory, void *linearAddr, NvU32 flags) {
    if (hClient == 0 || hMemory == 0 || linearAddr == nullptr) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV04_UNMAP_MEMORY;
    ops.params.unmapMemory.status = NV_ERR_GENERIC;
    ops.params.unmapMemory.hClient = hClient;
    ops.params.unmapMemory.hDevice = hDevice;
    ops.params.unmapMemory.hMemory = hMemory;
    ops.params.unmapMemory.pLinearAddress = NV_PTR_TO_NvP64(linearAddr);
    ops.params.unmapMemory.flags = flags;
    rm_kernel_rmapi_op(nullptr, &ops);
    return ops.params.unmapMemory.status;
}

static NV_STATUS rmMapMemDmaEx(NvHandle hClient,
                               NvHandle hDevice,
                               NvHandle hDma,
                               NvHandle hMemory,
                               NvU64 offset,
                               NvU64 length,
                               NvU32 flags,
                               NvV32 kindOverride,
                               NvU64 *inOutDmaOffset) {
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV04_MAP_MEMORY_DMA;
    ops.params.mapMemoryDma.status = NV_ERR_GENERIC;
    ops.params.mapMemoryDma.hClient = hClient;
    ops.params.mapMemoryDma.hDevice = hDevice;
    ops.params.mapMemoryDma.hDma = hDma;
    ops.params.mapMemoryDma.hMemory = hMemory;
    ops.params.mapMemoryDma.offset = offset;
    ops.params.mapMemoryDma.length = length;
    ops.params.mapMemoryDma.flags = flags;
    ops.params.mapMemoryDma.kindOverride = kindOverride;
    ops.params.mapMemoryDma.dmaOffset = (inOutDmaOffset != nullptr) ? *inOutDmaOffset : 0;
    rm_kernel_rmapi_op(nullptr, &ops);
    if (ops.params.mapMemoryDma.status == NV_OK && inOutDmaOffset != nullptr) {
        *inOutDmaOffset = ops.params.mapMemoryDma.dmaOffset;
    }
    return ops.params.mapMemoryDma.status;
}

static NV_STATUS rmMapMemDma(NvHandle hClient,
                             NvHandle hDevice,
                             NvHandle hDma,
                             NvHandle hMemory,
                             NvU64 offset,
                             NvU64 length,
                             NvU32 flags,
                             NvU64 *inOutDmaOffset) {
    return rmMapMemDmaEx(hClient, hDevice, hDma, hMemory, offset, length, flags, 0, inOutDmaOffset);
}

static NV_STATUS rmUnmapMemDmaEx(
    NvHandle hClient, NvHandle hDevice, NvHandle hDma, NvHandle hMemory, NvU32 flags, NvU64 dmaOffset, NvU64 size) {
    if (hClient == 0 || hDma == 0 || hMemory == 0 || dmaOffset == 0) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV04_UNMAP_MEMORY_DMA;
    ops.params.unmapMemoryDma.hClient = hClient;
    ops.params.unmapMemoryDma.hDevice = hDevice;
    ops.params.unmapMemoryDma.hDma = hDma;
    ops.params.unmapMemoryDma.hMemory = hMemory;
    ops.params.unmapMemoryDma.flags = flags;
    ops.params.unmapMemoryDma.dmaOffset = dmaOffset;
    ops.params.unmapMemoryDma.size = size;
    ops.params.unmapMemoryDma.status = NV_ERR_GENERIC;
    rm_kernel_rmapi_op(nullptr, &ops);
    return ops.params.unmapMemoryDma.status;
}

static NV_STATUS rmUnmapMemDma(
    NvHandle hClient, NvHandle hDevice, NvHandle hDma, NvHandle hMemory, NvU32 flags, NvU64 dmaOffset) {
    return rmUnmapMemDmaEx(hClient, hDevice, hDma, hMemory, flags, dmaOffset, 0);
}

static constexpr uint64_t kLiveTelemetryCoalesceNs = 100ULL * 1000ULL * 1000ULL;

static uint64_t monotonicNowNs() {
    uint64_t uptime = 0;
    uint64_t ns = 0;
    clock_get_uptime(&uptime);
    absolutetime_to_nanoseconds(uptime, &ns);
    return ns;
}

static bool queryDynamicBar1(NVRMOpenAdapter *adapter, uint64_t &available, uint64_t &largest) {
    auto *params =
        static_cast<NV2080_CTRL_FB_GET_INFO_V2_PARAMS *>(IOMallocZero(sizeof(NV2080_CTRL_FB_GET_INFO_V2_PARAMS)));
    if (!params) {
        return false;
    }
    params->fbInfoListSize = 2;
    params->fbInfoList[0].index = NV2080_CTRL_FB_INFO_INDEX_BAR1_AVAIL_SIZE;
    params->fbInfoList[1].index = NV2080_CTRL_FB_INFO_INDEX_BAR1_MAX_CONTIGUOUS_AVAIL_SIZE;
    const bool ok =
        rmControl(adapter->rmClient, adapter->rmSubDevice, NV2080_CTRL_CMD_FB_GET_INFO_V2, params, sizeof(*params)) ==
        NV_OK;
    if (ok) {
        available = static_cast<uint64_t>(params->fbInfoList[0].data) << 10;
        largest = static_cast<uint64_t>(params->fbInfoList[1].data) << 10;
    }
    IOFree(params, sizeof(*params));
    return ok;
}

#ifdef DEBUG
bool rmGetBar1Usage(
    NVRMOpenAdapter *adapter, uint64_t *reserved, uint64_t *total, uint64_t *available, uint64_t *largest) {
    TelemetryReader guard(adapter);
    if (!guard || !reserved || !total || !available) {
        return false;
    }
    *reserved = __atomic_load_n(&adapter->bar1WcAllocatedBytes, __ATOMIC_ACQUIRE);
    if (largest &&
        gDebugLogging &&
        adapter->rmClientReady &&
        adapter->bar1DynamicBytes &&
        !__atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        uint64_t freeBytes = 0, extent = 0;
        if (queryDynamicBar1(adapter, freeBytes, extent) && extent <= freeBytes) {
            *largest = extent;
        }
    }
    auto *rusd = static_cast<NV00DE_SHARED_DATA *>(__atomic_load_n(&adapter->rmRusdMap, __ATOMIC_ACQUIRE));
    RUSD_BAR1_MEMORY_INFO stats {};
    if (!rusd ||
        !RUSD_READ_DATA(rusd, bar1MemoryInfo, &stats) ||
        !stats.bar1Size ||
        stats.bar1AvailSize > stats.bar1Size) {
        return false;
    }
    *total = static_cast<uint64_t>(stats.bar1Size) << 10;
    *available = static_cast<uint64_t>(stats.bar1AvailSize) << 10;
    return true;
}
#endif

static void readRusdNonPolling(NV00DE_SHARED_DATA *rusd, NVRMGpuTelemetry *outTelemetry) {
    if (rusd == nullptr || outTelemetry == nullptr) {
        return;
    }
    RUSD_PMA_MEMORY_INFO rusdPma {};
    if (RUSD_READ_DATA(rusd, pmaMemoryInfo, &rusdPma) && rusdPma.totalPmaMemory != 0) {
        outTelemetry->totalVramBytes = rusdPma.totalPmaMemory;
        outTelemetry->freeVramBytes = rusdPma.freePmaMemory;
        outTelemetry->validMask |= NVRM_TELEMETRY_VALID_VRAM;
    }
}

static void readRusdClockPower(NV00DE_SHARED_DATA *rusd, NVRMGpuTelemetry *outTelemetry) {
    if (rusd == nullptr || outTelemetry == nullptr) {
        return;
    }
    if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_CLOCKS) == 0) {
        RUSD_CLK_PUBLIC_DOMAIN_INFOS clkInfos {};
        if (RUSD_READ_DATA(rusd, clkPublicDomainInfos, &clkInfos)) {
            const RUSD_CLK_PUBLIC_DOMAIN_INFO &gfx = clkInfos.info[RUSD_CLK_PUBLIC_DOMAIN_GRAPHICS];
            const RUSD_CLK_PUBLIC_DOMAIN_INFO &sm = clkInfos.info[RUSD_CLK_PUBLIC_DOMAIN_SM];
            const RUSD_CLK_PUBLIC_DOMAIN_INFO &mem = clkInfos.info[RUSD_CLK_PUBLIC_DOMAIN_MEMORY];
            uint32_t gpcKHz = (gfx.actualClkKHz != 0U) ? gfx.actualClkKHz : (gfx.targetClkMHz * 1000U);
            if (gpcKHz == 0U) {
                gpcKHz = (sm.actualClkKHz != 0U) ? sm.actualClkKHz : (sm.targetClkMHz * 1000U);
            }
            const uint32_t dramKHz = (mem.actualClkKHz != 0U) ? mem.actualClkKHz : (mem.targetClkMHz * 1000U);
            if (gpcKHz != 0U) {
                outTelemetry->gpcClkKHz = gpcKHz;
                outTelemetry->validMask |= NVRM_TELEMETRY_VALID_CLOCKS;
            }
            if (dramKHz != 0U) {
                outTelemetry->dramClkKHz = dramKHz;
                outTelemetry->validMask |= NVRM_TELEMETRY_VALID_CLOCKS;
            }
        }
    }
    if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_POWER) == 0) {
        RUSD_AVG_POWER_USAGE avg {};
        RUSD_INST_POWER_USAGE inst {};
        RUSD_POWER_POLICY_STATUS policy {};
        RUSD_POWER_LIMITS limits {};
        if (RUSD_READ_DATA(rusd, avgPowerUsage, &avg))
            outTelemetry->avgPowerMilliW = avg.info.averageGpuPower;
        if (RUSD_READ_DATA(rusd, instPowerUsage, &inst))
            outTelemetry->instPowerMilliW = inst.info.instGpuPower;
        if (RUSD_READ_DATA(rusd, powerPolicyStatus, &policy))
            outTelemetry->policyTgpMilliW = policy.info.tgpmW;
        if (RUSD_READ_DATA(rusd, powerLimitGpu, &limits)) {
            outTelemetry->enforcedLimitMilliW = limits.info.enforcedmW;
            outTelemetry->requestedLimitMilliW = limits.info.requestedmW;
        }
        if (outTelemetry->avgPowerMilliW ||
            outTelemetry->instPowerMilliW ||
            outTelemetry->policyTgpMilliW ||
            outTelemetry->enforcedLimitMilliW ||
            outTelemetry->requestedLimitMilliW)
            outTelemetry->validMask |= NVRM_TELEMETRY_VALID_POWER;
    }
    if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_THROTTLE) == 0) {
        // Copy only the 16-byte header prefix to avoid placing the 1.8 KiB violation table on the kernel stack.
        struct RusdThrottlePrefix {
            NvU64 lastModifiedTimestamp;
            NvU32 reasonMask;
        };
        static_assert(offsetof(RUSD_CLK_THROTTLE_INFO, lastModifiedTimestamp) ==
                      offsetof(RusdThrottlePrefix, lastModifiedTimestamp));
        static_assert(offsetof(RUSD_CLK_THROTTLE_INFO, reasonMask) == offsetof(RusdThrottlePrefix, reasonMask));
        static_assert(sizeof(RusdThrottlePrefix) <= sizeof(RUSD_CLK_THROTTLE_INFO));
        RusdThrottlePrefix throttle {};
        if (RUSD_READ_DATA(rusd, clkThrottleInfo, &throttle)) {
            outTelemetry->throttleReasons = throttle.reasonMask;
            outTelemetry->validMask |= NVRM_TELEMETRY_VALID_THROTTLE;
        }
    }
}

static bool disableRusdPollingLocked(NVRMOpenAdapter *adapter) {
    // A failed mask update restores the previous request in RM.
    NV00DE_CTRL_REQUEST_DATA_POLL_PARAMS off {};
    for (unsigned attempt = 0; attempt < 2; ++attempt) {
        if (rmControl(adapter->rmClient, adapter->rmRusd, NV00DE_CTRL_CMD_REQUEST_DATA_POLL, &off, sizeof(off)) ==
            NV_OK) {
            adapter->rusdDisablePending = false;
            return true;
        }
    }
    adapter->rusdDisablePending = true;
    adapter->rmLiveTelemetryNs = 0;
    return false;
}

IOReturn rmQueryTelemetry(NVRMOpenAdapter *adapter, NVRMGpuTelemetry *outTelemetry, bool queryLive) {
    if (adapter == nullptr || outTelemetry == nullptr) {
        return kIOReturnBadArgument;
    }
    memset(outTelemetry, 0, sizeof(*outTelemetry));
    TelemetryReader guard(adapter);
    if (!guard ||
        !__atomic_load_n(&adapter->rmClientReady, __ATOMIC_ACQUIRE) ||
        adapter->rmSubDevice == 0 ||
        __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }

    // Shutdown detaches this mapping under the same lock, including for passive PMA readers.
    auto *rusd = static_cast<NV00DE_SHARED_DATA *>(__atomic_load_n(&adapter->rmRusdMap, __ATOMIC_ACQUIRE));
    if (!queryLive) {
        readRusdNonPolling(rusd, outTelemetry);
        return kIOReturnSuccess;
    }
    if (adapter->rusdDisablePending && !disableRusdPollingLocked(adapter))
        return kIOReturnIOError;

    const uint64_t nowNs = monotonicNowNs();
    // Coalesce back-to-back statistics reads within 100 ms to avoid duplicate on-demand RPCs.
    if (adapter->rmLiveTelemetryNs != 0 &&
        nowNs >= adapter->rmLiveTelemetryNs &&
        (nowNs - adapter->rmLiveTelemetryNs) < kLiveTelemetryCoalesceNs) {
        *outTelemetry = adapter->rmLiveTelemetryCache;
        readRusdNonPolling(rusd, outTelemetry);
        return kIOReturnSuccess;
    }

    const NvHandle hClient = adapter->rmClient;
    const NvHandle hSubDevice = adapter->rmSubDevice;

    // Query live P-state, clocks, temperature, power, and utilization strictly on demand.
    if (rmReadCurrentPstate(adapter, &outTelemetry->currentPstate) == NV_OK)
        outTelemetry->validMask |= NVRM_TELEMETRY_VALID_PSTATE;

    if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_CLOCKS) == 0 && !adapter->pmumonClkUnsupported) {
        auto *clk = static_cast<NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_GET_SAMPLES_PARAMS *>(
            IOMallocZero(sizeof(NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_GET_SAMPLES_PARAMS)));
        if (clk != nullptr) {
            clk->super.retrievalMode = NV2080_CTRL_PMUMON_RETRIEVAL_MODE_LATEST_SAMPLE_ONLY;
            const NV_STATUS clkSt =
                rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_CLK_PMUMON_CLK_DOMAINS_GET_SAMPLES, clk, sizeof(*clk));
            if (clkSt == NV_ERR_NOT_SUPPORTED) {
                adapter->pmumonClkUnsupported = true;
            } else if (clkSt == NV_OK && clk->super.numSamples > 0) {
                const uint32_t numSamples = clk->super.numSamples;
                const uint32_t last = (numSamples <= NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_SAMPLE_COUNT)
                                          ? (numSamples - 1U)
                                          : (NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_SAMPLE_COUNT - 1U);
                const NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_SAMPLE &s = clk->samples[last];
                if (s.activeGpcClkFreqKHz != NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_SAMPLE_INVALID &&
                    s.activeGpcClkFreqKHz != 0U) {
                    outTelemetry->gpcClkKHz = s.activeGpcClkFreqKHz;
                    outTelemetry->validMask |= NVRM_TELEMETRY_VALID_CLOCKS;
                } else if (s.gpcClkFreqKHz != NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_SAMPLE_INVALID &&
                           s.gpcClkFreqKHz != 0U) {
                    outTelemetry->gpcClkKHz = s.gpcClkFreqKHz;
                    outTelemetry->validMask |= NVRM_TELEMETRY_VALID_CLOCKS;
                }
                if (s.dramClkFreqKHz != NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_SAMPLE_INVALID && s.dramClkFreqKHz != 0U) {
                    outTelemetry->dramClkKHz = s.dramClkFreqKHz;
                    outTelemetry->validMask |= NVRM_TELEMETRY_VALID_CLOCKS;
                }
            }
            IOFree(clk, sizeof(NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_GET_SAMPLES_PARAMS));
        }
    }

    if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_TEMP) == 0) {
        auto *th = static_cast<NV2080_CTRL_THERMAL_SYSTEM_EXECUTE_V2_PARAMS *>(
            IOMallocZero(sizeof(NV2080_CTRL_THERMAL_SYSTEM_EXECUTE_V2_PARAMS)));
        if (th != nullptr) {
            th->clientAPIVersion = THERMAL_SYSTEM_API_VER;
            th->clientAPIRevision = THERMAL_SYSTEM_API_REV;
            th->clientInstructionSizeOf = sizeof(NV2080_CTRL_THERMAL_SYSTEM_INSTRUCTION);
            th->executeFlags = NV2080_CTRL_THERMAL_SYSTEM_EXECUTE_FLAGS_DEFAULT;
            th->instructionListSize = 1U;
            th->instructionList[0].opcode = NV2080_CTRL_THERMAL_SYSTEM_GET_STATUS_SENSOR_READING_OPCODE;
            th->instructionList[0].operands.getStatusSensorReading.sensorIndex = 0U;
            if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2, th, sizeof(*th)) == NV_OK &&
                th->instructionList[0].executed &&
                th->instructionList[0].result == NV_OK) {
                outTelemetry->gpuTempMilliC = th->instructionList[0].operands.getStatusSensorReading.value * 1000;
                outTelemetry->validMask |= NVRM_TELEMETRY_VALID_TEMP;
            }
            IOFree(th, sizeof(NV2080_CTRL_THERMAL_SYSTEM_EXECUTE_V2_PARAMS));
        }
    }

    if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_UTIL) == 0 && !adapter->gpumonUtilUnsupported) {
        auto *util = static_cast<NV2080_CTRL_PERF_GET_GPUMON_PERFMON_UTIL_SAMPLES_V2_PARAMS *>(
            IOMallocZero(sizeof(NV2080_CTRL_PERF_GET_GPUMON_PERFMON_UTIL_SAMPLES_V2_PARAMS)));
        if (util != nullptr) {
            util->type = NV2080_CTRL_GPUMON_SAMPLE_TYPE_PERFMON_UTIL;
            util->bufSize = NV2080_CTRL_PERF_GPUMON_PERFMON_UTIL_BUFFER_SIZE;
            const NV_STATUS utilSt = rmControl(
                hClient, hSubDevice, NV2080_CTRL_CMD_PERF_GET_GPUMON_PERFMON_UTIL_SAMPLES_V2, util, sizeof(*util));
            if (utilSt == NV_ERR_NOT_SUPPORTED) {
                adapter->gpumonUtilUnsupported = true;
            } else if (utilSt == NV_OK) {
                // Scan the full ring by timestamp rather than count, which GSP-RM may leave zero.
                uint64_t bestTs = 0;
                uint32_t bestIdx = NV2080_CTRL_PERF_GPUMON_SAMPLE_COUNT_PERFMON_UTIL;
                for (uint32_t i = 0; i < NV2080_CTRL_PERF_GPUMON_SAMPLE_COUNT_PERFMON_UTIL; ++i) {
                    const uint64_t ts = util->samples[i].base.timeStamp;
                    if (ts != 0 && ts >= bestTs) {
                        bestTs = ts;
                        bestIdx = i;
                    }
                }
                if (bestIdx < NV2080_CTRL_PERF_GPUMON_SAMPLE_COUNT_PERFMON_UTIL) {
                    // GPUMON engine util is reported in units of pct * 100.
                    const auto percent = [](uint32_t raw) { return raw >= 10000U ? 100U : raw / 100U; };
                    const auto &sample = util->samples[bestIdx];
                    outTelemetry->gpuUtilPct = percent(sample.gr.util);
                    outTelemetry->memUtilPct = percent(sample.fb.util);
                    outTelemetry->nvdecUtilPct = percent(sample.nvdec.util);
                    outTelemetry->nvencUtilPct = percent(sample.nvenc.util);
                    outTelemetry->validMask |= NVRM_TELEMETRY_VALID_UTIL;
                }
            }
            IOFree(util, sizeof(NV2080_CTRL_PERF_GET_GPUMON_PERFMON_UTIL_SAMPLES_V2_PARAMS));
        }
    }

    if (adapter->rmRusd != 0 && rusd != nullptr && !adapter->rusdPollUnsupported) {
        uint64_t wantMask = 0ULL;
        if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_CLOCKS) == 0) {
            wantMask |= NV00DE_RUSD_POLL_CLOCK;
        }
        if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_POWER) == 0) {
            wantMask |= NV00DE_RUSD_POLL_POWER;
        }
        if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_THROTTLE) == 0) {
            wantMask |= NV00DE_RUSD_POLL_PERF;
        }
        if (wantMask != 0ULL) {
            NV00DE_CTRL_REQUEST_DATA_POLL_PARAMS pollOn {};
            pollOn.polledDataMask = wantMask;
            const NV_STATUS pollSt =
                rmControl(hClient, adapter->rmRusd, NV00DE_CTRL_CMD_REQUEST_DATA_POLL, &pollOn, sizeof(pollOn));
            if (pollSt == NV_ERR_NOT_SUPPORTED) {
                adapter->rusdPollUnsupported = true;
            } else if (pollSt == NV_OK) {
                readRusdClockPower(rusd, outTelemetry);
                if (!disableRusdPollingLocked(adapter)) {
                    memset(outTelemetry, 0, sizeof(*outTelemetry));
                    NVRM_LOG("Failed to stop on-demand RUSD polling");
                    return kIOReturnIOError;
                }
            }
        }
    }

    readRusdNonPolling(rusd, outTelemetry);
#ifdef DEBUG
    if (gDebugLogging && adapter->mobileConfig && isNotebookChassis())
        outTelemetry->validMask |= NVRM_TELEMETRY_NOTEBOOK_DIAGNOSTICS;
#endif
    adapter->rmLiveTelemetryCache = *outTelemetry;
    adapter->rmLiveTelemetryNs = monotonicNowNs();
    return kIOReturnSuccess;
}

static void rmNonStallCallback(void *arg1, void *arg2, NvHandle hEvent, NvU32 data, NvU32 status) {
    (void)arg2;
    (void)hEvent;
    (void)data;
    (void)status;
    auto *adapter = static_cast<NVRMOpenAdapter *>(arg1);
    if (adapter != nullptr) {
        __atomic_fetch_add(&adapter->fifoNotifySeq, 1U, __ATOMIC_RELEASE);
        notifyAdapterEvents(adapter, NVRM_EVENT_MASK_FIFO_COMPLETE);
    }
}

static void rmRcErrorCallback(void *arg1, void *arg2, NvHandle hEvent, NvU32 data, NvU32 status) {
    (void)arg2;
    (void)hEvent;
    (void)status;
    auto *adapter = static_cast<NVRMOpenAdapter *>(arg1);
    if (adapter != nullptr) {
        NVRM_LOG("RC error notification received (xid=%u)", data);
        notifyAdapterEvents(adapter, NVRM_EVENT_MASK_RC_ERROR);
    }
}

static bool classListContains(const NvU32 *list, NvU32 count, NvU32 target) {
    for (NvU32 i = 0; i < count; ++i) {
        if (list[i] == target) {
            return true;
        }
    }
    return false;
}

static NvU32 selectFirstSupported(const NvU32 *list, NvU32 count, const NvU32 *candidates, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (classListContains(list, count, candidates[i])) {
            return candidates[i];
        }
    }
    return 0;
}

void releaseSgtImport(NVRMSgtImport *imp) {
    if (imp == nullptr) {
        return;
    }
    if (OSDecrementAtomic(&imp->refCount) == 1) {
        IOFree(imp, sizeof(NVRMSgtImport));
    }
}

NvHandle rmAllocHandle(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr) {
        return 0;
    }
    volatile SInt32 *counter = reinterpret_cast<volatile SInt32 *>(&adapter->rmNextHandle);
    const uint32_t val = static_cast<uint32_t>(OSIncrementAtomic(counter));
    if (!adapter->rmClientReady) {
        // Reserve 0xCA000001..0xCA000FFF for permanent adapter-lifetime RM objects.
        return static_cast<NvHandle>(0xCA000000U | (val & 0x00000FFFU));
    }
    // Dynamic handles cycle over 0xCB000000..0xFEFFFFFF without colliding with permanent handles.
    static constexpr uint32_t kDynamicHandleSpan = 0x34000000U;
    return static_cast<NvHandle>(0xCB000000U + (val % kDynamicHandleSpan));
}

void rmSetUploadBudget(NVRMOpenAdapter *adapter) {
    if (!adapter->rmClientReady || __atomic_load_n(&adapter->bar1Readback, __ATOMIC_ACQUIRE)) {
        return;
    }
    auto &budget = adapter->info.bar1WcBudgetBytes;
    if (!adapter->bar1StaticBytes) {
        uint64_t available = 0, largest = 0;
        const uint64_t capacity = adapter->bar1DynamicBytes;
        const bool queried = capacity && queryDynamicBar1(adapter, available, largest);
        if (!queried || largest > available || largest < kBigPageSizeBytes || capacity < kBigPageSizeBytes) {
            budget = 0;
#ifdef DEBUG
            NVScopedLock guard(adapter->displayFlipLock);
            constexpr auto bit = 1U << static_cast<uint32_t>(Bar1Owner::Readback);
            if (gDebugLogging && !(adapter->bar1Failures & bit)) {
                adapter->bar1Failures |= bit;
                NVRM_DBG("BAR1 readback disabled known=%u capacity=%llu available=%llu largest=%llu",
                         queried,
                         capacity,
                         available,
                         largest);
            }
#endif
            return;
        }
        budget = (largest < capacity ? largest : capacity) & ~kBigPageMask;
    }
    // Even a system-memory GPFIFO can reference descriptors and shaders written through BAR1.
    if (budget) {
        NVRMMemoryHandle *page = nullptr;
        NVRMMemoryDesc desc {};
        if (rmMemoryAlloc(adapter, kBigPageSizeBytes, NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_CPU_VISIBLE, &page, &desc) !=
            kIOReturnSuccess) {
            budget = 0;
            return;
        }
        __atomic_store_n(&adapter->bar1Readback, page, __ATOMIC_RELEASE);
#ifdef DEBUG
        NVScopedLock guard(adapter->displayFlipLock);
        logBar1Locked(adapter, Bar1Owner::Readback, desc.sizeBytes, false);
#endif
    }
}

static bool probeBar1Extent(NVRMOpenAdapter *adapter, uint64_t bytes, NvHandle &handle) {
    if (bytes > adapter->info.bar1Length)
        return false;
    if (!adapter->bar1ProbeVaSpace) {
        NV_VASPACE_ALLOCATION_PARAMETERS params {};
        params.index = NV_VASPACE_ALLOCATION_INDEX_GPU_HOST;
        const auto space = rmAllocHandle(adapter);
        if (rmAllocObj(adapter->rmClient, adapter->rmDevice, space, FERMI_VASPACE_A, &params, sizeof(params)) != NV_OK)
            return false;
        adapter->bar1ProbeVaSpace = space;
    }
    NV_MEMORY_ALLOCATION_PARAMS params {};
    params.owner = NVOS32_TYPE_OWNER_RM;
    params.type = NVOS32_TYPE_IMAGE;
    params.hVASpace = adapter->bar1ProbeVaSpace;
    params.size = bytes;
    params.attr = DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _BIG);
    params.alignment = kBigPageSizeBytes;
    params.flags = NVOS32_ALLOC_FLAGS_VIRTUAL | NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE;
    const auto slot = rmAllocHandle(adapter);
    if (rmAllocObj(adapter->rmClient, adapter->rmDevice, slot, NV50_MEMORY_VIRTUAL, &params, sizeof(params)) != NV_OK)
        return false;
    handle = slot;
    return params.size >= bytes && params.offset <= adapter->info.bar1Length - bytes;
}

static bool releaseBar1ProbesLocked(NVRMOpenAdapter *adapter) {
    bool released = true;
    for (uint32_t i = NVKMS_KAPI_MAX_HEADS; i; --i) {
        auto &probe = adapter->bar1ProbeHandles[i - 1];
        if (!probe)
            continue;
        if (!adapter->rmClient || rmFreeObj(adapter->rmClient, adapter->rmDevice, probe) == NV_OK)
            probe = 0;
        else
            released = false;
    }
    return released;
}

struct Bar1Demand {
    uint64_t total;
    uint64_t extents[NVKMS_KAPI_MAX_HEADS];
    uint32_t count;

    uint64_t largest() const { return extents[0]; }
};

static Bar1Demand displayApertureDemandLocked(const NVRMOpenAdapter *adapter) {
    Bar1Demand reserve {};
    for (const auto &head : adapter->heads) {
        const auto &scanout = head.committed().scanout;
        const auto handback = scanout.aperture.range ? 0ULL : scanout.capacityBytes;
        const auto bytes = handback > head.pendingApertureBytes ? handback : head.pendingApertureBytes;
        if (!bytes)
            continue;
        const auto required = (bytes + kBigPageMask) & ~kBigPageMask;
        reserve.total += required;
        auto i = reserve.count++;
        while (i && reserve.extents[i - 1] < required) {
            reserve.extents[i] = reserve.extents[i - 1];
            --i;
        }
        reserve.extents[i] = required;
    }
    return reserve;
}

// Caller serializes the optional WC transaction. Test disjoint handbacks together, largest first.
static bool preservesDisplayCapacity(NVRMOpenAdapter *adapter, uint64_t request) {
    if (!adapter->displayFlipLock)
        return false;
    NVScopedLock guard(adapter->displayFlipLock);
    const auto demand = displayApertureDemandLocked(adapter);
    guard.unlock();
    uint64_t available = 0, largest = 0;
    if (!queryDynamicBar1(adapter, available, largest) ||
        largest > available ||
        request > largest ||
        demand.largest() > largest ||
        demand.total > available - request)
        return false;
    bool fits = true;
    uint32_t count = 0;
    while (fits && count < demand.count) {
        fits = probeBar1Extent(adapter, demand.extents[count], adapter->bar1ProbeHandles[count]);
        ++count;
    }
    if (fits && request && count)
        fits = queryDynamicBar1(adapter, available, largest) && largest <= available && request <= largest;
    if (!releaseBar1ProbesLocked(adapter)) {
        NVRM_LOG("Failed to release BAR1 admission probe");
        return false;
    }
    return fits;
}

#ifdef DEBUG
void logBar1Locked(NVRMOpenAdapter *adapter, Bar1Owner owner, uint64_t bytes, bool failed) {
    if (!gDebugLogging)
        return;
    const auto index = static_cast<uint32_t>(owner);
    const auto bit = 1U << index;
    if (failed && (adapter->bar1Failures & bit))
        return;
    if (failed)
        adapter->bar1Failures |= bit;
    static const char *const names[] {"scanout", "handback", "cursor", "LUT", "readback", "offline", "Metal WC"};
    uint32_t active = 0, mapped = 0;
    for (const auto &head : adapter->heads) {
        active += head.committed().scanout.memory != nullptr;
        mapped += head.committed().scanout.aperture.range != nullptr;
    }
    uint64_t available = 0, largest = 0;
    const bool known = adapter->rmClientReady &&
                       adapter->bar1DynamicBytes &&
                       !__atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE) &&
                       queryDynamicBar1(adapter, available, largest);
    const auto reserve = displayApertureDemandLocked(adapter);
    NVRM_DBG("BAR1 %s %s bytes=%llu reserve=%llu single=%llu known=%u available=%llu largest=%llu "
             "budget=%llu charged=%llu heads=%u mapped=%u retired=%u",
             names[index],
             failed ? "failed" : "ready",
             bytes,
             reserve.total,
             reserve.largest(),
             known,
             available,
             largest,
             adapter->info.bar1WcBudgetBytes,
             __atomic_load_n(&adapter->bar1WcAllocatedBytes, __ATOMIC_ACQUIRE),
             active,
             mapped,
             retiredScanoutsLocked(adapter));
}
#endif

static bool coversBar1Mapping(uint64_t base, uint64_t length, uint64_t address, uint64_t size) {
    return base != 0 &&
           length <= UINT64_MAX - base &&
           address >= base &&
           size != 0 &&
           size <= length &&
           address - base <= length - size;
}

static void queryZcullInfo(NVRMOpenAdapter *adapter) {
    NV2080_CTRL_GR_GET_ZCULL_INFO_PARAMS info {};
    adapter->info.zcull = NVRMZcullInfo {};
    constexpr uint32_t maxSubregions = 16;
    if (!adapter->info.classes.clsEng3D ||
        rmControl(adapter->rmClient, adapter->rmSubDevice, NV2080_CTRL_CMD_GR_GET_ZCULL_INFO, &info, sizeof(info)) !=
            NV_OK ||
        !info.widthAlignPixels ||
        !info.heightAlignPixels ||
        !info.pixelSquaresByAliquots ||
        !info.aliquotTotal ||
        info.aliquotTotal > UINT16_MAX ||
        !info.zcullRegionByteMultiplier ||
        !info.zcullRegionHeaderSize ||
        !info.zcullSubregionHeaderSize ||
        !info.subregionCount ||
        info.subregionCount > maxSubregions ||
        !info.subregionWidthAlignPixels ||
        !info.subregionHeightAlignPixels ||
        uint64_t(info.aliquotTotal) * info.zcullRegionByteMultiplier +
                info.zcullRegionHeaderSize +
                info.zcullSubregionHeaderSize >
            UINT32_MAX)
        return;
    static_assert(sizeof(info) == sizeof(adapter->info.zcull));
    memcpy(&adapter->info.zcull, &info, sizeof(info));
}

// Noncontiguous VRAM can cross regions where RM silently substitutes an uncompressed PTE kind.
static bool uniformCompressionSupport(const NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO_PARAMS &regions) {
    if (regions.numFBRegions > NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO_MAX_ENTRIES)
        return false;
    bool usable = false;
    for (uint32_t i = 0; i < regions.numFBRegions; ++i) {
        const auto &region = regions.fbRegion[i];
        if (region.bProtected)
            continue;
        if (!region.supportCompressed)
            return false;
        usable = true;
    }
    return usable;
}

static __attribute__((noinline)) void rmClientProbeDeviceCaps(NVRMOpenAdapter *adapter) {
    const NvHandle hClient = adapter->rmClient;
    const NvHandle hDevice = adapter->rmDevice;
    const NvHandle hSubDevice = adapter->rmSubDevice;

    // Refine GPU class table from the live hardware class list returned by GSP-RM.
    adapter->info.classes.clsNvdec = 0;
    adapter->info.classes.clsNvenc = 0;
    NV0080_CTRL_GPU_GET_CLASSLIST_PARAMS clsQuery {};
    if (rmControl(hClient, hDevice, NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &clsQuery, sizeof(clsQuery)) == NV_OK &&
        clsQuery.numClasses > 0 &&
        clsQuery.numClasses <= 512U) {
        auto *clsBuf = static_cast<NvU32 *>(IOMallocZero(sizeof(NvU32) * clsQuery.numClasses));
        if (clsBuf != nullptr) {
            clsQuery.classList = NV_PTR_TO_NvP64(clsBuf);
            if (rmControl(hClient, hDevice, NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &clsQuery, sizeof(clsQuery)) == NV_OK) {
                static const NvU32 kGpfifoCandidates[] {
                    BLACKWELL_CHANNEL_GPFIFO_B,
                    BLACKWELL_CHANNEL_GPFIFO_A,
                    HOPPER_CHANNEL_GPFIFO_A,
                    AMPERE_CHANNEL_GPFIFO_A,
                    TURING_CHANNEL_GPFIFO_A,
                };
                static const NvU32 kUsermodeCandidates[] {
                    BLACKWELL_USERMODE_A,
                    HOPPER_USERMODE_A,
                    AMPERE_USERMODE_A,
                    TURING_USERMODE_A,
                    VOLTA_USERMODE_A,
                };
                static const NvU32 kEng3DCandidates[] {
                    0xCE97U,
                    0xCD97U,
                    0xCB97U,
                    0xC997U,
                    0xC797U,
                    0xC697U,
                    0xC597U,
                };
                static const NvU32 kComputeCandidates[] {
                    0xCEC0U,
                    0xCDC0U,
                    0xCBC0U,
                    0xC9C0U,
                    0xC7C0U,
                    0xC6C0U,
                    0xC5C0U,
                };
                static const NvU32 kCopyCandidates[] {
                    0xCAB5U,
                    0xC9B5U,
                    0xC8B5U,
                    0xC7B5U,
                    0xC6B5U,
                    0xC5B5U,
                };
                static const NvU32 kNvdecCandidates[] {
                    0xD1B0U,
                    0xCFB0U,
                    0xCEB0U,
                    0xCDB0U,
                    0xC9B0U,
                    0xC7B0U,
                    0xC6B0U,
                    0xC4B0U,
                };
                static const NvU32 kNvencCandidates[] {
                    0xD1B7U,
                    0xCFB7U,
                    0xCEB7U,
                    0xC9B7U,
                    0xC7B7U,
                    0xC4B7U,
                    0xB4B7U,
                };

                const NvU32 gpCls = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kGpfifoCandidates, sizeof(kGpfifoCandidates) / sizeof(NvU32));
                if (gpCls != 0) {
                    adapter->info.classes.clsGpfifo = gpCls;
                    adapter->info.extendedBaseSupported = (gpCls == BLACKWELL_CHANNEL_GPFIFO_B ||
                                                           gpCls == BLACKWELL_CHANNEL_GPFIFO_A ||
                                                           gpCls == HOPPER_CHANNEL_GPFIFO_A)
                                                              ? 1U
                                                              : 0U;
                }
                const NvU32 umCls = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kUsermodeCandidates, sizeof(kUsermodeCandidates) / sizeof(NvU32));
                if (umCls != 0) {
                    adapter->info.classes.clsUsermode = umCls;
                }
                const NvU32 eng3dCls = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kEng3DCandidates, sizeof(kEng3DCandidates) / sizeof(NvU32));
                if (eng3dCls != 0) {
                    adapter->info.classes.clsEng3D = eng3dCls;
                }
                const NvU32 compCls = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kComputeCandidates, sizeof(kComputeCandidates) / sizeof(NvU32));
                if (compCls != 0) {
                    adapter->info.classes.clsCompute = compCls;
                }
                const NvU32 copyCls = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kCopyCandidates, sizeof(kCopyCandidates) / sizeof(NvU32));
                if (copyCls != 0) {
                    adapter->info.classes.clsCopy = copyCls;
                }
                static const NvU32 kEng2DCandidates[] {
                    0x902DU,
                };
                static const NvU32 kM2mfCandidates[] {
                    0xA140U,
                    0xA040U,
                };
                adapter->info.classes.clsNvdec = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kNvdecCandidates, sizeof(kNvdecCandidates) / sizeof(NvU32));
                adapter->info.classes.clsNvenc = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kNvencCandidates, sizeof(kNvencCandidates) / sizeof(NvU32));
                adapter->info.classes.clsEng2D = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kEng2DCandidates, sizeof(kEng2DCandidates) / sizeof(NvU32));
                adapter->info.classes.clsM2mf = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kM2mfCandidates, sizeof(kM2mfCandidates) / sizeof(NvU32));
            }
            IOFree(clsBuf, sizeof(NvU32) * clsQuery.numClasses);
        }
    }

    queryZcullInfo(adapter);

    // TU10x and TU11x share SM75 but differ in RT hardware.
    adapter->info.rtCoreCountValid = 0;
    adapter->info.rtCoreCount = 0;
    using GrInfo = NV2080_CTRL_GR_GET_INFO_V2_PARAMS;
    auto *grInfo = static_cast<GrInfo *>(IOMallocZero(sizeof(GrInfo)));
    if (grInfo) {
        grInfo->grInfoListSize = 1;
        grInfo->grInfoList[0].index = NV2080_CTRL_GR_INFO_INDEX_RT_CORE_COUNT;
        if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_GR_GET_INFO_V2, grInfo, sizeof(*grInfo)) == NV_OK) {
            adapter->info.rtCoreCount = grInfo->grInfoList[0].data;
            adapter->info.rtCoreCountValid = 1;
        }
        IOFree(grInfo, sizeof(*grInfo));
    }

    adapter->copyEngineCount = 0;
    adapter->asyncCopyEngineCount = 0;
    adapter->secondaryGrEngineCount = 0;
    adapter->info.nvdecEngineCount = 0;
    adapter->info.nvencEngineCount = 0;
    adapter->info.asyncComputeSupported = 0;
    auto *engParams = static_cast<NV2080_CTRL_GPU_GET_ENGINES_V2_PARAMS *>(
        IOMallocZero(sizeof(NV2080_CTRL_GPU_GET_ENGINES_V2_PARAMS)));
    if (engParams != nullptr) {
        if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_GPU_GET_ENGINES_V2, engParams, sizeof(*engParams)) ==
            NV_OK) {
            const uint32_t limit = (engParams->engineCount <= NV2080_GPU_MAX_ENGINES_LIST_SIZE)
                                       ? engParams->engineCount
                                       : NV2080_GPU_MAX_ENGINES_LIST_SIZE;
            for (uint32_t i = 0; i < limit; ++i) {
                const NvU32 eng = engParams->engineList[i];
                if (NV2080_ENGINE_TYPE_IS_COPY(eng) && adapter->copyEngineCount < kNVRMMaxCopyEngines) {
                    adapter->copyEngines[adapter->copyEngineCount++] = eng;
                    NV2080_CTRL_CE_GET_CAPS_V2_PARAMS ceCaps {};
                    ceCaps.ceEngineType = eng;
                    if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_CE_GET_CAPS_V2, &ceCaps, sizeof(ceCaps)) ==
                            NV_OK &&
                        !NV2080_CTRL_CE_GET_CAP(ceCaps.capsTbl, NV2080_CTRL_CE_CAPS_CE_GRCE) &&
                        NV2080_CTRL_CE_GET_CAP(ceCaps.capsTbl, NV2080_CTRL_CE_CAPS_CE_SYSMEM)) {
                        adapter->asyncCopyEngines[adapter->asyncCopyEngineCount++] = eng;
                    }
                } else if (NV2080_ENGINE_TYPE_IS_GR(eng) &&
                           eng != NV2080_ENGINE_TYPE_GR0 &&
                           adapter->secondaryGrEngineCount < kNVRMMaxGrEngines) {
                    adapter->secondaryGrEngines[adapter->secondaryGrEngineCount++] = eng;
                } else if (NV2080_ENGINE_TYPE_IS_NVDEC(eng) &&
                           adapter->info.classes.clsNvdec &&
                           adapter->info.nvdecEngineCount < NV2080_ENGINE_TYPE_NVDEC_SIZE) {
                    adapter->nvdecEngines[adapter->info.nvdecEngineCount++] = eng;
                } else if (NV2080_ENGINE_TYPE_IS_NVENC(eng) &&
                           adapter->info.classes.clsNvenc &&
                           adapter->info.nvencEngineCount < NV2080_ENGINE_TYPE_NVENC_SIZE) {
                    adapter->nvencEngines[adapter->info.nvencEngineCount++] = eng;
                }
            }
        }
        IOFree(engParams, sizeof(NV2080_CTRL_GPU_GET_ENGINES_V2_PARAMS));
    }
    {
        // Query the same mobile configuration bit RM uses for its initial AC/DC notification.
        auto *gpuInfoParams =
            static_cast<NV2080_CTRL_GPU_GET_INFO_V2_PARAMS *>(IOMallocZero(sizeof(NV2080_CTRL_GPU_GET_INFO_V2_PARAMS)));
        if (gpuInfoParams != nullptr) {
            gpuInfoParams->gpuInfoListSize = adapter->secondaryGrEngineCount ? 2U : 1U;
            gpuInfoParams->gpuInfoList[0].index = NV2080_CTRL_GPU_INFO_INDEX_MOBILE_CONFIG_ENABLED;
            gpuInfoParams->gpuInfoList[1].index = NV2080_CTRL_GPU_INFO_INDEX_GPU_SMC_MODE;
            if (rmControl(
                    hClient, hSubDevice, NV2080_CTRL_CMD_GPU_GET_INFO_V2, gpuInfoParams, sizeof(*gpuInfoParams)) ==
                NV_OK) {
                adapter->mobileConfig =
                    gpuInfoParams->gpuInfoList[0].data == NV2080_CTRL_GPU_INFO_INDEX_MOBILE_CONFIG_ENABLED_YES;
                const NvU32 smcMode = gpuInfoParams->gpuInfoList[1].data;
                if (adapter->secondaryGrEngineCount && (smcMode == NV2080_CTRL_GPU_INFO_GPU_SMC_MODE_UNSUPPORTED ||
                                                        smcMode == NV2080_CTRL_GPU_INFO_GPU_SMC_MODE_DISABLED)) {
                    adapter->info.asyncComputeSupported = 1U;
                }
            }
            IOFree(gpuInfoParams, sizeof(NV2080_CTRL_GPU_GET_INFO_V2_PARAMS));
        }
    }

    // Query actual VRAM size from GSP-RM rather than relying on BAR1 window size.
    bool limitsKnown = false;
    uint64_t rmBar1Bytes = 0;
    uint64_t heapBytes = 0;
    auto *fbInfo =
        static_cast<NV2080_CTRL_FB_GET_INFO_V2_PARAMS *>(IOMallocZero(sizeof(NV2080_CTRL_FB_GET_INFO_V2_PARAMS)));
    if (fbInfo != nullptr) {
        fbInfo->fbInfoListSize = 1;
        fbInfo->fbInfoList[0].index = NV2080_CTRL_FB_INFO_INDEX_RAM_SIZE;
        if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_FB_GET_INFO_V2, fbInfo, sizeof(*fbInfo)) == NV_OK &&
            fbInfo->fbInfoList[0].data > 0) {
            adapter->info.vramSizeBytes = static_cast<uint64_t>(fbInfo->fbInfoList[0].data) * 1024ULL;
        }
        fbInfo->fbInfoListSize = 2;
        fbInfo->fbInfoList[0].index = NV2080_CTRL_FB_INFO_INDEX_BAR1_SIZE;
        fbInfo->fbInfoList[0].data = 0;
        // RM can leave the legacy mappable RAM size at zero even with a valid BAR1 VA range and local heap.
        fbInfo->fbInfoList[1].index = NV2080_CTRL_FB_INFO_INDEX_HEAP_SIZE;
        if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_FB_GET_INFO_V2, fbInfo, sizeof(*fbInfo)) == NV_OK) {
            limitsKnown = true;
            rmBar1Bytes = static_cast<uint64_t>(fbInfo->fbInfoList[0].data) << 10;
            heapBytes = static_cast<uint64_t>(fbInfo->fbInfoList[1].data) << 10;
        }
        IOFree(fbInfo, sizeof(NV2080_CTRL_FB_GET_INFO_V2_PARAMS));
    }

    if (!adapter->info.vramSizeBytes)
        adapter->info.vramSizeBytes = heapBytes;
    adapter->bar1StaticBytes = 0;
    adapter->bar1StaticOffset = 0;
    adapter->bar1DynamicBytes = 0;
    adapter->info.bar1WcBudgetBytes = 0;
    NV2080_CTRL_FB_GET_STATIC_BAR1_INFO_PARAMS bar {};
    const uint64_t window = adapter->info.bar1Length;
    if (limitsKnown &&
        rmBar1Bytes &&
        heapBytes &&
        window &&
        rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_FB_GET_STATIC_BAR1_INFO, &bar, sizeof(bar)) == NV_OK) {
        if (!bar.bStaticBar1Enabled) {
            const uint64_t usable = window < rmBar1Bytes ? window : rmBar1Bytes;
            adapter->bar1DynamicBytes = usable < heapBytes ? usable : heapBytes;
        } else if (bar.bStaticBar1WriteCombined &&
                   bar.staticBar1Size &&
                   bar.staticBar1StartOffset <= window &&
                   bar.staticBar1Size <= window - bar.staticBar1StartOffset) {
            adapter->bar1StaticOffset = bar.staticBar1StartOffset;
            adapter->bar1StaticBytes = bar.staticBar1Size;
            adapter->info.bar1WcBudgetBytes = bar.staticBar1Size < heapBytes ? bar.staticBar1Size : heapBytes;
        }
    }
    NVRM_DBG("BAR1 limits valid=%u PCI=%llu KiB RM=%llu KiB heap=%llu KiB static=%llu KiB dynamic=%llu KiB",
             limitsKnown ? 1U : 0U,
             adapter->info.bar1Length >> 10,
             rmBar1Bytes >> 10,
             heapBytes >> 10,
             adapter->bar1StaticBytes >> 10,
             adapter->bar1DynamicBytes >> 10);
    __atomic_store_n(&adapter->bar1WcAllocatedBytes, 0ULL, __ATOMIC_RELEASE);

    // Probe hardware lossless compression backing store (CBC) via GSP-RM across Turing through Blackwell.
    adapter->info.compressionSupported = 0;
    NV0080_CTRL_FB_GET_COMPBIT_STORE_INFO_PARAMS cbcInfo {};
    if (rmControl(hClient, hDevice, NV0080_CTRL_CMD_FB_GET_COMPBIT_STORE_INFO, &cbcInfo, sizeof(cbcInfo)) == NV_OK &&
        cbcInfo.Size > 0 &&
        cbcInfo.MaxCompbitLine > 0) {
        using Regions = NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO_PARAMS;
        auto *regions = static_cast<Regions *>(IOMallocZero(sizeof(Regions)));
        if (regions) {
            if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO, regions, sizeof(*regions)) ==
                NV_OK)
                adapter->info.compressionSupported = uniformCompressionSupport(*regions);
            IOFree(regions, sizeof(*regions));
        }
    }

    // Query live GPU product name from GSP-RM across Turing through Blackwell.
    auto *nameParams = static_cast<NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS *>(
        IOMallocZero(sizeof(NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS)));
    if (nameParams != nullptr) {
        nameParams->gpuNameStringFlags = NV2080_CTRL_GPU_GET_NAME_STRING_FLAGS_TYPE_ASCII;
        if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_GPU_GET_NAME_STRING, nameParams, sizeof(*nameParams)) ==
                NV_OK &&
            nameParams->gpuNameString.ascii[0] != '\0') {
            nameParams->gpuNameString.ascii[NV2080_GPU_MAX_NAME_STRING_LENGTH - 1] = '\0';
            const char *rawName = reinterpret_cast<const char *>(nameParams->gpuNameString.ascii);
            if (strncmp(rawName, "NVIDIA", 6) == 0) {
                snprintf(adapter->info.chipName, sizeof(adapter->info.chipName), "%s", rawName);
            } else {
                snprintf(adapter->info.chipName, sizeof(adapter->info.chipName), "NVIDIA %s", rawName);
            }
        }
        IOFree(nameParams, sizeof(NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS));
    }

    // Query live VBIOS revision from GSP-RM for Darwin rom-revision publication.
    auto *biosParams =
        static_cast<NV2080_CTRL_BIOS_GET_INFO_V2_PARAMS *>(IOMallocZero(sizeof(NV2080_CTRL_BIOS_GET_INFO_V2_PARAMS)));
    if (biosParams != nullptr) {
        biosParams->biosInfoListSize = 2;
        biosParams->biosInfoList[0].index = NV2080_CTRL_BIOS_INFO_INDEX_REVISION;
        biosParams->biosInfoList[1].index = NV2080_CTRL_BIOS_INFO_INDEX_OEM_REVISION;
        if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_BIOS_GET_INFO_V2, biosParams, sizeof(*biosParams)) ==
                NV_OK &&
            biosParams->biosInfoList[0].data != 0) {
            const NvU32 rev = biosParams->biosInfoList[0].data;
            const NvU32 oem = biosParams->biosInfoList[1].data;
            snprintf(adapter->vbiosVersion,
                     sizeof(adapter->vbiosVersion),
                     "%02x.%02x.%02x.%02x.%02x",
                     (rev >> 24) & 0xFFU,
                     (rev >> 16) & 0xFFU,
                     (rev >> 8) & 0xFFU,
                     rev & 0xFFU,
                     oem & 0xFFU);
        }
        IOFree(biosParams, sizeof(NV2080_CTRL_BIOS_GET_INFO_V2_PARAMS));
    }

    // A partial TPC count would undersize shader local memory.
    adapter->tpcCount = 0;
    adapter->info.gpcCount = 0;
    adapter->info.tpcCount = 0;
    NV2080_CTRL_GR_GET_GPC_MASK_PARAMS gpcMaskParams {};
    if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_GR_GET_GPC_MASK, &gpcMaskParams, sizeof(gpcMaskParams)) ==
            NV_OK &&
        gpcMaskParams.gpcMask != 0) {
        const uint32_t gpcCount = static_cast<uint32_t>(__builtin_popcount(gpcMaskParams.gpcMask));
        uint32_t totalTpcs = 0;
        for (uint32_t gpcId = 0; gpcId < 32U; ++gpcId) {
            if ((gpcMaskParams.gpcMask & (1U << gpcId)) == 0) {
                continue;
            }
            NV2080_CTRL_GR_GET_TPC_MASK_PARAMS tpcMaskParams {};
            tpcMaskParams.gpcId = gpcId;
            if (rmControl(
                    hClient, hSubDevice, NV2080_CTRL_CMD_GR_GET_TPC_MASK, &tpcMaskParams, sizeof(tpcMaskParams)) !=
                NV_OK) {
                return;
            }
            totalTpcs += static_cast<uint32_t>(__builtin_popcount(tpcMaskParams.tpcMask));
        }
        adapter->tpcCount = totalTpcs;
        adapter->info.gpcCount = gpcCount;
        adapter->info.tpcCount = totalTpcs;
    }
}

static __attribute__((noinline)) void rmClientInitAuxObjects(NVRMOpenAdapter *adapter) {
    const NvHandle hClient = adapter->rmClient;
    const NvHandle hDevice = adapter->rmDevice;
    const NvHandle hSubDevice = adapter->rmSubDevice;

    bool fifoEventsEnabled = false;
    const NvHandle hNonStall = rmAllocHandle(adapter);
    auto *cb = static_cast<NVOS10_EVENT_KERNEL_CALLBACK_EX *>(IOMallocZero(sizeof(NVOS10_EVENT_KERNEL_CALLBACK_EX)));
    if (cb != nullptr) {
        cb->func = &rmNonStallCallback;
        cb->arg = adapter;

        NV0005_ALLOC_PARAMETERS evParams {};
        evParams.hParentClient = hClient;
        evParams.hSrcResource = hSubDevice;
        evParams.hClass = NV01_EVENT_KERNEL_CALLBACK_EX;
        evParams.notifyIndex = NV2080_NOTIFIERS_FIFO_EVENT_MTHD | NV01_EVENT_NONSTALL_INTR;
        evParams.data = NV_PTR_TO_NvP64(cb);

        if (rmAllocObj(hClient, hSubDevice, hNonStall, NV01_EVENT_KERNEL_CALLBACK_EX, &evParams, sizeof(evParams)) ==
            NV_OK) {
            adapter->rmNonStallCb = cb;
            adapter->rmNonStallEvent = hNonStall;
            NV2080_CTRL_EVENT_SET_NOTIFICATION_PARAMS notif {};
            notif.event = NV2080_NOTIFIERS_FIFO_EVENT_MTHD;
            notif.action = NV2080_CTRL_EVENT_SET_NOTIFICATION_ACTION_REPEAT;
            fifoEventsEnabled =
                rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION, &notif, sizeof(notif)) == NV_OK;
        } else {
            IOFree(cb, sizeof(NVOS10_EVENT_KERNEL_CALLBACK_EX));
        }
    }

    // Decoding also requires a dedicated copy engine to write the IOSurface.
    if (!fifoEventsEnabled || !adapter->asyncCopyEngineCount || !adapter->info.classes.clsCopy) {
        adapter->info.nvdecEngineCount = 0;
    }
    if (!fifoEventsEnabled) {
        adapter->info.nvencEngineCount = 0;
    }

    const NvHandle hRcErr = rmAllocHandle(adapter);
    auto *rcCb = static_cast<NVOS10_EVENT_KERNEL_CALLBACK_EX *>(IOMallocZero(sizeof(NVOS10_EVENT_KERNEL_CALLBACK_EX)));
    if (rcCb != nullptr) {
        rcCb->func = &rmRcErrorCallback;
        rcCb->arg = adapter;

        NV0005_ALLOC_PARAMETERS rcEvParams {};
        rcEvParams.hParentClient = hClient;
        rcEvParams.hSrcResource = hSubDevice;
        rcEvParams.hClass = NV01_EVENT_KERNEL_CALLBACK_EX;
        rcEvParams.notifyIndex = NV2080_NOTIFIERS_RC_ERROR;
        rcEvParams.data = NV_PTR_TO_NvP64(rcCb);

        if (rmAllocObj(hClient, hSubDevice, hRcErr, NV01_EVENT_KERNEL_CALLBACK_EX, &rcEvParams, sizeof(rcEvParams)) ==
            NV_OK) {
            adapter->rmRcErrorCb = rcCb;
            adapter->rmRcErrorEvent = hRcErr;
            NV2080_CTRL_EVENT_SET_NOTIFICATION_PARAMS rcNotif {};
            rcNotif.event = NV2080_NOTIFIERS_RC_ERROR;
            rcNotif.action = NV2080_CTRL_EVENT_SET_NOTIFICATION_ACTION_REPEAT;
            rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION, &rcNotif, sizeof(rcNotif));
        } else {
            IOFree(rcCb, sizeof(NVOS10_EVENT_KERNEL_CALLBACK_EX));
        }
    }

    // A zero RUSD polling mask keeps PMA VRAM accounting live without background PMU polls.
    const NvHandle hRusd = rmAllocHandle(adapter);
    NV00DE_ALLOC_PARAMETERS rusdParams {};
    rusdParams.polledDataMask = 0ULL;
    const NV_STATUS rusdSt =
        rmAllocObj(hClient, hSubDevice, hRusd, RM_USER_SHARED_DATA, &rusdParams, sizeof(rusdParams));
    if (rusdSt == NV_OK) {
        void *rusdCpu = nullptr;
        const NV_STATUS mapSt = rmMapMem(hClient, hSubDevice, hRusd, 0, sizeof(NV00DE_SHARED_DATA), &rusdCpu, 0);
        if (mapSt == NV_OK && rusdCpu != nullptr) {
            adapter->rmRusd = hRusd;
            __atomic_store_n(&adapter->rmRusdMap, rusdCpu, __ATOMIC_RELEASE);
        } else {
            rmFreeObj(hClient, hSubDevice, hRusd);
        }
    }

    // Allocate NV04_DISPLAY_COMMON and NV40_I2C for DDC/I2C and DP AUX transactions when display HW exists.
    const NvHandle hDispCommon = rmAllocHandle(adapter);
    if (rmAllocObj(hClient, hDevice, hDispCommon, NV04_DISPLAY_COMMON, nullptr, 0) == NV_OK) {
        adapter->rmDisplayCommon = hDispCommon;
    }
    const NvHandle hI2c = rmAllocHandle(adapter);
    if (rmAllocObj(hClient, hSubDevice, hI2c, NV40_I2C, nullptr, 0) == NV_OK) {
        adapter->rmI2c = hI2c;
    }
}

static void rmClientInitUsermode(NVRMOpenAdapter *adapter) {
    const NvHandle client = adapter->rmClient;
    const NvHandle subdevice = adapter->rmSubDevice;
    NvU32 cls = adapter->info.classes.clsUsermode;
    NV_HOPPER_USERMODE_A_PARAMS params {};
    params.bBar1Mapping = NV_TRUE;
    const NvHandle doorbell = rmAllocHandle(adapter);
    NV_STATUS status = cls >= HOPPER_USERMODE_A ? rmAllocObj(client, subdevice, doorbell, cls, &params, sizeof(params))
                                                : rmAllocObj(client, subdevice, doorbell, cls, nullptr, 0);
    if ((status == NV_ERR_INVALID_CLASS || status == NV_ERR_NOT_SUPPORTED) && cls != VOLTA_USERMODE_A) {
        cls = VOLTA_USERMODE_A;
        status = rmAllocObj(client, subdevice, doorbell, cls, nullptr, 0);
    }
    if (status != NV_OK) {
        NVRM_LOG("USERMODE allocation failed (0x%x)", status);
        return;
    }

    auto map = [&](NvHandle object, NvU32 access, void **cpu) -> NvHandle {
        const NV_STATUS result = rmMapMem(client, subdevice, object, 0, NVC361_NV_USERMODE__SIZE, cpu, access);
        if (result == NV_OK && *cpu) {
            return object;
        }
        rmFreeObj(client, subdevice, object);
        NVRM_LOG("USERMODE mapping failed (access=%u, status=0x%x)", access, result);
        return 0;
    };

    // BAR1 accepts doorbell writes only. PTIMER must be read through the BAR0 VF page.
    const bool split = cls >= HOPPER_USERMODE_A;
    const NvU32 access =
        split ? DRF_DEF(OS33, _FLAGS, _ACCESS, _WRITE_ONLY) : DRF_DEF(OS33, _FLAGS, _ACCESS, _READ_WRITE);
    adapter->rmUsermode = map(doorbell, access, &adapter->rmUsermodeMap);
    if (!adapter->rmUsermode) {
        return;
    }
    if (!split) {
        adapter->rmPtimerMap = adapter->rmUsermodeMap;
        return;
    }

    const NvHandle timer = rmAllocHandle(adapter);
    params.bBar1Mapping = NV_FALSE;
    status = rmAllocObj(client, subdevice, timer, cls, &params, sizeof(params));
    if (status != NV_OK) {
        NVRM_LOG("PTIMER allocation failed (0x%x)", status);
        return;
    }
    adapter->rmPtimer = map(timer, DRF_DEF(OS33, _FLAGS, _ACCESS, _READ_ONLY), &adapter->rmPtimerMap);
}

bool rmClientInit(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr || !adapter->rmAdapterInit) {
        return false;
    }
    if (adapter->rmClientReady) {
        return true;
    }

    adapter->rmNextHandle = 1;

    NvHandle hClient = 0;
    NV_STATUS st = rmAllocObj(0, 0, 0, NV01_ROOT, &hClient, sizeof(hClient));
    if (st != NV_OK || hClient == 0) {
        NVRM_LOG("rmClientInit: NV01_ROOT alloc failed (0x%x)", st);
        return false;
    }
    adapter->rmClient = hClient;

    NV0000_CTRL_GPU_GET_ID_INFO_PARAMS idInfo {};
    idInfo.gpuId = adapter->nv.gpu_id;
    st = rmControl(hClient, hClient, NV0000_CTRL_CMD_GPU_GET_ID_INFO, &idInfo, sizeof(idInfo));
    if (st != NV_OK || idInfo.deviceInstance == NV0000_CTRL_GPU_INVALID_ID) {
        NVRM_LOG("rmClientInit: GPU_GET_ID_INFO failed for gpuId=0x%x (0x%x)", adapter->nv.gpu_id, st);
        rmClientShutdown(adapter);
        return false;
    }

    adapter->rmDeviceInstance = idInfo.deviceInstance;
    adapter->rmSubDeviceInstance = idInfo.subDeviceInstance;

    const NvHandle hDevice = rmAllocHandle(adapter);
    NV0080_ALLOC_PARAMETERS devParams {};
    devParams.deviceId = adapter->rmDeviceInstance;
    devParams.hClientShare = hClient;
    st = rmAllocObj(hClient, hClient, hDevice, NV01_DEVICE_0, &devParams, sizeof(devParams));
    if (st != NV_OK) {
        NVRM_LOG("rmClientInit: NV01_DEVICE_0 alloc failed (0x%x)", st);
        rmClientShutdown(adapter);
        return false;
    }
    adapter->rmDevice = hDevice;

    const NvHandle hSubDevice = rmAllocHandle(adapter);
    NV2080_ALLOC_PARAMETERS subParams {};
    subParams.subDeviceId = adapter->rmSubDeviceInstance;
    st = rmAllocObj(hClient, hDevice, hSubDevice, NV20_SUBDEVICE_0, &subParams, sizeof(subParams));
    if (st != NV_OK) {
        NVRM_LOG("rmClientInit: NV20_SUBDEVICE_0 alloc failed (0x%x)", st);
        rmClientShutdown(adapter);
        return false;
    }
    adapter->rmSubDevice = hSubDevice;

    rmClientProbeDeviceCaps(adapter);

    const NvHandle hVirt = rmAllocHandle(adapter);
    NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS virtParams {};
    st = rmAllocObj(hClient, hDevice, hVirt, NV01_MEMORY_VIRTUAL, &virtParams, sizeof(virtParams));
    if (st != NV_OK) {
        NVRM_LOG("rmClientInit: NV01_MEMORY_VIRTUAL alloc failed (0x%x)", st);
        rmClientShutdown(adapter);
        return false;
    }
    adapter->rmDefaultVirtMem = hVirt;

    rmClientInitUsermode(adapter);
    rmClientInitAuxObjects(adapter);

    adapter->rmLiveTelemetryNs = 0;
    adapter->pmumonClkUnsupported = false;
    adapter->gpumonUtilUnsupported = false;
    adapter->rusdPollUnsupported = false;
    adapter->rusdDisablePending = false;
    __atomic_store_n(&adapter->rmClientReady, true, __ATOMIC_RELEASE);
    NVRM_DBG("RMAPI client ready (client=0x%x dev=%u gpfifo=0x%04X usermode=%u vram=%llu MiB bar1Wc=%llu MiB cbc=%u "
             "copyEngines=%u)",
             adapter->rmClient,
             adapter->rmDeviceInstance,
             adapter->info.classes.clsGpfifo,
             (adapter->rmUsermodeMap != nullptr) ? 1U : 0U,
             adapter->info.vramSizeBytes >> 20,
             adapter->info.bar1WcBudgetBytes >> 20,
             adapter->info.compressionSupported,
             adapter->copyEngineCount);
    return true;
}

void rmClientShutdown(NVRMOpenAdapter *adapter) {
    if (!adapter || !adapter->rmClient)
        return;
    RmReleaseGuard releases(adapter);
    rmMemoryRelease(adapter, __atomic_exchange_n(&adapter->bar1Readback, nullptr, __ATOMIC_ACQ_REL));
    __atomic_store_n(&adapter->rmClientReady, false, __ATOMIC_RELEASE);
    void *rusdMap = nullptr;
    if (adapter->rmTelemetryLock != nullptr) {
        NVScopedLock guard(adapter->rmTelemetryLock);
        if (adapter->rusdDisablePending && !disableRusdPollingLocked(adapter))
            NVRM_LOG("RUSD polling still enabled at RM object teardown");
        adapter->rmLiveTelemetryNs = 0;
        rusdMap = __atomic_exchange_n(&adapter->rmRusdMap, nullptr, __ATOMIC_ACQ_REL);
    } else {
        rusdMap = __atomic_exchange_n(&adapter->rmRusdMap, nullptr, __ATOMIC_ACQ_REL);
    }
    const NvHandle hClient = adapter->rmClient;
    adapter->bar1ProbeVaSpace = 0;
    if (adapter->rmRcErrorEvent != 0 && adapter->rmSubDevice != 0) {
        NV2080_CTRL_EVENT_SET_NOTIFICATION_PARAMS rcNotif {};
        rcNotif.event = NV2080_NOTIFIERS_RC_ERROR;
        rcNotif.action = NV2080_CTRL_EVENT_SET_NOTIFICATION_ACTION_DISABLE;
        rmControl(hClient, adapter->rmSubDevice, NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION, &rcNotif, sizeof(rcNotif));
        rmFreeObj(hClient, adapter->rmSubDevice, adapter->rmRcErrorEvent);
        adapter->rmRcErrorEvent = 0;
    }
    if (adapter->rmRcErrorCb != nullptr) {
        IOFree(adapter->rmRcErrorCb, sizeof(NVOS10_EVENT_KERNEL_CALLBACK_EX));
        adapter->rmRcErrorCb = nullptr;
    }

    if (adapter->rmNonStallEvent != 0 && adapter->rmSubDevice != 0) {
        NV2080_CTRL_EVENT_SET_NOTIFICATION_PARAMS notif {};
        notif.event = NV2080_NOTIFIERS_FIFO_EVENT_MTHD;
        notif.action = NV2080_CTRL_EVENT_SET_NOTIFICATION_ACTION_DISABLE;
        rmControl(hClient, adapter->rmSubDevice, NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION, &notif, sizeof(notif));
        rmFreeObj(hClient, adapter->rmSubDevice, adapter->rmNonStallEvent);
        adapter->rmNonStallEvent = 0;
    }
    if (adapter->rmNonStallCb != nullptr) {
        IOFree(adapter->rmNonStallCb, sizeof(NVOS10_EVENT_KERNEL_CALLBACK_EX));
        adapter->rmNonStallCb = nullptr;
    }

    if (rusdMap != nullptr && adapter->rmRusd != 0) {
        rmUnmapMem(hClient, adapter->rmSubDevice, adapter->rmRusd, rusdMap, 0);
    }
    if (adapter->rmRusd != 0 && adapter->rmSubDevice != 0) {
        rmFreeObj(hClient, adapter->rmSubDevice, adapter->rmRusd);
        adapter->rmRusd = 0;
    }

    if (adapter->rmI2c != 0 && adapter->rmSubDevice != 0) {
        rmFreeObj(hClient, adapter->rmSubDevice, adapter->rmI2c);
        adapter->rmI2c = 0;
    }
    if (adapter->rmDisplayCommon != 0 && adapter->rmDevice != 0) {
        rmFreeObj(hClient, adapter->rmDevice, adapter->rmDisplayCommon);
        adapter->rmDisplayCommon = 0;
    }
    if (adapter->rmPtimer) {
        rmUnmapMem(hClient, adapter->rmSubDevice, adapter->rmPtimer, adapter->rmPtimerMap, 0);
        rmFreeObj(hClient, adapter->rmSubDevice, adapter->rmPtimer);
        adapter->rmPtimer = 0;
    }
    adapter->rmPtimerMap = nullptr;
    if (adapter->rmUsermode) {
        rmUnmapMem(hClient, adapter->rmSubDevice, adapter->rmUsermode, adapter->rmUsermodeMap, 0);
        rmFreeObj(hClient, adapter->rmSubDevice, adapter->rmUsermode);
        adapter->rmUsermodeMap = nullptr;
        adapter->rmUsermode = 0;
    }
    // RM orders the remaining children, including any mapper with an unconfirmed detach.
    if (rmFreeObj(hClient, hClient, hClient) != NV_OK) {
        NVRM_LOG("RM client teardown unconfirmed");
        return;
    }
    __atomic_store_n(&adapter->rmClient, 0, __ATOMIC_RELEASE);
    adapter->rmDevice = 0;
    adapter->rmSubDevice = 0;
    adapter->rmDefaultVirtMem = 0;
    drainClientUnmaps(adapter);
    drainClientReleases(adapter);
}

IOReturn rmVaspaceAlloc(NVRMOpenAdapter *adapter, uint64_t vaBase, uint64_t vaSize, NVRMVASpaceHandle **outVaspace) {
    if (adapter == nullptr || outVaspace == nullptr) {
        return kIOReturnBadArgument;
    }
    *outVaspace = nullptr;
    if (!adapter->rmClientReady) {
        return kIOReturnNotReady;
    }

    auto *vas = static_cast<NVRMVASpaceHandle *>(IOMallocZero(sizeof(NVRMVASpaceHandle)));
    if (vas == nullptr) {
        return kIOReturnNoMemory;
    }

    const NvHandle hVASpace = rmAllocHandle(adapter);
    NV_VASPACE_ALLOCATION_PARAMETERS vasParams {};
    vasParams.index = NV_VASPACE_ALLOCATION_INDEX_GPU_NEW;
    vasParams.flags = NV_VASPACE_ALLOCATION_FLAGS_NONE;
    vasParams.vaBase = vaBase;
    vasParams.vaSize = vaSize;

    NV_STATUS st =
        rmAllocObj(adapter->rmClient, adapter->rmDevice, hVASpace, FERMI_VASPACE_A, &vasParams, sizeof(vasParams));
    if (st != NV_OK) {
        IOFree(vas, sizeof(NVRMVASpaceHandle));
        return kIOReturnNoResources;
    }

    const NvHandle hVirt = rmAllocHandle(adapter);
    NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS virtParams {};
    virtParams.hVASpace = hVASpace;
    st = rmAllocObj(adapter->rmClient, adapter->rmDevice, hVirt, NV01_MEMORY_VIRTUAL, &virtParams, sizeof(virtParams));
    if (st != NV_OK) {
        rmFreeObj(adapter->rmClient, adapter->rmDevice, hVASpace);
        IOFree(vas, sizeof(NVRMVASpaceHandle));
        return kIOReturnNoResources;
    }

    vas->reservationLock = IOLockAlloc();
    vas->refCount = 1;
    vas->hVASpace = hVASpace;
    vas->hVirtMem = hVirt;
    vas->vaBase = vasParams.vaBase;
    vas->vaSize = vasParams.vaSize;
    *outVaspace = vas;
    return kIOReturnSuccess;
}

void rmVaspaceRetain(NVRMVASpaceHandle *vaspace) {
    if (vaspace) {
        OSIncrementAtomic(&vaspace->refCount);
    }
}

static bool rmDropReservation(NVRMOpenAdapter *adapter, NVRMVaReservation &slot) {
    if (slot.hVirtual) {
        const NV_STATUS status = rmFreeObj(adapter->rmClient, adapter->rmDevice, slot.hVirtual);
        if (status != NV_OK) {
            // Keep the handle for a later free, but never bind another backing through it.
            slot.base = 0;
            slot.length = 0;
            slot.hMapped = 0;
            NVRM_LOG("Failed to release GPU VA reservation (0x%x)", status);
            return false;
        }
    }
    slot = NVRMVaReservation {};
    return true;
}

void rmVaspaceFree(NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace) {
    if (!adapter || !vaspace || OSDecrementAtomic(&vaspace->refCount) != 1) {
        return;
    }
    RmReleaseGuard releases(adapter);
    if (adapter->rmClient && (vaspace->mappings || adapter->suspended || !adapter->rmClientReady)) {
        auto &queues = adapter->clientReleases;
        auto &batch = vaspace->mappings || !adapter->rmClientReady ? queues.quarantined : queues.sleeping;
        rmVaspaceRetain(vaspace);
        batch.vaspaces.push(vaspace);
        return;
    }
#ifdef DEBUG
    if (vaspace->reservationAttempts) {
        NVRM_DBG("Sysmem VA allocation attempts=%llu reserved binds=%llu",
                 vaspace->reservationAttempts,
                 vaspace->reservedBinds);
    }
#endif
    if (adapter->rmClientReady) {
        for (auto &slot : vaspace->reservations) {
            rmDropReservation(adapter, slot);
        }
        if (vaspace->hVirtMem != 0) {
            rmFreeObj(adapter->rmClient, adapter->rmDevice, vaspace->hVirtMem);
        }
        if (vaspace->hVASpace != 0) {
            rmFreeObj(adapter->rmClient, adapter->rmDevice, vaspace->hVASpace);
        }
    }
    if (vaspace->reservationLock) {
        IOLockFree(vaspace->reservationLock);
    }
    IOFree(vaspace, sizeof(NVRMVASpaceHandle));
}

static bool chargeBar1(volatile uint64_t *counter, uint64_t bytes, uint64_t limit) {
    uint64_t cur = __atomic_load_n(counter, __ATOMIC_ACQUIRE);
    while (cur <= limit && bytes <= limit - cur) {
        if (__atomic_compare_exchange_n(counter, &cur, cur + bytes, true, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            return true;
        }
    }
    return false;
}

static bool reserveBar1WcBudget(NVRMOpenAdapter *adapter, uint64_t bytes, uint32_t flags, uint64_t reserved = 0) {
    // Across clients, leave half the aperture for multi-page command and descriptor slabs.
    uint64_t limit = adapter->info.bar1WcBudgetBytes;
    const uint64_t request = reserved ? reserved : bytes;
    if ((flags & NVRM_MEM_FLAG_GPU_CACHED) && request == kBigPageSizeBytes) {
        limit /= 2u;
    }
    return bytes > reserved && chargeBar1(&adapter->bar1WcAllocatedBytes, bytes - reserved, limit);
}

static void releaseBar1WcBudget(NVRMOpenAdapter *adapter, uint64_t bytes) {
    if (bytes) {
        __atomic_fetch_sub(&adapter->bar1WcAllocatedBytes, bytes, __ATOMIC_RELEASE);
    }
}

// An unconfirmed detach keeps both the RM object and its budget. Never unmap twice after a failed free.
static bool releaseBar1MemoryLocked(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle) {
    if (adapter->rmClient) {
        if (adapter->suspended || !adapter->rmClientReady)
            return false;
        if (handle->kernelCpuAddr) {
            if (rmUnmapMem(adapter->rmClient, adapter->rmDevice, handle->hMemory, handle->kernelCpuAddr, 0) != NV_OK)
                return false;
            handle->kernelCpuAddr = nullptr;
        }
        if (rmFreeObj(adapter->rmClient, adapter->rmDevice, handle->hMemory) != NV_OK)
            return false;
    }
    releaseBar1WcBudget(adapter, handle->bar1AccountedBytes);
    IOFree(handle, sizeof(*handle));
    return true;
}

static bool drainBar1ReleasesLocked(NVRMOpenAdapter *adapter) {
    if (adapter->rmClient && (adapter->suspended || !adapter->rmClientReady))
        return false;
    const bool released = releaseBar1ProbesLocked(adapter);
    auto **link = &adapter->pendingBar1Releases.head;
    while (auto *handle = *link) {
        auto *next = handle->nextDeferred;
        if (releaseBar1MemoryLocked(adapter, handle))
            *link = next;
        else
            link = &handle->nextDeferred;
    }
    return released && !adapter->pendingBar1Releases.head;
}

static void retireBar1MemoryLocked(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle) {
    if (!releaseBar1MemoryLocked(adapter, handle)) {
        if (!adapter->pendingBar1Releases.head && !adapter->suspended)
            NVRM_LOG("BAR1 memory release unconfirmed, retaining charge");
        adapter->pendingBar1Releases.push(handle);
    }
}

static NV_STATUS allocVidmemObject(NVRMOpenAdapter *adapter,
                                   NvHandle hMem,
                                   uint64_t alignedSize,
                                   uint64_t pageAlign,
                                   bool contiguous,
                                   bool gpuCached,
                                   bool compressed,
                                   bool blockLinear,
                                   bool scanout,
                                   uint32_t depthFlags,
                                   NV_MEMORY_ALLOCATION_PARAMS *outParams) {
    memset(outParams, 0, sizeof(*outParams));
    const bool tryHuge = pageAlign == kHugePageSizeBytes;
    const uint64_t allocSize = (alignedSize + pageAlign - 1ULL) & ~(pageAlign - 1ULL);
    outParams->owner = 0x4E564F53U;
    outParams->type = scanout ? NVOS32_TYPE_PRIMARY : NVOS32_TYPE_IMAGE;
    outParams->size = allocSize;
    outParams->alignment = pageAlign;
    outParams->flags = NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE | NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT;
    outParams->attr = DRF_DEF(OS32, _ATTR, _LOCATION, _VIDMEM) |
                      (tryHuge                          ? DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _HUGE)
                       : pageAlign == kBigPageSizeBytes ? DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _BIG)
                                                        : DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _4KB)) |
                      DRF_DEF(OS32, _ATTR, _COHERENCY, _WRITE_COMBINE);
    if (tryHuge) {
        outParams->attr2 |= DRF_DEF(OS32, _ATTR2, _PAGE_SIZE_HUGE, _2MB);
    }
    if (scanout) {
        outParams->attr2 |= DRF_DEF(OS32, _ATTR2, _ISO, _YES);
    }
    // Prefer contiguous PMA blocks for locality, falling back to non-contiguous pages
    // under VRAM fragmentation unless physical contiguity is required (e.g. display ISO scanout).
    outParams->attr |= (contiguous || scanout) ? DRF_DEF(OS32, _ATTR, _PHYSICALITY, _CONTIGUOUS)
                                               : DRF_DEF(OS32, _ATTR, _PHYSICALITY, _ALLOW_NONCONTIGUOUS);
    if (gpuCached) {
        outParams->attr2 |= DRF_DEF(OS32, _ATTR2, _GPU_CACHEABLE, _YES);
    }
    // Delegate depth/stencil PTE kind selection to RM's per-architecture memmgrChooseKindZ HAL.
    if (depthFlags != 0) {
        if ((depthFlags & NVRM_MEM_FLAG_DEPTH_Z16) != 0) {
            outParams->type = NVOS32_TYPE_DEPTH;
            outParams->attr |= DRF_DEF(OS32, _ATTR, _FORMAT, _BLOCK_LINEAR) |
                               DRF_DEF(OS32, _ATTR, _Z_TYPE, _FIXED) |
                               DRF_DEF(OS32, _ATTR, _DEPTH, _16) |
                               DRF_DEF(OS32, _ATTR, _ZS_PACKING, _Z16);
        } else if ((depthFlags & NVRM_MEM_FLAG_DEPTH_Z24S8) != 0) {
            // Metal Depth24Unorm_Stencil8 places Z24 in LSB and S8 in MSB (hardware S8Z24 packing).
            outParams->type = NVOS32_TYPE_DEPTH;
            outParams->attr |= DRF_DEF(OS32, _ATTR, _FORMAT, _BLOCK_LINEAR) |
                               DRF_DEF(OS32, _ATTR, _Z_TYPE, _FIXED) |
                               DRF_DEF(OS32, _ATTR, _DEPTH, _32) |
                               DRF_DEF(OS32, _ATTR, _ZS_PACKING, _S8Z24);
        } else if ((depthFlags & NVRM_MEM_FLAG_DEPTH_Z32FS8) != 0) {
            outParams->type = NVOS32_TYPE_DEPTH;
            outParams->attr |= DRF_DEF(OS32, _ATTR, _FORMAT, _BLOCK_LINEAR) |
                               DRF_DEF(OS32, _ATTR, _Z_TYPE, _FLOAT) |
                               DRF_DEF(OS32, _ATTR, _DEPTH, _64) |
                               DRF_DEF(OS32, _ATTR, _ZS_PACKING, _Z32_X24S8);
        } else if ((depthFlags & NVRM_MEM_FLAG_STENCIL_S8) != 0) {
            outParams->type = NVOS32_TYPE_DEPTH;
            outParams->attr |= DRF_DEF(OS32, _ATTR, _FORMAT, _BLOCK_LINEAR) |
                               DRF_DEF(OS32, _ATTR, _DEPTH, _8) |
                               DRF_DEF(OS32, _ATTR, _ZS_PACKING, _S8);
        } else if ((depthFlags & NVRM_MEM_FLAG_DEPTH_Z32F) != 0) {
            outParams->type = NVOS32_TYPE_DEPTH;
            outParams->attr |= DRF_DEF(OS32, _ATTR, _FORMAT, _BLOCK_LINEAR) |
                               DRF_DEF(OS32, _ATTR, _Z_TYPE, _FLOAT) |
                               DRF_DEF(OS32, _ATTR, _DEPTH, _32) |
                               DRF_DEF(OS32, _ATTR, _ZS_PACKING, _Z32);
        }
    }
    if (compressed && !scanout) {
        outParams->attr |= DRF_DEF(OS32, _ATTR, _FORMAT, _BLOCK_LINEAR) | DRF_DEF(OS32, _ATTR, _COMPR, _ANY);
    } else if (blockLinear && depthFlags == 0) {
        // Generic uncompressed block-linear PTE kind required for display ISO scanout across Turing-Blackwell.
        outParams->attr |= DRF_DEF(OS32, _ATTR, _FORMAT, _BLOCK_LINEAR) | DRF_DEF(OS32, _ATTR, _COMPR, _NONE);
    }
    return rmAllocObj(
        adapter->rmClient, adapter->rmDevice, hMem, NV01_MEMORY_LOCAL_USER, outParams, sizeof(*outParams));
}

IOReturn rmMemoryAlloc(NVRMOpenAdapter *adapter,
                       uint64_t sizeBytes,
                       uint32_t flags,
                       NVRMMemoryHandle **outHandle,
                       NVRMMemoryDesc *outDesc) {
    if (adapter == nullptr || sizeBytes == 0 || outHandle == nullptr || outDesc == nullptr) {
        return kIOReturnBadArgument;
    }
    *outHandle = nullptr;
    memset(outDesc, 0, sizeof(*outDesc));

    if (!__atomic_load_n(&adapter->rmClientReady, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }

    const uint64_t alignedSize = (sizeBytes + 4095ULL) & ~4095ULL;
    if (alignedSize < sizeBytes || (alignedSize >> 12) > UINT32_MAX) {
        return kIOReturnBadArgument;
    }
    const uint32_t pageCount = static_cast<uint32_t>(alignedSize >> 12);

    auto *handle = static_cast<NVRMMemoryHandle *>(IOMallocZero(sizeof(NVRMMemoryHandle)));
    if (handle == nullptr) {
        return kIOReturnNoMemory;
    }

    const NvHandle hMem = rmAllocHandle(adapter);
    NV_STATUS st = NV_ERR_GENERIC;

    if ((flags & NVRM_MEM_FLAG_VIDMEM) != 0) {
        uint32_t effectiveFlags = flags & ~NVRM_MEM_FLAG_ALLOW_4K;
        const bool wantBar1Cpu = ((flags & NVRM_MEM_FLAG_CPU_VISIBLE) != 0);
        const bool wantScanout = ((flags & NVRM_MEM_FLAG_SCANOUT) != 0);
        const bool wantBlockLinear = ((flags & NVRM_MEM_FLAG_BLOCK_LINEAR) != 0);
        // BAR1 CPU-visible and display ISO scanout VRAM must never use hardware compression.
        bool wantCompressed = (!wantBar1Cpu &&
                               !wantScanout &&
                               (flags & NVRM_MEM_FLAG_COMPRESSED) != 0 &&
                               adapter->info.compressionSupported != 0 &&
                               alignedSize >= kBigPageSizeBytes &&
                               !(alignedSize & (kBigPageSizeBytes - 1)));
        if (!wantCompressed) {
            effectiveFlags &= ~NVRM_MEM_FLAG_COMPRESSED;
        }
        // BAR1 CPU-visible VRAM stays on 64 KiB BIG pages to match non-ReBAR BAR1 page tables.
        const bool wantHuge =
            (!wantBar1Cpu && (flags & NVRM_MEM_FLAG_HUGE_PAGE) != 0 && !(alignedSize & kHugePageMask));
        if (wantScanout) {
            effectiveFlags |= NVRM_MEM_FLAG_CONTIGUOUS;
        }
        const bool wantContig = (effectiveFlags & NVRM_MEM_FLAG_CONTIGUOUS) != 0;
        const bool wantGpuCached = ((flags & NVRM_MEM_FLAG_GPU_CACHED) != 0);
        const uint32_t depthFlags = (wantBar1Cpu || wantScanout) ? 0U : (flags & NVRM_MEM_FLAG_DEPTH_MASK);

        if (wantBar1Cpu && (__atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE) || !adapter->safeToMmap)) {
            IOFree(handle, sizeof(NVRMMemoryHandle));
            return kIOReturnNotReady;
        }

        // Only the offline framebuffer needs a mapping before the upload budget exists.
        const bool offline = sizeBytes == kOfflineRangeBytes &&
                             flags == (NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_CPU_VISIBLE | NVRM_MEM_FLAG_CONTIGUOUS);
        const auto denyAperture = [&](uint64_t requested, void *mapping = nullptr) {
#ifdef DEBUG
            {
                NVScopedLock guard(adapter->displayFlipLock);
                // The readback page is the first budgeted allocation, before clients are published.
                const bool readback =
                    adapter->info.bar1WcBudgetBytes && !__atomic_load_n(&adapter->bar1Readback, __ATOMIC_ACQUIRE);
                const auto owner = offline ? Bar1Owner::Offline : readback ? Bar1Owner::Readback : Bar1Owner::Metal;
                logBar1Locked(adapter, owner, requested, true);
            }
#else
            (void)requested;
#endif
            if (handle->hMemory) {
                handle->kernelCpuAddr = mapping;
                retireBar1MemoryLocked(adapter, handle);
            } else {
                IOFree(handle, sizeof(*handle));
            }
            return kIOReturnNoResources;
        };
        const uint64_t bar1Reserve = (alignedSize + kBigPageMask) & ~kBigPageMask;
        if (wantBar1Cpu) {
            NVScopedLock aperture(adapter->bar1MapLock);
            if (!drainBar1ReleasesLocked(adapter))
                return denyAperture(alignedSize);
            if (!offline) {
                if (!reserveBar1WcBudget(adapter, bar1Reserve, flags))
                    return denyAperture(bar1Reserve);
                handle->bar1AccountedBytes = bar1Reserve;
            }
        }

        NV_MEMORY_ALLOCATION_PARAMS memParams {};
        const auto allocate = [&](uint64_t page) {
            return allocVidmemObject(adapter,
                                     hMem,
                                     alignedSize,
                                     page,
                                     wantContig,
                                     wantGpuCached,
                                     wantCompressed,
                                     wantBlockLinear,
                                     wantScanout,
                                     depthFlags,
                                     &memParams);
        };
        const auto allocateLarge = [&]() -> NV_STATUS {
            if (wantHuge && allocate(kHugePageSizeBytes) == NV_OK)
                return NV_OK;
            return allocate(kBigPageSizeBytes);
        };
        st = allocateLarge();
        if (st != NV_OK && wantCompressed) {
            wantCompressed = false;
            effectiveFlags &= ~NVRM_MEM_FLAG_COMPRESSED;
            st = allocateLarge();
        }
        if (st != NV_OK && (flags & NVRM_MEM_FLAG_ALLOW_4K) && !wantBar1Cpu && !wantContig)
            st = allocate(kSmallPageSizeBytes);

        if (st != NV_OK) {
            releaseBar1WcBudget(adapter, handle->bar1AccountedBytes);
            IOFree(handle, sizeof(NVRMMemoryHandle));
            return kIOReturnNoMemory;
        }
        handle->hMemory = hMem;

        const uint32_t page = DRF_VAL(OS32, _ATTR, _PAGE_SIZE, memParams.attr);
        if (page != NVOS32_ATTR_PAGE_SIZE_HUGE)
            effectiveFlags &= ~NVRM_MEM_FLAG_HUGE_PAGE;
        handle->smallPages = page == NVOS32_ATTR_PAGE_SIZE_4KB;
        if (wantCompressed &&
            (handle->smallPages || DRF_VAL(OS32, _ATTR, _COMPR, memParams.attr) == NVOS32_ATTR_COMPR_NONE)) {
            effectiveFlags &= ~NVRM_MEM_FLAG_COMPRESSED;
        }

        if (wantBar1Cpu) {
            NVNvkmsDeviceRef dev(adapter);
            if (dev.get())
                reclaimScanoutApertures(adapter, dev.get());
            else
                drainScanoutBackings(adapter, nullptr);
            NVScopedLock aperture(adapter->bar1MapLock);
            if (!drainBar1ReleasesLocked(adapter))
                return denyAperture(memParams.size);
            const uint64_t charge = (memParams.size + kBigPageMask) & ~kBigPageMask;
            if (charge < memParams.size || memParams.size < alignedSize)
                return denyAperture(charge);
            if (charge > bar1Reserve) {
                if (offline || !reserveBar1WcBudget(adapter, charge, flags, bar1Reserve))
                    return denyAperture(charge);
                handle->bar1AccountedBytes = charge;
            }
            const bool optionalDynamic = !offline && !adapter->bar1StaticBytes;
            if (optionalDynamic && !preservesDisplayCapacity(adapter, charge))
                return denyAperture(charge);

            // Map BAR1 in kernel space (bKernel=TRUE) so RM guarantees a single contiguous BAR1 range
            // and cross-PID rmUnmapMem succeeds without osAttachToProcess.
            void *bar1CpuPtr = nullptr;
            const NV_STATUS mapSt =
                rmMapMem(adapter->rmClient, adapter->rmDevice, hMem, 0, memParams.size, &bar1CpuPtr, 0);
            uint64_t bar1Phys = 0;
            uint64_t bar1Len = 0;
            const bool physOk = (mapSt == NV_OK &&
                                 bar1CpuPtr != nullptr &&
                                 NVRMOpenRegistry::lookupKernelMappingPhys(bar1CpuPtr, &bar1Phys, &bar1Len, true));
            const bool validBar1 =
                physOk &&
                bar1Len >= memParams.size &&
                coversBar1Mapping(adapter->info.bar1PhysAddr, adapter->info.bar1Length, bar1Phys, memParams.size) &&
                (!adapter->bar1StaticBytes ||
                 offline ||
                 coversBar1Mapping(adapter->info.bar1PhysAddr + adapter->bar1StaticOffset,
                                   adapter->bar1StaticBytes,
                                   bar1Phys,
                                   memParams.size));
            if (!validBar1 || (optionalDynamic && !preservesDisplayCapacity(adapter, 0)))
                return denyAperture(charge, mapSt == NV_OK ? bar1CpuPtr : nullptr);
            aperture.unlock();
            // Initialize every task-visible mapping before any CPU alias can be published.
            memset(bar1CpuPtr, 0, static_cast<size_t>(memParams.size));
            __asm__ volatile("sfence" ::: "memory");
            handle->kernelCpuAddr = bar1CpuPtr;
            handle->bar1BusAddr = bar1Phys;
        }

        handle->sizeBytes = memParams.size;
        handle->physOrDmaAddr = memParams.offset;
        handle->flags = effectiveFlags;
        handle->pageCount = static_cast<uint32_t>((memParams.size + 4095ULL) >> 12);
        handle->pteKind = memParams.format;
    } else {
        NvU32 os02Flags = DRF_DEF(OS02, _FLAGS, _LOCATION, _PCI) | DRF_DEF(OS02, _FLAGS, _KERNEL_MAPPING, _MAP);
        os02Flags |= ((flags & NVRM_MEM_FLAG_CONTIGUOUS) != 0) ? DRF_DEF(OS02, _FLAGS, _PHYSICALITY, _CONTIGUOUS)
                                                               : DRF_DEF(OS02, _FLAGS, _PHYSICALITY, _NONCONTIGUOUS);
        if ((flags & NVRM_MEM_FLAG_WRITE_COMB) != 0) {
            os02Flags |= DRF_DEF(OS02, _FLAGS, _COHERENCY, _WRITE_COMBINE);
        } else if ((flags & NVRM_MEM_FLAG_CACHED) != 0) {
            os02Flags |= DRF_DEF(OS02, _FLAGS, _COHERENCY, _CACHED);
        } else {
            os02Flags |= DRF_DEF(OS02, _FLAGS, _COHERENCY, _UNCACHED);
        }
        if ((flags & NVRM_MEM_FLAG_GPU_CACHED) != 0) {
            os02Flags |= DRF_DEF(OS02, _FLAGS, _GPU_CACHEABLE, _YES);
        }

        void *cpuAddr = nullptr;
        NvU64 limit = alignedSize - 1ULL;
        st = rmAllocMem64(adapter->rmClient, adapter->rmDevice, hMem, NV01_MEMORY_SYSTEM, os02Flags, &cpuAddr, &limit);
        if (st == NV_OK) {
            if (cpuAddr == nullptr) {
                rmFreeObj(adapter->rmClient, adapter->rmDevice, hMem);
                IOFree(handle, sizeof(NVRMMemoryHandle));
                return kIOReturnNoMemory;
            }
            handle->hMemory = hMem;
            handle->kernelCpuAddr = cpuAddr;
            handle->sizeBytes = alignedSize;
            handle->flags = flags;
            handle->pageCount = pageCount;
        }
    }

    if (st == NV_OK) {
        handle->refCount = 1;
        outDesc->sizeBytes = handle->sizeBytes;
        outDesc->physOrDmaAddr = handle->physOrDmaAddr;
        outDesc->bar1BusAddr = handle->bar1BusAddr;
        outDesc->kernelCpuAddr = handle->kernelCpuAddr;
        outDesc->flags = handle->flags;
        outDesc->pageCount = handle->pageCount;
        outDesc->rmMemoryHandle = handle->hMemory;
        outDesc->pteKind = handle->pteKind;
        *outHandle = handle;
        return kIOReturnSuccess;
    }

    IOFree(handle, sizeof(NVRMMemoryHandle));
    return kIOReturnNoMemory;
}

static IOReturn rmMemoryImportPhysInternal(NVRMOpenAdapter *adapter,
                                           uint64_t *pagePhysAddrs,
                                           uint32_t pageCount,
                                           bool takeOwnership,
                                           uint32_t flags,
                                           NVRMMemoryHandle **outHandle) {
    auto releaseInputPages = [&]() {
        if (takeOwnership && pagePhysAddrs != nullptr && pageCount > 0) {
            IOFree(pagePhysAddrs, sizeof(uint64_t) * pageCount);
            pagePhysAddrs = nullptr;
        }
    };

    if (adapter == nullptr || pagePhysAddrs == nullptr || pageCount == 0 || outHandle == nullptr) {
        releaseInputPages();
        return kIOReturnBadArgument;
    }
    *outHandle = nullptr;
    if (!adapter->rmClientReady) {
        releaseInputPages();
        return kIOReturnNotReady;
    }

    bool contiguous = true;
    for (uint32_t i = 1; i < pageCount; ++i) {
        if (pagePhysAddrs[i] != pagePhysAddrs[i - 1] + 4096ULL) {
            contiguous = false;
            break;
        }
    }

    const uint64_t firstPagePhys = pagePhysAddrs[0];
    const uint64_t sizeBytes = static_cast<uint64_t>(pageCount) << 12;
    // The scatter/gather descriptor consumes a 32-bit byte count even though the limit is 64-bit.
    if (!contiguous && sizeBytes > UINT32_MAX) {
        releaseInputPages();
        return kIOReturnBadArgument;
    }
    const NvHandle hMem = rmAllocHandle(adapter);

    NV_OS_DESC_MEMORY_ALLOCATION_PARAMS osDesc {};
    osDesc.type = NVOS32_TYPE_IMAGE;
    osDesc.limit = sizeBytes - 1ULL;
    osDesc.attr = DRF_DEF(OS32, _ATTR, _LOCATION, _PCI) | DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _4KB);
    if ((flags & NVRM_MEM_FLAG_WRITE_COMB) != 0) {
        osDesc.attr |= DRF_DEF(OS32, _ATTR, _COHERENCY, _WRITE_COMBINE);
    } else if ((flags & NVRM_MEM_FLAG_CACHED) != 0) {
        osDesc.attr |= DRF_DEF(OS32, _ATTR, _COHERENCY, _CACHED);
    } else {
        osDesc.attr |= DRF_DEF(OS32, _ATTR, _COHERENCY, _UNCACHED);
    }
    if ((flags & NVRM_MEM_FLAG_GPU_CACHED) != 0) {
        osDesc.attr2 |= DRF_DEF(OS32, _ATTR2, _GPU_CACHEABLE, _YES);
    }

    NV_STATUS st = NV_ERR_GENERIC;
    if (contiguous) {
        osDesc.attr |= DRF_DEF(OS32, _ATTR, _PHYSICALITY, _CONTIGUOUS);
        // NVOS32_DESCRIPTOR_TYPE_OS_PHYS_ADDR expects the physical address value in descriptor.
        osDesc.descriptor = NV_PTR_TO_NvP64(reinterpret_cast<void *>(static_cast<uintptr_t>(firstPagePhys)));
        osDesc.descriptorType = NVOS32_DESCRIPTOR_TYPE_OS_PHYS_ADDR;
        st = rmAllocObj(
            adapter->rmClient, adapter->rmDevice, hMem, NV01_MEMORY_SYSTEM_OS_DESCRIPTOR, &osDesc, sizeof(osDesc));
        releaseInputPages();
    } else {
        auto *imp = static_cast<NVRMSgtImport *>(IOMallocZero(sizeof(NVRMSgtImport)));
        if (imp == nullptr) {
            releaseInputPages();
            return kIOReturnNoMemory;
        }
        imp->physPages = pagePhysAddrs;
        imp->pageCount = pageCount;
        imp->refCount = 1;

        NVOS32_DESCRIPTOR_TYPE_OS_SGT_PTR_PARAMETERS sgtParams {};
        sgtParams.sgt = NV_PTR_TO_NvP64(imp);
        sgtParams.gem = NvP64_NULL;

        osDesc.attr |= DRF_DEF(OS32, _ATTR, _PHYSICALITY, _NONCONTIGUOUS);
        osDesc.descriptor = NV_PTR_TO_NvP64(&sgtParams);
        osDesc.descriptorType = NVOS32_DESCRIPTOR_TYPE_OS_SGT_PTR;
        st = rmAllocObj(
            adapter->rmClient, adapter->rmDevice, hMem, NV01_MEMORY_SYSTEM_OS_DESCRIPTOR, &osDesc, sizeof(osDesc));
        // Registration copies the list into the RM descriptor synchronously. Only the SGT token survives.
        imp->physPages = nullptr;
        releaseInputPages();
        releaseSgtImport(imp);
    }

    if (st != NV_OK) {
        return kIOReturnIOError;
    }

    auto *handle = static_cast<NVRMMemoryHandle *>(IOMallocZero(sizeof(NVRMMemoryHandle)));
    if (handle == nullptr) {
        rmFreeObj(adapter->rmClient, adapter->rmDevice, hMem);
        return kIOReturnNoMemory;
    }
    handle->hMemory = hMem;
    handle->physOrDmaAddr = firstPagePhys;
    handle->imported = true;
    handle->sizeBytes = sizeBytes;
    handle->flags = flags;
    handle->pageCount = pageCount;
    handle->refCount = 1;
    *outHandle = handle;
    return kIOReturnSuccess;
}

void rmMemoryRetain(NVRMMemoryHandle *handle) {
    if (handle != nullptr) {
        OSIncrementAtomic(&handle->refCount);
    }
}

RmReleaseGuard::~RmReleaseGuard() {
    // IOAccel completion can re-enter the accelerator. Drop even the outer VA teardown lock first.
    NVRMMemoryHandle *pending = nullptr;
    if (--releases.depth == 0) {
        pending = releases.completedImports.head;
        releases.completedImports.head = nullptr;
    }
    IORecursiveLockUnlock(releases.lock);
    while (auto *memory = pending) {
        pending = memory->nextDeferred;
        memory->releaseWire(memory->wire);
        IOFree(memory, sizeof(*memory));
    }
}

void rmMemoryRelease(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle) {
    if (adapter == nullptr || handle == nullptr) {
        return;
    }
    if (OSDecrementAtomic(&handle->refCount) > 1) {
        return;
    }
    RmReleaseGuard releases(adapter);
    if (adapter->rmClient && (handle->mappings || adapter->suspended || !adapter->rmClientReady)) {
        auto &queues = adapter->clientReleases;
        auto &batch = handle->mappings || !adapter->rmClientReady ? queues.quarantined : queues.sleeping;
        rmMemoryRetain(handle);
        batch.memory.push(handle);
        return;
    }
    if (handle->bar1BusAddr) {
        NVScopedLock aperture(adapter->bar1MapLock);
        retireBar1MemoryLocked(adapter, handle);
        return;
    }
    if (adapter->rmClientReady && handle->hMemory)
        rmFreeObj(adapter->rmClient, adapter->rmDevice, handle->hMemory);
    if (handle->releaseWire) {
        adapter->clientReleases.completedImports.push(handle);
        return;
    }
    if (handle->dma) {
        auto *descriptor = const_cast<IOMemoryDescriptor *>(handle->dma->getMemoryDescriptor());
        handle->dma->clearMemoryDescriptor(true);
        handle->dma->release();
        descriptor->complete(kIODirectionInOut);
        descriptor->release();
    }
    IOFree(handle, sizeof(NVRMMemoryHandle));
}

static bool rmTryReserveSysmemVa(NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace, NVRMVaReservation &slot) {
    NV_MEMORY_ALLOCATION_PARAMS params {};
    params.owner = NVOS32_TYPE_OWNER_RM;
    params.type = NVOS32_TYPE_IMAGE;
    params.hVASpace = vaspace->hVASpace;
    params.offset = slot.base;
    params.size = slot.length;
    params.alignment = 4096;
    params.flags =
        NVOS32_ALLOC_FLAGS_VIRTUAL | NVOS32_ALLOC_FLAGS_FIXED_ADDRESS_ALLOCATE | NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE;
    params.attr = DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _4KB);
#ifdef DEBUG
    if (gDebugLogging) {
        ++vaspace->reservationAttempts;
    }
#endif
    const NvHandle handle = rmAllocHandle(adapter);
    if (rmAllocObj(adapter->rmClient, adapter->rmDevice, handle, NV50_MEMORY_VIRTUAL, &params, sizeof(params)) !=
        NV_OK) {
        return false;
    }
    slot.hVirtual = handle;
    return params.offset == slot.base && params.size == slot.length;
}

// Only the empty VA allocation survives unmap. RM still binds each new backing and invalidates on every detach.
static bool rmPrepareFixedVa(NVRMOpenAdapter *adapter,
                             NVRMVASpaceHandle *vaspace,
                             uint64_t base,
                             uint64_t length,
                             bool eligible,
                             NVRMVaReservation *&selected) {
    for (auto &slot : vaspace->reservations) {
        if (base >= slot.base + slot.length || slot.base >= base + length) {
            continue;
        }
        if (slot.hMapped) {
            return false;
        }
        if (eligible && slot.base == base && slot.length == length) {
            if (!slot.hVirtual && !rmTryReserveSysmemVa(adapter, vaspace, slot)) {
                return rmDropReservation(adapter, slot);
            }
            selected = &slot;
            return true;
        }
        if (!rmDropReservation(adapter, slot)) {
            return false;
        }
    }
    if (!eligible) {
        return true;
    }

    // First use stays on the ordinary map path. Reserve page tables only for a recurring span.
    for (uint32_t i = 0; i < kVaReservationCount; ++i) {
        auto &slot = vaspace->reservations[vaspace->nextReservation];
        vaspace->nextReservation = (vaspace->nextReservation + 1) % kVaReservationCount;
        if (!slot.hMapped) {
            if (!rmDropReservation(adapter, slot)) {
                return false;
            }
            slot.base = base;
            slot.length = length;
            selected = &slot;
            break;
        }
    }
    return true;
}

static bool vaRangeEnsureSpanCapLocked(NVRMVaRangeHandle *range, uint32_t needed) {
    if (needed <= range->spanCap)
        return true;
    uint32_t newCap = range->spanCap ? range->spanCap * 2U : 8U;
    while (newCap < needed) {
        if (newCap > (1U << 20))
            return false;
        newCap *= 2U;
    }
    auto *next = static_cast<NVRMVaSpan *>(IOMallocZero(sizeof(NVRMVaSpan) * newCap));
    if (!next)
        return false;
    if (range->spans) {
        memcpy(next, range->spans, sizeof(NVRMVaSpan) * range->spanCount);
        IOFree(range->spans, sizeof(NVRMVaSpan) * range->spanCap);
    }
    range->spans = next;
    range->spanCap = newCap;
    return true;
}

static IOReturn vaRangeUnmapOverlapLocked(NVRMOpenAdapter *adapter,
                                          NVRMVaRangeHandle *range,
                                          uint64_t unmapStart,
                                          uint64_t unmapEnd) {
    NVRMVASpaceHandle *vaspace = range->vaspace;
    // Spans are sorted and disjoint. Removing the tail first keeps full teardown linear.
    for (uint32_t i = range->spanCount; i-- > 0;) {
        const uint64_t start = range->spans[i].gpuVa;
        const uint64_t end = start + range->spans[i].length;
        if (end <= unmapStart)
            break;
        if (start >= unmapEnd)
            continue;

        const uint64_t first = start > unmapStart ? start : unmapStart;
        const uint64_t last = end < unmapEnd ? end : unmapEnd;
        const bool whole = first == start && last == end;
        if (first > start && last < end && !vaRangeEnsureSpanCapLocked(range, range->spanCount + 1U))
            return kIOReturnNoMemory;

        NVRMVaSpan &span = range->spans[i];
        NVRMMemoryHandle *mem = span.memory;
        // RM takes zero length for a whole mapping, including a previous split.
        if (rmUnmapMemDmaEx(adapter->rmClient,
                            adapter->rmDevice,
                            range->hVirtual,
                            mem->hMemory,
                            0,
                            first,
                            whole ? 0 : last - first) != NV_OK)
            return kIOReturnIOError;

        const uint32_t tail = range->spanCount - i - 1U;
        if (whole) {
            OSDecrementAtomic(&mem->mappings);
            OSDecrementAtomic(&vaspace->mappings);
            rmMemoryRelease(adapter, mem);
            if (tail)
                memmove(&span, &range->spans[i + 1U], sizeof(NVRMVaSpan) * tail);
            --range->spanCount;
        } else if (first == start) {
            span.gpuVa = last;
            span.length = end - last;
        } else {
            span.length = first - start;
            if (last < end) {
                rmMemoryRetain(mem);
                OSIncrementAtomic(&mem->mappings);
                OSIncrementAtomic(&vaspace->mappings);
                if (tail)
                    memmove(&range->spans[i + 2U], &range->spans[i + 1U], sizeof(NVRMVaSpan) * tail);
                range->spans[i + 1U] = NVRMVaSpan {last, end - last, mem};
                ++range->spanCount;
            }
        }
    }
    return kIOReturnSuccess;
}

IOReturn rmVaspaceReserveVa(NVRMOpenAdapter *adapter,
                            NVRMVASpaceHandle *vaspace,
                            uint64_t fixedGpuVa,
                            uint64_t sizeBytes,
                            uint64_t alignBytes,
                            uint32_t flags,
                            uint64_t *outGpuVa,
                            NVRMVaRangeHandle **outVaRange) {
    if (!adapter || !vaspace || !outGpuVa || !outVaRange || sizeBytes == 0 || (sizeBytes & 4095ULL) != 0) {
        return kIOReturnBadArgument;
    }
    *outGpuVa = 0;
    *outVaRange = nullptr;
    if (!adapter->rmClientReady || !vaspace->hVASpace) {
        return kIOReturnNotReady;
    }
    if ((flags & NVRM_VA_FLAG_FIXED) &&
        (fixedGpuVa == 0 || (fixedGpuVa & 4095ULL) != 0 || fixedGpuVa > UINT64_MAX - sizeBytes)) {
        return kIOReturnBadArgument;
    }
    uint64_t align = alignBytes ? alignBytes : kSmallPageSizeBytes;
    if (align < kSmallPageSizeBytes || (align & (align - 1ULL)) != 0) {
        return kIOReturnBadArgument;
    }

    auto *range = static_cast<NVRMVaRangeHandle *>(IOMallocZero(sizeof(NVRMVaRangeHandle)));
    if (!range) {
        return kIOReturnNoMemory;
    }
    range->lock = IOLockAlloc();
    if (!range->lock) {
        IOFree(range, sizeof(NVRMVaRangeHandle));
        return kIOReturnNoMemory;
    }

    NV_MEMORY_ALLOCATION_PARAMS params {};
    params.owner = NVOS32_TYPE_OWNER_RM;
    params.type = NVOS32_TYPE_IMAGE;
    params.hVASpace = vaspace->hVASpace;
    params.size = sizeBytes;
    params.alignment = align;
    params.flags = NVOS32_ALLOC_FLAGS_VIRTUAL | NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE;
    if (flags & NVRM_VA_FLAG_SPARSE) {
        params.flags |= NVOS32_ALLOC_FLAGS_SPARSE;
    }
    if (flags & NVRM_VA_FLAG_FIXED) {
        params.flags |= NVOS32_ALLOC_FLAGS_FIXED_ADDRESS_ALLOCATE;
        params.offset = fixedGpuVa;
    }
    if (flags & NVRM_VA_FLAG_PAGE_4KB) {
        params.attr = DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _4KB);
    } else if (flags & NVRM_VA_FLAG_PAGE_HUGE) {
        params.attr = DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _HUGE);
    } else if (flags & NVRM_VA_FLAG_PAGE_BIG) {
        params.attr = DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _BIG);
    } else {
        params.attr = DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _DEFAULT);
    }

    const NvHandle hVirtual = rmAllocHandle(adapter);
    NV_STATUS st =
        rmAllocObj(adapter->rmClient, adapter->rmDevice, hVirtual, NV50_MEMORY_VIRTUAL, &params, sizeof(params));
    if (st != NV_OK && (flags & (NVRM_VA_FLAG_PAGE_HUGE | NVRM_VA_FLAG_PAGE_BIG))) {
        params.attr = DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _DEFAULT);
        params.offset = (flags & NVRM_VA_FLAG_FIXED) ? fixedGpuVa : 0;
        params.size = sizeBytes;
        st = rmAllocObj(adapter->rmClient, adapter->rmDevice, hVirtual, NV50_MEMORY_VIRTUAL, &params, sizeof(params));
    }
    if (st != NV_OK || params.offset == 0 || params.size < sizeBytes) {
        if (st == NV_OK) {
            rmFreeObj(adapter->rmClient, adapter->rmDevice, hVirtual);
        }
        IOLockFree(range->lock);
        IOFree(range, sizeof(NVRMVaRangeHandle));
        return kIOReturnNoResources;
    }

    rmVaspaceRetain(vaspace);
    range->vaspace = vaspace;
    range->hVirtual = hVirtual;
    range->base = params.offset;
    range->size = sizeBytes;
    range->flags = flags;
    *outGpuVa = range->base;
    *outVaRange = range;
    return kIOReturnSuccess;
}

IOReturn rmVaspaceFreeVa(NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace, NVRMVaRangeHandle *vaRange) {
    if (!adapter || !vaRange || vaRange->vaspace != vaspace)
        return kIOReturnBadArgument;

    RmReleaseGuard releases(adapter);
    auto &queues = adapter->clientReleases;
    if (adapter->rmClient && (adapter->suspended || !adapter->rmClientReady)) {
        auto &batch = adapter->rmClientReady ? queues.sleeping : queues.quarantined;
        batch.ranges.push(vaRange);
        return kIOReturnNotReady;
    }
    if (adapter->rmClient) {
        IOReturn rc = vaRangeUnmapOverlapLocked(adapter, vaRange, vaRange->base, vaRange->base + vaRange->size);
        if (rc == kIOReturnSuccess &&
            vaRange->hVirtual &&
            rmFreeObj(adapter->rmClient, adapter->rmDevice, vaRange->hVirtual) != NV_OK)
            rc = kIOReturnIOError;
        if (rc != kIOReturnSuccess) {
            // Keep the mapping references and the VA reserved until RM destroys the client.
            NVRM_LOG("GPU VA detach failed (0x%x), retaining the range", rc);
            queues.quarantined.ranges.push(vaRange);
            return rc;
        }
    } else {
        for (uint32_t i = 0; i < vaRange->spanCount; ++i) {
            auto *mem = vaRange->spans[i].memory;
            OSDecrementAtomic(&mem->mappings);
            OSDecrementAtomic(&vaspace->mappings);
            rmMemoryRelease(adapter, mem);
        }
    }
    if (vaRange->spans) {
        IOFree(vaRange->spans, sizeof(NVRMVaSpan) * vaRange->spanCap);
        vaRange->spans = nullptr;
        vaRange->spanCap = 0;
    }
    IOLockFree(vaRange->lock);
    if (vaRange->vaspace) {
        rmVaspaceFree(adapter, vaRange->vaspace);
    }
    IOFree(vaRange, sizeof(NVRMVaRangeHandle));
    return kIOReturnSuccess;
}

IOReturn rmMemoryMapGpuVaEx(NVRMOpenAdapter *adapter,
                            NVRMVASpaceHandle *vaspace,
                            NVRMVaRangeHandle *vaRange,
                            NVRMMemoryHandle *memory,
                            uint64_t fixedGpuVa,
                            uint64_t offsetBytes,
                            uint64_t sizeBytes,
                            uint32_t flags,
                            uint32_t pteKind,
                            uint64_t *outGpuVa) {
    if (!adapter || !vaspace || !vaRange || !memory || !outGpuVa) {
        return kIOReturnBadArgument;
    }
    *outGpuVa = 0;
    if (!adapter->rmClientReady || !memory->hMemory || !vaRange->hVirtual || vaRange->vaspace != vaspace) {
        return kIOReturnNotReady;
    }
    if (offsetBytes >= memory->sizeBytes) {
        return kIOReturnBadArgument;
    }
    const uint64_t remaining = memory->sizeBytes - offsetBytes;
    const uint64_t mapLen = sizeBytes ? sizeBytes : remaining;
    if (mapLen == 0 || mapLen > remaining || (mapLen & 4095ULL) != 0 || (offsetBytes & 4095ULL) != 0) {
        return kIOReturnBadArgument;
    }
    const uint64_t targetVa = fixedGpuVa ? fixedGpuVa : vaRange->base;
    if (targetVa < vaRange->base ||
        targetVa > UINT64_MAX - mapLen ||
        (targetVa + mapLen) > (vaRange->base + vaRange->size) ||
        (targetVa & 4095ULL) != 0) {
        return kIOReturnBadArgument;
    }

    NVScopedLock guard(vaRange->lock);
    // Unmap any existing overlapping spans inside this VA range (matching Vulkan sparse rebind semantics).
    const IOReturn unmapRc = vaRangeUnmapOverlapLocked(adapter, vaRange, targetVa, targetVa + mapLen);
    if (unmapRc != kIOReturnSuccess) {
        return unmapRc;
    }
    if (!vaRangeEnsureSpanCapLocked(vaRange, vaRange->spanCount + 1U)) {
        return kIOReturnNoMemory;
    }

    NvU32 dmaFlags = DRF_DEF(OS46, _FLAGS, _CACHE_SNOOP, _ENABLE) | DRF_DEF(OS46, _FLAGS, _DMA_OFFSET_FIXED, _TRUE);
    if (memory->imported) {
        dmaFlags |= (memory->flags & NVRM_MEM_FLAG_GPU_CACHED) ? DRF_DEF(OS46, _FLAGS, _GPU_CACHEABLE, _YES)
                                                               : DRF_DEF(OS46, _FLAGS, _GPU_CACHEABLE, _NO);
    }
    if (flags & NVRM_MAP_EX_FLAG_READ_ONLY) {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_ONLY);
    } else {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_WRITE);
    }
    NvV32 kindOverride = 0;
    if (flags & NVRM_MAP_EX_FLAG_PTE_KIND_OVERRIDE) {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _PAGE_KIND_OVERRIDE, _YES);
        kindOverride = static_cast<NvV32>(pteKind);
    }

    const uint64_t geometry = offsetBytes | targetVa | mapLen;
    const bool force4k = (flags & NVRM_MAP_EX_FLAG_PAGE_4KB) != 0;
    const bool allowBig = !force4k &&
                          (memory->flags & NVRM_MEM_FLAG_VIDMEM) &&
                          !memory->smallPages &&
                          !(geometry & (kBigPageSizeBytes - 1ULL));
    const bool tryHuge = allowBig &&
                         ((flags & NVRM_MAP_EX_FLAG_PAGE_HUGE) || (memory->flags & NVRM_MEM_FLAG_HUGE_PAGE)) &&
                         !(geometry & kHugePageMask);

    if (tryHuge) {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _HUGE);
    } else if (allowBig) {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _BIG);
    } else {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _4KB);
    }

    NvU64 gpuVa = targetVa;
    NV_STATUS st = rmMapMemDmaEx(adapter->rmClient,
                                 adapter->rmDevice,
                                 vaRange->hVirtual,
                                 memory->hMemory,
                                 offsetBytes,
                                 mapLen,
                                 dmaFlags,
                                 kindOverride,
                                 &gpuVa);
    if (st != NV_OK && tryHuge) {
        NvU32 bigFlags = (dmaFlags & ~DRF_SHIFTMASK(NVOS46_FLAGS_PAGE_SIZE)) | DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _BIG);
        gpuVa = targetVa;
        st = rmMapMemDmaEx(adapter->rmClient,
                           adapter->rmDevice,
                           vaRange->hVirtual,
                           memory->hMemory,
                           offsetBytes,
                           mapLen,
                           bigFlags,
                           kindOverride,
                           &gpuVa);
    }
    if (st != NV_OK && allowBig) {
        NvU32 smallFlags =
            (dmaFlags & ~DRF_SHIFTMASK(NVOS46_FLAGS_PAGE_SIZE)) | DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _4KB);
        gpuVa = targetVa;
        st = rmMapMemDmaEx(adapter->rmClient,
                           adapter->rmDevice,
                           vaRange->hVirtual,
                           memory->hMemory,
                           offsetBytes,
                           mapLen,
                           smallFlags,
                           kindOverride,
                           &gpuVa);
    }
    if (st != NV_OK) {
        return kIOReturnIOError;
    }

    rmMemoryRetain(memory);
    OSIncrementAtomic(&memory->mappings);
    OSIncrementAtomic(&vaspace->mappings);

    // Insert span sorted by gpuVa.
    uint32_t ins = 0;
    while (ins < vaRange->spanCount && vaRange->spans[ins].gpuVa < gpuVa) {
        ++ins;
    }
    if (ins < vaRange->spanCount) {
        memmove(&vaRange->spans[ins + 1U], &vaRange->spans[ins], sizeof(NVRMVaSpan) * (vaRange->spanCount - ins));
    }
    vaRange->spans[ins] = NVRMVaSpan {gpuVa, mapLen, memory};
    ++vaRange->spanCount;
    *outGpuVa = gpuVa;
    return kIOReturnSuccess;
}

IOReturn rmMemoryUnmapGpuVaRange(NVRMOpenAdapter *adapter,
                                 NVRMVASpaceHandle *vaspace,
                                 NVRMVaRangeHandle *vaRange,
                                 uint64_t gpuVa,
                                 uint64_t sizeBytes) {
    if (!adapter ||
        !vaRange ||
        sizeBytes == 0 ||
        gpuVa < vaRange->base ||
        gpuVa > UINT64_MAX - sizeBytes ||
        (gpuVa + sizeBytes) > (vaRange->base + vaRange->size)) {
        return kIOReturnBadArgument;
    }
    if (vaspace && vaRange->vaspace != vaspace) {
        return kIOReturnBadArgument;
    }
    if (!adapter->rmClientReady || adapter->suspended) {
        return kIOReturnNotReady;
    }
    NVScopedLock guard(vaRange->lock);
    return vaRangeUnmapOverlapLocked(adapter, vaRange, gpuVa, gpuVa + sizeBytes);
}

IOReturn rmMemoryMapGpuVa(NVRMOpenAdapter *adapter,
                          NVRMVASpaceHandle *vaspace,
                          NVRMMemoryHandle *memory,
                          uint64_t fixedGpuVa,
                          uint64_t offsetBytes,
                          uint64_t sizeBytes,
                          uint32_t flags,
                          uint64_t *outGpuVa) {
    if (adapter == nullptr || memory == nullptr || outGpuVa == nullptr) {
        return kIOReturnBadArgument;
    }
    *outGpuVa = 0;
    if (!adapter->rmClientReady || memory->hMemory == 0) {
        return kIOReturnNotReady;
    }

    const NvHandle hDma = vaspace ? vaspace->hVirtMem : adapter->rmDefaultVirtMem;
    if (!hDma || (vaspace && !vaspace->hVASpace)) {
        return kIOReturnNotReady;
    }
    if (offsetBytes >= memory->sizeBytes) {
        return kIOReturnBadArgument;
    }
    const uint64_t remaining = memory->sizeBytes - offsetBytes;
    const uint64_t mapLen = sizeBytes ? sizeBytes : remaining;
    if (mapLen > remaining || fixedGpuVa > UINT64_MAX - mapLen) {
        return kIOReturnBadArgument;
    }

    NvU32 dmaFlags = DRF_DEF(OS46, _FLAGS, _CACHE_SNOOP, _ENABLE);
    // PHYS descriptors default to uncached even when the import requested GPU caching.
    if (memory->imported) {
        dmaFlags |= (memory->flags & NVRM_MEM_FLAG_GPU_CACHED) ? DRF_DEF(OS46, _FLAGS, _GPU_CACHEABLE, _YES)
                                                               : DRF_DEF(OS46, _FLAGS, _GPU_CACHEABLE, _NO);
    }
    const uint64_t geometry = offsetBytes | fixedGpuVa | mapLen;
    const bool allowBigMap =
        (memory->flags & NVRM_MEM_FLAG_VIDMEM) && !memory->smallPages && !(geometry & (kBigPageSizeBytes - 1));
    const bool tryHugeMap = allowBigMap && (memory->flags & NVRM_MEM_FLAG_HUGE_PAGE) && !(geometry & kHugePageMask);

    if (tryHugeMap) {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _HUGE);
    } else if (allowBigMap) {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _BIG);
    } else {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _4KB);
    }
    if ((flags & NVRM_MEM_FLAG_READ_ONLY) != 0) {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_ONLY);
    } else {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_WRITE);
    }

    NvU64 gpuVa = fixedGpuVa;
    if (fixedGpuVa != 0) {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _DMA_OFFSET_FIXED, _TRUE);
    }

    NVScopedLock guard(vaspace && fixedGpuVa ? vaspace->reservationLock : nullptr);
    NVRMVaReservation *slot = nullptr;
    if (vaspace && fixedGpuVa && vaspace->reservationLock) {
        // Bound the retained 4 KiB leaf coverage to 512 MiB per task.
        const bool eligible = (memory->flags & (NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_SYSMEM)) == NVRM_MEM_FLAG_SYSMEM &&
                              !offsetBytes &&
                              mapLen == memory->sizeBytes &&
                              !(fixedGpuVa & 4095ULL) &&
                              !(mapLen & 4095ULL) &&
                              mapLen >= kHugePageSizeBytes &&
                              mapLen <= (64ULL << 20);
        if (!rmPrepareFixedVa(adapter, vaspace, fixedGpuVa, mapLen, eligible, slot)) {
            return kIOReturnIOError;
        }
    }
    NV_STATUS st = rmMapMemDma(adapter->rmClient,
                               adapter->rmDevice,
                               slot && slot->hVirtual ? slot->hVirtual : hDma,
                               memory->hMemory,
                               offsetBytes,
                               mapLen,
                               dmaFlags,
                               &gpuVa);
    if (slot && slot->hVirtual && st != NV_OK) {
        if (!rmDropReservation(adapter, *slot))
            return kIOReturnIOError;
        slot = nullptr;
        gpuVa = fixedGpuVa;
        st = rmMapMemDma(
            adapter->rmClient, adapter->rmDevice, hDma, memory->hMemory, offsetBytes, mapLen, dmaFlags, &gpuVa);
    }
    if (st != NV_OK && tryHugeMap) {
        NvU32 bigFlags = (dmaFlags & ~DRF_SHIFTMASK(NVOS46_FLAGS_PAGE_SIZE)) | DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _BIG);
        gpuVa = fixedGpuVa;
        st = rmMapMemDma(
            adapter->rmClient, adapter->rmDevice, hDma, memory->hMemory, offsetBytes, mapLen, bigFlags, &gpuVa);
    }
    if (st != NV_OK && allowBigMap) {
        // Fall back to 4 KiB PTEs when remapping at a fixed VA whose PDE block constrains page size.
        NvU32 smallFlags =
            (dmaFlags & ~DRF_SHIFTMASK(NVOS46_FLAGS_PAGE_SIZE)) | DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _4KB);
        gpuVa = fixedGpuVa;
        st = rmMapMemDma(
            adapter->rmClient, adapter->rmDevice, hDma, memory->hMemory, offsetBytes, mapLen, smallFlags, &gpuVa);
    }
    if (slot) {
        if (st == NV_OK) {
            // The fixed-address caller must retire even a mismatched result through the original mapper.
            slot->mappedVa = gpuVa;
            slot->hMapped = memory->hMemory;
#ifdef DEBUG
            if (gDebugLogging && slot->hVirtual) {
                ++vaspace->reservedBinds;
            }
#endif
        } else {
            rmDropReservation(adapter, *slot);
        }
    }
    if (st != NV_OK) {
        return kIOReturnIOError;
    }

    // A last release cannot destroy either end of a translation that RM still owns.
    OSIncrementAtomic(&memory->mappings);
    if (vaspace)
        OSIncrementAtomic(&vaspace->mappings);
    *outGpuVa = gpuVa;
    return kIOReturnSuccess;
}

static IOReturn unmapGpuVa(NVRMOpenAdapter *adapter,
                           NVRMVASpaceHandle *vaspace,
                           NVRMMemoryHandle *memory,
                           uint64_t gpuVa) {
    const NvHandle hDma = vaspace ? vaspace->hVirtMem : adapter->rmDefaultVirtMem;
    if (vaspace && !vaspace->hVASpace) {
        return kIOReturnIOError;
    }
    NVScopedLock guard(vaspace ? vaspace->reservationLock : nullptr);
    NVRMVaReservation *mapped = nullptr;
    if (vaspace && vaspace->reservationLock) {
        for (auto &slot : vaspace->reservations) {
            if (slot.mappedVa == gpuVa && slot.hMapped) {
                if (slot.hMapped != memory->hMemory) {
                    return kIOReturnBadArgument;
                }
                mapped = &slot;
                break;
            }
        }
    }
    const NV_STATUS status = rmUnmapMemDma(adapter->rmClient,
                                           adapter->rmDevice,
                                           mapped && mapped->hVirtual ? mapped->hVirtual : hDma,
                                           memory->hMemory,
                                           0,
                                           gpuVa);
    if (status != NV_OK)
        return kIOReturnIOError;
    if (mapped) {
        mapped->hMapped = 0;
        if (mapped->mappedVa != mapped->base)
            rmDropReservation(adapter, *mapped);
    }
    OSDecrementAtomic(&memory->mappings);
    if (vaspace)
        OSDecrementAtomic(&vaspace->mappings);
    return kIOReturnSuccess;
}

IOReturn rmMemoryUnmapGpuVa(NVRMOpenAdapter *adapter,
                            NVRMVASpaceHandle *vaspace,
                            NVRMMemoryHandle *memory,
                            uint64_t gpuVa) {
    if (!adapter || !memory || !gpuVa)
        return kIOReturnBadArgument;
    RmReleaseGuard guard(adapter);
    if (!adapter->rmClientReady)
        return kIOReturnNotReady;
    if (!adapter->suspended)
        return unmapGpuVa(adapter, vaspace, memory, gpuVa);

    auto *entry = static_cast<NVRMPendingUnmap *>(IOMalloc(sizeof(NVRMPendingUnmap)));
    if (!entry)
        return kIOReturnNoMemory;
    rmVaspaceRetain(vaspace);
    rmMemoryRetain(memory);
    *entry = NVRMPendingUnmap {adapter->clientReleases.unmaps, vaspace, memory, gpuVa};
    adapter->clientReleases.unmaps = entry;
    return kIOReturnSuccess;
}

static NvU32 translateEngineType(NVRMOpenAdapter *adapter, uint32_t engineType) {
    switch (engineType) {
    case NVRM_ENGINE_COPY: {
        const uint32_t idx = __atomic_fetch_add(&adapter->asyncCopyEngineCursor, 1U, __ATOMIC_RELAXED);
        return adapter->asyncCopyEngines[idx % adapter->asyncCopyEngineCount];
    }
    case NVRM_ENGINE_NVDEC:
        if (!adapter->info.nvdecEngineCount) {
            return NV2080_ENGINE_TYPE_NULL;
        }
        return adapter->nvdecEngines[__atomic_fetch_add(&adapter->nvdecEngineCursor, 1U, __ATOMIC_RELAXED) %
                                     adapter->info.nvdecEngineCount];
    case NVRM_ENGINE_NVENC:
        if (!adapter->info.nvencEngineCount) {
            return NV2080_ENGINE_TYPE_NULL;
        }
        return adapter->nvencEngines[__atomic_fetch_add(&adapter->nvencEngineCursor, 1U, __ATOMIC_RELAXED) %
                                     adapter->info.nvencEngineCount];
    case NVRM_ENGINE_ASYNC_COMPUTE: {
        if (!adapter->secondaryGrEngineCount)
            return NV2080_ENGINE_TYPE_NULL;
        const uint32_t idx = __atomic_fetch_add(&adapter->asyncComputeGrCursor, 1U, __ATOMIC_RELAXED);
        return adapter->secondaryGrEngines[idx % adapter->secondaryGrEngineCount];
    }
    case NVRM_ENGINE_GR:
        return NV2080_ENGINE_TYPE_GR0;
    default:
        return NV2080_ENGINE_TYPE_NULL;
    }
}

static NvU32 translatePriorityToInterleave(uint32_t priorityLevel) {
    switch (priorityLevel) {
    case NVRM_CHANNEL_PRIORITY_HIGH:
        return NVA06C_CTRL_INTERLEAVE_LEVEL_HIGH;
    case NVRM_CHANNEL_PRIORITY_LOW:
        return NVA06C_CTRL_INTERLEAVE_LEVEL_LOW;
    default:
        return NVA06C_CTRL_INTERLEAVE_LEVEL_MEDIUM;
    }
}

static void applyTsgInterleaveLevel(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch) {
    if (adapter == nullptr || ch == nullptr || !adapter->rmClientReady || ch->hTsg == 0) {
        return;
    }
    NVA06C_CTRL_SET_INTERLEAVE_LEVEL_PARAMS ilParams {};
    ilParams.tsgInterleaveLevel = translatePriorityToInterleave(ch->priorityLevel);
    if (ilParams.tsgInterleaveLevel == NVA06C_CTRL_INTERLEAVE_LEVEL_HIGH && !os_is_administrator()) {
        ilParams.tsgInterleaveLevel = NVA06C_CTRL_INTERLEAVE_LEVEL_MEDIUM;
    }
    NV_STATUS st =
        rmControl(adapter->rmClient, ch->hTsg, NVA06C_CTRL_CMD_SET_INTERLEAVE_LEVEL, &ilParams, sizeof(ilParams));
    if (st != NV_OK && ilParams.tsgInterleaveLevel == NVA06C_CTRL_INTERLEAVE_LEVEL_HIGH) {
        ilParams.tsgInterleaveLevel = NVA06C_CTRL_INTERLEAVE_LEVEL_MEDIUM;
        (void)rmControl(adapter->rmClient, ch->hTsg, NVA06C_CTRL_CMD_SET_INTERLEAVE_LEVEL, &ilParams, sizeof(ilParams));
    }
}

static bool releaseZcullMemory(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch) {
    auto *memory = ch->zcullMemory;
    if (!memory)
        return true;
    if (ch->zcullMapBase) {
        if (rmMemoryUnmapGpuVa(adapter, ch->vaspace, memory, ch->zcullMapBase) != kIOReturnSuccess)
            return false;
        ch->zcullMapBase = 0;
    }
    // The channel owns the only reference to this system allocation until RM confirms the free.
    if (rmFreeObj(adapter->rmClient, adapter->rmDevice, memory->hMemory) != NV_OK)
        return false;
    memory->hMemory = 0;
    rmMemoryRelease(adapter, memory);
    ch->zcullMemory = nullptr;
    return true;
}

static void bindZcull(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch) {
    NV2080_CTRL_GR_GET_ENGINE_CONTEXT_PROPERTIES_PARAMS props {};
    props.grRouteInfo.flags = NV2080_CTRL_GR_ROUTE_INFO_FLAGS_TYPE_CHANNEL;
    props.grRouteInfo.route = ch->hChannel;
    props.engineId = NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID_GRAPHICS_ZCULL;
    const auto client = adapter->rmClient;
    const auto subdevice = adapter->rmSubDevice;
    if (rmControl(client, subdevice, NV2080_CTRL_CMD_GR_GET_ENGINE_CONTEXT_PROPERTIES, &props, sizeof(props)) !=
            NV_OK ||
        !props.bInfoPopulated ||
        !props.size ||
        props.size == UINT32_MAX ||
        !props.alignment ||
        props.alignment == UINT32_MAX)
        return;

    const uint64_t length = uint64_t(props.size) + props.alignment - 1;
    NVRMMemoryDesc desc {};
    if (rmMemoryAlloc(adapter, length, NVRM_MEM_FLAG_SYSMEM | NVRM_MEM_FLAG_CACHED, &ch->zcullMemory, &desc) !=
        kIOReturnSuccess)
        return;
    memset(desc.kernelCpuAddr, 0, desc.sizeBytes);
    __asm__ __volatile__("sfence" ::: "memory");
    if (rmMemoryMapGpuVa(adapter, ch->vaspace, ch->zcullMemory, 0, 0, 0, 0, &ch->zcullMapBase) != kIOReturnSuccess) {
        releaseZcullMemory(adapter, ch);
        return;
    }
    const uint64_t base = ch->zcullMapBase;
    if (!base || base > UINT64_MAX - length)
        return;
    NV2080_CTRL_GR_CTXSW_ZCULL_BIND_PARAMS bind {};
    bind.hClient = client;
    bind.hChannel = ch->hChannel;
    bind.vMemPtr = ((base + props.alignment - 1) / props.alignment) * props.alignment;
    bind.zcullMode = NV2080_CTRL_CTXSW_ZCULL_MODE_SEPARATE_BUFFER;
    // Even an unsuccessful bind may have installed the save address in the context.
    if (rmControl(client, subdevice, NV2080_CTRL_CMD_GR_CTXSW_ZCULL_BIND, &bind, sizeof(bind)) != NV_OK)
        return;
    NV2080_CTRL_GR_GET_CTXSW_MODES_PARAMS modes {};
    modes.hChannel = ch->hChannel;
    ch->zcullReady = rmControl(client, subdevice, NV2080_CTRL_CMD_GR_GET_CTXSW_MODES, &modes, sizeof(modes)) == NV_OK &&
                     modes.zcullMode == NV2080_CTRL_CTXSW_ZCULL_MODE_SEPARATE_BUFFER;
}

static bool releaseChannelHwObjects(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch) {
    const auto client = adapter->rmClient;
    const auto device = adapter->rmDevice;
    for (uint32_t i = 0; i < ch->engineObjCount; ++i)
        rmFreeObj(client, ch->hChannel, ch->hEngineObjs[i]);
    ch->engineObjCount = 0;
    if (ch->hChannel && rmFreeObj(client, ch->hTsg ? ch->hTsg : device, ch->hChannel) != NV_OK)
        return false;
    ch->hChannel = 0;
    if (ch->hTsg && rmFreeObj(client, device, ch->hTsg) != NV_OK)
        return false;
    ch->hTsg = 0;
    return releaseZcullMemory(adapter, ch);
}

static IOReturn bindChannelHwObjects(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch) {
    const NvHandle hClient = adapter->rmClient;
    const NvHandle hDevice = adapter->rmDevice;

    ch->hTsg = rmAllocHandle(adapter);
    NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS tsgParams {};
    tsgParams.hObjectError = ch->hErrorCtxDma;
    tsgParams.hVASpace = ch->hVaspace;
    tsgParams.engineType = ch->nvEngine;
    NV_STATUS tsgSt = rmAllocObj(hClient, hDevice, ch->hTsg, KEPLER_CHANNEL_GROUP_A, &tsgParams, sizeof(tsgParams));
    if (tsgSt != NV_OK) {
        ch->hTsg = 0;
    }

    const NvHandle chParent = (ch->hTsg != 0) ? ch->hTsg : hDevice;
    ch->hChannel = rmAllocHandle(adapter);
    NV_CHANNEL_ALLOC_PARAMS chParams {};
    chParams.hObjectError = ch->hErrorCtxDma;
    chParams.gpFifoOffset = ch->gpfifoGpuVa;
    chParams.gpFifoEntries = ch->gpfifoEntries;
    // RM rejects an explicit hVASpace on channels that inherit it from the parent TSG.
    chParams.hVASpace = (ch->hTsg != 0) ? 0U : ch->hVaspace;
    chParams.hUserdMemory[0] = ch->hUserdMem;
    chParams.userdOffset[0] = 0;
    chParams.engineType = ch->nvEngine;

    NV_STATUS st = rmAllocObj(hClient, chParent, ch->hChannel, ch->clsGpfifo, &chParams, sizeof(chParams));
    if (st != NV_OK && ch->hTsg != 0) {
        rmFreeObj(hClient, hDevice, ch->hTsg);
        ch->hTsg = 0;
        chParams.hVASpace = ch->hVaspace;
        st = rmAllocObj(hClient, hDevice, ch->hChannel, ch->clsGpfifo, &chParams, sizeof(chParams));
    }
    if (st != NV_OK) {
        NVRM_LOG("bindChannelHwObjects: GPFIFO class 0x%04X alloc failed (0x%x)", ch->clsGpfifo, st);
        ch->hChannel = 0;
        return kIOReturnNoResources;
    }

    if (ch->hTsg != 0) {
        NVA06C_CTRL_BIND_PARAMS tsgBind {};
        tsgBind.engineType = ch->nvEngine;
        st = rmControl(hClient, ch->hTsg, NVA06C_CTRL_CMD_BIND, &tsgBind, sizeof(tsgBind));
        if (st != NV_OK) {
            NVRM_LOG("bindChannelHwObjects: NVA06C_CTRL_CMD_BIND failed (0x%x)", st);
            return kIOReturnIOError;
        }
        applyTsgInterleaveLevel(adapter, ch);
        NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS tsgSched {};
        tsgSched.bEnable = NV_TRUE;
        st = rmControl(hClient, ch->hTsg, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, &tsgSched, sizeof(tsgSched));
        if (st != NV_OK) {
            NVRM_LOG("bindChannelHwObjects: NVA06C_CTRL_CMD_GPFIFO_SCHEDULE failed (0x%x)", st);
            return kIOReturnIOError;
        }
    } else {
        NVA06F_CTRL_BIND_PARAMS bindParams {};
        bindParams.engineType = ch->nvEngine;
        st = rmControl(hClient, ch->hChannel, NVA06F_CTRL_CMD_BIND, &bindParams, sizeof(bindParams));
        if (st != NV_OK) {
            NVRM_LOG("bindChannelHwObjects: NVA06F_CTRL_CMD_BIND failed (0x%x)", st);
            return kIOReturnIOError;
        }

        NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS schedParams {};
        schedParams.bEnable = NV_TRUE;
        st = rmControl(hClient, ch->hChannel, NVA06F_CTRL_CMD_GPFIFO_SCHEDULE, &schedParams, sizeof(schedParams));
        if (st != NV_OK) {
            NVRM_LOG("bindChannelHwObjects: NVA06F_CTRL_CMD_GPFIFO_SCHEDULE failed (0x%x)", st);
            return kIOReturnIOError;
        }
    }

    // Blackwell uses a static work-submit token from GET_WORK_SUBMIT_TOKEN without notifier updates.
    ch->workSubmitTokenNotif = nullptr;
    if (ch->clsGpfifo < BLACKWELL_CHANNEL_GPFIFO_A) {
        NVC36F_CTRL_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX_PARAMS notifIdx {};
        notifIdx.index = NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN;
        if (rmControl(hClient,
                      ch->hChannel,
                      NVC36F_CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX,
                      &notifIdx,
                      sizeof(notifIdx)) == NV_OK) {
            auto *notifs = static_cast<volatile NvNotification *>(ch->errorCpuAddr);
            ch->workSubmitTokenNotif = &notifs[NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN].info32;
        }
    }

    NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS tokenParams {};
    st = rmControl(
        hClient, ch->hChannel, NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN, &tokenParams, sizeof(tokenParams));
    if (st != NV_OK) {
        NVRM_LOG("bindChannelHwObjects: GET_WORK_SUBMIT_TOKEN failed (0x%x)", st);
        return kIOReturnIOError;
    }
    ch->doorbellToken = tokenParams.workSubmitToken;

    ch->doorbellCpuAddr = reinterpret_cast<volatile uint32_t *>(static_cast<uint8_t *>(adapter->rmUsermodeMap) +
                                                                NVC361_NOTIFY_CHANNEL_PENDING);

    uint32_t engClasses[6] {};
    bool engOptional[6] {};
    uint32_t engCount = 0;
    if (ch->engineType == NVRM_ENGINE_GR) {
        if (adapter->info.classes.clsEng3D != 0)
            engClasses[engCount++] = adapter->info.classes.clsEng3D;
        if (adapter->info.classes.clsCompute != 0)
            engClasses[engCount++] = adapter->info.classes.clsCompute;
        if (adapter->info.classes.clsCopy != 0)
            engClasses[engCount++] = adapter->info.classes.clsCopy;
        if (adapter->info.classes.clsM2mf != 0) {
            engOptional[engCount] = true;
            engClasses[engCount++] = adapter->info.classes.clsM2mf;
        }
        if (adapter->info.classes.clsEng2D != 0) {
            engOptional[engCount] = true;
            engClasses[engCount++] = adapter->info.classes.clsEng2D;
        }
    } else if (ch->engineType == NVRM_ENGINE_ASYNC_COMPUTE) {
        if (adapter->info.classes.clsCompute != 0)
            engClasses[engCount++] = adapter->info.classes.clsCompute;
        if (adapter->info.classes.clsCopy != 0)
            engClasses[engCount++] = adapter->info.classes.clsCopy;
    } else if (ch->engineType == NVRM_ENGINE_COPY && adapter->info.classes.clsCopy != 0) {
        engClasses[engCount++] = adapter->info.classes.clsCopy;
    } else if (ch->engineType == NVRM_ENGINE_NVDEC && adapter->info.classes.clsNvdec != 0) {
        engClasses[engCount++] = adapter->info.classes.clsNvdec;
    } else if (ch->engineType == NVRM_ENGINE_NVENC && adapter->info.classes.clsNvenc != 0) {
        engClasses[engCount++] = adapter->info.classes.clsNvenc;
    }

    ch->engineObjCount = 0;
    for (uint32_t i = 0; i < engCount && ch->engineObjCount < 6U; ++i) {
        const NvHandle hEng = rmAllocHandle(adapter);
        NV_STATUS engSt = NV_ERR_GENERIC;
        if (engClasses[i] == adapter->info.classes.clsCopy) {
            // Dedicated CE objects must bind the channel's engine. GR channels need a compatible partner.
            const bool dedicated = ch->engineType == NVRM_ENGINE_COPY;
            const uint32_t count = dedicated ? 1U : adapter->copyEngineCount;
            for (uint32_t c = 0; engSt != NV_OK && c < count; ++c) {
                NVB0B5_ALLOCATION_PARAMETERS ceParams {};
                ceParams.version = NVB0B5_ALLOCATION_PARAMETERS_VERSION_1;
                ceParams.engineType = dedicated ? ch->nvEngine : adapter->copyEngines[c];
                engSt = rmAllocObj(hClient, ch->hChannel, hEng, engClasses[i], &ceParams, sizeof(ceParams));
            }
        } else if (ch->engineType == NVRM_ENGINE_NVDEC) {
            NV_BSP_ALLOCATION_PARAMETERS params {};
            params.size = sizeof(params);
            params.engineInstance = NV2080_ENGINE_TYPE_NVDEC_IDX(ch->nvEngine);
            engSt = rmAllocObj(hClient, ch->hChannel, hEng, engClasses[i], &params, sizeof(params));
        } else if (ch->engineType == NVRM_ENGINE_NVENC) {
            NV_MSENC_ALLOCATION_PARAMETERS params {};
            params.size = sizeof(params);
            params.engineInstance = NV2080_ENGINE_TYPE_NVENC_IDX(ch->nvEngine);
            engSt = rmAllocObj(hClient, ch->hChannel, hEng, engClasses[i], &params, sizeof(params));
        } else {
            engSt = rmAllocObj(hClient, ch->hChannel, hEng, engClasses[i], nullptr, 0);
        }
        if (engSt == NV_OK) {
            ch->hEngineObjs[ch->engineObjCount++] = hEng;
        } else if (engOptional[i]) {
            NVRM_LOG("bindChannelHwObjects: optional engine class 0x%x unavailable (0x%x)", engClasses[i], engSt);
        } else {
            NVRM_LOG("bindChannelHwObjects: failed to allocate engine class 0x%x (0x%x)", engClasses[i], engSt);
            return kIOReturnIOError;
        }
    }
    if (ch->engineType == NVRM_ENGINE_GR && adapter->info.classes.clsEng3D && adapter->info.zcull.subregionCount)
        bindZcull(adapter, ch);
    return kIOReturnSuccess;
}

IOReturn rmChannelAlloc(NVRMOpenAdapter *adapter,
                        const NVRMChannelCreateParams *params,
                        NVRMChannelHandle **outChannel,
                        NVRMChannelInfo *outInfo) {
    if (adapter == nullptr || params == nullptr || outChannel == nullptr || outInfo == nullptr) {
        return kIOReturnBadArgument;
    }
    *outChannel = nullptr;
    memset(outInfo, 0, sizeof(*outInfo));

    if (!adapter->rmClientReady || !adapter->rmUsermodeMap) {
        return kIOReturnNotReady;
    }
    if (params->engineType == NVRM_ENGINE_COPY && (!adapter->asyncCopyEngineCount || !adapter->info.classes.clsCopy)) {
        return kIOReturnUnsupported;
    }
    if (params->engineType == NVRM_ENGINE_ASYNC_COMPUTE && !adapter->info.asyncComputeSupported) {
        return kIOReturnUnsupported;
    }

    if (params->vaspace ? (!params->vaspace->hVirtMem || !params->vaspace->hVASpace) : !adapter->rmDefaultVirtMem) {
        return kIOReturnNotReady;
    }

    const uint32_t entries = params->gpfifoEntries;
    if (params->engineType > NVRM_ENGINE_ASYNC_COMPUTE || entries < 64U || (entries & (entries - 1U)) != 0U) {
        return kIOReturnBadArgument;
    }
    const NvU32 nvEngine = translateEngineType(adapter, params->engineType);
    if (nvEngine == NV2080_ENGINE_TYPE_NULL) {
        return kIOReturnUnsupported;
    }
    const uint64_t gpfifoBytes = ((static_cast<uint64_t>(entries) * 8ULL) + 4095ULL) & ~4095ULL;
    // The kernel paging channel must hold a full 4096-blit texture transfer and its fence.
    const uint32_t pushbufBytes = params->vaspace ? kChannelPushbufBytes : 512U * 1024U;
    NvU64 totalPbBytes = gpfifoBytes + pushbufBytes;

    auto *ch = static_cast<NVRMChannelHandle *>(IOMallocZero(sizeof(NVRMChannelHandle)));
    if (ch == nullptr) {
        return kIOReturnNoMemory;
    }
    ch->adapter = adapter;
    ch->vaspace = params->vaspace;
    rmVaspaceRetain(ch->vaspace);
    ch->gpfifoEntries = entries;
    ch->clsGpfifo = adapter->info.classes.clsGpfifo;

    const NvHandle hClient = adapter->rmClient;
    const NvHandle hDevice = adapter->rmDevice;
    const NvHandle hVaspace = (params->vaspace != nullptr) ? params->vaspace->hVASpace : 0;
    const NvHandle hVirtCtx = params->vaspace ? params->vaspace->hVirtMem : adapter->rmDefaultVirtMem;
    ch->hVirtCtx = hVirtCtx;
    ch->hVaspace = hVaspace;
    ch->engineType = params->engineType;
    ch->nvEngine = nvEngine;
    ch->priorityLevel = NVRM_CHANNEL_PRIORITY_MEDIUM;

    ch->hErrorMem = rmAllocHandle(adapter);
    NvU64 errLimit = kErrorNotifierBytes - 1ULL;
    void *errCpu = nullptr;
    NV_STATUS st = rmAllocMem64(hClient,
                                hDevice,
                                ch->hErrorMem,
                                NV01_MEMORY_SYSTEM,
                                DRF_DEF(OS02, _FLAGS, _PHYSICALITY, _NONCONTIGUOUS) |
                                    DRF_DEF(OS02, _FLAGS, _LOCATION, _PCI) |
                                    DRF_DEF(OS02, _FLAGS, _COHERENCY, _CACHED) |
                                    DRF_DEF(OS02, _FLAGS, _KERNEL_MAPPING, _MAP),
                                &errCpu,
                                &errLimit);
    if (st != NV_OK || !errCpu) {
        rmChannelFree(adapter, ch);
        return kIOReturnNoMemory;
    }
    memset(errCpu, 0, kErrorNotifierBytes);
    ch->errorCpuAddr = errCpu;

    st = rmMapMemDma(hClient,
                     hDevice,
                     hVirtCtx,
                     ch->hErrorMem,
                     0,
                     kErrorNotifierBytes,
                     DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_WRITE) | DRF_DEF(OS46, _FLAGS, _CACHE_SNOOP, _ENABLE),
                     &ch->errorGpuVa);
    if (st != NV_OK) {
        rmChannelFree(adapter, ch);
        return kIOReturnIOError;
    }

    ch->hErrorCtxDma = rmAllocHandle(adapter);
    st = rmAllocCtxDma(hClient,
                       ch->hErrorCtxDma,
                       NV01_CONTEXT_DMA,
                       DRF_DEF(OS03, _FLAGS, _ACCESS, _READ_WRITE) | DRF_DEF(OS03, _FLAGS, _HASH_TABLE, _DISABLE),
                       ch->hErrorMem,
                       0,
                       kErrorNotifierBytes - 1ULL);
    if (st != NV_OK) {
        rmChannelFree(adapter, ch);
        return kIOReturnIOError;
    }

    if (adapter->info.extendedBaseSupported) {
        const NvHandle reservation = rmAllocHandle(adapter);
        NV_MEMORY_ALLOCATION_PARAMS virtAlloc {};
        virtAlloc.owner = 0x4E564348U;
        virtAlloc.type = NVOS32_TYPE_DMA;
        virtAlloc.size = totalPbBytes;
        // Natural alignment keeps the whole ring within one extended-base segment.
        virtAlloc.alignment = totalPbBytes;
        ROUNDUP_POW2_U64(virtAlloc.alignment);
        virtAlloc.hVASpace = hVaspace;
        virtAlloc.flags =
            NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED | NVOS32_ALLOC_FLAGS_VIRTUAL | NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE;
        if (rmAllocObj(hClient, hDevice, reservation, NV50_MEMORY_VIRTUAL, &virtAlloc, sizeof(virtAlloc)) != NV_OK) {
            rmChannelFree(adapter, ch);
            return kIOReturnNoResources;
        }
        ch->hPushbufVirt = reservation;
        if (virtAlloc.size < totalPbBytes) {
            rmChannelFree(adapter, ch);
            return kIOReturnNoResources;
        }
        totalPbBytes = virtAlloc.size;
    }

    const NvHandle pbMem = rmAllocHandle(adapter);
    NvU64 pbLimit = totalPbBytes - 1ULL;
    void *pbCpu = nullptr;
    st = rmAllocMem64(hClient,
                      hDevice,
                      pbMem,
                      NV01_MEMORY_SYSTEM,
                      DRF_DEF(OS02, _FLAGS, _PHYSICALITY, _NONCONTIGUOUS) |
                          DRF_DEF(OS02, _FLAGS, _LOCATION, _PCI) |
                          DRF_DEF(OS02, _FLAGS, _COHERENCY, _WRITE_COMBINE) |
                          DRF_DEF(OS02, _FLAGS, _KERNEL_MAPPING, _MAP),
                      &pbCpu,
                      &pbLimit);
    if (st == NV_OK) {
        ch->hPushbufMem = pbMem;
        ch->pushbufMapCpu = pbCpu;
    }
    if (st != NV_OK || !pbCpu || pbLimit < totalPbBytes - 1ULL) {
        rmChannelFree(adapter, ch);
        return kIOReturnNoMemory;
    }
    memset(pbCpu, 0, static_cast<size_t>(totalPbBytes));

    // Map from relative offset zero. RM returns the absolute VA for submission and teardown.
    NvU64 pbGpuVa = 0;
    const NvU32 pbMapFlags = DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_WRITE) | DRF_DEF(OS46, _FLAGS, _CACHE_SNOOP, _ENABLE);
    const NvHandle hPbVirt = ch->hPushbufVirt ? ch->hPushbufVirt : hVirtCtx;
    st = rmMapMemDma(hClient, hDevice, hPbVirt, ch->hPushbufMem, 0, totalPbBytes, pbMapFlags, &pbGpuVa);
    if (st != NV_OK) {
        rmChannelFree(adapter, ch);
        return kIOReturnIOError;
    }

    ch->pushbufBaseGpuVa = pbGpuVa;
    ch->gpfifoGpuVa = pbGpuVa;
    ch->gpfifoCpuAddr = pbCpu;
    ch->pushbufGpuVa = pbGpuVa + gpfifoBytes;
    ch->pushbufCpuAddr = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(pbCpu) + gpfifoBytes);
    ch->pushbufDwords = pushbufBytes / sizeof(uint32_t);
    // Keep the immutable fragment constant bank outside the kernel's circular pushbuffer.
    if (params->vaspace && params->engineType == NVRM_ENGINE_GR)
        ch->pushbufDwords -= NVRM_INTERLOCK_CBUF_BYTES / sizeof(uint32_t);

    // USERD lives in contiguous PCIe-coherent sysmem (4 KiB >= sizeof(Nvc46fControl)) so channel control avoids BAR1.
    ch->hUserdMem = rmAllocHandle(adapter);
    NvU64 userdLimit = 4096ULL - 1ULL;
    void *userdCpu = nullptr;
    st = rmAllocMem64(hClient,
                      hDevice,
                      ch->hUserdMem,
                      NV01_MEMORY_SYSTEM,
                      DRF_DEF(OS02, _FLAGS, _PHYSICALITY, _CONTIGUOUS) |
                          DRF_DEF(OS02, _FLAGS, _LOCATION, _PCI) |
                          DRF_DEF(OS02, _FLAGS, _COHERENCY, _CACHED) |
                          DRF_DEF(OS02, _FLAGS, _KERNEL_MAPPING, _MAP),
                      &userdCpu,
                      &userdLimit);
    if (st != NV_OK || !userdCpu) {
        rmChannelFree(adapter, ch);
        return kIOReturnNoMemory;
    }
    memset(userdCpu, 0, sizeof(Nvc46fControl));
    ch->userdCpuAddr = static_cast<volatile uint32_t *>(userdCpu);

    const IOReturn bindRc = bindChannelHwObjects(adapter, ch);
    if (bindRc != kIOReturnSuccess || !ch->doorbellCpuAddr) {
        rmChannelFree(adapter, ch);
        return bindRc != kIOReturnSuccess ? bindRc : kIOReturnNotReady;
    }

    outInfo->gpfifoGpuVa = ch->gpfifoGpuVa;
    outInfo->gpfifoCpuAddr = ch->gpfifoCpuAddr;
    outInfo->gpfifoEntries = ch->gpfifoEntries;
    outInfo->doorbellToken = ch->doorbellToken;
    outInfo->userdCpuAddr = ch->userdCpuAddr;
    outInfo->doorbellCpuAddr = ch->doorbellCpuAddr;
    outInfo->workSubmitTokenNotif = ch->workSubmitTokenNotif;
    outInfo->pushbufGpuVa = ch->pushbufGpuVa;
    outInfo->pushbufCpuAddr = ch->pushbufCpuAddr;
    outInfo->pushbufDwords = ch->pushbufDwords;
    outInfo->clsGpfifo = ch->clsGpfifo;
    outInfo->extendedBaseSupported = adapter->info.extendedBaseSupported;
    outInfo->zcullReady = &ch->zcullReady;

    *outChannel = ch;
    return kIOReturnSuccess;
}

IOReturn rmChannelInterlock(NVRMChannelHandle *ch, uint64_t *outGpuVa) {
    if (!ch || !outGpuVa || !ch->vaspace || ch->engineType != NVRM_ENGINE_GR)
        return kIOReturnBadArgument;
    // Serialized by the actual channel's submission lock, including shared queues.
    if (!ch->interlockMemory) {
        NVRMMemoryDesc desc {};
        NVRMMemoryHandle *memory = nullptr;
        auto rc = rmMemoryAlloc(ch->adapter,
                                NVRM_INTERLOCK_ENTRIES * sizeof(uint32_t),
                                NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_GPU_CACHED,
                                &memory,
                                &desc);
        if (rc != kIOReturnSuccess)
            return rc;
        rc = rmMemoryMapGpuVa(ch->adapter, ch->vaspace, memory, 0, 0, 0, 0, &ch->interlockVa);
        if (rc != kIOReturnSuccess) {
            rmMemoryRelease(ch->adapter, memory);
            return rc;
        }
        ch->interlockMemory = memory;
        memcpy(ch->pushbufCpuAddr + ch->pushbufDwords, &ch->interlockVa, sizeof(ch->interlockVa));
        __asm__ __volatile__("sfence" ::: "memory");
    }
    *outGpuVa = ch->interlockVa;
    return kIOReturnSuccess;
}

void rmChannelFree(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch) {
    if (!ch)
        return;
    ch->zcullReady = false;
    if (!adapter)
        adapter = ch->adapter;
    RmReleaseGuard guard(adapter);
    const bool live = __atomic_load_n(&adapter->rmClientReady, __ATOMIC_ACQUIRE);
    if (live && adapter->suspended) {
        adapter->clientReleases.sleeping.channels.push(ch);
        return;
    }
    const NvHandle hClient = adapter->rmClient;
    const NvHandle hDevice = adapter->rmDevice;
    const NvHandle hPbVirt = ch->hPushbufVirt ? ch->hPushbufVirt : ch->hVirtCtx;
    auto detach = [&](NvHandle mapper, NvHandle memory, NvU64 va) {
        return !va || rmUnmapMemDma(hClient, hDevice, mapper, memory, 0, va) == NV_OK;
    };
    if (hClient &&
        (!live ||
         !releaseChannelHwObjects(adapter, ch) ||
         !detach(hPbVirt, ch->hPushbufMem, ch->pushbufBaseGpuVa) ||
         !detach(ch->hVirtCtx, ch->hErrorMem, ch->errorGpuVa) ||
         (ch->interlockMemory &&
          rmMemoryUnmapGpuVa(adapter, ch->vaspace, ch->interlockMemory, ch->interlockVa) != kIOReturnSuccess))) {
        // Partial teardown keeps the backing and VAS until confirmed client destruction.
        adapter->clientReleases.quarantined.channels.push(ch);
        NVRM_LOG("Channel teardown unconfirmed, retaining channel mappings");
        return;
    }
    if (live) {
        if (ch->userdCpuAddr != nullptr) {
            rmUnmapMem(hClient, hDevice, ch->hUserdMem, const_cast<uint32_t *>(ch->userdCpuAddr), 0);
        }
        if (ch->hUserdMem != 0) {
            rmFreeObj(hClient, hDevice, ch->hUserdMem);
        }
        if (ch->hPushbufVirt != 0) {
            rmFreeObj(hClient, hDevice, ch->hPushbufVirt);
        }
        if (ch->pushbufMapCpu != nullptr) {
            rmUnmapMem(hClient, hDevice, ch->hPushbufMem, ch->pushbufMapCpu, 0);
        }
        if (ch->hPushbufMem != 0) {
            rmFreeObj(hClient, hDevice, ch->hPushbufMem);
        }
        if (ch->hErrorCtxDma != 0) {
            rmFreeObj(hClient, hClient, ch->hErrorCtxDma);
        }
        if (ch->errorCpuAddr != nullptr) {
            rmUnmapMem(hClient, hDevice, ch->hErrorMem, ch->errorCpuAddr, 0);
        }
        if (ch->hErrorMem != 0) {
            rmFreeObj(hClient, hDevice, ch->hErrorMem);
        }
    } else {
        rmMemoryRelease(ch->adapter, ch->zcullMemory);
    }
    if (ch->interlockMemory)
        rmMemoryRelease(ch->adapter, ch->interlockMemory);
    rmVaspaceFree(ch->adapter, ch->vaspace);
    IOFree(ch, sizeof(NVRMChannelHandle));
}

bool drainClientUnmaps(NVRMOpenAdapter *adapter) {
    while (auto *entry = adapter->clientReleases.unmaps) {
        if (adapter->rmClientReady &&
            unmapGpuVa(adapter, entry->vaspace, entry->memory, entry->gpuVa) != kIOReturnSuccess) {
            NVRM_LOG("Deferred GPU VA unmap failed, keeping adapter suspended");
            return false;
        }
        adapter->clientReleases.unmaps = entry->next;
        rmMemoryRelease(adapter, entry->memory);
        rmVaspaceFree(adapter, entry->vaspace);
        IOFree(entry, sizeof(*entry));
    }
    return true;
}

void drainClientReleases(NVRMOpenAdapter *adapter) {
    auto drain = [adapter](NVRMClientReleases::Batch &batch) {
        batch.channels.drain(adapter, rmChannelFree);
        batch.ranges.drain(
            adapter, [](NVRMOpenAdapter *a, NVRMVaRangeHandle *range) { rmVaspaceFreeVa(a, range->vaspace, range); });
        batch.memory.drain(adapter, rmMemoryRelease);
        batch.vaspaces.drain(adapter, rmVaspaceFree);
    };
    drain(adapter->clientReleases.sleeping);
    if (!adapter->rmClient)
        drain(adapter->clientReleases.quarantined);
    NVScopedLock aperture(adapter->bar1MapLock);
    drainBar1ReleasesLocked(adapter);
}

void rmChannelKickDoorbell(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch, uint32_t gpPut) {
    if (!adapter || !ch) {
        return;
    }
    __asm__ __volatile__("mfence" ::: "memory");
    if (ch->userdCpuAddr != nullptr) {
        // Drain posted VRAM writes before the GPU can observe GPPut in coherent system memory.
        if (const auto *page = __atomic_load_n(&adapter->bar1Readback, __ATOMIC_ACQUIRE)) {
            (void)*static_cast<volatile const uint32_t *>(page->kernelCpuAddr);
        }
        // NV_RAMUSERD_GP_PUT is at byte offset 0x8C (dword 0x23).
        ch->userdCpuAddr[0x23] = gpPut;
    }
    __asm__ __volatile__("sfence" ::: "memory");
    if (ch->doorbellCpuAddr != nullptr) {
        uint32_t token = ch->doorbellToken;
        if (ch->workSubmitTokenNotif != nullptr) {
            const uint32_t liveToken = *ch->workSubmitTokenNotif;
            if (liveToken != 0) {
                token = liveToken;
            }
        }
        *ch->doorbellCpuAddr = token;
    }
}

bool rmChannelGetError(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch, uint32_t *outErrorCode) {
    (void)adapter;
    if (ch == nullptr || ch->errorCpuAddr == nullptr) {
        return false;
    }
    auto *notifs = static_cast<volatile NvNotification *>(ch->errorCpuAddr);
    const volatile NvNotification &err = notifs[NV_CHANNELGPFIFO_NOTIFICATION_TYPE_ERROR];
    const uint32_t info32 = err.info32;
    const uint16_t status = err.status;
    if (info32 == 0 && status == 0) {
        return false;
    }
    if (outErrorCode != nullptr) {
        *outErrorCode = (info32 != 0) ? info32 : static_cast<uint32_t>(status);
    }
    return true;
}

IOReturn rmChannelReset(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch, uint32_t resetReason, uint32_t *outGpGet) {
    if (ch)
        ch->zcullReady = false;
    if (!adapter || !ch)
        return kIOReturnBadArgument;
    RmReleaseGuard guard(adapter);
    if (!adapter->rmClientReady || adapter->suspended)
        return kIOReturnNotReady;
    const NvHandle hClient = adapter->rmClient;

    if (ch->hChannel != 0) {
#ifdef DEBUG
        uint32_t rcErrCode = 0;
        if (gDebugLogging && rmChannelGetError(adapter, ch, &rcErrCode) && rcErrCode == 31U) {
            auto *faultInfo = static_cast<NV906F_CTRL_GET_MMU_FAULT_INFO_PARAMS *>(
                IOMallocZero(sizeof(NV906F_CTRL_GET_MMU_FAULT_INFO_PARAMS)));
            if (faultInfo != nullptr) {
                const NV_STATUS fiSt =
                    rmControl(hClient, ch->hChannel, NV906F_CTRL_CMD_GET_MMU_FAULT_INFO, faultInfo, sizeof(*faultInfo));
                if (fiSt == NV_OK) {
                    faultInfo->faultString[NV906F_CTRL_MMU_FAULT_STRING_LEN - 1] = '\0';
                    const uint64_t faultAddr =
                        (static_cast<uint64_t>(faultInfo->addrHi) << 32) | static_cast<uint64_t>(faultInfo->addrLo);
                    NVRM_LOG("rmChannelReset: Xid 31 MMU fault ch=0x%x eng=%u addr=0x%llx type=%u (%s) csVA=0x%llx "
                             "psVA=0x%llx vsVA=0x%llx",
                             ch->hChannel,
                             ch->nvEngine,
                             static_cast<unsigned long long>(faultAddr),
                             faultInfo->faultType,
                             faultInfo->faultString,
                             static_cast<unsigned long long>(
                                 faultInfo->shaderProgramVA[NV906F_CTRL_MMU_FAULT_SHADER_TYPE_COMPUTE]),
                             static_cast<unsigned long long>(
                                 faultInfo->shaderProgramVA[NV906F_CTRL_MMU_FAULT_SHADER_TYPE_PIXEL]),
                             static_cast<unsigned long long>(
                                 faultInfo->shaderProgramVA[NV906F_CTRL_MMU_FAULT_SHADER_TYPE_VERTEX]));
                } else {
                    NVRM_LOG("rmChannelReset: Xid 31 GET_MMU_FAULT_INFO failed (0x%x) ch=0x%x eng=%u",
                             fiSt,
                             ch->hChannel,
                             ch->nvEngine);
                }
                IOFree(faultInfo, sizeof(*faultInfo));
            }
        }
#endif
        auto *stop = static_cast<NV2080_CTRL_FIFO_DISABLE_CHANNELS_PARAMS *>(
            IOMallocZero(sizeof(NV2080_CTRL_FIFO_DISABLE_CHANNELS_PARAMS)));
        if (!stop) {
            return kIOReturnNoMemory;
        }
        stop->bDisable = NV_TRUE;
        stop->numChannels = 1;
        stop->hClientList[0] = hClient;
        stop->hChannelList[0] = ch->hChannel;
        const NV_STATUS stopped =
            rmControl(hClient, adapter->rmSubDevice, NV2080_CTRL_CMD_FIFO_DISABLE_CHANNELS, stop, sizeof(*stop));
        IOFree(stop, sizeof(*stop));
        if (stopped != NV_OK) {
            NVRM_LOG("Channel preemption failed (0x%x)", stopped);
            return kIOReturnIOError;
        }
        NV906F_CTRL_CMD_RESET_CHANNEL_PARAMS resetParams {};
        resetParams.engineID = ch->nvEngine;
        resetParams.subdeviceInstance = adapter->rmSubDeviceInstance;
        resetParams.resetReason = (resetReason < NV906F_CTRL_CMD_RESET_CHANNEL_REASON_ENUM_MAX)
                                      ? resetReason
                                      : NV906F_CTRL_CMD_RESET_CHANNEL_REASON_DEFAULT;
        const auto status =
            rmControl(hClient, ch->hChannel, NV906F_CTRL_CMD_RESET_CHANNEL, &resetParams, sizeof(resetParams));
        if (status != NV_OK) {
            NVRM_LOG("Engine reset failed after preemption (0x%x)", status);
            return kIOReturnOffline;
        }
    }
    if (!releaseChannelHwObjects(adapter, ch))
        return kIOReturnIOError;

    ch->workSubmitTokenNotif = nullptr;
    if (ch->errorCpuAddr != nullptr) {
        memset(ch->errorCpuAddr, 0, kErrorNotifierBytes);
    }
    if (ch->userdCpuAddr != nullptr) {
        const size_t userdDwords = sizeof(Nvc46fControl) / sizeof(uint32_t);
        for (size_t i = 0; i < userdDwords; ++i) {
            ch->userdCpuAddr[i] = 0U;
        }
        __asm__ __volatile__("sfence" ::: "memory");
    }

    // Recreate the hardware channel and engines because GSP-RM permanently isolates RC-faulted channels.
    const IOReturn bindRc = bindChannelHwObjects(adapter, ch);
    if (outGpGet != nullptr) {
        // NV_RAMUSERD_GP_GET is at byte offset 0x88 (dword 0x22).
        *outGpGet = (bindRc == kIOReturnSuccess && ch->userdCpuAddr != nullptr) ? ch->userdCpuAddr[0x22] : 0U;
    }
    if (bindRc != kIOReturnSuccess) {
        NVRM_LOG("rmChannelReset: failed to recreate channel hardware objects (0x%x)", bindRc);
        return kIOReturnOffline;
    }
    return kIOReturnSuccess;
}

IOReturn rmChannelSetPriority(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch, uint32_t priorityLevel) {
    if (adapter == nullptr || ch == nullptr) {
        return kIOReturnBadArgument;
    }
    RmReleaseGuard guard(adapter);
    if (!adapter->rmClientReady || adapter->suspended) {
        return kIOReturnNotReady;
    }
    ch->priorityLevel = (priorityLevel <= NVRM_CHANNEL_PRIORITY_HIGH) ? priorityLevel : NVRM_CHANNEL_PRIORITY_MEDIUM;
    applyTsgInterleaveLevel(adapter, ch);
    return kIOReturnSuccess;
}

IOReturn rmReadPtimer(NVRMOpenAdapter *adapter, uint64_t *outGpuNs) {
    if (adapter == nullptr || outGpuNs == nullptr) {
        return kIOReturnBadArgument;
    }
    *outGpuNs = 0;
    if (!adapter->rmClientReady || adapter->suspended || !adapter->rmPtimerMap) {
        return kIOReturnNotReady;
    }

    auto *page = static_cast<const uint8_t *>(adapter->rmPtimerMap);
    auto *time0 = reinterpret_cast<const volatile uint32_t *>(page + NVC361_TIME_0);
    auto *time1 = reinterpret_cast<const volatile uint32_t *>(page + NVC361_TIME_1);
    uint32_t hi1 = 0;
    uint32_t lo = 0;
    uint32_t hi2 = 0;
    for (uint32_t tries = 0; tries < 8U; ++tries) {
        hi1 = *time1;
        lo = *time0;
        hi2 = *time1;
        if (hi1 == hi2) {
            break;
        }
    }
    *outGpuNs = (static_cast<uint64_t>(hi1) << 32) | static_cast<uint64_t>(lo);
    return kIOReturnSuccess;
}

IOReturn rmRegisterVblankCallback(NVRMOpenAdapter *adapter,
                                  uint32_t headIndex,
                                  void (*proc)(void *, void *),
                                  void *parm1,
                                  void *parm2,
                                  NvHandle *outHandle) {
    if (adapter == nullptr || proc == nullptr || outHandle == nullptr || headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return kIOReturnBadArgument;
    }
    *outHandle = 0;
    if (!adapter->rmClientReady || adapter->rmSubDevice == 0) {
        return kIOReturnNotReady;
    }
    const NvHandle hCb = rmAllocHandle(adapter);
    NV_VBLANK_CALLBACK_ALLOCATION_PARAMETERS params {};
    params.pProc = NV_PTR_TO_NvP64(reinterpret_cast<void *>(proc));
    params.LogicalHead = headIndex;
    params.pParm1 = NV_PTR_TO_NvP64(parm1);
    params.pParm2 = NV_PTR_TO_NvP64(parm2);
    const NV_STATUS st =
        rmAllocObj(adapter->rmClient, adapter->rmSubDevice, hCb, NV9010_VBLANK_CALLBACK, &params, sizeof(params));
    if (st != NV_OK) {
        return kIOReturnUnsupported;
    }
    *outHandle = hCb;
    return kIOReturnSuccess;
}

IOReturn rmSetVblankNotification(NVRMOpenAdapter *adapter, NvHandle handle, bool enable) {
    if (!adapter || !adapter->rmClientReady || !handle) {
        return kIOReturnNotReady;
    }
    NV9010_CTRL_CMD_SET_VBLANK_NOTIFICATION_PARAMS params {};
    params.bSetVBlankNotifyEnable = enable ? NV_TRUE : NV_FALSE;
    const NV_STATUS status =
        rmControl(adapter->rmClient, handle, NV9010_CTRL_CMD_SET_VBLANK_NOTIFICATION, &params, sizeof(params));
    return status == NV_OK ? kIOReturnSuccess : kIOReturnIOError;
}

void rmUnregisterVblankCallback(NVRMOpenAdapter *adapter, NvHandle handle) {
    if (adapter == nullptr || handle == 0 || !adapter->rmClientReady || adapter->rmSubDevice == 0) {
        return;
    }
    rmFreeObj(adapter->rmClient, adapter->rmSubDevice, handle);
}

static uint16_t unorm16ToFp16(uint16_t v) {
    if (v == 0U) {
        return 0x0000U;
    }
    if (v == 0xFFFFU) {
        return 0x3C00U;
    }
    const uint32_t scaled = (static_cast<uint32_t>(v) * 65536U + 32767U) / 65535U;
    if (scaled == 0U) {
        return 0x0000U;
    }
    if (scaled >= 65536U) {
        return 0x3C00U;
    }
    const int32_t msb = 31 - __builtin_clz(scaled);
    const int32_t exp = msb - 1;
    if (exp <= 0) {
        return static_cast<uint16_t>(scaled << 8);
    }
    const uint32_t mant = (msb >= 10) ? ((scaled >> (msb - 10)) & 0x3FFU) : ((scaled << (10 - msb)) & 0x3FFU);
    return static_cast<uint16_t>((static_cast<uint32_t>(exp) << 10) | mant);
}

static uint16_t normalizeLutSample(const uint16_t *table, uint32_t idx, uint32_t bitWidth) {
    const uint32_t raw = table[idx];
    if (bitWidth >= 16U) {
        return static_cast<uint16_t>(raw);
    }
    if (bitWidth == 0U) {
        return 0U;
    }
    const uint32_t maxVal = (1U << bitWidth) - 1U;
    const uint32_t clamped = (raw <= maxVal) ? raw : maxVal;
    return static_cast<uint16_t>((clamped * 65535U + (maxVal >> 1)) / maxVal);
}

// Binary16 is exact in units of its smallest subnormal. Interpolate in those units, never on encoded bits.
static int64_t halfToUnits(uint16_t bits) {
    const uint32_t e = (bits >> 10) & 31U;
    const int64_t m = bits & 1023U;
    const int64_t value = e ? (1024 + m) << (e - 1U) : m;
    return bits & 0x8000U ? -value : value;
}

static uint16_t unitsToHalf(int64_t units) {
    const auto value = static_cast<uint64_t>(units < 0 ? -units : units);
    const uint32_t sign = units < 0 ? 0x8000U : 0U;
    if (value < 2048U) {
        return static_cast<uint16_t>(sign | value);
    }
    const unsigned shift = 53U - __builtin_clzll(value);
    const uint64_t half = 1ULL << (shift - 1U);
    const uint64_t rounded = (value + half - 1U + ((value >> shift) & 1U)) >> shift;
    return static_cast<uint16_t>(sign | ((shift << 10) + rounded));
}

static uint16_t sampleLutInterpolated(const uint16_t *table,
                                      const NVRMDisplayLutUpdate &lut,
                                      uint32_t outIdx,
                                      uint32_t outCount) {
    const uint64_t pos = static_cast<uint64_t>(outIdx) * (lut.entryCount - 1U);
    const uint32_t denom = outCount > 1U ? outCount - 1U : 1U;
    const uint32_t idx = static_cast<uint32_t>(pos / denom);
    const int64_t rem = pos % denom;
    const auto left = normalizeLutSample(table, idx, lut.bitWidth);
    if (!rem) {
        return left;
    }
    const auto right = normalizeLutSample(table, idx + 1U, lut.bitWidth);
    if (lut.isFp16) {
        return unitsToHalf((halfToUnits(left) * (denom - rem) + halfToUnits(right) * rem) / denom);
    }
    return static_cast<uint16_t>(left + (static_cast<int64_t>(right) - left) * rem / denom);
}

bool rmDisplayHdmi20(NVRMOpenAdapter *adapter) {
    if (!adapter->rmDisplayCommon) {
        return false;
    }
#ifdef DEBUG
    if (gDebugLogging) {
        NV0073_CTRL_SYSTEM_GET_SET_HOTPLUG_CONFIG_PARAMS hp {};
        const auto status = rmControl(
            adapter->rmClient, adapter->rmDisplayCommon, NV0073_CTRL_CMD_SYSTEM_GET_HOTPLUG_CONFIG, &hp, sizeof(hp));
        NVRM_DBG("HPD status=%x irq=%x poll=%x events=%x attached=%x",
                 status,
                 hp.hotplugInterruptible,
                 hp.hotplugPollable,
                 hp.hotplugEventMask,
                 hp.hotplugAlwaysAttached);
    }
#endif
    NV0073_CTRL_SYSTEM_GET_CAPS_V2_PARAMS caps {};
    return rmControl(
               adapter->rmClient, adapter->rmDisplayCommon, NV0073_CTRL_CMD_SYSTEM_GET_CAPS_V2, &caps, sizeof(caps)) ==
               NV_OK &&
           NV0073_CTRL_SYSTEM_GET_CAP(caps.capsTbl, NV0073_CTRL_SYSTEM_CAPS_HDMI_2_0_SUPPORTED);
}

IOReturn rmDisplayI2cTransfer(NVRMOpenAdapter *adapter,
                              uint32_t displayId,
                              uint8_t addr8Bit,
                              bool useSubAddr,
                              uint8_t subAddr,
                              bool isWrite,
                              uint8_t *buffer,
                              uint32_t length) {
    if (adapter == nullptr || displayId == 0U) {
        return kIOReturnBadArgument;
    }
    if (!adapter->rmClientReady ||
        adapter->rmDisplayCommon == 0 ||
        adapter->rmI2c == 0 ||
        __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }
    if (length > NV402C_CTRL_I2C_MESSAGE_LENGTH_MAX || (length > 0U && buffer == nullptr)) {
        return kIOReturnBadArgument;
    }

    NV0073_CTRL_SPECIFIC_GET_I2C_PORTID_PARAMS portParams {};
    portParams.subDeviceInstance = adapter->rmSubDeviceInstance;
    portParams.displayId = displayId;
    const auto portStatus = rmControl(adapter->rmClient,
                                      adapter->rmDisplayCommon,
                                      NV0073_CTRL_CMD_SPECIFIC_GET_I2C_PORTID,
                                      &portParams,
                                      sizeof(portParams));
    if (portStatus != NV_OK) {
#ifdef DEBUG
        NVRM_DBG("I2C port query status=%x display=%x addr=%x write=%u len=%u",
                 portStatus,
                 displayId,
                 addr8Bit,
                 isWrite,
                 length);
#endif
        return kIOReturnNoDevice;
    }
    const uint32_t rawPort =
        (portParams.ddcPortId != NV0073_CTRL_SPECIFIC_I2C_PORT_NONE) ? portParams.ddcPortId : portParams.commPortId;
    if (rawPort == NV0073_CTRL_SPECIFIC_I2C_PORT_NONE || rawPort > NV402C_CTRL_NUM_I2C_PORTS) {
#ifdef DEBUG
        NVRM_DBG("I2C invalid port=%u status=%x display=%x addr=%x write=%u len=%u",
                 rawPort,
                 portStatus,
                 displayId,
                 addr8Bit,
                 isWrite,
                 length);
#endif
        return kIOReturnNoDevice;
    }
    // NV0073 port IDs are 1-indexed while NV402C port IDs are 0-indexed.
    const NvU8 portId = static_cast<NvU8>(rawPort - 1U);
    NV402C_CTRL_I2C_GET_PORT_INFO_PARAMS ports {};
    const NV_STATUS infoStatus =
        rmControl(adapter->rmClient, adapter->rmI2c, NV402C_CTRL_CMD_I2C_GET_PORT_INFO, &ports, sizeof(ports));
    const NvU8 portInfo = ports.info[portId];
    if (infoStatus != NV_OK ||
        !FLD_TEST_DRF(402C_CTRL, _I2C_GET_PORT_INFO, _IMPLEMENTED, _YES, portInfo) ||
        !FLD_TEST_DRF(402C_CTRL, _I2C_GET_PORT_INFO, _VALID, _YES, portInfo)) {
#ifdef DEBUG
        NVRM_DBG("I2C port query status=%x port=%u portInfo=%x display=%x", infoStatus, portId, portInfo, displayId);
#endif
        return kIOReturnNoDevice;
    }

    auto *params =
        static_cast<NV402C_CTRL_I2C_TRANSACTION_PARAMS *>(IOMallocZero(sizeof(NV402C_CTRL_I2C_TRANSACTION_PARAMS)));
    if (params == nullptr) {
        return kIOReturnNoMemory;
    }

    params->portId = portId;
    params->deviceAddress = static_cast<NvU16>(addr8Bit & 0xFEU);
    constexpr NvU32 flags = DRF_DEF(402C_CTRL_I2C, _FLAGS, _ADDRESS_MODE, _7BIT) |
                            DRF_DEF(402C_CTRL_I2C, _FLAGS, _SPEED_MODE, _100KHZ) |
                            DRF_DEF(402C_CTRL_I2C, _FLAGS, _TRANSACTION_MODE, _NORMAL);
    params->flags = flags;

    if (length == 0U) {
        params->transType = NV402C_CTRL_I2C_TRANSACTION_TYPE_SMBUS_QUICK_RW;
        params->transData.smbusQuickData.bWrite = isWrite ? NV_TRUE : NV_FALSE;
    } else if (useSubAddr) {
        params->transType = NV402C_CTRL_I2C_TRANSACTION_TYPE_I2C_BUFFER_RW;
        params->transData.i2cBufferData.bWrite = isWrite ? NV_TRUE : NV_FALSE;
        params->transData.i2cBufferData.warFlags = NV402C_CTRL_I2C_BUFFER_RW_WAR_FLAGS_NONE;
        params->transData.i2cBufferData.registerAddress = subAddr;
        params->transData.i2cBufferData.messageLength = length;
        params->transData.i2cBufferData.pMessage = NV_PTR_TO_NvP64(buffer);
    } else {
        params->transType = NV402C_CTRL_I2C_TRANSACTION_TYPE_I2C_BLOCK_RW;
        params->transData.i2cBlockData.bWrite = isWrite ? NV_TRUE : NV_FALSE;
        params->transData.i2cBlockData.messageLength = length;
        params->transData.i2cBlockData.pMessage = NV_PTR_TO_NvP64(buffer);
    }

    const NV_STATUS st =
        rmControl(adapter->rmClient, adapter->rmI2c, NV402C_CTRL_CMD_I2C_TRANSACTION, params, sizeof(*params));
    IOFree(params, sizeof(NV402C_CTRL_I2C_TRANSACTION_PARAMS));
    if (st != NV_OK) {
#ifdef DEBUG
        NVRM_DBG("I2C status=%x port=%u portInfo=%x flags=%x display=%x addr=%x write=%u len=%u",
                 st,
                 portId,
                 portInfo,
                 flags,
                 displayId,
                 addr8Bit,
                 isWrite,
                 length);
#endif
        return (st == NV_ERR_NOT_SUPPORTED) ? kIOReturnUnsupportedMode : kIOReturnNoDevice;
    }
    return kIOReturnSuccess;
}

IOReturn rmDisplayDpAuxNative(NVRMOpenAdapter *adapter,
                              uint32_t displayId,
                              uint32_t dpcdAddr,
                              bool isWrite,
                              uint8_t *buffer,
                              uint32_t *inOutLength) {
    if (adapter == nullptr || displayId == 0U || inOutLength == nullptr) {
        return kIOReturnBadArgument;
    }
    if (!adapter->rmClientReady ||
        adapter->rmDisplayCommon == 0 ||
        __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }
    const uint32_t totalLen = *inOutLength;
    if (totalLen == 0U) {
        return kIOReturnSuccess;
    }
    if (buffer == nullptr) {
        return kIOReturnBadArgument;
    }

    uint32_t done = 0U;
    while (done < totalLen) {
        const uint32_t chunk = ((totalLen - done) > NV0073_CTRL_DP_AUXCH_MAX_DATA_SIZE)
                                   ? NV0073_CTRL_DP_AUXCH_MAX_DATA_SIZE
                                   : (totalLen - done);
        bool chunkOk = false;
        uint32_t xferred = 0U;
        for (uint32_t attempt = 0; attempt < 8U; ++attempt) {
            NV0073_CTRL_DP_AUXCH_CTRL_PARAMS params {};
            params.subDeviceInstance = adapter->rmSubDeviceInstance;
            params.displayId = displayId;
            params.bAddrOnly = NV_FALSE;
            params.cmd = DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_TYPE, _AUX) |
                         (isWrite ? DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_REQ_TYPE, _WRITE)
                                  : DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_REQ_TYPE, _READ));
            params.addr = (dpcdAddr + done) & 0xFFFFFU;
            // RM takes the last byte index and returns the transferred byte count.
            params.size = chunk - 1U;
            if (isWrite) {
                memcpy(params.data, buffer + done, chunk);
            }
            const NV_STATUS st = rmControl(
                adapter->rmClient, adapter->rmDisplayCommon, NV0073_CTRL_CMD_DP_AUXCH_CTRL, &params, sizeof(params));
            if (st == NV_OK && params.replyType == NV0073_CTRL_DP_AUXCH_REPLYTYPE_ACK) {
                xferred = (params.size <= chunk) ? params.size : chunk;
                if (!isWrite && xferred > 0U) {
                    memcpy(buffer + done, params.data, xferred);
                }
                chunkOk = (xferred > 0U);
                break;
            }
            if (params.replyType == NV0073_CTRL_DP_AUXCH_REPLYTYPE_DEFER || st == NV_ERR_TIMEOUT_RETRY) {
                IOSleep(1);
                continue;
            }
            break;
        }
        if (!chunkOk) {
            *inOutLength = done;
            return kIOReturnNoDevice;
        }
        done += xferred;
    }
    *inOutLength = done;
    return kIOReturnSuccess;
}

// The bulk transfer control cannot issue an address-only probe or hold the bus for a repeated START.
static IOReturn dpAuxI2cPrefix(NVRMOpenAdapter *adapter,
                               uint32_t displayId,
                               uint32_t addr,
                               bool write,
                               bool mot,
                               const uint8_t *data,
                               uint32_t length) {
    uint32_t done = 0U;
    do {
        NV0073_CTRL_DP_AUXCH_CTRL_PARAMS request {};
        request.subDeviceInstance = adapter->rmSubDeviceInstance;
        request.displayId = displayId;
        request.bAddrOnly = length == 0U;
        request.cmd = DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_TYPE, _I2C) |
                      (mot ? DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_I2C_MOT, _TRUE)
                           : DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_I2C_MOT, _FALSE)) |
                      (write ? DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_REQ_TYPE, _WRITE)
                             : DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_REQ_TYPE, _READ));
        request.addr = addr;
        const uint32_t n = length - done < sizeof(request.data) ? length - done : sizeof(request.data);
        if (n) {
            request.size = n - 1U;
            memcpy(request.data, data + done, n);
        }
        for (uint32_t attempt = 1U;; ++attempt) {
            // RM replaces the zero-based request size with the number of bytes transferred.
            auto params = request;
            const auto status = rmControl(
                adapter->rmClient, adapter->rmDisplayCommon, NV0073_CTRL_CMD_DP_AUXCH_CTRL, &params, sizeof(params));
            if (status == NV_OK && params.replyType == NV0073_CTRL_DP_AUXCH_REPLYTYPE_ACK && (!n || params.size == n)) {
                break;
            }
            const bool deferred = status == NV_OK && (params.replyType == NV0073_CTRL_DP_AUXCH_REPLYTYPE_DEFER ||
                                                      params.replyType == NV0073_CTRL_DP_AUXCH_REPLYTYPE_I2CDEFER);
            if (attempt == 16U || (!deferred && status != NV_ERR_TIMEOUT_RETRY)) {
#ifdef DEBUG
                NVRM_DBG("AUX prefix status=%x reply=%x display=%x addr=%x write=%u len=%u",
                         status,
                         params.replyType,
                         displayId,
                         addr,
                         write,
                         n);
#endif
                return kIOReturnNoDevice;
            }
            IOSleep(1);
        }
        done += n;
    } while (done < length);
    return kIOReturnSuccess;
}

IOReturn rmDisplayDpAuxI2c(NVRMOpenAdapter *adapter,
                           uint32_t displayId,
                           uint32_t i2cAddr7Bit,
                           bool isWrite,
                           bool middleOfTransaction,
                           uint8_t *buffer,
                           uint32_t *inOutLength) {
    if (adapter == nullptr || displayId == 0U || inOutLength == nullptr) {
        return kIOReturnBadArgument;
    }
    if (!adapter->rmClientReady ||
        adapter->rmDisplayCommon == 0 ||
        __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }
    const uint32_t length = *inOutLength;
    if (i2cAddr7Bit > 0x7FU ||
        length > NV0073_CTRL_DP_AUXCH_I2C_TRANSFER_MAX_DATA_SIZE ||
        (length && !buffer) ||
        (middleOfTransaction && !isWrite)) {
        return kIOReturnBadArgument;
    }
    *inOutLength = 0U;
    if (!length || middleOfTransaction) {
        const auto rc = dpAuxI2cPrefix(adapter, displayId, i2cAddr7Bit, isWrite, middleOfTransaction, buffer, length);
        if (rc == kIOReturnSuccess) {
            *inOutLength = length;
        }
        return rc;
    }

    NV0073_CTRL_DP_AUXCH_I2C_TRANSFER_CTRL_PARAMS params {};
    params.subDeviceInstance = adapter->rmSubDeviceInstance;
    params.displayId = displayId;
    params.addr = i2cAddr7Bit;
    params.size = length;
    params.bWrite = isWrite;
    if (isWrite) {
        memcpy(params.data, buffer, length);
    }
    const auto status = rmControl(adapter->rmClient,
                                  adapter->rmDisplayCommon,
                                  NV0073_CTRL_CMD_DP_AUXCH_I2C_TRANSFER_CTRL,
                                  &params,
                                  sizeof(params));
    if (status != NV_OK || !params.size || params.size > length || (isWrite && params.size != length)) {
#ifdef DEBUG
        NVRM_DBG("AUX I2C status=%x display=%x addr=%x write=%u len=%u transferred=%u",
                 status,
                 displayId,
                 i2cAddr7Bit,
                 isWrite,
                 length,
                 params.size);
#endif
        if (status == NV_OK) {
            return kIOReturnIOError;
        }
        return status == NV_ERR_NOT_SUPPORTED ? kIOReturnUnsupportedMode : kIOReturnNoDevice;
    }
    if (!isWrite) {
        memcpy(buffer, params.data, params.size);
    }
    *inOutLength = params.size;
    return kIOReturnSuccess;
}

static void applyLayerFmtAndCsc(struct NvKmsKapiLayerRequestedConfig &lc,
                                const NVRMHeadDisplayState &head,
                                uint32_t layerIdx,
                                const NVRMDisplaySurfaceHandle *surface,
                                bool wantSwapRB,
                                bool hasCscMatrix,
                                const NVRMDisplayCscMatrix *cscMatrix,
                                bool *outNextCscActive,
                                bool *outNextFmtSwapActive) {
    if (wantSwapRB) {
        const auto *previous = head.layer(layerIdx).surface;
        const bool xr = surface && surface->pixelFormat == NVRM_DISPLAY_FMT_X2B10G10R10_XR;
        const bool wasXr = previous && previous->pixelFormat == NVRM_DISPLAY_FMT_X2B10G10R10_XR;
        lc.config.matrixOverrides.fmtCtm = makeSwapRbCscMatrix(xr);
        lc.config.matrixOverrides.enabled.fmtCtm = NV_TRUE;
        if (!head.layer(layerIdx).swapRB || xr != wasXr) {
            lc.flags.matrixOverridesChanged = NV_TRUE;
        }
    } else if (head.layer(layerIdx).swapRB) {
        lc.config.matrixOverrides.enabled.fmtCtm = NV_FALSE;
        lc.flags.matrixOverridesChanged = NV_TRUE;
    }
    *outNextFmtSwapActive = wantSwapRB;

    // A matrix override also reloads config.csc, even without cscChanged.
    lc.config.cscUseMain = NV_FALSE;
    if (hasCscMatrix && cscMatrix != nullptr) {
        memcpy(lc.config.csc.m, cscMatrix->m, sizeof(lc.config.csc.m));
        lc.flags.cscChanged = NV_TRUE;
        *outNextCscActive = true;
    } else {
        lc.config.csc = head.layer(layerIdx).cscActive ? head.layer(layerIdx).csc : makeIdentityCscMatrix();
        *outNextCscActive = head.layer(layerIdx).cscActive;
    }
}

static enum NvKmsSurfaceMemoryFormat translatePixelFormat(uint32_t fmt, bool *outSwapRB, bool *outIsFp16) {
    if (outSwapRB != nullptr) {
        *outSwapRB = false;
    }
    if (outIsFp16 != nullptr) {
        *outIsFp16 = false;
    }
    switch (fmt) {
    case NVRM_DISPLAY_FMT_X8R8G8B8:
        return NvKmsSurfaceMemoryFormatX8R8G8B8;
    case NVRM_DISPLAY_FMT_A2B10G10R10:
        return NvKmsSurfaceMemoryFormatA2B10G10R10;
    case NVRM_DISPLAY_FMT_A2R10G10B10:
        // macOS 'l10r' has R/B swapped relative to NVKMS A2B10G10R10.
        if (outSwapRB != nullptr) {
            *outSwapRB = true;
        }
        return NvKmsSurfaceMemoryFormatA2B10G10R10;
    case NVRM_DISPLAY_FMT_X2B10G10R10_XR:
        if (outSwapRB != nullptr) {
            *outSwapRB = true;
        }
        return NvKmsSurfaceMemoryFormatX2B10G10R10;
    case NVRM_DISPLAY_FMT_A8B8G8R8:
        return NvKmsSurfaceMemoryFormatA8B8G8R8;
    case NVRM_DISPLAY_FMT_X8B8G8R8:
        return NvKmsSurfaceMemoryFormatX8B8G8R8;
    case NVRM_DISPLAY_FMT_RF16GF16BF16AF16:
        if (outIsFp16 != nullptr) {
            *outIsFp16 = true;
        }
        return NvKmsSurfaceMemoryFormatRF16GF16BF16AF16;
    case NVRM_DISPLAY_FMT_A8R8G8B8:
    default:
        return NvKmsSurfaceMemoryFormatA8R8G8B8;
    }
}

IOReturn nvkmsDisplayGetHeadForFramebuffer(NVRMOpenAdapter *adapter,
                                           const void *ioFramebuffer,
                                           uint32_t *outHeadIndex) {
    if (adapter == nullptr || ioFramebuffer == nullptr || outHeadIndex == nullptr) {
        return kIOReturnBadArgument;
    }
    for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
        if (__atomic_load_n(&adapter->heads[h].framebuffer, __ATOMIC_ACQUIRE) == ioFramebuffer) {
            *outHeadIndex = h;
            return kIOReturnSuccess;
        }
    }
    return kIOReturnNotFound;
}

IOReturn nvkmsDisplayGetHeadInfo(NVRMOpenAdapter *adapter, uint32_t headIndex, NVRMDisplayHeadInfo *outInfo) {
    if (adapter == nullptr || outInfo == nullptr || headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return kIOReturnBadArgument;
    }
    if (!__atomic_load_n(&adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) || headIndex >= adapter->numHwHeads) {
        return kIOReturnNotReady;
    }

    NVScopedLock flipGuard(adapter->displayFlipLock);
    const NVRMHeadDisplayState &head = adapter->heads[headIndex];
    outInfo->active = head.hasActiveSink() ? 1U : 0U;
    outInfo->width = head.committed().activeScanoutWidth;
    outInfo->height = head.committed().activeScanoutHeight;
    return kIOReturnSuccess;
}

static NvKmsKapiMemory *importRmMemory(NVRMOpenAdapter *adapter,
                                       NvKmsKapiDevice *dev,
                                       NvHandle handle,
                                       uint64_t bytes,
                                       const NvKmsKapiPrivSurfaceParams &layout) {
    nv_file_private_t *file = nullptr;
    const NvS32 fd = allocKernelExportFd(&file);
    if (fd < 0 || !file) {
        return nullptr;
    }
    NvKmsKapiMemory *memory = nullptr;
    NV0000_CTRL_OS_UNIX_EXPORT_OBJECT_TO_FD_PARAMS expParams {};
    expParams.fd = fd;
    expParams.object.type = NV0000_CTRL_OS_UNIX_EXPORT_OBJECT_TYPE_RM;
    auto &obj = expParams.object.data.rmObject;
    obj.hDevice = adapter->rmDevice;
    obj.hParent = adapter->rmDevice;
    obj.hObject = handle;
    if (rmControl(adapter->rmClient,
                  adapter->rmClient,
                  NV0000_CTRL_CMD_OS_UNIX_EXPORT_OBJECT_TO_FD,
                  &expParams,
                  sizeof(expParams)) == NV_OK) {
        NvKmsKapiPrivImportMemoryParams args {};
        args.memFd = fd;
        args.surfaceParams = layout;
        setKernelKapiCopyinRange(&args, sizeof(args));
        memory = adapter->nvkmsKapiTable.importMemory(dev, bytes, reinterpret_cast<uintptr_t>(&args), sizeof(args));
        clearKernelKapiCopyinRange();
    }
    rm_cleanup_file_private(nullptr, getControlState(), file);
    releaseKernelExportFd(fd);
    return memory;
}

enum class ScanoutClear { Unsubmitted, Unconfirmed, Complete };

// A private channel keeps modeset initialization independent of accelerator and client lifetimes.
static ScanoutClear clearScanout(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel, uint64_t va, uint64_t size) {
    constexpr uint32_t kCopySubchannel = 4;
    constexpr uint32_t kRowsPerLaunch = 1U << 15;
    constexpr uint32_t kRowBytes = kBigPageSizeBytes;
    constexpr uint32_t kSemaphoreWord = PAGE_SIZE / sizeof(uint32_t);
    constexpr uint32_t kCompletion = 1;
    constexpr uint32_t kTimeoutMs = 1000;
    const auto method = [](uint32_t offset, uint32_t count) {
        return DRF_DEF(C46F, _DMA_INCR, _OPCODE, _VALUE) |
               DRF_NUM(C46F, _DMA_INCR, _COUNT, count) |
               DRF_NUM(C46F, _DMA_INCR, _SUBCHANNEL, kCopySubchannel) |
               DRF_NUM(C46F, _DMA_INCR, _ADDRESS, offset / sizeof(uint32_t));
    };
    constexpr uint32_t kSetupWords = 10;
    constexpr uint32_t kLaunchWords = 9;
    constexpr uint32_t kMaxLaunches = (kSemaphoreWord - kSetupWords) / kLaunchWords;
    if (!size ||
        (size & kBigPageMask) ||
        size / kRowBytes > kMaxLaunches * kRowsPerLaunch ||
        channel->pushbufDwords <= kSemaphoreWord ||
        !channel->pushbufCpuAddr ||
        !channel->gpfifoCpuAddr ||
        !channel->userdCpuAddr ||
        !channel->doorbellCpuAddr ||
        channel->gpfifoEntries <= (adapter->info.extendedBaseSupported ? 2U : 1U))
        return ScanoutClear::Unsubmitted;
    auto *pb = channel->pushbufCpuAddr;
    const auto base = channel->pushbufGpuVa;
    constexpr uint32_t kLowAddressBits = sizeof(uint32_t) * CHAR_BIT;
    constexpr uint32_t kLegacyAddressBits = kLowAddressBits + DRF_SIZE(NVC46F_GP_ENTRY1_GET_HI);
    if (!adapter->info.extendedBaseSupported && (base >> kLegacyAddressBits))
        return ScanoutClear::Unsubmitted;
    const auto semaphore = base + kSemaphoreWord * sizeof(uint32_t);
    volatile uint32_t *done = pb + kSemaphoreWord;
    *done = 0;
    uint32_t n = 0;
    pb[n++] = method(NVC46F_SET_OBJECT, 1);
    pb[n++] = adapter->info.classes.clsCopy;
    pb[n++] = method(NVC5B5_SET_REMAP_CONST_A, 3);
    pb[n++] = 0;
    pb[n++] = 0;
    pb[n++] = DRF_DEF(C5B5, _SET_REMAP_COMPONENTS, _DST_X, _CONST_A) |
              DRF_DEF(C5B5, _SET_REMAP_COMPONENTS, _DST_Y, _CONST_A) |
              DRF_DEF(C5B5, _SET_REMAP_COMPONENTS, _DST_Z, _CONST_A) |
              DRF_DEF(C5B5, _SET_REMAP_COMPONENTS, _DST_W, _CONST_A) |
              DRF_DEF(C5B5, _SET_REMAP_COMPONENTS, _COMPONENT_SIZE, _FOUR);
    pb[n++] = method(NVC5B5_SET_SEMAPHORE_A, 3);
    pb[n++] = static_cast<uint32_t>(semaphore >> kLowAddressBits);
    pb[n++] = static_cast<uint32_t>(semaphore);
    pb[n++] = kCompletion;
    for (uint64_t rows = size / kRowBytes; rows;) {
        const auto count = rows > kRowsPerLaunch ? kRowsPerLaunch : static_cast<uint32_t>(rows);
        rows -= count;
        pb[n++] = method(NVC5B5_OFFSET_OUT_UPPER, 6);
        pb[n++] = static_cast<uint32_t>(va >> kLowAddressBits);
        pb[n++] = static_cast<uint32_t>(va);
        pb[n++] = kRowBytes;
        pb[n++] = kRowBytes;
        pb[n++] = kRowBytes / sizeof(uint32_t);
        pb[n++] = count;
        pb[n++] = method(NVC5B5_LAUNCH_DMA, 1);
        pb[n++] = DRF_DEF(C5B5, _LAUNCH_DMA, _DATA_TRANSFER_TYPE, _NON_PIPELINED) |
                  DRF_DEF(C5B5, _LAUNCH_DMA, _FLUSH_ENABLE, _TRUE) |
                  DRF_DEF(C5B5, _LAUNCH_DMA, _SRC_MEMORY_LAYOUT, _PITCH) |
                  DRF_DEF(C5B5, _LAUNCH_DMA, _DST_MEMORY_LAYOUT, _PITCH) |
                  DRF_DEF(C5B5, _LAUNCH_DMA, _MULTI_LINE_ENABLE, _TRUE) |
                  DRF_DEF(C5B5, _LAUNCH_DMA, _REMAP_ENABLE, _TRUE) |
                  (rows ? 0U : DRF_DEF(C5B5, _LAUNCH_DMA, _SEMAPHORE_TYPE, _RELEASE_ONE_WORD_SEMAPHORE));
        va += static_cast<uint64_t>(count) * kRowBytes;
    }
    auto *ring = static_cast<uint32_t *>(channel->gpfifoCpuAddr);
    uint32_t slot = 0;
    if (adapter->info.extendedBaseSupported) {
        ring[slot++] =
            DRF_NUM(C96F, _GP_ENTRY0, _PB_EXTENDED_BASE_OPERAND, static_cast<uint32_t>(base >> kLegacyAddressBits));
        ring[slot++] = NVC96F_GP_ENTRY1_OPCODE_SET_PB_SEGMENT_EXTENDED_BASE;
    }
    ring[slot++] = static_cast<uint32_t>(base);
    ring[slot++] = DRF_NUM(C46F, _GP_ENTRY1, _GET_HI, static_cast<uint32_t>(base >> kLowAddressBits)) |
                   DRF_NUM(C46F, _GP_ENTRY1, _LENGTH, n) |
                   DRF_DEF(C46F, _GP_ENTRY1, _SYNC, _WAIT);
    constexpr uint32_t kGpfifoEntryDwords = NVC46F_GP_ENTRY__SIZE / sizeof(uint32_t);
    rmChannelKickDoorbell(adapter, channel, slot / kGpfifoEntryDwords);
    for (uint32_t i = 0; i < kTimeoutMs && !*done; ++i) {
        if (rmChannelGetError(adapter, channel, nullptr))
            return ScanoutClear::Unconfirmed;
        IOSleep(1);
    }
    return *done == kCompletion && !rmChannelGetError(adapter, channel, nullptr) ? ScanoutClear::Complete
                                                                                 : ScanoutClear::Unconfirmed;
}

NvKmsKapiMemory *nvkmsAllocateBlackScanout(NVRMOpenAdapter *adapter, NvKmsKapiDevice *dev, uint64_t size) {
    constexpr uint32_t kFifoEntries = 64;
    constexpr uint32_t flags = NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_SCANOUT;
    const uint64_t bytes = (size + kBigPageMask) & ~kBigPageMask;
    NVRMMemoryHandle *storage = nullptr;
    NVRMMemoryDesc desc {};
    if (!bytes || bytes < size || rmMemoryAlloc(adapter, bytes, flags, &storage, &desc) != kIOReturnSuccess)
        return nullptr;
    NvKmsKapiMemory *memory = nullptr;
    const NVRMChannelCreateParams params {kFifoEntries, NVRM_ENGINE_COPY, nullptr};
    NVRMChannelHandle *channel = nullptr;
    NVRMChannelInfo info {};
    if (rmChannelAlloc(adapter, &params, &channel, &info) == kIOReturnSuccess) {
        uint64_t va = 0;
        if (rmMemoryMapGpuVa(adapter, nullptr, storage, 0, 0, bytes, 0, &va) == kIOReturnSuccess) {
            const auto result = clearScanout(adapter, channel, va, bytes);
            RmReleaseGuard guard(adapter);
            // Deferred unmap accepts a release request but leaves the translation live until resume.
            if (result == ScanoutClear::Unconfirmed ||
                rmMemoryUnmapGpuVa(adapter, nullptr, storage, va) != kIOReturnSuccess) {
                NVRM_LOG("Scanout clear or GPU detach unconfirmed, retaining backing");
            } else if (result == ScanoutClear::Complete && !adapter->suspended) {
                NvKmsKapiPrivSurfaceParams layout {};
                layout.layout = NvKmsSurfaceMemoryLayoutPitch;
                memory = importRmMemory(adapter, dev, storage->hMemory, size, layout);
            }
        }
        rmChannelFree(adapter, channel);
    }
    rmMemoryRelease(adapter, storage);
    return memory;
}

NvKmsKapiMemory *nvkmsImportConsole(NVRMOpenAdapter *adapter, NvKmsKapiDevice *dev, uint64_t size) {
    if (!__atomic_load_n(&adapter->rmClientReady, __ATOMIC_ACQUIRE)) {
        return nullptr;
    }
    const NvHandle handle = rmAllocHandle(adapter);
    if (rmAllocObj(adapter->rmClient, adapter->rmDevice, handle, NV01_MEMORY_FRAMEBUFFER_CONSOLE, nullptr, 0) !=
        NV_OK) {
        return nullptr;
    }
    // Import duplicates the reserved console allocation into NVKMS before the temporary handle is released.
    NvKmsKapiPrivSurfaceParams layout {};
    layout.layout = NvKmsSurfaceMemoryLayoutPitch;
    auto *memory = importRmMemory(adapter, dev, handle, size, layout);
    rmFreeObj(adapter->rmClient, adapter->rmDevice, handle);
    return memory;
}

static NvKmsKapiSurface *createDisplayView(const NvKmsKapiFunctionsTable &kapi,
                                           NvKmsKapiDevice *dev,
                                           const NVRMDisplaySurfaceHandle &handle,
                                           NvKmsSurfaceMemoryFormat format) {
    NvKmsKapiCreateSurfaceParams params {};
    params.planes[0].memory = handle.mem;
    params.planes[0].pitch = handle.pitch;
    params.width = handle.width;
    params.height = handle.height;
    params.format = format;
    params.explicit_layout = NV_TRUE;
    params.layout = handle.blockLinear ? NvKmsSurfaceMemoryLayoutBlockLinear : NvKmsSurfaceMemoryLayoutPitch;
    if (handle.blockLinear)
        params.log2GobsPerBlockY = handle.log2GobsPerBlockY;
    return kapi.createSurface(dev, &params);
}

IOReturn nvkmsDisplaySurfaceCreate(NVRMOpenAdapter *adapter,
                                   const NVRMDisplaySurfaceDesc *desc,
                                   NVRMDisplaySurfaceHandle **outSurface) {
    if (adapter == nullptr || desc == nullptr || outSurface == nullptr || desc->width == 0U || desc->height == 0U) {
        return kIOReturnBadArgument;
    }
    *outSurface = nullptr;
    if (__atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }
    const struct NvKmsKapiFunctionsTable &kapi = adapter->nvkmsKapiTable;
    NVNvkmsDeviceRef nvkmsDev(adapter);
    struct NvKmsKapiDevice *dev = nvkmsDev.get();
    if (dev == nullptr || __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }

    auto *rm = desc->rmMemory;
    if (!rm ||
        !rm->hMemory ||
        !adapter->displayIsGpuL2Coherent ||
        !nvrmDisplaySurfaceFits(desc, rm->flags, rm->sizeBytes)) {
        return kIOReturnUnsupported;
    }

    NvKmsKapiPrivSurfaceParams layout {};
    layout.layout = desc->blockLinear ? NvKmsSurfaceMemoryLayoutBlockLinear : NvKmsSurfaceMemoryLayoutPitch;
    if (desc->blockLinear) {
        layout.blockLinear.log2GobsPerBlock.y = desc->log2GobsPerBlockY;
        layout.blockLinear.pitchInBlocks = desc->pitch >> 6;
        layout.blockLinear.genericMemory = NV_TRUE;
    }
    auto *kapiMem = importRmMemory(adapter, dev, rm->hMemory, rm->sizeBytes, layout);
    if (kapiMem == nullptr) {
        return kIOReturnNoResources;
    }

    auto *handle = static_cast<NVRMDisplaySurfaceHandle *>(IOMallocZero(sizeof(NVRMDisplaySurfaceHandle)));
    if (handle == nullptr) {
        kapi.freeMemory(dev, kapiMem);
        return kIOReturnNoMemory;
    }
    handle->mem = kapiMem;
    handle->generation = adapter->surfaceGeneration;
    handle->width = desc->width;
    handle->height = desc->height;
    handle->pitch = desc->pitch;
    handle->pixelFormat = desc->pixelFormat;
    handle->blockLinear = desc->blockLinear;
    handle->log2GobsPerBlockY = desc->log2GobsPerBlockY;
    const auto format = translatePixelFormat(handle->pixelFormat, &handle->swapRB, &handle->isFp16);
    handle->surf = createDisplayView(kapi, dev, *handle, format);
    if (!handle->surf) {
        kapi.freeMemory(dev, kapiMem);
        IOFree(handle, sizeof(*handle));
        return kIOReturnNoResources;
    }
    rmMemoryRetain(rm);
    handle->backingRmMem = rm;
    handle->refCount = 1;
    *outSurface = handle;
    return kIOReturnSuccess;
}

void nvkmsDisplaySurfaceRetain(NVRMDisplaySurfaceHandle *surface) {
    if (surface != nullptr) {
        OSIncrementAtomic(&surface->refCount);
    }
}

static void freeDisplaySurface(NVRMOpenAdapter *adapter,
                               struct NvKmsKapiDevice *dev,
                               NVRMDisplaySurfaceHandle *surface) {
    if (dev) {
        const auto &kapi = adapter->nvkmsKapiTable;
        kapi.destroySurface(dev, surface->surf);
        kapi.freeMemory(dev, surface->mem);
    }
    if (adapter && surface->backingRmMem) {
        rmMemoryRelease(adapter, surface->backingRmMem);
    }
    IOFree(surface, sizeof(NVRMDisplaySurfaceHandle));
}

void drainDeferredSurfaces(NVRMOpenAdapter *adapter, struct NvKmsKapiDevice *dev) {
    if (!dev || !adapter->nvkmsDeviceLock) {
        return;
    }
    const auto state = IOSimpleLockLockDisableInterrupt(adapter->nvkmsDeviceLock);
    auto *pending = adapter->deferredSurfaces;
    adapter->deferredSurfaces = nullptr;
    IOSimpleLockUnlockEnableInterrupt(adapter->nvkmsDeviceLock, state);
    while (pending) {
        auto *next = pending->nextDeferred;
        freeDisplaySurface(adapter, dev, pending);
        pending = next;
    }
}

static void nvkmsDisplaySurfaceDestroyInternal(NVRMOpenAdapter *adapter,
                                               struct NvKmsKapiDevice *devOverride,
                                               NVRMDisplaySurfaceHandle *surface) {
    if (!surface || OSDecrementAtomic(&surface->refCount) > 1) {
        return;
    }
    auto *dev = devOverride;
    if (!dev && adapter && adapter->nvkmsDeviceLock) {
        const auto state = IOSimpleLockLockDisableInterrupt(adapter->nvkmsDeviceLock);
        dev = retainNvkmsDeviceLocked(adapter);
        // Keep the last RM reference until resume or teardown can destroy the KAPI objects.
        const bool defer = !dev && adapter->nvkmsKapiDevice;
        if (defer) {
            surface->nextDeferred = adapter->deferredSurfaces;
            adapter->deferredSurfaces = surface;
        }
        IOSimpleLockUnlockEnableInterrupt(adapter->nvkmsDeviceLock, state);
        if (defer) {
            return;
        }
    }
    freeDisplaySurface(adapter, dev, surface);
    if (dev && !devOverride) {
        releaseNvkmsDevice(adapter);
    }
}

void nvkmsDisplaySurfaceDestroy(NVRMOpenAdapter *adapter, NVRMDisplaySurfaceHandle *surface) {
    nvkmsDisplaySurfaceDestroyInternal(adapter, nullptr, surface);
}

bool nvkmsUploadLutSurface(NVRMOpenAdapter *adapter,
                           uint32_t headIndex,
                           bool isOlut,
                           const NVRMDisplayLutUpdate &lut,
                           struct NvKmsKapiSurface **outSurf,
                           uint32_t *outVssSegments,
                           uint32_t *outLutEntries) {
    if (adapter == nullptr ||
        headIndex >= NVKMS_KAPI_MAX_HEADS ||
        headIndex >= adapter->numHwHeads ||
        adapter->nvkmsResInfo == nullptr ||
        outSurf == nullptr ||
        outVssSegments == nullptr ||
        outLutEntries == nullptr) {
        return false;
    }
    *outSurf = nullptr;
    *outVssSegments = 0U;
    *outLutEntries = 0U;

    const struct NvKmsLUTCaps &caps = isOlut ? adapter->nvkmsResInfo->lutCaps.olut
                                             : adapter->nvkmsResInfo->lutCaps.layer[NVKMS_KAPI_LAYER_PRIMARY_IDX].ilut;
    if (!caps.supported || caps.lutEntries == 0U) {
        return false;
    }
    if (!lut.enabled) {
        return true;
    }
    if (!lut.red || !lut.entryCount || (lut.isFp16 && (isOlut || lut.bitWidth != 16U))) {
        return false;
    }

    auto &head = adapter->heads[headIndex];
    const uint32_t slot = isOlut ? head.nextOlutSlot() : (head.ilutSlot ^ 1U);
    auto *slotSurf = isOlut ? head.olutSurf[slot] : head.ilutSurf[slot];
    auto *slotCpu = isOlut ? head.olutCpu[slot] : head.ilutCpu[slot];
    if (!slotSurf || !slotCpu)
        return false;
    constexpr uint32_t kComponentsPerPixel = kLutPixelBytes / sizeof(uint16_t);
    constexpr uint32_t kDirect10Samples = 1U << 10;
    const auto headerPixels = caps.vssSupport ? kVssHeaderPixels : 0U;
    auto *dst = static_cast<uint16_t *>(slotCpu);
    if (headerPixels > 0U) {
        memset(dst, 0, headerPixels * kLutPixelBytes);
        dst += headerPixels * kComponentsPerPixel;
    }

    // DIRECT10 appends a duplicate of the last sample for interpolation at the upper endpoint.
    const bool direct10 = caps.lutEntries == kDirect10Samples + 1U;
    const uint32_t activeEntries = direct10 ? kDirect10Samples : caps.lutEntries;
    const uint16_t *channels[] {lut.red, lut.green ? lut.green : lut.red, lut.blue ? lut.blue : lut.red};
    for (uint32_t i = 0; i < activeEntries; ++i) {
        auto *pixel = dst + i * kComponentsPerPixel;
        for (unsigned c = 0; c < sizeof(channels) / sizeof(channels[0]); ++c) {
            const auto value = sampleLutInterpolated(channels[c], lut, i, activeEntries);
            pixel[c] = isOlut || lut.isFp16 ? value : unorm16ToFp16(value);
        }
        pixel[kComponentsPerPixel - 1U] = 0;
    }
    if (direct10) {
        auto *end = dst + kDirect10Samples * kComponentsPerPixel;
        memcpy(end, end - kComponentsPerPixel, kLutPixelBytes);
    }
    __asm__ __volatile__("sfence" ::: "memory");

    *outSurf = slotSurf;
    *outVssSegments = 0U;
    *outLutEntries = caps.lutEntries;
    return true;
}

template <size_t N>
static void freeAuxSurfaces(const NvKmsKapiFunctionsTable &kapi,
                            NvKmsKapiDevice *dev,
                            NvKmsKapiSurface *(&surf)[N],
                            NvKmsKapiMemory *(&mem)[N],
                            void *(&cpu)[N]) {
    for (size_t i = 0; i < N; ++i) {
        if (surf[i]) {
            kapi.destroySurface(dev, surf[i]);
            surf[i] = nullptr;
        }
        if (cpu[i]) {
            kapi.unmapMemory(dev, mem[i], NVKMS_KAPI_MAPPING_TYPE_KERNEL, cpu[i]);
            cpu[i] = nullptr;
        }
        if (mem[i]) {
            kapi.freeMemory(dev, mem[i]);
            mem[i] = nullptr;
        }
    }
}

void nvkmsFreeHeadAuxSurfaces(NVRMOpenAdapter *adapter,
                              uint32_t headIndex,
                              struct NvKmsKapiDevice *dev,
                              const NVHeadTeardownHandles &td) {
    auto &head = adapter->heads[headIndex];
    for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
        if (td.activeCachedSurf[i]) {
            nvkmsDisplaySurfaceDestroyInternal(adapter, dev, td.activeCachedSurf[i]);
        }
        if (td.retireCachedSurf[i]) {
            nvkmsDisplaySurfaceDestroyInternal(adapter, dev, td.retireCachedSurf[i]);
        }
    }
    const struct NvKmsKapiFunctionsTable &kapi = adapter->nvkmsKapiTable;
    freeAuxSurfaces(kapi, dev, head.cursorSurf, head.cursorMem, head.cursorCpu);
    freeAuxSurfaces(kapi, dev, head.olutSurf, head.olutMem, head.olutCpu);
    freeAuxSurfaces(kapi, dev, head.ilutSurf, head.ilutMem, head.ilutCpu);
    head.resetAux();
}

uint64_t nvkmsDisplayGetCompletedFlipSeq(NVRMOpenAdapter *adapter, uint32_t headIndex) {
    if (adapter == nullptr || headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return 0ULL;
    }
    return __atomic_load_n(&adapter->heads[headIndex].flip.completed, __ATOMIC_ACQUIRE);
}

IOReturn nvkmsDisplayRegisterHeadCb(NVRMOpenAdapter *adapter,
                                    uint32_t headIndex,
                                    NVRMDisplayHeadEventFn callback,
                                    void *context) {
    if (adapter == nullptr || adapter->eventLock == nullptr || !callback || headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return kIOReturnBadArgument;
    }
    if (headIndex >= __atomic_load_n(&adapter->numHwHeads, __ATOMIC_ACQUIRE)) {
        return kIOReturnUnsupported;
    }
    const IOInterruptState s = IOSimpleLockLockDisableInterrupt(adapter->eventLock);
    auto &head = adapter->heads[headIndex];
    if (head.headEventCb || head.headEventRefs) {
        IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, s);
        return kIOReturnBusy;
    }
    head.headEventCb = callback;
    head.headEventCtx = context;
    IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, s);
    return kIOReturnSuccess;
}

void nvkmsDisplayUnregisterHeadCb(NVRMOpenAdapter *adapter,
                                  uint32_t headIndex,
                                  NVRMDisplayHeadEventFn callback,
                                  void *context) {
    if (adapter == nullptr || adapter->eventLock == nullptr || headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return;
    }
    auto &head = adapter->heads[headIndex];
    IOInterruptState s = IOSimpleLockLockDisableInterrupt(adapter->eventLock);
    if (head.headEventCb == callback && (!context || head.headEventCtx == context)) {
        head.headEventCb = nullptr;
        head.headEventCtx = nullptr;
        // A callback may already have copied the raw context before we cleared it.
        while (head.headEventRefs) {
            assert_wait(&head.headEventRefs, THREAD_UNINT);
            IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, s);
            thread_block(THREAD_CONTINUE_NULL);
            s = IOSimpleLockLockDisableInterrupt(adapter->eventLock);
        }
    }
    IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, s);
}

bool nvkmsConfigurePrimary(const NVRMHeadDisplayState &head, NvKmsKapiHeadRequestedConfig &hc, bool modeset) {
    const auto idx = NVKMS_KAPI_LAYER_PRIMARY_IDX;
    const auto *cached = head.layer(idx).surface;
    auto &primary = hc.layerRequestedConfig[idx];
    auto &c = primary.config;
    c.surface = cached ? cached->surf : head.committed().scanout.view(head.committed().scanoutDepth);
    if (!c.surface) {
        return false;
    }
    const auto &plane = head.primaryPlane();
    c.compParams = plane.compParams;
    c.minPresentInterval = 1U;
    c.srcX = plane.srcX;
    c.srcY = plane.srcY;
    c.srcWidth = plane.srcWidth;
    c.srcHeight = plane.srcHeight;
    c.dstX = plane.dstX;
    c.dstY = plane.dstY;
    c.dstWidth = plane.dstWidth;
    c.dstHeight = plane.dstHeight;
    if (!modeset) {
        primary.flags.surfaceChanged = NV_TRUE;
        primary.flags.srcXYChanged = NV_TRUE;
        primary.flags.srcWHChanged = NV_TRUE;
        primary.flags.dstXYChanged = NV_TRUE;
        primary.flags.dstWHChanged = NV_TRUE;
        return true;
    }
    // A modeset reloads color state without replaying the old flip's synchronization.
    c.inputTf = plane.inputTf;
    c.inputColorSpace = plane.inputColorSpace;
    c.inputColorRange = plane.inputColorRange;
    if (head.layer(idx).swapRB) {
        c.matrixOverrides.fmtCtm =
            makeSwapRbCscMatrix(cached && cached->pixelFormat == NVRM_DISPLAY_FMT_X2B10G10R10_XR);
        c.matrixOverrides.enabled.fmtCtm = NV_TRUE;
    }
    if (head.ilutEnabled) {
        c.ilut.enabled = NV_TRUE;
        c.ilut.lutSurface = head.ilutSurf[head.ilutSlot];
        c.ilut.vssSegments = head.ilutVssSegments;
        c.ilut.lutEntries = head.ilutEntries;
    }
    return true;
}

bool nvkmsArmPrimaryFlip(NVRMOpenAdapter *adapter,
                         uint32_t headIndex,
                         struct NvKmsKapiDevice *dev,
                         NvKmsKapiHeadRequestedConfig &hc) {
    auto &head = adapter->heads[headIndex];
    const auto &primary = hc.layerRequestedConfig[NVKMS_KAPI_LAYER_PRIMARY_IDX];
    if (!adapter->flipEventsEnabled ||
        (!primary.flags.surfaceChanged && !nvkmsConfigurePrimary(head, hc, false)) ||
        !primary.config.surface ||
        !armNvkmsFlip(dev, headIndex)) {
        return false;
    }
    __atomic_add_fetch(&head.flip.attempt, 1ULL, __ATOMIC_RELEASE);
    return true;
}

static uint64_t cursorLatchNs(const NVRMHeadDisplayState &head) {
    static constexpr uint64_t kMinLatchNs = 50ULL * NSEC_PER_MSEC;
    static constexpr uint64_t kMilliHzPerHz = 1000ULL;
    const auto &t = head.committed().activeMode.timings;
    if (!t.refreshRate || !t.vTotal) {
        return UINT64_MAX;
    }
    uint64_t period = (NSEC_PER_SEC * kMilliHzPerHz + t.refreshRate - 1U) / t.refreshRate;
    if (head.committed().vrrEnabled || head.vrrRequested()) {
        // Requested blanking does not bound the hardware's VRR stretch.
        if (!head.vrrMinHz) {
            return UINT64_MAX;
        }
        period += (period * head.vrrMaxStretch() + t.vTotal - 1U) / t.vTotal;
        const uint64_t longest = (NSEC_PER_SEC + head.vrrMinHz - 1U) / head.vrrMinHz;
        if (longest > period) {
            period = longest;
        }
    }
    return 2U * period > kMinLatchNs ? 2U * period : kMinLatchNs;
}

IOReturn nvkmsCommitAuxLocked(NVRMOpenAdapter *adapter,
                              uint32_t headIndex,
                              struct NvKmsKapiDevice *dev,
                              bool allowFlip) {
    auto &head = adapter->heads[headIndex];
    if (!head.hasPendingUpdates() || !head.hasActiveSink()) {
        return kIOReturnSuccess;
    }
    auto &scratch = *adapter->displayFlipScratch;
    memset(&scratch, 0, sizeof(scratch));
    scratch.cfg.headsMask = 1U << headIndex;
    auto &hc = scratch.cfg.headRequestedConfig[headIndex];
    hc.modeSetConfig.bActive = NV_TRUE;
    hc.modeSetConfig.numDisplays = 1;
    hc.modeSetConfig.displays[0] = head.committed().activeDisplay;
    hc.modeSetConfig.mode = head.committed().activeMode;
    head.configureVrr(hc);
    hc.modeSetConfig.olutFpNormScale = NVKMS_OLUT_FP_NORM_SCALE_DEFAULT;
    hc.modeSetConfig.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
    head.configureAux(hc, false);
    const auto &cc = hc.cursorRequestedConfig;
    const bool colorOrVrr = hc.flags.olutChanged || hc.flags.vrrEnabledChanged;
    if (head.flip.busy() && (colorOrVrr || cc.flags.surfaceChanged || head.cursorImageChanged())) {
        return kIOReturnSuccess;
    }
    const bool needsFlip = colorOrVrr || (cc.flags.surfaceChanged && !head.canUpdateCoreCursor(monotonicNowNs()));
    if (needsFlip && !allowFlip) {
        return kIOReturnSuccess;
    }
    if (needsFlip && !nvkmsArmPrimaryFlip(adapter, headIndex, dev, hc)) {
        return kIOReturnNotReady;
    }
    if (needsFlip || cc.flags.surfaceChanged || (cc.surface && cc.flags.dstXYChanged)) {
        if (!adapter->nvkmsKapiTable.applyModeSetConfig(dev, &scratch.cfg, &scratch.reply, NV_TRUE) ||
            scratch.reply.flipResult != NV_KMS_FLIP_RESULT_SUCCESS) {
            return kIOReturnIOError;
        }
        if (needsFlip) {
            head.acceptPresentation(hc);
            head.flip.accept(1U << NVKMS_KAPI_LAYER_PRIMARY_IDX);
        }
    }
    const uint64_t hold = !needsFlip && cc.flags.surfaceChanged ? cursorLatchNs(head) : UINT64_MAX;
    head.acceptCursor(hc, hold == UINT64_MAX ? hold : monotonicNowNs() + hold, needsFlip);
    return kIOReturnSuccess;
}

static bool validateFlipLayers(const NVRMOpenAdapter &adapter,
                               const NVRMDisplayFlipRequestEx &req,
                               const NVRMHeadDisplayState &head,
                               uint32_t &changedLayers) {
    const uint32_t maxLayers = (adapter.nvkmsResInfo != nullptr && adapter.nvkmsResInfo->numLayers[req.headIndex] > 0U)
                                   ? adapter.nvkmsResInfo->numLayers[req.headIndex]
                                   : 1U;

    for (uint32_t i = 0; i < req.layerCount; ++i) {
        const NVRMDisplayLayerFlip &layer = req.layers[i];
        const uint32_t idx = layer.layerIndex;
        if (idx >= maxLayers ||
            idx >= NVKMS_KAPI_LAYER_MAX ||
            idx >= NVRM_DISPLAY_MAX_FLIP_LAYERS ||
            (changedLayers & (1U << idx)) != 0U ||
            (layer.enabled && (!layer.surface || !layer.surface->surf)) ||
            (!layer.enabled && idx == NVKMS_KAPI_LAYER_PRIMARY_IDX)) {
            return false;
        }
        changedLayers |= 1U << idx;
    }

    if (!(changedLayers & (1U << NVKMS_KAPI_LAYER_PRIMARY_IDX))) {
        const auto &primary = head.layer(NVKMS_KAPI_LAYER_PRIMARY_IDX);
        if ((req.layerCount && !primary.surface) || (req.hasPreLut && req.preLut.enabled && primary.fp16)) {
            return false;
        }
    }
    return true;
}

IOReturn nvkmsDisplayFlipEx(NVRMOpenAdapter *adapter, const NVRMDisplayFlipRequestEx *req) {
    if (adapter == nullptr ||
        req == nullptr ||
        req->headIndex >= NVKMS_KAPI_MAX_HEADS ||
        req->layerCount > NVRM_DISPLAY_MAX_FLIP_LAYERS) {
        return kIOReturnBadArgument;
    }
    const bool hasColorUpdate = (req->hasCscMatrix != 0U || req->hasPreLut != 0U || req->hasPostLut != 0U);
    if (req->layerCount == 0U && !hasColorUpdate) {
        return kIOReturnBadArgument;
    }
    if (req->headIndex >= adapter->numHwHeads ||
        adapter->displayFlipScratch == nullptr ||
        adapter->displayFlipLock == nullptr ||
        __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }
    const struct NvKmsKapiFunctionsTable &kapi = adapter->nvkmsKapiTable;

    NVNvkmsDeviceRef nvkmsDev(adapter);
    struct NvKmsKapiDevice *dev = nvkmsDev.get();
    if (dev == nullptr) {
        return kIOReturnNotReady;
    }

    NVRMDisplaySurfaceHandle *dropCached[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    uint64_t flipSeq = 0ULL;

    IOLockLock(adapter->displayFlipLock);
    auto &head = adapter->heads[req->headIndex];
    uint32_t changedLayers = 0;
    const auto validate = [&]() -> IOReturn {
        if (!__atomic_load_n(&adapter->nvkmsKapiReady, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE) ||
            !adapter->flipEventsEnabled ||
            !head.hasActiveSink() ||
            (req->commit && head.readerOwner && req->readerOwner != head.readerOwner) ||
            (req->hasPostLut && !(head.activeLayers() & (1U << NVKMS_KAPI_LAYER_PRIMARY_IDX))))
            return kIOReturnNotReady;
        if (head.clearing || (req->commit && head.flip.busy()))
            return kIOReturnBusy;
        changedLayers = 0;
        return validateFlipLayers(*adapter, *req, head, changedLayers) ? kIOReturnSuccess : kIOReturnUnsupported;
    };
    auto status = validate();
    // A resource cache can retain the imported memory through sleep and share it across heads.
    for (uint32_t i = 0; status == kIOReturnSuccess && i < req->layerCount; ++i) {
        const auto &layer = req->layers[i];
        auto *handle = layer.surface;
        if (!layer.enabled || handle->generation == adapter->surfaceGeneration)
            continue;
        IOLockUnlock(adapter->displayFlipLock);
        auto *view = createDisplayView(kapi, dev, *handle, translatePixelFormat(handle->pixelFormat, nullptr, nullptr));
        IOLockLock(adapter->displayFlipLock);
        if (view && handle->generation != adapter->surfaceGeneration) {
            auto *prior = handle->surf;
            handle->surf = view;
            handle->generation = adapter->surfaceGeneration;
            view = prior;
        }
        if (view) {
            IOLockUnlock(adapter->displayFlipLock);
            kapi.destroySurface(dev, view);
            IOLockLock(adapter->displayFlipLock);
        }
        status = handle->generation == adapter->surfaceGeneration ? validate() : kIOReturnNoResources;
    }
    const bool output = req->commit && req->hasPostLut && req->postLut.enabled;
    const bool input = req->commit && req->hasPreLut && req->preLut.enabled;
    if (status == kIOReturnSuccess && (output || input)) {
        // Preparation can drop the flip gate. Recheck the owner, active primary and pending work.
        status = nvkmsPrepareLutsLocked(adapter, dev, req->headIndex, output, input, nullptr) ? validate()
                                                                                              : kIOReturnNoResources;
    }
    if (status != kIOReturnSuccess) {
        IOLockUnlock(adapter->displayFlipLock);
        return status;
    }

    const NVRMDisplaySurfaceHandle *fastSurf = nullptr;
    bool fastTearing = false;
    if (!hasColorUpdate &&
        !head.hasPendingUpdates() &&
        req->layerCount == 1U &&
        req->layers[0].layerIndex == NVKMS_KAPI_LAYER_PRIMARY_IDX &&
        req->layers[0].enabled &&
        (head.activeLayers() & ~(1U << NVKMS_KAPI_LAYER_PRIMARY_IDX)) == 0U &&
        req->layers[0].blendMode == NVRM_DISPLAY_BLEND_OPAQUE &&
        req->layers[0].srcX == 0U &&
        req->layers[0].srcY == 0U &&
        req->layers[0].dstX == 0 &&
        req->layers[0].dstY == 0) {
        const auto *surf = req->layers[0].surface;
        const uint32_t scanW = head.committed().activeScanoutWidth;
        const uint32_t scanH = head.committed().activeScanoutHeight;
        const uint32_t srcW = req->layers[0].srcWidth ? req->layers[0].srcWidth : surf->width;
        const uint32_t srcH = req->layers[0].srcHeight ? req->layers[0].srcHeight : surf->height;
        const uint32_t dstW = req->layers[0].dstWidth ? req->layers[0].dstWidth : scanW;
        const uint32_t dstH = req->layers[0].dstHeight ? req->layers[0].dstHeight : scanH;
        const auto &primary = head.layer(NVKMS_KAPI_LAYER_PRIMARY_IDX);
        if (surf->pitch != 0U &&
            surf->isFp16 == primary.fp16 &&
            surf->swapRB == primary.swapRB &&
            srcW == scanW &&
            srcH == scanH &&
            dstW == scanW &&
            dstH == scanH) {
            fastSurf = surf;
            fastTearing = req->layers[0].tearing != 0U;
        }
    }
    if (!req->commit &&
        fastSurf &&
        head.matchesValidatedPrimary(fastSurf->width,
                                     fastSurf->height,
                                     fastSurf->pitch,
                                     fastSurf->pixelFormat,
                                     fastSurf->blockLinear,
                                     fastSurf->log2GobsPerBlockY,
                                     fastTearing,
                                     fastSurf->isFp16)) {
        IOLockUnlock(adapter->displayFlipLock);
        return kIOReturnSuccess;
    }

    NVRMDisplayFlipScratch *scratch = adapter->displayFlipScratch;
    memset(scratch, 0, sizeof(*scratch));
    scratch->cfg.headsMask = (1U << req->headIndex);

    struct NvKmsKapiHeadRequestedConfig &hc = scratch->cfg.headRequestedConfig[req->headIndex];
    hc.modeSetConfig.bActive = NV_TRUE;
    hc.modeSetConfig.numDisplays = 1;
    hc.modeSetConfig.displays[0] = head.committed().activeDisplay;
    hc.modeSetConfig.mode = head.committed().activeMode;
    head.configureVrr(hc);
    hc.modeSetConfig.olutFpNormScale = NVKMS_OLUT_FP_NORM_SCALE_DEFAULT;
    if (req->hasPostLut) {
        hc.flags.olutFpNormScaleChanged = NV_TRUE;
    }

    if (req->commit && req->hasPostLut) {
        auto &olut = hc.modeSetConfig.olut;
        if (!nvkmsUploadLutSurface(
                adapter, req->headIndex, true, req->postLut, &olut.lutSurface, &olut.vssSegments, &olut.lutEntries)) {
            IOLockUnlock(adapter->displayFlipLock);
            return kIOReturnIOError;
        }
        olut.enabled = req->postLut.enabled && olut.lutSurface ? NV_TRUE : NV_FALSE;
        hc.flags.olutChanged = NV_TRUE;
    }

    bool nextCscActive[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    bool nextFmtSwapActive[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    bool nextWasFp16[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
        nextCscActive[i] = head.layer(i).cscActive;
        nextFmtSwapActive[i] = head.layer(i).swapRB;
        nextWasFp16[i] = head.layer(i).fp16;
    }

    for (uint32_t i = 0; i < req->layerCount; ++i) {
        const NVRMDisplayLayerFlip &in = req->layers[i];
        const uint32_t lIdx = in.layerIndex;
        struct NvKmsKapiLayerRequestedConfig &lc = hc.layerRequestedConfig[lIdx];
        if (!in.enabled) {
            lc.config.surface = nullptr;
            lc.flags.surfaceChanged = NV_TRUE;
            applyLayerFmtAndCsc(
                lc, head, lIdx, nullptr, false, false, nullptr, &nextCscActive[lIdx], &nextFmtSwapActive[lIdx]);
            continue;
        }

        NVRMDisplaySurfaceHandle *surf = in.surface;
        lc.config.surface = surf->surf;
        lc.config.compParams.compMode = in.blendMode == NVRM_DISPLAY_BLEND_PREMULT_ALPHA
                                            ? NVKMS_COMPOSITION_BLENDING_MODE_PREMULT_ALPHA
                                            : NVKMS_COMPOSITION_BLENDING_MODE_OPAQUE;
        lc.config.minPresentInterval = in.minPresentInterval;
        lc.config.tearing = in.tearing ? NV_TRUE : NV_FALSE;
        lc.config.srcX = in.srcX;
        lc.config.srcY = in.srcY;
        lc.config.srcWidth = (in.srcWidth != 0U) ? in.srcWidth : static_cast<NvU16>(surf->width);
        lc.config.srcHeight = (in.srcHeight != 0U) ? in.srcHeight : static_cast<NvU16>(surf->height);
        lc.config.dstX = in.dstX;
        lc.config.dstY = in.dstY;
        lc.config.dstWidth =
            (in.dstWidth != 0U) ? in.dstWidth : static_cast<NvU16>(head.committed().activeScanoutWidth);
        lc.config.dstHeight =
            (in.dstHeight != 0U) ? in.dstHeight : static_cast<NvU16>(head.committed().activeScanoutHeight);

        lc.flags.surfaceChanged = NV_TRUE;
        lc.flags.srcXYChanged = NV_TRUE;
        lc.flags.srcWHChanged = NV_TRUE;
        lc.flags.dstXYChanged = NV_TRUE;
        lc.flags.dstWHChanged = NV_TRUE;

        const bool applyCsc = (lIdx == NVKMS_KAPI_LAYER_PRIMARY_IDX && req->hasCscMatrix != 0U);
        applyLayerFmtAndCsc(lc,
                            head,
                            lIdx,
                            surf,
                            surf->swapRB,
                            applyCsc,
                            &req->cscMatrix,
                            &nextCscActive[lIdx],
                            &nextFmtSwapActive[lIdx]);

        if (surf->isFp16) {
            // FP16 surfaces require linear input transfer and no ILUT per NVKMS validation rules.
            lc.config.inputTf = NVKMS_INPUT_TF_LINEAR;
            lc.config.inputColorSpace = NVKMS_INPUT_COLOR_SPACE_SCRGB;
            lc.config.ilut.enabled = NV_FALSE;
            lc.config.ilut.lutSurface = nullptr;
            lc.flags.inputTfChanged = NV_TRUE;
            lc.flags.inputColorSpaceChanged = NV_TRUE;
            lc.flags.ilutChanged = NV_TRUE;
            nextWasFp16[lIdx] = true;
        } else if (head.layer(lIdx).fp16) {
            lc.config.inputTf = NVKMS_INPUT_TF_LINEAR;
            lc.flags.inputTfChanged = NV_TRUE;
            lc.config.inputColorSpace = NVKMS_INPUT_COLOR_SPACE_NONE;
            lc.flags.inputColorSpaceChanged = NV_TRUE;
            nextWasFp16[lIdx] = false;
        }
    }

    bool primaryColorOnlyUpdated = false;
    if (!(changedLayers & (1U << NVKMS_KAPI_LAYER_PRIMARY_IDX)) &&
        (req->hasCscMatrix || req->hasPreLut || req->hasPostLut || hc.flags.vrrEnabledChanged)) {
        const uint32_t pIdx = NVKMS_KAPI_LAYER_PRIMARY_IDX;
        if (!nvkmsConfigurePrimary(head, hc, false)) {
            IOLockUnlock(adapter->displayFlipLock);
            return kIOReturnNotReady;
        }
        changedLayers |= 1U << pIdx;
        if (req->hasCscMatrix || req->hasPreLut) {
            auto &lc = hc.layerRequestedConfig[pIdx];
            auto *cachedPrimary = head.layer(pIdx).surface;
            const bool wantSwapRB = (cachedPrimary != nullptr)
                                        ? (head.layer(pIdx).swapRB || cachedPrimary->swapRB)
                                        : (head.layer(pIdx).swapRB || head.committed().scanoutDepth == 1U);
            applyLayerFmtAndCsc(lc,
                                head,
                                pIdx,
                                cachedPrimary,
                                wantSwapRB,
                                req->hasCscMatrix != 0U,
                                &req->cscMatrix,
                                &nextCscActive[pIdx],
                                &nextFmtSwapActive[pIdx]);

            primaryColorOnlyUpdated = true;
        }
    }

    if (req->hasPreLut && !nextWasFp16[NVKMS_KAPI_LAYER_PRIMARY_IDX] && (req->commit || !req->preLut.enabled)) {
        auto &primary = hc.layerRequestedConfig[NVKMS_KAPI_LAYER_PRIMARY_IDX];
        auto &ilut = primary.config.ilut;
        if (req->preLut.enabled &&
            !nvkmsUploadLutSurface(
                adapter, req->headIndex, false, req->preLut, &ilut.lutSurface, &ilut.vssSegments, &ilut.lutEntries)) {
            IOLockUnlock(adapter->displayFlipLock);
            return kIOReturnIOError;
        }
        ilut.enabled = req->preLut.enabled;
        primary.flags.ilutChanged = NV_TRUE;
    }

    // NVKMS signals the displaced layer, including disable. First activation has no previous reader.
    const uint32_t expected = changedLayers & head.activeLayers();
    const bool carryAux = (expected & (1U << NVKMS_KAPI_LAYER_PRIMARY_IDX)) && head.hasPendingAux();
    if (carryAux) {
        head.configureAux(hc, false);
    }
    if (req->commit && expected != 0U) {
        if (!armNvkmsFlip(dev, req->headIndex)) {
            IOLockUnlock(adapter->displayFlipLock);
            return kIOReturnNotReady;
        }
        __atomic_add_fetch(&head.flip.attempt, 1ULL, __ATOMIC_RELEASE);
    }
    const NvBool ok = kapi.applyModeSetConfig(dev, &scratch->cfg, &scratch->reply, req->commit ? NV_TRUE : NV_FALSE);
    if (!ok || scratch->reply.flipResult != NV_KMS_FLIP_RESULT_SUCCESS) {
        IOLockUnlock(adapter->displayFlipLock);
        return kIOReturnIOError;
    }
    if (req->commit) {
        head.acceptPresentation(hc, req->hasPostLut);
        if (carryAux) {
            head.acceptCursor(hc);
        }
        flipSeq = head.flip.accept(expected);
        // A native pipe may terminate while the head is still reading its prepared resources.
        if (req->readerOwner && !head.readerOwner && req->layerCount) {
            head.readerOwner = static_cast<OSObject *>(req->readerOwner);
            head.readerOwner->retain();
        }
        if (primaryColorOnlyUpdated) {
            const uint32_t pIdx = NVKMS_KAPI_LAYER_PRIMARY_IDX;
            head.acceptLayerColor(
                pIdx, nextCscActive[pIdx], hc.layerRequestedConfig[pIdx].config.csc, nextFmtSwapActive[pIdx]);
        }
        for (uint32_t i = 0; i < req->layerCount; ++i) {
            const auto &layer = req->layers[i];
            const uint32_t lIdx = layer.layerIndex;
            head.acceptLayerColor(
                lIdx, nextCscActive[lIdx], hc.layerRequestedConfig[lIdx].config.csc, nextFmtSwapActive[lIdx]);
            auto *nextSurf = layer.enabled ? layer.surface : nullptr;
            if (nextSurf != nullptr) {
                nvkmsDisplaySurfaceRetain(nextSurf);
            }
            dropCached[lIdx] = head.replaceLayer(lIdx, nextSurf, nextWasFp16[lIdx]);
        }
    }
    if (fastSurf && !head.vrrPending() && (head.activeLayers() & ~(1U << NVKMS_KAPI_LAYER_PRIMARY_IDX)) == 0U) {
        head.recordValidatedPrimary(fastSurf->width,
                                    fastSurf->height,
                                    fastSurf->pitch,
                                    fastSurf->pixelFormat,
                                    fastSurf->blockLinear,
                                    fastSurf->log2GobsPerBlockY,
                                    fastTearing,
                                    fastSurf->isFp16);
    }
    IOLockUnlock(adapter->displayFlipLock);
    nvkmsDev.release();

    for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
        if (dropCached[i] != nullptr) {
            nvkmsDisplaySurfaceDestroy(adapter, dropCached[i]);
        }
    }

    if (req->outFlipSeq != nullptr) {
        *req->outFlipSeq = flipSeq;
    }
    return kIOReturnSuccess;
}

}

extern "C" NVRM_EXPORT IOReturn nvrm_kpi_import_phys_memory_owned(NVRMOpenAdapter *adapter,
                                                                  uint64_t *pagePhysAddrs,
                                                                  uint32_t pageCount,
                                                                  uint32_t flags,
                                                                  NVRMMemoryHandle **outHandle) {
    return NVRMOpenRegistry::rmMemoryImportPhysInternal(adapter, pagePhysAddrs, pageCount, true, flags, outHandle);
}

extern "C" NVRM_EXPORT IOReturn nvrm_kpi_import_wired_memory(NVRMOpenAdapter *adapter,
                                                             uint64_t *pages,
                                                             uint32_t pageCount,
                                                             uint32_t flags,
                                                             void *wire,
                                                             void (*releaseWire)(void *),
                                                             NVRMMemoryHandle **outHandle) {
    if (!wire || !releaseWire) {
        if (pages && pageCount)
            IOFree(pages, sizeof(*pages) * pageCount);
        return kIOReturnBadArgument;
    }
    const auto result = nvrm_kpi_import_phys_memory_owned(adapter, pages, pageCount, flags, outHandle);
    if (result == kIOReturnSuccess) {
        (*outHandle)->wire = wire;
        (*outHandle)->releaseWire = releaseWire;
    }
    return result;
}

extern "C" NVRM_EXPORT IOReturn nvrm_kpi_import_dma_memory(NVRMOpenAdapter *adapter,
                                                           IODMACommand *dma,
                                                           uint64_t *pages,
                                                           uint32_t pageCount,
                                                           uint32_t flags,
                                                           NVRMMemoryHandle **outHandle) {
    if (!dma || !dma->getMemoryDescriptor())
        return kIOReturnBadArgument;
    const auto result =
        NVRMOpenRegistry::rmMemoryImportPhysInternal(adapter, pages, pageCount, false, flags, outHandle);
    if (result == kIOReturnSuccess)
        (*outHandle)->dma = dma;
    return result;
}

extern "C" NVRM_EXPORT bool nvrm_kpi_has_gpu_mappings(const NVRMOpenAdapter *adapter, const NVRMMemoryHandle *memory) {
    return adapter &&
           memory &&
           __atomic_load_n(&memory->mappings, __ATOMIC_ACQUIRE) != 0 &&
           __atomic_load_n(&adapter->rmClient, __ATOMIC_ACQUIRE) != 0;
}

extern "C" NVRM_EXPORT IOReturn nvrm_kpi_query_mapping_kind(
    NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace, uint64_t gpuVa, uint64_t length, uint32_t *outKind) {
    if (!adapter || !vaspace || !gpuVa || !length || !outKind || gpuVa > UINT64_MAX - length)
        return kIOReturnBadArgument;
    if (!adapter->rmClientReady || !vaspace->hVASpace)
        return kIOReturnNotReady;
    using Query = NV0080_CTRL_DMA_GET_PTE_INFO_PARAMS;
    auto *query = static_cast<Query *>(IOMalloc(sizeof(Query)));
    if (!query)
        return kIOReturnNoMemory;

    // One descriptor supplies the kind. Region eligibility was checked at device probe.
    const uint64_t last = gpuVa + length - 1;
    uint64_t firstPage = 0;
    uint32_t kind = 0;
    bool verified = false;
    const uint64_t boundaries[] {gpuVa, last};
    for (const uint64_t cursor : boundaries) {
        memset(query, 0, sizeof(*query));
        query->gpuAddr = cursor;
        query->subDeviceId = adapter->rmSubDeviceInstance;
        query->skipVASpaceInit = NV_TRUE;
        query->hVASpace = vaspace->hVASpace;
        if (NVRMOpenRegistry::rmControl(
                adapter->rmClient, adapter->rmDevice, NV0080_CTRL_CMD_DMA_GET_PTE_INFO, query, sizeof(*query)) != NV_OK)
            break;
        const NV0080_CTRL_DMA_PTE_INFO_PTE_BLOCK *leaf = nullptr;
        for (const auto &block : query->pteBlocks) {
            if (!FLD_TEST_DRF(0080_CTRL, _DMA_PTE_INFO, _PARAMS_FLAGS_VALID, _TRUE, block.pteFlags))
                continue;
            if (leaf ||
                !FLD_TEST_DRF(0080_CTRL, _DMA_PTE_INFO, _PARAMS_FLAGS_APERTURE, _VIDEO_MEMORY, block.pteFlags)) {
                leaf = nullptr;
                break;
            }
            leaf = &block;
        }
        if (!leaf || leaf->kind == NV_MMU_PTE_KIND_INVALID || (cursor != gpuVa && leaf->kind != kind))
            break;
        const uint64_t page = leaf->pageSize;
        if (page != PAGE_SIZE &&
            page != NV_VASPACE_BIG_PAGE_SIZE_64K &&
            page != NV_VASPACE_BIG_PAGE_SIZE_128K &&
            page != NVRMOpenRegistry::kHugePageSizeBytes)
            break;
        if (((gpuVa | length) & (page - 1)) || (firstPage && page != firstPage))
            break;
        kind = leaf->kind;
        if (firstPage || length == page) {
            verified = true;
            break;
        }
        firstPage = page;
    }
    IOFree(query, sizeof(*query));
    if (!verified)
        return kIOReturnIOError;
    *outKind = kind;
    return kIOReturnSuccess;
}
