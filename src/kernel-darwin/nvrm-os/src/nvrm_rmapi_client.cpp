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
#include "NVRMOpen/NVHdrPqLut.hpp"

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
#include <class/cl0080.h>
#include <class/cl2080.h>
#include <class/cl402c.h>
#include <class/cl50a0.h>
#include <class/cl9010.h>
#include <class/cl90f1.h>
#include <class/cla06c.h>
#include <class/clb0b5sw.h>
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
#include <ctrl/ctrl0000/ctrl0000unix.h>
#include <ctrl/ctrl0073/ctrl0073specific.h>
#include <ctrl/ctrl0073/ctrl0073dp.h>
#include <ctrl/ctrl0080/ctrl0080fb.h>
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

struct NVRMVaReservation {
    uint64_t base;
    uint64_t length;
    NvHandle hVirtual;
    NvHandle hMapped;
};

static constexpr uint32_t kVaReservationCount = 8;

struct NVRMVASpaceHandle {
    volatile SInt32 refCount;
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
    struct NvKmsKapiMemory *mem;
    struct NvKmsKapiSurface *surf;
    NVRMMemoryHandle *backingRmMem;
    uint32_t width;
    uint32_t height;
    uint32_t pixelFormat;
    bool swapRB;
    bool isFp16;
    volatile SInt32 refCount;
};

struct NVRMMemoryHandle {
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
    bool cpuMapped;
    bool uncachedImport;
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
    NvHandle hEngineObjs[4];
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
static constexpr uint64_t kExtendedBaseAlign = 1ULL << 29;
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

static void rmUnmapMem(NvHandle hClient, NvHandle hDevice, NvHandle hMemory, void *linearAddr, NvU32 flags) {
    if (hClient == 0 || hMemory == 0 || linearAddr == nullptr) {
        return;
    }
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV04_UNMAP_MEMORY;
    ops.params.unmapMemory.hClient = hClient;
    ops.params.unmapMemory.hDevice = hDevice;
    ops.params.unmapMemory.hMemory = hMemory;
    ops.params.unmapMemory.pLinearAddress = NV_PTR_TO_NvP64(linearAddr);
    ops.params.unmapMemory.flags = flags;
    rm_kernel_rmapi_op(nullptr, &ops);
}

static NV_STATUS rmMapMemDma(NvHandle hClient,
                             NvHandle hDevice,
                             NvHandle hDma,
                             NvHandle hMemory,
                             NvU64 offset,
                             NvU64 length,
                             NvU32 flags,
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
    ops.params.mapMemoryDma.dmaOffset = (inOutDmaOffset != nullptr) ? *inOutDmaOffset : 0;
    rm_kernel_rmapi_op(nullptr, &ops);
    if (ops.params.mapMemoryDma.status == NV_OK && inOutDmaOffset != nullptr) {
        *inOutDmaOffset = ops.params.mapMemoryDma.dmaOffset;
    }
    return ops.params.mapMemoryDma.status;
}

static NV_STATUS rmUnmapMemDma(
    NvHandle hClient, NvHandle hDevice, NvHandle hDma, NvHandle hMemory, NvU32 flags, NvU64 dmaOffset) {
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
    ops.params.unmapMemoryDma.status = NV_ERR_GENERIC;
    rm_kernel_rmapi_op(nullptr, &ops);
    return ops.params.unmapMemoryDma.status;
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
    if (!adapter || !adapter->rmTelemetryLock || !reserved || !total || !available) {
        return false;
    }
    NVScopedLock guard(adapter->rmTelemetryLock);
    *reserved = __atomic_load_n(&adapter->bar1WcAllocatedBytes, __ATOMIC_ACQUIRE);
    if (largest &&
        gDebugLogging &&
        adapter->rmClientReady &&
        adapter->bar1DynamicBytes &&
        !__atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        uint64_t freeBytes = 0, extent = 0;
        if (queryDynamicBar1(adapter, freeBytes, extent) && extent <= freeBytes) {
            *largest = extent;
            *total = adapter->bar1DynamicBytes;
            *available = freeBytes;
            return true;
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
        uint32_t pwrMw = 0U;
        RUSD_AVG_POWER_USAGE avgPwr {};
        if (RUSD_READ_DATA(rusd, avgPowerUsage, &avgPwr) && avgPwr.info.averageGpuPower != 0U) {
            pwrMw = avgPwr.info.averageGpuPower;
        }
        if (pwrMw == 0U) {
            RUSD_INST_POWER_USAGE instPwr {};
            if (RUSD_READ_DATA(rusd, instPowerUsage, &instPwr) && instPwr.info.instGpuPower != 0U) {
                pwrMw = instPwr.info.instGpuPower;
            }
        }
        if (pwrMw == 0U) {
            RUSD_POWER_POLICY_STATUS polPwr {};
            if (RUSD_READ_DATA(rusd, powerPolicyStatus, &polPwr) && polPwr.info.tgpmW != 0U) {
                pwrMw = polPwr.info.tgpmW;
            }
        }
        uint32_t limMw = 0U;
        RUSD_POWER_LIMITS pwrLim {};
        if (RUSD_READ_DATA(rusd, powerLimitGpu, &pwrLim)) {
            limMw = (pwrLim.info.enforcedmW != 0U) ? pwrLim.info.enforcedmW : pwrLim.info.requestedmW;
        }
        if (pwrMw != 0U || limMw != 0U) {
            outTelemetry->avgPowerMilliW = pwrMw;
            outTelemetry->powerLimitMilliW = limMw;
            outTelemetry->validMask |= NVRM_TELEMETRY_VALID_POWER;
        }
    }
}

IOReturn rmQueryTelemetry(NVRMOpenAdapter *adapter, NVRMGpuTelemetry *outTelemetry, bool queryLive) {
    if (adapter == nullptr || outTelemetry == nullptr) {
        return kIOReturnBadArgument;
    }
    memset(outTelemetry, 0, sizeof(*outTelemetry));
    if (!__atomic_load_n(&adapter->rmClientReady, __ATOMIC_ACQUIRE) ||
        adapter->rmSubDevice == 0 ||
        __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }

    if (!queryLive) {
        // Lock-free fast path reads only event-driven non-polling RUSD fields.
        auto *rusd = static_cast<NV00DE_SHARED_DATA *>(__atomic_load_n(&adapter->rmRusdMap, __ATOMIC_ACQUIRE));
        readRusdNonPolling(rusd, outTelemetry);
        return kIOReturnSuccess;
    }

    if (adapter->rmTelemetryLock == nullptr) {
        return kIOReturnNotReady;
    }

    IOLockLock(adapter->rmTelemetryLock);
    if (!__atomic_load_n(&adapter->rmClientReady, __ATOMIC_ACQUIRE) ||
        adapter->rmSubDevice == 0 ||
        __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        IOLockUnlock(adapter->rmTelemetryLock);
        return kIOReturnNotReady;
    }

    auto *rusd = static_cast<NV00DE_SHARED_DATA *>(__atomic_load_n(&adapter->rmRusdMap, __ATOMIC_ACQUIRE));
    const uint64_t nowNs = monotonicNowNs();
    // Coalesce back-to-back statistics reads within 100 ms to avoid duplicate on-demand RPCs.
    if (adapter->rmLiveTelemetryNs != 0 &&
        nowNs >= adapter->rmLiveTelemetryNs &&
        (nowNs - adapter->rmLiveTelemetryNs) < kLiveTelemetryCoalesceNs) {
        *outTelemetry = adapter->rmLiveTelemetryCache;
        readRusdNonPolling(rusd, outTelemetry);
        IOLockUnlock(adapter->rmTelemetryLock);
        return kIOReturnSuccess;
    }

    const NvHandle hClient = adapter->rmClient;
    const NvHandle hSubDevice = adapter->rmSubDevice;

    // Query live P-state, clocks, temperature, power, and utilization strictly on demand.
    {
        NV2080_CTRL_PERF_GET_CURRENT_PSTATE_PARAMS ps {};
        if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE, &ps, sizeof(ps)) == NV_OK) {
            outTelemetry->currentPstate = ps.currPstate;
            outTelemetry->validMask |= NVRM_TELEMETRY_VALID_PSTATE;
        }
    }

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
                    const uint32_t grPct = util->samples[bestIdx].gr.util / 100U;
                    const uint32_t fbPct = util->samples[bestIdx].fb.util / 100U;
                    outTelemetry->gpuUtilPct = (grPct <= 100U) ? grPct : 100U;
                    outTelemetry->memUtilPct = (fbPct <= 100U) ? fbPct : 100U;
                    outTelemetry->validMask |= NVRM_TELEMETRY_VALID_UTIL;
                }
            }
            IOFree(util, sizeof(NV2080_CTRL_PERF_GET_GPUMON_PERFMON_UTIL_SAMPLES_V2_PARAMS));
        }
    }

    // Pulse RUSD strictly on demand for missing clock/power domains, then immediately clear back to 0 so idle stays
    // poll-free.
    if (adapter->rmRusd != 0 && rusd != nullptr && !adapter->rusdPollUnsupported) {
        uint64_t wantMask = 0ULL;
        if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_CLOCKS) == 0) {
            wantMask |= NV00DE_RUSD_POLL_CLOCK;
        }
        if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_POWER) == 0) {
            wantMask |= NV00DE_RUSD_POLL_POWER;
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
                NV00DE_CTRL_REQUEST_DATA_POLL_PARAMS pollOff {};
                pollOff.polledDataMask = 0ULL;
                (void)rmControl(hClient, adapter->rmRusd, NV00DE_CTRL_CMD_REQUEST_DATA_POLL, &pollOff, sizeof(pollOff));
            }
        }
    }

    readRusdNonPolling(rusd, outTelemetry);
    adapter->rmLiveTelemetryCache = *outTelemetry;
    adapter->rmLiveTelemetryNs = monotonicNowNs();
    IOLockUnlock(adapter->rmTelemetryLock);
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
        if (imp->ownsPages && imp->physPages != nullptr && imp->pageCount > 0) {
            IOFree(imp->physPages, sizeof(uint64_t) * imp->pageCount);
        }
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

static constexpr uint64_t kOfflineRangeBytes = 65536ULL;

void rmSetUploadBudget(NVRMOpenAdapter *adapter) {
    if (!adapter->rmClientReady || __atomic_load_n(&adapter->bar1Readback, __ATOMIC_ACQUIRE)) {
        return;
    }
    auto &budget = adapter->info.bar1WcBudgetBytes;
    if (!adapter->bar1StaticBytes) {
        uint64_t available = 0, largest = 0;
        const uint64_t capacity = adapter->bar1DynamicBytes;
        if (!capacity || !queryDynamicBar1(adapter, available, largest) || largest > available) {
            budget = 0;
            return;
        }
        const uint64_t usable = available < capacity ? available : capacity;
        budget = (largest < usable ? largest : usable) & ~65535ULL;
    }
    // Even a system-memory GPFIFO can reference descriptors and shaders written through BAR1.
    if (budget) {
        NVRMMemoryHandle *page = nullptr;
        NVRMMemoryDesc desc {};
        if (rmMemoryAlloc(adapter, 65536u, NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_CPU_VISIBLE, &page, &desc) !=
            kIOReturnSuccess) {
            budget = 0;
            return;
        }
        __atomic_store_n(&adapter->bar1Readback, page, __ATOMIC_RELEASE);
    }
}

static bool bar1TransitionReserve(NVRMOpenAdapter *adapter, uint64_t &transition) {
    if (!adapter->displayFlipLock) {
        return false;
    }
    transition = 0;
    NVScopedLock lock(adapter->displayFlipLock);
    for (const auto &head : adapter->heads) {
        if (!head.scanoutRange) {
            continue;
        }
        const uint64_t pitch = (static_cast<uint64_t>(head.activeScanoutWidth) * 8u + 255u) & ~255ULL;
        if (!pitch || !head.activeScanoutHeight || head.activeScanoutHeight > (UINT64_MAX - 65535u) / pitch) {
            return false;
        }
        const uint64_t fp16 = (pitch * head.activeScanoutHeight + 65535u) & ~65535ULL;
        const uint64_t current = head.scanoutRange->getLength();
        const uint64_t required = fp16 > current ? fp16 : current;
        if (required > adapter->bar1DynamicBytes - transition) {
            return false;
        }
        transition += required;
    }
    return true;
}

static bool preservesDisplayCapacity(NVRMOpenAdapter *adapter) {
    // RM already accounts for the current frames and the candidate mapping. Reserve only their replacements.
    uint64_t transition = 0;
    if (!bar1TransitionReserve(adapter, transition)) {
        return false;
    }
    uint64_t available = 0, largest = 0;
    if (!queryDynamicBar1(adapter, available, largest) || largest > available) {
        return false;
    }
#ifdef DEBUG
    if (gDebugLogging &&
        __atomic_exchange_n(&adapter->bar1LastTransitionBytes, transition, __ATOMIC_RELAXED) != transition) {
        NVRM_DBG("BAR1 display reserve %llu KiB, largest free extent %llu KiB", transition >> 10, largest >> 10);
    }
#endif
    return largest >= transition;
}

static bool coversBar1Mapping(uint64_t base, uint64_t length, uint64_t address, uint64_t size) {
    return base != 0 &&
           length <= UINT64_MAX - base &&
           address >= base &&
           size != 0 &&
           size <= length &&
           address - base <= length - size;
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
                adapter->info.classes.clsNvdec = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kNvdecCandidates, sizeof(kNvdecCandidates) / sizeof(NvU32));
                adapter->info.classes.clsNvenc = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kNvencCandidates, sizeof(kNvencCandidates) / sizeof(NvU32));
            }
            IOFree(clsBuf, sizeof(NvU32) * clsQuery.numClasses);
        }
    }

    // Query live engine list and SMC/MIG state from GSP-RM across Turing through Blackwell.
    adapter->copyEngineCount = 0;
    adapter->asyncCopyEngineCount = 0;
    adapter->grEngineCount = 0;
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
                } else if (NV2080_ENGINE_TYPE_IS_GR(eng) && adapter->grEngineCount < kNVRMMaxGrEngines) {
                    adapter->grEngines[adapter->grEngineCount++] = eng;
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
    if (adapter->grEngineCount > 1U) {
        // Secondary GR engines require a MIG subscription when SMC mode is active; only expose when usable.
        auto *gpuInfoParams =
            static_cast<NV2080_CTRL_GPU_GET_INFO_V2_PARAMS *>(IOMallocZero(sizeof(NV2080_CTRL_GPU_GET_INFO_V2_PARAMS)));
        if (gpuInfoParams != nullptr) {
            gpuInfoParams->gpuInfoListSize = 1U;
            gpuInfoParams->gpuInfoList[0].index = NV2080_CTRL_GPU_INFO_INDEX_GPU_SMC_MODE;
            if (rmControl(
                    hClient, hSubDevice, NV2080_CTRL_CMD_GPU_GET_INFO_V2, gpuInfoParams, sizeof(*gpuInfoParams)) ==
                NV_OK) {
                const NvU32 smcMode = gpuInfoParams->gpuInfoList[0].data;
                if (smcMode == NV2080_CTRL_GPU_INFO_GPU_SMC_MODE_UNSUPPORTED ||
                    smcMode == NV2080_CTRL_GPU_INFO_GPU_SMC_MODE_DISABLED) {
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
    NVRM_DBG("BAR1 limits: valid=%u PCI=%llu KiB RM=%llu KiB heap=%llu KiB",
             limitsKnown ? 1U : 0U,
             adapter->info.bar1Length >> 10,
             rmBar1Bytes >> 10,
             heapBytes >> 10);
    __atomic_store_n(&adapter->bar1WcAllocatedBytes, 0ULL, __ATOMIC_RELEASE);

    // Probe hardware lossless compression backing store (CBC) via GSP-RM across Turing through Blackwell.
    adapter->info.compressionSupported = 0;
    NV0080_CTRL_FB_GET_COMPBIT_STORE_INFO_PARAMS cbcInfo {};
    if (rmControl(hClient, hDevice, NV0080_CTRL_CMD_FB_GET_COMPBIT_STORE_INFO, &cbcInfo, sizeof(cbcInfo)) == NV_OK &&
        cbcInfo.Size > 0 &&
        cbcInfo.MaxCompbitLine > 0) {
        adapter->info.compressionSupported = 1U;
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
    NV2080_CTRL_GR_GET_GPC_MASK_PARAMS gpcMaskParams {};
    if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_GR_GET_GPC_MASK, &gpcMaskParams, sizeof(gpcMaskParams)) ==
            NV_OK &&
        gpcMaskParams.gpcMask != 0) {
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

    // Allocate RUSD with polledDataMask=0 (zero background PMU polling); non-polling PMA VRAM stays live.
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

    const NvHandle hUsermode = rmAllocHandle(adapter);
    const NvU32 umClass = adapter->info.classes.clsUsermode;
    NV_HOPPER_USERMODE_A_PARAMS hopperUm {};
    hopperUm.bBar1Mapping = NV_TRUE;
    const bool usesHopperParams = (umClass >= HOPPER_USERMODE_A);
    void *umParamsPtr = usesHopperParams ? &hopperUm : nullptr;
    NvU32 umParamsSize = usesHopperParams ? sizeof(hopperUm) : 0;

    st = rmAllocObj(hClient, hSubDevice, hUsermode, umClass, umParamsPtr, umParamsSize);
    if (st != NV_OK && umClass != VOLTA_USERMODE_A) {
        st = rmAllocObj(hClient, hSubDevice, hUsermode, VOLTA_USERMODE_A, nullptr, 0);
    }
    if (st == NV_OK) {
        adapter->rmUsermode = hUsermode;
        void *umCpu = nullptr;
        if (rmMapMem(hClient, hSubDevice, hUsermode, 0, NVC361_NV_USERMODE__SIZE, &umCpu, 0) == NV_OK) {
            adapter->rmUsermodeMap = umCpu;
        } else {
            NVRM_LOG("rmClientInit: USERMODE BAR mapping failed");
        }
    } else {
        NVRM_LOG("rmClientInit: USERMODE alloc failed (0x%x)", st);
    }

    rmClientInitAuxObjects(adapter);

    adapter->rmLiveTelemetryNs = 0;
    adapter->pmumonClkUnsupported = false;
    adapter->gpumonUtilUnsupported = false;
    adapter->rusdPollUnsupported = false;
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
    if (adapter == nullptr) {
        return;
    }
    // Active channels are quiesced before RM releases their mappings.
    rmMemoryFree(adapter, __atomic_exchange_n(&adapter->bar1Readback, nullptr, __ATOMIC_ACQ_REL));
    __atomic_store_n(&adapter->rmClientReady, false, __ATOMIC_RELEASE);
    void *rusdMap = nullptr;
    if (adapter->rmTelemetryLock != nullptr) {
        IOLockLock(adapter->rmTelemetryLock);
        adapter->rmLiveTelemetryNs = 0;
        rusdMap = __atomic_exchange_n(&adapter->rmRusdMap, nullptr, __ATOMIC_ACQ_REL);
        IOLockUnlock(adapter->rmTelemetryLock);
    } else {
        rusdMap = __atomic_exchange_n(&adapter->rmRusdMap, nullptr, __ATOMIC_ACQ_REL);
    }
    const NvHandle hClient = adapter->rmClient;
    if (hClient == 0) {
        return;
    }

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
    if (adapter->rmUsermodeMap != nullptr) {
        rmUnmapMem(hClient, adapter->rmSubDevice, adapter->rmUsermode, adapter->rmUsermodeMap, 0);
        adapter->rmUsermodeMap = nullptr;
    }
    if (adapter->rmUsermode != 0) {
        rmFreeObj(hClient, adapter->rmSubDevice, adapter->rmUsermode);
        adapter->rmUsermode = 0;
    }
    if (adapter->rmDefaultVirtMem != 0) {
        rmFreeObj(hClient, adapter->rmDevice, adapter->rmDefaultVirtMem);
        adapter->rmDefaultVirtMem = 0;
    }
    if (adapter->rmSubDevice != 0) {
        rmFreeObj(hClient, adapter->rmDevice, adapter->rmSubDevice);
        adapter->rmSubDevice = 0;
    }
    if (adapter->rmDevice != 0) {
        rmFreeObj(hClient, hClient, adapter->rmDevice);
        adapter->rmDevice = 0;
    }
    rmFreeObj(hClient, hClient, hClient);
    adapter->rmClient = 0;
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

static bool reserveBar1WcBudget(NVRMOpenAdapter *adapter, uint64_t bytes, uint32_t flags) {
    // The offline framebuffer is required before display discovery and cannot consume the optional upload allowance.
    if (flags & NVRM_MEM_FLAG_CONTIGUOUS) {
        return bytes <= kOfflineRangeBytes;
    }
    return bytes && chargeBar1(&adapter->bar1WcAllocatedBytes, bytes, adapter->info.bar1WcBudgetBytes);
}

static void releaseBar1WcBudget(NVRMOpenAdapter *adapter, uint64_t bytes, uint32_t flags) {
    if (!(flags & NVRM_MEM_FLAG_CONTIGUOUS)) {
        __atomic_fetch_sub(&adapter->bar1WcAllocatedBytes, bytes, __ATOMIC_RELEASE);
    }
}

static NV_STATUS allocVidmemObject(NVRMOpenAdapter *adapter,
                                   NvHandle hMem,
                                   uint64_t alignedSize,
                                   bool tryHuge,
                                   bool contiguous,
                                   bool gpuCached,
                                   bool compressed,
                                   bool blockLinear,
                                   bool scanout,
                                   uint32_t depthFlags,
                                   NV_MEMORY_ALLOCATION_PARAMS *outParams) {
    memset(outParams, 0, sizeof(*outParams));
    const uint64_t pageAlign = tryHuge ? kHugePageSizeBytes : 65536ULL;
    const uint64_t allocSize = (alignedSize + pageAlign - 1ULL) & ~(pageAlign - 1ULL);
    outParams->owner = 0x4E564F53U;
    outParams->type = scanout ? NVOS32_TYPE_PRIMARY : NVOS32_TYPE_IMAGE;
    outParams->size = allocSize;
    outParams->alignment = pageAlign;
    outParams->flags = NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE | NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT;
    outParams->attr = DRF_DEF(OS32, _ATTR, _LOCATION, _VIDMEM) |
                      (tryHuge ? DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _HUGE) : DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _BIG)) |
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
        uint32_t effectiveFlags = flags;
        const bool wantBar1Cpu = ((flags & NVRM_MEM_FLAG_CPU_VISIBLE) != 0);
        const bool wantScanout = ((flags & NVRM_MEM_FLAG_SCANOUT) != 0);
        const bool wantBlockLinear = ((flags & NVRM_MEM_FLAG_BLOCK_LINEAR) != 0);
        // BAR1 CPU-visible and display ISO scanout VRAM must never use hardware compression.
        bool wantCompressed = (!wantBar1Cpu &&
                               !wantScanout &&
                               (flags & NVRM_MEM_FLAG_COMPRESSED) != 0 &&
                               adapter->info.compressionSupported != 0 &&
                               alignedSize >= 65536ULL);
        if (!wantCompressed) {
            effectiveFlags &= ~NVRM_MEM_FLAG_COMPRESSED;
        }
        // BAR1 CPU-visible VRAM stays on 64 KiB BIG pages to match non-ReBAR BAR1 page tables.
        const bool wantHuge =
            (!wantBar1Cpu && (flags & NVRM_MEM_FLAG_HUGE_PAGE) != 0 && alignedSize >= kHugePageSizeBytes);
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

        uint64_t reservedBar1 = 0;
        if (wantBar1Cpu) {
            const uint64_t bar1Reserve = (alignedSize + 65535ULL) & ~65535ULL;
            if (!bar1Reserve || !reserveBar1WcBudget(adapter, bar1Reserve, flags)) {
                IOFree(handle, sizeof(NVRMMemoryHandle));
                return kIOReturnNoMemory;
            }
            reservedBar1 = bar1Reserve;
        }

        NV_MEMORY_ALLOCATION_PARAMS memParams {};
        if (wantHuge) {
            st = allocVidmemObject(adapter,
                                   hMem,
                                   alignedSize,
                                   true,
                                   wantContig,
                                   wantGpuCached,
                                   wantCompressed,
                                   wantBlockLinear,
                                   wantScanout,
                                   depthFlags,
                                   &memParams);
            if (st != NV_OK) {
                effectiveFlags &= ~NVRM_MEM_FLAG_HUGE_PAGE;
            }
        } else {
            effectiveFlags &= ~NVRM_MEM_FLAG_HUGE_PAGE;
        }

        if (st != NV_OK) {
            st = allocVidmemObject(adapter,
                                   hMem,
                                   alignedSize,
                                   false,
                                   wantContig,
                                   wantGpuCached,
                                   wantCompressed,
                                   wantBlockLinear,
                                   wantScanout,
                                   depthFlags,
                                   &memParams);
        }

        // Fail-closed retry to uncompressed VRAM if CBC allocation is unavailable or exhausted.
        if (st != NV_OK && wantCompressed) {
            wantCompressed = false;
            effectiveFlags &= ~NVRM_MEM_FLAG_COMPRESSED;
            if (wantHuge) {
                st = allocVidmemObject(adapter,
                                       hMem,
                                       alignedSize,
                                       true,
                                       wantContig,
                                       wantGpuCached,
                                       false,
                                       wantBlockLinear,
                                       wantScanout,
                                       depthFlags,
                                       &memParams);
                if (st == NV_OK) {
                    effectiveFlags |= NVRM_MEM_FLAG_HUGE_PAGE;
                }
            }
            if (st != NV_OK) {
                st = allocVidmemObject(adapter,
                                       hMem,
                                       alignedSize,
                                       false,
                                       wantContig,
                                       wantGpuCached,
                                       false,
                                       wantBlockLinear,
                                       wantScanout,
                                       depthFlags,
                                       &memParams);
            }
        }

        if (st != NV_OK) {
            if (reservedBar1 != 0) {
                releaseBar1WcBudget(adapter, reservedBar1, flags);
            }
            IOFree(handle, sizeof(NVRMMemoryHandle));
            return kIOReturnNoMemory;
        }

        if (wantCompressed && DRF_VAL(OS32, _ATTR, _COMPR, memParams.attr) == NVOS32_ATTR_COMPR_NONE) {
            effectiveFlags &= ~NVRM_MEM_FLAG_COMPRESSED;
        }

        if (wantBar1Cpu) {
            const uint64_t charge = (memParams.size + 65535ULL) & ~65535ULL;
            if (charge < memParams.size || memParams.size < alignedSize) {
                rmFreeObj(adapter->rmClient, adapter->rmDevice, hMem);
                releaseBar1WcBudget(adapter, reservedBar1, flags);
                IOFree(handle, sizeof(NVRMMemoryHandle));
                return kIOReturnNoMemory;
            }
            if (charge > reservedBar1) {
                if ((flags & NVRM_MEM_FLAG_CONTIGUOUS) || !reserveBar1WcBudget(adapter, charge - reservedBar1, flags)) {
                    rmFreeObj(adapter->rmClient, adapter->rmDevice, hMem);
                    releaseBar1WcBudget(adapter, reservedBar1, flags);
                    IOFree(handle, sizeof(NVRMMemoryHandle));
                    return kIOReturnNoMemory;
                }
                reservedBar1 = charge;
            }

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
                memParams.size >= alignedSize &&
                bar1Len >= memParams.size &&
                coversBar1Mapping(adapter->info.bar1PhysAddr, adapter->info.bar1Length, bar1Phys, memParams.size) &&
                (!adapter->bar1StaticBytes ||
                 (flags & NVRM_MEM_FLAG_CONTIGUOUS) ||
                 coversBar1Mapping(adapter->info.bar1PhysAddr + adapter->bar1StaticOffset,
                                   adapter->bar1StaticBytes,
                                   bar1Phys,
                                   memParams.size));
            const bool optionalDynamic = !(flags & NVRM_MEM_FLAG_CONTIGUOUS) && !adapter->bar1StaticBytes;
            if (!validBar1 || (optionalDynamic && !preservesDisplayCapacity(adapter))) {
                if (mapSt == NV_OK && bar1CpuPtr != nullptr) {
                    rmUnmapMem(adapter->rmClient, adapter->rmDevice, hMem, bar1CpuPtr, 0);
                }
                rmFreeObj(adapter->rmClient, adapter->rmDevice, hMem);
                releaseBar1WcBudget(adapter, reservedBar1, flags);
                IOFree(handle, sizeof(NVRMMemoryHandle));
                return kIOReturnNoResources;
            }
            // Initialize every task-visible mapping before any CPU alias can be published.
            memset(bar1CpuPtr, 0, static_cast<size_t>(memParams.size));
            __asm__ volatile("sfence" ::: "memory");
            handle->kernelCpuAddr = bar1CpuPtr;
            handle->bar1BusAddr = bar1Phys;
            handle->bar1AccountedBytes = reservedBar1;
            handle->cpuMapped = true;
        }

        handle->hMemory = hMem;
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
    handle->uncachedImport = (flags & NVRM_MEM_FLAG_GPU_CACHED) == 0;
    handle->sizeBytes = sizeBytes;
    handle->flags = flags;
    handle->pageCount = pageCount;
    handle->refCount = 1;
    *outHandle = handle;
    return kIOReturnSuccess;
}

IOReturn rmMemoryImportPhys(NVRMOpenAdapter *adapter,
                            const uint64_t *pagePhysAddrs,
                            uint32_t pageCount,
                            uint32_t flags,
                            NVRMMemoryHandle **outHandle) {
    return rmMemoryImportPhysInternal(
        adapter, const_cast<uint64_t *>(pagePhysAddrs), pageCount, false, flags, outHandle);
}

IOReturn rmMemoryImportPhysOwned(NVRMOpenAdapter *adapter,
                                 uint64_t *pagePhysAddrs,
                                 uint32_t pageCount,
                                 uint32_t flags,
                                 NVRMMemoryHandle **outHandle) {
    return rmMemoryImportPhysInternal(adapter, pagePhysAddrs, pageCount, true, flags, outHandle);
}

void rmMemoryRetain(NVRMMemoryHandle *handle) {
    if (handle != nullptr) {
        OSIncrementAtomic(&handle->refCount);
    }
}

void rmMemoryRelease(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle) {
    if (adapter == nullptr || handle == nullptr) {
        return;
    }
    if (OSDecrementAtomic(&handle->refCount) > 1) {
        return;
    }
    if (adapter->rmClientReady) {
        if (handle->cpuMapped && handle->kernelCpuAddr != nullptr) {
            rmUnmapMem(adapter->rmClient, adapter->rmDevice, handle->hMemory, handle->kernelCpuAddr, 0);
        }
        if (handle->hMemory != 0) {
            rmFreeObj(adapter->rmClient, adapter->rmDevice, handle->hMemory);
        }
    }
    if (handle->bar1AccountedBytes != 0) {
        releaseBar1WcBudget(adapter, handle->bar1AccountedBytes, handle->flags);
        handle->bar1AccountedBytes = 0;
    }
    IOFree(handle, sizeof(NVRMMemoryHandle));
}

void rmMemoryFree(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle) { rmMemoryRelease(adapter, handle); }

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
    // Both contiguous and scattered host imports use the same explicit GPU policy on every bind.
    if (memory->uncachedImport) {
        dmaFlags = FLD_SET_DRF(OS46, _FLAGS, _GPU_CACHEABLE, _NO, dmaFlags);
    }
    const bool tryHugeMap = ((memory->flags & (NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_HUGE_PAGE)) ==
                             (NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_HUGE_PAGE)) &&
                            ((offsetBytes & kHugePageMask) == 0) &&
                            (fixedGpuVa == 0 || ((fixedGpuVa & kHugePageMask) == 0 && (mapLen & kHugePageMask) == 0));
    const bool allowBigMap = ((memory->flags & NVRM_MEM_FLAG_VIDMEM) != 0) &&
                             ((offsetBytes & 0xFFFFULL) == 0) &&
                             (fixedGpuVa == 0 || ((fixedGpuVa & 0xFFFFULL) == 0 && (mapLen & 0xFFFFULL) == 0));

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
    if (slot && slot->hVirtual && (st != NV_OK || gpuVa != fixedGpuVa)) {
        if (st == NV_OK) {
            st = rmUnmapMemDma(adapter->rmClient, adapter->rmDevice, slot->hVirtual, memory->hMemory, 0, gpuVa);
            if (st != NV_OK) {
                rmDropReservation(adapter, *slot);
                return kIOReturnIOError;
            }
        }
        if (!rmDropReservation(adapter, *slot)) {
            return kIOReturnIOError;
        }
        slot = nullptr;
        gpuVa = fixedGpuVa;
        st = rmMapMemDma(
            adapter->rmClient, adapter->rmDevice, hDma, memory->hMemory, offsetBytes, mapLen, dmaFlags, &gpuVa);
    }
    if (st != NV_OK && tryHugeMap && allowBigMap) {
        NvU32 bigFlags = (dmaFlags & ~DRF_SHIFTMASK(NVOS46_FLAGS_PAGE_SIZE)) | DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _BIG);
        gpuVa = fixedGpuVa;
        st = rmMapMemDma(
            adapter->rmClient, adapter->rmDevice, hDma, memory->hMemory, offsetBytes, mapLen, bigFlags, &gpuVa);
    }
    if (st != NV_OK && (tryHugeMap || allowBigMap)) {
        // Fall back to 4 KiB PTEs when remapping at a fixed VA whose PDE block constrains page size.
        NvU32 smallFlags =
            (dmaFlags & ~DRF_SHIFTMASK(NVOS46_FLAGS_PAGE_SIZE)) | DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _4KB);
        gpuVa = fixedGpuVa;
        st = rmMapMemDma(
            adapter->rmClient, adapter->rmDevice, hDma, memory->hMemory, offsetBytes, mapLen, smallFlags, &gpuVa);
    }
    if (slot) {
        if (st == NV_OK && gpuVa == fixedGpuVa) {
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

    *outGpuVa = gpuVa;
    return kIOReturnSuccess;
}

IOReturn rmMemoryUnmapGpuVa(NVRMOpenAdapter *adapter,
                            NVRMVASpaceHandle *vaspace,
                            NVRMMemoryHandle *memory,
                            uint64_t gpuVa) {
    if (adapter == nullptr || memory == nullptr || gpuVa == 0 || !adapter->rmClientReady) {
        return kIOReturnBadArgument;
    }
    const NvHandle hDma = vaspace ? vaspace->hVirtMem : adapter->rmDefaultVirtMem;
    if (vaspace && !vaspace->hVASpace) {
        return kIOReturnIOError;
    }
    NVScopedLock guard(vaspace ? vaspace->reservationLock : nullptr);
    NVRMVaReservation *mapped = nullptr;
    if (vaspace && vaspace->reservationLock) {
        for (auto &slot : vaspace->reservations) {
            if (slot.base == gpuVa && slot.hMapped) {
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
    if (mapped) {
        if (status == NV_OK) {
            mapped->hMapped = 0;
        } else {
            rmDropReservation(adapter, *mapped);
        }
    }
    return status == NV_OK ? kIOReturnSuccess : kIOReturnIOError;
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
        const uint32_t idx = __atomic_fetch_add(&adapter->asyncComputeGrCursor, 1U, __ATOMIC_RELAXED);
        return adapter->grEngines[1U + (idx % (adapter->grEngineCount - 1U))];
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
    // TSG channels inherit hVASpace from the parent TSG; passing it explicitly is rejected by RM.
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

    if (adapter->rmUsermodeMap != nullptr) {
        ch->doorbellCpuAddr = reinterpret_cast<volatile uint32_t *>(static_cast<uint8_t *>(adapter->rmUsermodeMap) +
                                                                    NVC361_NOTIFY_CHANNEL_PENDING);
    }

    uint32_t engClasses[3] {};
    uint32_t engCount = 0;
    if (ch->engineType == NVRM_ENGINE_GR) {
        if (adapter->info.classes.clsEng3D != 0)
            engClasses[engCount++] = adapter->info.classes.clsEng3D;
        if (adapter->info.classes.clsCompute != 0)
            engClasses[engCount++] = adapter->info.classes.clsCompute;
        if (adapter->info.classes.clsCopy != 0)
            engClasses[engCount++] = adapter->info.classes.clsCopy;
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
    for (uint32_t i = 0; i < engCount && ch->engineObjCount < 4U; ++i) {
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
        } else {
            NVRM_LOG("bindChannelHwObjects: failed to allocate engine class 0x%x (0x%x)", engClasses[i], engSt);
            return kIOReturnIOError;
        }
    }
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

    if (!adapter->rmClientReady) {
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
    const uint64_t totalPbBytes = gpfifoBytes + pushbufBytes;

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

    ch->hPushbufMem = rmAllocHandle(adapter);
    NvU64 pbLimit = totalPbBytes - 1ULL;
    void *pbCpu = nullptr;
    st = rmAllocMem64(hClient,
                      hDevice,
                      ch->hPushbufMem,
                      NV01_MEMORY_SYSTEM,
                      DRF_DEF(OS02, _FLAGS, _PHYSICALITY, _NONCONTIGUOUS) |
                          DRF_DEF(OS02, _FLAGS, _LOCATION, _PCI) |
                          DRF_DEF(OS02, _FLAGS, _COHERENCY, _WRITE_COMBINE) |
                          DRF_DEF(OS02, _FLAGS, _KERNEL_MAPPING, _MAP),
                      &pbCpu,
                      &pbLimit);
    if (st != NV_OK || !pbCpu) {
        rmChannelFree(adapter, ch);
        return kIOReturnNoMemory;
    }
    memset(pbCpu, 0, static_cast<size_t>(totalPbBytes));
    ch->pushbufMapCpu = pbCpu;

    // Reserve aligned GPU VA via NV50_MEMORY_VIRTUAL so GPFIFO+pushbuffer never straddle
    // a 512 MiB extended-base boundary on Blackwell.
    NvU64 pbGpuVa = 0;
    if (adapter->info.extendedBaseSupported != 0) {
        ch->hPushbufVirt = rmAllocHandle(adapter);
        NV_MEMORY_ALLOCATION_PARAMS virtAlloc {};
        virtAlloc.owner = 0x4E564348U;
        virtAlloc.type = NVOS32_TYPE_IMAGE;
        virtAlloc.size = totalPbBytes;
        virtAlloc.alignment = kExtendedBaseAlign;
        virtAlloc.hVASpace = hVaspace;
        virtAlloc.flags = NVOS32_ALLOC_FLAGS_VIRTUAL | NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE;
        if (rmAllocObj(hClient, hDevice, ch->hPushbufVirt, NV50_MEMORY_VIRTUAL, &virtAlloc, sizeof(virtAlloc)) ==
            NV_OK) {
            pbGpuVa = virtAlloc.offset;
        } else {
            ch->hPushbufVirt = 0;
        }
    }

    NvU32 pbMapFlags = DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_WRITE) | DRF_DEF(OS46, _FLAGS, _CACHE_SNOOP, _ENABLE);
    if (pbGpuVa != 0) {
        pbMapFlags |= DRF_DEF(OS46, _FLAGS, _DMA_OFFSET_FIXED, _TRUE);
    }
    st = rmMapMemDma(hClient, hDevice, hVirtCtx, ch->hPushbufMem, 0, totalPbBytes, pbMapFlags, &pbGpuVa);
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
    if (bindRc != kIOReturnSuccess) {
        rmChannelFree(adapter, ch);
        return bindRc;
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

    *outChannel = ch;
    return kIOReturnSuccess;
}

void rmChannelFree(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch) {
    if (ch == nullptr) {
        return;
    }
    if (adapter != nullptr && adapter->rmClientReady) {
        const NvHandle hClient = adapter->rmClient;
        const NvHandle hDevice = adapter->rmDevice;

        for (uint32_t i = 0; i < ch->engineObjCount; ++i) {
            rmFreeObj(hClient, ch->hChannel, ch->hEngineObjs[i]);
        }
        if (ch->hChannel != 0) {
            rmFreeObj(hClient, (ch->hTsg != 0) ? ch->hTsg : hDevice, ch->hChannel);
        }
        if (ch->hTsg != 0) {
            rmFreeObj(hClient, hDevice, ch->hTsg);
        }
        if (ch->userdCpuAddr != nullptr) {
            rmUnmapMem(hClient, hDevice, ch->hUserdMem, const_cast<uint32_t *>(ch->userdCpuAddr), 0);
        }
        if (ch->hUserdMem != 0) {
            rmFreeObj(hClient, hDevice, ch->hUserdMem);
        }
        if (ch->pushbufBaseGpuVa != 0) {
            rmUnmapMemDma(hClient, hDevice, ch->hVirtCtx, ch->hPushbufMem, 0, ch->pushbufBaseGpuVa);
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
        if (ch->errorGpuVa != 0) {
            rmUnmapMemDma(hClient, hDevice, ch->hVirtCtx, ch->hErrorMem, 0, ch->errorGpuVa);
        }
        if (ch->errorCpuAddr != nullptr) {
            rmUnmapMem(hClient, hDevice, ch->hErrorMem, ch->errorCpuAddr, 0);
        }
        if (ch->hErrorMem != 0) {
            rmFreeObj(hClient, hDevice, ch->hErrorMem);
        }
    }
    rmVaspaceFree(ch->adapter, ch->vaspace);
    IOFree(ch, sizeof(NVRMChannelHandle));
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
    if (adapter == nullptr || ch == nullptr) {
        return kIOReturnBadArgument;
    }
    if (!adapter->rmClientReady) {
        return kIOReturnNotReady;
    }

    const NvHandle hClient = adapter->rmClient;
    const NvHandle hDevice = adapter->rmDevice;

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

        for (uint32_t i = 0; i < ch->engineObjCount; ++i) {
            rmFreeObj(hClient, ch->hChannel, ch->hEngineObjs[i]);
            ch->hEngineObjs[i] = 0;
        }
        ch->engineObjCount = 0;
        rmFreeObj(hClient, (ch->hTsg != 0) ? ch->hTsg : hDevice, ch->hChannel);
        ch->hChannel = 0;
    }
    if (ch->hTsg != 0) {
        rmFreeObj(hClient, hDevice, ch->hTsg);
        ch->hTsg = 0;
    }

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

    // GSP-RM permanently isolates RC-faulted channels; recreate hardware channel and engine objects in place.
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
    if (!adapter->rmClientReady) {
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
    if (!adapter->rmClientReady || adapter->suspended) {
        return kIOReturnNotReady;
    }

    const volatile uint32_t *time0 = nullptr;
    const volatile uint32_t *time1 = nullptr;
    if (adapter->rmUsermodeMap != nullptr) {
        // NVC361_TIME_0 (0x80) and NVC361_TIME_1 (0x84) mirror hardware PTIMER across Turing through Blackwell.
        auto *um = static_cast<const uint8_t *>(adapter->rmUsermodeMap);
        time0 = reinterpret_cast<const volatile uint32_t *>(um + NVC361_TIME_0);
        time1 = reinterpret_cast<const volatile uint32_t *>(um + NVC361_TIME_1);
    } else if (adapter->nv.regs != nullptr && adapter->nv.regs->map != nullptr) {
        auto *regs = reinterpret_cast<const uint8_t *>(adapter->nv.regs->map);
        time0 = reinterpret_cast<const volatile uint32_t *>(regs + 0x00009400U);
        time1 = reinterpret_cast<const volatile uint32_t *>(regs + 0x00009410U);
    } else {
        return kIOReturnNotReady;
    }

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

static uint16_t sampleLutInterpolated(
    const uint16_t *table, uint32_t inCount, uint32_t bitWidth, uint32_t outIdx, uint32_t outCount) {
    if (table == nullptr || inCount == 0U || outCount == 0U) {
        return (outCount > 1U) ? static_cast<uint16_t>((static_cast<uint64_t>(outIdx) * 65535ULL) / (outCount - 1U))
                               : 0xFFFFU;
    }
    if (inCount == 1U || outCount == 1U) {
        return normalizeLutSample(table, 0U, bitWidth);
    }
    const uint64_t posNum = static_cast<uint64_t>(outIdx) * static_cast<uint64_t>(inCount - 1U);
    const uint64_t denom = static_cast<uint64_t>(outCount - 1U);
    const uint32_t idx0 = static_cast<uint32_t>(posNum / denom);
    const uint64_t rem = posNum % denom;
    if (idx0 + 1U >= inCount || rem == 0ULL) {
        return normalizeLutSample(table, (idx0 < inCount) ? idx0 : (inCount - 1U), bitWidth);
    }
    const uint32_t v0 = normalizeLutSample(table, idx0, bitWidth);
    const uint32_t v1 = normalizeLutSample(table, idx0 + 1U, bitWidth);
    return static_cast<uint16_t>(v0 +
                                 ((static_cast<int64_t>(v1) - static_cast<int64_t>(v0)) * static_cast<int64_t>(rem)) /
                                     static_cast<int64_t>(denom));
}

// Integer-only FP16 <-> S31.16 helpers avoid SSE/XMM instructions in kernel context.
static int64_t fp16ToFixed16(uint16_t h) {
    const bool neg = (h & 0x8000U) != 0U;
    const uint32_t exp = (h >> 10) & 0x1FU;
    const uint32_t frac = h & 0x03FFU;
    if (exp == 0x1FU) {
        if (frac != 0U) {
            return 0LL; // NaN -> 0
        }
        return neg ? -(65504LL << 16) : (65504LL << 16);
    }
    uint64_t mag = 0ULL;
    if (exp == 0U) {
        // Subnormal: frac * 2^-24 -> scaled by 2^16 = frac >> 8.
        mag = (static_cast<uint64_t>(frac) + 128ULL) >> 8;
    } else {
        const uint64_t mant = (1ULL << 10) | static_cast<uint64_t>(frac);
        const int32_t shift = static_cast<int32_t>(exp) - 15 - 10 + 16; // exp - 9
        if (shift >= 0) {
            mag = mant << shift;
        } else if (-shift < 64) {
            const uint32_t rshift = static_cast<uint32_t>(-shift);
            mag = (mant + (1ULL << (rshift - 1U))) >> rshift;
        }
    }
    return neg ? -static_cast<int64_t>(mag) : static_cast<int64_t>(mag);
}

static uint16_t fixed16ToFp16(int64_t v) {
    if (v == 0LL) {
        return 0x0000U;
    }
    const uint16_t sign = (v < 0LL) ? 0x8000U : 0x0000U;
    uint64_t mag = (v < 0LL) ? static_cast<uint64_t>(-v) : static_cast<uint64_t>(v);
    // Clamp to max finite IEEE FP16 (65504.0).
    if (mag >= (65504ULL << 16)) {
        return static_cast<uint16_t>(sign | 0x7BFFU);
    }
    const int32_t msb = 63 - __builtin_clzll(mag);
    const int32_t exp = (msb - 16) + 15; // msb - 1
    if (exp <= 0) {
        // Subnormal: value * 2^24 = mag * 2^8
        const uint64_t sub = (mag << 8);
        return static_cast<uint16_t>(sign | ((sub > 0x03FFULL) ? 0x03FFULL : sub));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFU);
    }
    uint64_t mant = 0ULL;
    if (msb > 10) {
        const uint32_t rshift = static_cast<uint32_t>(msb - 10);
        mant = ((mag + (1ULL << (rshift - 1U))) >> rshift);
        if (mant >= (1ULL << 11)) {
            mant >>= 1;
            const int32_t nextExp = exp + 1;
            if (nextExp >= 31) {
                return static_cast<uint16_t>(sign | 0x7BFFU);
            }
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(nextExp) << 10) | (mant & 0x03FFU));
        }
    } else {
        mant = mag << static_cast<uint32_t>(10 - msb);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant & 0x03FFU));
}

static uint16_t sampleLutFp16Interpolated(
    const uint16_t *table, uint32_t inCount, uint32_t outIdx, uint32_t outCount) {
    if (table == nullptr || inCount == 0U || outCount == 0U) {
        const uint16_t lin = (outCount > 1U)
                                 ? static_cast<uint16_t>((static_cast<uint64_t>(outIdx) * 65535ULL) / (outCount - 1U))
                                 : 0xFFFFU;
        return unorm16ToFp16(lin);
    }
    if (inCount == outCount) {
        return table[outIdx];
    }
    if (inCount == 1U || outCount == 1U) {
        return table[0];
    }
    const uint64_t posNum = static_cast<uint64_t>(outIdx) * static_cast<uint64_t>(inCount - 1U);
    const uint64_t denom = static_cast<uint64_t>(outCount - 1U);
    const uint32_t idx0 = static_cast<uint32_t>(posNum / denom);
    const uint64_t rem = posNum % denom;
    if (idx0 + 1U >= inCount || rem == 0ULL) {
        return table[(idx0 < inCount) ? idx0 : (inCount - 1U)];
    }
    const int64_t v0 = fp16ToFixed16(table[idx0]);
    const int64_t v1 = fp16ToFixed16(table[idx0 + 1U]);
    const int64_t interp = v0 + ((v1 - v0) * static_cast<int64_t>(rem)) / static_cast<int64_t>(denom);
    return fixed16ToFp16(interp);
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
    if (rmControl(adapter->rmClient,
                  adapter->rmDisplayCommon,
                  NV0073_CTRL_CMD_SPECIFIC_GET_I2C_PORTID,
                  &portParams,
                  sizeof(portParams)) != NV_OK) {
        return kIOReturnNoDevice;
    }
    const uint32_t rawPort =
        (portParams.ddcPortId != NV0073_CTRL_SPECIFIC_I2C_PORT_NONE) ? portParams.ddcPortId : portParams.commPortId;
    if (rawPort == NV0073_CTRL_SPECIFIC_I2C_PORT_NONE || rawPort > NV402C_CTRL_NUM_I2C_PORTS) {
        return kIOReturnNoDevice;
    }
    // NV0073 port IDs are 1-indexed while NV402C port IDs are 0-indexed.
    const NvU8 portId = static_cast<NvU8>(rawPort - 1U);

    auto *params =
        static_cast<NV402C_CTRL_I2C_TRANSACTION_PARAMS *>(IOMallocZero(sizeof(NV402C_CTRL_I2C_TRANSACTION_PARAMS)));
    if (params == nullptr) {
        return kIOReturnNoMemory;
    }

    params->portId = portId;
    params->deviceAddress = static_cast<NvU16>(addr8Bit & 0xFEU);
    params->flags = DRF_DEF(402C_CTRL_I2C, _FLAGS, _ADDRESS_MODE, _7BIT) |
                    DRF_DEF(402C_CTRL_I2C, _FLAGS, _SPEED_MODE, _DEFAULT) |
                    DRF_DEF(402C_CTRL_I2C, _FLAGS, _TRANSACTION_MODE, _NORMAL);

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
            // Input size is 0-based (N - 1); output size is 1-based bytes transferred.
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
    const uint32_t totalLen = *inOutLength;
    if (totalLen > 0U && buffer == nullptr) {
        return kIOReturnBadArgument;
    }

    if (totalLen == 0U) {
        NV0073_CTRL_DP_AUXCH_CTRL_PARAMS params {};
        params.subDeviceInstance = adapter->rmSubDeviceInstance;
        params.displayId = displayId;
        params.bAddrOnly = NV_TRUE;
        params.cmd = DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_TYPE, _I2C) |
                     (middleOfTransaction ? DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_I2C_MOT, _TRUE)
                                          : DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_I2C_MOT, _FALSE)) |
                     (isWrite ? DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_REQ_TYPE, _WRITE)
                              : DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_REQ_TYPE, _READ));
        params.addr = i2cAddr7Bit & 0x7FU;
        params.size = 0U;
        const NV_STATUS st = rmControl(
            adapter->rmClient, adapter->rmDisplayCommon, NV0073_CTRL_CMD_DP_AUXCH_CTRL, &params, sizeof(params));
        return (st == NV_OK && params.replyType == NV0073_CTRL_DP_AUXCH_REPLYTYPE_ACK) ? kIOReturnSuccess
                                                                                       : kIOReturnNoDevice;
    }

    uint32_t done = 0U;
    while (done < totalLen) {
        const uint32_t chunk = ((totalLen - done) > NV0073_CTRL_DP_AUXCH_MAX_DATA_SIZE)
                                   ? NV0073_CTRL_DP_AUXCH_MAX_DATA_SIZE
                                   : (totalLen - done);
        const bool isLastChunk = (done + chunk >= totalLen);
        const bool setMot = middleOfTransaction || !isLastChunk;
        bool chunkOk = false;
        bool shortReadDone = false;
        uint32_t xferred = 0U;

        for (uint32_t attempt = 0; attempt < 16U; ++attempt) {
            NV0073_CTRL_DP_AUXCH_CTRL_PARAMS params {};
            params.subDeviceInstance = adapter->rmSubDeviceInstance;
            params.displayId = displayId;
            params.bAddrOnly = NV_FALSE;
            params.cmd = DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_TYPE, _I2C) |
                         (setMot ? DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_I2C_MOT, _TRUE)
                                 : DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_I2C_MOT, _FALSE)) |
                         (isWrite ? DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_REQ_TYPE, _WRITE)
                                  : DRF_DEF(0073_CTRL, _DP, _AUXCH_CMD_REQ_TYPE, _READ));
            params.addr = i2cAddr7Bit & 0x7FU;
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
                if (xferred > 0U) {
                    chunkOk = true;
                } else if (!isWrite && done > 0U) {
                    shortReadDone = true;
                }
                break;
            }
            if (!isWrite && done > 0U && params.replyType == NV0073_CTRL_DP_AUXCH_REPLYTYPE_I2CNACK) {
                // Variable-length DDC/CI reads terminate with I2CNACK once the packet ends.
                shortReadDone = true;
                break;
            }
            if (params.replyType == NV0073_CTRL_DP_AUXCH_REPLYTYPE_DEFER ||
                params.replyType == NV0073_CTRL_DP_AUXCH_REPLYTYPE_I2CDEFER ||
                st == NV_ERR_TIMEOUT_RETRY) {
                IOSleep(1);
                continue;
            }
            break;
        }
        if (shortReadDone) {
            *inOutLength = done;
            return kIOReturnSuccess;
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

class NVScopedNvkmsDevice {
public:
    explicit NVScopedNvkmsDevice(NVRMOpenAdapter *adapter) : _adapter(adapter), _dev(retainNvkmsDevice(adapter)) {}

    ~NVScopedNvkmsDevice() { release(); }

    struct NvKmsKapiDevice *get() const { return _dev; }

    void release() {
        if (_dev != nullptr) {
            _dev = nullptr;
            releaseNvkmsDevice(_adapter);
        }
    }

    NVScopedNvkmsDevice(const NVScopedNvkmsDevice &) = delete;
    NVScopedNvkmsDevice &operator=(const NVScopedNvkmsDevice &) = delete;

private:
    NVRMOpenAdapter *_adapter;
    struct NvKmsKapiDevice *_dev;
};

static struct NvKmsCscMatrix makeIdentityCscMatrix() {
    struct NvKmsCscMatrix mat {};
    mat.m[0][0] = 0x10000;
    mat.m[1][1] = 0x10000;
    mat.m[2][2] = 0x10000;
    return mat;
}

static struct NvKmsCscMatrix makeSwapRbCscMatrix(bool extendedRange) {
    // w30r encodes black at 384 and white at 895. Convert UNORM to (code - 384) / 511 before the ILUT.
    const int32_t scale = extendedRange ? 0x20080 : 0x10000;
    const int32_t bias = extendedRange ? -0xC060 : 0;
    struct NvKmsCscMatrix mat {};
    for (uint32_t i = 0; i < 3U; ++i) {
        mat.m[i][2U - i] = scale;
        mat.m[i][3] = bias;
    }
    return mat;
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
        const auto *previous = head.activeCachedSurf[layerIdx];
        const bool xr = surface && surface->pixelFormat == NVRM_DISPLAY_FMT_X2B10G10R10_XR;
        const bool wasXr = previous && previous->pixelFormat == NVRM_DISPLAY_FMT_X2B10G10R10_XR;
        lc.config.matrixOverrides.fmtCtm = makeSwapRbCscMatrix(xr);
        lc.config.matrixOverrides.enabled.fmtCtm = NV_TRUE;
        if (!head.layerFmtSwapActive[layerIdx] || xr != wasXr) {
            lc.flags.matrixOverridesChanged = NV_TRUE;
        }
    } else if (head.layerFmtSwapActive[layerIdx]) {
        lc.config.matrixOverrides.enabled.fmtCtm = NV_FALSE;
        lc.flags.matrixOverridesChanged = NV_TRUE;
    }
    *outNextFmtSwapActive = wantSwapRB;

    // NVKMS copies config.csc whenever cscChanged or matrixOverridesChanged is set; keep it non-zero.
    lc.config.cscUseMain = NV_FALSE;
    if (hasCscMatrix && cscMatrix != nullptr) {
        memcpy(lc.config.csc.m, cscMatrix->m, sizeof(lc.config.csc.m));
        lc.flags.cscChanged = NV_TRUE;
        *outNextCscActive = true;
    } else {
        lc.config.csc = head.layerCscActive[layerIdx] ? head.layerCscMatrix[layerIdx] : makeIdentityCscMatrix();
        *outNextCscActive = head.layerCscActive[layerIdx];
    }
}

static void storeLayerCscState(NVRMHeadDisplayState &head,
                               uint32_t layerIdx,
                               bool cscActive,
                               const struct NvKmsCscMatrix &matrix) {
    head.layerCscActive[layerIdx] = cscActive;
    head.layerCscMatrix[layerIdx] = cscActive ? matrix : makeIdentityCscMatrix();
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
    case NVRM_DISPLAY_FMT_Y8_V8U8_420:
        return NvKmsSurfaceMemoryFormatY8___V8U8_N420;
    case NVRM_DISPLAY_FMT_Y10_V10U10_420:
        return NvKmsSurfaceMemoryFormatY10___V10U10_N420;
    case NVRM_DISPLAY_FMT_A8R8G8B8:
    default:
        return NvKmsSurfaceMemoryFormatA8R8G8B8;
    }
}

static enum NvKmsCompositionBlendingMode translateBlendMode(uint8_t mode) {
    switch (mode) {
    case NVRM_DISPLAY_BLEND_PREMULT_ALPHA:
        return NVKMS_COMPOSITION_BLENDING_MODE_PREMULT_ALPHA;
    case NVRM_DISPLAY_BLEND_NON_PREMULT_ALPHA:
        return NVKMS_COMPOSITION_BLENDING_MODE_NON_PREMULT_ALPHA;
    case NVRM_DISPLAY_BLEND_OPAQUE:
    default:
        return NVKMS_COMPOSITION_BLENDING_MODE_OPAQUE;
    }
}

static enum NvKmsInputColorSpace translateInputColorSpace(uint8_t cs) {
    switch (cs) {
    case NVRM_DISPLAY_CS_BT601:
        return NVKMS_INPUT_COLOR_SPACE_BT601;
    case NVRM_DISPLAY_CS_BT709:
        return NVKMS_INPUT_COLOR_SPACE_BT709;
    case NVRM_DISPLAY_CS_BT2020:
        return NVKMS_INPUT_COLOR_SPACE_BT2020;
    case NVRM_DISPLAY_CS_SCRGB:
        return NVKMS_INPUT_COLOR_SPACE_SCRGB;
    case NVRM_DISPLAY_CS_NONE:
    default:
        return NVKMS_INPUT_COLOR_SPACE_NONE;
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
    memset(outInfo, 0, sizeof(*outInfo));
    outInfo->headIndex = headIndex;
    if (!adapter->nvkmsKapiReady || headIndex >= adapter->numHwHeads) {
        return kIOReturnNotReady;
    }

    if (adapter->nvkmsResInfo != nullptr) {
        const struct NvKmsKapiDeviceResourcesInfo *res = adapter->nvkmsResInfo;
        outInfo->maxCursorSize = res->caps.maxCursorSizeInPixels;
        outInfo->numLayers = res->numLayers[headIndex];
        outInfo->numDisplaySemaphores = res->caps.numDisplaySemaphores;
        outInfo->olutSupported = res->lutCaps.olut.supported ? 1U : 0U;
        outInfo->olutVssSegments = res->lutCaps.olut.vssSegments;
        outInfo->olutEntries = res->lutCaps.olut.lutEntries;
        outInfo->ilutSupported = res->lutCaps.layer[NVKMS_KAPI_LAYER_PRIMARY_IDX].ilut.supported ? 1U : 0U;
        outInfo->ilutVssSegments = res->lutCaps.layer[NVKMS_KAPI_LAYER_PRIMARY_IDX].ilut.vssSegments;
        outInfo->ilutEntries = res->lutCaps.layer[NVKMS_KAPI_LAYER_PRIMARY_IDX].ilut.lutEntries;
    }

    NVScopedLock flipGuard(adapter->displayFlipLock);
    const NVRMHeadDisplayState &head = adapter->heads[headIndex];
    outInfo->active = (head.modeActive && !head.dpmsOff) ? 1U : 0U;
    outInfo->connected =
        ((__atomic_load_n(&adapter->info.displayConnectedMask, __ATOMIC_ACQUIRE) & (1U << headIndex)) != 0U) ? 1U : 0U;
    outInfo->vrrEnabled = head.vrrEnabled ? 1U : 0U;
    outInfo->vrrSupported = head.vrrSupported ? 1U : 0U;
    outInfo->width = head.activeMode.timings.hVisible;
    outInfo->height = head.activeMode.timings.vVisible;
    outInfo->refreshHzMilli = head.activeMode.timings.refreshRate;
    return kIOReturnSuccess;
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
    if (kapi.createSurface == nullptr || kapi.destroySurface == nullptr || kapi.freeMemory == nullptr) {
        return kIOReturnUnsupported;
    }
    NVScopedNvkmsDevice nvkmsDev(adapter);
    struct NvKmsKapiDevice *dev = nvkmsDev.get();
    if (dev == nullptr || __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }

    const auto *rm = desc->rmMemory;
    const uint32_t flags = rm ? rm->flags : NVRM_MEM_FLAG_SYSMEM;
    const uint64_t bytes = rm ? rm->sizeBytes : (static_cast<uint64_t>(desc->pageCount) << 12);
    if ((rm && !adapter->displayIsGpuL2Coherent) || !nvrmDisplaySurfaceFits(desc, flags, bytes)) {
        return kIOReturnUnsupported;
    }
    bool swapRB = false;
    bool isFp16 = false;
    const enum NvKmsSurfaceMemoryFormat kmsFmt = translatePixelFormat(desc->pixelFormat, &swapRB, &isFp16);

    struct NvKmsKapiMemory *kapiMem = nullptr;
    NVRMMemoryHandle *retainedRm = nullptr;

    if (desc->rmMemory != nullptr && desc->rmMemory->hMemory != 0 && kapi.importMemory != nullptr) {
        nv_file_private_t *exportNvfp = nullptr;
        const NvS32 exportFd = allocKernelExportFd(&exportNvfp);
        if (exportFd >= 0 && exportNvfp != nullptr) {
            NV0000_CTRL_OS_UNIX_EXPORT_OBJECT_TO_FD_PARAMS expParams {};
            expParams.fd = exportFd;
            expParams.object.type = NV0000_CTRL_OS_UNIX_EXPORT_OBJECT_TYPE_RM;
            expParams.object.data.rmObject.hDevice = adapter->rmDevice;
            expParams.object.data.rmObject.hParent = adapter->rmDevice;
            expParams.object.data.rmObject.hObject = desc->rmMemory->hMemory;
            if (rmControl(adapter->rmClient,
                          adapter->rmClient,
                          NV0000_CTRL_CMD_OS_UNIX_EXPORT_OBJECT_TO_FD,
                          &expParams,
                          sizeof(expParams)) == NV_OK) {
                struct NvKmsKapiPrivImportMemoryParams impParams {};
                impParams.memFd = exportFd;
                impParams.surfaceParams.layout =
                    desc->blockLinear ? NvKmsSurfaceMemoryLayoutBlockLinear : NvKmsSurfaceMemoryLayoutPitch;
                if (desc->blockLinear) {
                    impParams.surfaceParams.blockLinear.log2GobsPerBlock.y = desc->log2GobsPerBlockY;
                    impParams.surfaceParams.blockLinear.pitchInBlocks = (desc->planePitches[0] >> 6);
                    impParams.surfaceParams.blockLinear.genericMemory = desc->genericMemory ? NV_TRUE : NV_FALSE;
                }
                setKernelKapiCopyinRange(&impParams, sizeof(impParams));
                kapiMem = kapi.importMemory(dev,
                                            desc->rmMemory->sizeBytes,
                                            static_cast<NvU64>(reinterpret_cast<uintptr_t>(&impParams)),
                                            sizeof(impParams));
                clearKernelKapiCopyinRange();
                if (kapiMem != nullptr) {
                    rmMemoryRetain(desc->rmMemory);
                    retainedRm = desc->rmMemory;
                }
            }
            rm_cleanup_file_private(nullptr, getControlState(), exportNvfp);
            releaseKernelExportFd(exportFd);
        }
    }

    if (kapiMem == nullptr &&
        desc->rmMemory == nullptr &&
        desc->pagePhysAddrs != nullptr &&
        desc->pageCount > 0U &&
        kapi.getSystemMemoryHandleFromSgt != nullptr) {
        auto *imp = static_cast<NVRMSgtImport *>(IOMallocZero(sizeof(NVRMSgtImport)));
        if (imp == nullptr) {
            return kIOReturnNoMemory;
        }
        imp->physPages = static_cast<uint64_t *>(IOMallocZero(sizeof(uint64_t) * desc->pageCount));
        if (imp->physPages == nullptr) {
            IOFree(imp, sizeof(NVRMSgtImport));
            return kIOReturnNoMemory;
        }
        memcpy(imp->physPages, desc->pagePhysAddrs, sizeof(uint64_t) * desc->pageCount);
        imp->pageCount = desc->pageCount;
        imp->ownsPages = true;
        imp->refCount = 1;
        const NvU32 limitBytes = static_cast<NvU32>((static_cast<uint64_t>(desc->pageCount) << 12) - 1ULL);
        kapiMem = kapi.getSystemMemoryHandleFromSgt(dev, NV_PTR_TO_NvP64(imp), NvP64_NULL, limitBytes);
        releaseSgtImport(imp);
    }

    if (kapiMem == nullptr) {
        return kIOReturnNoResources;
    }

    struct NvKmsKapiCreateSurfaceParams surfParams {};
    surfParams.planes[0].memory = kapiMem;
    surfParams.planes[0].pitch = desc->planePitches[0];
    surfParams.width = desc->width;
    surfParams.height = desc->height;
    surfParams.format = kmsFmt;
    surfParams.explicit_layout = NV_TRUE;
    surfParams.layout = (desc->blockLinear && retainedRm != nullptr) ? NvKmsSurfaceMemoryLayoutBlockLinear
                                                                     : NvKmsSurfaceMemoryLayoutPitch;
    if (surfParams.layout == NvKmsSurfaceMemoryLayoutBlockLinear) {
        surfParams.log2GobsPerBlockY = desc->log2GobsPerBlockY;
    }

    struct NvKmsKapiSurface *kapiSurf = kapi.createSurface(dev, &surfParams);
    if (kapiSurf == nullptr) {
        kapi.freeMemory(dev, kapiMem);
        if (retainedRm != nullptr) {
            rmMemoryRelease(adapter, retainedRm);
        }
        return kIOReturnNoResources;
    }

    auto *handle = static_cast<NVRMDisplaySurfaceHandle *>(IOMallocZero(sizeof(NVRMDisplaySurfaceHandle)));
    if (handle == nullptr) {
        kapi.destroySurface(dev, kapiSurf);
        kapi.freeMemory(dev, kapiMem);
        if (retainedRm != nullptr) {
            rmMemoryRelease(adapter, retainedRm);
        }
        return kIOReturnNoMemory;
    }
    handle->mem = kapiMem;
    handle->surf = kapiSurf;
    handle->backingRmMem = retainedRm;
    handle->width = desc->width;
    handle->height = desc->height;
    handle->pixelFormat = desc->pixelFormat;
    handle->swapRB = swapRB;
    handle->isFp16 = isFp16;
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
        if (surface->surf && kapi.destroySurface) {
            kapi.destroySurface(dev, surface->surf);
        }
        if (surface->mem && kapi.freeMemory) {
            kapi.freeMemory(dev, surface->mem);
        }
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
                           const uint16_t *r,
                           const uint16_t *g,
                           const uint16_t *b,
                           uint32_t entryCount,
                           uint32_t bitWidth,
                           bool enabled,
                           struct NvKmsKapiSurface **outSurf,
                           uint32_t *outVssSegments,
                           uint32_t *outLutEntries,
                           bool isFp16,
                           NvKmsLutTransferMode tfMode) {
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

    NVScopedNvkmsDevice nvkmsDev(adapter);
    struct NvKmsKapiDevice *dev = nvkmsDev.get();
    if (dev == nullptr) {
        return false;
    }

    const struct NvKmsLUTCaps &caps = isOlut ? adapter->nvkmsResInfo->lutCaps.olut
                                             : adapter->nvkmsResInfo->lutCaps.layer[NVKMS_KAPI_LAYER_PRIMARY_IDX].ilut;
    if (!caps.supported || caps.lutEntries == 0U) {
        return false;
    }
    if (!enabled) {
        return true;
    }

    const struct NvKmsKapiFunctionsTable &kapi = adapter->nvkmsKapiTable;
    if (kapi.allocateMemory == nullptr || kapi.createSurface == nullptr || kapi.mapMemory == nullptr) {
        return false;
    }

    NVRMHeadDisplayState &head = adapter->heads[headIndex];
    const uint32_t nextSlot = isOlut ? head.nextOlutSlot() : (head.ilutSlot ^ 1U);
    struct NvKmsKapiMemory *&slotMem = isOlut ? head.olutMem[nextSlot] : head.ilutMem[nextSlot];
    struct NvKmsKapiSurface *&slotSurf = isOlut ? head.olutSurf[nextSlot] : head.ilutSurf[nextSlot];
    void *&slotCpu = isOlut ? head.olutCpu[nextSlot] : head.ilutCpu[nextSlot];

    // EVO3/EVO4 LUT surfaces reserve 32 bytes (4 R16G16B16A16 pixels) at offset 0 for VSS metadata.
    const uint32_t headerPixels = caps.vssSupport ? 4U : 0U;
    const uint32_t totalPixels = headerPixels + caps.lutEntries;
    const uint32_t pitchBytes = ((totalPixels * 8U) + 255U) & ~255U;
    const uint64_t allocBytes = (static_cast<uint64_t>(pitchBytes) + 4095ULL) & ~4095ULL;

    if (slotSurf == nullptr) {
        NvU8 compressible = 0;
        struct NvKmsKapiAllocateMemoryParams memParams {};
        memParams.layout = NvKmsSurfaceMemoryLayoutPitch;
        memParams.type = NVKMS_KAPI_ALLOCATION_TYPE_SCANOUT;
        memParams.size = allocBytes;
        memParams.noDisplayCaching = NV_FALSE;
        memParams.useVideoMemory = NV_TRUE;
        memParams.compressible = &compressible;
        slotMem = kapi.allocateMemory(dev, &memParams);
        if (slotMem == nullptr) {
            return false;
        }
        if (!kapi.mapMemory(dev, slotMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, &slotCpu) || slotCpu == nullptr) {
            kapi.freeMemory(dev, slotMem);
            slotMem = nullptr;
            slotCpu = nullptr;
            return false;
        }
        struct NvKmsKapiCreateSurfaceParams surfParams {};
        surfParams.planes[0].memory = slotMem;
        surfParams.planes[0].offset = 0;
        surfParams.planes[0].pitch = pitchBytes;
        surfParams.width = totalPixels;
        surfParams.height = 1U;
        surfParams.format = NvKmsSurfaceMemoryFormatR16G16B16A16;
        surfParams.explicit_layout = NV_TRUE;
        surfParams.layout = NvKmsSurfaceMemoryLayoutPitch;
        slotSurf = kapi.createSurface(dev, &surfParams);
        if (slotSurf == nullptr) {
            kapi.unmapMemory(dev, slotMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, slotCpu);
            kapi.freeMemory(dev, slotMem);
            slotMem = nullptr;
            slotCpu = nullptr;
            return false;
        }
    }

    auto *dst = static_cast<uint16_t *>(slotCpu);
    if (headerPixels > 0U) {
        memset(dst, 0, headerPixels * 8U);
        dst += headerPixels * 4U;
    }

    // DIRECT10 (1025 entries, vssSegments=0) indexes 0..1023 uniformly over [0..1.0] and replicates entry 1024.
    const bool direct10 = (caps.lutEntries == 1025U);
    const uint32_t activeEntries = direct10 ? 1024U : caps.lutEntries;
    const bool encodeFp16 = !isOlut;
    const uint16_t *gSrc = (g != nullptr) ? g : r;
    const uint16_t *bSrc = (b != nullptr) ? b : r;
    const bool synthesizeLinearPq = (isOlut && tfMode == NV_LUT_TF_LINEAR_TO_PQ && (r == nullptr || entryCount == 0U));
    for (uint32_t i = 0; i < activeEntries; ++i) {
        if (synthesizeLinearPq) {
            const uint32_t denom = (activeEntries > 1U) ? (activeEntries - 1U) : 1U;
            const uint16_t lin = static_cast<uint16_t>((i * 65535U + (denom / 2U)) / denom);
            const uint16_t pq = nvLinearUnorm16ToPqUnorm16(lin);
            dst[i * 4U + 0U] = pq;
            dst[i * 4U + 1U] = pq;
            dst[i * 4U + 2U] = pq;
        } else if (encodeFp16 && isFp16) {
            dst[i * 4U + 0U] = sampleLutFp16Interpolated(r, entryCount, i, activeEntries);
            dst[i * 4U + 1U] = sampleLutFp16Interpolated(gSrc, entryCount, i, activeEntries);
            dst[i * 4U + 2U] = sampleLutFp16Interpolated(bSrc, entryCount, i, activeEntries);
        } else {
            uint16_t rv = sampleLutInterpolated(r, entryCount, bitWidth, i, activeEntries);
            uint16_t gv = sampleLutInterpolated(gSrc, entryCount, bitWidth, i, activeEntries);
            uint16_t bv = sampleLutInterpolated(bSrc, entryCount, bitWidth, i, activeEntries);
            if (isOlut) {
                if (tfMode == NV_LUT_TF_SRGB_TO_PQ) {
                    rv = nvSrgbUnorm16ToPqUnorm16(rv);
                    gv = nvSrgbUnorm16ToPqUnorm16(gv);
                    bv = nvSrgbUnorm16ToPqUnorm16(bv);
                } else if (tfMode == NV_LUT_TF_LINEAR_TO_PQ) {
                    rv = nvLinearUnorm16ToPqUnorm16(rv);
                    gv = nvLinearUnorm16ToPqUnorm16(gv);
                    bv = nvLinearUnorm16ToPqUnorm16(bv);
                }
            }
            dst[i * 4U + 0U] = encodeFp16 ? unorm16ToFp16(rv) : rv;
            dst[i * 4U + 1U] = encodeFp16 ? unorm16ToFp16(gv) : gv;
            dst[i * 4U + 2U] = encodeFp16 ? unorm16ToFp16(bv) : bv;
        }
        dst[i * 4U + 3U] = 0U;
    }
    if (direct10) {
        memcpy(&dst[1024U * 4U], &dst[1023U * 4U], 4U * sizeof(uint16_t));
    }
    __asm__ __volatile__("sfence" ::: "memory");

    *outSurf = slotSurf;
    *outVssSegments = 0U;
    *outLutEntries = caps.lutEntries;
    return true;
}

void nvkmsFreeHeadAuxSurfaces(NVRMOpenAdapter *adapter, uint32_t headIndex, struct NvKmsKapiDevice *devOverride) {
    if (adapter == nullptr || headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return;
    }
    NVRMHeadDisplayState &head = adapter->heads[headIndex];
    for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
        if (head.activeCachedSurf[i] != nullptr) {
            nvkmsDisplaySurfaceDestroyInternal(adapter, devOverride, head.activeCachedSurf[i]);
            head.activeCachedSurf[i] = nullptr;
        }
        if (head.retireCachedSurf[i] != nullptr) {
            nvkmsDisplaySurfaceDestroyInternal(adapter, devOverride, head.retireCachedSurf[i]);
            head.retireCachedSurf[i] = nullptr;
        }
        head.layerCscActive[i] = false;
        head.layerFmtSwapActive[i] = false;
        head.layerWasFp16[i] = false;
        head.layerCscMatrix[i] = makeIdentityCscMatrix();
    }
    struct NvKmsKapiDevice *dev = devOverride;
    bool retainedDev = false;
    if (dev == nullptr) {
        dev = retainNvkmsDevice(adapter);
        retainedDev = (dev != nullptr);
    }
    if (dev == nullptr) {
        return;
    }
    const struct NvKmsKapiFunctionsTable &kapi = adapter->nvkmsKapiTable;
    for (uint32_t s = 0; s < NVRMHeadDisplayState::kAuxSlots; ++s) {
        if (head.cursorSurf[s] != nullptr && kapi.destroySurface != nullptr) {
            kapi.destroySurface(dev, head.cursorSurf[s]);
            head.cursorSurf[s] = nullptr;
        }
        if (head.cursorCpu[s] != nullptr && head.cursorMem[s] != nullptr && kapi.unmapMemory != nullptr) {
            kapi.unmapMemory(dev, head.cursorMem[s], NVKMS_KAPI_MAPPING_TYPE_KERNEL, head.cursorCpu[s]);
            head.cursorCpu[s] = nullptr;
        }
        if (head.cursorMem[s] != nullptr && kapi.freeMemory != nullptr) {
            kapi.freeMemory(dev, head.cursorMem[s]);
            head.cursorMem[s] = nullptr;
        }

        if (head.olutSurf[s] != nullptr && kapi.destroySurface != nullptr) {
            kapi.destroySurface(dev, head.olutSurf[s]);
            head.olutSurf[s] = nullptr;
        }
        if (head.olutCpu[s] != nullptr && head.olutMem[s] != nullptr && kapi.unmapMemory != nullptr) {
            kapi.unmapMemory(dev, head.olutMem[s], NVKMS_KAPI_MAPPING_TYPE_KERNEL, head.olutCpu[s]);
            head.olutCpu[s] = nullptr;
        }
        if (head.olutMem[s] != nullptr && kapi.freeMemory != nullptr) {
            kapi.freeMemory(dev, head.olutMem[s]);
            head.olutMem[s] = nullptr;
        }
    }
    for (uint32_t s = 0; s < 2U; ++s) {
        if (head.ilutSurf[s] != nullptr && kapi.destroySurface != nullptr) {
            kapi.destroySurface(dev, head.ilutSurf[s]);
            head.ilutSurf[s] = nullptr;
        }
        if (head.ilutCpu[s] != nullptr && head.ilutMem[s] != nullptr && kapi.unmapMemory != nullptr) {
            kapi.unmapMemory(dev, head.ilutMem[s], NVKMS_KAPI_MAPPING_TYPE_KERNEL, head.ilutCpu[s]);
            head.ilutCpu[s] = nullptr;
        }
        if (head.ilutMem[s] != nullptr && kapi.freeMemory != nullptr) {
            kapi.freeMemory(dev, head.ilutMem[s]);
            head.ilutMem[s] = nullptr;
        }
    }
    head.cursor = NVRMHeadDisplayState::Cursor {};
    head.requestedCursor = head.cursor;
    head.pendingOlut = decltype(head.pendingOlut) {};
    head.olutEnabled = false;
    head.olutOwnedByPipe = false;
    head.ilutEnabled = false;
    if (retainedDev) {
        releaseNvkmsDevice(adapter);
    }
}

uint64_t nvkmsDisplayGetCompletedFlipSeq(NVRMOpenAdapter *adapter, uint32_t headIndex) {
    if (adapter == nullptr || headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return 0ULL;
    }
    return __atomic_load_n(&adapter->heads[headIndex].flip.completed, __ATOMIC_ACQUIRE);
}

bool nvkmsDisplaySemaphoreTryInit(NVRMOpenAdapter *adapter, uint32_t semIndex) {
    if (adapter == nullptr || adapter->nvkmsKapiTable.tryInitDisplaySemaphore == nullptr) {
        return false;
    }
    NVScopedNvkmsDevice nvkmsDev(adapter);
    struct NvKmsKapiDevice *dev = nvkmsDev.get();
    if (dev == nullptr) {
        return false;
    }
    return adapter->nvkmsKapiTable.tryInitDisplaySemaphore(dev, semIndex) != NV_FALSE;
}

void nvkmsDisplaySemaphoreSignal(NVRMOpenAdapter *adapter, uint32_t semIndex) {
    if (adapter == nullptr || adapter->nvkmsKapiTable.signalDisplaySemaphore == nullptr) {
        return;
    }
    NVScopedNvkmsDevice nvkmsDev(adapter);
    struct NvKmsKapiDevice *dev = nvkmsDev.get();
    if (dev == nullptr) {
        return;
    }
    adapter->nvkmsKapiTable.signalDisplaySemaphore(dev, semIndex);
}

void nvkmsDisplaySemaphoreCancel(NVRMOpenAdapter *adapter, uint32_t semIndex) {
    if (adapter == nullptr || adapter->nvkmsKapiTable.cancelDisplaySemaphore == nullptr) {
        return;
    }
    NVScopedNvkmsDevice nvkmsDev(adapter);
    struct NvKmsKapiDevice *dev = nvkmsDev.get();
    if (dev == nullptr) {
        return;
    }
    adapter->nvkmsKapiTable.cancelDisplaySemaphore(dev, semIndex);
}

IOReturn nvkmsDisplayRegisterHeadCb(NVRMOpenAdapter *adapter,
                                    uint32_t headIndex,
                                    NVRMDisplayHeadEventFn callback,
                                    void *context) {
    if (adapter == nullptr || adapter->eventLock == nullptr || !callback || headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return kIOReturnBadArgument;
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

static bool repeatPrimary(const NVRMHeadDisplayState &head, NvKmsKapiHeadRequestedConfig &hc) {
    const auto idx = NVKMS_KAPI_LAYER_PRIMARY_IDX;
    const auto *cached = head.activeCachedSurf[idx];
    auto &lc = hc.layerRequestedConfig[idx];
    const auto &view = head.primaryViewport;
    lc.config.surface = cached ? cached->surf : head.scanoutSurf;
    if (!lc.config.surface) {
        return false;
    }
    lc.config.compParams.compMode = NVKMS_COMPOSITION_BLENDING_MODE_OPAQUE;
    lc.config.rrParams.rotation = head.layerRotation;
    lc.config.minPresentInterval = 1U;
    lc.config.srcX = view.srcX;
    lc.config.srcY = view.srcY;
    lc.config.srcWidth = view.srcWidth;
    lc.config.srcHeight = view.srcHeight;
    lc.config.dstX = view.dstX;
    lc.config.dstY = view.dstY;
    lc.config.dstWidth = view.dstWidth;
    lc.config.dstHeight = view.dstHeight;
    lc.flags.surfaceChanged = NV_TRUE;
    lc.flags.srcXYChanged = NV_TRUE;
    lc.flags.srcWHChanged = NV_TRUE;
    lc.flags.dstXYChanged = NV_TRUE;
    lc.flags.dstWHChanged = NV_TRUE;
    return true;
}

bool nvkmsPopulatePrimaryLayerForModesetLocked(const NVRMHeadDisplayState &head,
                                               struct NvKmsKapiHeadRequestedConfig &hc) {
    const uint32_t pIdx = NVKMS_KAPI_LAYER_PRIMARY_IDX;
    const NVRMDisplaySurfaceHandle *cached = head.activeCachedSurf[pIdx];
    struct NvKmsKapiSurface *primarySurf = cached ? cached->surf : head.scanoutSurf;
    if (primarySurf == nullptr) {
        return false;
    }
    struct NvKmsKapiLayerRequestedConfig &primary = hc.layerRequestedConfig[pIdx];
    primary.config.surface = primarySurf;
    primary.config.compParams.compMode = NVKMS_COMPOSITION_BLENDING_MODE_OPAQUE;
    primary.config.rrParams.rotation = head.layerRotation;
    primary.config.minPresentInterval = 1U;
    if (cached != nullptr && head.primaryViewport.srcWidth > 0U && head.primaryViewport.srcHeight > 0U &&
        head.primaryViewport.dstWidth > 0U && head.primaryViewport.dstHeight > 0U) {
        primary.config.srcX = head.primaryViewport.srcX;
        primary.config.srcY = head.primaryViewport.srcY;
        primary.config.srcWidth = head.primaryViewport.srcWidth;
        primary.config.srcHeight = head.primaryViewport.srcHeight;
        primary.config.dstX = head.primaryViewport.dstX;
        primary.config.dstY = head.primaryViewport.dstY;
        primary.config.dstWidth = head.primaryViewport.dstWidth;
        primary.config.dstHeight = head.primaryViewport.dstHeight;
    } else {
        const uint32_t srcW =
            cached ? cached->width
                   : ((head.activeScanoutWidth > 0U) ? head.activeScanoutWidth : head.activeMode.timings.hVisible);
        const uint32_t srcH =
            cached ? cached->height
                   : ((head.activeScanoutHeight > 0U) ? head.activeScanoutHeight : head.activeMode.timings.vVisible);
        const uint32_t dstW = (head.activeMode.timings.hVisible > 0U) ? head.activeMode.timings.hVisible : srcW;
        const uint32_t dstH = (head.activeMode.timings.vVisible > 0U) ? head.activeMode.timings.vVisible : srcH;
        primary.config.srcX = 0U;
        primary.config.srcY = 0U;
        primary.config.srcWidth = static_cast<NvU16>(srcW);
        primary.config.srcHeight = static_cast<NvU16>(srcH);
        primary.config.dstX = 0;
        primary.config.dstY = 0;
        primary.config.dstWidth = static_cast<NvU16>(dstW);
        primary.config.dstHeight = static_cast<NvU16>(dstH);
    }
    primary.flags.surfaceChanged = NV_TRUE;
    primary.flags.srcXYChanged = NV_TRUE;
    primary.flags.srcWHChanged = NV_TRUE;
    primary.flags.dstXYChanged = NV_TRUE;
    primary.flags.dstWHChanged = NV_TRUE;

    if (head.layerFmtSwapActive[pIdx]) {
        const bool isXr = (cached != nullptr && cached->pixelFormat == NVRM_DISPLAY_FMT_X2B10G10R10_XR);
        primary.config.matrixOverrides.fmtCtm = makeSwapRbCscMatrix(isXr);
        primary.config.matrixOverrides.enabled.fmtCtm = NV_TRUE;
        primary.flags.matrixOverridesChanged = NV_TRUE;
    }
    if (head.layerWasFp16[pIdx] || (cached != nullptr && cached->isFp16)) {
        primary.config.inputTf = NVKMS_INPUT_TF_LINEAR;
        primary.config.inputColorSpace = NVKMS_INPUT_COLOR_SPACE_SCRGB;
        primary.config.ilut.enabled = NV_FALSE;
        primary.flags.inputTfChanged = NV_TRUE;
        primary.flags.inputColorSpaceChanged = NV_TRUE;
        primary.flags.ilutChanged = NV_TRUE;
    } else if (head.ilutEnabled && head.ilutSurf[head.ilutSlot] != nullptr) {
        primary.config.ilut.enabled = NV_TRUE;
        primary.config.ilut.lutSurface = head.ilutSurf[head.ilutSlot];
        primary.config.ilut.offset = 0;
        primary.config.ilut.vssSegments = head.ilutVssSegments;
        primary.config.ilut.lutEntries = head.ilutEntries;
        primary.flags.ilutChanged = NV_TRUE;
    }
    return true;
}

IOReturn nvkmsCommitVrrStateLocked(NVRMOpenAdapter *adapter, uint32_t headIndex, struct NvKmsKapiDevice *dev) {
    if (adapter == nullptr ||
        dev == nullptr ||
        headIndex >= NVKMS_KAPI_MAX_HEADS ||
        headIndex >= adapter->numHwHeads ||
        adapter->displayFlipScratch == nullptr ||
        adapter->nvkmsKapiTable.applyModeSetConfig == nullptr ||
        __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }
    auto &head = adapter->heads[headIndex];
    if (!head.modeActive || head.dpmsOff || !head.activeDisplay) {
        return kIOReturnSuccess;
    }
    if (head.flip.busy()) {
        // The next WindowServer flip will apply head.vrrEnabled automatically.
        return kIOReturnSuccess;
    }
    auto &scratch = *adapter->displayFlipScratch;
    memset(&scratch, 0, sizeof(scratch));
    scratch.cfg.headsMask = 1U << headIndex;
    auto &hc = scratch.cfg.headRequestedConfig[headIndex];
    hc.modeSetConfig.bActive = NV_TRUE;
    hc.modeSetConfig.numDisplays = 1;
    hc.modeSetConfig.displays[0] = head.activeDisplay;
    hc.modeSetConfig.mode = head.activeMode;
    hc.modeSetConfig.vrrEnabled = head.vrrEnabled ? NV_TRUE : NV_FALSE;
    hc.modeSetConfig.olutFpNormScale = NVKMS_OLUT_FP_NORM_SCALE_DEFAULT;
    hc.modeSetConfig.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
    hc.flags.vrrEnabledChanged = NV_TRUE;
    if (!adapter->flipEventsEnabled || !repeatPrimary(head, hc) || !armNvkmsFlip(dev, headIndex)) {
        return kIOReturnNotReady;
    }
    __atomic_add_fetch(&head.flip.attempt, 1ULL, __ATOMIC_RELEASE);
    if (!adapter->nvkmsKapiTable.applyModeSetConfig(dev, &scratch.cfg, &scratch.reply, NV_TRUE) ||
        scratch.reply.flipResult != NV_KMS_FLIP_RESULT_SUCCESS) {
        return kIOReturnIOError;
    }
    head.acceptPresentation(hc);
    head.flip.accept(1U << NVKMS_KAPI_LAYER_PRIMARY_IDX);
    return kIOReturnSuccess;
}

IOReturn nvkmsCommitAuxLocked(NVRMOpenAdapter *adapter, uint32_t headIndex, struct NvKmsKapiDevice *dev) {
    auto &head = adapter->heads[headIndex];
    if (!head.hasPendingUpdates() || !head.modeActive || head.dpmsOff || !head.activeDisplay) {
        return kIOReturnSuccess;
    }
    auto &scratch = *adapter->displayFlipScratch;
    memset(&scratch, 0, sizeof(scratch));
    scratch.cfg.headsMask = 1U << headIndex;
    auto &hc = scratch.cfg.headRequestedConfig[headIndex];
    hc.modeSetConfig.bActive = NV_TRUE;
    hc.modeSetConfig.numDisplays = 1;
    hc.modeSetConfig.displays[0] = head.activeDisplay;
    hc.modeSetConfig.mode = head.activeMode;
    hc.modeSetConfig.vrrEnabled = head.vrrEnabled;
    hc.modeSetConfig.olutFpNormScale = NVKMS_OLUT_FP_NORM_SCALE_DEFAULT;
    hc.modeSetConfig.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
    head.configureAux(hc, false);
    hc.flags.olutFpNormScaleChanged = hc.flags.olutChanged;
    const auto &cc = hc.cursorRequestedConfig;
    // A core-only update has no completion event. Interlock image changes with the primary window.
    const bool needsFlip = hc.flags.olutChanged || cc.flags.surfaceChanged;
    if (head.flip.busy() && (needsFlip || head.requestedCursor.slot != head.cursor.slot)) {
        return kIOReturnSuccess;
    }
    IOReturn rc = kIOReturnSuccess;
    if (needsFlip && (!adapter->flipEventsEnabled || !repeatPrimary(head, hc) || !armNvkmsFlip(dev, headIndex))) {
        rc = kIOReturnNotReady;
    } else if (needsFlip || (cc.surface && cc.flags.dstXYChanged)) {
        if (needsFlip) {
            __atomic_add_fetch(&head.flip.attempt, 1ULL, __ATOMIC_RELEASE);
        }
        if (!adapter->nvkmsKapiTable.applyModeSetConfig(dev, &scratch.cfg, &scratch.reply, NV_TRUE) ||
            scratch.reply.flipResult != NV_KMS_FLIP_RESULT_SUCCESS) {
            rc = kIOReturnIOError;
        } else if (needsFlip) {
            head.acceptPresentation(hc);
            head.flip.accept(1U << NVKMS_KAPI_LAYER_PRIMARY_IDX);
        }
    }
    if (rc == kIOReturnSuccess) {
        head.cursor = head.requestedCursor;
    } else {
        head.requestedCursor = head.cursor;
        head.pendingOlut = decltype(head.pendingOlut) {};
    }
    return rc;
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
    if (kapi.applyModeSetConfig == nullptr) {
        return kIOReturnUnsupported;
    }

    NVScopedNvkmsDevice nvkmsDev(adapter);
    struct NvKmsKapiDevice *dev = nvkmsDev.get();
    if (dev == nullptr) {
        return kIOReturnNotReady;
    }

    NVRMDisplaySurfaceHandle *dropCached[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    uint64_t flipSeq = 0ULL;
    bool vrrFlipOut = false;

    IOLockLock(adapter->displayFlipLock);
    if (__atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        IOLockUnlock(adapter->displayFlipLock);
        return kIOReturnNotReady;
    }
    NVRMHeadDisplayState &head = adapter->heads[req->headIndex];
    if (!adapter->flipEventsEnabled || !head.modeActive || head.dpmsOff || head.activeDisplay == 0) {
        IOLockUnlock(adapter->displayFlipLock);
        return kIOReturnNotReady;
    }

    NVRMDisplayFlipScratch *scratch = adapter->displayFlipScratch;
    memset(scratch, 0, sizeof(*scratch));
    scratch->cfg.headsMask = (1U << req->headIndex);

    struct NvKmsKapiHeadRequestedConfig &hc = scratch->cfg.headRequestedConfig[req->headIndex];
    hc.modeSetConfig.bActive = NV_TRUE;
    hc.modeSetConfig.numDisplays = 1;
    hc.modeSetConfig.displays[0] = head.activeDisplay;
    hc.modeSetConfig.mode = head.activeMode;
    hc.modeSetConfig.vrrEnabled = head.vrrEnabled ? NV_TRUE : NV_FALSE;
    hc.modeSetConfig.olutFpNormScale = NVKMS_OLUT_FP_NORM_SCALE_DEFAULT;
    if (req->hasPostLut) {
        hc.flags.olutFpNormScaleChanged = NV_TRUE;
    }

    const uint32_t maxLayers =
        (adapter->nvkmsResInfo != nullptr && adapter->nvkmsResInfo->numLayers[req->headIndex] > 0U)
            ? adapter->nvkmsResInfo->numLayers[req->headIndex]
            : 1U;

    if (req->commit && head.readerOwner && req->readerOwner != head.readerOwner) {
        IOLockUnlock(adapter->displayFlipLock);
        return kIOReturnNotReady;
    }
    if (req->commit && head.flip.busy()) {
        IOLockUnlock(adapter->displayFlipLock);
        return kIOReturnBusy;
    }
    if (req->hasPostLut && !(head.activeLayers() & (1U << NVKMS_KAPI_LAYER_PRIMARY_IDX))) {
        IOLockUnlock(adapter->displayFlipLock);
        return kIOReturnNotReady;
    }
    uint32_t changedLayers = 0U;
    for (uint32_t i = 0; i < req->layerCount; ++i) {
        const NVRMDisplayLayerFlip &layer = req->layers[i];
        const uint32_t idx = layer.layerIndex;
        if (idx >= maxLayers ||
            idx >= NVKMS_KAPI_LAYER_MAX ||
            idx >= NVRM_DISPLAY_MAX_FLIP_LAYERS ||
            (changedLayers & (1U << idx)) != 0U ||
            (layer.enabled && (!layer.surface || !layer.surface->surf)) ||
            (!layer.enabled && idx == NVKMS_KAPI_LAYER_PRIMARY_IDX)) {
            IOLockUnlock(adapter->displayFlipLock);
            return kIOReturnUnsupported;
        }
        changedLayers |= 1U << idx;
    }

    if (req->layerCount && !(changedLayers & (1U << NVKMS_KAPI_LAYER_PRIMARY_IDX)) && !head.activeCachedSurf[0]) {
        IOLockUnlock(adapter->displayFlipLock);
        return kIOReturnUnsupported;
    }

    if (req->commit && req->hasPostLut) {
        struct NvKmsKapiSurface *olutSurf = nullptr;
        uint32_t vssSegs = 0U;
        uint32_t lutEntries = 0U;
        const bool st2084Active = (head.hdrEnabled && head.hdrEotf == NVKMS_INFOFRAME_EOTF_ST2084);
        NvKmsLutTransferMode olutTf = NV_LUT_TF_NONE;
        bool uploadEnabled = (req->postLut.enabled != 0U);
        if (st2084Active) {
            if (req->postLut.enabled != 0U) {
                if (!nvLutLooksAlreadyPq(req->postLut.red,
                                         req->postLut.green,
                                         req->postLut.blue,
                                         req->postLut.entryCount,
                                         req->postLut.bitWidth)) {
                    olutTf = NV_LUT_TF_SRGB_TO_PQ;
                }
            } else {
                // If CoreDisplay bypasses postLut while ST.2084 is active (e.g. GPU pipe linear RGhA),
                // encode linear [0..1] (0..10000 nits) into ST.2084 PQ in the hardware OLUT.
                olutTf = NV_LUT_TF_LINEAR_TO_PQ;
                uploadEnabled = true;
            }
        }
        if (nvkmsUploadLutSurface(adapter,
                                  req->headIndex,
                                  true,
                                  req->postLut.red,
                                  req->postLut.green,
                                  req->postLut.blue,
                                  req->postLut.entryCount,
                                  req->postLut.bitWidth,
                                  uploadEnabled,
                                  &olutSurf,
                                  &vssSegs,
                                  &lutEntries,
                                  false,
                                  olutTf)) {
            static uint8_t sLastLoggedTf[NVKMS_KAPI_MAX_HEADS] {};
            if (sLastLoggedTf[req->headIndex] != static_cast<uint8_t>(olutTf)) {
                sLastLoggedTf[req->headIndex] = static_cast<uint8_t>(olutTf);
                const uint32_t inEnd = (req->postLut.green != nullptr && req->postLut.entryCount > 0U)
                                           ? req->postLut.green[req->postLut.entryCount - 1U]
                                           : 0U;
                const uint32_t outEnd =
                    (olutTf == NV_LUT_TF_SRGB_TO_PQ)
                        ? nvSrgbUnorm16ToPqUnorm16(static_cast<uint16_t>(inEnd))
                        : ((olutTf == NV_LUT_TF_LINEAR_TO_PQ) ? 65535U : inEnd);
                NVRM_LOG("head[%u]: OLUT hdrSt2084=%d tfMode=%u inEnd=%u outEnd=%u",
                         req->headIndex,
                         st2084Active ? 1 : 0,
                         static_cast<uint32_t>(olutTf),
                         inEnd,
                         outEnd);
            }
            hc.modeSetConfig.olut.enabled = (uploadEnabled && olutSurf != nullptr) ? NV_TRUE : NV_FALSE;
            hc.modeSetConfig.olut.lutSurface = olutSurf;
            hc.modeSetConfig.olut.offset = 0;
            hc.modeSetConfig.olut.vssSegments = vssSegs;
            hc.modeSetConfig.olut.lutEntries = lutEntries;
            hc.flags.olutChanged = NV_TRUE;
        } else {
            IOLockUnlock(adapter->displayFlipLock);
            return kIOReturnIOError;
        }
    }

    struct NvKmsKapiSurface *preLutSurf = nullptr;
    uint32_t preVssSegs = 0U;
    uint32_t preLutEntries = 0U;
    bool havePreLut = false;
    if (req->commit && req->hasPreLut) {
        havePreLut = nvkmsUploadLutSurface(adapter,
                                           req->headIndex,
                                           false,
                                           req->preLut.red,
                                           req->preLut.green,
                                           req->preLut.blue,
                                           req->preLut.entryCount,
                                           req->preLut.bitWidth,
                                           req->preLut.enabled != 0U,
                                           &preLutSurf,
                                           &preVssSegs,
                                           &preLutEntries,
                                           req->preLut.isFp16 != 0U);
        if (!havePreLut) {
            IOLockUnlock(adapter->displayFlipLock);
            return kIOReturnIOError;
        }
    }

    bool layerTouched[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    NVRMDisplaySurfaceHandle *layerNextSurf[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    bool nextCscActive[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    bool nextFmtSwapActive[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    bool nextWasFp16[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
        nextCscActive[i] = head.layerCscActive[i];
        nextFmtSwapActive[i] = head.layerFmtSwapActive[i];
        nextWasFp16[i] = head.layerWasFp16[i];
    }

    for (uint32_t i = 0; i < req->layerCount; ++i) {
        const NVRMDisplayLayerFlip &in = req->layers[i];
        const uint32_t lIdx = in.layerIndex;
        layerTouched[lIdx] = true;
        struct NvKmsKapiLayerRequestedConfig &lc = hc.layerRequestedConfig[lIdx];
        if (!in.enabled) {
            lc.config.surface = nullptr;
            lc.flags.surfaceChanged = NV_TRUE;
            applyLayerFmtAndCsc(
                lc, head, lIdx, nullptr, false, false, nullptr, &nextCscActive[lIdx], &nextFmtSwapActive[lIdx]);
            layerNextSurf[lIdx] = nullptr;
            continue;
        }

        NVRMDisplaySurfaceHandle *surf = in.surface;
        layerNextSurf[lIdx] = surf;
        lc.config.surface = surf->surf;
        const enum NvKmsCompositionBlendingMode compMode = translateBlendMode(in.blendMode);
        lc.config.compParams.compMode = compMode;
        const bool disallowSurfaceAlpha = (compMode == NVKMS_COMPOSITION_BLENDING_MODE_OPAQUE ||
                                           compMode == NVKMS_COMPOSITION_BLENDING_MODE_PREMULT_ALPHA ||
                                           compMode == NVKMS_COMPOSITION_BLENDING_MODE_NON_PREMULT_ALPHA);
        lc.config.compParams.surfaceAlpha = disallowSurfaceAlpha ? 0U : in.surfaceAlpha;
        lc.config.rrParams.rotation = head.layerRotation;
        lc.config.minPresentInterval = in.minPresentInterval;
        lc.config.tearing = in.tearing ? NV_TRUE : NV_FALSE;
        lc.config.srcX = in.srcX;
        lc.config.srcY = in.srcY;
        lc.config.srcWidth = (in.srcWidth != 0U) ? in.srcWidth : static_cast<NvU16>(surf->width);
        lc.config.srcHeight = (in.srcHeight != 0U) ? in.srcHeight : static_cast<NvU16>(surf->height);
        lc.config.dstX = in.dstX;
        lc.config.dstY = in.dstY;
        lc.config.dstWidth = (in.dstWidth != 0U) ? in.dstWidth : static_cast<NvU16>(head.activeMode.timings.hVisible);
        lc.config.dstHeight =
            (in.dstHeight != 0U) ? in.dstHeight : static_cast<NvU16>(head.activeMode.timings.vVisible);

        lc.flags.surfaceChanged = NV_TRUE;
        lc.flags.srcXYChanged = NV_TRUE;
        lc.flags.srcWHChanged = NV_TRUE;
        lc.flags.dstXYChanged = NV_TRUE;
        lc.flags.dstWHChanged = NV_TRUE;

        if (in.useDisplaySemaphore) {
            lc.config.syncParams.semaphoreSpecified = NV_TRUE;
            lc.config.syncParams.u.semaphore.index = in.displaySemaphoreIndex;
        }

        const bool wantSwapRB = (in.swapRB != 0U) || surf->swapRB;
        const bool applyCsc = (lIdx == NVKMS_KAPI_LAYER_PRIMARY_IDX && req->hasCscMatrix != 0U);
        applyLayerFmtAndCsc(lc,
                            head,
                            lIdx,
                            surf,
                            wantSwapRB,
                            applyCsc,
                            &req->cscMatrix,
                            &nextCscActive[lIdx],
                            &nextFmtSwapActive[lIdx]);

        if (surf->isFp16) {
            // FP16 surfaces require linear input transfer and no ILUT per NVKMS validation rules.
            lc.config.inputTf = NVKMS_INPUT_TF_LINEAR;
            lc.config.inputColorSpace = (in.colorSpace != NVRM_DISPLAY_CS_NONE)
                                            ? translateInputColorSpace(in.colorSpace)
                                            : NVKMS_INPUT_COLOR_SPACE_SCRGB;
            lc.config.ilut.enabled = NV_FALSE;
            lc.config.ilut.lutSurface = nullptr;
            lc.flags.inputTfChanged = NV_TRUE;
            lc.flags.inputColorSpaceChanged = NV_TRUE;
            lc.flags.ilutChanged = NV_TRUE;
            nextWasFp16[lIdx] = true;
        } else {
            if (lIdx == NVKMS_KAPI_LAYER_PRIMARY_IDX && havePreLut) {
                lc.config.ilut.enabled = (req->preLut.enabled != 0U && preLutSurf != nullptr) ? NV_TRUE : NV_FALSE;
                lc.config.ilut.lutSurface = preLutSurf;
                lc.config.ilut.offset = 0;
                lc.config.ilut.vssSegments = preVssSegs;
                lc.config.ilut.lutEntries = preLutEntries;
                lc.flags.ilutChanged = NV_TRUE;
            }
            if (head.layerWasFp16[lIdx] || in.inputLinear != 0U) {
                lc.config.inputTf = NVKMS_INPUT_TF_LINEAR;
                lc.flags.inputTfChanged = NV_TRUE;
                lc.config.inputColorSpace = translateInputColorSpace(in.colorSpace);
                lc.flags.inputColorSpaceChanged = NV_TRUE;
                nextWasFp16[lIdx] = false;
            }
            if (in.colorSpace != NVRM_DISPLAY_CS_NONE) {
                lc.config.inputColorSpace = translateInputColorSpace(in.colorSpace);
                lc.config.inputColorRange =
                    in.colorRangeFull ? NVKMS_INPUT_COLOR_RANGE_FULL : NVKMS_INPUT_COLOR_RANGE_LIMITED;
                lc.flags.inputColorSpaceChanged = NV_TRUE;
                lc.flags.inputColorRangeChanged = NV_TRUE;
            }
        }
    }

    bool primaryColorOnlyUpdated = false;
    if (!layerTouched[NVKMS_KAPI_LAYER_PRIMARY_IDX] && (req->hasCscMatrix || havePreLut || req->hasPostLut)) {
        const uint32_t pIdx = NVKMS_KAPI_LAYER_PRIMARY_IDX;
        if (!repeatPrimary(head, hc)) {
            IOLockUnlock(adapter->displayFlipLock);
            return kIOReturnNotReady;
        }
        changedLayers |= 1U << pIdx;
        if (req->hasCscMatrix || havePreLut) {
            auto &lc = hc.layerRequestedConfig[pIdx];
            auto *cachedPrimary = head.activeCachedSurf[pIdx];
            const bool wantSwapRB = (cachedPrimary != nullptr)
                                        ? (head.layerFmtSwapActive[pIdx] || cachedPrimary->swapRB)
                                        : (head.layerFmtSwapActive[pIdx] || head.activeScanoutSwapRB);
            applyLayerFmtAndCsc(lc,
                                head,
                                pIdx,
                                cachedPrimary,
                                wantSwapRB,
                                req->hasCscMatrix != 0U,
                                &req->cscMatrix,
                                &nextCscActive[pIdx],
                                &nextFmtSwapActive[pIdx]);

            if (havePreLut && !head.layerWasFp16[pIdx]) {
                lc.config.ilut.enabled = (req->preLut.enabled != 0U && preLutSurf != nullptr) ? NV_TRUE : NV_FALSE;
                lc.config.ilut.lutSurface = preLutSurf;
                lc.config.ilut.offset = 0;
                lc.config.ilut.vssSegments = preVssSegs;
                lc.config.ilut.lutEntries = preLutEntries;
                lc.flags.ilutChanged = NV_TRUE;
            }
            primaryColorOnlyUpdated = true;
        }
    }

    // NVKMS signals the displaced layer, including disable. First activation has no previous reader.
    const uint32_t expected = changedLayers & head.activeLayers();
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
    vrrFlipOut = (scratch->reply.vrrFlip != NV_FALSE);
    if (req->commit) {
        head.acceptPresentation(hc);
        if (req->hasPostLut) {
            head.olutOwnedByPipe = (req->postLut.enabled != 0U);
        }
        flipSeq = head.flip.accept(expected);
        // A native pipe may terminate while the head is still reading its prepared resources.
        if (req->readerOwner && !head.readerOwner && req->layerCount) {
            head.readerOwner = static_cast<OSObject *>(req->readerOwner);
            head.readerOwner->retain();
        }
        if (primaryColorOnlyUpdated) {
            const uint32_t pIdx = NVKMS_KAPI_LAYER_PRIMARY_IDX;
            storeLayerCscState(head, pIdx, nextCscActive[pIdx], hc.layerRequestedConfig[pIdx].config.csc);
            head.layerFmtSwapActive[pIdx] = nextFmtSwapActive[pIdx];
        }
        for (uint32_t lIdx = 0; lIdx < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++lIdx) {
            if (!layerTouched[lIdx]) {
                continue;
            }
            storeLayerCscState(head, lIdx, nextCscActive[lIdx], hc.layerRequestedConfig[lIdx].config.csc);
            head.layerFmtSwapActive[lIdx] = nextFmtSwapActive[lIdx];
            head.layerWasFp16[lIdx] = nextWasFp16[lIdx];
            NVRMDisplaySurfaceHandle *nextSurf = layerNextSurf[lIdx];
            if (nextSurf != nullptr) {
                nvkmsDisplaySurfaceRetain(nextSurf);
            }
            dropCached[lIdx] = head.retireCachedSurf[lIdx];
            head.retireCachedSurf[lIdx] = head.activeCachedSurf[lIdx];
            head.activeCachedSurf[lIdx] = nextSurf;
        }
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
    if (req->outVrrFlip != nullptr) {
        *req->outVrrFlip = vrrFlipOut;
    }
    return kIOReturnSuccess;
}

IOReturn nvkmsDisplayFlip(NVRMOpenAdapter *adapter, const NVRMDisplayFlipRequest *req) {
    if (adapter == nullptr || req == nullptr || req->headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return kIOReturnBadArgument;
    }
    NVRMDisplaySurfaceDesc surfDesc {};
    surfDesc.width = req->width;
    surfDesc.height = req->height;
    surfDesc.pixelFormat = req->pixelFormat;
    surfDesc.planeCount = 1U;
    surfDesc.planePitches[0] = req->pitch;
    surfDesc.blockLinear = ((req->flags & NVRM_DISPLAY_FLIP_FLAG_BLOCK_LINEAR) != 0U) ? 1U : 0U;
    surfDesc.log2GobsPerBlockY =
        static_cast<uint8_t>((req->flags >> NVRM_DISPLAY_FLIP_LOG2_Y_SHIFT) & NVRM_DISPLAY_FLIP_LOG2_Y_MASK);
    surfDesc.genericMemory = surfDesc.blockLinear;
    surfDesc.rmMemory = req->rmMemory;
    surfDesc.pagePhysAddrs = req->pagePhysAddrs;
    surfDesc.pageCount = req->pageCount;

    NVRMDisplaySurfaceHandle *surf = nullptr;
    const IOReturn createRc = nvkmsDisplaySurfaceCreate(adapter, &surfDesc, &surf);
    if (createRc != kIOReturnSuccess || surf == nullptr) {
        return createRc;
    }

    NVRMDisplayFlipRequestEx ex {};
    ex.headIndex = req->headIndex;
    ex.commit = ((req->flags & NVRM_DISPLAY_FLIP_FLAG_COMMIT) != 0U) ? 1U : 0U;
    ex.layerCount = 1U;
    ex.layers[0].enabled = 1U;
    ex.layers[0].layerIndex = NVKMS_KAPI_LAYER_PRIMARY_IDX;
    ex.layers[0].blendMode = NVRM_DISPLAY_BLEND_OPAQUE;
    ex.layers[0].surface = surf;
    ex.layers[0].srcWidth = static_cast<uint16_t>(req->width);
    ex.layers[0].srcHeight = static_cast<uint16_t>(req->height);
    const bool tearing = ((req->flags & NVRM_DISPLAY_FLIP_FLAG_TEARING) != 0U);
    ex.layers[0].minPresentInterval = tearing ? 0U : 1U;
    ex.layers[0].tearing = tearing ? 1U : 0U;

    const IOReturn rc = nvkmsDisplayFlipEx(adapter, &ex);
    nvkmsDisplaySurfaceDestroy(adapter, surf);
    return rc;
}

bool nvkmsDisplayIsFlipPending(NVRMOpenAdapter *adapter, uint32_t headIndex) {
    if (adapter == nullptr ||
        headIndex >= NVKMS_KAPI_MAX_HEADS ||
        headIndex >= adapter->numHwHeads ||
        !adapter->nvkmsKapiReady ||
        adapter->nvkmsKapiDevice == nullptr) {
        return false;
    }
    NVScopedLock guard(adapter->displayFlipLock);
    return adapter->heads[headIndex].flip.busy();
}

}
