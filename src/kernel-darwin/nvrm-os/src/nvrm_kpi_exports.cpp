//
// nvrm_kpi_exports.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <string.h>

#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <kern/sched_prim.h>

#include "NVRMOpen/NVRMOpenKPI.h"
#include "NVRMOpen/NVRMOpenInternal.hpp"

extern "C" {

NVRM_EXPORT uint32_t nvrm_kpi_get_version(void) { return NVRM_OPEN_KPI_VERSION; }

NVRM_EXPORT NVRMOpenAdapter *nvrm_kpi_lookup_adapter_by_bdf(uint32_t domain,
                                                            uint8_t bus,
                                                            uint8_t device,
                                                            uint8_t function) {
    return NVRMOpenRegistry::findByBDF(domain, bus, device, function);
}

NVRM_EXPORT NVRMOpenAdapter *nvrm_kpi_lookup_adapter_by_index(uint32_t gpuIndex) {
    return NVRMOpenRegistry::findByIndex(gpuIndex);
}

NVRM_EXPORT IOReturn nvrm_kpi_get_gpu_info(NVRMOpenAdapter *adapter, NVRMGpuInfo *outInfo) {
    if (adapter == nullptr || outInfo == nullptr) {
        return kIOReturnBadArgument;
    }
    *outInfo = adapter->info;
    return kIOReturnSuccess;
}

NVRM_EXPORT IOReturn nvrm_kpi_rmapi_op(NVRMOpenAdapter *adapter, void *opsCmd) {
    if (adapter == nullptr || opsCmd == nullptr || !adapter->rmAdapterInit) {
        return kIOReturnNotReady;
    }
    rm_kernel_rmapi_op(nullptr, opsCmd);
    return kIOReturnSuccess;
}

NVRM_EXPORT IOReturn nvrm_kpi_vaspace_alloc(NVRMOpenAdapter *adapter,
                                            uint64_t vaBase,
                                            uint64_t vaSize,
                                            NVRMVASpaceHandle **outVaspace) {
    return NVRMOpenRegistry::rmVaspaceAlloc(adapter, vaBase, vaSize, outVaspace);
}

NVRM_EXPORT void nvrm_kpi_vaspace_retain(NVRMVASpaceHandle *vaspace) { NVRMOpenRegistry::rmVaspaceRetain(vaspace); }

NVRM_EXPORT void nvrm_kpi_vaspace_free(NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace) {
    NVRMOpenRegistry::rmVaspaceFree(adapter, vaspace);
}

NVRM_EXPORT IOReturn nvrm_kpi_alloc_memory(NVRMOpenAdapter *adapter,
                                           uint64_t sizeBytes,
                                           uint32_t flags,
                                           NVRMMemoryHandle **outHandle,
                                           NVRMMemoryDesc *outDesc) {
    return NVRMOpenRegistry::rmMemoryAlloc(adapter, sizeBytes, flags, outHandle, outDesc);
}

NVRM_EXPORT void nvrm_kpi_retain_memory(NVRMMemoryHandle *handle) { NVRMOpenRegistry::rmMemoryRetain(handle); }

NVRM_EXPORT void nvrm_kpi_release_memory(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle) {
    NVRMOpenRegistry::rmMemoryRelease(adapter, handle);
}

NVRM_EXPORT void nvrm_kpi_free_memory(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle) {
    NVRMOpenRegistry::rmMemoryRelease(adapter, handle);
}

NVRM_EXPORT IOReturn nvrm_kpi_map_gpu_va(NVRMOpenAdapter *adapter,
                                         NVRMVASpaceHandle *vaspace,
                                         NVRMMemoryHandle *memory,
                                         uint64_t fixedGpuVa,
                                         uint64_t offsetBytes,
                                         uint64_t sizeBytes,
                                         uint32_t flags,
                                         uint64_t *outGpuVa) {
    return NVRMOpenRegistry::rmMemoryMapGpuVa(
        adapter, vaspace, memory, fixedGpuVa, offsetBytes, sizeBytes, flags, outGpuVa);
}

NVRM_EXPORT void nvrm_kpi_unmap_gpu_va(NVRMOpenAdapter *adapter,
                                       NVRMVASpaceHandle *vaspace,
                                       NVRMMemoryHandle *memory,
                                       uint64_t gpuVa) {
    if (nvrm_kpi_unmap_gpu_va_checked(adapter, vaspace, memory, gpuVa) == kIOReturnIOError) {
        NVRM_LOG("GPU VA unmap failed");
    }
}

NVRM_EXPORT IOReturn nvrm_kpi_unmap_gpu_va_checked(NVRMOpenAdapter *adapter,
                                                   NVRMVASpaceHandle *vaspace,
                                                   NVRMMemoryHandle *memory,
                                                   uint64_t gpuVa) {
    return NVRMOpenRegistry::rmMemoryUnmapGpuVa(adapter, vaspace, memory, gpuVa);
}

NVRM_EXPORT IOReturn nvrm_kpi_channel_alloc(NVRMOpenAdapter *adapter,
                                            const NVRMChannelCreateParams *params,
                                            NVRMChannelHandle **outChannel,
                                            NVRMChannelInfo *outInfo) {
    return NVRMOpenRegistry::rmChannelAlloc(adapter, params, outChannel, outInfo);
}

NVRM_EXPORT void nvrm_kpi_channel_free(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel) {
    NVRMOpenRegistry::rmChannelFree(adapter, channel);
}

NVRM_EXPORT IOReturn nvrm_kpi_channel_interlock(NVRMChannelHandle *channel, uint64_t *outGpuVa) {
    return NVRMOpenRegistry::rmChannelInterlock(channel, outGpuVa);
}

NVRM_EXPORT void nvrm_kpi_channel_kick_doorbell(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel, uint32_t gpPut) {
    NVRMOpenRegistry::rmChannelKickDoorbell(adapter, channel, gpPut);
}

NVRM_EXPORT IOReturn nvrm_kpi_channel_reset(NVRMOpenAdapter *adapter,
                                            NVRMChannelHandle *channel,
                                            uint32_t resetReason,
                                            uint32_t *outGpGet) {
    return NVRMOpenRegistry::rmChannelReset(adapter, channel, resetReason, outGpGet);
}

NVRM_EXPORT IOReturn nvrm_kpi_channel_set_priority(NVRMOpenAdapter *adapter,
                                                   NVRMChannelHandle *channel,
                                                   uint32_t priorityLevel) {
    return NVRMOpenRegistry::rmChannelSetPriority(adapter, channel, priorityLevel);
}

NVRM_EXPORT bool nvrm_kpi_channel_get_error(NVRMOpenAdapter *adapter,
                                            NVRMChannelHandle *channel,
                                            uint32_t *outErrorCode) {
    (void)adapter;
    return NVRMOpenRegistry::rmChannelGetError(channel, outErrorCode);
}

NVRM_EXPORT IOReturn nvrm_kpi_read_ptimer(NVRMOpenAdapter *adapter, uint64_t *outGpuNs) {
    return NVRMOpenRegistry::rmReadPtimer(adapter, outGpuNs);
}

NVRM_EXPORT bool nvrm_kpi_get_power_source(NVRMOpenAdapter *adapter, bool *outAcPlugged, bool *outBatteryPresent) {
    (void)adapter;
    return NVRMOpenRegistry::queryPowerSource(outAcPlugged, outBatteryPresent);
}

NVRM_EXPORT IOReturn nvrm_kpi_get_telemetry(NVRMOpenAdapter *adapter, NVRMGpuTelemetry *outTelemetry) {
    return NVRMOpenRegistry::rmQueryTelemetry(adapter, outTelemetry, false);
}

#ifdef DEBUG
NVRM_EXPORT bool nvrm_kpi_get_bar1_usage(
    NVRMOpenAdapter *adapter, uint64_t *reserved, uint64_t *total, uint64_t *available, uint64_t *largest) {
    return NVRMOpenRegistry::rmGetBar1Usage(adapter, reserved, total, available, largest);
}
#endif

NVRM_EXPORT IOReturn nvrm_kpi_get_live_telemetry(NVRMOpenAdapter *adapter, NVRMGpuTelemetry *outTelemetry) {
    return NVRMOpenRegistry::rmQueryTelemetry(adapter, outTelemetry, true);
}

NVRM_EXPORT IOReturn nvrm_kpi_register_pm_hooks(NVRMOpenAdapter *adapter,
                                                NVRMPmHookFn preSuspend,
                                                NVRMResumeHookFn postResume,
                                                NVRMRuntimeIdleHookFn runtimeIdle,
                                                void *context) {
    NVRMOpenRegistry::RuntimeAdapterPin pin(adapter, false);
    if (!pin || adapter->pmHookLock == nullptr) {
        return kIOReturnBadArgument;
    }
    if (adapter->info.runtimePower && !nvrm_kpi_runtime_get(adapter, true))
        return kIOReturnNotReady;
    NVScopedLock guard(adapter->pmHookLock);
    adapter->preSuspendHook = preSuspend;
    adapter->postResumeHook = postResume;
    adapter->runtimeIdleHook = runtimeIdle;
    adapter->pmHookContext = context;
    guard.unlock();
    if (adapter->info.runtimePower)
        nvrm_kpi_runtime_put(adapter, true);
    return kIOReturnSuccess;
}

NVRM_EXPORT void nvrm_kpi_unregister_pm_hooks(NVRMOpenAdapter *adapter, void *context) {
    NVRMOpenRegistry::RuntimeAdapterPin pin(adapter, true);
    if (!pin || adapter->pmHookLock == nullptr) {
        return;
    }
    // Join an entry that already passed the idle hook before the accelerator starts tearing down.
    const bool held = adapter->info.runtimePower && nvrm_kpi_runtime_get(adapter, true);
    NVScopedLock guard(adapter->pmHookLock);
    if (adapter->pmHookContext == context || context == nullptr) {
        adapter->preSuspendHook = nullptr;
        adapter->postResumeHook = nullptr;
        adapter->runtimeIdleHook = nullptr;
        adapter->pmHookContext = nullptr;
    }
    guard.unlock();
    if (held)
        nvrm_kpi_runtime_put(adapter, true);
}

NVRM_EXPORT IOReturn nvrm_kpi_power_resume(NVRMOpenAdapter *adapter) {
    return NVRMOpenRegistry::resumeAdapter(adapter);
}

NVRM_EXPORT IOReturn nvrm_kpi_register_event_cb(NVRMOpenAdapter *adapter, NVRMEventCallbackFn callback, void *context) {
    NVRMOpenRegistry::RuntimeAdapterPin pin(adapter, false);
    if (!pin || adapter->eventLock == nullptr || callback == nullptr) {
        return kIOReturnBadArgument;
    }
    const IOInterruptState state = IOSimpleLockLockDisableInterrupt(adapter->eventLock);
    for (uint32_t i = 0; i < kNVRMMaxEventCallbacks; ++i) {
        if (!adapter->eventSlots[i].callback && !adapter->eventSlots[i].draining) {
            adapter->eventSlots[i].callback = callback;
            adapter->eventSlots[i].context = context;
            IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, state);
            return kIOReturnSuccess;
        }
    }
    IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, state);
    return kIOReturnNoResources;
}

NVRM_EXPORT void nvrm_kpi_unregister_event_cb(NVRMOpenAdapter *adapter, NVRMEventCallbackFn callback, void *context) {
    NVRMOpenRegistry::RuntimeAdapterPin pin(adapter, true);
    if (!pin || adapter->eventLock == nullptr || callback == nullptr) {
        return;
    }
    auto state = IOSimpleLockLockDisableInterrupt(adapter->eventLock);
    for (auto &slot : adapter->eventSlots) {
        if (slot.callback != callback || slot.context != context)
            continue;
        ++slot.draining;
        while (slot.dispatches) {
            assert_wait(&slot.dispatches, THREAD_UNINT);
            IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, state);
            thread_block(THREAD_CONTINUE_NULL);
            state = IOSimpleLockLockDisableInterrupt(adapter->eventLock);
        }
        if (!--slot.draining)
            slot = NVRMEventSlot {};
        break;
    }
    IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, state);
}

NVRM_EXPORT IOReturn nvrm_kpi_display_get_head_for_framebuffer(NVRMOpenAdapter *adapter,
                                                               const void *ioFramebuffer,
                                                               uint32_t *outHeadIndex) {
    return NVRMOpenRegistry::nvkmsDisplayGetHeadForFramebuffer(adapter, ioFramebuffer, outHeadIndex);
}

NVRM_EXPORT IOReturn nvrm_kpi_display_get_head_info(NVRMOpenAdapter *adapter,
                                                    uint32_t headIndex,
                                                    NVRMDisplayHeadInfo *outInfo) {
    return NVRMOpenRegistry::nvkmsDisplayGetHeadInfo(adapter, headIndex, outInfo);
}

NVRM_EXPORT IOReturn nvrm_kpi_display_surface_create(NVRMOpenAdapter *adapter,
                                                     const NVRMDisplaySurfaceDesc *desc,
                                                     NVRMDisplaySurfaceHandle **outSurface) {
    return NVRMOpenRegistry::nvkmsDisplaySurfaceCreate(adapter, desc, outSurface);
}

NVRM_EXPORT void nvrm_kpi_display_surface_retain(NVRMDisplaySurfaceHandle *surface) {
    NVRMOpenRegistry::nvkmsDisplaySurfaceRetain(surface);
}

NVRM_EXPORT void nvrm_kpi_display_surface_destroy(NVRMOpenAdapter *adapter, NVRMDisplaySurfaceHandle *surface) {
    NVRMOpenRegistry::nvkmsDisplaySurfaceDestroy(adapter, surface);
}

NVRM_EXPORT IOReturn nvrm_kpi_display_flip_ex(NVRMOpenAdapter *adapter, const NVRMDisplayFlipRequestEx *req) {
    return NVRMOpenRegistry::nvkmsDisplayFlipEx(adapter, req);
}

NVRM_EXPORT uint64_t nvrm_kpi_display_get_completed_flip_seq(NVRMOpenAdapter *adapter, uint32_t headIndex) {
    return NVRMOpenRegistry::nvkmsDisplayGetCompletedFlipSeq(adapter, headIndex);
}

NVRM_EXPORT IOReturn nvrm_kpi_display_register_head_cb(NVRMOpenAdapter *adapter,
                                                       uint32_t headIndex,
                                                       NVRMDisplayHeadEventFn callback,
                                                       void *context) {
    return NVRMOpenRegistry::nvkmsDisplayRegisterHeadCb(adapter, headIndex, callback, context);
}

NVRM_EXPORT void nvrm_kpi_display_unregister_head_cb(NVRMOpenAdapter *adapter,
                                                     uint32_t headIndex,
                                                     NVRMDisplayHeadEventFn callback,
                                                     void *context) {
    NVRMOpenRegistry::nvkmsDisplayUnregisterHeadCb(adapter, headIndex, callback, context);
}
}
